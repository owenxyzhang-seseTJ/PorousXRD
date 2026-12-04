"""Prepared FP64 scoring of fixed-cell powder-structure candidate batches.

The observable, reflection set, peak truncation and Gaussian objective are the
same as ``search.PowderObjective``. Scale is nonnegative; the Chebyshev
background is unconstrained. This is candidate scoring, not structural refinement.
"""
from __future__ import annotations

from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

from porousxrd.diffraction import _expanded_arrays, lorentz_polarization


def expanded_coordinates(crystal):
    """Use the reference engine's exact orbit ordering and special-site rule."""
    crystal.validate()
    atom_key = tuple((a.element, tuple(a.frac), float(a.occupancy), float(a.u_iso))
                     for a in crystal.atoms)
    pos, occ, uiso, elements, indices = _expanded_arrays(crystal.spacegroup, atom_key)
    symbols = tuple(str(e) for e in elements[indices])
    signature = (tuple(crystal.cell.parameters), crystal.group.xhm(), symbols,
                 tuple(occ), tuple(uiso))
    return np.asarray(pos), symbols, np.asarray(occ), np.asarray(uiso), signature


class FixedCellScorer:
    """Reuse fixed physics and score many complete-cell coordinate arrays.

    ``score_positions`` assumes the same expanded atom ordering, elements,
    occupancies and Uiso as the template. ``score_crystals`` checks these
    invariants, including the cell, setting and special-position multiplicities.
    ``max_workspace_mb`` limits the principal batch working arrays and Gram
    allocation; it is not a bound on total process RSS or caller-owned arrays.
    """
    def __init__(self, data, template, instrument, *, background_degree=3,
                 reflections=None, bin_size=1, backend='auto', threads=1,
                 projection='auto', batch_size=128, max_workspace_mb=256):
        from porousxrd.search import PowderObjective
        started = perf_counter()
        model = SimpleNamespace(cell=deepcopy(template.cell), spacegroup=template.spacegroup)
        reference = PowderObjective(data, model, deepcopy(instrument),
                                    background_degree=background_degree,
                                    bin_size=bin_size, reflections=reflections)
        self._prepare(reference, template, backend, threads, projection,
                      batch_size, max_workspace_mb)
        self.setup_seconds = perf_counter() - started

    @classmethod
    def from_objective(cls, objective, template, *, backend='auto', threads=1,
                       projection='auto', batch_size=128, max_workspace_mb=256):
        started = perf_counter()
        scorer = cls.__new__(cls)
        scorer._prepare(objective, template, backend, threads, projection,
                        batch_size, max_workspace_mb)
        scorer.setup_seconds = perf_counter() - started
        return scorer

    def _prepare(self, reference, template, backend, threads, projection,
                 batch_size, max_workspace_mb):
        from porousxrd.kernels import ScatteringPlan
        if backend not in ('auto', 'numpy', 'numba'):
            raise ValueError('backend must be auto, numpy or numba')
        if projection not in ('auto', 'profile', 'gram'):
            raise ValueError('projection must be auto, profile or gram')
        if isinstance(batch_size, bool) or int(batch_size) != batch_size or not 1 <= batch_size <= 4096:
            raise ValueError('batch_size must be an integer in 1..4096')
        if not np.isfinite(max_workspace_mb) or not 1 <= max_workspace_mb <= 4096:
            raise ValueError('max_workspace_mb must lie in 1..4096')
        if threads is not None and (isinstance(threads, bool) or int(threads) != threads or threads < 1):
            raise ValueError('threads must be a positive integer or None')
        self.reference = reference
        self.template = deepcopy(template)
        positions, elements, occ, uiso, self.signature = expanded_coordinates(self.template)
        from porousxrd.crystal import _spacegroup
        prepared_cell, prepared_group, prepared_instrument = reference._prepared_physics
        if (tuple(self.template.cell.parameters) != prepared_cell or
                self.template.group.xhm() != _spacegroup(prepared_group).xhm()):
            raise ValueError('template cell or space group differs from the prepared objective')
        if tuple(getattr(reference.instrument, k) for k in
                 ('wavelength', 'u', 'v', 'w', 'eta', 'zero')) != prepared_instrument:
            raise ValueError('reference instrument changed after preparation')
        self.reflections = deepcopy(reference.reflections)
        self.profile = reference.profile.copy().tocsr()
        self.q = reference.q.copy()
        self.yp = reference.yp.copy()
        self.yw = reference.yw.copy()
        self.sigma = reference.sigma.copy()
        self.plan = ScatteringPlan(self.template.cell, self.reflections.hkl, elements, occ, uiso)
        self.geometry = (self.reflections.multiplicity *
                         lorentz_polarization(self.reflections.two_theta))
        self.backend, self.threads = backend, threads
        self.max_workspace_bytes = int(max_workspace_mb * 1024**2)
        n, h = self.profile.shape
        gram_bytes = 8*h*h
        csr_bytes = sum(a.nbytes for a in (self.profile.data, self.profile.indices, self.profile.indptr))
        # Conservative principal-array allowance for sparse multiplication,
        # dense conversion, background subtraction and weighted CSR copies.
        self.gram_preparation_bytes = 4*gram_bytes + 2*csr_bytes + 16*h*self.q.shape[1] + 24*h
        gram_fits = self.gram_preparation_bytes <= self.max_workspace_bytes
        if projection == 'gram' and not gram_fits:
            raise ValueError('requested Gram preparation exceeds workspace budget; use profile projection')
        self.projection = ('gram' if h <= 512 and n >= 2*h and gram_fits
                           else 'profile') if projection == 'auto' else projection
        self.gram = None
        self.cross = None
        self.gram_diagonal_bound = None
        if self.projection == 'gram':
            weighted = self.profile.multiply((1/self.sigma)[:, None]).tocsr()
            background_cross = np.asarray(weighted.T @ self.q)
            raw = np.asarray((weighted.T @ weighted).toarray())
            self.gram_diagonal_bound = np.sqrt(np.maximum(np.diag(raw), 0))
            raw -= background_cross @ background_cross.T
            # Symmetrize roundoff with only an O(H) temporary, not another H² array.
            for row in range(h):
                average = .5*(raw[row, row+1:] + raw[row+1:, row])
                raw[row, row+1:] = average
                raw[row+1:, row] = average
            self.gram = raw
            self.cross = np.asarray(weighted.T @ self.yp).reshape(-1)
        resident = 0 if self.gram is None else self.gram.nbytes
        per_candidate = 8*(2*h + 5*n + 3*len(positions) + 32)
        available = self.max_workspace_bytes - resident
        if available < per_candidate:
            raise ValueError('workspace cannot hold one score batch; increase max_workspace_mb')
        self.batch_size = min(int(batch_size), max(1, available // per_candidate))
        self.projected_y_norm = float(self.yp @ self.yp)
        self.observed_norm = float(self.yw @ self.yw)
        self.n_atoms = len(positions)
        self.calls = 0
        self.gram_fallbacks = 0

    @property
    def diagnostics(self):
        return {'backend_requested': self.backend, 'threads_requested': self.threads,
                'projection': self.projection, 'batch_size': self.batch_size,
                'setup_seconds': self.setup_seconds, 'candidates_scored': self.calls,
                'gram_stable_residual_fallbacks': self.gram_fallbacks,
                'n_reflections': len(self.reflections), 'n_expanded_atoms': self.n_atoms,
                'n_observations': len(self.yw), 'profile_nnz': self.profile.nnz,
                'gram_bytes': 0 if self.gram is None else self.gram.nbytes,
                'gram_preparation_principal_bytes_estimate': self.gram_preparation_bytes,
                'principal_workspace_budget_bytes': self.max_workspace_bytes,
                'workspace_budget_is_process_rss': False,
                'objective': 'Gaussian; nonnegative scale; unconstrained Chebyshev background',
                'precision': 'float64 / complex128; no fastmath',
                'kernel': self.plan.diagnostics}

    def _profile_scores(self, intensity):
        # CSR x a dense candidate block avoids Python calls for individual spectra.
        fw = np.asarray(self.profile @ intensity.T) / self.sigma[:, None]
        fp = fw - self.q @ (self.q.T @ fw)
        denominator = np.sum(fp*fp, axis=0)
        numerator = self.yp @ fp
        scale = np.zeros(len(intensity))
        valid = denominator > np.finfo(float).tiny
        scale[valid] = np.maximum(0., numerator[valid]/denominator[valid])
        residual = self.yp[:, None] - fp*scale[None, :]
        return np.einsum('ib,ib->b', residual, residual)

    def _scores(self, intensity):
        if self.projection == 'profile':
            return self._profile_scores(intensity)
        numerator = intensity @ self.cross
        denominator = np.einsum('bh,bh->b', intensity @ self.gram, intensity)
        positive = np.maximum(numerator, 0.)
        valid = denominator > np.finfo(float).tiny
        score = np.full(len(intensity), self.projected_y_norm)
        score[valid] -= positive[valid]**2/denominator[valid]
        # Difference-of-norms loses relative accuracy near a perfect fit or a
        # signal contained in the background subspace. Recompute those residuals.
        upper = (np.abs(intensity) @ self.gram_diagonal_bound)**2
        unstable = ((denominator <= 1e-10*upper) |
                    (score <= 1e-4*max(self.projected_y_norm, np.finfo(float).tiny)) |
                    ~np.isfinite(score))
        if np.any(unstable):
            score[unstable] = self._profile_scores(intensity[unstable])
            self.gram_fallbacks += int(np.sum(unstable))
        return score

    def score_positions(self, positions):
        coordinates = np.asarray(positions, dtype=np.float64)
        if coordinates.ndim != 3 or coordinates.shape[1:] != (self.n_atoms, 3):
            raise ValueError('positions must have shape (candidates, expanded_atoms, 3)')
        if not np.all(np.isfinite(coordinates)):
            raise ValueError('positions must be finite')
        scores = np.empty(len(coordinates), dtype=float)
        for start in range(0, len(coordinates), self.batch_size):
            stop = min(start+self.batch_size, len(coordinates))
            intensity = self.plan.intensities(coordinates[start:stop],
                                             backend=self.backend, threads=self.threads)
            intensity *= self.geometry[None, :]
            scores[start:stop] = self._scores(intensity)
        if not np.all(np.isfinite(scores)) or np.any(scores < 0):
            raise ArithmeticError('nonfinite or negative Gaussian score')
        self.calls += len(coordinates)
        return scores

    def score_crystals(self, crystals):
        crystals = list(crystals)
        output = np.empty(len(crystals), dtype=float)
        for start in range(0, len(crystals), self.batch_size):
            block = []
            for crystal in crystals[start:start+self.batch_size]:
                positions, _, _, _, signature = expanded_coordinates(crystal)
                if signature != self.signature:
                    raise ValueError('candidate cell, symmetry, atom ordering, occupancy, Uiso or orbit multiplicity differs; prepare a separate plan')
                block.append(positions)
            output[start:start+len(block)] = self.score_positions(np.asarray(block))
        return output


def fragment_coordinates_batch(model, parameters):
    """Decode P1 SE(3) fragments in blocks without constructing Crystal objects.

    Internal torsions retain the reference rotation implementation. General
    space groups use checked orbit expansion through ``score_crystals`` instead.
    """
    from porousxrd.crystal import _spacegroup
    if _spacegroup(model.spacegroup).number != 1:
        raise ValueError('array fragment decoding currently requires P1')
    p = np.asarray(parameters, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(model.bounds) or not np.all(np.isfinite(p)):
        raise ValueError('parameter batch shape or values are invalid')
    count = len(p)
    n_atoms = len(model.fixed_atoms) + sum(len(f.elements) for f in model.fragments)
    result = np.empty((count, n_atoms, 3), dtype=float)
    if count == 0:
        return result
    for j, atom in enumerate(model.fixed_atoms):
        result[:, j] = atom.frac
    offset = 0
    atom_offset = len(model.fixed_atoms)
    inverse = np.linalg.inv(model.cell.matrix)
    for i, fragment in enumerate(model.fragments):
        if i == 0 and model.fix_first_origin:
            translation = np.zeros((count, 3))
        else:
            translation = p[:, offset:offset+3]
            offset += 3
        if fragment.rotates:
            matrices = Rotation.from_rotvec(p[:, offset:offset+3]).as_matrix()
            offset += 3
        else:
            matrices = np.broadcast_to(np.eye(3), (count, 3, 3))
        if fragment.torsions:
            width = len(fragment.torsions)
            cartesian = np.asarray([fragment.coordinates(row) for row in p[:, offset:offset+width]])
            offset += width
        else:
            cartesian = np.broadcast_to(fragment.cartesian, (count, len(fragment.elements), 3))
        rotated = np.einsum('bij,bnj->bni', matrices, cartesian)
        fractional = rotated @ inverse.T + translation[:, None, :]
        end = atom_offset + len(fragment.elements)
        result[:, atom_offset:end] = fractional
        atom_offset = end
    result %= 1.
    # Match the reference engine's special-position boundary tolerance.
    result[np.isclose(result, 1., atol=1e-7, rtol=0)] = 0.
    return result


def rank_fixed_candidates(data, crystals, instrument, *, keep=20, backend='auto',
                          threads=1, projection='auto', batch_size=128,
                          background_degree=3):
    """Score every CIF, grouping only mathematically identical invariants.

    Different cells/settings/element order/occupancies/ADPs/orbit sizes get
    separate preparation. No approximate metric grouping or peak-only rejection
    is used. A heterogeneous library may therefore have little amortization.
    """
    crystals = list(crystals)
    if not 1 <= len(crystals) <= 10000:
        raise ValueError('candidate library must have 1..10000 crystals')
    if isinstance(keep, bool) or int(keep) != keep or keep < 1:
        raise ValueError('keep must be a positive integer')
    groups = {}
    for i, crystal in enumerate(crystals):
        _, _, _, _, signature = expanded_coordinates(crystal)
        groups.setdefault(signature, []).append(i)
    scores = np.empty(len(crystals))
    group_diagnostics = []
    started = perf_counter()
    for ids in groups.values():
        scorer = FixedCellScorer(data, crystals[ids[0]], instrument,
                                background_degree=background_degree, backend=backend,
                                threads=threads, projection=projection, batch_size=batch_size)
        scores[ids] = scorer.score_crystals([crystals[i] for i in ids])
        group_diagnostics.append(dict(scorer.diagnostics, members=len(ids)))
    order = np.argsort(scores, kind='stable')
    denominator = max(float(np.dot(data.intensity/data.sigma, data.intensity/data.sigma)),
                      np.finfo(float).tiny)
    best = float(scores[order[0]])
    ranked = [{'index': int(i), 'name': crystals[i].name or f'candidate_{i}',
               'chi_squared': float(scores[i]), 'delta_chi_squared': float(scores[i]-best),
               'rwp': float(np.sqrt(scores[i]/denominator))} for i in order[:int(keep)]]
    return ranked, {'all_scores': scores, 'n_input': len(crystals), 'n_groups': len(groups),
                    'n_scored': len(crystals), 'group_diagnostics': group_diagnostics,
                    'scoring_seconds_including_group_preparation': perf_counter()-started,
                    'all_candidates_scored': True, 'cell_and_instrument_fixed': True,
                    'background_basis': 'unconstrained Chebyshev',
                    'scale_nonnegative': True, 'likelihood': 'Gaussian with fixed pointwise sigma',
                    'unique_structure_proven': False}
