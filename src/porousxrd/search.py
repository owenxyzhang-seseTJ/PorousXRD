"""Direct-space structure search, rigid fragments and explicit candidate ambiguity.

The native solver requires a cell, composition/fragments and candidate space group.
It does not claim to recover arbitrary unknown connectivity from a powder trace.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from copy import deepcopy
import math
from time import perf_counter
from typing import Callable, Sequence
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation
from scipy.stats import qmc


@dataclass
class Candidate:
    parameters: np.ndarray
    score: float
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return {"parameters": self.parameters.tolist(), "score": float(self.score),
                "metadata": {k: v for k, v in self.metadata.items() if k != "crystal"}}


@dataclass(frozen=True)
class Torsion:
    """Rotate specified atom indices about an internal bond, in radians."""
    axis: tuple[int, int]
    rotating_indices: tuple[int, ...]
    bounds: tuple[float, float] = (-math.pi, math.pi)

    def __post_init__(self):
        if len(self.axis) != 2 or any(not isinstance(i, (int, np.integer)) or i < 0 for i in self.axis):
            raise ValueError("torsion axis must contain two nonnegative integer indices")
        if any(not isinstance(i, (int, np.integer)) or i < 0 for i in self.rotating_indices):
            raise ValueError("torsion rotating indices must be nonnegative integers")
        if len(set(self.rotating_indices)) != len(self.rotating_indices):
            raise ValueError("torsion rotating indices must be unique")
        if len(self.bounds) != 2 or not np.all(np.isfinite(self.bounds)) or self.bounds[0] >= self.bounds[1]:
            raise ValueError("torsion bounds must be finite and increasing")


@dataclass
class RigidFragment:
    elements: Sequence[str]
    cartesian: np.ndarray
    name: str = "fragment"
    occupancy: float = 1.0
    u_iso: float = 0.02
    torsions: list[Torsion] = field(default_factory=list)
    orientable: bool = True
    translation_bounds: tuple[tuple[float, float], ...] = ((0., 1.), (0., 1.), (0., 1.))

    def __post_init__(self):
        self.cartesian = np.asarray(self.cartesian, dtype=float)
        if self.cartesian.shape != (len(self.elements), 3) or len(self.elements) == 0:
            raise ValueError("one Cartesian xyz position is required per fragment element")
        if not np.all(np.isfinite(self.cartesian)):
            raise ValueError("fragment Cartesian positions must be finite")
        self.cartesian = self.cartesian - self.cartesian.mean(axis=0)
        if not np.all(np.isfinite([self.occupancy,self.u_iso])) or not 0 < self.occupancy <= 1 or self.u_iso < 0:
            raise ValueError("invalid fragment occupancy or isotropic displacement")
        if (np.asarray(self.translation_bounds).shape != (3,2) or not np.all(np.isfinite(self.translation_bounds))
                or any(a >= b for a, b in self.translation_bounds)):
            raise ValueError("three increasing fractional translation bounds are required")
        for torsion in self.torsions:
            ids = [*torsion.axis, *torsion.rotating_indices]
            if len(torsion.axis) != 2 or any(i < 0 or i >= len(self.elements) for i in ids):
                raise ValueError("invalid torsion atom indices")
            if torsion.axis[0] == torsion.axis[1] or torsion.bounds[0] >= torsion.bounds[1]:
                raise ValueError("invalid torsion axis or bounds")
            if np.linalg.norm(self.cartesian[torsion.axis[1]] - self.cartesian[torsion.axis[0]]) < 1e-10:
                raise ValueError("torsion axis atoms coincide")

    @property
    def rotates(self):
        return self.orientable and len(self.elements) > 1

    def coordinates(self, torsion_angles=()):
        if len(torsion_angles) != len(self.torsions):
            raise ValueError("one angle is required for each torsion")
        coords = self.cartesian.copy()
        for torsion, angle in zip(self.torsions, torsion_angles):
            first, second = torsion.axis
            origin = coords[first].copy()
            axis = coords[second] - origin
            axis /= np.linalg.norm(axis)
            ids = np.asarray(torsion.rotating_indices, dtype=int)
            coords[ids] = Rotation.from_rotvec(axis * angle).apply(coords[ids] - origin) + origin
        return coords


@dataclass
class FragmentModel:
    """SE(3) poses, selected internal torsions and fixed asymmetric-unit atoms."""
    cell: object
    fragments: list[RigidFragment]
    spacegroup: str = "P 1"
    fixed_atoms: list = field(default_factory=list)
    fix_first_origin: bool = False
    name: str = "direct-space candidate"

    def __post_init__(self):
        if not self.fragments:
            raise ValueError("at least one movable fragment is required")
        if self.fix_first_origin:
            if self.spacegroup.replace(" ", "").lower() != "p1" or self.fixed_atoms:
                raise ValueError("fix_first_origin is valid only for P1 without fixed atoms")

    @property
    def bounds(self):
        bounds = []
        for i, fragment in enumerate(self.fragments):
            if not (i == 0 and self.fix_first_origin):
                bounds.extend(fragment.translation_bounds)
            if fragment.rotates:
                bounds.extend([(-math.pi, math.pi)] * 3)
            bounds.extend(t.bounds for t in fragment.torsions)
        return bounds

    @property
    def parameter_names(self):
        names = []
        for i, fragment in enumerate(self.fragments):
            if not (i == 0 and self.fix_first_origin):
                names.extend(f"{fragment.name}_{i}.t_{axis}" for axis in "xyz")
            if fragment.rotates:
                names.extend(f"{fragment.name}_{i}.rotvec_{axis}" for axis in "xyz")
            names.extend(f"{fragment.name}_{i}.torsion_{j}" for j in range(len(fragment.torsions)))
        return names

    @property
    def periodic_dimensions(self):
        bounds = self.bounds
        return tuple(i for i, name in enumerate(self.parameter_names)
                     if ".t_" in name and np.isclose(bounds[i][1] - bounds[i][0], 1.))

    def decode(self, parameters):
        from porousxrd.crystal import Atom, Crystal
        p = np.asarray(parameters, dtype=float)
        if p.shape != (len(self.bounds),) or not np.isfinite(p).all():
            raise ValueError("parameter vector does not match fragment model")
        atoms = deepcopy(self.fixed_atoms)
        inverse = np.linalg.inv(self.cell.matrix)
        offset = 0
        for i, fragment in enumerate(self.fragments):
            if i == 0 and self.fix_first_origin:
                translation = np.zeros(3)
            else:
                translation = p[offset:offset + 3]; offset += 3
            rotation = None
            if fragment.rotates:
                rotation = Rotation.from_rotvec(p[offset:offset + 3]); offset += 3
            end = offset + len(fragment.torsions)
            cartesian = fragment.coordinates(p[offset:end])
            offset = end
            if rotation is not None:
                cartesian = rotation.apply(cartesian)
            fractional = cartesian @ inverse.T + translation
            for j, (element, frac) in enumerate(zip(fragment.elements, fractional)):
                atoms.append(Atom(element, frac % 1.0, fragment.occupancy, fragment.u_iso,
                                  f"{fragment.name}_{i}_{j}"))
        return Crystal(deepcopy(self.cell), atoms, self.spacegroup, self.name)


def _parameter_distance(a, b, lower, span, periodic_dimensions=()):
    delta = np.abs((a - b) / span)
    if periodic_dimensions:
        ids = np.asarray(periodic_dimensions, dtype=int)
        delta[ids] = np.minimum(delta[ids] % 1.0, 1.0 - delta[ids] % 1.0)
    return float(np.linalg.norm(delta) / math.sqrt(len(delta)))


def search_candidates(objective: Callable, bounds, *, seed=0, n_initial=128,
                      keep=8, maxiter=100, coarse_objective=None,
                      intermediate_objective=None, survivor_fraction=0.25,
                      diversity=0.025, periodic_dimensions=(), polish=True,
                      initial_candidates=None, max_evaluations=None, batch_mode=False):
    """Sobol screening, successive fidelity filtering, DE, then bounded polishing.

    Coarse screening is heuristic and may reject the global optimum. All returned
    scores are re-evaluated with the full objective. ``diversity`` acts in parameter
    space, not crystallographic equivalence space. Inversion-related powder
    solutions are deliberately retained rather than asserted unique.
    """
    start = perf_counter()
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) == 0:
        raise ValueError("bounds must be a nonempty sequence of (lower, upper)")
    if not np.all(np.isfinite(bounds)) or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("bounds must be finite and increasing")
    if n_initial < 5 or keep < 1 or not 0 < survivor_fraction <= 1 or maxiter < 0:
        raise ValueError("invalid search population or budget")
    if max_evaluations is not None and max_evaluations < 5:
        raise ValueError("max_evaluations must be at least five")
    lower, upper = bounds[:, 0], bounds[:, 1]
    span = upper - lower
    n = int(2 ** math.ceil(math.log2(n_initial)))
    samples = qmc.scale(qmc.Sobol(len(bounds), scramble=True, seed=seed).random_base2(int(math.log2(n))), lower, upper)
    if initial_candidates is not None:
        initial = np.asarray(initial_candidates, dtype=float).reshape(-1, len(bounds))
        if np.any(initial < lower) or np.any(initial > upper) or not np.all(np.isfinite(initial)):
            raise ValueError("initial candidates must lie inside bounds")
        samples = np.vstack([initial, samples])
    counts = {"coarse": 0, "intermediate": 0, "full": 0}
    archive = {}
    class BudgetReached(Exception):
        pass
    def evaluate(x, fn, level):
        if level == "full":
            key = np.asarray(x, dtype=np.float64).tobytes()
            if key in archive:
                return archive[key][1]
            if max_evaluations is not None and counts["full"] >= max_evaluations:
                raise BudgetReached()
        value = float(fn(np.asarray(x)))
        counts[level] += 1
        if not np.isfinite(value):
            value = 1e100
        if level == "full":
            archive[key] = (np.asarray(x, dtype=float).copy(), value)
        return value
    def evaluate_many(points, fn, level):
        points = np.asarray(points, dtype=float)
        if not batch_mode or not hasattr(fn, 'evaluate_batch'):
            return np.asarray([evaluate(x, fn, level) for x in points])
        if level != 'full':
            values = np.asarray(fn.evaluate_batch(points), dtype=float)
            if values.shape != (len(points),):
                raise ValueError('batch objective returned an invalid score shape')
            counts[level] += len(points)
            return np.where(np.isfinite(values), values, 1e100)
        missing = {}
        for x in points:
            key = np.asarray(x, dtype=np.float64).tobytes()
            if key not in archive:
                missing.setdefault(key, x.copy())
        remaining = len(missing) if max_evaluations is None else max_evaluations-counts['full']
        scheduled = list(missing.items())[:max(0, remaining)]
        if scheduled:
            values = np.asarray(fn.evaluate_batch(np.asarray([x for _, x in scheduled])), dtype=float)
            if values.shape != (len(scheduled),):
                raise ValueError('batch objective returned an invalid score shape')
            for (key, x), value in zip(scheduled, values):
                archive[key] = (x, float(value) if np.isfinite(value) else 1e100)
            counts['full'] += len(scheduled)
        if len(scheduled) < len(missing):
            raise BudgetReached()
        return np.asarray([archive[np.asarray(x, dtype=np.float64).tobytes()][1] for x in points])
    for fn, level in ((coarse_objective, "coarse"), (intermediate_objective, "intermediate")):
        if fn is not None:
            scores = evaluate_many(samples, fn, level)
            count = max(5, keep * 2, int(math.ceil(len(samples) * survivor_fraction)))
            samples = samples[np.argsort(scores, kind="stable")[:count]]
    budget_exhausted = False
    de_success = False
    try:
        scores = evaluate_many(samples, objective, 'full')
        ranked = samples[np.argsort(scores, kind="stable")]
        # Keep high-scoring proposals and a deterministic spread of the surviving set.
        population_size = min(len(ranked), max(8, 5 * len(bounds)))
        elite = max(4, population_size // 2)
        population = np.vstack([ranked[:elite], ranked[np.linspace(elite, len(ranked) - 1,
                                                                  population_size - elite, dtype=int)]])
        de_objective = ((lambda x: evaluate_many(np.asarray(x).T, objective, 'full')) if batch_mode
                        else (lambda x: evaluate(x, objective, 'full')))
        de = differential_evolution(de_objective, bounds,
                                    init=population, maxiter=maxiter, seed=seed,
                                    polish=False, tol=1e-7, atol=1e-10,
                                    mutation=(0.5, 1.0), recombination=0.8,
                                    updating='deferred' if batch_mode else 'immediate',
                                    vectorized=bool(batch_mode), workers=1)
        de_success = bool(de.success)
        if polish:
            proposals = sorted(archive.values(), key=lambda item: item[1])
            diverse = []
            for x, score in proposals:
                if not diverse or min(_parameter_distance(x, p, lower, span, periodic_dimensions)
                                      for p in diverse) >= diversity:
                    diverse.append(x)
                if len(diverse) >= max(2, keep * 2):
                    break
            for x in diverse:
                local_bounds = bounds.copy()
                periodic = np.asarray(periodic_dimensions, dtype=int)
                if len(periodic):
                    local_bounds[periodic] = np.column_stack((x[periodic] - span[periodic] / 2,
                                                              x[periodic] + span[periodic] / 2))

                def polish_objective(p):
                    if len(periodic):
                        p = p.copy()
                        p[periodic] = (p[periodic] - lower[periodic]) % span[periodic] + lower[periodic]
                    return evaluate(p, objective, "full")

                minimize(polish_objective, x, bounds=local_bounds,
                         method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-12,
                                                   "gtol": 1e-7, "maxls": 30})
    except BudgetReached:
        budget_exhausted = True
    ranked = sorted(archive.values(), key=lambda item: item[1])
    selected = []
    for parameters, score in ranked:
        if score >= 1e99:
            continue
        if not selected or min(_parameter_distance(parameters, c.parameters, lower, span,
                                                    periodic_dimensions) for c in selected) >= diversity:
            selected.append(Candidate(parameters.copy(), score))
        if len(selected) >= keep:
            break
    for candidate in selected:
        candidate.metadata.update({"seed": int(seed), "evaluations": counts.copy(),
                                   "elapsed_seconds": perf_counter() - start,
                                   "de_converged": de_success, "budget_exhausted": budget_exhausted,
                                   "batch_mode": bool(batch_mode),
                                   "de_updating": 'deferred' if batch_mode else 'immediate',
                                   "screening_is_heuristic": coarse_objective is not None or intermediate_objective is not None,
                                   "diversity_metric": "normalized parameter distance"})
    return selected


class PowderObjective:
    """Fixed-cell powder likelihood with cached profiles and analytic projection.

    For each structural candidate only F(hkl) is recomputed. The nonnegative
    single-phase scale and unconstrained Chebyshev background are eliminated
    analytically after orthogonal projection of the background subspace.
    """
    def __init__(self, data, model, instrument, background_degree=3, restraints=None,
                 restraint_weight=1., bin_size=1, reflections=None):
        from porousxrd.diffraction import generate_reflections, profile_matrix, peak_widths
        if background_degree < 0 or background_degree >= len(data.two_theta) - 2:
            raise ValueError("background degree is invalid for data length")
        if not isinstance(bin_size, int) or bin_size < 1 or not np.isfinite(restraint_weight) or restraint_weight < 0:
            raise ValueError("bin size must be a positive integer and restraint weight nonnegative")
        self.data, self.model, self.instrument = data, model, instrument
        self.restraints, self.restraint_weight = restraints, float(restraint_weight)
        width_samples = peak_widths(np.array([data.two_theta[0], (data.two_theta[0] + data.two_theta[-1])/2,
                                             data.two_theta[-1]]), instrument)
        padding = 50. * float(np.max(width_samples)) + abs(instrument.zero)
        self.reflections = reflections if reflections is not None else generate_reflections(
            model.cell, model.spacegroup, instrument.wavelength,
            max(0., float(data.two_theta[0] - padding - instrument.zero)),
            min(179., float(data.two_theta[-1] + padding - instrument.zero)))
        centers = self.reflections.two_theta + instrument.zero
        self.profile = profile_matrix(data.two_theta, centers, peak_widths(self.reflections.two_theta, instrument), instrument.eta)
        mapped = 2. * (data.two_theta - data.two_theta[0]) / (data.two_theta[-1] - data.two_theta[0]) - 1.
        background = np.polynomial.chebyshev.chebvander(mapped, background_degree)
        values = np.asarray(data.intensity)
        variance = np.asarray(data.sigma) ** 2
        if bin_size > 1:
            from scipy.sparse import csr_matrix
            rows = np.arange(len(values)) // bin_size
            aggregator = csr_matrix((np.ones(len(values)), (rows, np.arange(len(values)))),
                                    shape=(int(rows[-1]) + 1, len(values)))
            self.profile = aggregator @ self.profile
            background = aggregator @ background
            values, variance = aggregator @ values, aggregator @ variance
        self.background = np.asarray(background)
        self.sigma = np.sqrt(variance)
        self.observed = values
        self.yw = values / self.sigma
        self.bw = self.background / self.sigma[:, None]
        if len(values) <= background_degree + 2:
            raise ValueError("binning leaves too few points for the background")
        self.q, r = np.linalg.qr(self.bw, mode="reduced")
        if np.linalg.matrix_rank(r) < self.bw.shape[1]:
            raise ValueError("background basis is rank deficient")
        self.background_pinv = np.linalg.pinv(self.bw)
        self.yp = self.yw - self.q @ (self.q.T @ self.yw)
        self.calls = 0
        self.batch_engine = 'reference'
        self.batch_threads = 1
        self.batch_size = 128
        self.batch_scorer = None
        self._batch_signature = None
        self._prepared_physics = (tuple(model.cell.parameters), model.spacegroup,
                                  tuple(getattr(instrument, k) for k in ('wavelength', 'u', 'v', 'w', 'eta', 'zero')))

    def configure_batch(self, engine='auto', *, threads=1, batch_size=128):
        if engine not in ('reference', 'auto', 'numpy', 'numba'):
            raise ValueError('unknown batch engine')
        if isinstance(batch_size, bool) or int(batch_size) != batch_size or not 1 <= batch_size <= 4096:
            raise ValueError('invalid batch size')
        if isinstance(threads, bool) or int(threads) != threads or threads < 1:
            raise ValueError('threads must be a positive integer')
        self.batch_engine, self.batch_threads, self.batch_size = engine, int(threads), int(batch_size)
        self.batch_scorer = None
        self._batch_signature = None
        return self

    def _model_invariants(self):
        fixed = tuple((a.element, a.occupancy, a.u_iso) for a in self.model.fixed_atoms)
        movable = tuple((tuple(f.elements), f.occupancy, f.u_iso) for f in self.model.fragments)
        inst = tuple(getattr(self.instrument, k) for k in ('wavelength', 'u', 'v', 'w', 'eta', 'zero'))
        return tuple(self.model.cell.parameters), self.model.spacegroup, fixed, movable, inst

    def evaluate_batch(self, parameters):
        """Evaluate a population with the same score as ``evaluate``.

        P1 fragments use object-free SE(3) decoding and the prepared FP64 kernel.
        Non-P1 fragment models retain scalar, candidate-specific orbit expansion;
        arbitrary-space-group CIF pools can use ``rank_fixed_candidates``.
        """
        from porousxrd.crystal import _spacegroup
        p = np.asarray(parameters, dtype=float)
        if p.ndim != 2 or p.shape[1] != len(self.model.bounds) or not np.all(np.isfinite(p)):
            raise ValueError('invalid parameter population')
        if len(p) == 0:
            return np.empty(0)
        if self.batch_engine == 'reference' or _spacegroup(self.model.spacegroup).number != 1:
            return np.asarray([self.evaluate(x) for x in p])
        current_physics = (tuple(self.model.cell.parameters), self.model.spacegroup,
                           tuple(getattr(self.instrument, k) for k in ('wavelength', 'u', 'v', 'w', 'eta', 'zero')))
        if current_physics != self._prepared_physics:
            raise ValueError('cell or instrument changed after preparation; create a new PowderObjective')
        from porousxrd.batch import FixedCellScorer, fragment_coordinates_batch
        signature = self._model_invariants()
        if self.batch_scorer is None:
            self.batch_scorer = FixedCellScorer.from_objective(
                self, self.model.decode(p[0]), backend=self.batch_engine,
                threads=self.batch_threads, batch_size=self.batch_size)
            self._batch_signature = signature
        elif signature != self._batch_signature:
            raise ValueError('fixed physics changed after preparation; create a new PowderObjective')
        output = np.empty(len(p))
        for start in range(0, len(p), self.batch_size):
            block = p[start:start+self.batch_size]
            output[start:start+len(block)] = self.batch_scorer.score_positions(
                fragment_coordinates_batch(self.model, block))
            if self.restraints is not None:
                output[start:start+len(block)] += np.asarray([
                    self.restraint_weight*self.restraints.penalty(self.model.decode(x)) for x in block])
        self.calls += len(p)
        return output

    def evaluate(self, parameters, details=False):
        from porousxrd.diffraction import reflection_intensities
        crystal = self.model.decode(parameters)
        intensity = reflection_intensities(crystal, self.reflections)
        signal = np.asarray(self.profile @ intensity).reshape(-1)
        fw = signal / self.sigma
        fp = fw - self.q @ (self.q.T @ fw)
        denominator = float(fp @ fp)
        scale = max(0., float(fp @ self.yp) / denominator) if denominator > np.finfo(float).tiny else 0.
        residual = self.yw - scale * fw
        coefficients = self.background_pinv @ residual
        residual -= self.bw @ coefficients
        data_chi2 = float(residual @ residual)
        penalty = 0. if self.restraints is None else self.restraint_weight * self.restraints.penalty(crystal)
        self.calls += 1
        score = data_chi2 + penalty
        if not details:
            return score
        background = self.background @ coefficients
        calculated = scale * signal + background
        return {"score": score, "data_chi2": data_chi2, "restraint_penalty": penalty,
                "scale": scale, "background": coefficients.tolist(), "crystal": crystal,
                "rwp": float(np.sqrt(data_chi2 / max(float(self.yw @ self.yw), np.finfo(float).tiny))),
                "calculated": calculated.tolist(),
                "background_basis": "unconstrained Chebyshev (screening objective)",
                "minimum_background": float(np.min(background)),
                "background_nonnegative": bool(np.all(background >= -1e-10)),
                "calculated_nonnegative": bool(np.all(calculated >= -1e-10))}

    def __call__(self, parameters):
        if self.batch_engine != 'reference':
            return float(self.evaluate_batch(np.asarray(parameters, dtype=float)[None, :])[0])
        return self.evaluate(parameters)


def solve_structure(data, model, instrument, *, background_degree=3, restraints=None,
                    restraint_weight=1., coarse_bin=4, seed=0, n_initial=128,
                    keep=6, maxiter=100, max_evaluations=None, initial_candidates=None,
                    batch_engine='reference', threads=1, batch_size=128, periodic_polish=False):
    """Known-cell, known-fragment direct-space search returning competing models."""
    full = PowderObjective(data, model, instrument, background_degree, restraints, restraint_weight)
    coarse = None if coarse_bin <= 1 else PowderObjective(
        data, model, instrument, background_degree, restraints, restraint_weight,
        bin_size=coarse_bin, reflections=full.reflections)
    full.configure_batch(batch_engine, threads=threads, batch_size=batch_size)
    if coarse is not None:
        coarse.configure_batch(batch_engine, threads=threads, batch_size=batch_size)
    if not model.bounds:
        detail = full.evaluate(np.array([]), details=True)
        return [Candidate(np.array([]), detail.pop("score"), detail)]
    candidates = search_candidates(full, model.bounds, seed=seed, n_initial=n_initial,
                                   keep=keep, maxiter=maxiter, coarse_objective=coarse,
                                   max_evaluations=max_evaluations,
                                   initial_candidates=initial_candidates,
                                   periodic_dimensions=model.periodic_dimensions if periodic_polish else (),
                                   batch_mode=batch_engine != 'reference')
    optimizer_full_evaluations = full.calls
    final_rescore_evaluations = len(candidates)
    for candidate in candidates:
        details = full.evaluate(candidate.parameters, details=True)
        candidate.score = details.pop("score")
        candidate.metadata.update(details)
        candidate.metadata.update({"problem": "known-cell known-fragment direct-space solution",
                                   "parameter_names": model.parameter_names,
                                   "number_reflections": len(full.reflections),
                                   "profile_matrix_cached": True,
                                   "batch_engine_requested": batch_engine,
                                   "batch_scoring": None if full.batch_scorer is None else full.batch_scorer.diagnostics,
                                   "final_score_recomputed_by_scalar_reference": True,
                                   "final_reference_rescore_evaluations": final_rescore_evaluations,
                                   "total_full_evaluations": optimizer_full_evaluations + final_rescore_evaluations,
                                   "unique_structure_proven": False})
    return sorted(candidates, key=lambda c: c.score)
