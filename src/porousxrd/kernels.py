"""Bounded-memory FP64 scattering kernels for fixed-cell candidate batches.

This module accepts ALREADY EXPANDED full-cell atomic positions. It performs no
space-group expansion, special-position merging, Friedel multiplication, LP,
profile convolution or scale/background fit. A candidate that changes the cell,
site count/order, elements, occupancies or Uiso requires a new ScatteringPlan.

For every candidate b and supplied integer h:
  F[b,h] = sum_j occ_j f0_j(s_h²) exp(-8*pi²*U_j*s_h²)
                    exp(2*pi*i*h.dot(frac[b,j])).
The mathematical F000 is supported; a powder reflection generator must omit it.
"""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import blake2b
import math
from numbers import Integral
import numpy as np

from porousxrd.crystal import Cell, _gemmi
from porousxrd.diffraction import atomic_form_factor

try:
    import numba as _numba
except ImportError:  # The NumPy implementation remains available without Numba.
    _numba = None

_TWO_PI = 2.0 * math.pi


def _freeze(values, dtype):
    """An owned immutable byte-backed copy, not just a write-protected view."""
    array = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _real_array(values, name, ndim=None):
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued.")
    try:
        array = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real finite numbers.") from exc
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numbers.")
    return array


def _integer_budget(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


if _numba is not None:
    @_numba.njit(cache=True, inline="always", fastmath=False)
    def _sum_one_numba(positions, hkl, weights, groups, candidate, reflection):
        # Independent deterministic FP64 reductions; parallelism is only over
        # (candidate, reflection), never over atoms within one amplitude.
        real = 0.0
        imag = 0.0
        real_correction = 0.0
        imag_correction = 0.0
        h0 = hkl[reflection, 0]
        h1 = hkl[reflection, 1]
        h2 = hkl[reflection, 2]
        for atom in range(positions.shape[1]):
            weight = weights[reflection, groups[atom]]
            if weight == 0.0:
                continue
            phase = _TWO_PI * (h0 * positions[candidate, atom, 0]
                               + h1 * positions[candidate, atom, 1]
                               + h2 * positions[candidate, atom, 2])
            # Kahan compensation preserves weak cancellation without fastmath
            # reassociation or a lower-precision transcendental path.
            vr = weight * math.cos(phase) - real_correction
            tr = real + vr
            real_correction = (tr - real) - vr
            real = tr
            vi = weight * math.sin(phase) - imag_correction
            ti = imag + vi
            imag_correction = (ti - imag) - vi
            imag = ti
        return real, imag

    @_numba.njit(cache=True, parallel=True, fastmath=False)
    def _amplitudes_numba(positions, hkl, weights, groups, output, batch_offset, reflection_offset):
        nref = hkl.shape[0]
        for task in _numba.prange(positions.shape[0] * nref):
            b = task // nref
            h = task - b * nref
            real, imag = _sum_one_numba(positions, hkl, weights, groups, b, h)
            output[batch_offset+b, reflection_offset+h] = complex(real, imag)

    @_numba.njit(cache=True, parallel=True, fastmath=False)
    def _intensities_numba(positions, hkl, weights, groups, output, batch_offset, reflection_offset):
        nref = hkl.shape[0]
        for task in _numba.prange(positions.shape[0] * nref):
            b = task // nref
            h = task - b * nref
            real, imag = _sum_one_numba(positions, hkl, weights, groups, b, h)
            output[batch_offset+b, reflection_offset+h] = real*real + imag*imag
else:
    _amplitudes_numba = None
    _intensities_numba = None


@contextmanager
def _thread_mask(threads):
    """Restore the caller's Numba worker mask, including exceptional exits."""
    if threads is None:
        yield
        return
    if threads > _numba.config.NUMBA_NUM_THREADS:
        raise ValueError(f"threads={threads} exceeds Numba's configured maximum {_numba.config.NUMBA_NUM_THREADS}.")
    previous = _numba.get_num_threads()
    _numba.set_num_threads(threads)
    try:
        yield
    finally:
        _numba.set_num_threads(previous)


def _numpy_tile(positions, hkl, weights, groups, output, batch_offset,
                reflection_offset, atom_block, intensity):
    """One-candidate reference blocks; no B x H x N tensor and no BLAS calls."""
    nref = len(hkl)
    for b in range(len(positions)):
        real = np.zeros(nref, dtype=np.float64)
        imag = np.zeros(nref, dtype=np.float64)
        for start in range(0, positions.shape[1], atom_block):
            stop = min(positions.shape[1], start+atom_block)
            xyz = positions[b, start:stop]
            phase = hkl[:, 0, None] * xyz[None, :, 0]
            phase += hkl[:, 1, None] * xyz[None, :, 1]
            phase += hkl[:, 2, None] * xyz[None, :, 2]
            phase *= _TWO_PI
            atom_weights = weights[:, groups[start:stop]]
            values = np.cos(phase)
            values *= atom_weights
            real += np.sum(values, axis=1, dtype=np.float64)
            np.sin(phase, out=values)
            values *= atom_weights
            imag += np.sum(values, axis=1, dtype=np.float64)
        if intensity:
            output[batch_offset+b, reflection_offset:reflection_offset+nref] = real*real + imag*imag
        else:
            output[batch_offset+b, reflection_offset:reflection_offset+nref] = real + 1j*imag


class ScatteringPlan:
    """Frozen scattering invariants shared by full-cell candidate positions.

    Parameters are copied. Exactly equal (element, Uiso, occupancy) tuples share
    one weight column. If H*G weights exceed max_cache_bytes, weights are generated
    one reflection block at a time and reused for every candidate in that block.

    max_work_bytes bounds explicitly allocated kernel scratch, independently of
    the caller-owned input and returned output. max_output_bytes rejects oversized
    B*H results with a request to stream smaller candidate batches. Numba/LLVM's
    runtime, immutable plan arrays and cached weights are separate allocations.
    NumPy may allocate small ufunc bookkeeping buffers beyond this estimate.

    Threads only controls a temporary Numba worker mask. No process-wide BLAS,
    OpenMP environment or other library setting is changed. NumPy uses the same
    signature but does not change thread settings or call BLAS.
    """

    def __init__(self, cell, hkl, elements, occupancies, u_iso, *,
                 max_cache_bytes=64*1024**2, max_work_bytes=64*1024**2,
                 max_output_bytes=512*1024**2):
        if not isinstance(cell, Cell):
            raise TypeError("cell must be a porousxrd.crystal.Cell.")
        cell_copy = Cell(*cell.parameters)
        indices = _real_array(hkl, 'hkl', ndim=2)
        if indices.shape[1] != 3 or np.any(indices != np.rint(indices)):
            raise ValueError("hkl must contain exact integers with shape (H,3).")
        if np.any(np.abs(indices) > np.iinfo(np.int32).max):
            raise ValueError("Miller indices exceed the supported signed 32-bit magnitude.")
        try:
            source_elements = tuple(elements)
        except TypeError as exc:
            raise ValueError("elements must be an ordered sequence of element symbols.") from exc
        normalized = []
        for symbol in source_elements:
            try:
                element = _gemmi().Element(str(symbol))
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"Unsupported element {symbol!r}.") from exc
            if element.atomic_number == 0 or element.it92 is None:
                raise ValueError(f"No neutral IT92 X-ray factor for {symbol!r}.")
            normalized.append(element.name)
        occ = _real_array(occupancies, 'occupancies', ndim=1)
        u = _real_array(u_iso, 'u_iso', ndim=1)
        if len(occ) != len(normalized) or len(u) != len(normalized):
            raise ValueError("elements, occupancies and u_iso must have identical site counts.")
        if np.any(occ < 0) or np.any(occ > 1):
            raise ValueError("occupancies must lie in [0,1].")
        if np.any(u < 0):
            raise ValueError("u_iso must be nonnegative in angstrom squared.")
        self._max_cache_bytes = _integer_budget(max_cache_bytes, 'max_cache_bytes')
        self._max_work_bytes = _integer_budget(max_work_bytes, 'max_work_bytes', 4096)
        self._max_output_bytes = _integer_budget(max_output_bytes, 'max_output_bytes', 1)
        self._cell_parameters = tuple(float(v) for v in cell_copy.parameters)
        self._hkl = _freeze(indices, np.int64)
        self._elements = tuple(normalized)
        self._occupancies = _freeze(occ, np.float64)
        self._u_iso = _freeze(u, np.float64)
        try:
            metric = cell_copy.reciprocal_metric
            s2 = np.einsum('ni,ij,nj->n', indices, metric, indices)/4.0
        except np.linalg.LinAlgError as exc:
            raise ValueError("The reciprocal cell metric cannot be evaluated.") from exc
        if not np.all(np.isfinite(s2)) or np.any(s2 < 0):
            raise ValueError("The reciprocal scattering lengths must be finite and nonnegative.")
        self._s2 = _freeze(s2, np.float64)
        groups = []
        group_index = []
        known = {}
        for symbol, occupancy, adp in zip(self._elements, occ, u):
            key = (symbol, float(adp), float(occupancy))
            if key not in known:
                known[key] = len(groups)
                groups.append(key)
            group_index.append(known[key])
        self._weight_groups = tuple(groups)
        self._group_index = _freeze(group_index, np.int32)
        need = self.n_reflections * self.n_weight_groups * np.dtype(np.float64).itemsize
        if need <= self._max_cache_bytes:
            self._cached_weights = _freeze(self._make_weights(0, self.n_reflections), np.float64)
        else:
            self._cached_weights = None
        digest = blake2b(np.asarray(self._cell_parameters, dtype='<f8').tobytes(), digest_size=32)
        for array in (self._hkl, self._occupancies, self._u_iso):
            digest.update(array.tobytes())
        digest.update('\0'.join(self._elements).encode('ascii'))
        self._fingerprint = digest.hexdigest()

    @property
    def cell(self):
        return Cell(*self._cell_parameters)

    @property
    def hkl(self):
        return self._hkl

    @property
    def elements(self):
        return self._elements

    @property
    def occupancies(self):
        return self._occupancies

    @property
    def u_iso(self):
        return self._u_iso

    @property
    def n_atoms(self):
        return len(self._elements)

    @property
    def n_reflections(self):
        return len(self._hkl)

    @property
    def n_weight_groups(self):
        return len(self._weight_groups)

    @property
    def fingerprint(self):
        return self._fingerprint

    @property
    def diagnostics(self):
        return {'n_reflections': self.n_reflections, 'n_atoms': self.n_atoms,
                'n_weight_groups': self.n_weight_groups,
                'weight_cache_bytes': 0 if self._cached_weights is None else self._cached_weights.nbytes,
                'weight_storage': 'reflection_blocks' if self._cached_weights is None else 'cached_group_weights',
                'available_backends': {'numpy': True, 'numba': _numba is not None},
                'dtype': 'float64 / complex128', 'numba_fastmath': False,
                'numba_reduction': 'serial compensated FP64 per candidate/reflection',
                'max_cache_bytes': self._max_cache_bytes, 'max_work_bytes': self._max_work_bytes,
                'max_output_bytes': self._max_output_bytes,
                'position_convention': 'already expanded full-cell fractional coordinates',
                'intensity_convention': 'abs(F)**2; no multiplicity, LP, phase scale or profile',
                'fingerprint': self._fingerprint}

    def _make_weights(self, start, stop):
        s2 = self._s2[start:stop]
        out = np.empty((len(s2), self.n_weight_groups), dtype=np.float64)
        for j, (symbol, u, occupancy) in enumerate(self._weight_groups):
            out[:, j] = occupancy * atomic_form_factor(symbol, s2) * np.exp(-8*np.pi**2*u*s2)
        if not np.all(np.isfinite(out)):
            raise ValueError("The scattering weight table contains nonfinite values.")
        out.flags.writeable = False
        return out

    def _block_sizes(self, batch_count):
        # Half the explicit scratch budget for wrapped candidate positions;
        # half for one weight table plus NumPy's one-candidate H x atom block.
        position_per_candidate = 32 * max(1, self.n_atoms)
        position_budget = self._max_work_bytes // 2
        if position_per_candidate > position_budget:
            raise MemoryError("max_work_bytes cannot hold one atomic position block; increase it or split the physical model.")
        batches = max(1, min(batch_count, 64, position_budget // position_per_candidate))
        atoms = max(1, min(self.n_atoms, 256))
        weight_row = 8 * self.n_weight_groups
        while atoms > 1 and weight_row + 48*atoms + 128 > self._max_work_bytes//2:
            atoms //= 2
        per_reflection = weight_row + 48*atoms + 128
        if per_reflection > self._max_work_bytes//2:
            raise MemoryError("max_work_bytes cannot hold one grouped weight row and atom tile.")
        reflections = max(1, min(self.n_reflections, 2048, (self._max_work_bytes//2)//per_reflection))
        return batches, reflections, atoms

    @staticmethod
    def _position_array(positions, n_atoms):
        array = np.asarray(positions)
        if array.ndim != 3 or array.shape[1:] != (n_atoms, 3):
            raise ValueError(f"positions must have shape (B,{n_atoms},3).")
        if np.iscomplexobj(array):
            raise ValueError("positions must be real fractional coordinates.")
        if array.dtype.kind not in 'buif':
            raise ValueError("positions must have a real numeric dtype.")
        return array

    def _evaluate(self, positions, backend, threads, intensity):
        if backend not in ('auto', 'numpy', 'numba'):
            raise ValueError("backend must be 'auto', 'numpy' or 'numba'.")
        if threads is not None:
            threads = _integer_budget(threads, 'threads', 1)
        backend = ('numba' if _numba is not None else 'numpy') if backend == 'auto' else backend
        if backend == 'numba' and _numba is None:
            raise ImportError("The numba backend is unavailable; install the optional Numba dependency or use backend='numpy'.")
        if backend == 'numba' and threads is not None and threads > _numba.config.NUMBA_NUM_THREADS:
            raise ValueError(f"threads={threads} exceeds Numba's configured maximum {_numba.config.NUMBA_NUM_THREADS}.")
        raw = self._position_array(positions, self.n_atoms)
        dtype = np.float64 if intensity else np.complex128
        shape = (raw.shape[0], self.n_reflections)
        output_bytes = math.prod(shape) * np.dtype(dtype).itemsize
        if output_bytes > self._max_output_bytes:
            raise MemoryError(f"Requested result needs {output_bytes} bytes, exceeding max_output_bytes={self._max_output_bytes}; stream smaller candidate batches.")
        output = np.zeros(shape, dtype=dtype)
        # Even an empty reflection set must not hide NaN/Inf input coordinates.
        if raw.shape[0] == 0 or self.n_reflections == 0 or self.n_atoms == 0:
            # Buffered iteration also handles a non-contiguous or wider-float
            # input without allocating a full B*N*3 conversion/boolean array.
            iterator = np.nditer(raw, flags=['external_loop','buffered','zerosize_ok'],
                                 op_flags=['readonly'], op_dtypes=[np.float64],
                                 casting='unsafe', buffersize=max(1,self._max_work_bytes//16))
            for values in iterator:
                if not np.all(np.isfinite(values)):
                    raise ValueError("positions must contain only finite coordinates.")
            return output
        bsize, hsize, asize = self._block_sizes(len(raw))
        manager = _thread_mask(threads) if backend == 'numba' else _thread_mask(None)
        with manager:
            for hs in range(0, self.n_reflections, hsize):
                he = min(self.n_reflections, hs+hsize)
                hk = self._hkl[hs:he]
                weights = self._make_weights(hs, he) if self._cached_weights is None else self._cached_weights[hs:he]
                for bs in range(0, len(raw), bsize):
                    be = min(len(raw), bs+bsize)
                    # Copy exactly one bounded candidate block; periodic wrapping
                    # occurs once per block, not once per atom/reflection task.
                    p = np.array(raw[bs:be], dtype=np.float64, order='C', copy=True)
                    if not np.all(np.isfinite(p)):
                        raise ValueError("positions must contain only finite coordinates.")
                    np.remainder(p, 1.0, out=p)
                    if backend == 'numba':
                        kernel = _intensities_numba if intensity else _amplitudes_numba
                        kernel(p, hk, weights, self._group_index, output, bs, hs)
                    else:
                        _numpy_tile(p, hk, weights, self._group_index, output, bs, hs, asize, intensity)
        return output

    def amplitudes(self, positions, backend='auto', threads=None):
        """Return complex128 array (B,H); no symmetry or geometry factors added."""
        return self._evaluate(positions, backend, threads, False)

    def intensities(self, positions, backend='auto', threads=None):
        """Return float64 abs(F)**2 directly, without a full complex output array."""
        return self._evaluate(positions, backend, threads, True)
