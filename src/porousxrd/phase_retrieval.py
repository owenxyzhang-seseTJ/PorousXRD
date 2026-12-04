"""Basic real-density charge flipping from indexed scalar amplitudes.

This module implements a P1 Fourier-grid phase-retrieval experiment. It does not
perform powder overlap repartitioning, histogram matching, atom assignment,
space-group determination or chemical validation. A small amplitude residual is
not proof that a recovered density corresponds to a unique crystal structure.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
from scipy.ndimage import maximum_filter


@dataclass
class PhaseRetrievalResult:
    density: np.ndarray
    amplitude_residual: float
    history: np.ndarray
    seed: int
    metadata: dict = field(default_factory=dict)

    def to_dict(self, include_density=False):
        result = {"amplitude_residual": self.amplitude_residual, "seed": self.seed,
                  "grid_shape": list(self.density.shape), "history": self.history.tolist(),
                  "metadata": self.metadata}
        if include_density:
            result["density"] = self.density.tolist()
        return result


def _amplitude_arrays(hkl, amplitudes, shape):
    hkl = np.asarray(hkl)
    amplitude = np.asarray(amplitudes, dtype=float)
    if hkl.ndim != 2 or hkl.shape[1] != 3 or amplitude.shape != (len(hkl),) or len(hkl) < 3:
        raise ValueError("at least three indexed amplitudes, hkl shape (N,3), are required")
    if not np.all(np.isfinite(hkl)) or not np.all(hkl == np.rint(hkl)):
        raise ValueError("Miller indices must be finite integers")
    if np.any(np.abs(hkl) > 2_147_483_647):
        raise ValueError("Miller indices exceed the supported integer range")
    hkl = hkl.astype(int)
    if not np.all(np.isfinite(amplitude)) or np.any(amplitude < 0) or not np.any(amplitude > 0):
        raise ValueError("amplitudes must be finite, nonnegative and not all zero")
    if shape is None:
        shape = tuple(int(max(9, 2*np.max(np.abs(hkl[:, i]))+3)) for i in range(3))
    if any(not np.isfinite(v) or int(v) != v for v in shape):
        raise ValueError("grid_shape must contain finite integers")
    shape = tuple(int(v) for v in shape)
    if len(shape) != 3 or min(shape) < 3 or any(v % 2 == 0 for v in shape):
        raise ValueError("grid_shape must contain three odd integers >=3 to avoid Nyquist aliases")
    if math.prod(shape) > 16_777_216:
        raise ValueError("phase-retrieval grid exceeds 16M voxel memory guard")
    if np.any(np.abs(hkl) >= np.asarray(shape)/2.):
        raise ValueError("Miller indices exceed the unaliased Fourier grid")
    target = np.zeros(shape, dtype=float)
    mask = np.zeros(shape, dtype=bool)
    for h, a in zip(hkl, amplitude):
        for sign in (1, -1):
            idx = tuple((sign*h) % np.asarray(shape))
            if mask[idx] and not np.isclose(target[idx], a, rtol=1e-5, atol=1e-10):
                raise ValueError("duplicate/Friedel amplitudes disagree; merge experimental observations explicitly")
            target[idx] = a
            mask[idx] = True
    return target, mask, shape


def charge_flip(hkl, amplitudes, *, grid_shape=None, n_iterations=1000, n_starts=4,
                delta_sigma=1.1, seed=0, missing="zero", f000=None,
                cleanup_cycles=10, convergence_tolerance=0.05):
    """Return independent charge-flipping runs ranked by pre-projection residual.

    delta = delta_sigma * std(rho) is recomputed in every iteration. Below delta
    the density sign is reversed. Observed Fourier moduli are imposed, Friedel
    conjugacy is maintained, and F000 is free unless supplied. Unmeasured Fourier
    values are either set to zero or left free, as explicitly selected by
    ``missing``. Returned residual is evaluated on the final density before any
    amplitude projection, avoiding a tautological zero goodness-of-fit.
    """
    if (n_iterations < 1 or n_starts < 1 or not np.isfinite(delta_sigma) or delta_sigma <= 0 or cleanup_cycles < 0
            or not np.isfinite(convergence_tolerance) or convergence_tolerance <= 0):
        raise ValueError("iteration budgets and density threshold must be positive")
    if missing not in ("zero", "free"):
        raise ValueError("missing must be 'zero' or 'free'")
    if f000 is not None and (not np.isfinite(f000) or f000 < 0):
        raise ValueError("f000 must be finite and nonnegative")
    target, mask, shape = _amplitude_arrays(hkl, amplitudes, grid_shape)
    if mask[(0,0,0)]:
        if f000 is not None and not np.isclose(f000, target[(0,0,0)]):
            raise ValueError("f000 disagrees with the supplied (000) amplitude")
        f000 = float(target[(0,0,0)])
    mask[(0,0,0)] = False
    normalization = float(np.sum(target[mask]))
    if normalization <= 0:
        raise ValueError("at least one nonzero non-origin reflection is required")
    all_results = []
    for run in range(n_starts):
        rng = np.random.default_rng(seed+run)
        # The Fourier transform of a real random map supplies exactly Hermitian phases.
        random_fourier = np.fft.fftn(rng.standard_normal(shape))
        phases = np.exp(1j*np.angle(random_fourier))
        fourier = target * phases
        fourier[(0,0,0)] = 0. if f000 is None else f000
        density = np.fft.ifftn(fourier).real
        best_density = density.copy()
        best_residual = np.inf
        history = []
        def constrain(f):
            result = np.zeros(shape, dtype=complex) if missing == "zero" else f.copy()
            result[mask] = target[mask] * np.exp(1j*np.angle(f[mask]))
            result[(0,0,0)] = f[(0,0,0)].real if f000 is None else f000
            return result
        for iteration in range(n_iterations):
            delta = delta_sigma * float(np.std(density))
            modified = np.where(density >= delta, density, -density)
            trial = np.fft.fftn(modified)
            residual = float(np.sum(np.abs(np.abs(trial[mask])-target[mask])) / normalization)
            history.append([iteration, residual, float(delta)])
            if residual < best_residual:
                best_residual = residual
                best_density = modified.copy()
            density = np.fft.ifftn(constrain(trial)).real
        density = np.fft.ifftn(constrain(np.fft.fftn(best_density))).real
        for _ in range(cleanup_cycles):
            delta = delta_sigma * float(np.std(density))
            modified = np.where(density >= delta, density, 0.)
            density = np.fft.ifftn(constrain(np.fft.fftn(modified))).real
        # Report the real-space model before another modulus enforcement.
        if cleanup_cycles:
            density = np.where(density >= delta_sigma*float(np.std(density)), density, 0.)
        final_amplitudes = np.abs(np.fft.fftn(density))
        final_residual = float(np.sum(np.abs(final_amplitudes[mask]-target[mask]))/normalization)
        all_results.append(PhaseRetrievalResult(density, final_residual, np.asarray(history), seed+run,
                          {"algorithm": "basic charge flipping with low-density-elimination cleanup",
                           "iterations": int(n_iterations), "cleanup_cycles": int(cleanup_cycles),
                           "delta_sigma": float(delta_sigma), "best_iteration_residual": best_residual,
                           "missing_reflections": missing, "number_observed_with_friedel": int(np.sum(mask)),
                           "grid_observation_fraction": float(np.sum(mask)/(np.prod(shape)-1)),
                           "f000_fixed": f000 is not None, "total_density": float(np.sum(density)),
                           "residual_before_amplitude_projection": True,
                           "threshold_met": final_residual < convergence_tolerance,
                           "spacegroup_constraint": "P1 real density/Friedel conjugacy",
                           "powder_overlap_repartitioning": False,
                           "unique_structure_proven": False,
                           "density_units": "scattering amplitude per voxel under NumPy FFT normalization"}))
    return sorted(all_results, key=lambda result: result.amplitude_residual)


def density_peaks(density, *, number=20, minimum_separation_voxels=2, relative_threshold=0.1):
    """Return periodic grid-local maxima as fractional positions, without atom typing."""
    values = np.asarray(density, dtype=float)
    if values.ndim != 3 or not np.all(np.isfinite(values)) or number < 1 or minimum_separation_voxels < 1:
        raise ValueError("finite 3D density and positive peak settings are required")
    if not 0 <= relative_threshold <= 1:
        raise ValueError("relative_threshold must lie in [0,1]")
    maximum = float(np.max(values))
    if maximum <= 0:
        return []
    local = maximum_filter(values, size=2*minimum_separation_voxels+1, mode="wrap")
    points = np.argwhere((values == local) & (values >= maximum*relative_threshold))
    points = sorted(points, key=lambda point: values[tuple(point)], reverse=True)
    output = []
    shape = np.asarray(values.shape)
    for point in points:
        if any(np.linalg.norm(np.minimum(np.abs(point-np.asarray(p["grid_index"])),
                                         shape-np.abs(point-np.asarray(p["grid_index"])))) < minimum_separation_voxels
               for p in output):
            continue
        output.append({"grid_index": point.tolist(), "fractional": (point/shape).tolist(),
                       "height": float(values[tuple(point)]), "element": None})
        if len(output) >= number:
            break
    return output
