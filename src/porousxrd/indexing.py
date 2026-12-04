"""Bounded reciprocal-metric indexing with impurity-aware candidate ranking.

Five crystal systems are implemented. This is a stochastic candidate generator,
not an exhaustive proof of a unique indexing or space group. Triclinic indexing
is deliberately not advertised. Input peak positions must be calibrated 2theta.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from itertools import product, combinations_with_replacement
import math
import numpy as np
from scipy.optimize import differential_evolution, least_squares, linear_sum_assignment
from scipy.signal import find_peaks
from scipy.stats import qmc


@dataclass
class IndexedCell:
    cell: object
    system: str
    centering: str
    score: float
    matched_hkl: list[tuple[int, int, int] | None]
    residual_two_theta: np.ndarray
    indexed_fraction: float
    figure_of_merit_mn: float | None
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return {"cell": {k: float(getattr(self.cell, k)) for k in ("a", "b", "c", "alpha", "beta", "gamma")},
                "system": self.system, "centering": self.centering, "score": float(self.score),
                "matched_hkl": self.matched_hkl, "residual_two_theta": [float(v) if np.isfinite(v) else None for v in self.residual_two_theta],
                "indexed_fraction": self.indexed_fraction, "figure_of_merit_mn": self.figure_of_merit_mn,
                "metadata": self.metadata}


def extract_peaks(data, *, prominence=None, distance_points=3, maximum=40):
    """Find unsmoothed local maxima; return positions and scipy peak diagnostics.

    No background subtraction, smoothing or Kalpha2 stripping is performed.
    The caller controls prominence in the original intensity units.
    """
    if prominence is None:
        prominence = 5. * float(np.median(data.sigma))
    if prominence <= 0 or distance_points < 1 or maximum < 1:
        raise ValueError("invalid peak detection settings")
    indices, properties = find_peaks(data.intensity, prominence=prominence, distance=distance_points)
    if len(indices) > maximum:
        selected = np.argsort(properties["prominences"])[-maximum:]
        selected = selected[np.argsort(indices[selected])]
        indices = indices[selected]
        properties = {key: np.asarray(value)[selected] for key, value in properties.items()}
    return np.asarray(data.two_theta)[indices], {"indices": indices, **properties,
                                               "prominence_threshold": float(prominence),
                                               "preprocessing": "none"}


def _cell_parameters(system, p):
    if system == "cubic":
        return (p[0], p[0], p[0], 90., 90., 90.)
    if system == "tetragonal":
        return (p[0], p[0], p[1], 90., 90., 90.)
    if system == "hexagonal":
        return (p[0], p[0], p[1], 90., 90., 120.)
    if system == "orthorhombic":
        return (*p[:3], 90., 90., 90.)
    if system == "monoclinic":
        return (p[0], p[1], p[2], 90., p[3], 90.)
    raise ValueError(f"unsupported native indexing crystal system: {system}")


def _metric_vector(system, p):
    if system == "cubic":
        return np.asarray([1. / p[0] ** 2])
    if system in ("tetragonal", "hexagonal"):
        return 1. / np.asarray(p[:2]) ** 2
    if system == "orthorhombic":
        return 1. / np.asarray(p[:3]) ** 2
    beta = np.radians(p[3]); sine2 = np.sin(beta) ** 2
    return np.asarray([1. / (p[0] ** 2 * sine2), 1. / p[1] ** 2,
                       1. / (p[2] ** 2 * sine2), -np.cos(beta) / (p[0] * p[2] * sine2)])


def _parameters_from_metric(system, metric):
    metric = np.asarray(metric)
    if system != "monoclinic":
        if np.any(metric <= 0):
            return None
        return 1. / np.sqrt(metric)
    a, b, c, d = metric
    if min(a, b, c) <= 0 or a * c - d * d <= 0:
        return None
    cosine = -d / np.sqrt(a * c)
    sine2 = 1. - cosine ** 2
    return np.asarray([1. / np.sqrt(a * sine2), 1. / np.sqrt(b),
                       1. / np.sqrt(c * sine2), np.degrees(np.arccos(cosine))])


def _rows_for_system(system, centering, hmax, qmax, maximum_length, max_reflections):
    if system == "hexagonal" and centering != "P":
        # A hexagonal metric alone does not license rotational reduction of a
        # non-primitive centering condition: e.g. (1,-1,0) may be allowed while
        # the positive-index representative (1,0,0) is extinct.
        hkl = np.asarray(list(product(range(-hmax,hmax + 1), repeat=3)), dtype=int)
    elif system == "monoclinic":
        hkl = np.asarray(list(product(range(hmax + 1), range(hmax + 1), range(-hmax, hmax + 1))), dtype=int)
    else:
        hkl = np.asarray(list(product(range(hmax + 1), repeat=3)), dtype=int)
    hkl = hkl[np.any(hkl != 0, axis=1)]
    h, k, l = hkl.T
    if centering == "I": mask = (h + k + l) % 2 == 0
    elif centering == "F": mask = ((h - k) % 2 == 0) & ((k - l) % 2 == 0)
    elif centering == "C": mask = (h + k) % 2 == 0
    elif centering == "A": mask = (k + l) % 2 == 0
    elif centering == "B": mask = (h + l) % 2 == 0
    elif centering == "R": mask = (-h + k + l) % 3 == 0
    elif centering == "P": mask = np.ones(len(hkl), dtype=bool)
    else: raise ValueError(f"unsupported lattice centering: {centering}")
    hkl = hkl[mask]; h, k, l = hkl.T
    if system == "cubic": rows = (h*h + k*k + l*l)[:, None]
    elif system == "tetragonal": rows = np.column_stack([h*h + k*k, l*l])
    elif system == "hexagonal": rows = np.column_stack([4./3. * (h*h + h*k + k*k), l*l])
    elif system == "orthorhombic": rows = hkl ** 2
    else: rows = np.column_stack([h*h, k*k, l*l, 2*h*l])
    rows, selected = np.unique(rows, axis=0, return_index=True)
    hkl = hkl[selected]
    optimistic_q = (np.sum(rows, axis=1) / maximum_length ** 2 if system != "monoclinic"
                    else np.sum(hkl ** 2, axis=1) / (3. * maximum_length ** 2))
    keep = optimistic_q <= qmax * 1.05
    rows, hkl = rows[keep], hkl[keep]
    if len(rows) > max_reflections:
        raise ValueError("indexing exceeds max_reflections; narrow cell bounds or angular range")
    return np.asarray(rows, dtype=float), hkl


def _unique_lines(qvalues, hkls, qmax):
    valid = (qvalues > 1e-14) & (qvalues <= qmax * 1.03)
    qv, h = qvalues[valid], hkls[valid]
    order = np.argsort(qv); qv, h = qv[order], h[order]
    if len(qv) == 0:
        return qv, h
    # Merge only mathematical degeneracies, not experimentally unresolved peaks.
    unique = np.r_[True, np.diff(qv) > 1e-9 * max(1., qmax)]
    return qv[unique], h[unique]


def index_peaks(two_theta, wavelength, *, systems=("cubic", "tetragonal", "orthorhombic", "hexagonal"),
                centerings=("P",), length_bounds=(3., 60.), beta_bounds=(70., 120.),
                tolerance=0.04, allowed_impurities=1, maxiter=100, n_initial=128,
                n_metric_proposals=2500, keep=8, seed=0, max_reflections=200000,
                density_penalty=0.015, zero=0., volume_bounds=None, max_lines_per_peak=None):
    """Generate and refine bounded indexing hypotheses for a calibrated peak list.

    Score = mean best (n-impurity) standardized squared position residual + a small
    calculated-line-density penalty. Final assignments are one-to-one with dummy
    impurity slots. Line-density ranking is a heuristic, not evidence of absences.
    Systematic absences beyond lattice centering require space-group validation.
    """
    from porousxrd.crystal import Cell
    observed = np.asarray(two_theta, dtype=float) - float(zero)
    if observed.ndim != 1 or len(observed) < 3 or not np.all(np.isfinite(observed)):
        raise ValueError("at least three finite powder peak positions are required")
    if np.any(np.diff(observed) <= 0) or observed[0] <= 0 or observed[-1] >= 179.:
        raise ValueError("peak positions must increase inside 0 < 2theta < 179 degrees")
    if wavelength <= 0 or not np.isfinite(wavelength) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("wavelength and tolerance must be positive")
    if not 0 <= allowed_impurities <= len(observed) - 3:
        raise ValueError("at least three peaks must remain after impurity allowance")
    if not 0 < length_bounds[0] < length_bounds[1] or not 0 < beta_bounds[0] < beta_bounds[1] < 180:
        raise ValueError("invalid cell parameter bounds")
    if maxiter < 0 or n_initial < 5 or keep < 1 or n_metric_proposals < 0:
        raise ValueError("invalid indexing budgets")
    if volume_bounds is not None and (len(volume_bounds) != 2 or not all(np.isfinite(volume_bounds))
                                      or not 0 < volume_bounds[0] < volume_bounds[1]):
        raise ValueError("volume_bounds must contain two increasing positive volumes")
    if max_lines_per_peak is not None and (not np.isfinite(max_lines_per_peak) or max_lines_per_peak < 1):
        raise ValueError("max_lines_per_peak must be at least one")
    supported = {"cubic", "tetragonal", "orthorhombic", "hexagonal", "monoclinic"}
    if not systems or any(s not in supported for s in systems):
        raise ValueError("native indexing supports cubic, tetragonal, orthorhombic, hexagonal and monoclinic")
    if not centerings or any(c not in {"P", "I", "F", "A", "B", "C", "R"} for c in centerings):
        raise ValueError("invalid lattice centering")
    qobserved = (2. * np.sin(np.radians(observed / 2.)) / wavelength) ** 2
    qmax = float(qobserved[-1])
    # |h_i|=|a_i dot g| <= |a_i| |g| is valid even for skew cells.
    hmax = int(math.ceil(length_bounds[1] * math.sqrt(qmax * 1.03)))
    if (hmax + 1) ** 3 > max_reflections * 12:
        raise ValueError("indexing cell/range bounds cause excessive enumeration; narrow length_bounds")
    rng = np.random.default_rng(seed)
    output = []
    for system in systems:
        dimension = {"cubic": 1, "tetragonal": 2, "hexagonal": 2, "orthorhombic": 3, "monoclinic": 4}[system]
        if len(observed) < dimension:
            continue
        bounds = [length_bounds] * min(dimension, 3)
        if system == "monoclinic": bounds.append(beta_bounds)
        lower, upper = np.asarray(bounds).T
        for centering in centerings:
            if centering == "R" and system != "hexagonal":
                continue
            rows, hkls = _rows_for_system(system, centering, hmax, qmax, length_bounds[1], max_reflections)
            if len(rows) < 3:
                continue
            count_calls = 0
            def calculated(parameters):
                qv, h = _unique_lines(rows @ _metric_vector(system, parameters), hkls, qmax)
                arg = wavelength * np.sqrt(qv) / 2.
                valid = arg < 1.
                return np.degrees(2. * np.arcsin(arg[valid])), qv[valid], h[valid]
            def nearest(parameters, return_indices=False):
                predicted, qv, h = calculated(parameters)
                if len(predicted) == 0:
                    return (np.full(len(observed), 1e5), None, None, None) if return_indices else np.full(len(observed), 1e5)
                right = np.clip(np.searchsorted(predicted, observed), 0, len(predicted)-1)
                left = np.maximum(right - 1, 0)
                idx = np.where(np.abs(observed-predicted[left]) <= np.abs(observed-predicted[right]), left, right)
                residual = (predicted[idx] - observed) / tolerance
                if return_indices:
                    return residual, idx, qv, h
                return residual
            def score(parameters):
                nonlocal count_calls
                count_calls += 1
                residual, idx, qv, h = nearest(parameters, True)
                squared = np.sort(residual ** 2)
                retained = squared[:len(observed)-allowed_impurities]
                nlines = 1e6 if qv is None else len(qv)
                line_ratio = nlines / len(observed)
                excess = 0.
                if max_lines_per_peak is not None:
                    excess += max(0., line_ratio / max_lines_per_peak - 1.)
                if volume_bounds is not None:
                    volume = Cell(*_cell_parameters(system, parameters)).volume
                    lo, hi = volume_bounds
                    excess += max(0., 1. - volume / lo, volume / hi - 1.)
                # Outliers are trimmed only up to the explicit impurity budget.
                return float(np.mean(retained) + density_penalty * np.log1p(line_ratio) + 100. * excess)
            n = 2 ** int(math.ceil(math.log2(n_initial)))
            proposals = list(qmc.scale(qmc.Sobol(dimension, scramble=True, seed=seed).random_base2(int(math.log2(n))), lower, upper))
            if system == "cubic":
                for qo in qobserved[:min(8, len(observed))]:
                    for coefficient in rows[:, 0]:
                        length = math.sqrt(coefficient / qo)
                        if lower[0] <= length <= upper[0]:
                            proposals.append(np.asarray([length]))
            elif n_metric_proposals:
                # Axial peaks often supply exact primitive-cell seeds; keeping these
                # explicit avoids relying on a lucky random hkl assignment.
                if system == "orthorhombic":
                    axial = []
                    for qo in qobserved[:min(12,len(qobserved))]:
                        for order in (1,2,3):
                            length = order / math.sqrt(qo)
                            if length_bounds[0] <= length <= length_bounds[1]:
                                axial.append(length)
                    axial = np.unique(np.round(axial, 10))
                    proposals.extend(np.asarray(p) for p in combinations_with_replacement(axial,3))
                elif system == "monoclinic":
                    diag = qobserved[:min(8,len(qobserved))]
                    mixed = qobserved[:min(20,len(qobserved))]
                    aa,bb,cc,qq = np.meshgrid(diag,diag,diag,mixed,indexing="ij")
                    aa,bb,cc,qq = aa.ravel(),bb.ravel(),cc.ravel(),qq.ravel()
                    for sign in (1.,-1.):
                        dd = sign * (qq-aa-cc) / 2.
                        good = aa*cc-dd*dd > 1e-12
                        aa1,bb1,cc1,dd1=aa[good],bb[good],cc[good],dd[good]
                        cosine=-dd1/np.sqrt(aa1*cc1);sine2=1-cosine*cosine
                        params=np.column_stack([1/np.sqrt(aa1*sine2),1/np.sqrt(bb1),
                                                1/np.sqrt(cc1*sine2),np.degrees(np.arccos(cosine))])
                        valid=np.all(params>=lower,axis=1)&np.all(params<=upper,axis=1)
                        proposals.extend(np.unique(np.round(params[valid],10),axis=0))
                # RANSAC-like reciprocal-metric seeds from low-index assignments.
                low = np.argsort(np.sum(np.abs(rows), axis=1))[:min(40, len(rows))]
                for _ in range(n_metric_proposals):
                    selected_rows = rng.choice(low, dimension, replace=False)
                    selected_peaks = rng.choice(min(10, len(observed)), dimension, replace=False)
                    matrix = rows[selected_rows]
                    if abs(np.linalg.det(matrix)) < 1e-10:
                        continue
                    metric = np.linalg.solve(matrix, qobserved[selected_peaks])
                    p = _parameters_from_metric(system, metric)
                    if p is not None and np.all(p >= lower) and np.all(p <= upper):
                        proposals.append(p)
            proposals = np.asarray(proposals)
            proposal_scores = np.asarray([score(p) for p in proposals])
            ranked = proposals[np.argsort(proposal_scores, kind="stable")]
            population = ranked[:max(8, 8 * dimension)]
            result = differential_evolution(score, bounds, init=population, seed=seed,
                                            maxiter=maxiter, polish=False, tol=1e-8,
                                            mutation=(0.5, 1.), recombination=0.8)
            candidates = np.vstack([result.x, result.population, ranked[:max(8, keep*2)]])
            candidates = candidates[np.argsort([score(p) for p in candidates])[:max(8, keep*2)]]
            refined = []
            for p in candidates:
                # Alternate assignment and least squares without changing hkl labels inside a solve.
                for _ in range(6):
                    residual, idx, qv, h = nearest(p, True)
                    if idx is None: break
                    retained = np.argsort(residual ** 2)[:len(observed)-allowed_impurities]
                    matched = h[idx[retained]]
                    if system == "cubic": fixed_rows = np.sum(matched**2, axis=1)[:, None]
                    elif system == "tetragonal": fixed_rows = np.column_stack([matched[:, 0]**2+matched[:, 1]**2, matched[:, 2]**2])
                    elif system == "hexagonal": fixed_rows = np.column_stack([4./3.*(matched[:,0]**2+matched[:,0]*matched[:,1]+matched[:,1]**2), matched[:,2]**2])
                    elif system == "orthorhombic": fixed_rows = matched**2
                    else: fixed_rows = np.column_stack([matched[:,0]**2, matched[:,1]**2, matched[:,2]**2, 2*matched[:,0]*matched[:,2]])
                    def fixed_residual(x):
                        qq = fixed_rows @ _metric_vector(system, x)
                        tt = np.degrees(2*np.arcsin(np.clip(wavelength*np.sqrt(np.maximum(qq, 1e-18))/2, 0, 0.999999)))
                        return (tt-observed[retained])/tolerance
                    solved = least_squares(fixed_residual, p, bounds=(lower, upper), x_scale="jac", max_nfev=100)
                    if np.linalg.norm((solved.x-p)/(upper-lower)) < 1e-9:
                        p = solved.x; break
                    p = solved.x
                if all(np.linalg.norm((p-other)/(upper-lower)) > 1e-4 for other in refined):
                    refined.append(p)
            for p in refined:
                predicted, qcalc, h = calculated(p)
                cell = Cell(*_cell_parameters(system, p))
                if volume_bounds is not None and not volume_bounds[0] <= cell.volume <= volume_bounds[1]:
                    continue
                if max_lines_per_peak is not None and len(qcalc) > max_lines_per_peak * len(observed):
                    continue
                cost = ((observed[:, None] - predicted[None, :]) / tolerance) ** 2
                # All rows may choose dummy slots, but candidate ranking records every failure.
                dummy = np.full((len(observed), len(observed)), 9.0)
                ri, ci = linear_sum_assignment(np.column_stack([cost, dummy]))
                assignments = [None] * len(observed)
                residual_tt = np.full(len(observed), np.nan)
                exact_qresidual = np.full(len(observed), np.nan)
                for i, j in zip(ri, ci):
                    if j < len(predicted) and cost[i, j] <= 9.:
                        assignments[i] = tuple(int(v) for v in h[j])
                        residual_tt[i] = observed[i] - predicted[j]
                        exact_qresidual[i] = abs(qobserved[i] - qcalc[j])
                matched_count = int(np.sum(np.isfinite(residual_tt)))
                final_score = score(p) + 9. * max(0, len(observed)-matched_count-allowed_impurities) / len(observed)
                count_m = min(20, len(observed))
                mn = None
                if np.all(np.isfinite(exact_qresidual[:count_m])):
                    mean_error = float(np.mean(exact_qresidual[:count_m]))
                    ncalc = int(np.sum(qcalc <= qobserved[count_m-1] * (1+1e-8)))
                    if ncalc:
                        mn = float(qobserved[count_m-1] / (2. * ncalc * max(mean_error, 1e-15)))
                output.append(IndexedCell(cell, system, centering, final_score, assignments, residual_tt,
                                          matched_count/len(observed), mn,
                                          {"seed": int(seed), "evaluations": count_calls,
                                           "parameter_bounds": [list(v) for v in bounds],
                                           "tolerance_degrees": float(tolerance), "fixed_zero_degrees": float(zero),
                                           "allowed_impurities": int(allowed_impurities),
                                           "calculated_lines": len(qcalc), "hkl_bound": hmax,
                                           "enumeration_complete_within_bounds": True,
                                           "index_search_exhaustive": False,
                                           "figure_of_merit_n": count_m,
                                           "figure_of_merit_available": mn is not None,
                                           "spacegroup_determined": False,
                                           "line_density_penalty": density_penalty,
                                           "unique_indexing_proven": False}))
    output.sort(key=lambda candidate: candidate.score)
    distinct = []
    for candidate in output:
        lengths = np.sort([candidate.cell.a, candidate.cell.b, candidate.cell.c])
        if any(candidate.system == prev.system and candidate.centering == prev.centering and
               np.linalg.norm((lengths-np.sort([prev.cell.a, prev.cell.b, prev.cell.c])) / lengths) < 1e-4 and
               abs(candidate.cell.beta - prev.cell.beta) < 1e-3 for prev in distinct):
            continue
        distinct.append(candidate)
        if len(distinct) >= keep:
            break
    return distinct
