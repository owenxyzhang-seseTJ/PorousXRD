"""Index a measured profile with a native or GSAS-II Bravais search."""

import os
import random
from threading import Lock
from time import perf_counter

import gemmi
from jsonschema import Draft202012Validator
import numpy as np

from porousxrd.compatibility import GSASIIAdapter
from porousxrd.crystal import Cell
from porousxrd.indexing import extract_peaks, index_peaks


BRAVAIS = (
    ("cubic", "F"), ("cubic", "I"), ("cubic", "P"), ("hexagonal", "R"), ("hexagonal", "P"),
    ("tetragonal", "I"), ("tetragonal", "P"), ("orthorhombic", "F"), ("orthorhombic", "I"),
    ("orthorhombic", "A"), ("orthorhombic", "B"), ("orthorhombic", "C"), ("orthorhombic", "P"),
    ("monoclinic", "I"), ("monoclinic", "A"), ("monoclinic", "C"), ("monoclinic", "P"), ("triclinic", "P"),
)
SYSTEMS = ("cubic", "tetragonal", "orthorhombic", "hexagonal", "monoclinic", "triclinic")
CELL_KEYS = ("a", "b", "c", "alpha", "beta", "gamma")
GSAS_INDEX_LOCK = Lock()


def number(lower, upper):
    return {"type": "number", "minimum": lower, "maximum": upper}


def integer(lower, upper):
    return {"type": "integer", "minimum": lower, "maximum": upper}


def pair(lower, upper):
    return {"type": "array", "items": number(lower, upper), "minItems": 2, "maxItems": 2}


INDEX_OPTIONS = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "backend": {"enum": ["auto", "native", "gsasii"]},
        "systems": {"type": "array", "items": {"enum": list(SYSTEMS)}, "minItems": 1, "uniqueItems": True},
        "centerings": {"type": "array", "items": {"enum": list("PIFABCR")}, "minItems": 1, "uniqueItems": True},
        "peak_positions": {"type": "array", "items": number(.001, 179.9), "minItems": 3, "maxItems": 80},
        "prominence": number(1e-12, 1e30), "peak_distance_deg": number(.001, 10.), "max_peaks": integer(3, 80),
        "length_bounds": pair(1., 80.), "volume_bounds": pair(1., 10**7),
        "tolerance": number(.0001, 1.), "allowed_impurities": integer(0, 16),
        "max_lines_per_peak": integer(1, 40), "seed": integer(0, 2**32 - 1),
        "maxiter": integer(5, 600), "keep": integer(1, 30),
        "gsasii_timeout": number(1., 120.), "gsasii_start_volume": number(2., 10**6),
    },
}


def checked_options(options):
    Draft202012Validator(INDEX_OPTIONS).validate(options)
    for name in ("length_bounds", "volume_bounds"):
        if name in options and not 0 < options[name][0] < options[name][1]:
            raise ValueError(f"{name} must have increasing endpoints")
    for key, value in options.items():
        if isinstance(value, (float, int)) and not np.isfinite(value):
            raise ValueError(f"{key} must be finite")
    return options


def peak_table(data, options):
    x, y = data.two_theta, data.intensity
    supplied = options.get("peak_positions")
    if supplied is not None:
        peaks = np.asarray(supplied)
        if not np.isfinite(peaks).all() or np.any(np.diff(peaks) <= 0) or peaks[0] < x[0] or peaks[-1] > x[-1]:
            raise ValueError("peak_positions must increase inside the powder profile range")
        return peaks, np.interp(peaks, x, y), "supplied peak positions"
    step = float(np.median(np.diff(x)))
    spacing = max(1, round(options.get("peak_distance_deg", .12) / step))
    peaks, detail = extract_peaks(data, prominence=options.get("prominence"), distance_points=spacing,
                                  maximum=options.get("max_peaks", 28))
    if len(peaks) < 3:
        raise ValueError("fewer than three peaks passed the prominence threshold")
    centers = peaks.copy()
    for i, point in enumerate(detail["indices"]):
        xx, yy = x[point - 1:point + 2] - x[point], y[point - 1:point + 2]
        a, b, _ = np.polyfit(xx, yy, 2)
        if a < 0 and xx[0] <= -b / (2. * a) <= xx[-1]:
            centers[i] += -b / (2. * a)
    return centers, y[detail["indices"]], "local maxima with quadratic sub-step positions"


def _native_candidates(peaks, instrument, combinations, options, length_bounds, allowed):
    rows = []
    for system in dict.fromkeys(s for s, _ in combinations):
        centerings = tuple(c for s, c in combinations if s == system)
        matches = index_peaks(peaks, instrument.wavelength, systems=(system,), centerings=centerings,
                              length_bounds=length_bounds, keep=options.get("keep", 8) * 2,
                              zero=instrument.zero, tolerance=options.get("tolerance", .04),
                              seed=options.get("seed", 0), allowed_impurities=allowed,
                              maxiter=options.get("maxiter", 100), density_penalty=.18,
                              volume_bounds=options.get("volume_bounds"),
                              max_lines_per_peak=options.get("max_lines_per_peak", 6))
        for candidate in matches:
            result = candidate.to_dict()
            result["volume_angstrom3"] = candidate.cell.volume
            if result["indexed_fraction"] + allowed / len(peaks) >= 1. - 1e-10:
                rows.append(result)
    return sorted(rows, key=lambda item: item["score"])


def _gsasii_candidates(peaks, heights, instrument, combinations, options, length_bounds, allowed, source):
    adapter = GSASIIAdapter(source)
    from GSASII import GSASIIindex

    corrected = peaks - instrument.zero
    d_spacings = instrument.wavelength / (2. * np.sin(np.radians(corrected / 2.)))
    seed = options.get("seed", 0)
    volume_bounds = options.get("volume_bounds", (0., float("inf")))
    start_volume = options.get("gsasii_start_volume", max(25., volume_bounds[0] * .4))
    rows = []
    with GSAS_INDEX_LOCK:
        np_state, random_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed(seed)
            random.seed(seed)
            for pair in combinations:
                bravais = [setting == pair for setting in BRAVAIS]
                table = [[float(x), float(y), True, False, 0, 0, 0, float(d), 0.]
                         for x, y, d in zip(corrected, heights, d_spacings)]
                result = GSASIIindex.DoIndexPeaks(table, [0, 0., options.get("max_lines_per_peak", 6), start_volume],
                                                bravais, dlg=None, timeout=options.get("gsasii_timeout", 12.),
                                                X20_max=allowed, return_Nc=True)
                if not result or not result[0]:
                    continue
                for raw in result[2]:
                    if int(raw[1]) > allowed:
                        continue
                    cell = Cell(*map(float, raw[3:9]))
                    if (not all(length_bounds[0] <= length <= length_bounds[1] for length in cell.parameters[:3])
                            or not volume_bounds[0] <= cell.volume <= volume_bounds[1]):
                        continue
                    rows.append({"cell": dict(zip(CELL_KEYS, cell.parameters)), "system": pair[0], "centering": pair[1],
                                 "volume_angstrom3": cell.volume, "m20": float(raw[0]), "x20": int(raw[1]),
                                 "calculated_lines_first_20": int(raw[12]) if len(raw) > 12 else None})
        finally:
            np.random.set_state(np_state)
            random.setstate(random_state)
    rows.sort(key=lambda item: (-item["m20"], item["x20"]))
    return rows, adapter.source_commit


def _distinct(candidates, keep):
    solutions = []
    primitive_cells = []
    for candidate in candidates:
        cell = Cell(**candidate["cell"])
        vector = gemmi.GruberVector(cell.to_gemmi(), candidate["centering"])
        vector.niggli_reduce()
        primitive = np.asarray(vector.cell_parameters())
        if any(np.allclose(primitive[:3], existing[:3], rtol=.001, atol=.002)
               and np.allclose(primitive[3:], existing[3:], rtol=0., atol=.1) for existing in primitive_cells):
            continue
        primitive_cells.append(primitive)
        solutions.append(dict(candidate, rank=len(solutions) + 1, reduced_primitive_cell=primitive.tolist()))
        if len(solutions) == keep:
            break
    return solutions


def index_pattern(data, instrument, options=None, *, gsasii_source=None):
    """Return metric hypotheses with the actual peaks, engine, limits and scores."""
    options = checked_options(options or {})
    requested = options.get("backend", "auto")
    use_gsasii = requested == "gsasii" or (requested == "auto" and bool(gsasii_source or os.environ.get("GSASII_PATH")))
    backend = "gsasii" if use_gsasii else "native"
    systems = options.get("systems", SYSTEMS if use_gsasii else SYSTEMS[:-1])
    centerings = options.get("centerings", ("P",))
    if backend == "native" and "triclinic" in systems:
        raise ValueError("triclinic indexing requires the GSAS-II backend")
    combinations = tuple((s, c) for s, c in BRAVAIS if s in systems and c in centerings)
    if not combinations:
        raise ValueError("no supported Bravais lattices match systems and centerings")
    peaks, heights, method = peak_table(data, options)
    if peaks[0] - instrument.zero <= 0 or peaks[-1] - instrument.zero >= 179.:
        raise ValueError("apply zero correction so that peak positions lie strictly inside 0–179 degrees")
    length_bounds = options.get("length_bounds", (2.5, 42.))
    allowed = min(options.get("allowed_impurities", 1), len(peaks) - 3)
    start = perf_counter()
    if use_gsasii:
        rows, commit = _gsasii_candidates(peaks, heights, instrument, combinations, options, length_bounds, allowed, gsasii_source)
    else:
        rows = _native_candidates(peaks, instrument, combinations, options, length_bounds, allowed)
        commit = None
    distinct = _distinct(rows, options.get("keep", 8))
    return {"backend": backend, "backend_requested": requested, "gsasii_commit": commit,
            "options": options, "bravais": [list(pair) for pair in combinations],
            "length_bounds": length_bounds, "allowed_impurities": allowed,
            "peak_method": method, "peak_positions_degrees": peaks.tolist(), "peak_intensities": heights.tolist(),
            "zero_correction_degrees": instrument.zero, "wavelength_angstrom": instrument.wavelength,
            "candidates": distinct, "candidate_count_before_reduction": len(rows),
            "elapsed_seconds": perf_counter() - start, "spacegroup_determined": False, "unique_indexing_proven": False}
