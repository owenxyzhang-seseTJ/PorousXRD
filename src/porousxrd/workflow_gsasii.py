"""GSAS-II Rietveld and Le Bail comparison on the exact project observation window."""

from pathlib import Path
from shutil import copy2

import numpy as np

from porousxrd.compatibility import GSASIIAdapter, GSASIIUnavailable
from porousxrd.geometry import GeometryChecks
from porousxrd.io import read_cif


def _evaluate(histogram, data, output):
    names = ("X", "Yobs", "Yweight", "Ycalc", "Background", "Residual")
    values = [np.ma.filled(histogram.getdata(key), np.nan) for key in names]
    x, observed, weights, fitted, _, _ = values
    if len(x) != len(data.two_theta) or not np.allclose(x, data.two_theta, rtol=0., atol=2e-7):
        raise ValueError("GSAS-II observation grid differs from the project window")
    if not np.allclose(observed, data.intensity, rtol=1e-7, atol=1e-7):
        raise ValueError("GSAS-II imported intensities differ from the project observations")
    if not np.allclose(weights, data.sigma**-2, rtol=1e-6, atol=1e-12):
        raise ValueError("GSAS-II imported weights differ from the project weights")
    if not np.all(np.isfinite(fitted)):
        raise ValueError("GSAS-II returned a nonfinite profile")
    sigma_square, gamma, instrument = _widths(histogram, x)
    np.savetxt(output, np.column_stack(values), delimiter=",", fmt="%.11g", header=",".join(names), comments="")
    denom = np.linalg.norm(observed * np.sqrt(weights))
    rwp = 100. * np.linalg.norm((observed - fitted) * np.sqrt(weights)) / denom if denom > 0 else None
    return {"rwp_percent": rwp, "engine_rwp_percent": histogram.residuals.get("wR"),
            "positive_widths": bool(np.min(sigma_square) > 0 and np.min(gamma) >= 0),
            "instrument": instrument, "profile": str(output)}


def _widths(histogram, angles):
    items = histogram.data["Instrument Parameters"][0]
    inst = {key: float(value[1]) for key, value in items.items()
            if key in ("Lam", "Zero", "U", "V", "W", "X", "Y", "Z", "SH/L")}
    if not {"Lam", "U", "V", "W", "X", "Y"}.issubset(inst):
        raise ValueError("GSAS-II comparison requires a monochromatic constant-wavelength X-ray profile")
    t = np.tan(np.radians(angles / 2.))
    sigma_square = inst["U"] * t**2 + inst["V"] * t + inst["W"]
    gamma = inst["X"] * np.sqrt(1. + t*t) + inst["Y"] * t + inst.get("Z", 0.)
    return sigma_square, gamma, inst


def _crosscheck(adapter, item, options, data, native_instrument, degree, folder, datafile, instrument_file):
    from porousxrd.api import save_json

    recipe = {
        "output_project": "rietveld.gpx", "controls": {"cycles": options.get("cycles", 15)},
        "histograms": [{"datafile": str(datafile), "iparams": str(instrument_file), "fmthint": "Topas xye",
                        "geometry": options["geometry"]}],
        "phases": [{"phasefile": item["files"]["cif"], "fmthint": "CIF", "histograms": "all"}],
    }
    adapter.execute_recipe(recipe, folder)
    histogram = adapter.project.histogram(0)
    sigma_square, gamma, inst = _widths(histogram, data.two_theta)
    if abs(inst["Lam"] - native_instrument.wavelength) > 5e-6:
        raise ValueError("GSAS-II .instprm wavelength differs from the project wavelength")
    if np.min(sigma_square) <= 0. or np.min(gamma) < 0.:
        raise ValueError("GSAS-II .instprm has invalid peak widths in the project window")
    settings = {"Background": {"type": "chebyschev", "no. coeffs": degree + 1, "refine": True},
                "Sample Parameters": ["Scale"]}
    steps = [{"set": settings}]
    if options.get("refine_cell"):
        steps.append({"set": {"Cell": True}})
    released = options.get("refine_instrument", [])
    if released:
        steps.append({"set": {"Instrument Parameters": released}})
    save_json(folder / "recipe.json", dict(recipe, refinements=steps))
    adapter.refine(steps)
    project = adapter.project
    result = _evaluate(project.histogram(0), data, folder / "rietveld.csv")
    project.phase(0).export_CIF(str(folder / "rietveld.cif"), quickmode=True)
    crystal = read_cif(folder / "rietveld.cif")
    result.update(cif=str(folder / "rietveld.cif"), project=str(folder / "rietveld.gpx"),
                  cell=crystal.cell.parameters, asu_atoms=len(crystal.atoms))
    try:
        result["geometry"] = GeometryChecks(item.get("geometry_policy", {})).assess(crystal)
    except ValueError as exc:
        result["geometry"] = {"status": "unverified", "issues": [str(exc)]}
    acceptable = result["positive_widths"] and result["geometry"]["status"] not in {"failed", "unverified"}
    payload = {"id": item["id"], "status": "completed" if acceptable else "review_required",
               "rietveld": result, "lebail": None, "source_commit": adapter.source_commit}
    passes = options.get("lebail_passes", 0)
    if passes and result["positive_widths"]:
        project.save(str(folder / "lebail.gpx"))
        clear = {"Cell": True} if options.get("refine_cell") else {}
        if released:
            clear["Instrument Parameters"] = released
        adapter.refine([{"set": {"LeBail": True}, "clear": clear}])
        trace = [project.histogram(0).residuals["wR"]]
        for _ in range(passes - 1):
            adapter.refine([{}])
            trace.append(project.histogram(0).residuals["wR"])
        baselines = _evaluate(project.histogram(0), data, folder / "lebail.csv")
        payload["lebail"] = dict(baselines, rwp_history_percent=trace, project=str(folder / "lebail.gpx"),
                                 fixed_instrument=baselines["instrument"] == result["instrument"])
    return payload


def crosscheck_candidates(candidates, options, inputs, data, instrument, degree, out, *, gsasii_source):
    try:
        adapter = GSASIIAdapter(gsasii_source)
    except GSASIIUnavailable as exc:
        return {"status": "unavailable", "error": str(exc), "candidates": []}

    root = out / "gsasii"
    root.mkdir()
    datafile = root / "observed.xye"
    # The TOPAS reader recognises numeric rows without a comment preamble.
    np.savetxt(datafile, np.c_[data.two_theta, data.intensity, data.sigma], fmt="%.12g")
    calibration = root / "instrument.instprm"
    copy2(inputs[options["instrument"]], calibration)
    reports = []
    for item in candidates[:options.get("keep", 1)]:
        folder = root / Path(item["id"])
        folder.mkdir(parents=True, exist_ok=False)
        try:
            reports.append(_crosscheck(adapter, item, options, data, instrument, degree, folder, datafile, calibration))
        except (ValueError, RuntimeError, ArithmeticError, OSError) as exc:
            reports.append({"id": item["id"], "status": "failed", "error": str(exc)})
    successes = sum(report["status"] == "completed" for report in reports)
    return {"status": "completed" if successes == len(reports) else "review_required", "candidates": reports}
