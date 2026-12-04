"""A complete constant-wavelength PXRD candidate workflow and report."""

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from jsonschema import Draft202012Validator
import numpy as np

from porousxrd.crystal import Cell, Instrument, PowderData
from porousxrd.extraction import extract_intensities
from porousxrd.geometry import GEOMETRY, GeometryChecks
from porousxrd.index_pattern import INDEX_OPTIONS, index_pattern, integer, number, pair
from porousxrd.io import load_crystal, read_pattern, write_cif
from porousxrd.refinement import Refiner, bernstein_background
from porousxrd.restraints import minimum_image_displacement
from porousxrd.search import solve_structure
from porousxrd.search_validation import build_fragment_model, validate_fragment_spec


FILE = {"type": "string", "minLength": 1, "maxLength": 1024}
INSTRUMENT = {
    "type": "object", "required": ["wavelength"], "additionalProperties": False,
    "properties": {"wavelength": number(.01, 10), "w": number(-10, 10), "u": number(-10, 10),
                   "v": number(-10, 10), "eta": number(0, 1), "zero": number(-1, 1)},
}
REFINE_PARAMETERS = ["cell", "cell_scale", "zero", "profile", "atoms", "u_iso", "occupancy",
                     "instrument_u", "instrument_v", "instrument_w", "instrument_eta"]
SEARCH = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "seeds": {"type": "array", "items": integer(0, 2**32 - 1), "minItems": 1, "maxItems": 8,
                  "uniqueItems": True},
        "keep_per_seed": integer(1, 8), "maxiter": integer(1, 2000), "n_initial": integer(8, 4096),
        "max_evaluations": integer(100, 200000), "restraint_weight": number(0, 10000),
        "coarse_bin": integer(1, 12), "batch_engine": {"enum": ["reference", "auto", "numpy", "numba"]},
        "threads": integer(1, 8), "batch_size": integer(1, 256),
        "initial_poses": {"type": "array", "maxItems": 32, "items": {
            "type": "array", "minItems": 1, "maxItems": 120, "items": number(-1000, 1000)}},
    },
}
MODEL = {
    "type": "object", "additionalProperties": False, "required": ["id"],
    "oneOf": [{"required": ["cif"]}, {"required": ["fragment_model"]}],
    "properties": {"id": {"type": "string", "pattern": "^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$"},
                   "cif": FILE, "fragment_model": FILE, "index_rank": integer(1, 30),
                   "search": SEARCH, "geometry": GEOMETRY},
    "allOf": [{"if": {"required": ["cif"]},
               "then": {"not": {"anyOf": [{"required": ["index_rank"]}, {"required": ["search"]}]}}}],
}
PROJECT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "PorousXRD powder project", "type": "object", "additionalProperties": False,
    "required": ["data", "instrument"], "anyOf": [{"required": ["indexing"]}, {"required": ["models"]}],
    "properties": {
        "data": FILE, "instrument": INSTRUMENT, "fit_limits": pair(.001, 179.99),
        "separator": {"enum": ["whitespace", "comma"]}, "weights": {"enum": ["as_supplied", "uniform"]},
        "indexing": INDEX_OPTIONS, "models": {"type": "array", "items": MODEL, "minItems": 1, "maxItems": 32},
        "geometry": GEOMETRY,
        "refinement": {"type": "object", "additionalProperties": False, "properties": {
            "parameters": {"type": "array", "items": {"enum": REFINE_PARAMETERS}, "uniqueItems": True},
            "background_degree": integer(0, 12), "max_nfev": integer(1, 400),
            "pawley": {"type": "boolean"}, "pose_rmsd_tolerance": number(.001, 2.),
        }},
        "quality": {"type": "object", "additionalProperties": False, "properties": {
            "max_rwp_percent": number(0, 100), "max_pawley_gap_pp": number(0, 100),
            "min_net_correlation": number(-1., 1.), "min_repeated_seeds": integer(1, 8),
            "require_geometry": {"type": "array", "uniqueItems": True,
                                 "items": {"enum": ["composition", "distances", "coordination", "min_contact"]}},
        }},
        "gsasii": {"type": "object", "additionalProperties": False, "required": ["instrument", "geometry"],
                   "properties": {"instrument": FILE, "geometry": {"enum": ["Bragg-Brentano", "Debye-Scherrer"]},
                                  "keep": integer(1, 4), "lebail_passes": integer(0, 12),
                                  "refine_cell": {"type": "boolean"}, "cycles": integer(1, 40),
                                  "refine_instrument": {"type": "array", "uniqueItems": True,
                                                        "items": {"enum": ["U", "V", "W", "X", "Y", "Z", "Zero", "SH/L"]}}}},
    },
}


@dataclass
class Project:
    settings: dict
    inputs: dict
    fragments: dict


def load_project(path, resolve):
    def reject_constant(token):
        raise ValueError(f"invalid numeric constant in project: {token}")

    settings = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    Draft202012Validator(PROJECT_SCHEMA).validate(settings)
    inputs = {settings["data"]: resolve(settings["data"])}
    models = settings.get("models", [])
    ids = [item["id"].casefold() for item in models]
    if len(set(ids)) != len(ids):
        raise ValueError("model ids must be unique, ignoring letter case")
    for item in models:
        name = item.get("cif", item.get("fragment_model"))
        inputs[name] = resolve(name)
        if "index_rank" in item and "indexing" not in settings:
            raise ValueError("index_rank requires project indexing settings")
    if "gsasii" in settings:
        name = settings["gsasii"]["instrument"]
        inputs[name] = resolve(name)
        if inputs[name].suffix.lower() != ".instprm":
            raise ValueError("workflow GSAS-II comparisons require a modern constant-wavelength .instprm file")
    refinement = settings.get("refinement", {})
    if not refinement.get("pawley", True) and "max_pawley_gap_pp" in settings.get("quality", {}):
        raise ValueError("max_pawley_gap_pp requires Pawley extraction")
    fragments = {}
    for item in models:
        if "fragment_model" in item:
            source = inputs[item["fragment_model"]]
            fragments[item["id"]] = validate_fragment_spec(json.loads(source.read_text(encoding="utf-8")))
    return Project(settings, inputs, fragments)


def load_data(path, settings):
    delimiter = "," if settings.get("separator") == "comma" else None
    uniform = settings.get("weights") == "uniform"
    raw = read_pattern(path, delimiter=delimiter, sigma_column=None if uniform else 2)
    x, y, sigma = raw.two_theta, raw.intensity, raw.sigma
    if uniform:
        sigma = np.ones_like(y)
    metadata = dict(raw.metadata)
    metadata["sigma_source"] = ("constant unit weights" if uniform else metadata.get("sigma_source", "input column 3"))
    if "fit_limits" in settings:
        lo, hi = settings["fit_limits"]
        if not lo < hi:
            raise ValueError("fit_limits must have increasing endpoints")
        use = (x >= lo) & (x <= hi)
        x, y, sigma = x[use], y[use], sigma[use]
    if len(x) > 100000:
        raise ValueError("profile exceeds 100000 points inside requested fit limits")
    return PowderData(x, y, sigma, metadata)


def _write_table(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def write_index_artifacts(indexed, out):
    from porousxrd.api import save_json

    save_json(out / "index.json", indexed)
    _write_table(out / "peaks.csv", ["two_theta_deg", "intensity", "corrected_two_theta_deg"],
                 [(x, y, x - indexed["zero_correction_degrees"])
                  for x, y in zip(indexed["peak_positions_degrees"], indexed["peak_intensities"])])
    _write_table(out / "cells.csv", ["rank", "system", "centering", "a", "b", "c", "alpha", "beta", "gamma",
                                      "volume_angstrom3", "native_score", "M20", "X20"],
                 [(item["rank"], item["system"], item["centering"], *item["cell"].values(), item["volume_angstrom3"],
                   item.get("score"), item.get("m20"), item.get("x20")) for item in indexed["candidates"]])


def _search(project, model_spec, indexed, data, instrument, geometry, degree):
    selected = model_spec.get("index_rank")
    cell = None
    if selected is not None:
        if selected > len(indexed["candidates"]):
            raise ValueError(f"index rank {selected} was not returned")
        cell = Cell(**indexed["candidates"][selected - 1]["cell"])
    model = build_fragment_model(project.fragments[model_spec["id"]], cell=cell)
    options = dict(model_spec.get("search", {}))
    seeds = options.pop("seeds", [2, 7, 17])
    keep = options.pop("keep_per_seed", 2)
    options.setdefault("max_evaluations", 10000)
    if "initial_poses" in options:
        initial = options.pop("initial_poses")
        if any(len(pose) != len(model.bounds) for pose in initial):
            raise ValueError("each initial pose must match the fragment model parameter count")
        options["initial_candidates"] = initial
    for seed in seeds:
        candidates = solve_structure(data, model, instrument, background_degree=degree,
                                     restraints=geometry if geometry.rules else None, seed=seed, keep=keep,
                                     periodic_polish=True, **options)
        for i, candidate in enumerate(candidates, 1):
            meta = candidate.metadata
            yield f"seed-{seed}-candidate-{i}", meta["crystal"], seed, {
                "score": candidate.score, "rwp_percent": 100 * meta["rwp"], "restraint_penalty": meta["restraint_penalty"],
                "parameters": dict(zip(model.parameter_names, candidate.parameters)),
                "full_evaluations": meta.get("total_full_evaluations"), "budget_exhausted": meta.get("budget_exhausted"),
            }


def _fit_candidate(out, data, instrument, crystal, geometry, refinement, degree):
    fit = Refiner(data, crystal, instrument, background_degree=degree).fit(
        parameters=refinement.get("parameters", ["zero", "profile"]), max_nfev=refinement.get("max_nfev", 100))
    review = geometry.assess(fit.crystal)
    background = bernstein_background(data.two_theta, degree) @ fit.coefficients[-(degree + 1):]
    measured = data.intensity - background
    computed = fit.calculated - background
    correlation = (float(np.corrcoef(measured, computed)[0, 1])
                   if np.std(measured) > 0. and np.std(computed) > 0. else None)
    rwp = 100. * fit.metrics["r_wp"] if fit.metrics["r_wp"] is not None else None
    pawley = None
    decomposed = np.full(len(data.two_theta), np.nan)
    if refinement.get("pawley", True):
        try:
            extract = extract_intensities(data, fit.crystal.cell, fit.crystal.spacegroup, fit.instrument,
                                          background_degree=degree)
            decomposed = extract.calculated
            pawley_rwp = 100. * extract.metrics["r_wp"]
            pawley = {"rwp_percent": pawley_rwp, "gap_pp": rwp - pawley_rwp if rwp is not None else None,
                      "intensity_groups": len(extract.groups),
                      "exact_overlap_groups": len(extract.diagnostics["exact_overlap_groups"]),
                      "near_collinear_pairs": len(extract.diagnostics["near_collinear_groups"])}
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            pawley = {"error": str(exc)}
    write_cif(fit.crystal, out / "candidate.cif")
    table = np.column_stack((data.two_theta, data.intensity, data.sigma, fit.calculated, background,
                             data.intensity - fit.calculated, decomposed))
    np.savetxt(out / "profile.csv", table, delimiter=",", fmt="%.10g", comments="",
               header="two_theta_deg,observed,sigma,calculated,background,observed_minus_fit,pawley")
    return {"rwp_percent": rwp, "net_correlation": correlation, "fit_success": fit.success,
            "fit_diagnostics": fit.diagnostics, "instrument": asdict(fit.instrument), "pawley": pawley,
            "geometry": review, "files": {"cif": str(out / "candidate.cif"), "profile": str(out / "profile.csv")}}, fit.crystal


def _recurrences(rows, tolerance):
    for result, crystal in rows:
        if result["seed"] is None:
            result["recurring_seeds"] = []
            continue
        seeds = {result["seed"]}
        for other, alternative in rows:
            if (other["model"] != result["model"] or other["seed"] in seeds
                    or other["geometry"]["status"] == "failed" or len(crystal.atoms) != len(alternative.atoms)):
                continue
            if not np.allclose(crystal.cell.parameters, alternative.cell.parameters, rtol=.001, atol=.005):
                continue
            delta = np.array([a.frac - b.frac for a, b in zip(crystal.atoms, alternative.atoms)])
            distances = minimum_image_displacement(delta, crystal.cell)
            if np.sqrt(np.mean(np.sum(distances**2, axis=1))) <= tolerance:
                seeds.add(other["seed"])
        result["recurring_seeds"] = sorted(seeds)


def _quality(result, thresholds):
    reasons = list(result["geometry"]["issues"])
    missing = set(thresholds.get("require_geometry", ())) - set(result["geometry"]["checks"])
    reasons.extend(f"required geometry check unavailable ({name})" for name in sorted(missing))
    if not result["fit_success"]:
        reasons.append("native refinement did not converge")
    if result["rwp_percent"] is None or not np.isfinite(result["rwp_percent"]):
        reasons.append("weighted profile residual is undefined")
    if "rank_deficient_nonlinear_model" in result["fit_diagnostics"]["flags"]:
        reasons.append("native refinement has unidentifiable parameters")
    limits = (("max_rwp_percent", result["rwp_percent"], "gt"),
              ("max_pawley_gap_pp", (result["pawley"] or {}).get("gap_pp"), "gt"),
              ("min_net_correlation", result["net_correlation"], "lt"),
              ("min_repeated_seeds", len(result["recurring_seeds"]), "lt"))
    for name, observed, direction in limits:
        if name not in thresholds:
            continue
        boundary = thresholds[name]
        if observed is None or (observed > boundary if direction == "gt" else observed < boundary):
            reasons.append(f"{name} threshold not satisfied")
    return reasons


def _report(out, result):
    lines = ["# Powder diffraction analysis", "", f"Status **{result['status']}**", "",
             f"Fit window {result['two_theta_range'][0]:.5f}–{result['two_theta_range'][1]:.5f} ° 2θ, "
             f"{result['points']} observations, {result['weights']}.", ""]
    if result["indexing"] is not None:
        n = len(result["indexing"]["candidates"])
        lines.extend([f"{result['indexing']['backend']} returned {n} crystal cell hypotheses.", "",
                      "[Detected peaks](peaks.csv) · [Indexed cells](cells.csv)", ""])
    if result["candidates"]:
        lines.extend(["| Candidate | Rwp (%) | Pawley gap (pp) | Geometry |",
                      "| --- | ---: | ---: | --- |"])
    for entry in result["candidates"]:
        gap = (entry["pawley"] or {}).get("gap_pp")
        gap_text = f"{gap:.3f}" if gap is not None else "—"
        score = f"{entry['rwp_percent']:.3f}" if entry["rwp_percent"] is not None else "—"
        cif = Path(entry["files"]["cif"]).relative_to(out).as_posix()
        lines.append(f"| [{entry['id']}]({cif}) | {score} | {gap_text} | {entry['geometry']['status']} |")
    if result["gsasii"]:
        gsasii = result["gsasii"]
        lines.extend(["", "## GSAS-II crosscheck", "", f"Status **{gsasii['status']}**", ""])
        if gsasii.get("error"):
            lines.extend([gsasii["error"], ""])
        for entry in gsasii["candidates"]:
            if "rietveld" not in entry:
                lines.append(f"- {entry['id']} · {entry['status']} · {entry['error']}")
                continue
            atomic = entry["rietveld"]
            profile = Path(atomic["profile"]).relative_to(out).as_posix()
            rwp = f"{atomic['rwp_percent']:.3f}%" if atomic["rwp_percent"] is not None else "undefined"
            row = f"- [{entry['id']}]({profile}) · Rietveld Rwp {rwp} · {entry['status']}"
            baseline = entry["lebail"]
            if baseline and baseline["rwp_percent"] is not None:
                row += f" · Le Bail Rwp {baseline['rwp_percent']:.3f}%"
            lines.append(row)
    lines.extend(["", "All structures are candidate models. Review the CIF, coordination, diffraction differences, and competing cells.",
                  "", "Full metrics, rejected candidates and settings are in [result.json](result.json).", ""])
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_project(project, out, *, gsasii_source=None):
    """Compute candidates on one observation window and retain their evidence."""
    from porousxrd.api import save_json

    config = project.settings
    save_json(out / "project.json", config)
    data = load_data(project.inputs[config["data"]], config)
    inst = Instrument(**config["instrument"])
    refinement = config.get("refinement", {})
    degree = refinement.get("background_degree", 3)
    indexed = None
    if "indexing" in config:
        indexed = index_pattern(data, inst, config["indexing"], gsasii_source=gsasii_source)
        write_index_artifacts(indexed, out)
    rows, errors = [], []
    for model in config.get("models", []):
        try:
            policy = {**config.get("geometry", {}), **model.get("geometry", {})}
            geometry = GeometryChecks(policy)
            candidates = (_search(project, model, indexed, data, inst, geometry, degree) if "fragment_model" in model
                          else [("input", load_crystal(project.inputs[model["cif"]]), None, None)])
            for label, crystal, seed, search in candidates:
                candidate = model["id"] + "/" + label
                try:
                    folder = out / "candidates" / candidate
                    folder.mkdir(parents=True, exist_ok=False)
                    diagnostics, refined = _fit_candidate(folder, data, inst, crystal, geometry, refinement, degree)
                    rows.append((dict(diagnostics, id=candidate, model=model["id"], seed=seed, search=search,
                                      geometry_policy=policy), refined))
                except (ValueError, RuntimeError, ArithmeticError) as exc:
                    errors.append({"id": candidate, "error": str(exc)})
        except (ValueError, RuntimeError, ArithmeticError, ImportError) as exc:
            errors.append({"id": model["id"], "error": str(exc)})
    _recurrences(rows, refinement.get("pose_rmsd_tolerance", .12))
    candidates = [result for result, _ in rows]
    for item in candidates:
        item["quality_issues"] = _quality(item, config.get("quality", {}))
    candidates.sort(key=lambda item: (bool(item["quality_issues"]), item["geometry"]["status"] == "failed",
                                      item["rwp_percent"] is None, item["rwp_percent"] or 0.))
    usable = [item for item in candidates if not item["quality_issues"]]
    gsas = None
    if "gsasii" in config:
        from porousxrd.workflow_gsasii import crosscheck_candidates

        if usable:
            gsas = crosscheck_candidates(usable, config["gsasii"], project.inputs, data, inst, degree, out,
                                         gsasii_source=gsasii_source)
        else:
            gsas = {"status": "no_eligible_candidates", "candidates": []}
    if "models" in config:
        status = "ranked_candidates" if usable else "review_required" if candidates else "no_candidates"
    else:
        status = "indexed" if indexed["candidates"] else "no_cells"
    result = {"status": status, "points": len(data.two_theta), "two_theta_range": data.two_theta[[0, -1]],
              "weights": data.metadata["sigma_source"], "indexing": indexed, "candidates": candidates,
              "errors": errors, "gsasii": gsas, "report_file": str(out / "report.md"),
              "unique_structure_proven": False, "highest_ranked": usable[0]["id"] if usable else None}
    _report(out, result)
    return result
