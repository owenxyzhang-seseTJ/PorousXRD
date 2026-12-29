"""Audited bridge to a separately installed, pinned GSAS-II engine.

The bridge does not reimplement upstream physics or claim native feature parity.
Its JSON recipe is deliberately a data language: unlike upstream recipes it has
no ``call`` / ``callargs`` hook, no Python expressions and no shell invocation.
Trusted Python callers retain the full upstream object as ``adapter.project``.

GSAS-II is distributed under its own Argonne license; see vendor_metadata.
This product includes software produced by UChicago Argonne, LLC under
Contract No. DE-AC02-06CH11357 with the Department of Energy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib import import_module
from inspect import signature
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

PINNED_GSASII_COMMIT = "660e83b57ea361249c205fb2baf1729b7089a4ca"
UPSTREAM_URL = "https://github.com/AdvancedPhotonSource/GSAS-II"
ACKNOWLEDGMENT = (
    "This product includes software produced by UChicago Argonne, LLC under "
    "Contract No. DE-AC02-06CH11357 with the Department of Energy."
)


class GSASIIUnavailable(RuntimeError):
    """The installed backend cannot execute the required operations."""


class RecipeError(ValueError):
    """A recipe is outside the supported declarative action language."""


@dataclass
class BackendStatus:
    source_path: str | None = None
    python_executable: str = sys.executable
    source_commit: str | None = None
    pinned_commit: str = PINNED_GSASII_COMMIT
    commit_matches: bool | None = None
    importable: bool = False
    binary_available: bool = False
    symmetry_smoke: bool = False
    profile_smoke: bool = False
    project_roundtrip: bool = False
    cif_reader_available: bool = False
    gui_dependencies_available: bool = False
    gui_launched: bool = False
    error: str | None = None
    log: str = ""

    @property
    def refinement_ready(self) -> bool:
        return all((self.importable, self.binary_available, self.symmetry_smoke,
                    self.profile_smoke, self.project_roundtrip,
                    self.cif_reader_available))

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["refinement_ready"] = self.refinement_ready
        result["gui_status"] = (
            "dependencies_present_not_launched" if self.gui_dependencies_available
            else "dependencies_missing"
        )
        return result


def _source_root(source_path: str | Path | None) -> Path | None:
    value = source_path if source_path is not None else os.environ.get("GSASII_PATH")
    if not value:
        return None
    root = Path(value).expanduser().resolve()
    if root.name == "GSASII" and (root / "GSASIIscriptable.py").is_file():
        root = root.parent
    if not (root / "GSASII" / "GSASIIscriptable.py").is_file():
        raise GSASIIUnavailable(f"GSASII_PATH must contain GSASII/GSASIIscriptable.py: {root}")
    return root


def _commit(root: Path | None) -> str | None:
    if root is None:
        return None
    marker = root / "POROUSXRD_UPSTREAM_COMMIT"
    if marker.is_file() and not (root / ".git").exists():
        return marker.read_text().strip()
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                           text=True, capture_output=True, timeout=5, check=True)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        marker = root / "POROUSXRD_UPSTREAM_COMMIT"
        return marker.read_text().strip() if marker.is_file() else None


# Fixed, locally supplied Python. No recipe/user text is interpolated into code.
_PROBE_CODE = r'''
import importlib.util, inspect, json, pathlib, tempfile
s = dict(importable=False, binary_available=False, symmetry_smoke=False,
         profile_smoke=False, project_roundtrip=False, cif_reader_available=False,
         gui_dependencies_available=False, error=None)
try:
    s['cif_reader_available'] = importlib.util.find_spec('CifFile') is not None
    s['gui_dependencies_available'] = (importlib.util.find_spec('wx') is not None
                                      and importlib.util.find_spec('OpenGL') is not None)
    from GSASII import GSASIIscriptable as G2sc
    from GSASII import GSASIIpath, GSASIIspc, GSASIIpwd
    import numpy as np
    s['importable'] = True
    s['binary_available'] = bool(GSASIIpath.BinaryPathLoaded)
    s['symmetry_smoke'] = GSASIIspc.SpcGroup('P 1')[0] == 0
    y, integral = GSASIIpwd.getPsVoigt(30., 100., 10., np.linspace(29., 31., 101))
    s['profile_smoke'] = bool(np.all(np.isfinite(y)) and np.max(y) > 0 and integral > 0)
    with tempfile.TemporaryDirectory() as d:
        f = str(pathlib.Path(d) / 'probe.gpx')
        options = {"fastsave": True} if "fastsave" in inspect.signature(G2sc.G2Project).parameters else {}
        p = G2sc.G2Project(newgpx=f, **options)
        p.save()
        q = G2sc.G2Project(gpxfile=f, **options)
        s['project_roundtrip'] = bool(pathlib.Path(q.filename).is_file())
except Exception as exc:
    s['error'] = type(exc).__name__ + ': ' + str(exc)
print('POROUSXRD_GSASII_STATUS=' + json.dumps(s))
'''


def probe_gsasii(source_path: str | Path | None = None, *,
                 python_executable: str = sys.executable,
                 timeout: float = 45.0) -> BackendStatus:
    """Run real binary/profile/project checks in a fresh interpreter.

    A successful Python import alone is explicitly insufficient: upstream can
    import while its Fortran modules are unavailable. This probe never downloads
    packages and never opens a GUI. The GUI field checks dependencies only.
    """
    status = BackendStatus(python_executable=python_executable)
    try:
        root = _source_root(source_path)
        status.source_path = str(root) if root else None
        status.source_commit = _commit(root)
        if status.source_commit is not None:
            status.commit_matches = status.source_commit == PINNED_GSASII_COMMIT
        env = os.environ.copy()
        if root:
            env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run([python_executable, "-c", _PROBE_CODE],
                              env=env, capture_output=True, text=True,
                              timeout=timeout, check=False)
        status.log = (proc.stdout + proc.stderr)[-20000:]
        lines = [x for x in proc.stdout.splitlines()
                 if x.startswith("POROUSXRD_GSASII_STATUS=")]
        if not lines:
            status.error = f"Probe exited {proc.returncode} without a status record"
            return status
        values = json.loads(lines[-1].split("=", 1)[1])
        for key, value in values.items():
            if key in BackendStatus.__dataclass_fields__:
                setattr(status, key, value)
        if proc.returncode != 0 and not status.error:
            status.error = f"Probe process exited {proc.returncode}"
    except (OSError, ValueError, GSASIIUnavailable, subprocess.SubprocessError) as exc:
        status.error = f"{type(exc).__name__}: {exc}"
    return status


def _json_data(value: Any, depth: int = 0) -> None:
    if depth > 24:
        raise RecipeError("Recipe nesting exceeds 24 levels")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RecipeError("Recipe numbers must be finite")
        return
    if isinstance(value, (list, tuple)):
        for x in value:
            _json_data(x, depth + 1)
        return
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise RecipeError("Recipe object keys must be strings")
        for v in value.values():
            _json_data(v, depth + 1)
        return
    raise RecipeError(f"Only JSON data are accepted, got {type(value).__name__}")


def validate_refinements(refinements: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate GSAS-II flags while rejecting executable recipe callbacks."""
    if not isinstance(refinements, (list, tuple)) or len(refinements) > 100:
        raise RecipeError("refinements must be a list containing at most 100 steps")
    allowed = {"set", "clear", "once", "skip", "histograms", "phases"}
    result = []
    for i, step in enumerate(refinements):
        if not isinstance(step, dict):
            raise RecipeError(f"Refinement step {i} must be an object")
        extra = set(step) - allowed
        if extra:
            raise RecipeError(f"Unsupported refinement keys at step {i}: {sorted(extra)}")
        _json_data(step)
        for k in ("set", "clear", "once"):
            if k in step and not isinstance(step[k], dict):
                raise RecipeError(f"Refinement {k} must be an object")
        if "skip" in step and step["skip"] is not True:
            raise RecipeError("Use skip=true to skip a step; omit it to execute")
        result.append(dict(step))
    return result


def _checked_keys(obj: Mapping[str, Any], allowed: set[str], kind: str) -> None:
    if not isinstance(obj, dict):
        raise RecipeError(f"{kind} must be an object")
    unknown = set(obj) - allowed
    if unknown:
        raise RecipeError(f"Unsupported {kind} keys: {sorted(unknown)}")


def validate_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the complete agent-facing recipe before importing upstream."""
    _checked_keys(recipe, {"project", "output_project", "histograms", "phases",
                          "refinements", "exports", "controls", "trusted_project"}, "recipe")
    _json_data(recipe)
    if "project" in recipe and recipe.get("trusted_project") is not True:
        raise RecipeError("Loading .gpx uses upstream pickle; trusted_project=true is required")
    if not isinstance(recipe.get("output_project", "result.gpx"), str):
        raise RecipeError("output_project must be a string")
    for hist in recipe.get("histograms", []):
        _checked_keys(hist, {"datafile", "iparams", "phases", "fmthint", "databank",
                             "instbank", "multiple", "geometry", "scale"}, "histogram")
        if not isinstance(hist.get("datafile"), str):
            raise RecipeError("Each histogram needs a datafile path")
        if "geometry" in hist and hist["geometry"] not in {"Bragg-Brentano", "Debye-Scherrer"}:
            raise RecipeError("geometry must be Bragg-Brentano or Debye-Scherrer")
        if "scale" in hist and (not isinstance(hist["scale"], (int, float)) or hist["scale"] <= 0):
            raise RecipeError("scale must be positive")
        if "iparams" in hist and not isinstance(hist["iparams"], (str, list, tuple, type(None))):
            raise RecipeError("iparams must be a file path or upstream parameter pair")
    for phase in recipe.get("phases", []):
        _checked_keys(phase, {"phasefile", "phasename", "histograms", "fmthint",
                              "spacegroup", "cell", "mag"}, "phase")
        if not phase.get("phasefile") and not phase.get("phasename"):
            raise RecipeError("Each phase needs phasefile or phasename")
    for export in recipe.get("exports", []):
        _checked_keys(export, {"type", "path", "phase", "histogram"}, "export")
        if export.get("type") not in {"cif", "pattern_csv"}:
            raise RecipeError("Export type must be cif or pattern_csv")
        if not isinstance(export.get("path"), str):
            raise RecipeError("Each export needs a path")
    if "controls" in recipe:
        _checked_keys(recipe["controls"], {"cycles", "sequential", "Reverse Seq", "seqCopy"}, "controls")
        cycles = recipe["controls"].get("cycles")
        if cycles is not None and (not isinstance(cycles, int) or not 0 <= cycles <= 1000):
            raise RecipeError("cycles must be an integer between 0 and 1000")
    result = dict(recipe)
    result["refinements"] = validate_refinements(recipe.get("refinements", []))
    return result


def _input_path(value: str, workdir: Path) -> str:
    if "://" in value:
        raise RecipeError("Recipe inputs must be local files")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = workdir / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


def _output_path(value: str, workdir: Path, suffix: str | None = None) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = workdir / path
    path = path.resolve()
    if not path.is_relative_to(workdir):
        raise RecipeError("Recipe outputs must remain inside the selected work directory")
    if suffix and path.suffix.lower() != suffix:
        raise RecipeError(f"Output must have {suffix} extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


class GSASIIAdapter:
    """In-process adapter; ``project`` is the unmodified upstream G2Project.

    Exposing the project preserves access for trusted user-written Python to
    upstream APIs beyond the bounded recipe. It does not expose arbitrary
    project methods as executable agent JSON actions.
    """
    def __init__(self, source_path: str | Path | None = None, *, require_pinned: bool = False):
        self.source_path = _source_root(source_path)
        self.source_commit = _commit(self.source_path)
        if require_pinned and self.source_commit != PINNED_GSASII_COMMIT:
            raise GSASIIUnavailable("GSAS-II commit does not match the audited pin")
        if self.source_path:
            already = sys.modules.get("GSASII")
            if already is not None:
                old = Path(already.__file__).resolve().parent.parent
                if old != self.source_path:
                    raise GSASIIUnavailable("Another GSAS-II installation is already imported; use a fresh process")
            if str(self.source_path) not in sys.path:
                sys.path.insert(0, str(self.source_path))
        try:
            self.module = import_module("GSASII.GSASIIscriptable")
            binary = import_module("GSASII.GSASIIpath")
            if not binary.BinaryPathLoaded:
                raise GSASIIUnavailable("GSAS-II Fortran binaries are unavailable; run the backend probe")
        except (ImportError, OSError) as exc:
            raise GSASIIUnavailable(f"Cannot load GSAS-II: {exc}") from exc
        self.project = None

    def create_project(self, output: str | Path, *, input_project: str | Path | None = None,
                       trusted_project: bool = False):
        if input_project is not None and not trusted_project:
            raise RecipeError("Existing .gpx files must be explicitly trusted")
        options = {"fastsave": True} if "fastsave" in signature(self.module.G2Project).parameters else {}
        self.project = self.module.G2Project(
            gpxfile=str(input_project) if input_project else None,
            newgpx=str(output), **options,
        )
        return self.project

    def add_powder_histogram(self, datafile: str, iparams: Any = None, **kwargs):
        if self.project is None:
            raise RuntimeError("Create a project before adding data")
        # URL must remain false in the data-facing API.
        if kwargs.get("URL"):
            raise RecipeError("Download inputs explicitly before creating a recipe")
        return self.project.add_powder_histogram(datafile=datafile, iparams=iparams, **kwargs)

    def add_phase(self, phasefile: str | None = None, **kwargs):
        if self.project is None:
            raise RuntimeError("Create a project before adding a phase")
        if kwargs.get("URL") or kwargs.get("useNet"):
            raise RecipeError("Network phase transformations are not agent recipe actions")
        return self.project.add_phase(phasefile=phasefile, **kwargs)

    def refine(self, refinements: Sequence[Mapping[str, Any]]):
        if self.project is None:
            raise RuntimeError("Create a project before refining")
        steps = validate_refinements(refinements)
        if steps:
            self.project.do_refinements(steps, makeBack=False)
        return self.project

    def execute_recipe(self, recipe: Mapping[str, Any], workdir: str | Path) -> dict[str, Any]:
        recipe = validate_recipe(recipe)
        workdir = Path(workdir).expanduser().resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        output = _output_path(recipe.get("output_project", "result.gpx"), workdir, ".gpx")
        project_input = _input_path(recipe["project"], workdir) if recipe.get("project") else None
        # Preflight every data/output path before any GSAS-II mutation.
        histograms = []
        for hist in recipe.get("histograms", []):
            h = dict(hist)
            h["datafile"] = _input_path(h["datafile"], workdir)
            if isinstance(h.get("iparams"), str):
                h["iparams"] = _input_path(h["iparams"], workdir)
            histograms.append(h)
        phases = []
        for phase in recipe.get("phases", []):
            p = dict(phase)
            if p.get("phasefile"):
                p["phasefile"] = _input_path(p["phasefile"], workdir)
            phases.append(p)
        exports = []
        for export in recipe.get("exports", []):
            e = dict(export)
            e["path"] = _output_path(e["path"], workdir,
                                      ".cif" if e["type"] == "cif" else ".csv")
            exports.append(e)
        project = self.create_project(output, input_project=project_input,
                                      trusted_project=recipe.get("trusted_project", False))
        for h in histograms:
            geometry = h.pop("geometry", None)
            scale = h.pop("scale", None)
            loaded = self.add_powder_histogram(**h)
            loaded_list = loaded if isinstance(loaded, list) else [loaded]
            for histogram in loaded_list:
                sample = histogram.SampleParameters
                if geometry is not None:
                    sample["Type"] = geometry
                    names = ("Shift", "Transparency", "SurfRoughA", "SurfRoughB") if geometry == "Bragg-Brentano" else ("Absorption", "DisplaceX", "DisplaceY")
                    for name in names:
                        sample.setdefault(name, [0.0, False])
                if scale is not None:
                    sample["Scale"][0] = float(scale)
        for p in phases:
            if "histograms" not in p or p["histograms"] == "all":
                p["histograms"] = project.histograms()
            self.add_phase(**p)
        for key, value in recipe.get("controls", {}).items():
            project.set_Controls(key, value)
        self.refine(recipe["refinements"])
        project.save(output)
        for e in exports:
            if e["type"] == "cif":
                project.phase(e.get("phase", 0)).export_CIF(e["path"], quickmode=True)
            else:
                import numpy as np
                hist = project.histogram(e.get("histogram", 0))
                names = ["X", "Yobs", "Yweight", "Ycalc", "Background", "Residual"]
                data = np.column_stack([np.ma.filled(hist.getdata(k), np.nan) for k in names])
                np.savetxt(e["path"], data, delimiter=",", header=",".join(names), comments="")
        summary = {
            "backend": "GSAS-II", "source_commit": self.source_commit,
            "audited_commit": PINNED_GSASII_COMMIT,
            "project": output,
            "histograms": [{"name": h.name, "residuals": h.residuals}
                           for h in project.histograms() if hasattr(h, "residuals")],
            "phases": [p.name for p in project.phases()],
            "exports": [e["path"] for e in exports],
            "executed_refinement_steps": sum("skip" not in s for s in recipe["refinements"]),
        }
        return summary


def run_recipe(recipe: Mapping[str, Any], workdir: str | Path,
               source_path: str | Path | None = None, *, require_pinned: bool = False) -> dict[str, Any]:
    """Validated convenience entry point for a local trusted GSAS-II install."""
    checked = validate_recipe(recipe)
    return GSASIIAdapter(source_path, require_pinned=require_pinned).execute_recipe(checked, workdir)


def gui_launch_command(source_path: str | Path | None = None, *,
                       project: str | Path | None = None,
                       python_executable: str = sys.executable) -> tuple[list[str], dict[str, str]]:
    """Return a fixed argv/environment to open the original GSAS-II GUI."""
    root = _source_root(source_path)
    env = os.environ.copy()
    if root:
        env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    command = [python_executable, "-c", "from GSASII.GSASIIGUI import main; main()"]
    if project is not None:
        path = Path(project).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        command.append(str(path))
    return command, env


def launch_gui(source_path: str | Path | None = None, *, project: str | Path | None = None,
               python_executable: str = sys.executable) -> subprocess.Popen:
    """Launch the upstream desktop app (requires wxPython, OpenGL and a display)."""
    command, env = gui_launch_command(source_path, project=project,
                                      python_executable=python_executable)
    return subprocess.Popen(command, env=env, shell=False)
