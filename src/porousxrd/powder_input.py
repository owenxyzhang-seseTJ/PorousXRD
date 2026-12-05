"""Import measured profiles and retain the metadata needed by the native solver."""

from itertools import chain
from pathlib import Path
import re

import numpy as np

from porousxrd.crystal import Instrument, PowderData


PATTERN_OPTIONS = {
    "input_format": {"enum": ["auto", "text"]},
    "scan": {"type": "integer", "minimum": 1},
    "separator": {"enum": ["whitespace", "comma"]},
    "weights": {"enum": ["as_supplied", "uniform"]},
    "fit_limits": {"type": "array", "items": {"type": "number", "minimum": .001, "maximum": 179.99},
                   "minItems": 2, "maxItems": 2},
}
VENDOR_FORMATS = {
    ".xrdml": "panalytical-xrdml", ".ras": "rigaku-ras", ".rasx": "rigaku-rasx",
    ".raw": "bruker-raw", ".brml": "bruker-brml",
}
GSAS_SUFFIXES = {".fxye", ".gsas", ".gsa", ".gda", ".gss"}
GSAS_BANK = re.compile(r"^[ \t]*BANK[ \t]+", re.IGNORECASE | re.MULTILINE)
GSAS_WAVELENGTH = re.compile(r"^#[ \t]*Calibrated wavelength[ \t]*=[ \t]*([0-9.eE+-]+)",
                             re.IGNORECASE | re.MULTILINE)
TEXT_AXES = {"2theta", "2thetadeg", "2thetadegree", "2thetadegrees", "twotheta",
             "twothetadeg", "twothetadegrees"}
SIGMA_HEADERS = {"sigma", "sigmai", "esd", "stddev", "standarddeviation", "uncertainty", "intensitysigma"}


def _detect(path, input_format):
    if input_format == "text":
        return "text"
    if input_format != "auto":
        raise ValueError("input_format must be auto or text")
    suffix = path.suffix.lower()
    if suffix in GSAS_SUFFIXES:
        return "gsas"
    if suffix in {".raw", ".xml", ".dat"}:
        with path.open("rb") as stream:
            head = stream.read(16384)
        if suffix == ".raw" and head.startswith((b"RAW1.01", b"RAW4.00")):
            return VENDOR_FORMATS[suffix]
        if suffix in {".raw", ".dat"} and b"\x00" not in head and GSAS_BANK.search(head.decode("latin-1")):
            return "gsas"
        if suffix == ".raw":
            raise ValueError("Unrecognized or unsupported .raw. Use Bruker RAW1.01/RAW4.00, GSAS BANK "
                             "data, or export measured 2theta and intensity as XY/XYE/CSV.")
        if suffix == ".xml" and b"xrdMeasurements" in head:
            return VENDOR_FORMATS[".xrdml"]
    return VENDOR_FORMATS.get(suffix) or {".uxd": "bruker-uxd", ".udf": "philips-udf"}.get(suffix, "text")


def _select(scans, scan):
    if not scans:
        raise ValueError("No powder scans were found in the file.")
    if scan is None and len(scans) != 1:
        raise ValueError(f"File contains {len(scans)} scans. Use inspect --list-scans and select one "
                         "with --scan (project/MCP: scan). Scan numbers start at 1.")
    index = 1 if scan is None else scan
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 1 <= index <= len(scans):
        raise ValueError(f"scan must be an integer in 1..{len(scans)}")
    return scans[index - 1]


def _axis_name(label):
    return re.sub(r"[^a-z0-9]", "", label.lower().replace("θ", "theta"))


def _metadata(path, fmt, scan=1, count=1, **details):
    return {"source": str(path.resolve()), "file_format": fmt, "scan": scan, "scan_count": count,
            "x_axis": "2theta", "angle_unit": "degree", "processing": "none", **details}


def _read_text(path, delimiter, skiprows, sigma_column):
    with path.open(encoding="utf-8-sig") as stream:
        for _ in range(skiprows):
            next(stream, None)
        first = next((line for line in stream if line.split("#", 1)[0].strip()), "")
        if delimiter is None and path.suffix.lower() == ".csv" and "," in first:
            delimiter = ","
        labels = first.split("#", 1)[0].strip().split(delimiter)
        axis = _axis_name(labels[0]) if labels else ""
        if axis in {"q", "qainv", "qangstrom1", "d", "dspacing", "dangstrom", "tof", "time",
                    "omega", "theta", "twothetarad", "2thetarad"}:
            raise ValueError(f"The text header declares {labels[0]!r}; load measured 2theta in degrees.")
        if axis in TEXT_AXES:
            # A named auxiliary column is never silently interpreted as sigma.
            has_sigma = (sigma_column is not None and len(labels) > sigma_column
                         and _axis_name(labels[sigma_column]) in SIGMA_HEADERS)
            cols = (0, 1, sigma_column) if has_sigma else (0, 1)
            table = np.loadtxt(stream, delimiter=delimiter, usecols=cols, ndmin=2)
            sigma = table[:, 2] if has_sigma else None
        else:
            table = np.loadtxt(chain([first], stream), delimiter=delimiter, ndmin=2)
            if table.shape[1] < 2:
                raise ValueError("Powder input needs at least two columns: 2theta and intensity.")
            sigma = table[:, sigma_column] if sigma_column is not None and table.shape[1] > sigma_column else None
    info = _metadata(path, "text")
    if sigma is not None:
        info["sigma_source"] = "supplied text sigma column"
    return info, table[:, 0], table[:, 1], sigma


def _wavelengths(info, values):
    wavelengths = {}
    for key, value in values.items():
        try:
            wave = float(value)
        except (TypeError, ValueError):
            continue
        is_ratio = key == "kalpha2_kalpha1_ratio"
        if np.isfinite(wave) and (wave >= 0 if is_ratio else .01 <= wave <= 10):
            wavelengths[key] = wave
    ratio = wavelengths.get("kalpha2_kalpha1_ratio")
    info["radiation"] = "doublet_reported" if ratio is not None and ratio > 0 else "unconfirmed"
    intended = _axis_name(info.get("wavelength_intended", ""))
    single = None
    if ratio == 0:
        if intended in {"kalpha", "kalpha1", "kalpha2", "kbeta"}:
            single = wavelengths.get("kalpha1" if intended == "kalpha" else intended)
        elif not intended and (info["file_format"] != "panalytical-xrdml" or "kbeta" not in wavelengths):
            single = wavelengths.get("recorded", wavelengths.get("kalpha1"))
    if single is not None:
        info.update(radiation="single_wavelength", wavelength_angstrom=single)
    if wavelengths:
        info["reported_wavelengths"] = wavelengths


def _vendor_scans(path, fmt, scan, list_only):
    try:
        from openreadout import File, OpenReadoutError
    except ImportError as exc:
        raise RuntimeError("Install PorousXRD with its OpenReadout dependency to read this format.") from exc
    try:
        with File(path) as source:
            if source.format != fmt:
                raise ValueError(f"Expected {fmt}, but the reader identified {source.format}.")
            traces = source.traces
            experiment = source.experiment or {}
            params = experiment.get("method", {}).get("parameters", {})
            if len(traces) > 1 and fmt != "bruker-raw":
                # These readers can expose the first measurement's tube settings at file level.
                params = {}
            scans = []
            for number, trace in enumerate(traces, 1):
                extra = trace.get("extra", {})
                axis = extra.get("axis") or {}
                channels = {channel["name"]: channel for channel in trace["channels"]}
                info = _metadata(path, fmt, number, len(traces), reader="OpenReadout",
                                 vendor=experiment.get("instrument", {}).get("vendor"),
                                 points=trace["sample_count"], scan_axis=extra.get("scan_axis", axis.get("label")),
                                 intensity_unit=channels.get("intensity", {}).get("unit"))
                info["x_axis"] = "2theta" if axis.get("quantity") == "two_theta" else axis.get("label", "unknown")
                info["angle_unit"] = "degree" if axis.get("unit") == "°" else axis.get("unit")
                if "first" in axis and "last" in axis:
                    info["axis_endpoints"] = [axis["first"], axis["last"]]
                if extra.get("member"):
                    info["scan_member"] = extra["member"]
                if extra.get("status"):
                    info["acquisition_status"] = extra["status"]
                intended = params.get("wavelength_intended", {}).get("value")
                if intended:
                    info["wavelength_intended"] = intended
                wave = extra.get("wavelength_angstrom") or {}
                values = {name: params.get(key, {}).get("value") for name, key in (
                    ("kalpha1", "wavelength_kalpha1"), ("kalpha2", "wavelength_kalpha2"),
                    ("kbeta", "wavelength_kbeta"), ("kalpha2_kalpha1_ratio", "kalpha2_kalpha1_ratio"))}
                values.update(wave if isinstance(wave, dict) else {"recorded": wave})
                if "range_wavelength_angstrom" in extra:
                    values["recorded"] = extra["range_wavelength_angstrom"]
                _wavelengths(info, values)
                scans.append((info, trace["index"], channels))
            if list_only:
                return [row[0] for row in scans]
            info, index, channels = _select(scans, scan)
            _require_2theta(info)
            x = source.trace_axis(index)
            y = source.read_trace(index, channel="intensity")
            sigma = None
            if info["intensity_unit"] in {"count", "counts"}:
                sigma = np.sqrt(np.maximum(y, 1.0))
                info["sigma_source"] = "sqrt(max(counts,1)); counting approximation"
            else:
                sigma = np.ones_like(y)
                info["sigma_source"] = "constant unit weights; count uncertainty unavailable"
            if fmt.startswith("rigaku-") and "attenuation_factor" in channels:
                factors = _positive_channel(source, index, "attenuation_factor")
                if np.any(factors != 1.0):
                    y = y * factors
                    if info["intensity_unit"] in {"count", "counts"}:
                        sigma *= factors
                    info["processing"] = "applied recorded Rigaku attenuation factors"
            if fmt == "panalytical-xrdml" and {"counts", "attenuation_factor"} <= channels.keys():
                counts = source.read_trace(index, channel="counts")
                factors = _positive_channel(source, index, "attenuation_factor")
                if np.any(factors != 1.0):
                    sigma = np.sqrt(np.maximum(counts, 1.0)) * factors
                    info.update(processing="OpenReadout applied recorded XRDML attenuation factors",
                                sigma_source="attenuation-scaled counting approximation")
            if fmt == "bruker-brml" and "absorption_factor" in channels:
                factors = _positive_channel(source, index, "absorption_factor")
                if np.any(factors != factors[0]):
                    info["uncorrected_variable_absorber"] = True
                    info["absorber_factor_range"] = [float(factors.min()), float(factors.max())]
            if "counting_time" in channels and info["intensity_unit"] in {"count", "counts"}:
                time = _positive_channel(source, index, "counting_time")
                if np.any(time != time[0]):
                    y, sigma = y / time, sigma / time
                    procedure = "converted counts and uncertainties to counts/s using point dwell times"
                    old = info["processing"]
                    info.update(intensity_unit="counts/s",
                                processing=procedure if old == "none" else f"{old}, then {procedure}",
                                sigma_source="counting approximation propagated through dwell-time normalization")
            return info, x, y, sigma
    except OpenReadoutError as exc:
        raise ValueError(f"Cannot read {fmt}: {exc}") from exc


def _positive_channel(source, index, name):
    values = source.read_trace(index, channel=name)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"Scan has invalid {name} values.")
    return values


def _require_2theta(info):
    if info["x_axis"] != "2theta" or info["angle_unit"] != "degree":
        raise ValueError(f"Scan {info['scan']} uses {info['x_axis']} ({info['angle_unit']}). "
                         "PorousXRD requires a measured 2theta axis in degrees.")


def _gsas_scans(path, scan, list_only, use_sigma):
    content = path.read_text(encoding="utf-8-sig")
    matches = list(GSAS_BANK.finditer(content))
    calibrated = GSAS_WAVELENGTH.search(content, 0, matches[0].start()) if len(matches) == 1 else None
    scans = []
    for number, match in enumerate(matches, 1):
        end = content.find("\n", match.end())
        if end == -1:
            end = len(content)
        header = content[match.start():end].split()
        if len(header) < 6:
            raise ValueError("Invalid GSAS BANK header.")
        axis, kind = header[4].upper(), header[-1].upper()
        native = axis in {"CONS", "CONST"}
        info = _metadata(path, "gsas", number, len(matches), bank=header[1], bank_type=axis,
                         data_encoding=kind, points=int(header[2]),
                         processing="converted GSAS centidegrees to degrees" if native else "none")
        if not native:
            info.update(x_axis=axis, angle_unit=None)
        if calibrated:
            _wavelengths(info, {"recorded": calibrated[1]})
        scans.append((info, end + 1, matches[number].start() if number < len(matches) else len(content)))
    if list_only:
        if not scans:
            raise ValueError("No GSAS BANK records were found.")
        return [row[0] for row in scans]
    info, start, end = _select(scans, scan)
    _require_2theta(info)
    kind = info["data_encoding"]
    if kind not in {"FXY", "FXYE"}:
        raise ValueError(f"Unsupported GSAS {kind} bank. Export a constant-wavelength FXYE or XYE profile.")
    table = np.loadtxt(content[start:end].splitlines(), ndmin=2)
    if table.shape != (info["points"], 3 if kind == "FXYE" else 2):
        raise ValueError("GSAS BANK point count or number of columns disagrees with the header.")
    sigma = table[:, 2] if kind == "FXYE" and use_sigma else None
    if sigma is not None:
        info["sigma_source"] = "supplied FXYE intensity sigma"
    return info, table[:, 0] / 100.0, table[:, 1], sigma


def _uxd_scans(path, scan, list_only):
    shared, local = {}, {}
    blocks = []
    section = None
    markers = {"_COUNTS", "_CPS", "_2THETACOUNTS", "_2THETACPS", "_2THETACOUNTSTIME"}
    for raw in path.read_text(encoding="latin-1").splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        key, sep, value = line.partition("=")
        key = key.strip().upper()
        if key == "_DRIVE":
            local = {}
        if key.startswith("_"):
            section = None
        if key in markers:
            section = []
            blocks.append((key, shared | local, section))
        elif key.startswith("_") and sep:
            target = local if local or key == "_DRIVE" else shared
            target[key] = value.strip().strip("'\x22")
        elif section is not None:
            section.append(line.replace(",", " "))
    scans = []
    for number, (kind, header, rows) in enumerate(blocks, 1):
        drive = _axis_name(header.get("_DRIVE", ""))
        angular = drive in {"coupled", "2theta", "twotheta", "detector", "gonio", "2thetaomega"}
        info = _metadata(path, "bruker-uxd", number, len(blocks), scan_axis=header.get("_DRIVE"),
                         intensity_unit="counts/s" if kind.endswith("CPS") else "counts",
                         points=len(rows) if kind.startswith("_2THETA") else sum(len(row.split()) for row in rows))
        if not angular:
            info.update(x_axis=drive or "unknown", angle_unit=None)
        if header.get("_WL_UNIT", "A").lower() in {"a", "angstrom", "å"}:
            _wavelengths(info, {name: header.get(key) for name, key in (
                ("kalpha1", "_WL1"), ("kalpha2", "_WL2"), ("kbeta", "_WL3"),
                ("kalpha2_kalpha1_ratio", "_WLRATIO"), ("recorded", "_RANGE_WL"))})
        scans.append((info, kind, header, rows))
    if list_only and scans:
        return [row[0] for row in scans]
    info, kind, header, rows = _select(scans, scan)
    _require_2theta(info)
    if kind.startswith("_2THETA"):
        table = np.loadtxt(rows, ndmin=2)
        expected = 3 if kind == "_2THETACOUNTSTIME" else 2
        if table.shape[1] != expected:
            raise ValueError(f"UXD {kind} requires {expected} columns.")
        x, y = table[:, :2].T
        if expected == 3:
            time = table[:, 2]
            if not np.all(np.isfinite(time) & (time > 0)):
                raise ValueError("Invalid UXD counting time.")
            if np.any(time != time[0]):
                info.update(intensity_unit="counts/s", processing="converted counts to counts/s using point dwell times",
                            sigma_source="counting approximation propagated through dwell-time normalization")
                return info, x, y / time, np.sqrt(np.maximum(y, 1.0)) / time
    else:
        if not {"_START", "_STEPSIZE"} <= header.keys():
            raise ValueError("UXD packed scan requires _START and _STEPSIZE.")
        y = np.array(" ".join(rows).split(), dtype=float)
        x = float(header["_START"]) + float(header["_STEPSIZE"]) * np.arange(len(y))
    sigma = None
    if info["intensity_unit"] == "counts/s":
        sigma = np.ones_like(y)
        info["sigma_source"] = "constant unit weights; count uncertainty unavailable"
    return info, x, y, sigma


def _read_udf(path):
    header, marker, body = path.read_text(encoding="latin-1").partition("\nRawScan")
    entries = {parts[0].strip(): parts[1:-1] for line in header.splitlines() if "," in line
               for parts in [line.split(",")]}
    if not marker or not {"SampleIdent", "DataAngleRange", "ScanStepSize"} <= entries.keys():
        raise ValueError("Expected a Philips UDF RawScan with DataAngleRange and ScanStepSize.")
    start, stop = map(float, entries["DataAngleRange"])
    step, = map(float, entries["ScanStepSize"])
    values, end, trailing = body.partition("/")
    if not end or trailing.strip():
        raise ValueError("Expected exactly one terminated Philips UDF RawScan.")
    y = np.array(values.replace(",", " ").split(), dtype=float)
    x = start + step * np.arange(len(y))
    if len(x) < 3 or not np.isclose(x[-1], stop, rtol=0., atol=1e-3):
        raise ValueError("Philips UDF point count disagrees with DataAngleRange and ScanStepSize.")
    info = _metadata(path, "philips-udf", intensity_unit="counts")
    _wavelengths(info, {name: next(iter(entries.get(key, [])), None) for name, key in (
        ("kalpha1", "LabdaAlpha1"), ("kalpha2", "LabdaAlpha2"),
        ("kalpha2_kalpha1_ratio", "RatioAlpha21"))})
    return info, x, y, None


def _read(path, scan, input_format, delimiter=None, skiprows=0, sigma_column=2, list_only=False):
    fmt = _detect(path, input_format)
    if fmt in VENDOR_FORMATS.values():
        return _vendor_scans(path, fmt, scan, list_only)
    if fmt == "gsas":
        return _gsas_scans(path, scan, list_only, sigma_column is not None)
    if fmt == "bruker-uxd":
        return _uxd_scans(path, scan, list_only)
    _select([None], scan)
    if fmt == "philips-udf":
        result = _read_udf(path)
    else:
        result = _read_text(path, delimiter, skiprows, sigma_column)
    if list_only:
        info, x, _, _ = result
        if not len(x):
            raise ValueError("No powder points were found in the file.")
        return [dict(info, points=len(x), axis_endpoints=[x[0], x[-1]])]
    return result


def list_scans(path, *, input_format="auto", delimiter=None):
    """Describe the one-based scans in a file, including unsupported vendor axes."""
    return _read(Path(path), None, input_format, delimiter=delimiter, list_only=True)


def read_pattern(path, *, delimiter=None, skiprows=0, sigma_column=2, scan=None,
                 input_format="auto", fit_limits=None, uniform=False):
    """Read one measured 2theta profile. Text columns are zero-based; scans start at 1."""
    info, x, y, sigma = _read(Path(path), scan, input_format, delimiter, skiprows,
                              None if uniform else sigma_column)
    if info["file_format"] != "text" and np.all(np.diff(x) < 0):
        x, y = x[::-1], y[::-1]
        if sigma is not None:
            sigma = sigma[::-1]
        method = "reversed descending scan"
        info["processing"] = method if info["processing"] == "none" else f"{info['processing']}, then {method}"
    if fit_limits is not None:
        lo, hi = fit_limits
        if not lo < hi:
            raise ValueError("fit_limits must have increasing endpoints")
        use = (x >= lo) & (x <= hi)
        x, y = x[use], y[use]
        if sigma is not None:
            sigma = sigma[use]
    if uniform:
        sigma = np.ones_like(y)
        info["sigma_source"] = "constant unit weights"
    return PowderData(x, y, sigma, info)


def pattern_instrument(data, instrument):
    """Resolve a calibrated single wavelength while retaining legacy text defaults."""
    info = data.metadata
    settings = dict(instrument)
    if info.get("radiation") == "doublet_reported":
        raise ValueError("The scan reports a Kalpha1/Kalpha2 doublet. The native solver needs a "
                         "validated single-wavelength profile. Inspect the scan or use a doublet-capable refinement.")
    if info.get("uncorrected_variable_absorber"):
        raise ValueError("The BRML scan includes variable absorber factors. Supply a corrected 2theta profile for fitting.")
    if info.get("acquisition_status", "Completed").lower() not in {"completed", "measured"}:
        raise ValueError("The instrument marks the scan as incomplete. Review it and export a validated profile.")
    known = info.get("wavelength_angstrom")
    configured = settings.get("wavelength")
    reference = known if known is not None else info.get("reported_wavelengths", {}).get("recorded")
    if configured is not None and reference is not None and abs(configured - reference) > .0005:
        raise ValueError(f"Configured wavelength {configured:g} Å disagrees with the scan ({reference:g} Å).")
    if known is not None:
        settings.setdefault("wavelength", known)
    elif configured is None and info["file_format"] != "text":
        raise ValueError("Supply the calibrated single X-ray wavelength in ångströms (--wavelength or "
                         "instrument.wavelength). This file does not establish it.")
    return Instrument(**settings)
