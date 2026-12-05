import json

import numpy as np
import pytest

from porousxrd.api import ToolRunner
from porousxrd.crystal import Atom, Cell, Crystal, Instrument
from porousxrd.diffraction import calculate_pattern
from porousxrd.io import read_pattern, write_cif
from porousxrd.mcp_server import handle
from porousxrd.powder_input import list_scans, pattern_instrument


def _xrdml_measurement(x, y, *, axis="2Theta", wavelength=1.5406, ratio=0.0):
    other = "Omega" if axis == "2Theta" else "2Theta"
    return f"""<xrdMeasurement measurementType="Scan" status="Completed">
      <usedWavelength intended="K-Alpha 1">
        <kAlpha1 unit="Angstrom">{wavelength}</kAlpha1>
        <kAlpha2 unit="Angstrom">{wavelength + .0038}</kAlpha2>
        <ratioKAlpha2KAlpha1>{ratio}</ratioKAlpha2KAlpha1>
      </usedWavelength>
      <scan scanAxis="{axis}" mode="Continuous" status="Completed">
        <dataPoints>
          <positions axis="{other}" unit="deg"><commonPosition>25</commonPosition></positions>
          <positions axis="{axis}" unit="deg">
            <startPosition>{x[0]}</startPosition><endPosition>{x[-1]}</endPosition>
          </positions>
          <commonCountingTime unit="seconds">1</commonCountingTime>
          <intensities unit="counts">{' '.join(str(float(v)) for v in y)}</intensities>
        </dataPoints>
      </scan>
    </xrdMeasurement>"""


def _write_xrdml(path, *measurements):
    path.write_text(
        '<xrdMeasurements xmlns="http://www.xrdml.com/XRDMeasurement/1.5" status="Completed">'
        + "".join(measurements) + "</xrdMeasurements>",
        encoding="utf-8",
    )


def test_vendor_scan_selection_and_physical_metadata(tmp_path):
    path = tmp_path / "series.xrdml"
    _write_xrdml(path,
                 _xrdml_measurement([20, 22], [0, 4, 9], ratio=.5),
                 _xrdml_measurement([15, 13], [25, 16, 9], wavelength=.7093),
                 _xrdml_measurement([10, 12], [8, 9, 10], axis="Omega"))
    catalog = list_scans(path)
    assert [scan["x_axis"].lower() for scan in catalog] == ["2theta", "2theta", "omega"]
    with pytest.raises(ValueError, match="3 scans"):
        read_pattern(path)
    with pytest.raises(ValueError, match="doublet"):
        pattern_instrument(read_pattern(path, scan=1), {"wavelength": 1.5406})
    profile = read_pattern(path, scan=2)
    np.testing.assert_array_equal(profile.two_theta, [13, 14, 15])
    np.testing.assert_array_equal(profile.intensity, [9, 16, 25])
    np.testing.assert_array_equal(profile.sigma, [3, 4, 5])
    assert profile.metadata["processing"] == "reversed descending scan"
    assert pattern_instrument(profile, {}).wavelength == pytest.approx(.7093)
    with pytest.raises(ValueError, match="disagrees"):
        pattern_instrument(profile, {"wavelength": 1.5406})
    with pytest.raises(ValueError, match="requires a measured 2theta"):
        read_pattern(path, scan=3)


def test_rigaku_third_column_scales_counts_and_uncertainty(tmp_path):
    path = tmp_path / "attenuated.RAS"
    path.write_text(
        '*RAS_DATA_START\n*RAS_HEADER_START\n*MEAS_SCAN_AXIS_X "2-Theta"\n'
        '*MEAS_DATA_COUNT "3"\n*HW_XG_WAVE_LENGTH_ALPHA1 "1.540593"\n'
        '*HW_XG_WAVE_LENGTH_ALPHA2 "1.544414"\n*RAS_HEADER_END\n*RAS_INT_START\n'
        '10 4 2\n11 0 1\n12 9 3\n*RAS_INT_END\n*RAS_DATA_END\n'
    )
    profile = read_pattern(path)
    np.testing.assert_array_equal(profile.intensity, [8, 0, 27])
    np.testing.assert_array_equal(profile.sigma, [4, 1, 9])
    np.testing.assert_array_equal(read_pattern(path, uniform=True).sigma, [1, 1, 1])
    with pytest.raises(ValueError, match="calibrated single"):
        pattern_instrument(profile, {})


def test_gsas_banks_use_centidegrees_and_supplied_standard_uncertainty(tmp_path):
    path = tmp_path / "banks.raw"
    path.write_text("Title\nBANK 4 3 3 CONS 1000 10 0 0 FXYE\n"
                    "1000 -2 0.25\n1010 4 1.5\n1020 0 0.5\n"
                    "BANK 9 3 3 SLOG 1000 10 0 0 FXYE\n1000 1 1\n1010 1 1\n1020 1 1\n")
    assert [scan["bank"] for scan in list_scans(path)] == ["4", "9"]
    profile = read_pattern(path, scan=1)
    np.testing.assert_allclose(profile.two_theta, [10, 10.1, 10.2])
    np.testing.assert_array_equal(profile.intensity, [-2, 4, 0])
    np.testing.assert_array_equal(profile.sigma, [.25, 1.5, .5])
    with pytest.raises(ValueError, match="SLOG"):
        read_pattern(path, scan=2)


def test_text_csv_handles_labels_without_guessing_uncertainties(tmp_path):
    path = tmp_path / "export.CSV"
    path.write_text("2θ,Intensity,Time\n10,81,60\n11,25,60\n12,4,60\n", encoding="utf-8-sig")
    np.testing.assert_array_equal(read_pattern(path).sigma, [9, 5, 2])
    path.write_text("2theta_deg,intensity,sigma\n10,81,3\n11,25,2\n12,4,1\n")
    np.testing.assert_array_equal(read_pattern(path).sigma, [3, 2, 1])
    path.write_text("Q,Intensity\n1,81\n2,25\n3,4\n")
    with pytest.raises(ValueError, match="measured 2theta"):
        read_pattern(path)


@pytest.mark.parametrize("suffix,contents", [
    ("uxd", "_DRIVE='COUPLED'\n_START=10\n_STEPSIZE=0.5\n_COUNTS\n4, 9, 16\n"),
    ("udf", "SampleIdent,standard,/\nDataAngleRange,10,11,/\nScanStepSize,0.5,/\nRawScan\n4,9,16/\n"),
])
def test_legacy_packed_profiles_reconstruct_measured_angles(tmp_path, suffix, contents):
    path = tmp_path / f"source.{suffix}"
    path.write_text(contents)
    profile = read_pattern(path)
    np.testing.assert_array_equal(profile.two_theta, [10, 10.5, 11])
    np.testing.assert_array_equal(profile.intensity, [4, 9, 16])


def test_udf_reports_a_declared_doublet_before_fitting(tmp_path):
    path = tmp_path / "standard.udf"
    path.write_text("SampleIdent,CeO2,/\nLabdaAlpha1,1.540598,/\nLabdaAlpha2,1.544426,/\n"
                    "RatioAlpha21,0.5,/\nDataAngleRange,10,11,/\nScanStepSize,0.5,/\nRawScan\n4,9,16/\n")
    profile = read_pattern(path)
    assert profile.metadata["reported_wavelengths"]["kalpha2"] == pytest.approx(1.544426)
    with pytest.raises(ValueError, match="doublet"):
        pattern_instrument(profile, {"wavelength": 1.5406})


def test_mcp_and_project_share_vendor_scan_and_geometry(tmp_path):
    crystal = Crystal(Cell(5.2, 5.2, 5.2), [Atom("Zn", [0, 0, 0], label="Zn1")], "P m -3 m")
    instrument = Instrument(wavelength=1.5406)
    x = np.linspace(10, 65, 1101)
    y = calculate_pattern(crystal, x, instrument, 2.0, 5.0)
    path = tmp_path / "measured.xrdml"
    _write_xrdml(path, _xrdml_measurement(x, np.ones_like(y)), _xrdml_measurement(x, y))
    write_cif(crystal, tmp_path / "model.cif")
    runner = ToolRunner(tmp_path)
    inspected = handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "inspect", "arguments": {"data": path.name, "list_scans": True}}}, runner)
    assert inspected["result"]["structuredContent"]["scan_count"] == 2
    config = {
        "data": path.name, "scan": 2, "instrument": {"wavelength": instrument.wavelength},
        "models": [{"id": "control", "cif": "model.cif"}],
        "geometry": {"composition": {"Zn": 1}},
        "quality": {"require_geometry": ["composition"]},
        "refinement": {"parameters": [], "pawley": False},
    }
    (tmp_path / "project.json").write_text(json.dumps(config))
    fitted = runner.execute("workflow", {"config": "project.json"})
    assert fitted["status"] == "ranked_candidates"
    assert fitted["input_data"]["scan"] == 2
    assert fitted["candidates"][0]["geometry"]["status"] == "passed"
    assert fitted["candidates"][0]["rwp_percent"] < 1e-5
