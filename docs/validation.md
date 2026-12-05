# Validation

## Instrument files in 0.4.0

On macOS arm64 with Python 3.13 we compared the imported angles and intensities point by point with the stored measurements. We also checked the recorded wavelengths, the supplied FXYE uncertainties, and the counting uncertainties generated for vendor profiles.

| Public measurement | File | Points imported |
| --- | --- | ---: |
| PANalytical Empyrean | `.xrdml` | 196 |
| Rigaku silicon | `.ras` and `.rasx` | 1,401 and 2,151 |
| APS Bruker LaB₆ | `RAW1.01` | 3,040 |
| Bruker Tumba | `RAW4.00` | 1,438 |
| FAIRmat Bruker coupled scan | `.brml` | 2,001 |
| Siemens/Bruker BT86 | `.uxd` | 2,374 |
| Yarger Lab CeO₂ standard | `.udf` | 5,246 |
| APS LaB₆ SRM 660a | `.fxye` | 132,992 |

The FAIRmat scan preserved the measured counts and flagged the variable absorber factors of 1 to 8.3. Regression tests cover scan selection, descending profiles, non-2θ axes, declared doublets, wavelength conflicts, Rigaku attenuation, and a project that passes chemistry checks on a selected scan. [xylib samples](https://github.com/wojdyr/xylib/tree/master/samples) · [Rigaku samples](https://github.com/thomasgredig/rigakuXRD) · [APS Bruker data](https://advancedphotonsource.github.io/GSAS-II-tutorials/CWInstDemo/data/) · [Bruker Tumba data](https://zenodo.org/records/17227355) · [FAIRmat samples](https://github.com/FAIRmat-NFDI/readers-xrd) · [CeO₂ data](https://github.com/yargerlab/Data/blob/fd973dd3267b666995eb5f2384e8f17d8dfd14b1/XRD/2025_06_03_CeO2_3_60_8min.udf)

The CLI project read `11bmb_3844.fxye` directly and fitted all 47,001 points from 4 to 27.5° 2θ at 0.413128 Å. Native indexing returned cubic `a = 4.156873 Å`. With the known `Pm-3m` site types and starting B coordinate `x = 0.28`, refinement gave `x = 0.199596`, Rwp 9.55%, and a Pawley-type baseline of 9.25%. The composition and minimum-contact checks passed. [APS scan and calibration files](https://advancedphotonsource.github.io/GSAS-II-tutorials/FitPeaks/data/)

## Structure workflows in 0.3.0

The checks below exercised the packaged workflow on macOS arm64 with Python 3.13. Results apply to the named observations and priors.

| Case | Accepted evidence |
| --- | --- |
| Installed synthetic demonstration | Three independent searches recover the withheld O site within 0.001 Å of an equivalent pose. The alternate CIF fails the declared Zn–O distance check. |
| Measured LaB₆ SRM 660a | The APS tutorial scan yields an indexed cubic axis of about 4.15687 Å. With `Pm-3m` and the known site types, B moves from `x = 0.28` to `x ≈ 0.19978`. Native Rwp is 9.56%. The fitted interval is 4–27.5° and retains every fourth point and its propagated uncertainty. |
| GSAS-II backend | The synthetic silicon fixture exercises GPX and CIF export, cell refinement, and Le Bail extraction through the project workflow. |
| Measured Zn-MOF local integration | With 22 measured peaks, a documented zero calibration, and a physical volume interval, GSAS-II ranks a near-monoclinic cell first. On 4,332 equal-weighted points with an existing structural model, the GSAS-II Rietveld Rwp is 17.02%, the native Rwp is 17.28% and the native Pawley-type Rwp is 9.61%. This case uses private observations and is retained as a local integration check. |

The numerical suite covers periodic chemistry, symmetry, profile fitting, direct-space search, audit, batch kernels, and the CLI/MCP integration. The GSAS-II integration test uses an installed backend when `GSASII_PATH` is provided. The measured LaB₆ case can be reproduced from the official tutorial. [APS scan and calibration files](https://advancedphotonsource.github.io/GSAS-II-tutorials/FitPeaks/data/) · [NIST SRM 660a certificate](https://www.aps.anl.gov/files/APS-Uploads/DET/Detector-Pool/Beamline-Components/NIST_Standard_Reference/660a_Certificate.pdf)

```sh
python -m pip install '.[test]'
python -m pytest -q
python benchmarks/lab6_experiment.py /path/to/11bmb_3844.fxye lab6-example
GSASII_PATH=/path/to/GSAS-II python -m pytest -q -m integration
```

The experimental standards exercise indexing and refinement under known symmetry and chemistry. They leave the success rate of blind structure solution for uncharacterized MOFs and COFs undetermined.
