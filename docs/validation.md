# Validation for 0.3.0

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
