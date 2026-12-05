# PorousXRD

PorousXRD compares structural hypotheses for MOFs, COFs, and related crystals against a powder diffraction pattern. It has its own constant-wavelength X-ray solver and can use **GSAS-II** for cell indexing, Rietveld refinement, and Le Bail extraction. [中文说明](docs/README.zh-CN.md)

Give this repository URL to an agent to install the Codex Skill and the native PorousXRD solver together. [Agent installation instructions](AGENTS.md)

## How PorousXRD differs from GSAS-II

GSAS-II is a general-purpose diffraction suite with a GUI, Python scripting, crystallographic restraints, and direct-space rigid-body search. PorousXRD focuses on comparing competing porous-crystal models under one set of diffraction and chemistry checks. [GSAS-II tutorials](https://advancedphotonsource.github.io/GSAS-II-tutorials/tutorials.html) · [GSAS-II scripting API](https://gsas-ii.readthedocs.io/en/latest/GSASIIscriptable.html)

| Task | GSAS-II | PorousXRD |
| --- | --- | --- |
| Indexing and profile fits | Provides Bravais indexing, including triclinic, plus Rietveld, Pawley, and Le Bail methods. Its wider scope includes neutron and time-of-flight data. | Provides native indexing, profile refinement, and a Pawley-type intensity baseline for constant-wavelength X-rays. A project can also call the GSAS-II indexer and run Rietveld and Le Bail checks on shortlisted models. |
| Direct-space search and screening | Provides Monte Carlo / simulated annealing with atoms or rigid bodies. | Searches declared fragments against the whole powder profile using Sobol starts and differential evolution. It tracks results across seeds and offers fixed-physics batch scoring of CIF libraries through NumPy or optional Numba. |
| Chemical checks and model ranking | Provides crystallographic restraints and refinement diagnostics. | Compares hypotheses with the same observation window, weights, and requested refinement parameters. Declared composition, bond intervals, coordination counts by periodic image, and contact checks affect which candidates can be shortlisted. PorousXRD reapplies the checks to the GSAS-II CIF export. |
| Project execution and review | Works through the GUI or `GSASIIscriptable` with `.gpx` projects. | One `project.json` specifies the competing CIFs or fragment searches. The same workflow runs through the CLI, MCP, or Codex Skill and saves fitted profiles, CIFs, and reasons for rejection. |

For example, if you declare ZnN₂O₂ for each Zn site, a candidate that fails the periodic donor counts stays in review even if it has the lowest Rwp. The candidate and its profile remain available for inspection. [Project configuration](docs/project.md) · [Chemistry checks](skills/porousxrd/references/chemistry.md) · [Supported workflows](docs/feature_matrix.md)

## Import measured powder profiles

PorousXRD can read these instrument files directly through its CLI, JSON project and MCP tools. The solver installation includes the file readers.

| Instrument or export | Input |
| --- | --- |
| Bruker and Siemens | `.brml`, Bruker `.raw` with a `RAW1.01` or `RAW4.00` signature, and powder `.uxd` |
| Malvern Panalytical and legacy Philips | `.xrdml` and Philips `.udf` RawScan |
| Rigaku | `.ras` and `.rasx` |
| Shimadzu, STOE and other instruments | Measured 2θ–intensity text exports such as `.xy`, `.xye` or `.csv` |
| GSAS / synchrotron exports | Constant-wavelength `BANK` records encoded as FXY or FXYE |

```sh
porousxrd --workspace work inspect sample.xrdml --list-scans
porousxrd --workspace work inspect sample.xrdml --scan 1
```

For a file with several scans, select one with `--scan` or the project field `scan`. Inspection reports the measured axis and available wavelength metadata. A native fit requires a single constant X-ray wavelength and measured 2θ in degrees. Known Kα₁/Kα₂ doublets, rocking curves and TOF banks require a workflow appropriate to their measurement. [Input conventions](docs/project.md#inputs) · [Measured-file validation](docs/validation.md)

## Install and run

Python 3.10 or newer is required.

```sh
python -m pip install porousxrd-0.4.0-py3-none-any.whl
porousxrd --workspace demo demo
porousxrd --workspace demo workflow demo.json
```

Get the wheel from [Releases](https://github.com/owenxyzhang-seseTJ/PorousXRD/releases) or run `python -m pip install .` from a checkout. The example generates a synthetic two-site spectrum, searches one withheld site using three seeds, and compares it with a competing CIF. Open the `report_file` printed at the end.

## Work with GSAS-II

Install [GSAS-II](https://advancedphotonsource.github.io/GSAS-II-tutorials/install.html) with its compiled modules. In its Python environment install PorousXRD and run:

```sh
export GSASII_PATH=/path/to/GSAS-II
porousxrd --workspace project backend-status
porousxrd --workspace project index-pattern measured.xye \
  --wavelength 1.54056 --backend gsasii --systems monoclinic triclinic
porousxrd --workspace project workflow project.json
```

The GSAS-II path contains `GSASII/GSASIIscriptable.py`. `--gsasii-source` is an alternative to the environment variable. GSAS-II returns Bravais-cell hypotheses, including triclinic cells. When a project also declares a compatible `.instprm`, the workflow can run Rietveld and fixed-profile Le Bail comparisons and save GPX, CIF, and CSV. [Backend setup](docs/gsasii_setup.md)

## Set up a project

- Supply the measured `2θ`, intensity and, when available, uncertainty. Record the wavelength of the angle axis. Select uniform weights explicitly for normalized intensities with no count uncertainties.
- Start with indexing, previously proposed CIFs, or rigid fragments. A direct-space search uses a cell, a candidate space group, the fragment geometry, and any known fixed sites.
- Declare composition and relevant contact or coordination distances. The report preserves rejected candidates and records the Pawley gap, rank diagnostics, and recurrence across seeds.

The native inverse workflow covers resolved Bragg profiles from one constant X-ray wavelength. Results are structural hypotheses. Space-group assignment, indexing uniqueness, and chemically unique topology require independent evidence. [Project JSON and output fields](docs/project.md) · [Validation](docs/validation.md)

## Codex Skill and MCP

The [Skill](skills/porousxrd/SKILL.md) supports preparing a project, using GSAS-II, and interpreting failed or ambiguous results. Copy `skills/porousxrd` into a Codex skills directory or install the Skill ZIP from the release. Invoke `$porousxrd` with the measured data and known crystallographic inputs. [Skill files](skills/porousxrd)

Run this command to register the optional MCP server.

```sh
codex mcp add porousxrd -- porousxrd-mcp --workspace /absolute/path/to/project
```

Set `GSASII_PATH` in the MCP environment or pass `--gsasii-source`. The server is local stdio. `porousxrd schema` prints the accepted tools and project schema.

## License

PorousXRD is licensed under BSD-3-Clause. The XRDML, Bruker RAW/BRML and Rigaku readers use OpenReadout (MIT or Apache-2.0). GSAS-II is installed separately and retains the Argonne license and its third-party notices. [LICENSE](LICENSE) · [OpenReadout](https://openreadout.github.io/openreadout/formats/xrd.html) · [GSAS-II attribution](vendor_metadata/NOTICE.txt)
