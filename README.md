# PorousXRD

PorousXRD connects **GSAS-II** indexing and refinement with native direct-space structure search for constant-wavelength X-ray powder diffraction. A project runs on one observation window and keeps the ranked CIFs, fit and difference profiles, chemical checks, and settings. The CLI, local MCP server, and Codex Skill call the same numerical workflows.

Give this repository URL to an agent to install the Codex Skill and the native PorousXRD solver together. [Agent installation instructions](AGENTS.md)

## Install and run

Python 3.10 or newer is required.

```sh
python -m pip install porousxrd-0.3.0-py3-none-any.whl
porousxrd --workspace demo demo
porousxrd --workspace demo workflow demo.json
```

Get the wheel from [Releases](https://github.com/owenxyzhang-seseTJ/PorousXRD/releases) or run `python -m pip install .` from a checkout. The example generates a synthetic two-site spectrum, searches one withheld site using three seeds, and compares it with a competing CIF. Open the `report_file` printed at the end. [中文快速使用](docs/README.zh-CN.md)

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

PorousXRD is licensed under BSD-3-Clause. GSAS-II is installed separately and retains the Argonne license and its third-party notices. [LICENSE](LICENSE) · [GSAS-II attribution](vendor_metadata/NOTICE.txt)
