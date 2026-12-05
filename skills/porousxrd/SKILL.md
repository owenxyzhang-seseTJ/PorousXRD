---
name: porousxrd
description: Use PorousXRD and GSAS-II to import instrument powder profiles, index constant-wavelength X-ray patterns, search rigid fragments, compare CIF candidates, and audit powder-structure claims for MOFs, COFs, and related crystals.
---

# PorousXRD

Use the installed `porousxrd` CLI or the local `workflow` and `index_pattern` MCP tools. Keep the powder profile, calibration, and structural inputs in the selected workspace. `porousxrd --version` identifies the installed release. For GSAS-II use its Python environment with `GSASII_PATH` or `--gsasii-source` and check `backend-status`.

## Verify the measured input

Run `inspect FILE --list-scans` or call MCP `inspect` with `list_scans: true` to read a vendor file's scan metadata. For multiple scans, identify the intended sample and measurement before setting `scan`. Confirm the measured 2θ axis in degrees and the wavelength of that axis from the file or calibration record. If a file lists both emission wavelengths, check the optics or processing for evidence of which radiation reached the detector. A file reporting a Kα₁/Kα₂ doublet needs a doublet-capable refinement or a validated single-wavelength profile for native modeling. Request a 2θ–intensity export if the format is unsupported. Read `sigma_source` before comparing fit residuals. [Commands and fields](references/projects.md)

## Choose the calculation and chemical constraints

- **Peak positions and no proposed cell.** Confirm the axis and its wavelength. Run `index-pattern` or a project containing `indexing`. Select GSAS-II for triclinic searches or when requested. Use a justified volume or density range when large cells can match peaks by chance. Keep several metric hypotheses and record the actual peak list.
- **CIF candidates.** Use one `workflow` project for the candidates. Keep the wavelength, observation window, weights, and free parameters comparable. Fixed-coordinate controls are appropriate when testing proposed structures.
- **Known fragments.** Declare the candidate space group, cell, fragment geometry, and any fixed sites. `index_rank` can supply the selected metric while the fragment file supplies symmetry and chemistry. Use multiple seeds and explicit distance intervals, then check retained alternatives. `index_rank` uses the reported conventional axes.

Before scheduling a structure search or releasing coordinates, build a chemistry ledger from the user's evidence. Confirm charge and occupancy bookkeeping, complete periodic ligands, and the metal donor identities. Unwrap complete fragments across cell boundaries. Keep bonded parts together and constrain only chemically plausible torsions and coordination changes. If topology is uncertain, schedule explicit competing hypotheses under the same profile settings.

Declare formula, covalent and coordination distances, and periodic contacts in `geometry`. Use `coordination` to count actual donor images and `quality.require_geometry` to require the checks relevant to the claim. With incomplete chemistry, run indexing, an intensity baseline, or a fixed-coordinate comparison and keep the structural claim open. [Chemical audit reference](references/chemistry.md)

## Read the outcome

Open the run's `report.md` and `result.json`. Read the geometry results before choosing by residual. Report the actual backend, uncertainty policy, fit residual and Pawley or Le Bail gap when available, geometric failures, and whether independent searches returned the same pose. Recheck the exported CIF after any cell or coordinate release. Check both declared donor bonds and unexpected nearby donors. Keep experimental observations and synthetic recovery results distinct.

A GSAS-II project crosscheck requires a modern `.instprm` and the recorded geometry. Check `positive_widths` and the matched wavelength before using the result. Use measured 2θ values as supplied, including an already converted equivalent axis. When a normalized profile lacks count uncertainties, specify `weights: uniform` and describe the comparison as equal-weighted.

Read the [project reference](references/projects.md) for the file layout and commands.
