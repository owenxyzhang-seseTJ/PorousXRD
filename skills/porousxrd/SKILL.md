---
name: porousxrd
description: Use PorousXRD and GSAS-II to import instrument powder profiles, index constant-wavelength X-ray patterns, search rigid fragments, compare CIF candidates, and audit powder-structure claims for MOFs, COFs, and related crystals.
---

# PorousXRD

Choose the calculation that resolves the user's structural question. Reuse calibrated inputs and earlier results. If several hypotheses explain the data, select a discriminating comparison and keep plausible alternatives.

Use the installed CLI or local MCP tools in the selected workspace. Check `porousxrd --version` or `backend-status` when capabilities matter. GSAS-II uses its Python environment with `GSASII_PATH` or `--gsasii-source`. See [project files and commands](references/projects.md).

## Measured data

Identify the sample and scan with `inspect FILE --list-scans` or MCP `inspect` with `list_scans: true`. Use the measured 2θ axis in degrees, including a converted equivalent axis. Confirm its wavelength from the optics, processing or calibration. A Kα₁/Kα₂ doublet requires a compatible refinement or a validated single-wavelength profile. Obtain a 2θ–intensity export for unsupported formats. Read `sigma_source` and use `weights: uniform` for normalized data without count uncertainties.

## Choose from the evidence

- For peak positions without a cell, use `index-pattern`, MCP `index_pattern` or project `indexing`. Keep the peak list and several metric hypotheses. Constrain volume or density when large cells could give chance matches. Use GSAS-II for triclinic indexing or on request.
- Compare CIF candidates together with `workflow`. Match wavelength, observation window, weights and free parameters. Use fixed coordinates to test proposed structures.
- For fragment search specify cell, symmetry, complete unwrapped fragments, fixed sites and distance intervals. `index_rank` selects a metric in the reported conventional axes. Compare independent seeds and competing topologies on equal terms.

Before structure search and after refinement, [audit chemistry](references/chemistry.md). Check formula, charge, occupancy, complete periodic ligands and donor identities. Preserve bonded groups and allow chemically plausible torsions. Declare `geometry` distances and periodic contacts, count real donor images with `coordination` and enforce relevant checks with `quality.require_geometry`. With partial chemistry, use indexing, an intensity baseline or fixed-coordinate comparison.

Read `report.md` and `result.json`. Evaluate geometry alongside residuals, the Pawley or Le Bail gap and pose reproducibility. Recheck exported CIFs for intended and unexpected contacts. GSAS-II crosschecks need a modern `.instprm`, recorded geometry, matching wavelength and `positive_widths`. Report backend, weights, geometry failures and which results come from synthetic recovery or experiment.
