# Project file and run results

Use `porousxrd schema` to read the current field definitions. `porousxrd --workspace demo demo` creates the synthetic fixture and a valid starter project. The JSON paths are relative to the workspace.

```sh
porousxrd --workspace work inspect sample.rasx --list-scans
porousxrd --workspace work inspect sample.rasx --scan 1
porousxrd --workspace work index-pattern sample.xye --wavelength 1.54056 --backend gsasii --systems monoclinic triclinic
porousxrd --workspace work workflow project.json
```

Set `data` to the original powder file. The solver recognizes XRDML, RAS/RASX, Bruker BRML and RAW1.01/RAW4.00, UXD, UDF RawScan, GSAS FXY/FXYE, and numeric 2θ–intensity tables. Set `scan` when the file contains multiple scans. Check `input_data` for the selected scan, wavelength and uncertainty policy.

A project can contain `indexing`, `models`, or both. Use `cif` for a complete trial model and `fragment_model` for a known-fragment search. The latter accepts optional `index_rank`, search seeds, and a full-objective budget. Its ASU labels are `<fragment name>_<zero-based fragment index>_<zero-based atom index>`. Geometry `distances` identify a source label, eligible partner labels, and an interval in ångströms. `composition` counts occupancies in the expanded conventional cell.

The run directory has `result.json`, `report.md`, `cells.csv` and `peaks.csv` when indexing ran, and `candidate.cif` and `profile.csv` for each fitted model. GSAS-II output includes a GPX, a CIF, and weighted profiles. `highest_ranked` is a screening result. If it is null, review `quality_issues`, stage errors, and alternatives before drawing a structural conclusion.
