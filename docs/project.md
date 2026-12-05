# Powder project files

A project is a JSON file inside the work directory. Run `porousxrd --workspace work workflow project.json`. Project paths are relative to that work directory. `porousxrd schema` prints the complete schema.

## Inputs

- `data` points to an instrument file or a text export. `porousxrd inspect FILE --list-scans` shows the order of scans. Set `scan` to a one-based ordinal when a file contains multiple scans or GSAS banks. The reported bank label can differ from its ordinal. A leading `#` marks a comment in numerical text exports. The columns are 2θ in degrees, intensity and optional one-sigma intensity uncertainty. Comma-separated `.csv` is detected automatically. Use `separator: "comma"` for other comma-separated files. To read a verified numeric export with a vendor extension, set `input_format: "text"`.
- `instrument` requires explicit `wavelength` in ångströms. `zero` is measured minus ideal 2θ in degrees. `u`, `v`, and `w` define the native squared FWHM in degrees squared and `eta` is the Lorentzian fraction. Supply a separate calibrated `.instprm` for GSAS-II.
- `fit_limits` optionally crops to one shared two-theta interval; intensities are preserved.
- `indexing` accepts auto, native or GSAS-II backends, Bravais systems, centerings, an optional measured-angle `peak_positions` array, prominence, physical `length_bounds` and `volume_bounds`, and search budgets. The native backend uses a line-density penalty. The GSAS-II branch sorts by its own M20 and keeps X20. Equivalent primitive metrics are merged before ranking.
- `models` contains candidate objects. Use `cif` for a complete structure. Use `fragment_model` for a known-fragment trial. `index_rank` substitutes a chosen conventional cell from the indexing stage into that fragment model. Its axes must suit the declared space group. An indexed cell alone yields cell hypotheses.

Instrument formats include XRDML, Bruker BRML and RAW1.01/RAW4.00, Bruker/Siemens UXD, Philips UDF RawScan, Rigaku RAS/RASX, and constant-wavelength GSAS FXY or FXYE banks. Older proprietary files and other instruments can enter as documented 2θ–intensity exports. The loader converts GSAS centidegrees to degrees. It reverses a descending vendor scan with its intensities and uncertainties.

The loader preserves supplied FXYE and XYE uncertainties. For counts without supplied errors it uses `sqrt(max(I,1))`. It propagates recorded attenuation corrections in RAS/RASX and XRDML when the underlying counts are available. When point dwell times vary in a counting trace, it divides counts and their uncertainties by those times. BRML scans with variable absorber factors can be inspected and require a corrected export for fitting. For a rate profile without count uncertainties the vendor reader uses unit weights. Set `weights: "uniform"` to request unit weights explicitly, including for normalized numeric exports. The output records the import and uncertainty choices in `input_data`.

Check the documented radiation and optics before supplying `instrument.wavelength`. Files can list source emission lines even when the optical setup selects one line. A positive reported Kα₂/Kα₁ ratio blocks the native fit. A configured wavelength that disagrees with the recorded wavelength by more than 0.0005 Å also blocks the fit. Use the wavelength corresponding to the current angle axis for a calibrated equivalent-2θ export.

```json
{
  "data": "sample.xye",
  "instrument": {"wavelength": 1.54056, "zero": 0.05, "w": 0.0144},
  "fit_limits": [5, 55],
  "indexing": {"backend": "gsasii", "systems": ["monoclinic", "triclinic"], "volume_bounds": [800, 1600]},
  "models": [{"id": "phase-a", "cif": "phase_a.cif"}, {"id": "phase-b", "cif": "phase_b.cif"}],
  "geometry": {"min_contact": 0.8},
  "refinement": {"parameters": ["zero", "profile"], "background_degree": 4, "pawley": true},
  "quality": {"max_rwp_percent": 20, "max_pawley_gap_pp": 5, "min_net_correlation": 0.95},
  "gsasii": {"instrument": "calibrated.instprm", "geometry": "Debye-Scherrer", "keep": 2, "lebail_passes": 5}
}
```

The sample limits are examples. Choose angular ranges, geometry, and decision thresholds appropriate to the measurement. A candidate must satisfy the declared checks to receive a `highest_ranked` result.

## Chemistry and direct-space search

Set a common `geometry` in the project and override individual criteria in a model. `composition` is the occupancy-weighted atom count in the conventional cell. `min_contact` checks occupied symmetry-expanded sites under periodic boundaries. `contact_exclusions` can declare a pair of mutually exclusive disorder labels. `distances` checks whether at least one nominated partner satisfies an interval. `symmetry_mates: true` includes partner symmetry images. The same interval contributes a soft term during fragment search and is checked again on the exported candidate. `coordination` counts distinct periodic images by donor element and distance interval and can report secondary contacts. `quality.require_geometry` takes chemical checks that must be present before a model is selected. [Examples and interpretation](../skills/porousxrd/references/chemistry.md)

```json
{
  "id": "known-linker",
  "fragment_model": "linker_model.json",
  "index_rank": 1,
  "search": {"seeds": [2, 7, 17], "max_evaluations": 10000, "keep_per_seed": 2},
  "geometry": {"distances": [{"atom": "Zn1", "partners": ["linker_0_0", "linker_0_1"], "range": [1.8, 2.4]}]}
}
```

The fragment JSON specifies `cell`, `spacegroup`, `fixed_atoms`, and `fragments`. Each fragment contains `elements` and Cartesian `cartesian` coordinates in ångströms. It can supply a fixed occupancy, Uiso, and explicit torsions. Movable labels have the form `<name>_<zero-based fragment index>_<zero-based atom index>`. [Runnable fragment model](../examples/fragment_model.json)

`refinement.parameters: []` keeps the atom model, cell, and instrument fixed while fitting the scale and background. The default releases the native zero and profile. All candidates use the same requested freedoms. Pawley fitting uses the same candidate metric, angle grid, weights and final native profile. Its overlap diagnostics matter when interpreting individual intensities.

## Output

| File | Contents |
| --- | --- |
| `result.json`, `report.md` | Ranked candidates, settings, geometry and numerical diagnostics, run status |
| `peaks.csv`, `cells.csv`, `index.json` | Peaks, Bravais and metric hypotheses, engine, search bounds |
| `candidates/<model>/<trial>/candidate.cif` | Native candidate coordinates |
| `candidates/<model>/<trial>/profile.csv` | Measured and calculated profile, background, residual and optional Pawley baseline |
| `gsasii/` | Optional GSAS-II project, fit profile, exported CIF and Le Bail trace |

`ranked_candidates` indicates that at least one candidate passed the active checks. `review_required` preserves ranked data when all evaluated models fail a declared check. Geometry without user-declared checks is marked `not_assessed`. `indexed` indicates metric hypotheses only. `unique_structure_proven` is always false. For repeated fragment trials, `recurring_seeds` compares labelled sites in compatible cells using the stated Cartesian tolerance.
