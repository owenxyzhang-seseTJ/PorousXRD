# PorousXRD interfaces

Install the project and use `porousxrd schema` for the current JSON schemas. The `workflow` tool takes `config`, a file in the workspace. `index_pattern` takes a measured `data` file and a calibrated `instrument` and writes a crystallographic cell list. Both are available through CLI and MCP.

Existing tools include `index` for calibrated peak lists, `solve` for cell-and-fragment problems, `refine`, `extract`, `phase_retrieve`, `screen`, `screen_batch`, `simulate`, `inspect`, `backend_status`, and `gsasii_recipe`. `phase_retrieve` expects indexed scalar amplitudes and outputs a density grid. Overlapped powder amplitudes and final atom assignment require additional evidence.

Profile tools and project files accept one-based `scan`, `input_format`, `separator`, `fit_limits`, and `weights`. `inspect` also accepts `list_scans: true` to enumerate scans and their available axis and wavelength metadata. Fits report the chosen input in `input_data`. Python retains `porousxrd.io.read_pattern`. [Instrument inputs and conventions](docs/project.md#inputs)

`ToolRunner.execute` returns JSON-compatible data and the location of immutable run results. Files are resolved inside its configured workspace. All project inputs, including nested models and instrument files, are tracked in the local run journal. Version 0.3.0 uses a BLAKE2b journal and opens a separate journal in a workspace with a legacy version 0.2.0 file.

The numerical Python APIs preserve the native classes `Cell`, `Crystal`, `Atom`, `PowderData`, `Instrument`, `Refiner` and `FragmentModel`. Use the package imports for research code and the project schema for runnable experiments. [Project contract](docs/project.md)
