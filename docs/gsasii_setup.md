# GSAS-II setup

Install GSAS-II with its NumPy-compatible compiled modules using the upstream platform instructions. Install PorousXRD with the Python interpreter from that installation so the script API, numerical modules and CIF reader can load in the same process. [Official installation guide](https://advancedphotonsource.github.io/GSAS-II-tutorials/install.html) · [GSAS-II repository](https://github.com/AdvancedPhotonSource/GSAS-II)

```sh
/path/to/GSAS-II/python -m pip install /path/to/porousxrd-0.4.0-py3-none-any.whl
porousxrd --gsasii-source /path/to/GSAS-II --workspace work backend-status
```

Use the `porousxrd` executable installed in the same Python environment. `--gsasii-source` and `GSASII_PATH` refer to the folder containing `GSASII/GSASIIscriptable.py`. The status check exercises the compiled profile and symmetry routines and opens a new script project. A working GUI is independent of this check.

PorousXRD 0.3.0 was validated against upstream revision `660e83b57ea361249c205fb2baf1729b7089a4ca` on macOS arm64 with the installed compiled modules. The project report records the upstream revision when available. [Validated GSAS-II revision](https://github.com/AdvancedPhotonSource/GSAS-II/tree/660e83b57ea361249c205fb2baf1729b7089a4ca)

Use a modern single-wavelength `.instprm` for integrated comparisons. The workflow checks that its wavelength matches the project's wavelength, preserves the observation grid and weights, and records whether the final Gaussian variance and Lorentzian width stayed physical. U/V/W units and profile definitions differ between the native solver and GSAS-II. Keep their calibrations in separate inputs. In the tested upstream revision an old type-3 GSAS `.prm` import could drop the Lorentzian X parameter.

For direct access to trusted upstream Python objects, use `porousxrd.compatibility.GSASIIAdapter`. With the CLI, `porousxrd call gsasii_recipe @recipe.json` runs a declaration with local files, refinement steps, and exports. GPX uses upstream pickle serialization. Open projects from trusted sources only. [Example recipe](../examples/gsasii_fixture/recipe.json)
