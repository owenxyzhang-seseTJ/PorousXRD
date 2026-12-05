# PorousXRD installation handoff

When a user gives this repository link to set up PorousXRD, install both the `porousxrd` Codex Skill and the PorousXRD solver in the user's environment. Carry out the two installs and verify them before reporting completion. For source review or development, follow the user's request.

## Install the solver

Use the stable Python wheel. With `uv` available, install it as a user-local tool.

```sh
uv tool install --python 3.13 https://github.com/owenxyzhang-seseTJ/PorousXRD/releases/download/v0.4.0/porousxrd-0.4.0-py3-none-any.whl
```

If `uv` is unavailable, use Python 3.10 or later to create a user-local virtual environment, for example `~/.local/share/porousxrd/venv` on Unix or `%LOCALAPPDATA%\PorousXRD\venv` on Windows. Use that environment's `python -m pip install` with the wheel URL. This installs the native powder solver, instrument readers, and CLI and MCP entry points. The workspace can use `python -m porousxrd` from that environment if the CLI is outside `PATH`. For `uv`, locate the executable with `uv tool dir --bin` when needed.

## Install the Skill

Install the entire [`skills/porousxrd`](https://github.com/owenxyzhang-seseTJ/PorousXRD/tree/v0.4.0/skills/porousxrd) folder from `v0.4.0` into the host's user skill directory. For Codex, use `~/.agents/skills/porousxrd` or the directory configured by the user. Use `skill-installer` with repository `owenxyzhang-seseTJ/PorousXRD`, ref `v0.4.0`, path `skills/porousxrd`, and the chosen destination. Alternatively, extract the `porousxrd` directory from the [release Skill ZIP](https://github.com/owenxyzhang-seseTJ/PorousXRD/releases/download/v0.4.0/porousxrd-skill-v0.4.0.zip). Preserve `SKILL.md`, `agents/` and `references/`. Reuse an identical installed copy and preserve any user changes to an existing Skill.

## Verify the installation

1. Read the installed `SKILL.md` and confirm `references/chemistry.md` is present. This is the chemical review guidance the Skill uses before scheduling structure search and after refinement.
2. Run the installed `porousxrd --version`. In a temporary workspace run `porousxrd --workspace <temp> demo`, then `porousxrd --workspace <temp> workflow demo.json`. Confirm `ranked_candidates` and a candidate with passed geometry checks.
3. If GSAS-II is requested or already configured, follow [GSAS-II setup](docs/gsasii_setup.md) and run `porousxrd --workspace <temp> backend-status` in the compatible environment. Report GSAS-II as ready only when the probe returns `refinement_ready: true`. State the verified native solver and Skill status independently of GSAS-II availability.

Report the installed Skill path, solver version, and verification result. Follow the host's permissions for installation and leave MCP registration to requests that need it.
