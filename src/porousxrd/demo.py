"""Generate an explicitly synthetic installed-package example."""

from pathlib import Path

import numpy as np

from porousxrd.crystal import Atom, Cell, Crystal, Instrument, PowderData
from porousxrd.diffraction import calculate_pattern
from porousxrd.io import write_cif, write_pattern


def make_demo(workspace):
    from porousxrd.api import save_json

    out = Path(workspace).resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = ("demo.xye", "fragment.json", "competition.cif", "demo.json")
    existing = [name for name in names if (out / name).exists()]
    if existing:
        raise FileExistsError(f"demo output already exists: {', '.join(existing)}")

    cell = Cell(7.1, 8.3, 9.7, 82., 93., 105.)
    truth = Crystal(cell, [Atom("Zn", [0., 0., 0.], label="Zn1"),
                           Atom("O", [.17, .22, .07], label="O1")], name="synthetic Zn O")
    competitor = Crystal(cell, [truth.atoms[0], Atom("O", [.37, .22, .07], label="O1")], name="competing pose")
    instrument = Instrument(w=.0225, eta=.35)
    angles = np.linspace(5., 42., 900)
    intensity = 10. + .025 * calculate_pattern(truth, angles, instrument)
    write_pattern(out / "demo.xye", PowderData(angles, intensity, np.ones(len(angles))))
    write_cif(competitor, out / "competition.cif")
    save_json(out / "fragment.json", {
        "cell": dict(zip(("a", "b", "c", "alpha", "beta", "gamma"), cell.parameters)),
        "spacegroup": "P 1", "fixed_atoms": [{"element": "Zn", "frac": [0., 0., 0.], "label": "Zn1"}],
        "fragments": [{"name": "oxygen", "elements": ["O"], "cartesian": [[0., 0., 0.]],
                       "u_iso": truth.atoms[1].u_iso, "orientable": False}],
    })
    save_json(out / "demo.json", {
        "data": "demo.xye", "instrument": {"wavelength": instrument.wavelength, "w": instrument.w, "eta": instrument.eta},
        "geometry": {"composition": {"Zn": 1, "O": 1}, "min_contact": .8},
        "refinement": {"parameters": [], "background_degree": 1},
        "quality": {"max_rwp_percent": 3., "max_pawley_gap_pp": 2., "min_net_correlation": .97},
        "models": [{"id": "fragment", "fragment_model": "fragment.json",
                    "search": {"seeds": [2, 7, 17], "maxiter": 80, "keep_per_seed": 1},
                    "geometry": {"distances": [{"atom": "Zn1", "partners": ["oxygen_0_0"], "range": [1.8, 2.4]}]}},
                   {"id": "competitor", "cif": "competition.cif",
                    "geometry": {"distances": [{"atom": "Zn1", "partners": ["O1"], "range": [1.8, 2.4]}]}}],
    })
    return {"workspace": str(out), "config": str(out / "demo.json"), "data_origin": "synthetic"}
