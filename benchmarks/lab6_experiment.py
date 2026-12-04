"""Reproduce the APS LaB6 measured-profile acceptance case, starting from public data."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from porousxrd.api import ToolRunner, save_json
from porousxrd.crystal import Atom, Cell, Crystal
from porousxrd.io import read_cif, write_cif


def read_aps_scan(path):
    if path.suffix.lower() == '.xye':
        full = np.loadtxt(path, usecols=(0, 1, 2))
    else:
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                if line.startswith('BANK '):
                    break
            else:
                raise ValueError('expected an APS FXYE file with a BANK header')
            full = np.loadtxt(stream, usecols=(0, 1, 2))
        full[:, 0] /= 100.
    if full[0, 0] > 4. or full[-1, 0] < 27.5:
        raise ValueError('scan must contain the full 4–27.5 degree interval')
    return full[(full[:, 0] >= 4.) & (full[:, 0] <= 27.5)]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scan', type=Path, help='APS scan 3844 FXYE or its angle-converted XYE table')
    parser.add_argument('workspace', type=Path, help='New work directory')
    args = parser.parse_args()
    raw = read_aps_scan(args.scan)
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    np.savetxt(workspace/'observed.xye', raw[::4], fmt='%.10g')
    start = Crystal(Cell(4.15687, 4.15687, 4.15687), [Atom('La', [0, 0, 0], u_iso=.003, label='La1'),
                                                   Atom('B', [.28, .5, .5], u_iso=.005, label='B1')],
                    'P m -3 m', 'LaB6')
    write_cif(start, workspace/'starting.cif')
    save_json(workspace/'project.json', {
        'data': 'observed.xye', 'instrument': {'wavelength': .413128, 'w': .00005},
        'indexing': {'backend': 'native', 'systems': ['cubic'], 'length_bounds': [2.5, 12.],
                     'volume_bounds': [40., 150.], 'tolerance': .012, 'max_peaks': 24,
                     'prominence': float(np.ptp(raw[:, 1]) * .0015)},
        'models': [{'id': 'lab6', 'cif': 'starting.cif'}],
        'geometry': {'composition': {'La': 1, 'B': 6}, 'min_contact': 1.2},
        'refinement': {'parameters': ['cell', 'zero', 'profile', 'instrument_u', 'atoms'], 'background_degree': 4},
        'quality': {'max_rwp_percent': 12., 'min_net_correlation': .95,
                    'require_geometry': ['composition', 'min_contact']},
    })
    result = ToolRunner(workspace).execute('workflow', {'config': 'project.json'})
    fitted = result['candidates'][0]
    boron = next(atom.frac[0] for atom in read_cif(fitted['files']['cif']).atoms if atom.element == 'B')
    print(json.dumps({'indexed_a_angstrom': result['indexing']['candidates'][0]['cell']['a'],
                      'rwp_percent': fitted['rwp_percent'], 'boron_x': float(boron),
                      'result_file': result['result_file']}, indent=2))


if __name__ == '__main__':
    main()
