"""Small end-to-end tests for audited batch scoring and search forwarding."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import ValidationError

from porousxrd.api import ToolRunner, file_digest
from porousxrd.cli import main
from porousxrd.crystal import Atom, Cell, Crystal, Instrument, PowderData
from porousxrd.diffraction import calculate_pattern
from porousxrd.io import write_cif, write_pattern


def _inputs(tmp_path):
    cell = Cell(7.1, 8.3, 9.7, 82., 93., 105.)
    truth = Crystal(cell, [Atom('Zn', [0, 0, 0]), Atom('O', [.17, .28, .34])],
                    name='truth')
    decoy = truth.copy()
    decoy.name = 'decoy'
    decoy.atoms[1].frac = np.array([.24, .4, .12])
    different_cell = truth.copy()
    different_cell.name = 'different_cell'
    different_cell.cell.a = 7.4
    # Correct input deliberately appears second, and Top-K will omit one input.
    cifs = ['decoy.cif', 'truth.cif', 'different_cell.cif']
    for name, crystal in zip(cifs, (decoy, truth, different_cell)):
        write_cif(crystal, tmp_path/name)
    x = np.linspace(5., 32., 350)
    y = .01*calculate_pattern(truth, x, Instrument()) + 10. + .02*x
    write_pattern(tmp_path/'pattern.xye', PowderData(x, y, np.ones(len(x))))
    spec = {'cell': dict(zip(('a', 'b', 'c', 'alpha', 'beta', 'gamma'), cell.parameters)),
            'fragments': [{'elements': ['O'], 'cartesian': [[0, 0, 0]], 'orientable': False}],
            'fixed_atoms': [{'element': 'Zn', 'frac': [0, 0, 0]}]}
    (tmp_path/'model.json').write_text(json.dumps(spec), encoding='utf-8')
    return cifs


@pytest.mark.parametrize('override', [
    {'cifs': []}, {'cifs': ['a.cif']*2001},
    {'keep': 0}, {'keep': 101},
    {'threads': 0}, {'threads': 9}, {'threads': True},
    {'batch_size': 0}, {'batch_size': 257}, {'batch_size': 1.5},
    {'backend': 'cuda'}, {'projection': 'approximate'},
    {'background_degree': -1}, {'background_degree': 13},
    {'relax_atoms': True},
])
def test_screen_batch_rejects_invalid_schema_before_file_access(tmp_path, override):
    runner = ToolRunner(tmp_path)
    # Files intentionally do not exist: validation must precede their use.
    arguments = dict(data='missing.xye', cifs=['missing.cif'])
    arguments.update(override)
    with pytest.raises(ValidationError):
        runner.execute('screen_batch', arguments)
    event = json.loads(runner.audit_path.read_text())
    assert event['status'] == 'failed'
    assert event['input_digests'] == {}
    assert runner.verify_audit()[0] == 1


def test_screen_batch_three_cifs_exports_all_scores_and_audit(tmp_path):
    cifs = _inputs(tmp_path)
    runner = ToolRunner(tmp_path)
    result = runner.execute('screen_batch', {
        'data': 'pattern.xye', 'cifs': cifs, 'keep': 2,
        'backend': 'numpy', 'threads': 1, 'batch_size': 2,
        'projection': 'profile', 'background_degree': 1,
    })
    assert result['total_candidates'] == 3
    assert result['returned_candidates'] == 2
    assert result['screening']['n_groups'] == 2
    assert result['screening']['all_candidates_scored'] is True
    assert result['candidates'][0]['index'] == 1
    assert result['candidates'][0]['cif'] == 'truth.cif'
    # The XYE writer rounds both angles and intensities to 10 significant digits.
    assert result['candidates'][0]['rwp'] < 1e-7
    assert result['candidates'][1]['delta_chi_squared'] > 1.
    scores_path = Path(result['scores_file'])
    assert scores_path.parent == Path(result['result_file']).parent
    with scores_path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3  # CSV retains even the candidate outside Top-K.
    assert [int(row['index']) for row in rows] == [0, 1, 2]
    assert [row['cif'] for row in rows] == cifs
    scores = np.array([float(row['chi_squared']) for row in rows])
    np.testing.assert_allclose(scores, result['screening']['all_scores'], rtol=0, atol=0)
    np.testing.assert_allclose([float(row['delta_chi_squared']) for row in rows],
                               scores-scores.min(), rtol=0, atol=0)
    scope = result['ranking_scope']
    assert scope['cell'] == 'fixed per candidate'
    assert scope['instrument'] == 'fixed'
    assert scope['scale'] == 'fitted nonnegative'
    assert scope['background'] == 'fitted unconstrained Chebyshev'
    assert scope['structure_relaxation'] is False
    assert result['unique_structure_proven'] is False
    saved = json.loads(Path(result['result_file']).read_text())
    assert saved['screening']['all_scores'] == result['screening']['all_scores']
    json.dumps(result, allow_nan=False)
    event = json.loads(runner.audit_path.read_text())
    assert event['status'] == 'completed'
    assert event['input_digests'] == {
        path: file_digest(tmp_path/path) for path in ['pattern.xye', *cifs]
    }
    assert event['result_digest'] == file_digest(result['result_file'])
    assert runner.verify_audit()[0] == 1


@pytest.mark.parametrize('options,expected', [
    ({}, {'batch_engine': 'reference', 'threads': 1, 'batch_size': 128}),
    ({'batch_engine': 'numpy', 'threads': 3, 'batch_size': 16},
     {'batch_engine': 'numpy', 'threads': 3, 'batch_size': 16}),
])
def test_solve_forwards_batch_options_and_preserves_reference_default(tmp_path, monkeypatch,
                                                                   options, expected):
    _inputs(tmp_path)
    seen = {}
    def solver(data, model, instrument, **kwargs):
        seen.update(kwargs)
        return []
    monkeypatch.setattr('porousxrd.search.solve_structure', solver)
    result = ToolRunner(tmp_path).execute('solve', {
        'data': 'pattern.xye', 'model': 'model.json', **options,
    })
    for name, value in expected.items():
        assert seen[name] == value
        assert result[name+'_requested'] == value
    assert seen['max_evaluations'] == 20000


@pytest.mark.parametrize('arguments,tool,expected', [
    (['screen-batch', 'data.xye', 'a.cif', 'b.cif', '--backend', 'numpy',
      '--threads', '2', '--batch-size', '7', '--keep', '1', '--wavelength', '.8',
      '--projection', 'profile', '--background-degree', '2'],
     'screen_batch', {'data': 'data.xye', 'cifs': ['a.cif', 'b.cif'],
                      'backend': 'numpy', 'threads': 2, 'batch_size': 7,
                      'keep': 1, 'instrument': {'wavelength': .8},
                      'projection': 'profile', 'background_degree': 2}),
    (['solve', 'data.xye', 'model.json', '--batch-engine', 'numba',
      '--threads', '4', '--batch-size', '32'],
     'solve', {'data': 'data.xye', 'model': 'model.json',
               'batch_engine': 'numba', 'threads': 4, 'batch_size': 32}),
    (['solve', 'data.xye', 'model.json'],
     'solve', {'batch_engine': 'reference', 'threads': 1, 'batch_size': 128}),
])
def test_cli_forwards_batch_flags(tmp_path, monkeypatch, capsys, arguments, tool, expected):
    seen = {}
    def execute(self, name, args):
        seen.update(tool=name, args=args)
        return {'forwarded': True}
    monkeypatch.setattr(ToolRunner, 'execute', execute)
    assert main(['--workspace', str(tmp_path), *arguments]) == 0
    assert seen['tool'] == tool
    for name, value in expected.items():
        assert seen['args'][name] == value
    assert json.loads(capsys.readouterr().out) == {'forwarded': True}
