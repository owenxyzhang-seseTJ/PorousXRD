from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from shutil import copy2

import numpy as np
import pytest

from porousxrd.api import ToolRunner, save_json
from porousxrd.compatibility import GSASIIAdapter, GSASIIUnavailable
from porousxrd.crystal import Atom, Cell, Crystal, Instrument, PowderData
from porousxrd.demo import make_demo
from porousxrd.diffraction import calculate_pattern
from porousxrd.geometry import GeometryChecks
from porousxrd.io import read_cif, write_cif, write_pattern


def test_project_search_recovers_periodic_coordinate_and_rejects_wrong_chemistry(tmp_path):
    make_demo(tmp_path)
    runner = ToolRunner(tmp_path)
    result = runner.execute('workflow', {'config': 'demo.json'})
    assert result['status'] == 'ranked_candidates' and not result['unique_structure_proven']
    best, *_, rejected = result['candidates']
    assert best['model'] == 'fragment' and best['rwp_percent'] < .001
    assert best['recurring_seeds'] == [2, 7, 17]
    crystal = read_cif(best['files']['cif'])
    fractional = crystal.atoms[1].frac
    target = np.array([.17, .22, .07])
    errors = [np.linalg.norm((fractional - sign * target + .5) % 1. - .5) for sign in (-1, 1)]
    assert min(errors) < 1e-4
    assert rejected['geometry']['status'] == 'failed'
    assert all(Path(best['files'][key]).is_file() for key in ('cif', 'profile'))
    assert Path(result['report_file']).is_file()


def test_measured_profile_uses_physical_candidates_under_volume_bounds(tmp_path):
    instrument = Instrument(w=.04)
    crystal = Crystal(Cell(4.15, 4.15, 4.15), [Atom('La', [0., 0., 0.])], 'P m -3 m')
    x = np.linspace(10., 90., 3000)
    y = 30. + .02 * calculate_pattern(crystal, x, instrument)
    write_pattern(tmp_path/'pattern.xye', PowderData(x, y, np.ones_like(x)))
    result = ToolRunner(tmp_path).execute('index_pattern', {
        'data': 'pattern.xye', 'instrument': {'wavelength': instrument.wavelength},
        'options': {'systems': ['cubic'], 'volume_bounds': [55., 100.], 'length_bounds': [2.5, 15.],
                    'prominence': .5, 'backend': 'native'},
    })
    assert len(result['candidates']) == 1 and not result['spacegroup_determined']
    best = result['candidates'][0]
    assert best['indexed_fraction'] > .98
    assert abs(best['cell']['a'] - 4.15) < .005
    assert Path(result['result_file']).with_name('peaks.csv').is_file()


def test_distance_rule_accepts_an_alternative_donor_and_rejects_periodic_clash():
    cell = Cell(8., 10., 11., 89., 97., 102.)
    crystal = Crystal(cell, [Atom('Zn', [.02, .1, .2], label='Zn1'),
                             Atom('O', [.95, .1, .2], label='O1'),
                             Atom('O', [.77, .1, .2], label='O2')])
    rule = {'atom': 'Zn1', 'partners': ['O1', 'O2'], 'range': [1.8, 2.3]}
    allowed = GeometryChecks({'distances': [rule]}).assess(crystal)
    assert allowed['status'] == 'passed' and allowed['distances'][0]['partner'] == 'O2'
    checked = GeometryChecks({'distances': [rule], 'min_contact': .7}).assess(crystal)
    assert checked['status'] == 'failed'
    assert checked['clashes'][0]['distance_angstrom'] == pytest.approx(.56)


def test_coordination_counts_distinct_periodic_images_and_flags_wrong_count():
    crystal = Crystal(Cell(4., 8., 8.), [Atom('Zn', [.0, .2, .2], label='Zn1'),
                                         Atom('O', [.5, .2, .2], label='O1')])
    rule = {'center': 'Zn1', 'element': 'O', 'count': 2, 'range': [1.8, 2.2], 'inspect_to': 2.8}
    accepted = GeometryChecks({'coordination': [rule]}).assess(crystal)
    assert accepted['status'] == 'passed'
    contacts = accepted['coordination'][0]['contacts']
    assert sorted([c['image'] for c in contacts]) == [[-1, 0, 0], [0, 0, 0]]
    rejected = GeometryChecks({'coordination': [dict(rule, count=1)]}).assess(crystal)
    assert rejected['status'] == 'failed'


def test_skill_geometry_requirements_keep_underchecked_candidates_in_review(tmp_path):
    make_demo(tmp_path)
    path = tmp_path / 'demo.json'
    spec = json.loads(path.read_text())
    spec['models'] = [dict(spec['models'][1], geometry={})]
    spec['quality'] = {'require_geometry': ['coordination']}
    save_json(path, spec)
    result = ToolRunner(tmp_path).execute('workflow', {'config': 'demo.json'})
    assert result['status'] == 'review_required' and result['highest_ranked'] is None
    assert 'required geometry check unavailable (coordination)' in result['candidates'][0]['quality_issues']


def test_exact_profile_cannot_promote_impossible_coordination(tmp_path):
    instrument = Instrument()
    cell = Cell(9., 10., 11.)
    zinc = Atom('Zn', [.1, .2, .3], label='Zn1')
    bad = Crystal(cell, [zinc, Atom('O', [.15, .2, .3], label='O1')])
    good = Crystal(cell, [zinc, Atom('O', [.33, .2, .3], label='O1')])
    x = np.linspace(8., 42., 1100)
    y = 20. + .03 * calculate_pattern(bad, x, instrument)
    write_pattern(tmp_path/'data.xye', PowderData(x, y, np.ones(len(x))))
    write_cif(bad, tmp_path/'bad.cif')
    write_cif(good, tmp_path/'good.cif')
    save_json(tmp_path/'project.json', {
        'data': 'data.xye', 'instrument': {'wavelength': instrument.wavelength},
        'models': [{'id': 'bad', 'cif': 'bad.cif'}, {'id': 'plausible', 'cif': 'good.cif'}],
        'geometry': {'coordination': [{'center': 'Zn1', 'element': 'O', 'count': 1, 'range': [1.8, 2.35]}]},
        'quality': {'require_geometry': ['coordination']},
        'refinement': {'parameters': [], 'pawley': False},
    })
    result = ToolRunner(tmp_path).execute('workflow', {'config': 'project.json'})
    first, second = result['candidates']
    assert first['id'] == result['highest_ranked'] == 'plausible/input'
    assert second['rwp_percent'] < 1e-5 and second['geometry']['status'] == 'failed'


def test_project_resolves_nested_paths_before_running(tmp_path):
    make_demo(tmp_path)
    project_path = tmp_path / 'demo.json'
    project = json.loads(project_path.read_text())
    project['models'][0]['fragment_model'] = '../external.json'
    save_json(project_path, project)
    runner = ToolRunner(tmp_path)
    with pytest.raises(ValueError, match='escapes'):
        runner.execute('workflow', {'config': 'demo.json'})
    assert not list(runner.runs.iterdir())


def test_new_journal_preserves_old_log_and_serializes_appenders(tmp_path):
    old = tmp_path / 'audit.jsonl'
    old_record = '{"tool":"old run","hash":"legacy"}\n'
    old.write_text(old_record)
    make_demo(tmp_path)
    runners = [ToolRunner(tmp_path), ToolRunner(tmp_path)]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda runner: runner.execute('inspect', {'data': 'demo.xye'}), runners))
    assert runners[0].audit_path.name == 'audit-v2.jsonl'
    assert runners[1].verify_audit()[0] == 2
    assert old.read_text() == old_record


@pytest.mark.integration
def test_gsasii_project_bridge_writes_profiles_and_paired_lebail(tmp_path):
    source = os.environ.get('GSASII_PATH')
    if not source:
        pytest.skip('GSASII_PATH is not configured')
    try:
        GSASIIAdapter(source)
    except GSASIIUnavailable as exc:
        pytest.fail(str(exc))
    fixture = Path(__file__).resolve().parents[1] / 'examples/gsasii_fixture'
    for name in ('silicon.xye', 'silicon.instprm', 'silicon_initial.cif'):
        copy2(fixture/name, tmp_path/name)
    project = {
        'data': 'silicon.xye', 'instrument': {'wavelength': 1.5406, 'w': .015},
        'models': [{'id': 'silicon', 'cif': 'silicon_initial.cif'}],
        'refinement': {'parameters': [], 'background_degree': 0},
        'gsasii': {'instrument': 'silicon.instprm', 'geometry': 'Bragg-Brentano', 'refine_cell': True, 'lebail_passes': 3},
    }
    save_json(tmp_path/'project.json', project)
    result = ToolRunner(tmp_path, gsasii_source=source).execute('workflow', {'config': 'project.json'})
    assert result['gsasii']['status'] == 'completed'
    gsas = result['gsasii']['candidates'][0]
    assert gsas['rietveld']['cell'][0] == pytest.approx(5.431, abs=.001)
    assert gsas['rietveld']['rwp_percent'] < 2.
    assert gsas['lebail']['fixed_instrument'] and len(gsas['lebail']['rwp_history_percent']) == 3
    assert 'GSAS-II crosscheck' in Path(result['report_file']).read_text()
