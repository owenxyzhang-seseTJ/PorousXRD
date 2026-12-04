"""Agent trust boundaries and exact upstream adapter semantics."""
from pathlib import Path
from types import SimpleNamespace
import json
import pytest

from porousxrd.compatibility import (
    BackendStatus, GSASIIAdapter, GSASIIUnavailable, RecipeError,
    _output_path, gui_launch_command, probe_gsasii,
    validate_recipe, validate_refinements,
)


@pytest.mark.parametrize('key', ['call', 'callargs', 'output', 'eval', '__import__'])
def test_callback_or_implicit_output_is_rejected(key):
    with pytest.raises(RecipeError):
        validate_refinements([{key: 'os.system'}])


def test_json_recipe_validates_before_loading_engine():
    with pytest.raises(RecipeError, match='trusted_project'):
        validate_recipe({'project': 'external.gpx'})
    with pytest.raises(RecipeError, match='finite'):
        validate_recipe({'refinements': [{'set': {'Cell': float('nan')}}]})
    with pytest.raises(RecipeError, match='Only JSON'):
        validate_refinements([{'set': {'Cell': lambda: 1}}])
    assert validate_refinements([{'set': {'Cell': True}, 'once': {'Scale': True}}])


def test_skip_false_does_not_silently_skip_refinement():
    with pytest.raises(RecipeError, match='skip=true'):
        validate_refinements([{'skip': False}])


def test_output_paths_stay_in_workdir(tmp_path):
    with pytest.raises(RecipeError, match='inside'):
        _output_path('../outside.gpx', tmp_path)
    with pytest.raises(RecipeError, match='extension'):
        _output_path('output.py', tmp_path, '.gpx')
    assert _output_path('sub/output.gpx', tmp_path, '.gpx') == str(tmp_path/'sub/output.gpx')


def test_import_alone_is_not_ready():
    s = BackendStatus(importable=True, cif_reader_available=True)
    assert not s.refinement_ready
    assert not s.to_dict()['refinement_ready']
    s.binary_available = s.symmetry_smoke = s.profile_smoke = s.project_roundtrip = True
    assert s.refinement_ready


def test_unavailable_source_is_explicit(tmp_path):
    s = probe_gsasii(tmp_path)
    assert not s.refinement_ready
    assert 'GSASIIscriptable.py' in s.error


def test_direct_refinement_uses_exact_upstream_call():
    calls = []
    a = object.__new__(GSASIIAdapter)
    a.project = SimpleNamespace(do_refinements=lambda *args, **kw: calls.append((args, kw)))
    steps = [{'set': {'Cell': True}}]
    a.refine(steps)
    assert calls == [((steps,), {'makeBack': False})]
    a.refine([])
    assert len(calls) == 1  # empty means no refinement, not an implicit upstream default


def test_gui_command_does_not_evaluate_project_name(tmp_path):
    project = tmp_path / 'a;touch HACK.gpx'
    project.write_bytes(b'not loaded by this test')
    cmd, env = gui_launch_command(project=project, python_executable='python-test')
    assert cmd == ['python-test', '-c', 'from GSASII.GSASIIGUI import main; main()', str(project)]
    assert isinstance(env, dict)


def test_complete_recipe_is_data_only():
    r = validate_recipe({
        'output_project': 'refined.gpx',
        'histograms': [{'datafile': 'pattern.xye', 'iparams': 'inst.instprm'}],
        'phases': [{'phasefile': 'model.cif', 'histograms': 'all'}],
        'controls': {'cycles': 12},
        'refinements': [{'set': {'Background': {'no. coeffs': 3, 'refine': True}}},
                        {'set': {'Cell': True}}],
        'exports': [{'type': 'cif', 'path': 'final.cif'}],
    })
    assert len(r['refinements']) == 2
    json.dumps(r, allow_nan=False)


def test_agent_resolves_and_hashes_nested_recipe_inputs(tmp_path,monkeypatch):
    from porousxrd.api import ToolRunner,file_digest
    import porousxrd.compatibility as compatibility
    captured={}
    class StubAdapter:
        def __init__(self,source): pass
        def execute_recipe(self,recipe,out):
            captured.update(recipe=recipe,out=out)
            return {'backend':'stub','phases':[]}
    monkeypatch.setattr(compatibility,'GSASIIAdapter',StubAdapter)
    for name in ['pattern.xye','model.cif','inst.instprm']:
        (tmp_path/name).write_text('local test fixture\n')
    recipe={'histograms':[{'datafile':'pattern.xye','iparams':'inst.instprm'}],
            'phases':[{'phasefile':'model.cif'}],'output_project':'result.gpx'}
    (tmp_path/'recipe.json').write_text(json.dumps(recipe))
    runner=ToolRunner(tmp_path)
    result=runner.execute('gsasii_recipe',{'recipe':'recipe.json'})
    assert result['backend']=='stub'
    assert captured['recipe']['histograms'][0]['datafile']==str(tmp_path/'pattern.xye')
    assert captured['recipe']['histograms'][0]['iparams']==str(tmp_path/'inst.instprm')
    assert captured['recipe']['phases'][0]['phasefile']==str(tmp_path/'model.cif')
    assert captured['recipe']['output_project']=='result.gpx'
    assert captured['out'].parent==tmp_path/'runs'
    audit=json.loads(runner.audit_path.read_text().splitlines()[-1])
    for name in ['pattern.xye','model.cif','inst.instprm','recipe.json']:
        assert audit['input_digests'][name]==file_digest(tmp_path/name)
    assert runner.verify_audit()[0]==1


def test_agent_nested_recipe_cannot_read_outside_workspace(tmp_path):
    from porousxrd.api import ToolRunner
    outside=tmp_path/'external.xye'; outside.write_text('outside\n')
    work=tmp_path/'work'; work.mkdir()
    (work/'recipe.json').write_text(json.dumps({'histograms':[{'datafile':'../external.xye'}]}))
    runner=ToolRunner(work)
    with pytest.raises(ValueError,match='escapes'):
        runner.execute('gsasii_recipe',{'recipe':'recipe.json'})
    assert not list(runner.runs.iterdir())
    assert json.loads(runner.audit_path.read_text())['status']=='failed'


def test_source_archive_marker_survives_embedding_in_other_git_repo(tmp_path):
    from porousxrd.compatibility import _commit,PINNED_GSASII_COMMIT
    root=tmp_path/'upstream'; root.mkdir()
    (root/'POROUSXRD_UPSTREAM_COMMIT').write_text(PINNED_GSASII_COMMIT+'\n')
    assert _commit(root)==PINNED_GSASII_COMMIT
