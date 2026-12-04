"""Agent-facing search tools: complete data path and computational budget guards."""
import json
from pathlib import Path
import numpy as np
import pytest
from porousxrd.api import ToolRunner
from porousxrd.crystal import Cell,Atom,Instrument,PowderData
from porousxrd.diffraction import calculate_pattern
from porousxrd.io import write_pattern,read_cif
from porousxrd.search import FragmentModel,RigidFragment,Torsion
from porousxrd.phase_retrieval import charge_flip


def model_fixture(tmp_path):
    cell=Cell(7.1,8.3,9.7,82.,93.,105.)
    model=FragmentModel(cell,[RigidFragment(['O'],[[0,0,0]],orientable=False)],fixed_atoms=[Atom('Zn',[0,0,0])])
    truth=model.decode([.17,.28,.34]);instrument=Instrument()
    x=np.linspace(5.,32.,300);y=.01*calculate_pattern(truth,x,instrument)+10.
    write_pattern(tmp_path/'pattern.xye',PowderData(x,y,np.ones(len(x))))
    spec={'cell':{k:v for k,v in zip(('a','b','c','alpha','beta','gamma'),cell.parameters)},
          'fragments':[{'elements':['O'],'cartesian':[[0,0,0]],'orientable':False}],
          'fixed_atoms':[{'element':'Zn','frac':[0,0,0]}]}
    (tmp_path/'model.json').write_text(json.dumps(spec))
    return spec


def amplitude_fixture(tmp_path):
    shape=(9,9,9);density=np.zeros(shape);density[1,2,3]=6.;density[5,6,2]=4.;density[3,1,7]=2.
    frequencies=[np.rint(np.fft.fftfreq(n)*n).astype(int) for n in shape]
    hkl=np.stack(np.meshgrid(*frequencies,indexing='ij'),axis=-1).reshape(-1,3)
    amplitudes=np.abs(np.fft.fftn(density)).reshape(-1)
    np.savetxt(tmp_path/'amplitudes.hkl',np.column_stack([hkl,amplitudes]))
    return hkl,amplitudes


def test_agent_solve_end_to_end_exports_and_audits(tmp_path):
    model_fixture(tmp_path)
    runner=ToolRunner(tmp_path)
    result=runner.execute('solve',{'data':'pattern.xye','model':'model.json',
                                'seed':2,'maxiter':1,'n_initial':8,'keep':1,'max_evaluations':100})
    assert result['candidates']
    candidate=result['candidates'][0]
    assert candidate['metadata']['evaluations']['full']<=100
    crystal=read_cif(candidate['cif'])
    assert len(crystal.atoms)==2
    assert not result['unique_structure_proven']
    assert Path(result['result_file']).is_file()
    json.dumps(result,allow_nan=False)
    assert runner.verify_audit()[0]==1
    event=json.loads(runner.audit_path.read_text())
    assert set(event['input_digests'])=={'pattern.xye','model.json'}
    assert event['status']=='completed'


def test_agent_phase_retrieve_end_to_end_residual_is_not_tautological(tmp_path):
    hkl,amplitudes=amplitude_fixture(tmp_path)
    runner=ToolRunner(tmp_path)
    result=runner.execute('phase_retrieve',{'amplitudes':'amplitudes.hkl','grid_shape':[9,9,9],
                          'n_iterations':15,'n_starts':1,'cleanup_cycles':2,'delta_sigma':.5,'seed':7})
    density=np.load(result['density_file'])
    assert density.shape==(9,9,9)
    measured=np.abs(np.fft.fftn(density)).reshape(-1)
    mask=np.any(hkl!=0,axis=1)
    independent=np.sum(np.abs(measured[mask]-amplitudes[mask]))/np.sum(amplitudes[mask])
    np.testing.assert_allclose(result['candidates'][0]['amplitude_residual'],independent,rtol=1e-12)
    assert result['work_budget']['voxel_iterations']==9**3*17
    assert not result['unique_structure_proven']
    assert runner.verify_audit()[0]==1


def test_solve_default_budget_is_enforced_without_user_argument(tmp_path,monkeypatch):
    model_fixture(tmp_path);seen={}
    def fake_solver(data,model,instrument,**kwargs):
        seen.update(kwargs)
        return []
    monkeypatch.setattr('porousxrd.search.solve_structure',fake_solver)
    result=ToolRunner(tmp_path).execute('solve',{'data':'pattern.xye','model':'model.json'})
    assert seen['max_evaluations']==20000
    assert result['optimizer_max_full_evaluations']==20000


def test_oversized_fragment_model_rejected_before_search(tmp_path,monkeypatch):
    spec=model_fixture(tmp_path)
    spec['fragments']=[{'elements':['C']*1001,'cartesian':[[0,0,0]]*1001}]*2
    (tmp_path/'model.json').write_text(json.dumps(spec))
    def fail_if_called(*args,**kwargs):
        pytest.fail('oversized model reached numerical solver')
    monkeypatch.setattr('porousxrd.search.solve_structure',fail_if_called)
    runner=ToolRunner(tmp_path)
    with pytest.raises(ValueError,match='2000 asymmetric-unit'):
        runner.execute('solve',{'data':'pattern.xye','model':'model.json'})
    assert json.loads(runner.audit_path.read_text())['status']=='failed'


def test_phase_product_budget_rejected_before_fft(tmp_path,monkeypatch):
    amplitude_fixture(tmp_path)
    def fail_if_called(*args,**kwargs):
        pytest.fail('over-budget request reached Fourier solver')
    monkeypatch.setattr('porousxrd.phase_retrieval.charge_flip',fail_if_called)
    runner=ToolRunner(tmp_path)
    with pytest.raises(ValueError,match='500 million'):
        runner.execute('phase_retrieve',{'amplitudes':'amplitudes.hkl','grid_shape':[129]*3,
                                        'n_iterations':2000,'n_starts':16})
    assert json.loads(runner.audit_path.read_text())['status']=='failed'


def test_nonfinite_threshold_and_fractional_torsion_indices_rejected():
    with pytest.raises(ValueError,match='threshold'):
        charge_flip([[1,0,0],[0,1,0],[0,0,1]],[1.,2.,3.],delta_sigma=float('nan'))
    with pytest.raises(ValueError,match='integer'):
        Torsion((0.,1.),(2,))
