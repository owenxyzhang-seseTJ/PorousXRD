"""Independent FP64 batch-kernel checks against analytic and crystallographic models."""
from copy import deepcopy
import math
import numpy as np
import pytest
import porousxrd.kernels as kernels
from porousxrd.kernels import ScatteringPlan
from porousxrd.crystal import Cell,Atom,Crystal
from porousxrd.diffraction import structure_factors,atomic_form_factor


BACKENDS=['numpy']+(['numba'] if kernels._numba is not None else [])


def plan_for(crystal,hkl,**kwargs):
    atoms=crystal.expanded_atoms()
    plan=ScatteringPlan(crystal.cell,hkl,[a.element for a in atoms],
                        [a.occupancy for a in atoms],[a.u_iso for a in atoms],**kwargs)
    return plan,np.asarray([a.frac for a in atoms])


@pytest.mark.parametrize('backend',BACKENDS)
def test_p1_batch_matches_independent_structure_factor_function(backend):
    cell=Cell(8.2,9.7,11.3,81,103,111)
    c=Crystal(cell,[Atom('Zn',[.13,.27,.34],.83,.019),Atom('C',[.21,.39,.17],1.,.051),
                    Atom('O',[.31,.14,.53],.7,.007),Atom('H',[.44,.57,.71],.95,.044)])
    h=np.array([[1,2,3],[3,2,1],[0,0,0],[-2,1,3],[4,0,1]])
    plan,position=plan_for(c,h)
    candidates=[position,position+.013,position+np.array([[0,.01,0],[.02,0,.01],[0,0,-.02],[.03,.01,.02]])]
    expected=[]
    for candidate in candidates:
        model=c.copy()
        for atom,xyz in zip(model.atoms,candidate):atom.frac=xyz.copy()
        expected.append(structure_factors(model,h))
    actual=plan.amplitudes(np.asarray(candidates),backend=backend,threads=1)
    assert actual.dtype==np.complex128
    np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-11)
    intensity=plan.intensities(np.asarray(candidates),backend=backend,threads=1)
    assert intensity.dtype==np.float64
    np.testing.assert_allclose(intensity,np.abs(expected)**2,rtol=4e-12,atol=2e-10)


@pytest.mark.parametrize('backend',BACKENDS)
def test_p21c_expansion_and_special_position_match_native(backend):
    c=Crystal(Cell(8.7,9.3,12.4,90,101,90),
              [Atom('Zn',[.13,.27,.34],.8,.023),Atom('C',[.21,.39,.17],1.,.051),
               Atom('O',[0,0,0],.7,.007)],'P 21/c')
    h=np.array([[1,0,1],[0,2,0],[2,1,3],[4,0,2],[3,3,2],[0,1,0]])
    plan,initial=plan_for(c,h)
    changed=c.copy();changed.atoms[0].frac += [.013,-.007,.023]
    second=np.array([a.frac for a in changed.expanded_atoms()])
    actual=plan.amplitudes(np.array([initial,second]),backend=backend,threads=1)
    expected=np.array([structure_factors(c,h),structure_factors(changed,h)])
    assert plan.n_atoms==10  # Two general fourfold sites, one twofold special site.
    np.testing.assert_allclose(actual,expected,rtol=2e-11,atol=2e-10)
    assert np.max(np.abs(actual[:,-1]))<1e-10  # 010 systematic extinction.


@pytest.mark.parametrize('backend',BACKENDS)
def test_weak_cancellation_not_erased_or_promoted_by_reduced_precision(backend):
    cell=Cell(10,10,10);h=np.array([[1,0,0],[2,0,0]])
    delta=1e-7;n=128
    pos=np.zeros((1,n,3));pos[0,n//2:,0]=.5+delta
    plan=ScatteringPlan(cell,h,['C']*n,np.ones(n),np.zeros(n))
    actual=plan.amplitudes(pos,backend=backend,threads=1)[0]
    f=atomic_form_factor('C',np.array([1,4])/(4*100))
    expected=np.array([-n/2*f[0]*np.expm1(2j*np.pi*delta),
                       n/2*f[1]*(2+np.expm1(4j*np.pi*delta))])
    np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=3e-11)
    assert 0<abs(actual[0])/abs(actual[1])<1e-6
    np.testing.assert_allclose(plan.intensities(pos,backend=backend,threads=1)[0],
                               np.abs(expected)**2,rtol=2e-8,atol=1e-12)


@pytest.mark.parametrize('backend',BACKENDS)
def test_friedel_and_periodic_translation_without_multiplicity(backend):
    c=Crystal(Cell(8,9,10,82,99,107),[Atom('C',[.13,.25,.39]),Atom('O',[.51,.71,.19])])
    h=np.array([[1,2,3],[-1,-2,-3],[0,0,0]])
    plan,p=plan_for(c,h)
    shift=np.array([.137,.271,.391])
    positions=np.array([p,p+np.array([[3,-2,5],[-7,1,-4]]),p+shift])
    f=plan.amplitudes(positions,backend=backend,threads=1)
    np.testing.assert_allclose(f[0],f[1],rtol=2e-12,atol=2e-11)
    np.testing.assert_allclose(f[:,1],f[:,0].conj(),rtol=2e-12,atol=2e-11)
    np.testing.assert_allclose(f[2],f[0]*np.exp(2j*np.pi*(h@shift)),rtol=2e-12,atol=2e-11)
    np.testing.assert_allclose(np.abs(f[2])**2,np.abs(f[0])**2,rtol=2e-12,atol=2e-11)
    expected_f000=sum(a.occupancy*atomic_form_factor(a.element,0.) for a in c.atoms)
    assert f[0,2]==pytest.approx(expected_f000,rel=1e-14)


@pytest.mark.parametrize('backend',BACKENDS)
def test_streamed_group_weight_blocks_and_small_numpy_scratch(backend):
    rng=np.random.default_rng(8);n=32
    h=rng.integers(-4,5,(37,3));cell=Cell(9,10,12,83,97,105)
    elements=['C','O']*(n//2)
    u=np.tile(np.arange(16)*.003,2);occ=np.ones(n)
    positions=rng.random((3,n,3))
    regular=ScatteringPlan(cell,h,elements,occ,u)
    streamed=ScatteringPlan(cell,h,elements,occ,u,max_cache_bytes=0,max_work_bytes=4096)
    assert streamed.diagnostics['weight_cache_bytes']==0
    assert streamed.diagnostics['weight_storage']=='reflection_blocks'
    expected=regular.amplitudes(positions,backend='numpy')
    np.testing.assert_allclose(streamed.amplitudes(positions,backend=backend,threads=1),expected,rtol=2e-12,atol=3e-11)


def test_exact_weight_grouping_and_frozen_inputs():
    cell=Cell(10,11,12);h=np.array([[1,0,0],[0,0,0]])
    elements=['C','C','C','O'];occ=np.array([1.,1.,.5,1.]);u=np.array([.02,.02,.02,.02])
    plan=ScatteringPlan(cell,h,elements,occ,u)
    assert plan.n_weight_groups==3
    assert plan.diagnostics['weight_cache_bytes']==2*3*8
    positions=np.array([[[.1,.2,.3],[.4,.5,.6],[.3,.1,.4],[.7,.8,.1]]])
    before=plan.amplitudes(positions,backend='numpy');fingerprint=plan.fingerprint
    h[0]=[4,5,6];occ[:]=0;u[:]=1;elements[0]='Zn';cell.a=15
    np.testing.assert_array_equal(plan.amplitudes(positions,backend='numpy'),before)
    assert plan.fingerprint==fingerprint and plan.cell.a==10
    for array in (plan.hkl,plan.occupancies,plan.u_iso):
        with pytest.raises(ValueError):array.flat[0]=0
        with pytest.raises(ValueError):array.flags.writeable=True
    other=plan.cell;other.a=99
    assert plan.cell.a==10
    # Adjacent representable U values remain different groups, not rounded bins.
    grouped=ScatteringPlan(Cell(10,10,10),[[1,0,0]],['C','C'],[1,1],[.02,np.nextafter(.02,1.)])
    assert grouped.n_weight_groups==2


@pytest.mark.parametrize('backend',BACKENDS)
def test_zero_occupancy_empty_batches_reflections_and_atoms(backend):
    plan=ScatteringPlan(Cell(10,10,10),[[0,0,0],[1,0,0]],['C'],[0],[.02])
    assert np.array_equal(plan.amplitudes(np.ones((2,1,3)),backend=backend,threads=1),np.zeros((2,2),complex))
    assert plan.amplitudes(np.empty((0,1,3)),backend=backend).shape==(0,2)
    no_ref=ScatteringPlan(Cell(10,10,10),np.empty((0,3)),['C'],[1],[.02])
    assert no_ref.intensities(np.zeros((4,1,3)),backend=backend).shape==(4,0)
    no_atoms=ScatteringPlan(Cell(10,10,10),[[0,0,0],[1,0,0]],[],[],[])
    assert np.array_equal(no_atoms.intensities(np.empty((3,0,3)),backend=backend),np.zeros((3,2)))
    with pytest.raises(ValueError,match='finite'):
        no_ref.amplitudes(np.full((1,1,3),np.nan),backend=backend)
    # Empty reflection results still validate a non-contiguous input in blocks.
    noncontiguous=np.zeros((4,3,1)).transpose(0,2,1)
    assert no_ref.amplitudes(noncontiguous,backend=backend).shape==(4,0)


@pytest.mark.parametrize('which,value',[
 ('hkl',[[1.2,0,0]]),('hkl',[[1,np.nan,0]]),('hkl',[1,2,3]),
 ('hkl',[[1+1j,0,0]]),('hkl',[[2**40,0,0]]),
 ('elements',['Xx']),('occupancies',[1.01]),('occupancies',[-.1]),
 ('occupancies',[np.inf]),('u_iso',[-.01]),('u_iso',[np.nan])])
def test_invalid_plan_inputs(which,value):
    args={'cell':Cell(10,10,10),'hkl':[[1,0,0]],'elements':['C'],'occupancies':[1.],'u_iso':[.02]}
    args[which]=value
    with pytest.raises((ValueError,TypeError)):
        ScatteringPlan(**args)


@pytest.mark.parametrize('positions',[
 np.zeros((1,3)),np.zeros((2,2,3)),np.zeros((1,1,4)),
 np.full((1,1,3),np.nan),np.full((1,1,3),np.inf),
 np.full((1,1,3),1j),np.full((1,1,3),'not-a-number')])
def test_invalid_positions(positions):
    plan=ScatteringPlan(Cell(10,10,10),[[1,0,0]],['C'],[1],[.02])
    with pytest.raises(ValueError):plan.amplitudes(positions,backend='numpy')


def test_output_memory_and_backend_arguments():
    plan=ScatteringPlan(Cell(10,10,10),[[1,0,0],[2,0,0]],['C'],[1],[.02],max_output_bytes=16)
    with pytest.raises(MemoryError,match='stream'):
        plan.amplitudes(np.zeros((1,1,3)),backend='numpy')
    assert plan.intensities(np.zeros((1,1,3)),backend='numpy').shape==(1,2)
    with pytest.raises(ValueError,match='backend'):plan.amplitudes(np.zeros((1,1,3)),backend='gpu')
    with pytest.raises(ValueError,match='threads'):plan.intensities(np.zeros((1,1,3)),backend='numpy',threads=0)


def test_numpy_fallback_without_numba(monkeypatch):
    plan=ScatteringPlan(Cell(10,10,10),[[1,0,0]],['C'],[1],[.02])
    p=np.array([[[.13,.27,.39]]]);expected=plan.amplitudes(p,backend='numpy')
    monkeypatch.setattr(kernels,'_numba',None)
    np.testing.assert_array_equal(plan.amplitudes(p,backend='auto'),expected)
    assert plan.diagnostics['available_backends']=={'numpy':True,'numba':False}
    with pytest.raises(ImportError):plan.amplitudes(p,backend='numba')


@pytest.mark.skipif(kernels._numba is None,reason='Numba optional dependency absent')
def test_numba_threads_one_and_four_restore_state_and_match_bits():
    nb=kernels._numba
    if nb.config.NUMBA_NUM_THREADS<4:pytest.skip('Runtime configured with fewer than four Numba workers')
    rng=np.random.default_rng(12)
    plan=ScatteringPlan(Cell(10,11,12),rng.integers(-5,6,(31,3)),['C','O']*8,np.ones(16),np.full(16,.02))
    positions=rng.random((5,16,3));before=nb.get_num_threads()
    a=plan.amplitudes(positions,backend='numba',threads=1)
    assert nb.get_num_threads()==before
    b=plan.amplitudes(positions,backend='numba',threads=4)
    assert nb.get_num_threads()==before
    np.testing.assert_array_equal(a,b)
    ia=plan.intensities(positions,backend='numba',threads=1)
    ib=plan.intensities(positions,backend='numba',threads=4)
    assert nb.get_num_threads()==before
    np.testing.assert_array_equal(ia,ib)


@pytest.mark.skipif(kernels._numba is None,reason='Numba optional dependency absent')
def test_numba_thread_mask_restored_after_kernel_failure(monkeypatch):
    nb=kernels._numba;before=nb.get_num_threads()
    plan=ScatteringPlan(Cell(10,10,10),[[1,0,0]],['C'],[1],[.02])
    def fail(*args):raise RuntimeError('injected worker failure')
    monkeypatch.setattr(kernels,'_intensities_numba',fail)
    with pytest.raises(RuntimeError,match='worker failure'):
        plan.intensities(np.array([[[.1,.2,.3]]]),backend='numba',threads=1)
    assert nb.get_num_threads()==before
    with pytest.raises(ValueError,match='maximum'):
        plan.amplitudes(np.zeros((1,1,3)),backend='numba',threads=nb.config.NUMBA_NUM_THREADS+1)
    assert nb.get_num_threads()==before


@pytest.mark.skipif(kernels._numba is None,reason='Numba optional dependency absent')
def test_empty_numba_task_still_rejects_out_of_range_thread_mask():
    plan=ScatteringPlan(Cell(10,10,10),np.empty((0,3)),['C'],[1],[.02])
    before=kernels._numba.get_num_threads()
    with pytest.raises(ValueError,match='maximum'):
        plan.amplitudes(np.zeros((2,1,3)),backend='numba',threads=kernels._numba.config.NUMBA_NUM_THREADS+1)
    assert kernels._numba.get_num_threads()==before
