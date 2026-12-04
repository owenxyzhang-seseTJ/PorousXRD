"""Independent mathematical audit of optimization, gauges and support completeness."""
from copy import deepcopy
import numpy as np
import pytest
from porousxrd.crystal import Cell,Atom,Crystal,Instrument,PowderData
from porousxrd.diffraction import calculate_pattern,generate_reflections,supported_reflections
from porousxrd.linalg import project_nonnegative,projected_jacobian,project_poisson
from porousxrd.refinement import Refiner,Parameter


def test_weighted_projected_derivative_with_inactive_nuisance_and_nonzero_residual():
    x=np.linspace(-1,1,151);sigma=.5+.7*(x+1)
    def design(t):
        return np.column_stack([np.exp(-((x-t)/.27)**2),np.ones(len(x)),(x+1)**2])
    t=.073;a=design(t);active=a[:,:2]/sigma[:,None];inactive=a[:,2]/sigma
    residual=inactive-active@np.linalg.lstsq(active,inactive,rcond=None)[0]
    residual*=.07/np.linalg.norm(residual)
    y=a[:,:2]@np.array([3.,5.])-sigma*residual
    p=project_nonnegative(a,y,sigma)
    assert np.array_equal(p.active,[True,True,False])
    eps=1e-6;da=(design(t+eps)-design(t-eps))/(2*eps)
    analytic=projected_jacobian(p,[da])[:,0]
    numeric=(project_nonnegative(design(t+eps),y,sigma).residual-
             project_nonnegative(design(t-eps),y,sigma).residual)/(2*eps)
    np.testing.assert_allclose(analytic,numeric,rtol=2e-6,atol=1e-8)


def test_whole_refiner_analytic_reduced_jacobian():
    c=Crystal(Cell(8.7,8.7,8.7),[Atom('Zn',[0,0,0]),Atom('O',[.5,.5,.5])],'P m -3 m')
    inst=Instrument(w=.0253,eta=.371,zero=.017)
    x=np.linspace(6.137,48.257,643)
    y=calculate_pattern(c,x,inst)*.001+20+.2*np.sin(x*.8)
    sigma=np.sqrt(y)*(1+.15*np.sin(x*.13))
    r=Refiner(PowderData(x,y,sigma),c,inst,background_degree=0)
    r.parameters=r._parameters(('zero','profile'))
    z=np.array([p.value for p in r.parameters]);p=project_nonnegative(r._design(z),y,sigma)
    analytic=projected_jacobian(p,r._derivatives(z))
    for j in range(len(z)):
        eps=1e-7;zp=z.copy();zm=z.copy();zp[j]+=eps;zm[j]-=eps
        numeric=(project_nonnegative(r._design(zp),y,sigma).residual-
                 project_nonnegative(r._design(zm),y,sigma).residual)/(2*eps)
        assert np.linalg.norm(analytic[:,j]-numeric)/np.linalg.norm(numeric)<2e-6


@pytest.mark.parametrize('sg,cell,expected',[
 ('P 1',Cell(8,9,10),3),
 ('P -1',Cell(8,9,10,83,97,104),6),
 ('P 2',Cell(8,9,10,90,103,90),5),
 ('P m',Cell(8,9,10,90,103,90),4),
 ('P 31',Cell(8,8,10,90,90,120),5)])
def test_continuous_origin_gauge_removed_for_polar_groups(sg,cell,expected):
    c=Crystal(cell,[Atom('Zn',[.137,.219,.343]),Atom('O',[.313,.427,.239])],sg)
    x=np.linspace(5,35,101)
    r=Refiner(PowderData(x,np.full(len(x),10.)),c,Instrument(),background_degree=0)
    assert len(r._parameters(('atoms',)))==expected


def test_polar_origin_fix_preserves_special_position():
    c=Crystal(Cell(8,9,10,90,103,90),[Atom('Zn',[.13,0,.34]),Atom('O',[.31,.42,.23])],'P m')
    x=np.linspace(5,35,101)
    r=Refiner(PowderData(x,np.full(len(x),10.)),c,Instrument(),background_degree=0)
    r.parameters=r._parameters(('atoms',))
    assert len(r.parameters)==3
    new,_=r._decode(np.full(3,.01))
    assert np.array_equal(new.atoms[0].frac,c.atoms[0].frac) if isinstance(new,Crystal) else np.array_equal(new[0].atoms[0].frac,c.atoms[0].frac)


def test_thin_svd_omitted_nullspace_cannot_receive_zero_uncertainty():
    class LinearAuditRefiner(Refiner):
        def _parameters(self,groups):
            return [Parameter(f'theta{k}',0.,-.05,.05,lambda c,i,v:None) for k in range(7)]
        def _design(self,z):
            first=np.ones(5)+np.asarray(z[:5])
            return np.column_stack([first,np.ones(5)])
    c=Crystal(Cell(8,8,8),[Atom('C',[0,0,0])])
    data=PowderData(np.linspace(5,10,5),np.full(5,10.),np.ones(5))
    result=LinearAuditRefiner(data,c,background_degree=0).fit(parameters=('audit',),absolute_sigma=True,validate_reflections=False)
    assert result.diagnostics['nonlinear_rank']<7
    assert np.isinf(result.standard_errors[-2:]).all()
    assert result.diagnostics['covariance_is_pseudoinverse']


def test_broad_peak_missing_reflection_tails_are_recovered():
    c=Crystal(Cell(12,12,12),[Atom('Zn',[0,0,0]),Atom('O',[.5,.5,.5])],'P m -3 m')
    inst=Instrument(w=.5,eta=.5);x=np.linspace(5,25,400)
    y=calculate_pattern(c,x,inst)*.001+10
    result=Refiner(PowderData(x,y),c,inst,background_degree=0).fit(parameters=())
    assert result.success
    assert result.metrics['r_wp']<1e-10
    np.testing.assert_allclose(result.coefficients,[.001,10],rtol=1e-10)
    check=result.diagnostics['reflection_envelope_checks'][0]
    assert check['weighted_rwp_change']>1e-4
    assert check['intersecting_hkl_counts'][0]>check['previous_hkl_counts'][0]


def test_supported_reflections_equal_full_domain_forward_calculation():
    c=Crystal(Cell(10,10,10),[Atom('Zn',[0,0,0])],'P m -3 m')
    inst=Instrument(u=.004,v=.002,w=.02,eta=.37);x=np.linspace(4,35,400)
    full=generate_reflections(c.cell,c.spacegroup,inst.wavelength,0,179.999)
    supported=supported_reflections(c.cell,c.spacegroup,inst.wavelength,x,inst)
    assert len(supported)<len(full)
    np.testing.assert_allclose(calculate_pattern(c,x,inst,reflections=supported),
                               calculate_pattern(c,x,inst,reflections=full),rtol=1e-13,atol=1e-10)


def test_poisson_unsupported_observation_is_explicit_failure():
    with pytest.raises(ValueError,match='zero support'):
        project_poisson(np.array([[1.],[0.]]),np.array([1.,5.]))


def test_absolute_sigma_preserves_nonzero_uncertainty_for_noiseless_mean():
    c=Crystal(Cell(5.431,5.431,5.431),[Atom('Si',[.125,.125,.125],u_iso=.005)],'F d -3 m:2')
    x=np.linspace(15,90,1201);inst=Instrument(w=.02,eta=.4,zero=.023)
    y=calculate_pattern(c,x,inst)*.03+20
    r=Refiner(PowderData(x,y,np.sqrt(y)),c,inst,background_degree=0)
    result=r.fit(parameters=('zero',),absolute_sigma=True)
    assert result.success
    assert np.isfinite(result.standard_errors).all() and np.all(result.standard_errors>0)
    assert result.diagnostics['covariance_scaling']=='absolute supplied sigma'


def test_poisson_cell_recovery_with_real_count_noise():
    c=Crystal(Cell(5.431,5.431,5.431),[Atom('Si',[.125,.125,.125],u_iso=.005)],'F d -3 m:2')
    x=np.linspace(20,90,1201);inst=Instrument(w=.02,eta=.4,zero=.023)
    mean=calculate_pattern(c,x,inst)*.05+20
    y=np.random.default_rng(123).poisson(mean)
    start=c.copy();start.cell=Cell(5.438,5.438,5.438)
    result=Refiner(PowderData(x,y),start,inst,background_degree=0).fit(parameters=('cell',),likelihood='poisson',max_nfev=80)
    assert result.success
    assert abs(result.crystal.cell.a-c.cell.a)<.001
    assert result.diagnostics['covariance_scaling']=='expected Poisson Fisher information'
