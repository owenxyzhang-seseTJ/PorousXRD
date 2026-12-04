"""Independent physical invariants, not just API smoke tests."""
import numpy as np
import pytest
import gemmi
from scipy.integrate import trapezoid
from porousxrd.crystal import Cell, Atom, Crystal, Instrument, PowderData
from porousxrd.diffraction import (generate_reflections, structure_factors, atomic_form_factor,
    profile_matrix, profile_tail_fraction, calculate_pattern, update_reflections, peak_widths)
from porousxrd.io import read_cif, write_cif, read_pattern, write_pattern, to_gemmi


def test_triclinic_metric_matches_independent_gemmi():
    c = Cell(8.2, 11.3, 13.1, 74.2, 96.1, 112.3)
    h = np.array([[1,2,3],[-3,2,1],[0,4,2],[1,0,0]])
    expected = np.array([c.to_gemmi().calculate_d(i.tolist()) for i in h])
    np.testing.assert_allclose(c.d_spacings(h), expected, rtol=1e-12)
    assert c.volume == pytest.approx(c.to_gemmi().volume, rel=1e-12)
    np.testing.assert_allclose(c.matrix.T@c.matrix, c.metric, rtol=1e-14)


@pytest.mark.parametrize('args', [(0,1,1),(1,1,1,10,10,170),(1,1,1,90,180,90)])
def test_invalid_cells_rejected(args):
    with pytest.raises(ValueError): Cell(*args)


def test_metric_symmetry_mismatch_rejected():
    with pytest.raises(ValueError, match='incompatible'):
        Crystal(Cell(10,11,12), [Atom('C',[0,0,0])], 'P m -3 m')


@pytest.mark.parametrize('symbol', ['H','C','O','S','Fe','Cu','Zn','Zr'])
def test_it92_matches_independent_gemmi_evaluation(symbol):
    q = np.array([0.,0.001,0.02,0.2,1.])
    expected = np.array([gemmi.Element(symbol).it92.calculate_sf(float(v)) for v in q])
    np.testing.assert_allclose(atomic_form_factor(symbol,q), expected, rtol=3e-7, atol=2e-6)


def test_bcc_extinction_and_known_multiplicities():
    c = Cell(4,4,4)
    r = generate_reflections(c, 'I m -3 m', 1.5406, 1, 100)
    assert np.all(np.mod(r.hkl.sum(axis=1),2)==0)
    def multiplicity(norm2):
        return r.multiplicity[np.sum(r.hkl*r.hkl,axis=1)==norm2].item()
    assert multiplicity(2)==12  # 110
    assert multiplicity(4)==6   # 200
    assert multiplicity(6)==24  # 211
    assert multiplicity(8)==12  # 220


def test_friedel_p1_multiplicity_two_and_orbit_count():
    c=Cell(9,10,11,80,95,105)
    r=generate_reflections(c,'P 1',1.0,1,35)
    assert np.all(r.multiplicity==2)
    gc=c.to_gemmi(); sg=gemmi.SpaceGroup('P 1')
    dmin=1/(2*np.sin(np.radians(35/2)))
    dmax=1/(2*np.sin(np.radians(1/2)))
    assert np.sum(r.multiplicity)==gemmi.count_reflections(gc,sg,dmin,dmax,False)


def test_screw_glide_absences():
    c=Cell(9,10,11,90,104,90)
    r=generate_reflections(c,'P 21/c',1.5406,1,70)
    ops=gemmi.SpaceGroup('P 21/c').operations()
    assert not np.any(ops.systematic_absences(r.hkl))
    assert not any(h==0 and l==0 and k%2 for h,k,l in r.hkl)
    assert not any(k==0 and l%2 for h,k,l in r.hkl)


def test_special_position_not_overcounted():
    crystal=Crystal(Cell(4,4,4),[Atom('Fe',[0,0,0],u_iso=0)],'I m -3 m')
    assert len(crystal.expanded_atoms())==2
    h=np.array([[1,0,0],[1,1,0],[2,0,0]])
    f=structure_factors(crystal,h)
    expected=2*atomic_form_factor('Fe',np.array([2,4])/(4*4**2))
    assert abs(f[0])<1e-10
    np.testing.assert_allclose(f[1:].real,expected,rtol=1e-12)


def test_factors_against_independent_gemmi_direct_summation():
    c=Crystal(Cell(10,11,12,90,102,90),
      [Atom('Zn',[0.13,0.21,0.34],0.91,0.015,'Zn1'),
       Atom('C',[0.29,0.07,0.12],1.,0.025,'C1'),
       Atom('O',[0.,0.,0.],0.8,0.032,'O1')], 'P 21/c')
    h=np.array([[1,0,1],[0,2,0],[2,1,3],[4,0,2],[3,3,2]])
    st=to_gemmi(c)
    st.change_occupancies_to_crystallographic()
    calc=gemmi.StructureFactorCalculatorX(st.cell)
    ref=np.array([calc.calculate_sf_from_small_structure(st,k.tolist()) for k in h])
    np.testing.assert_allclose(structure_factors(c,h),ref,rtol=2e-6,atol=2e-6)


def test_translation_invariance_and_friedel_relation():
    c=Crystal(Cell(12,13,14),[Atom('C',[0.13,0.21,0.34]),Atom('O',[0.3,0.4,0.2])])
    h=np.array([[1,2,3],[2,0,1],[3,1,0]])
    f=structure_factors(c,h)
    np.testing.assert_allclose(structure_factors(c,-h),np.conj(f),atol=1e-12)
    shifted=c.copy()
    for a in shifted.atoms:a.frac += [0.147,0.281,0.390]
    np.testing.assert_allclose(np.abs(structure_factors(shifted,h)),np.abs(f),atol=1e-12)


def test_debye_waller_exact_ratio():
    c=Crystal(Cell(10,10,10),[Atom('C',[0,0,0],u_iso=0)])
    h=np.array([[1,2,3],[2,2,1]])
    f0=structure_factors(c,h)
    c.atoms[0].u_iso=0.04
    f1=structure_factors(c,h)
    q2=np.sum(h*h,axis=1)/100/4
    np.testing.assert_allclose(f1/f0,np.exp(-8*np.pi**2*0.04*q2),rtol=1e-12)


def test_profile_area_and_edge_not_renormalized():
    x=np.linspace(-100,100,200001)
    p=profile_matrix(x,[0],[1],eta=0.37,cutoff=20).toarray()[:,0]
    area=trapezoid(p,x)
    assert area==pytest.approx(1-profile_tail_fraction(0.37,20),abs=1e-6)
    x2=np.linspace(0,100,100001)
    p2=profile_matrix(x2,[0],[1],eta=0,cutoff=20).toarray()[:,0]
    assert trapezoid(p2,x2)==pytest.approx(0.5,abs=1e-10)


def test_sparse_and_full_profile_agree_inside_window():
    x=np.linspace(5,35,3001)
    sparse=profile_matrix(x,[12.3,22.1],[0.12,0.18],0.5,cutoff=8).toarray()
    full=profile_matrix(x,[12.3,22.1],[0.12,0.18],0.5,cutoff=np.inf).toarray()
    np.testing.assert_allclose(sparse[sparse!=0],full[sparse!=0],rtol=0,atol=0)
    assert np.count_nonzero(sparse)<np.count_nonzero(full)/5


def test_fixed_hkl_update_moves_bragg_peaks():
    c=Crystal(Cell(10,10,10),[Atom('C',[0,0,0])],'P m -3 m')
    inst=Instrument(w=0.0025)
    r=generate_reflections(c.cell,c.spacegroup,inst.wavelength,1,40)
    x=np.linspace(8,10,2001)
    y0=calculate_pattern(c,x,inst,reflections=r)
    c.cell=Cell(10.2,10.2,10.2)
    y1=calculate_pattern(c,x,inst,reflections=r)
    assert x[y1.argmax()]<x[y0.argmax()]-0.1
    new=update_reflections(r,c.cell,inst.wavelength)
    assert new.two_theta[0]<r.two_theta[0]


def test_reflection_cap_and_invalid_widths():
    with pytest.raises(ValueError,match='cap'):
        generate_reflections(Cell(100,100,100),'P 1',1.,0,60,max_reflections=100)
    with pytest.raises(ValueError,match='positive'):
        peak_widths([30],Instrument(w=-1))


def test_cif_and_pattern_roundtrip(tmp_path):
    c=Crystal(Cell(10,11,12,90,100,90),[Atom('C',[.1,.2,.3],.8,.04,'C1')],'P 21/c','test_structure')
    p=tmp_path/'roundtrip.cif';write_cif(c,p);loaded=read_cif(p)
    assert loaded.group.operations()==c.group.operations()
    np.testing.assert_allclose(loaded.atoms[0].frac,c.atoms[0].frac)
    assert loaded.atoms[0].occupancy==pytest.approx(.8)
    assert loaded.atoms[0].u_iso==pytest.approx(.04)
    assert len(loaded.expanded_atoms())==4
    data=PowderData([5,6,7],[10,20,30],[1,2,3]);q=tmp_path/'pattern.xy'
    write_pattern(q,data);d=read_pattern(q)
    np.testing.assert_array_equal(d.sigma,data.sigma)


def test_anisotropic_cif_rejected(tmp_path):
    c=Crystal(Cell(10,10,10),[Atom('C',[.1,.2,.3])])
    st=to_gemmi(c);st.sites[0].aniso=gemmi.SMat33d(.01,.02,.03,0,0,0)
    p=tmp_path/'aniso.cif';p.write_text(st.make_cif_block().as_string())
    with pytest.raises(ValueError,match='isotropic ADPs'):
        read_cif(p)


def test_powder_invalid_arrays():
    with pytest.raises(ValueError):PowderData([1,1,2],[1,2,3])
    with pytest.raises(ValueError):PowderData([1,2,3],[1,2,3],[1,0,1])


@pytest.mark.parametrize('sgname,cell', [
 ('P 21/c',Cell(9,10,11,90,102,90)),
 ('P 21 21 21',Cell(9,10,11)),
 ('P 41',Cell(9,9,11)),
 ('P 63/m m c',Cell(9,9,11,90,90,120)),
 ('F d -3 m',Cell(9,9,9)),
 ('R -3 c:H',Cell(9,9,11,90,90,120))])
def test_multiplicity_sum_equals_full_reciprocal_sphere(sgname,cell):
    r=generate_reflections(cell,sgname,1.5406,1,40)
    sg=gemmi.SpaceGroup(sgname)
    dmin=1.5406/(2*np.sin(np.radians(20)))
    dmax=1.5406/(2*np.sin(np.radians(0.5)))
    full=gemmi.make_miller_array(cell.to_gemmi(),sg,dmin,dmax,False)
    full=full[~sg.operations().systematic_absences(full)]
    assert sum(r.multiplicity)==len(full)


def test_wyckoff_tangent_basis_preserves_multiplicity():
    from porousxrd.crystal import symmetry_coordinate_basis
    fixed=Crystal(Cell(4,4,4),[Atom('Fe',[0,0,0])],'I m -3 m')
    assert symmetry_coordinate_basis(fixed,0).shape==(3,0)
    mirror=Crystal(Cell(8,9,10,90,100,90),[Atom('C',[.13,0,.24])],'P m')
    basis=symmetry_coordinate_basis(mirror,0)
    assert basis.shape==(3,2)
    assert np.allclose(basis[1],0)
    n=len(mirror.expanded_atoms())
    mirror.atoms[0].frac += basis@np.array([.02,.01])
    assert len(mirror.expanded_atoms())==n
    general=Crystal(Cell(8,9,10,90,100,90),[Atom('C',[.13,.25,.24])],'P 21/c')
    assert symmetry_coordinate_basis(general,0).shape==(3,3)


@pytest.mark.parametrize('name', ['center','fwhm','eta'])
def test_analytic_profile_derivatives_vs_central_difference(name):
    from porousxrd.diffraction import profile_derivatives
    x=np.linspace(5,35,2001)
    centers=np.array([12.371,22.117]);widths=np.array([.123,.182]);eta=.37
    analytic=profile_derivatives(x,centers,widths,eta,cutoff=np.inf)[name].toarray()
    eps=1e-6
    for j in range(2):
        cp=centers.copy();cm=centers.copy();hp=widths.copy();hm=widths.copy()
        ep=np.full(2,eta);em=np.full(2,eta)
        if name=='center':cp[j]+=eps;cm[j]-=eps
        elif name=='fwhm':hp[j]+=eps;hm[j]-=eps
        else:ep[j]+=eps;em[j]-=eps
        numeric=(profile_matrix(x,cp,hp,ep,cutoff=np.inf).toarray()-
                 profile_matrix(x,cm,hm,em,cutoff=np.inf).toarray())/(2*eps)
        np.testing.assert_allclose(analytic[:,j],numeric[:,j],rtol=3e-7,atol=1e-7)


@pytest.mark.parametrize('name', ['zero','u','v','w','eta'])
def test_analytic_instrument_jacobian(name):
    from porousxrd.diffraction import calculate_pattern_instrument_derivatives
    import copy
    c=Crystal(Cell(10,10,10),[Atom('Zn',[0,0,0]),Atom('O',[.5,.5,.5])],'P m -3 m')
    inst=Instrument(u=.002,v=.001,w=.0144,eta=.37,zero=.023)
    r=generate_reflections(c.cell,c.spacegroup,inst.wavelength,1,45)
    x=np.linspace(5,35,2001)
    analytic=calculate_pattern_instrument_derivatives(c,x,inst,r,cutoff=np.inf)[name]
    eps=1e-7 if name in ('u','v','w') else 1e-6
    ip=copy.deepcopy(inst);im=copy.deepcopy(inst)
    setattr(ip,name,getattr(inst,name)+eps);setattr(im,name,getattr(inst,name)-eps)
    numerical=(calculate_pattern(c,x,ip,reflections=r,cutoff=np.inf)-
               calculate_pattern(c,x,im,reflections=r,cutoff=np.inf))/(2*eps)
    np.testing.assert_allclose(analytic,numerical,rtol=1e-5,atol=1e-3)


def test_intensity_cache_profile_hit_and_structural_invalidation():
    from porousxrd.diffraction import clear_forward_caches,forward_cache_info
    c=Crystal(Cell(10,10,10),[Atom('C',[.1,.2,.3])])
    inst=Instrument();r=generate_reflections(c.cell,c.spacegroup,inst.wavelength,5,20)
    x=np.linspace(5,20,301)
    clear_forward_caches()
    calculate_pattern(c,x,inst,reflections=r)
    info=forward_cache_info()['intensities'];assert info['misses']==1
    inst.w*=1.1;inst.zero=.01
    calculate_pattern(c,x,inst,reflections=r)
    info=forward_cache_info()['intensities'];assert info['hits']==1 and info['misses']==1
    c.atoms[0].frac[0]+=.01
    calculate_pattern(c,x,inst,reflections=r)
    info=forward_cache_info()['intensities'];assert info['misses']==2
    c.cell.a*=1.01
    calculate_pattern(c,x,inst,reflections=r)
    info=forward_cache_info()['intensities'];assert info['misses']==3


@pytest.mark.parametrize('alpha', [.93,1.0,1.07])
def test_radial_structure_factor_scale_derivative(alpha):
    from porousxrd.diffraction import structure_factors_with_scale_derivative
    base=Cell(8.7,9.3,12.4,81,101,107)
    c=Crystal(Cell(*(np.array(base.parameters[:3])*alpha),*base.parameters[3:]),
              [Atom('Zn',[.13,.27,.34],.8,.023),Atom('C',[.21,.39,.17],1.,.051),Atom('O',[.31,.14,.53],.7,.007)])
    h=np.array([[1,2,3],[3,2,1],[0,1,0],[2,0,4],[-1,3,2]])
    f,df=structure_factors_with_scale_derivative(c,h,alpha)
    np.testing.assert_allclose(f,structure_factors(c,h),rtol=1e-13,atol=1e-12)
    eps=1e-6;cp=c.copy();cm=c.copy()
    cp.cell=Cell(*(np.array(base.parameters[:3])*(alpha+eps)),*base.parameters[3:])
    cm.cell=Cell(*(np.array(base.parameters[:3])*(alpha-eps)),*base.parameters[3:])
    numeric=(structure_factors(cp,h)-structure_factors(cm,h))/(2*eps)
    np.testing.assert_allclose(df,numeric,rtol=2e-8,atol=1e-8)


@pytest.mark.parametrize('polarization', [True,False])
@pytest.mark.parametrize('alpha', [.97,1.04])
def test_full_pattern_isotropic_scale_analytic_derivative(alpha,polarization):
    from porousxrd.diffraction import calculate_pattern_cell_scale_derivative
    base=Cell(8.7,9.3,12.4,90,101,90)
    c=Crystal(Cell(*(np.array(base.parameters[:3])*alpha),*base.parameters[3:]),
              [Atom('Zn',[.13,.27,.34],.8,.023),Atom('C',[.21,.39,.17],1.,.051),Atom('O',[0,0,0],.7,.007)],'P 21/c')
    inst=Instrument(u=.003,v=.002,w=.021,eta=.37,zero=.017)
    r=generate_reflections(c.cell,c.spacegroup,inst.wavelength,2,70)
    x=np.linspace(7.17,56.23,701);eps=2e-7
    analytic=calculate_pattern_cell_scale_derivative(c,x,inst,r,alpha,scale=.003,polarization=polarization,cutoff=np.inf)
    cp=c.copy();cm=c.copy()
    cp.cell=Cell(*(np.array(base.parameters[:3])*(alpha+eps)),*base.parameters[3:])
    cm.cell=Cell(*(np.array(base.parameters[:3])*(alpha-eps)),*base.parameters[3:])
    numeric=(calculate_pattern(cp,x,inst,scale=.003,reflections=r,polarization=polarization,cutoff=np.inf)-
             calculate_pattern(cm,x,inst,scale=.003,reflections=r,polarization=polarization,cutoff=np.inf))/(2*eps)
    assert np.linalg.norm(analytic-numeric)/np.linalg.norm(numeric)<2e-7
    np.testing.assert_allclose(analytic,numeric,rtol=2e-5,atol=1e-4)


def test_scale_derivative_at_peak_center_retains_radial_and_lp_terms():
    from porousxrd.diffraction import calculate_pattern_cell_scale_derivative,ReflectionSet
    c=Crystal(Cell(10,10,10),[Atom('Cu',[0,0,0],u_iso=.04)])
    inst=Instrument(w=.0144,eta=.5)
    full=generate_reflections(c.cell,c.spacegroup,inst.wavelength,1,30)
    j=5;r=ReflectionSet(full.hkl[j:j+1],full.d[j:j+1],full.two_theta[j:j+1],full.multiplicity[j:j+1])
    center=r.two_theta[0];x=np.array([center-.1,center,center+.1])
    analytic=calculate_pattern_cell_scale_derivative(c,x,inst,r,current_scale=1.,cutoff=np.inf)
    eps=1e-6;cp=c.copy();cm=c.copy();cp.cell=Cell(*([10*(1+eps)]*3));cm.cell=Cell(*([10*(1-eps)]*3))
    numeric=(calculate_pattern(cp,x,inst,reflections=r,cutoff=np.inf)-calculate_pattern(cm,x,inst,reflections=r,cutoff=np.inf))/(2*eps)
    # dP/dcenter vanishes at exact peak center and width is constant, so this
    # isolates dI/dalpha: atomic radial factors, DW and Lorentz-polarization.
    assert abs(analytic[1])>1
    assert analytic[1]==pytest.approx(numeric[1],rel=3e-7)


def test_direct_instrument_accumulation_matches_sparse_derivative_reference():
    from porousxrd.diffraction import calculate_pattern_instrument_derivatives,profile_derivatives,reflection_intensities
    c=Crystal(Cell(8,8,8),[Atom('Zn',[0,0,0]),Atom('O',[.5,.5,.5])],'P m -3 m')
    inst=Instrument(u=.002,v=.003,w=.02,eta=.43,zero=.017)
    x=np.linspace(5,50,701);r=generate_reflections(c.cell,c.spacegroup,inst.wavelength,1,70)
    widths=peak_widths(r.two_theta,inst);intensity=reflection_intensities(c,r)
    d=profile_derivatives(x,r.two_theta+inst.zero,widths,inst.eta)
    t=np.tan(np.radians(r.two_theta/2));common=intensity/(2*widths)
    expected={'zero':d['center']@intensity,'eta':d['eta']@intensity,
              'w':d['fwhm']@common,'v':d['fwhm']@(common*t),'u':d['fwhm']@(common*t*t)}
    actual=calculate_pattern_instrument_derivatives(c,x,inst,r)
    for key in actual:
        np.testing.assert_allclose(actual[key],expected[key],rtol=3e-13,atol=1e-7)


@pytest.mark.parametrize('polarization', [True,False])
def test_fused_bundle_matches_independent_pattern_and_derivative_apis(polarization):
    from porousxrd.diffraction import (calculate_pattern_bundle,
        calculate_pattern_cell_scale_derivative,calculate_pattern_instrument_derivatives)
    alpha=1.037
    c=Crystal(Cell(8.7*alpha,9.3*alpha,12.4*alpha,90,101,90),
              [Atom('Zn',[.13,.27,.34],.8,.023),Atom('C',[.21,.39,.17],1.,.051),Atom('O',[0,0,0],.7,.007)],'P 21/c')
    inst=Instrument(u=.003,v=.002,w=.021,eta=.37,zero=.017)
    r=generate_reflections(c.cell,c.spacegroup,inst.wavelength,1,100)
    original_hkl=r.hkl.copy();original_angles=r.two_theta.copy()
    x=np.linspace(7.17,56.23,701)
    bundle=calculate_pattern_bundle(c,x,inst,r,current_scale=alpha,polarization=polarization)
    expected=calculate_pattern(c,x,inst,reflections=r,polarization=polarization)
    np.testing.assert_allclose(bundle['pattern'],expected,rtol=2e-12,atol=1e-7)
    expected_cell=calculate_pattern_cell_scale_derivative(c,x,inst,r,current_scale=alpha,polarization=polarization)
    np.testing.assert_allclose(bundle['derivatives']['cell_scale'],expected_cell,rtol=2e-11,atol=1e-5)
    expected_inst=calculate_pattern_instrument_derivatives(c,x,inst,r,polarization=polarization)
    for name,val in expected_inst.items():
        np.testing.assert_allclose(bundle['derivatives'][name],val,rtol=2e-11,atol=1e-6)
    assert bundle['diagnostics']['n_supported_reflections']<len(r)
    assert bundle['diagnostics']['structure_factor_passes']==1
    np.testing.assert_array_equal(r.hkl,original_hkl)
    np.testing.assert_array_equal(r.two_theta,original_angles)


def test_fused_bundle_with_automatically_complete_reflections():
    from porousxrd.diffraction import calculate_pattern_bundle
    c=Crystal(Cell(8,8,8),[Atom('Cu',[0,0,0])],'P m -3 m')
    inst=Instrument(w=.023,eta=.41);x=np.linspace(4.1,36.7,411)
    bundle=calculate_pattern_bundle(c,x,inst)
    np.testing.assert_allclose(bundle['pattern'],calculate_pattern(c,x,inst),rtol=1e-12,atol=1e-7)


def test_fused_bundle_rejects_empty_sampled_support_before_scattering(monkeypatch):
    import porousxrd.diffraction as diffraction
    from porousxrd.diffraction import ReflectionSet
    c=Crystal(Cell(4,4,4),[Atom('Cu',[0,0,0])],'P m -3 m')
    inst=Instrument(w=.0025,eta=.5)
    refs=generate_reflections(c.cell,c.spacegroup,inst.wavelength,30,80)
    x=np.linspace(1,2,101)
    def must_not_run(*args,**kwargs):
        raise AssertionError('no structure-factor evaluation is needed for empty support')
    monkeypatch.setattr(diffraction,'structure_factors_with_scale_derivative',must_not_run)
    bundle=diffraction.calculate_pattern_bundle(c,x,inst,refs)
    assert np.all(bundle['pattern']==0)
    assert all(np.all(v==0) for v in bundle['derivatives'].values())
    assert bundle['diagnostics']['n_supported_reflections']==0
    assert bundle['diagnostics']['structure_factor_passes']==0
    empty=ReflectionSet(np.empty((0,3),dtype=int),np.empty(0),np.empty(0),np.empty(0,dtype=int))
    bundle=diffraction.calculate_pattern_bundle(c,x,inst,empty)
    assert np.all(bundle['pattern']==0)
    assert bundle['diagnostics']['n_input_reflections']==0
