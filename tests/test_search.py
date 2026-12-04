"""Synthetic algorithm checks; these fixtures are not experimental MOF data."""
import numpy as np
import pytest
from itertools import product
from porousxrd.crystal import Cell, Atom, Crystal, Instrument, PowderData
from porousxrd.diffraction import calculate_pattern
from porousxrd.search import (RigidFragment, Torsion, FragmentModel, search_candidates,
                             PowderObjective, solve_structure)
from porousxrd.restraints import minimum_image_displacement, BondRestraint, AngleRestraint, GeometryRestraints
from porousxrd.indexing import index_peaks, extract_peaks


def test_exact_minimum_image_skew_cell():
    cell = Cell(7., 8., 9., 63., 72., 38.)
    delta = np.array([0.48, 0.49, -0.48])
    actual = minimum_image_displacement(delta, cell)
    shifts = np.asarray(list(product(range(-4, 5), repeat=3)))
    cartesian = (delta-shifts) @ cell.matrix.T
    truth = np.min(np.linalg.norm(cartesian, axis=1))
    np.testing.assert_allclose(np.linalg.norm(actual), truth, rtol=1e-13)
    # Demonstrates why componentwise rounding is insufficient for this case.
    assert np.linalg.norm(actual) < np.linalg.norm(cell.matrix @ delta) - 0.1


def test_restraints_bond_angle_and_periodic_contacts():
    crystal = Crystal(Cell(10.,10.,10.), [Atom('C',[0.98,0.,0.]), Atom('C',[0.12,0.,0.]),
                                        Atom('O',[0.12,0.14,0.])])
    restraints = GeometryRestraints([BondRestraint(0,1,1.4), BondRestraint(1,2,1.4)],
                                   [AngleRestraint(0,1,2,90.)])
    np.testing.assert_allclose(restraints.residuals(crystal), 0., atol=1e-12)
    overlap = GeometryRestraints(contact_minimum=1.6)
    assert overlap.penalty(crystal) > 0


def test_rigid_fragment_torsions_preserve_axis_bonds():
    fragment = RigidFragment(['C']*4, [[0,0,0],[1.5,0,0],[1.5,1.5,0],[3,1.5,0]],
                             torsions=[Torsion((0,1),(2,3))])
    xyz = fragment.coordinates([np.pi/2])
    np.testing.assert_allclose(np.linalg.norm(xyz[2]-xyz[1]), 1.5)
    np.testing.assert_allclose(np.linalg.norm(xyz[3]-xyz[2]), 1.5)
    model = FragmentModel(Cell(10,11,12), [fragment], fix_first_origin=True)
    crystal = model.decode([0.2,-0.1,0.3,np.pi/2])
    distance = np.linalg.norm(minimum_image_displacement(crystal.atoms[2].frac-crystal.atoms[1].frac,crystal.cell))
    np.testing.assert_allclose(distance,1.5)
    assert len(model.bounds)==4
    with pytest.raises(ValueError, match='only for P1'):
        FragmentModel(Cell(10,10,10), [fragment], spacegroup='P -1', fix_first_origin=True)


def test_sobol_de_reproducible_multimodal_recovery():
    def objective(p):
        return (p[0]**2-0.49)**2 + 2*(p[1]-0.25)**2
    settings = dict(seed=19,n_initial=32,keep=2,maxiter=50,coarse_objective=objective, diversity=0.1)
    first = search_candidates(objective,[(-1.5,1.5),(-1.,1.)],**settings)
    second = search_candidates(objective,[(-1.5,1.5),(-1.,1.)],**settings)
    assert first[0].score < 1e-10
    np.testing.assert_allclose(first[0].parameters,second[0].parameters)
    assert first[0].metadata['evaluations']['coarse'] ==32
    assert first[0].metadata['screening_is_heuristic']


def test_search_budget_is_respected():
    candidates=search_candidates(lambda p: float(p@p),[(-1.,1.),(-1.,1.)],
                                 n_initial=16,maxiter=100,max_evaluations=31)
    assert candidates
    assert candidates[0].metadata['evaluations']['full']==31
    assert candidates[0].metadata['budget_exhausted']


def test_powder_projection_recovers_scale_background_and_bins():
    cell=Cell(7.1,8.3,9.7,82.,93.,105.)
    fixed=[Atom('Zn',[0,0,0])]
    fragment=RigidFragment(['O'],[[0,0,0]],orientable=False)
    model=FragmentModel(cell,[fragment],fixed_atoms=fixed)
    parameters=np.array([0.17,0.28,0.34])
    instrument=Instrument(w=0.0225,eta=0.35)
    x=np.linspace(5.,42.,900)
    crystal=model.decode(parameters)
    signal=calculate_pattern(crystal,x,instrument)
    mapped=2*(x-x[0])/(x[-1]-x[0])-1
    y=0.012*signal+12.+3.*mapped
    data=PowderData(x,y,np.ones_like(x))
    for bin_size in [1,4]:
        objective=PowderObjective(data,model,instrument,background_degree=1,bin_size=bin_size)
        result=objective.evaluate(parameters,details=True)
        assert result['data_chi2']<1e-12
        np.testing.assert_allclose(result['scale'],0.012,rtol=1e-10)
        np.testing.assert_allclose(result['background'],[12.,3.],atol=1e-8)
        assert objective(parameters+np.array([0.03,0,0]))>1.


def test_cubic_indexing_with_one_impurity_and_noise():
    true_a=9.37
    n=np.array([1,2,3,4,5,6,8,9,10,11,12,13])
    peaks=np.degrees(2*np.arcsin(1.5406*np.sqrt(n)/(2*true_a)))
    peaks+=np.random.default_rng(4).normal(0,0.001,len(peaks))
    peaks=np.sort(np.r_[peaks,19.345])
    candidates=index_peaks(peaks,1.5406,systems=('cubic',),length_bounds=(7.,12.),
                           allowed_impurities=1,tolerance=0.02,maxiter=20,n_initial=32,keep=3)
    assert candidates
    assert abs(candidates[0].cell.a-true_a)<0.003
    assert candidates[0].indexed_fraction>=12/13
    assert sum(h is None for h in candidates[0].matched_hkl)==1
    assert candidates[0].metadata['enumeration_complete_within_bounds']
    assert not candidates[0].metadata['unique_indexing_proven']


def test_index_rejects_triclinic_and_bad_peaks():
    with pytest.raises(ValueError,match='supports'):
        index_peaks([5.,10.,15.],1.54,systems=('triclinic',),allowed_impurities=0)
    with pytest.raises(ValueError,match='increase'):
        index_peaks([5.,5.,15.],1.54)


def test_peak_detection_retains_original_units():
    x=np.linspace(1.,10.,901)
    y=3.+100*np.exp(-((x-3.)/.05)**2)+80*np.exp(-((x-7.)/.07)**2)
    data=PowderData(x,y,np.ones_like(x))
    peaks,metadata=extract_peaks(data,prominence=20.)
    np.testing.assert_allclose(peaks,[3.,7.],atol=0.01)
    assert metadata['preprocessing']=='none'


@pytest.mark.parametrize('system,cell',[
    ('tetragonal',Cell(8.4,8.4,13.2)),
    ('hexagonal',Cell(8.4,8.4,13.2,90,90,120)),
    ('orthorhombic',Cell(7.3,9.6,12.1)),
    ('monoclinic',Cell(7.3,9.6,12.1,90,104,90)),
])
def test_non_cubic_indexing_recovers_small_synthetic_cells(system,cell):
    # Independent lattice-matrix quadratic form, all sign combinations.
    hkl=np.asarray(list(product(range(-6,7),repeat=3)))
    hkl=hkl[np.any(hkl!=0,axis=1)]
    qq=np.einsum('ni,ij,nj->n',hkl,cell.reciprocal_metric,hkl)
    qq=np.unique(np.round(qq,10))[:20]
    peaks=np.degrees(2*np.arcsin(1.5406*np.sqrt(qq)/2))
    best=index_peaks(peaks,1.5406,systems=(system,),length_bounds=(5,15),
                     beta_bounds=(95,115),tolerance=.02,allowed_impurities=0,
                     maxiter=60,n_initial=128,n_metric_proposals=5000,keep=3,seed=2)[0]
    np.testing.assert_allclose(np.sort([best.cell.a,best.cell.b,best.cell.c]),
                               np.sort([cell.a,cell.b,cell.c]),atol=1e-5)
    np.testing.assert_allclose(best.cell.beta,cell.beta,atol=1e-5)
    assert best.indexed_fraction==1.


def test_hexagonal_metric_centering_does_not_drop_negative_index_lines():
    from porousxrd.indexing import _rows_for_system
    # For I centering, (1,-1,0) is allowed, although (1,0,0) is extinct.
    rows,hkl=_rows_for_system('hexagonal','I',3,.2,10.,10000)
    target=np.array([4./3.,0.])
    matches=np.all(np.isclose(rows,target),axis=1)
    assert np.any(matches)
    assert np.all(np.sum(hkl[matches],axis=1)%2==0)
