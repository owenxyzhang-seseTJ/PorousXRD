from copy import deepcopy
import numpy as np
import pytest
from porousxrd.crystal import Cell,Atom,Crystal,Instrument,PowderData
from porousxrd.diffraction import calculate_pattern
from porousxrd.refinement import Refiner,bernstein_background
from porousxrd.extraction import extract_intensities


def silicon():
    return Crystal(Cell(5.431,5.431,5.431),[Atom('Si',[.125,.125,.125],u_iso=.005)],'F d -3 m:2','synthetic silicon')


def test_recover_cubic_cell_zero_width_and_background():
    c=silicon(); inst=Instrument(w=.0196,eta=.35,zero=.035)
    x=np.linspace(15,90,2400)
    y=calculate_pattern(c,x,inst,scale=.02)+bernstein_background(x,2)@np.array([30,42,25])
    data=PowderData(x,y,np.sqrt(np.maximum(y,1)))
    start=deepcopy(c); start.cell=Cell(5.438,5.438,5.438)
    result=Refiner(data,start,Instrument(w=.0225,eta=.5),background_degree=2).fit(max_nfev=100)
    assert result.success
    assert abs(result.crystal.cell.a-5.431)<1e-5
    assert abs(result.instrument.zero-.035)<1e-4
    assert abs(result.instrument.w-.0196)<1e-5
    assert result.metrics['r_wp']<1e-4


def test_special_position_has_no_invalid_xyz_parameters():
    c=silicon(); x=np.linspace(15,70,500); inst=Instrument()
    y=calculate_pattern(c,x,inst)*.01+10
    r=Refiner(PowderData(x,y),c,inst)
    pars=r._parameters(('atoms',))
    assert len(pars)==0


def test_p1_origin_and_occupancy_gauges():
    c=Crystal(Cell(7,8,9),[Atom('Zn',[0,0,0]),Atom('O',[.2,.3,.4])])
    x=np.linspace(5,40,300); inst=Instrument()
    data=PowderData(x,calculate_pattern(c,x,inst)*.001+5)
    pars=Refiner(data,c,inst)._parameters(('atoms','occupancy'))
    assert len(pars)==4
    assert all('atom0' not in p.name for p in pars)


def test_two_phase_scale_recovery():
    a=silicon(); b=Crystal(Cell(4.08,4.08,4.08),[Atom('Au',[0,0,0],u_iso=.006)],'F m -3 m','gold')
    x=np.linspace(20,90,1800); inst=Instrument()
    y=.014*calculate_pattern(a,x,inst)+.0008*calculate_pattern(b,x,inst)+15
    result=Refiner(PowderData(x,y),[a,b],inst,background_degree=0).fit(parameters=())
    assert np.allclose(result.coefficients,[.014,.0008,15],rtol=1e-8)


def test_fixed_cell_extraction_and_overlap_disclosure():
    c=silicon(); inst=Instrument(); x=np.linspace(15,80,1600)
    y=calculate_pattern(c,x,inst,scale=.01)+20
    result=extract_intensities(PowderData(x,y),c.cell,c.spacegroup,inst,background_degree=0)
    assert result.metrics['r_wp']<1e-5
    assert result.diagnostics['cell_refined'] is False


def test_poisson_fit_rejects_negative_preprocessed_counts():
    c=silicon(); x=np.linspace(20,50,100)
    r=Refiner(PowderData(x,np.full(len(x),-2.),np.ones(len(x))),c)
    with pytest.raises(ValueError,match='nonnegative'):
        r.fit(parameters=(),likelihood='poisson')
