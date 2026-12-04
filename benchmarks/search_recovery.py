#!/usr/bin/env python3
"""Reproducible synthetic inverse-problem benchmarks, with failure preserved.

Run from repository root: python benchmarks/search_recovery.py
No published/experimental MOF/COF structure solution is represented by these cases.
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
from time import perf_counter
import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from porousxrd.crystal import Cell,Atom,Instrument,PowderData
from porousxrd.diffraction import calculate_pattern
from porousxrd.io import write_cif,write_pattern
from porousxrd.search import RigidFragment,FragmentModel,solve_structure,PowderObjective
from porousxrd.restraints import GeometryRestraints,minimum_image_displacement
from porousxrd.phase_retrieval import charge_flip,density_peaks


def equivalent_structure_rmsd(reference,candidate):
    """Element-matched minimum RMSD over origin shifts anchored on Zn and inversion.

    This accounts for the exact P1 origin/inversion ambiguity and atom relabeling.
    It is not a general space-group or lattice-reduction matcher.
    """
    fixed_ref=[i for i,a in enumerate(reference.atoms) if a.element=='Zn']
    fixed_calc=[i for i,a in enumerate(candidate.atoms) if a.element=='Zn']
    r=np.asarray([a.frac for a in reference.atoms]);c=np.asarray([a.frac for a in candidate.atoms])
    elements=sorted(set(a.element for a in reference.atoms));best=np.inf
    for sign in [1.,-1.]:
        for ir in fixed_ref:
            for ic in fixed_calc:
                translation=r[ir]-sign*c[ic];shifted=sign*c+translation;ss=0.
                for element in elements:
                    ri=[i for i,a in enumerate(reference.atoms) if a.element==element]
                    ci=[i for i,a in enumerate(candidate.atoms) if a.element==element]
                    if len(ri)!=len(ci):return np.inf
                    displacements=minimum_image_displacement(shifted[ci][None,:,:]-r[ri][:,None,:],reference.cell)
                    squared=np.sum(displacements**2,axis=-1)
                    a,b=linear_sum_assignment(squared);ss+=float(squared[a,b].sum())
                best=min(best,np.sqrt(ss/len(reference.atoms)))
    return float(best)


def serializable_candidate(candidate):
    result=candidate.to_dict()
    result['metadata'].pop('calculated',None)
    return result


def two_site(output):
    case_dir=output/'two_site';case_dir.mkdir(parents=True,exist_ok=True)
    cell=Cell(7.1,8.3,9.7,82.,93.,105.)
    model=FragmentModel(cell,[RigidFragment(['O'],[[0,0,0]],orientable=False)],
                        fixed_atoms=[Atom('Zn',[0,0,0])])
    truth=np.asarray([.17,.28,.34]);truth_crystal=model.decode(truth)
    instrument=Instrument(w=.0225,eta=.35);x=np.linspace(5.,42.,900)
    mapped=2*(x-x[0])/(x[-1]-x[0])-1
    y=.012*calculate_pattern(truth_crystal,x,instrument)+12+3*mapped
    data=PowderData(x,y,np.ones(len(x)),{'synthetic':True,'noise':'none'})
    write_cif(truth_crystal,case_dir/'truth.cif');write_pattern(case_dir/'observed.xy',data)
    results=[]
    for seed in [2,7,17]:
        start=perf_counter()
        candidates=solve_structure(data,model,instrument,background_degree=1,seed=seed,
                                   n_initial=128,maxiter=100,keep=4,max_evaluations=10000)
        wall=perf_counter()-start;best=candidates[0]
        rmsd=equivalent_structure_rmsd(truth_crystal,best.metadata['crystal'])
        write_cif(best.metadata['crystal'],case_dir/f'recovered_seed_{seed}.cif')
        write_pattern(case_dir/f'fit_seed_{seed}.xy',data,np.asarray(best.metadata['calculated']))
        results.append({'seed':seed,'wall_seconds':wall,'rmsd_angstrom_origin_inversion_matched':rmsd,
                        'success':bool(rmsd<1e-5),'best':serializable_candidate(best),
                        'retained_candidates':[serializable_candidate(c) for c in candidates]})
        print(json.dumps({'case':'two_site','seed':seed,'rwp':best.metadata['rwp'],
                          'rmsd_angstrom':rmsd,'wall_seconds':wall}),flush=True)
    return {'fixture':'synthetic Zn+O P1, known cell and fixed Zn, blind O translation',
            'experimental_data':False,'noise':'none','truth_parameters':truth.tolist(),
            'n_points':len(x),'seeds':results,'limitations':'Two atomic sites; not an MOF/COF, no indexing or connectivity inference.'}


def rigid_linker(output,max_evaluations):
    case_dir=output/'rigid_linker';case_dir.mkdir(parents=True,exist_ok=True)
    angles=np.arange(6)*np.pi/3
    ring=np.column_stack([1.4*np.cos(angles),1.4*np.sin(angles),np.zeros(6)])
    # A para-dicarboxyl aromatic surrogate; no claim of a known framework topology.
    coordinates=np.vstack([ring,[[2.85,0,0],[-2.85,0,0]],
                            [[3.42,1.08,0],[3.42,-1.08,0],[-3.42,1.08,0],[-3.42,-1.08,0]]])
    fragment=RigidFragment(['C']*8+['O']*4,coordinates,name='aromatic_dicarboxyl_surrogate',u_iso=.03)
    model=FragmentModel(Cell(11.1,12.4,14.2,88.,94.,106.),[fragment],
                        fixed_atoms=[Atom('Zn',[.08,.12,.18]),Atom('Zn',[.78,.72,.64])])
    truth=np.asarray([.42,.38,.49,.38,-.57,.81]);truth_crystal=model.decode(truth)
    instrument=Instrument(w=.0256,eta=.4)
    x=np.linspace(4.,45.,1200);mapped=2*(x-x[0])/(x[-1]-x[0])-1
    signal=calculate_pattern(truth_crystal,x,instrument);scale=3000./float(signal.max())
    expectation=scale*signal+50.+7.*mapped+3.*(2*mapped*mapped-1)
    data_seed=20261203;rng=np.random.default_rng(data_seed)
    observed=rng.poisson(expectation).astype(float)
    data=PowderData(x,observed,np.sqrt(expectation),{'synthetic':True,'noise':'Poisson',
                   'sigma_source':'known synthetic mean, sqrt(expectation)','seed':data_seed})
    restraints=GeometryRestraints(contact_minimum=.75,contact_sigma=.1)
    truth_diagnostics=PowderObjective(data,model,instrument,background_degree=2,restraints=restraints).evaluate(truth,details=True)
    write_cif(truth_crystal,case_dir/'truth.cif');write_pattern(case_dir/'observed.xy',data)
    np.savetxt(case_dir/'expectation.csv',np.column_stack([x,expectation]),delimiter=',',header='two_theta_deg,expected_counts',comments='')
    search_seed=23;start=perf_counter()
    candidates=solve_structure(data,model,instrument,background_degree=2,restraints=restraints,
                               coarse_bin=4,seed=search_seed,n_initial=256,maxiter=400,
                               keep=4,max_evaluations=max_evaluations)
    wall=perf_counter()-start
    if not candidates:
        return {'fixture':'synthetic rigid aromatic dicarboxyl surrogate + two fixed Zn sites',
                'success':False,'reason':'no finite candidate','wall_seconds':wall,'budget':max_evaluations}
    best=candidates[0]
    rmsd=equivalent_structure_rmsd(truth_crystal,best.metadata['crystal'])
    ratio=best.metadata['data_chi2']/truth_diagnostics['data_chi2']
    success=bool(rmsd<.10 and ratio<1.25)
    write_cif(best.metadata['crystal'],case_dir/'recovered.cif')
    write_pattern(case_dir/'fit.xy',data,np.asarray(best.metadata['calculated']))
    result={'fixture':'synthetic rigid aromatic dicarboxyl surrogate + two fixed Zn sites',
            'experimental_data':False,'topology_is_complete_mof':False,'atom_count':14,
            'movable_fragment_atoms':12,'nonlinear_pose_dof':6,'truth_parameters':truth.tolist(),
            'initialization_used_truth':False,'noise':'Poisson','data_seed':data_seed,
            'search_seed':search_seed,'n_points':len(x),'optimizer_max_full_evaluations':max_evaluations,
            'wall_seconds':wall,'truth_data_chi2':truth_diagnostics['data_chi2'],
            'best_to_truth_chi2_ratio':ratio,'rmsd_angstrom_origin_inversion_and_element_matched':rmsd,
            'success_criteria':{'maximum_rmsd_angstrom':.10,'maximum_chi2_ratio':1.25},
            'success':success,'best':serializable_candidate(best),
            'retained_candidates':[serializable_candidate(c) for c in candidates],
            'limitations':'Single synthetic P1 rigid linker; cell, fragment connectivity and metal sites are known. No unknown topology, defect, stacking or mixed-phase recovery.'}
    print(json.dumps({'case':'rigid_linker','success':success,'rwp':best.metadata['rwp'],
                      'rmsd_angstrom':rmsd,'chi2_ratio':ratio,'wall_seconds':wall}),flush=True)
    return result


def phase_retrieval(output):
    case_dir=output/'charge_flip';case_dir.mkdir(parents=True,exist_ok=True)
    shape=(9,9,9);truth=np.zeros(shape);truth[1,2,3]=6.;truth[5,6,2]=4.;truth[3,1,7]=2.
    frequencies=[np.rint(np.fft.fftfreq(n)*n).astype(int) for n in shape]
    hkl=np.stack(np.meshgrid(*frequencies,indexing='ij'),axis=-1).reshape(-1,3)
    amplitudes=np.abs(np.fft.fftn(truth)).reshape(-1)
    start=perf_counter()
    results=charge_flip(hkl,amplitudes,grid_shape=shape,n_iterations=300,n_starts=2,
                        seed=7,delta_sigma=.5,cleanup_cycles=100)
    wall=perf_counter()-start;best=results[0]
    correlation=[]
    for candidate in [best.density,best.density[np.ix_(*[(-np.arange(n))%n for n in shape])]]:
        cross=np.fft.ifftn(np.fft.fftn(truth)*np.conj(np.fft.fftn(candidate))).real
        correlation.append(float(np.max(cross)/np.sqrt(np.sum(truth**2)*np.sum(candidate**2))))
    np.save(case_dir/'truth_density.npy',truth);np.save(case_dir/'recovered_density.npy',best.density)
    np.savetxt(case_dir/'indexed_amplitudes.csv',np.column_stack([hkl,amplitudes]),delimiter=',',header='h,k,l,amplitude',comments='')
    np.savetxt(case_dir/'history.csv',best.history,delimiter=',',header='iteration,preprojection_amplitude_residual,threshold',comments='')
    peaks=density_peaks(best.density,number=3,minimum_separation_voxels=1)
    (case_dir/'peaks.json').write_text(json.dumps(peaks,indent=2))
    result={'fixture':'three ideal positive density voxels; complete scalar Fourier magnitudes and known F000',
            'experimental_data':False,'grid_shape':list(shape),'known_total_density':float(truth.sum()),
            'wall_seconds':wall,'best_origin_inversion_aligned_correlation':max(correlation),
            'success':bool(max(correlation)>.999999 and best.amplitude_residual<1e-7),
            'best':best.to_dict(),'all_run_residuals':[r.amplitude_residual for r in results],
            'limitations':'Complete noiseless Cartesian Fourier-grid data, not overlapping powder intensities; no atom typing or chemical topology.'}
    print(json.dumps({'case':'charge_flip','residual':best.amplitude_residual,
                      'aligned_correlation':max(correlation),'wall_seconds':wall}),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'benchmarks/results/search_recovery')
    parser.add_argument('--linker-evaluations',type=int,default=15000)
    parser.add_argument('--skip-linker',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    result={'schema':'porousxrd.synthetic_search_recovery.v1','created_at':datetime.now(timezone.utc).isoformat(),
            'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform()},
            'cases':{},'limitations':['All data in this benchmark are synthetic.','Timing is local wall time without a GSAS-II speed comparison.',
                                     'No experimental unknown MOF/COF structure was solved.','Fixed-cell fragment search and amplitude phase retrieval are separate tasks.']}
    result['cases']['two_site']=two_site(args.output)
    (args.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    if not args.skip_linker:
        result['cases']['rigid_linker']=rigid_linker(args.output,args.linker_evaluations)
        (args.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    result['cases']['charge_flip']=phase_retrieval(args.output)
    (args.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(f'RESULT={args.output / "result.json"}',flush=True)

if __name__=='__main__':
    main()
