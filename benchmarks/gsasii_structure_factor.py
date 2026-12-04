#!/usr/bin/env python3
"""Compare the native F(h) against the actual audited GSAS-II StructureFactor2.

Neutral elastic factors, isotropic ADPs and physical site multiplicities are
matched explicitly. No profile/Lorentz-polarization or refinement is compared.
The mixed-element test structures are numerical fixtures, not known MOFs/COFs.
"""
from pathlib import Path
import argparse, json, os, platform, sys, time
from statistics import median
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=5)
    args=parser.parse_args()
    sys.path.insert(0,str(args.source.resolve()))
    from GSASII import GSASIIscriptable as G2sc, GSASIIspc, GSASIIstrMath, GSASIIElem
    from porousxrd.crystal import Cell,Atom,Crystal
    from porousxrd.io import read_cif,write_cif
    from porousxrd.diffraction import generate_reflections,structure_factors,clear_forward_caches
    from porousxrd.compatibility import PINNED_GSASII_COMMIT
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    package=Path(__file__).resolve().parents[1]
    si=read_cif(package/'examples/gsasii_fixture/silicon_truth.cif')
    rng=np.random.default_rng(83642)
    elements=['Zn','C','O','N','H','S','Fe','B']*8
    random_fixture=Crystal(Cell(19.5,21.2,24.3,86,93,107),[
        Atom(e,rng.uniform(0,1,3),occupancy=.7+.3*rng.random(),u_iso=.005+.015*rng.random(),label=f'{e}{i}')
        for i,e in enumerate(elements)],spacegroup='P 1',name='synthetic scattering fixture P1')
    mono=Crystal(Cell(14.1,16.3,19.7,90,104,90),[
        Atom('Zn',[.12,.23,.34],.85,.009,'Zn1'),Atom('C',[.31,.43,.22],1,.018,'C1'),
        Atom('N',[.17,.38,.29],.9,.016,'N1'),Atom('O',[.26,.14,.40],1,.022,'O1')],
        spacegroup='P 1 21/c 1',name='synthetic scattering fixture P21c')
    fixtures=[('silicon',si,'F d -3 m',90),('P1_mixed_64',random_fixture,'P 1',65),
              ('P21c_mixed_4_asu',mono,'P 21/c',65)]
    results=[]
    for name,crystal,g2group,tmax in fixtures:
        write_cif(crystal,out/f'{name}.cif')
        reflections=generate_reflections(crystal.cell,crystal.spacegroup,1.5406,5,tmax)
        err,sg=GSASIIspc.SpcGroup(g2group)
        if err: raise ValueError(f'Upstream space group failed for {g2group}')
        ff=GSASIIElem.GetFFtable(sorted(set(a.element for a in crystal.atoms)))
        for row in ff.values(): row.update({':0:FP':0.,':0:FPP':0.})
        controls={'FFtables':ff,'EFtables':{},'BLtables':{},'ORBtables':{},
                  ':0:histType':'PXC','Natoms':{'0::':len(crystal.atoms)}}
        params={'0:0:BabA':0.,'0:0:BabU':0.}
        for i,a in enumerate(crystal.atoms):
            mult=GSASIIspc.SytSym(a.frac,sg)[1]
            values={'Atype:':a.element,'Amul:':float(mult),'Afrac:':a.occupancy,'AI/A:':'I',
                    'Ax:':a.frac[0],'Ay:':a.frac[1],'Az:':a.frac[2],'AUiso:':a.u_iso}
            params.update({f'0::{key}{i}':val for key,val in values.items()})
        refl=np.zeros((len(reflections),15)); refl[:,:3]=reflections.hkl; refl[:,4]=reflections.d
        refdict={'RefList':refl,'FF':{}}
        def official():
            GSASIIstrMath.StructureFactor2(refdict,crystal.cell.reciprocal_metric,
                                         ':0:','0::',sg,controls,params)
            return refdict['RefList'][:,9].copy()
        def native(): return np.abs(structure_factors(crystal,reflections.hkl))**2
        clear_forward_caches()
        start=time.perf_counter(); a=native(); cold_native=time.perf_counter()-start
        start=time.perf_counter(); b=official(); cold_gsas=time.perf_counter()-start
        nt=[];gt=[]
        for _ in range(args.repeats):
            start=time.perf_counter(); native(); nt.append(time.perf_counter()-start)
            start=time.perf_counter(); official(); gt.append(time.perf_counter()-start)
        scale=max(float(np.max(np.abs(b))),1.)
        absolute=float(np.max(np.abs(a-b))); relative=absolute/scale
        strong=b>scale*1e-8
        max_pointwise=float(np.max(np.abs(a[strong]-b[strong])/b[strong])) if np.any(strong) else 0.
        np.savetxt(out/f'{name}_F2.csv',np.column_stack([reflections.hkl,a,b,a-b]),delimiter=',',
                   header='h,k,l,native_F2,gsasii_neutral_F2,difference',comments='')
        result={'fixture':name,'spacegroup_native':crystal.spacegroup,'spacegroup_gsasii':g2group,
                'asu_atoms':len(crystal.atoms),'expanded_atoms':len(crystal.expanded_atoms()),
                'reflections':len(reflections),'max_absolute_F2_difference':absolute,
                'max_absolute_difference_over_max_reference':relative,
                'max_pointwise_relative_strong_F2':max_pointwise,
                'pass_normalized_error_below_1e-6':relative<1e-6,
                'native_cold_seconds':cold_native,'gsasii_cold_seconds':cold_gsas,
                'native_median_seconds':median(nt),'gsasii_median_seconds':median(gt),
                'native_repeats_seconds':nt,'gsasii_repeats_seconds':gt,
                'gsasii_over_native_operator_time':median(gt)/median(nt)}
        results.append(result)
        if not result['pass_normalized_error_below_1e-6']:
            raise AssertionError(f'Neutral structure factor mismatch: {result}')
    report={'kind':'independent_neutral_structure_factor_crosscheck',
            'upstream_commit':PINNED_GSASII_COMMIT,
            'upstream_function':'GSASII.GSASIIstrMath.StructureFactor2',
            'matched_model':'neutral f0, fprime=fdoubleprime=0, isotropic Uiso, identical cells and chemical occupancies',
            'excluded':'Peak profiles, LP, instrument corrections, objectives, derivatives and full refinements are not timed.',
            'fixture_origin':'silicon reference plus deterministic numerical mixed-element fixtures; not experimental MOF/COF structures',
            'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,
            'cpu_count':os.cpu_count(),'repeats':args.repeats,'results':results,
            'thread_environment':{k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']},
            'numpy_build':np.show_config(mode='dicts'),
            'cache_policy':'Native cold clears bounded forward caches; warm reuses atomic coefficients and symmetry-expanded sites but recomputes all F(h). GSAS-II uses preconstructed input tables but StructureFactor2 recomputes the operation and its reflection factors each call.',
            'timing_protocol':'Five sequential paired repetitions, native first, same process/machine; shared CPU environment, no affinity isolation. Operator times include Python call overhead; not a full Rietveld or whole-program comparison.'}
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
