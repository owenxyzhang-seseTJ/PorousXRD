"""Peak-position prescreening followed by comparable full-profile refinement."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from porousxrd.diffraction import generate_reflections
from porousxrd.indexing import extract_peaks
from porousxrd.refinement import Refiner


@dataclass
class ScreenedCandidate:
    name: str
    result: object
    bic: float
    delta_bic: float=0.
    prescreen_score: float=0.


def screen_candidates(data,crystals,instrument,*,keep=8,prescreen_keep=32,
                       parameters=("cell","zero","profile"),max_nfev=60,
                       required_elements=None,workers=1):
    """Heuristic successive screening; always re-score finalists on all data.

    Initial peak-only filtering can discard weak/overlapped true structures.
    The returned delta-BIC is a comparison for the stated measurement model,
    never a posterior probability or proof of structural uniqueness.
    """
    crystals=list(crystals)
    if not crystals or len(crystals)>10000: raise ValueError("candidate library must have 1..10000 crystals")
    if not 1<=workers<=32 or keep<1 or prescreen_keep<keep: raise ValueError("invalid screening budget")
    observed,_=extract_peaks(data,maximum=40)
    if len(observed)==0:
        raise ValueError("no resolved peaks for prescreening; supply stronger data or refine explicit candidates")
    stage=[]; rejected=[]
    scores = {}
    for i,c in enumerate(crystals):
        if required_elements and not set(required_elements).issubset({a.element for a in c.atoms}):
            rejected.append({"name":c.name,"reason":"composition_filter"}); continue
        # Peak positions are shared by structures in the same cell and setting.
        # NumPy scalar precision affects the angle-to-metric conversion.
        params = c.cell.parameters
        key = (c.spacegroup, params, tuple(map(type, params)))
        if key not in scores:
            refs = generate_reflections(c.cell, c.spacegroup, instrument.wavelength,
                                        max(.05, data.two_theta[0]-1), min(179., data.two_theta[-1]+1))
            if len(refs):
                positions = refs.two_theta + instrument.zero  # sorted by generate_reflections
                right = positions.searchsorted(observed)
                lo = positions.take(right-1, mode="clip")
                hi = positions.take(right, mode="clip")
                distances = np.minimum(np.abs(observed-lo), np.abs(observed-hi))
                scores[key] = float(np.minimum((distances/.15)**2, 25).mean())
            else:
                scores[key] = None
        if scores[key] is None:
            rejected.append({"name":c.name, "reason":"no_reflections"})
        else:
            stage.append((scores[key], i, c))
    stage.sort(key=lambda z:z[0]); shortlist=stage[:prescreen_keep]
    def refine(item):
        score,i,c=item
        try:
            r=Refiner(data,c,instrument).fit(parameters,max_nfev=max_nfev)
            n=len(data.two_theta); k=r.metrics["n_nonlinear"]+r.metrics["linear_rank"]
            bic=r.metrics["chi_squared"]+k*np.log(n)
            return ScreenedCandidate(c.name or f"candidate_{i}",r,float(bic),prescreen_score=score)
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            return {"name":c.name or f"candidate_{i}","reason":str(exc)}
    if workers==1: results=[refine(x) for x in shortlist]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool: results=list(pool.map(refine,shortlist))
    good=[]
    for r in results:
        if isinstance(r,dict): rejected.append(r)
        else: good.append(r)
    good.sort(key=lambda z:z.bic)
    if good:
        best=good[0].bic
        for r in good: r.delta_bic=r.bic-best
    return good[:keep],{"n_input":len(crystals),"n_full_fits":len(shortlist),"rejected":rejected,
                       "prescreen":"peak positions; heuristic, no guarantee of global recall",
                       "ranking":"BIC = chi_squared + k log(n), supplied sigma treated as known",
                       "ambiguous":sum(r.delta_bic<6 for r in good)>1}
