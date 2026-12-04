"""Profile intensity extraction with explicit powder-overlap ambiguity."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import nnls
from porousxrd.diffraction import supported_reflections, profile_matrix, peak_widths
from porousxrd.linalg import project_nonnegative
from porousxrd.refinement import bernstein_background


@dataclass
class ExtractionResult:
    reflections: object
    groups: list
    group_intensities: np.ndarray
    background_coefficients: np.ndarray
    calculated: np.ndarray
    metrics: dict
    diagnostics: dict


def extract_intensities(data,cell,spacegroup,instrument,background_degree=3,
                        method="pawley",maxiter=500,overlap_tolerance=1e-7):
    """Fixed-cell nonnegative whole-profile intensity fit.

    'pawley' is a nonnegative constrained Pawley-type fixed-cell least-squares
    subproblem. 'multiplicative' is Poisson EM profile decomposition, not claimed
    to exactly reproduce GSAS-II's Le Bail update. Equal-d inequivalent hkl are
    grouped; their individual intensities are not manufactured.
    """
    if method not in ("pawley","multiplicative"):
        raise ValueError("method must be pawley or multiplicative")
    if maxiter < 1 or maxiter > 100000: raise ValueError("invalid extraction budget")
    margin=50*np.max(peak_widths(np.array([data.two_theta[0],data.two_theta[-1]]),instrument))+abs(instrument.zero)
    if not np.isfinite(overlap_tolerance) or overlap_tolerance <= 0:
        raise ValueError("overlap_tolerance must be finite and positive")
    refs=supported_reflections(cell,spacegroup,instrument.wavelength,data.two_theta,instrument,
                               max_reflections=200000)
    if len(refs)>5000:
        raise ValueError("more than 5000 intersecting reflections; narrow range or use GSAS-II")
    groups=[]
    for i,t in enumerate(refs.two_theta):
        if groups and abs(t-refs.two_theta[groups[-1][0]])<overlap_tolerance:
            groups[-1].append(i)
        else: groups.append([i])
    centers=np.array([refs.two_theta[g[0]] for g in groups])
    profile=profile_matrix(data.two_theta,centers+instrument.zero,peak_widths(centers,instrument),instrument.eta)
    if profile.shape[0]*profile.shape[1]>20_000_000:
        raise ValueError("dense extraction problem exceeds 20 million coefficients; narrow range or use GSAS-II")
    bg=bernstein_background(data.two_theta,background_degree)
    a=np.column_stack([profile.toarray(),bg]); y=data.intensity
    if method=="pawley":
        fit=project_nonnegative(a,y,data.sigma); coefficients=fit.coefficients
        rank=fit.rank; condition=fit.condition; iterations=1; success=True
    else:
        if np.any(y<0): raise ValueError("Poisson decomposition requires nonnegative raw counts")
        norm=a.sum(axis=0)
        good=norm>0
        coefficients=np.divide(np.full(a.shape[1],max(y.sum(),1)/max(np.sum(good),1)),
                               norm,out=np.zeros(a.shape[1]),where=good)
        norm=np.where(good,norm,1.0)
        previous=np.inf; success=False
        for iterations in range(1,maxiter+1):
            mu=np.maximum(a@coefficients,1e-12)
            coefficients*=np.maximum(a.T@(y/mu),0)/norm
            mu=np.maximum(a@coefficients,1e-12)
            obj=float(np.sum(mu-y*np.log(mu)))
            if np.isfinite(previous) and abs(previous-obj)<1e-9*(1+abs(obj)):
                success=True; break
            previous=obj
        rank=None; condition=None
    calc=a@coefficients
    chi2=float(np.sum(((calc-y)/data.sigma)**2))
    # Report the identifiability of nearby columns, not just equal-d collisions.
    aw=a[:,:len(groups)]/data.sigma[:,None]
    norm=np.linalg.norm(aw,axis=0); good=norm>1e-12
    near=[]
    # A peak need only be compared to its nearest 8 neighbors in 2theta.
    for i in range(len(groups)):
        for j in range(i+1,min(len(groups),i+9)):
            if good[i] and good[j]:
                corr=float(np.dot(aw[:,i],aw[:,j])/(norm[i]*norm[j]))
                if corr>.98: near.append({"groups":[i,j],"weighted_profile_correlation":corr})
    return ExtractionResult(refs,groups,coefficients[:len(groups)],coefficients[len(groups):],calc,
        {"chi_squared":chi2,"r_wp":np.sqrt(chi2/max(float(np.sum((y/data.sigma)**2)),1e-300)),
         "method":method,"iterations":iterations,"success":success},
        {"rank":rank,"condition_number":condition,"exact_overlap_groups":[i for i,g in enumerate(groups) if len(g)>1],
         "near_collinear_groups":near,"amplitude_warning":"Group integrated intensity is not a uniquely measured |F_hkl|² when reflections overlap.",
         "cell_refined":False,"background_basis":"nonnegative Bernstein",
         "reflection_angular_domain_deg":[0.0,179.999],"profile_cutoff_fwhm":50.0,
         "reflection_support":"all intersecting supports within declared domain; count-capped"})
