"""Symmetry-constrained, separable whole-pattern Rietveld refinement.

Native scope: monochromatic elastic X-rays, Bragg-Brentano LP, isotropic ADPs,
area-normalized pseudo-Voigt peaks. Broader physics goes to the GSAS-II backend.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from copy import deepcopy
from math import comb
from time import perf_counter
from typing import Callable
import numpy as np
import gemmi
from scipy.linalg import null_space
from scipy.optimize import least_squares, minimize
from porousxrd.crystal import Crystal, Cell, Instrument, PowderData
from porousxrd.diffraction import (calculate_pattern, generate_reflections,
    calculate_pattern_instrument_derivatives, supported_reflections, calculate_pattern_cell_scale_derivative, calculate_pattern_bundle)
from porousxrd.linalg import project_nonnegative, projected_jacobian, project_poisson


def bernstein_background(two_theta, degree):
    """Nonnegative partition-of-unity basis; no implicit baseline subtraction."""
    x = np.asarray(two_theta, float)
    if not isinstance(degree, int) or not 0 <= degree <= 16:
        raise ValueError("background degree must be integer 0..16")
    t = (x - x[0]) / (x[-1] - x[0])
    return np.column_stack([comb(degree, k)*t**k*(1-t)**(degree-k) for k in range(degree+1)])


@dataclass
class Parameter:
    name: str
    value: float
    lower: float
    upper: float
    apply: Callable = field(repr=False)


@dataclass
class RefinementResult:
    crystals: list
    instrument: Instrument
    calculated: np.ndarray
    residual: np.ndarray
    coefficients: np.ndarray
    parameter_names: list
    parameter_values: np.ndarray
    standard_errors: np.ndarray
    covariance: np.ndarray
    metrics: dict
    diagnostics: dict
    success: bool
    message: str
    elapsed_seconds: float
    history: list

    @property
    def crystal(self):
        return self.crystals[0]


def _cell_parameters(crystal, phase):
    c = crystal.cell
    sg = gemmi.SpaceGroup(crystal.spacegroup)
    system = sg.crystal_system_str().lower()
    if system == "cubic":
        groups = [("a", ("a", "b", "c"))]
    elif system in ("hexagonal", "tetragonal") or (system == "trigonal" and abs(c.gamma-120) < 1e-3):
        groups = [("a", ("a", "b")), ("c", ("c",))]
    elif system == "trigonal":
        groups = [("a", ("a", "b", "c")), ("alpha", ("alpha", "beta", "gamma"))]
    elif system == "orthorhombic":
        groups = [(k, (k,)) for k in ("a", "b", "c")]
    elif system == "monoclinic":
        # Determine the continuous metric subspace from the actual setting,
        # including cells with an accidental right monoclinic angle.
        allowed = []
        for k in ("alpha", "beta", "gamma"):
            cv = {n: getattr(c,n) for n in ("a","b","c","alpha","beta","gamma")}
            cv[k] += .02
            trial = Cell(**cv)
            ok = True
            for op in sg.operations():
                r = np.asarray(op.rot, float) / op.DEN
                if not np.allclose(r.T @ trial.metric @ r, trial.metric, atol=1e-5):
                    ok = False
                    break
            if ok:
                allowed.append(k)
        if len(allowed) != 1:
            raise ValueError("cannot identify monoclinic unique-axis setting")
        groups = [(k,(k,)) for k in ("a","b","c",allowed[0])]
    else:
        groups = [(k,(k,)) for k in ("a","b","c","alpha","beta","gamma")]
    pars = []
    for key, linked in groups:
        val = getattr(c, key)
        lo, hi = (.88*val, 1.12*val) if key in ("a","b","c") else (max(10.,val-8),min(170.,val+8))
        def apply(crystals, instrument, value, linked=linked, phase=phase):
            old = crystals[phase].cell
            values = {n: getattr(old,n) for n in ("a","b","c","alpha","beta","gamma")}
            values.update({n: value for n in linked})
            crystals[phase].cell = Cell(**values)
        pars.append(Parameter(f"phase{phase}.{key}",val,lo,hi,apply))
    return pars


def _site_basis(crystal, atom):
    rows = []
    for op in gemmi.SpaceGroup(crystal.spacegroup).operations():
        moved = np.array(op.apply_to_xyz(atom.frac.tolist()))
        delta = moved-atom.frac
        if np.linalg.norm(delta-np.rint(delta)) < 1e-7:
            rows.append(np.asarray(op.rot,float)/op.DEN-np.eye(3))
    return null_space(np.vstack(rows), rcond=1e-8) if rows else np.eye(3)


def _origin_basis(crystal):
    """Continuous origin-shift freedom of this exact space-group setting."""
    rows=[np.asarray(op.rot,float)/op.DEN-np.eye(3)
          for op in gemmi.SpaceGroup(crystal.spacegroup).operations().sym_ops]
    return null_space(np.vstack(rows),rcond=1e-10)


class Refiner:
    """Variable projection of phase scales and nonnegative background.

    Parameters groups: cell, zero, profile (W and eta), atoms, u_iso,
    occupancy. Explicit instrument_u/v/w/eta also supported. The first atom's
    position is constrained only along continuous origin-gauge directions,
    including polar groups; special-position freedoms use stabilizer null spaces.
    """
    def __init__(self, data, crystal, instrument=None, background_degree=3, reflections=None):
        self.data = data
        self.crystals = deepcopy(list(crystal) if isinstance(crystal,(list,tuple)) else [crystal])
        self.instrument = deepcopy(instrument or Instrument())
        self.background_degree = background_degree
        self.background = bernstein_background(data.two_theta,background_degree)
        if reflections is None:
            # A fixed superset keeps changing cell parameters from changing
            # the model dimension; 12% length bounds fit within this margin.
            maxangle = min(179., float(data.two_theta[-1])*1.30+4.)
            self.reflections = [generate_reflections(c.cell,c.spacegroup,self.instrument.wavelength,
                                0.05,maxangle) for c in self.crystals]
        else:
            self.reflections = list(reflections) if isinstance(reflections,(list,tuple)) else [reflections]
            if len(self.reflections) != len(self.crystals):
                raise ValueError("one reflection list is required per phase")
        self._cache = {}
        self.forward_calls = 0
        self.inner_calls = 0
        self.analytic_cell_scale = True
        self.cell_scale_derivative_passes = 0
        self.instrument_derivative_passes = 0
        self.fused_evaluation = False
        self._bundle_cache = {}
        self.fused_bundle_passes = 0
        self.history = []

    def _parameters(self, groups):
        pars=[]
        known={"cell","cell_scale","zero","profile","atoms","u_iso","occupancy",
               "instrument_u","instrument_v","instrument_w","instrument_eta"}
        if set(groups)-known:
            raise ValueError(f"unknown refinement groups: {set(groups)-known}")
        if "cell" in groups and "cell_scale" in groups:
            raise ValueError("cell and cell_scale parameterizations cannot be combined")
        if "cell_scale" in groups:
            for i,c in enumerate(self.crystals):
                base=c.cell.parameters
                def apply(crystals,instrument,value,i=i,base=base):
                    crystals[i].cell=Cell(*(np.asarray(base[:3])*value),*base[3:])
                pars.append(Parameter(f"phase{i}.cell_scale",1.,.88,1.12,apply))
        if "cell" in groups:
            for i,c in enumerate(self.crystals):
                pars.extend(_cell_parameters(c,i))
        instrument_names=[]
        if "zero" in groups: instrument_names.append("zero")
        if "profile" in groups: instrument_names.extend(["w","eta"])
        instrument_names.extend(g.split("_")[1] for g in groups if g.startswith("instrument_"))
        for key in dict.fromkeys(instrument_names):
            val=getattr(self.instrument,key)
            lo,hi={"zero":(-.5,.5),"w":(1e-5,.5),"u":(0.,1.),"v":(0.,1.),"eta":(0.,1.)}[key]
            if not lo<=val<=hi:
                raise ValueError(f"initial {key} outside native refinement bounds; hold it fixed or use GSAS-II")
            def apply(crystals,instrument,value,key=key): setattr(instrument,key,float(value))
            pars.append(Parameter(key,val,lo,hi,apply))
        for i,c in enumerate(self.crystals):
            if "atoms" in groups:
                for j,a in enumerate(c.atoms):
                    basis=_site_basis(c,a)
                    if j==0:
                        origin=_origin_basis(c)
                        if origin.shape[1]:
                            basis=basis@null_space(origin.T@basis,rcond=1e-10)
                    for k in range(basis.shape[1]):
                        direction=basis[:,k].copy()
                        def apply(crystals,instrument,value,i=i,j=j,direction=direction):
                            crystals[i].atoms[j].frac=np.asarray(crystals[i].atoms[j].frac)+direction*value
                        pars.append(Parameter(f"phase{i}.atom{j}.d{k}",0.,-.15,.15,apply))
            for group,attr,lo,hi in [("u_iso","u_iso",0.,.25),("occupancy","occupancy",.01,1.)]:
                if group not in groups: continue
                for j,a in enumerate(c.atoms):
                    def apply(crystals,instrument,value,i=i,j=j,attr=attr):
                        setattr(crystals[i].atoms[j],attr,float(value))
                    val=getattr(a,attr)
                    if not lo<=val<=hi: raise ValueError(f"initial {attr} out of bounds")
                    pars.append(Parameter(f"phase{i}.atom{j}.{attr}",val,lo,hi,apply))
        if "occupancy" in groups:
            # All occupancies times global phase scale has a continuous gauge.
            for i in range(len(self.crystals)):
                name=f"phase{i}.atom0.occupancy"
                pars=[p for p in pars if p.name!=name]
        return pars

    def _decode(self,x):
        crystals,inst=deepcopy(self.crystals),deepcopy(self.instrument)
        for p,v in zip(self.parameters,x): p.apply(crystals,inst,v)
        return crystals,inst

    def _design(self,x):
        key=tuple(np.asarray(x,float))
        if key in self._cache: return self._cache[key]
        crystals,inst=self._decode(x)
        if self.fused_evaluation:
            values={p.name:float(v) for p,v in zip(self.parameters,x)}
            bundles=[calculate_pattern_bundle(c,self.data.two_theta,inst,reflections=r,
                         current_scale=values.get(f'phase{i}.cell_scale',1.))
                     for i,(c,r) in enumerate(zip(crystals,self.reflections))]
            cols=[b['pattern'] for b in bundles]
            if len(self._bundle_cache)>=16:self._bundle_cache.pop(next(iter(self._bundle_cache)))
            self._bundle_cache[key]=bundles
            self.fused_bundle_passes+=len(crystals)
        else:
            cols=[calculate_pattern(c,self.data.two_theta,inst,reflections=r) for c,r in zip(crystals,self.reflections)]
        a=np.column_stack(cols+[self.background])
        if not np.all(np.isfinite(a)) or np.any(a < -1e-10):
            raise ValueError("invalid forward intensity or background")
        self.forward_calls+=1
        if len(self._cache)>96: self._cache.pop(next(iter(self._cache)))
        self._cache[key]=a
        return a

    def _derivatives(self,x):
        analytic=None
        bundles=None
        if self.fused_evaluation:
            key=tuple(np.asarray(x,float))
            if key not in self._bundle_cache:
                self._cache.pop(key,None)
                self._design(x)
            bundles=self._bundle_cache[key]
        for j,p in enumerate(self.parameters):
            if bundles is not None and p.name.endswith('.cell_scale'):
                phase=int(p.name.split('.')[0][5:])
                da=np.zeros((len(self.data.two_theta),len(bundles)+self.background.shape[1]))
                da[:,phase]=bundles[phase]['derivatives']['cell_scale']
                yield da
                continue
            if bundles is not None and p.name in ('zero','u','v','w','eta'):
                yield np.column_stack([b['derivatives'][p.name] for b in bundles]+[np.zeros_like(self.background)])
                continue
            if p.name.endswith('.cell_scale') and self.analytic_cell_scale:
                phase=int(p.name.split('.')[0][5:])
                crystals,inst=self._decode(x)
                derivative=np.zeros((len(self.data.two_theta),len(crystals)+self.background.shape[1]))
                derivative[:,phase]=calculate_pattern_cell_scale_derivative(
                    crystals[phase],self.data.two_theta,inst,reflections=self.reflections[phase],current_scale=x[j])
                self.cell_scale_derivative_passes+=1
                yield derivative
                continue
            if p.name in ("zero","u","v","w","eta"):
                if analytic is None:
                    crystals,inst=self._decode(x)
                    analytic=[calculate_pattern_instrument_derivatives(c,self.data.two_theta,inst,reflections=r)
                              for c,r in zip(crystals,self.reflections)]
                    self.instrument_derivative_passes+=len(crystals)
                yield np.column_stack([d[p.name] for d in analytic]+[np.zeros_like(self.background)])
                continue
            step=2e-5*max(abs(x[j]),1e-2)
            # Cell parameters need relative steps much smaller than peak widths.
            if p.name.startswith("phase") and ".atom" not in p.name:
                step=2e-6*max(abs(x[j]),1.)
            low=max(p.lower,x[j]-step); high=min(p.upper,x[j]+step)
            if high==low: raise ValueError("zero finite-difference interval")
            xp=np.array(x,copy=True); xm=np.array(x,copy=True)
            xp[j]=high; xm[j]=low
            yield (self._design(xp)-self._design(xm))/(high-low)

    def _reflection_envelope(self,x,projection):
        """Audit all peak supports in the finite native physical Bragg domain."""
        crystals,inst=self._decode(x)
        old=self._design(x)
        expanded=[]; columns=[]
        for c in crystals:
            r=supported_reflections(c.cell,c.spacegroup,inst.wavelength,self.data.two_theta,inst)
            expanded.append(r)
            columns.append(calculate_pattern(c,self.data.two_theta,inst,reflections=r))
        design=np.column_stack(columns+[self.background])
        delta=(design-old)@projection.coefficients/self.data.sigma
        denominator=max(float(np.sum((self.data.intensity/self.data.sigma)**2)),1e-300)
        relative=float(np.sqrt(np.dot(delta,delta)/denominator))
        info={"status":"verified_within_declared_domain", "angular_domain_deg":[0.,179.999],
              "profile_cutoff_fwhm":50., "weighted_rwp_change":relative,
              "previous_hkl_counts":[len(r) for r in self.reflections],
              "intersecting_hkl_counts":[len(r) for r in expanded],
              "enumeration_cap_per_phase":200000}
        return info,expanded,design

    def fit(self, parameters=("cell","zero","profile"), max_nfev=120,
            loss="linear", likelihood="gaussian", jacobian="projected",
            robust_iterations=4, absolute_sigma=False, validate_reflections=True,
            reflection_tolerance=1e-4, max_reflection_expansions=2, fused_evaluation=True):
        if likelihood not in ("gaussian","poisson"):
            raise ValueError("likelihood must be gaussian or poisson")
        if loss not in ("linear","soft_l1"):
            raise ValueError("loss must be linear or soft_l1 (IRLS)")
        if jacobian not in ("projected","finite_difference"):
            raise ValueError("jacobian must be projected or finite_difference")
        if likelihood=="poisson" and loss!="linear":
            raise ValueError("robust Gaussian loss cannot be combined with Poisson likelihood")
        if int(max_nfev)!=max_nfev or not 1<=max_nfev<=10000:
            raise ValueError("invalid evaluation budget")
        if int(robust_iterations)!=robust_iterations or not 1<=robust_iterations<=20:
            raise ValueError("robust_iterations must be an integer in 1..20")
        if int(max_reflection_expansions)!=max_reflection_expansions or not 0<=max_reflection_expansions<=4:
            raise ValueError("max_reflection_expansions must be an integer in 0..4")
        if not np.isfinite(reflection_tolerance) or reflection_tolerance<=0:
            raise ValueError("reflection_tolerance must be finite and positive")
        self.parameters=self._parameters(tuple(parameters))
        self._cache.clear(); self.forward_calls=0; self.inner_calls=0; self.history=[]
        self.cell_scale_derivative_passes=0; self.instrument_derivative_passes=0
        self.fused_evaluation=bool(fused_evaluation and self.analytic_cell_scale and any(p.name.endswith('.cell_scale') for p in self.parameters))
        self._bundle_cache.clear();self.fused_bundle_passes=0
        x=np.array([p.value for p in self.parameters])
        bounds=(np.array([p.lower for p in self.parameters]),np.array([p.upper for p in self.parameters]))
        started=perf_counter(); sigma=np.array(self.data.sigma,copy=True)
        y=np.asarray(self.data.intensity); last={}
        def projection(z):
            key=(tuple(z),id(sigma),likelihood)
            if last.get("key")==key: return last["p"]
            a=self._design(z)
            p=project_nonnegative(a,y,sigma) if likelihood=="gaussian" else project_poisson(a,y)
            self.inner_calls+=1
            if likelihood=="poisson" and not p.success:
                raise RuntimeError("inner Poisson solve did not converge")
            last.update(key=key,p=p)
            self.history.append({"evaluation":self.inner_calls,"objective":p.objective,"parameters":np.asarray(z).tolist()})
            return p
        def residual(z): return projection(z).residual
        def jac(z): return projected_jacobian(projection(z),self._derivatives(z))
        def poisson_information(p,z):
            a=p.design/p.sigma[:,None]
            active=a[:,p.active]
            if active.shape[1]:
                norms=np.linalg.norm(active,axis=0)
                q=np.linalg.svd(active/norms,full_matrices=False)[0][:,:p.rank]
            else: q=np.empty((len(y),0))
            j=np.column_stack([(da@p.coefficients)/p.sigma for da in self._derivatives(z)])
            return j-q@(q.T@j)
        def optimize_state(start):
            nonlocal sigma
            if len(start)==0:
                p=projection(start)
                return start,p,True,"linear coefficients optimized; no nonlinear parameters",np.empty((len(y),0)),1
            if likelihood=="poisson":
                def objective(z):
                    p=projection(z)
                    gradient=np.array([np.dot(1-y/p.fitted,da@p.coefficients) for da in self._derivatives(z)])
                    return p.objective/len(y),gradient/len(y)
                opt=minimize(objective,start,jac=True,method="L-BFGS-B",bounds=list(zip(*bounds)),
                             options={"maxiter":max_nfev,"maxfun":max_nfev*5,"ftol":1e-12,"gtol":1e-8,"maxls":30})
                z=opt.x;p=projection(z)
                return z,p,bool(opt.success),str(opt.message),poisson_information(p,z),opt.nfev
            z=start; total=0
            cycles=robust_iterations if loss=="soft_l1" else 1
            for cycle in range(cycles):
                last.clear()
                opt=least_squares(residual,z,jac=jac if jacobian=="projected" else "3-point",
                                  bounds=bounds,method="trf",x_scale="jac",max_nfev=max_nfev,
                                  ftol=1e-9,xtol=1e-9,gtol=1e-8)
                z=opt.x;total+=opt.nfev;p=projection(z)
                if loss=="soft_l1" and cycle+1<cycles:
                    raw=(p.fitted-y)/self.data.sigma
                    weights=1/np.sqrt(1+raw**2)
                    sigma=self.data.sigma/np.sqrt(np.maximum(weights,1e-4))
            return z,projection(z),bool(opt.success),str(opt.message),jac(z),total

        checks=[]; envelope_flags=[]; nfev=0; validation_calls=0
        for envelope_round in range(max_reflection_expansions+1):
            x,p,success,message,nj,stage_evals=optimize_state(x)
            nfev+=stage_evals
            if not validate_reflections:
                envelope_flags.append("reflection_envelope_validation_disabled")
                break
            try:
                check,expanded,expanded_design=self._reflection_envelope(x,p)
                validation_calls+=len(self.crystals)
            except (ValueError,MemoryError) as exc:
                checks.append({"status":"unverified","reason":str(exc),"angular_domain_deg":[0.,179.999]})
                envelope_flags.append("reflection_envelope_unverified")
                success=False;message="Native reflection-envelope validation failed: "+str(exc)
                break
            check["round"]=envelope_round
            check["tolerance_rwp"]=reflection_tolerance
            checks.append(check)
            self.reflections=expanded
            self._bundle_cache.clear()
            self._cache.clear();self._cache[tuple(np.asarray(x,float))]=expanded_design
            last.clear()
            p=projection(x)
            if len(x)==0:
                break  # The newly complete linear problem is already solved.
            if check["weighted_rwp_change"]>reflection_tolerance:
                if envelope_round<max_reflection_expansions:
                    continue
                envelope_flags.append("reflection_envelope_not_converged")
                success=False;message="Reflection support changed above tolerance after the expansion budget."
            nj=jac(x) if likelihood=="gaussian" else poisson_information(p,x)
            break

        # Expected local information profiles out active linear nuisances.
        # The exact reduced residual Jacobian remains the optimizer derivative;
        # its residual-dependent term is not additional Fisher information.
        if len(x):
            nj=poisson_information(p,x)
        residual_raw=(p.fitted-y)/self.data.sigma
        chi2=float(residual_raw@residual_raw)
        denominator=float(np.sum((y/self.data.sigma)**2))
        cov=np.empty((0,0));errors=np.array([]);rank=0;condition=1.;sv=np.array([])
        if len(x):
            _,sv,vt=np.linalg.svd(nj,full_matrices=False)
            threshold=sv[0]*max(nj.shape)*np.finfo(float).eps if len(sv) else 0
            use=sv>threshold;rank=int(sum(use))
            condition=float(sv[0]/sv[-1]) if rank==len(x) and sv[-1]>0 else float("inf")
            cov=(vt[use].T/(sv[use]**2))@vt[use]
            # I - V_identifiable V_identifiable^T includes omitted p-n nullspace
            # directions of a thin SVD, unlike inspecting only returned null rows.
            null_mask=np.maximum(0.,1-np.sum(vt[use]**2,axis=0))>1e-6
        dof=len(y)-p.rank-rank
        nominal_dof=len(y)-p.rank-len(x)
        if len(x):
            if likelihood=="gaussian" and dof>0 and not absolute_sigma:
                cov*=chi2/dof
            errors=np.sqrt(np.maximum(0,np.diag(cov)))
            errors[null_mask]=np.inf
        metrics={"r_wp":float(np.sqrt(chi2/denominator)) if denominator>0 else None,
                 "r_p":float(np.sum(np.abs(p.fitted-y))/max(np.sum(np.abs(y)),1e-30)),
                 "chi_squared":chi2,"reduced_chi_squared":chi2/dof if dof>0 else None,
                 "n_observations":len(y),"n_nonlinear":len(x),"linear_rank":p.rank,
                 "degrees_of_freedom":dof,"nominal_degrees_of_freedom":nominal_dof,
                 "objective":p.objective,"likelihood":likelihood}
        flags=list(envelope_flags)
        if rank<len(x):flags.append("rank_deficient_nonlinear_model")
        if condition>1e8:flags.append("ill_conditioned_nonlinear_model")
        if p.rank<int(np.sum(p.active)):flags.append("rank_deficient_linear_model")
        if loss!="linear":flags.append("robust_IRLS_covariance_is_local_approximation")
        near=[p0.name for p0,v in zip(self.parameters,x) if min(v-p0.lower,p0.upper-v)<1e-5*(p0.upper-p0.lower)]
        if near:flags.append("parameters_at_bound")
        if not success:flags.append("optimizer_not_converged")
        diag={"flags":flags,"singular_values":sv.tolist(),"nonlinear_rank":rank,
              "condition_number":condition,"linear_condition_number":p.condition,
              "parameters_at_bound":near,"forward_calls":self.forward_calls,
              "linear_solves":self.inner_calls,"optimizer_nfev":int(nfev),
              "jacobian":jacobian,"cell_scale_jacobian":"analytic" if self.analytic_cell_scale else "central difference",
              "cell_scale_derivative_passes":self.cell_scale_derivative_passes,
              "instrument_derivative_passes":self.instrument_derivative_passes,
              "fused_evaluation":self.fused_evaluation,"fused_bundle_passes":self.fused_bundle_passes,
              "design_evaluation_count_excludes_analytic_derivative_passes":True,
              "standard_error_scope":"local uncertainty; excludes systematic/model error",
              "covariance_scaling":("absolute supplied sigma" if absolute_sigma else "observed chi-squared/effective dof")
                                   if likelihood=="gaussian" else "expected Poisson Fisher information",
              "covariance_is_pseudoinverse":rank<len(x),
              "covariance_method":"Schur-complement local information after active linear nuisance projection",
              "background_basis":"nonnegative Bernstein","n_phases":len(self.crystals),
              "reflection_envelope_checks":checks,"reflection_validation_forward_calls":validation_calls,
              "max_nfev_scope":"per optimization/IRLS stage; total actual nfev reported",
              "native_model":"monochromatic neutral elastic X-rays, Bragg-Brentano LP, isotropic ADP, symmetric pseudo-Voigt"}
        crystals,inst=self._decode(x)
        return RefinementResult(crystals,inst,p.fitted,residual_raw,p.coefficients,[p.name for p in self.parameters],x,errors,cov,
                                metrics,diag,success,message,perf_counter()-started,self.history)


def sequential_refine(datasets,crystal,instrument=None,parameters=("cell","zero","profile"),**kwargs):
    """Carry converged states forward; failed steps never become warm starts."""
    states=[]; current=deepcopy(crystal); inst=deepcopy(instrument or Instrument())
    for data in datasets:
        result=Refiner(data,current,inst).fit(parameters=parameters,**kwargs)
        states.append(result)
        if result.success:
            current=result.crystals; inst=result.instrument
    return states
