"""Constant-wavelength elastic X-ray powder forward model.

The model uses neutral IT92 atomic factors, exact tabulated space-group symmetry,
Friedel-merged multiplicities, isotropic displacement parameters, symmetric
pseudo-Voigt profiles and optional Bragg-Brentano Lorentz-polarization factors.
It does not silently substitute this model for neutron, TOF or anomalous data.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix
from scipy.special import erf
from porousxrd.crystal import Cell, Crystal, Instrument, _gemmi


@dataclass
class ReflectionSet:
    hkl: np.ndarray
    d: np.ndarray
    two_theta: np.ndarray
    multiplicity: np.ndarray

    def __post_init__(self):
        raw = np.asarray(self.hkl)
        if raw.ndim != 2 or raw.shape[1] != 3 or not np.isfinite(raw).all() or (raw != np.rint(raw)).any():
            raise ValueError("Reflections require integer hkl with shape (N,3).")
        self.hkl = raw.astype(np.int32)
        self.d = np.asarray(self.d, dtype=float)
        self.two_theta = np.asarray(self.two_theta, dtype=float)
        self.multiplicity = np.asarray(self.multiplicity, dtype=int)
        n = len(raw)
        if any(a.shape != (n,) for a in (self.d, self.two_theta, self.multiplicity)):
            raise ValueError("Reflection array lengths differ.")
        if (self.hkl == 0).all(axis=1).any():
            raise ValueError("The (0,0,0) reflection is not a powder Bragg peak.")
        if (self.d <= 0).any() or (self.multiplicity <= 0).any():
            raise ValueError("Reflection d spacings and multiplicities must be positive.")
        if not all(np.isfinite(a).all() for a in (self.d, self.two_theta)):
            raise ValueError("Reflection arrays must be finite.")

    def __len__(self):
        return len(self.hkl)


def generate_reflections(cell, spacegroup, wavelength, two_theta_min, two_theta_max,
                         max_reflections=200000):
    """Enumerate exact non-extinct, Friedel-merged reciprocal-ASU reflections.

    Accidental equal-d overlaps stay separate, so they add intensities rather than
    amplitudes. No arbitrary h/k/l cutoff is used. A count guard precedes allocation.
    """
    cell.validate()
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Wavelength must be finite and positive.")
    if not 0 <= two_theta_min < two_theta_max < 180:
        raise ValueError("Reflection angular limits require 0<=min<max<180 degrees.")
    if int(max_reflections) != max_reflections or max_reflections < 1:
        raise ValueError("max_reflections must be a positive integer.")
    gemmi = _gemmi()
    sg = gemmi.find_spacegroup_by_name(spacegroup)
    if sg is None:
        raise ValueError(f"Unknown space group/setting {spacegroup!r}.")
    gc = cell.to_gemmi()
    dmin = wavelength/(2*np.sin(np.radians(two_theta_max/2)))
    dmax = wavelength/(2*np.sin(np.radians(two_theta_min/2))) if two_theta_min > 0 else 0.
    count = gemmi.count_reflections(gc, sg, dmin*(1-1e-12), dmax=dmax, unique=True)
    if count > max_reflections:
        raise ValueError(f"Requested {count} unique reflections exceeds cap {max_reflections}.")
    h = np.asarray(gemmi.make_miller_array(gc, sg, dmin*(1-1e-12), dmax=dmax, unique=True), dtype=np.int32)
    ops = sg.operations()
    # make_miller_array already excludes absences; retain explicit filtering so
    # this scientific invariant does not depend on an undocumented assumption.
    h = h[~ops.systematic_absences(h)]
    d = cell.d_spacings(h)
    tt = np.degrees(2*np.arcsin(np.clip(wavelength/(2*d), 0, 1)))
    eps = np.asarray(ops.epsilon_factor_without_centering_array(h), dtype=float)
    centric = np.asarray(ops.centric_flag_array(h), dtype=bool)
    # |Laue group orbit| = 2 |point group| / (epsilon * (1+centric)).
    m = np.rint(2*len(ops.sym_ops)/(eps*(1+centric.astype(int)))).astype(int)
    keep = (tt >= two_theta_min-1e-9) & (tt <= two_theta_max+1e-9)
    order = np.argsort(tt[keep], kind='stable')
    return ReflectionSet(h[keep][order], d[keep][order], tt[keep][order], m[keep][order])


def update_reflections(reflections, cell, wavelength):
    """Recompute geometry for a fixed hkl list after a cell update.

    Indices crossing the Ewald limit are omitted; their old peak positions are
    never reused. For an ordinary local fit the caller supplies a padded hkl list.
    """
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Wavelength must be finite and positive.")
    d = cell.d_spacings(reflections.hkl)
    s = wavelength/(2*d)
    keep = (s > 0) & (s < 1)
    tt = np.degrees(2*np.arcsin(s[keep]))
    return ReflectionSet(reflections.hkl[keep], d[keep], tt, reflections.multiplicity[keep])


@lru_cache(maxsize=128)
def _coefficients(symbol):
    coef = _gemmi().Element(symbol).it92
    if coef is None:
        raise ValueError(f"No neutral X-ray factor available for {symbol}.")
    c = np.asarray(coef.get_coefs(), dtype=float)
    # Gemmi's IT92 order is a1..a4,b1..b4,c (verified against calculate_sf).
    return c[:4], c[4:8], c[8]


def atomic_form_factor(symbol, stol2):
    """Neutral IT92 f0(s), with s=sin(theta)/lambda=1/(2d)."""
    q = np.asarray(stol2, dtype=float)
    if np.any(q < 0) or not np.isfinite(q).all():
        raise ValueError("Squared sin(theta)/lambda must be finite and non-negative.")
    a, b, c = _coefficients(symbol)
    return np.sum(a*np.exp(-q[..., None]*b), axis=-1)+c


@lru_cache(maxsize=16)
def _expanded_arrays(spacegroup, atom_key):
    # Atom coordinates are included in the key: structure-search changes can
    # never reuse stale symmetry images. No Cell is needed for fractional ops.
    from porousxrd.crystal import _site_images, _spacegroup
    ops = list(_spacegroup(spacegroup).operations())
    positions, occupancies, uisos, elements = [], [], [], []
    for element, coord, occ, uiso in atom_key:
        for x in _site_images(ops, list(coord)):
            positions.append(x); occupancies.append(occ); uisos.append(uiso); elements.append(element)
    elems, indices = np.unique(elements, return_inverse=True)
    return (np.asarray(positions), np.asarray(occupancies), np.asarray(uisos), elems, indices)


def _scattering_inputs(crystal, hkl, chunk_size):
    h = np.asarray(hkl, dtype=float)
    if h.ndim != 2 or h.shape[1] != 3 or not np.isfinite(h).all() or (h != np.rint(h)).any():
        raise ValueError("Miller indices must have integer shape (N,3).")
    if int(chunk_size) != chunk_size or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    crystal.validate()
    atom_key = tuple((a.element, tuple(a.frac), float(a.occupancy), float(a.u_iso)) for a in crystal.atoms)
    pos, occ, uiso, elems, indices = _expanded_arrays(crystal.spacegroup, atom_key)
    q2 = np.einsum('ni,ij,nj->n', h, crystal.cell.reciprocal_metric, h)/4
    # Bound the main temporary array to about 64 MiB even for large unit cells.
    chunk_size = min(int(chunk_size), max(1, 2_000_000//max(1, len(pos))))
    return h, pos, occ, uiso, elems, indices, q2, chunk_size


def structure_factors(crystal, hkl, chunk_size=1024):
    """Batched full-cell direct summation, allocating O(chunk_size*Natom).

    F(h)=sum_j occ_j f_j(s) exp[-8π² U_j s²] exp[2π i h·x_j].
    Symmetry expansion and special-position deduplication occur once per call.
    """
    h, pos, occ, uiso, elems, indices, q2, chunk_size = _scattering_inputs(crystal, hkl, chunk_size)
    out = np.empty(len(h), dtype=np.complex128)
    for start in range(0, len(h), chunk_size):
        stop = min(len(h), start+chunk_size)
        s2 = q2[start:stop]
        form = np.stack([atomic_form_factor(e, s2) for e in elems], axis=1)[:, indices]
        dw = np.exp(-8*np.pi**2*s2[:, None]*uiso)
        phase = np.exp(2j*np.pi*(h[start:stop] @ pos.T))
        out[start:stop] = np.sum(phase*form*dw*occ, axis=1)
    return out


def structure_factors_with_scale_derivative(crystal, hkl, current_scale=1.0, chunk_size=1024):
    """F and dF/dalpha for an isotropic cell scale alpha at fixed fractional sites.

    The supplied crystal is the CURRENT cell, A=alpha*A0; current_scale is that
    alpha, not a relative step. Uiso remains an absolute angstrom-squared value.
    Reciprocal s² varies as alpha^-2, while fractional phases remain unchanged.
    Both outputs share phase, form-factor exponentials and Debye-Waller work.
    """
    if not np.isfinite(current_scale) or current_scale<=0:
        raise ValueError("current_scale must be finite and positive")
    h, pos, occ, uiso, elems, indices, q2, chunk_size = _scattering_inputs(crystal, hkl, chunk_size)
    out = np.empty(len(h), dtype=np.complex128)
    derivative = np.empty_like(out)
    for start in range(0,len(h),chunk_size):
        stop=min(len(h),start+chunk_size);s2=q2[start:stop]
        factors=[];slopes=[]
        for element in elems:
            a,b,c=_coefficients(element)
            exponent=np.exp(-s2[:,None]*b)
            factors.append(np.sum(exponent*a,axis=1)+c)
            slopes.append(-np.sum(exponent*(a*b),axis=1))
        form=np.stack(factors,axis=1)[:,indices]
        radial=np.stack(slopes,axis=1)[:,indices]-8*np.pi**2*uiso*form
        weight=np.exp(2j*np.pi*(h[start:stop]@pos.T))
        weight*=np.exp(-8*np.pi**2*s2[:,None]*uiso)*occ
        out[start:stop]=np.sum(weight*form,axis=1)
        derivative[start:stop]=np.sum(weight*radial,axis=1)*(-2*s2/current_scale)
    return out,derivative


def lorentz_polarization(two_theta):
    """Unpolarized Bragg-Brentano LP; factor 1/2 absorbed by fitted scale."""
    t = np.radians(np.asarray(two_theta, dtype=float)/2)
    if np.any(t <= 0) or np.any(t >= np.pi/2):
        raise ValueError("LP angles must be strictly between 0 and 180 degrees.")
    return (1+np.cos(2*t)**2)/(np.sin(t)**2*np.cos(t))


@lru_cache(maxsize=8)
def _cached_intensities(cell_parameters, spacegroup, atom_key, hkl_bytes,
                        multiplicity_bytes, angle_bytes, polarization):
    from porousxrd.crystal import Atom
    crystal = Crystal(Cell(*cell_parameters),
                      [Atom(el, xyz, occ, u) for el, xyz, occ, u in atom_key], spacegroup)
    hkl = np.frombuffer(hkl_bytes, dtype=np.int32).reshape(-1, 3)
    multiplicity = np.frombuffer(multiplicity_bytes, dtype=np.int32)
    angles = np.frombuffer(angle_bytes, dtype=np.float64)
    f = structure_factors(crystal, hkl)
    y = multiplicity*np.abs(f)**2
    if polarization:
        y *= lorentz_polarization(angles)
    y.flags.writeable = False
    return y


def reflection_intensities(crystal, reflections, polarization=True):
    """Physical integrated intensities with a bounded exact-key cache.

    Instrument-only profile/zero changes reuse scattering calculations. Cell,
    atom, symmetry, wavelength-dependent physical angle, or hkl changes cannot
    produce a cache hit with stale values. Returned arrays are independently
    owned by the caller. Eight cached reflection sets bound retained memory.
    """
    crystal.validate()
    atom_key = tuple((a.element, tuple(a.frac), float(a.occupancy), float(a.u_iso)) for a in crystal.atoms)
    return _cached_intensities(tuple(crystal.cell.parameters), crystal.spacegroup, atom_key,
           np.asarray(reflections.hkl, dtype=np.int32).tobytes(),
           np.asarray(reflections.multiplicity, dtype=np.int32).tobytes(),
           np.asarray(reflections.two_theta, dtype=np.float64).tobytes(), bool(polarization)).copy()


def clear_forward_caches():
    """Clear bounded physics caches for reproducible cold/warm benchmarks."""
    _cached_intensities.cache_clear()
    _expanded_arrays.cache_clear()
    _coefficients.cache_clear()


def forward_cache_info():
    return {'intensities': _cached_intensities.cache_info()._asdict(),
            'symmetry_arrays': _expanded_arrays.cache_info()._asdict(),
            'form_factor_coefficients': _coefficients.cache_info()._asdict()}


def peak_widths(two_theta, instrument):
    instrument.validate()
    tt = np.asarray(two_theta, dtype=float)
    if not np.isfinite(tt).all() or (tt <= 0).any() or (tt >= 180).any():
        raise ValueError("Peak width angles must lie in (0,180) degrees.")
    t = np.tan(np.radians(tt/2))
    h2 = instrument.u*t*t + instrument.v*t + instrument.w
    if (h2 <= 0).any() or not np.isfinite(h2).all():
        raise ValueError("Caglioti FWHM squared must be positive over all used reflections.")
    return np.sqrt(h2)


def profile_tail_fraction(eta, cutoff):
    """Exact continuous missing area outside ±cutoff*FWHM."""
    if not 0 <= eta <= 1 or cutoff <= 0:
        raise ValueError("eta in [0,1] and positive cutoff required.")
    return (1-eta)*(1-erf(2*np.sqrt(np.log(2))*cutoff)) + eta*(1-2/np.pi*np.arctan(2*cutoff))


_GAUSS = 2*np.sqrt(np.log(2)/np.pi)
_LOG2 = np.log(2)


def _column_starts(lengths):
    indptr = np.empty(len(lengths)+1, dtype=np.int64)
    indptr[0] = 0
    lengths.cumsum(out=indptr[1:])
    return indptr


def _packed_support(left, indptr):
    """Yield support in reflection order, limiting each batch to 16384 samples."""
    offset = left - indptr[:-1]
    for start in range(0, indptr[-1], 16384):
        block = slice(start, min(indptr[-1], start + 16384))
        index = np.arange(start, block.stop)
        j = np.searchsorted(indptr[1:], index, side='right')
        yield block, j, index + offset[j]


def _profile_columns(two_theta, centers, fwhm, eta, cutoff, max_nnz, derivatives=False):
    """One contiguous sparse column per peak, including empty windows."""
    x = np.asarray(two_theta, dtype=float)
    c = np.asarray(centers, dtype=float)
    h = np.asarray(fwhm, dtype=float)
    if x.ndim != 1 or len(x) == 0 or (np.diff(x) <= 0).any() or not np.isfinite(x).all():
        raise ValueError("Profile sampling grid must be finite and strictly increasing.")
    if c.ndim != 1 or not np.isfinite(c).all():
        raise ValueError("Profile centers must be a finite one-dimensional array.")
    h = np.broadcast_to(h, c.shape)
    mix = np.broadcast_to(np.asarray(eta, dtype=float), c.shape)
    if (h <= 0).any() or not np.isfinite(h).all() or (mix < 0).any() or (mix > 1).any() or not np.isfinite(mix).all():
        raise ValueError("FWHM must be finite and positive, eta in [0,1].")
    if np.isnan(cutoff) or cutoff <= 0:
        raise ValueError("Profile cutoff must be positive or infinity.")
    left = np.searchsorted(x, c-cutoff*h, side='left')
    right = np.searchsorted(x, c+cutoff*h, side='right')
    lengths = right-left
    nnz = int(lengths.sum())
    if nnz > max_nnz:
        raise ValueError(f"Profile matrix would contain {nnz} entries, cap is {max_nnz}.")
    count = 3 if derivatives else 1
    if not nnz:
        return [csr_matrix((len(x), len(c))) for _ in range(count)]
    indptr = _column_starts(lengths)
    rows = np.empty(nnz, dtype=np.int32)
    values = np.empty((count, nnz))
    # Evaluate short supports together and keep wide windows contiguous.
    if nnz < 256*len(c) and len(c) > 3:
        for window, j, indices in _packed_support(left, indptr):
            rows[window] = indices
            result = _profile_values_and_derivatives(x[indices], c[j], h[j], mix[j], derivatives)
            values[:, window] = result[1:] if derivatives else result
    else:
        for j in np.flatnonzero(lengths):
            a, b = left[j], right[j]
            window = slice(indptr[j], indptr[j+1])
            rows[window] = np.arange(a, b)
            result = _profile_values_and_derivatives(x[a:b], c[j], h[j], mix[j], derivatives)
            values[:, window] = result[1:] if derivatives else result
    return [csc_matrix((v, rows, indptr), shape=(len(x), len(c))).tocsr() for v in values]


def profile_matrix(two_theta, centers, fwhm, eta=0.5, cutoff=50.0, max_nnz=40_000_000):
    """Sparse symmetric pseudo-Voigt profile matrix, shape (Ndata,Nreflection).

    Each column has *continuous* unit area before truncation (units degree^-1).
    Tails are cut at ±50 FWHM by default; no sampled/discrete renormalization is
    performed. At eta=0.5 that truncation omits 0.3183% of the full peak area.
    Set cutoff=np.inf for a full-range dense-reference calculation represented
    as CSR, subject to max_nnz. Edge peaks are never artificially renormalized.
    """
    return _profile_columns(two_theta, centers, fwhm, eta, cutoff, max_nnz)[0]


def profile_derivatives(two_theta, centers, fwhm, eta=0.5, cutoff=50.0, max_nnz=40_000_000):
    """Exact within-support derivatives of the normalized pseudo-Voigt profile.

    Returns CSR matrices keyed ``center``, ``fwhm`` and ``eta``, each with shape
    (Ndata,Nreflection). The support cutoff defines a piecewise smooth function;
    no derivative exists at a sampling point crossing its sharp boundary. Use
    cutoff=np.inf for smooth full-range derivatives, or avoid such crossings in
    finite-difference validation. Tail error is quantified by profile_tail_fraction.
    """
    matrices = _profile_columns(two_theta, centers, fwhm, eta, cutoff, max_nnz, True)
    return dict(zip(("center", "fwhm", "eta"), matrices))


def supported_reflections(cell, spacegroup, wavelength, two_theta, instrument,
                          cutoff=50.0, max_reflections=200000, angular_limit=179.999):
    """Complete intersecting support within an explicitly finite Bragg domain.

    Enumerate the physical reciprocal sphere up to angular_limit, then retain
    only peaks whose truncated ±cutoff*FWHM support intersects the sampling
    range. The enumeration cap is checked before allocating indices. This is
    more conservative than assuming reflections just above the scan contribute
    no tails. A Caglioti model that becomes invalid in this declared domain is
    rejected, because its distant-tail contribution would be undefined.
    """
    x = np.asarray(two_theta,dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or (np.diff(x)<=0).any():
        raise ValueError("Reflection-support grid must be finite and increasing.")
    if np.isnan(cutoff) or cutoff<=0:
        raise ValueError("Profile cutoff must be positive or infinity.")
    r = generate_reflections(cell,spacegroup,wavelength,0.0,angular_limit,max_reflections=max_reflections)
    width = peak_widths(r.two_theta,instrument)
    centers = r.two_theta+instrument.zero
    keep = (centers+cutoff*width>=x[0]) & (centers-cutoff*width<=x[-1])
    return ReflectionSet(r.hkl[keep],r.d[keep],r.two_theta[keep],r.multiplicity[keep])


def _current_reflections(crystal, x, instrument, reflections, cutoff):
    instrument.validate()
    if reflections is not None:
        return update_reflections(reflections, crystal.cell, instrument.wavelength)
    return supported_reflections(crystal.cell,crystal.spacegroup,instrument.wavelength,x,instrument,cutoff)


def _derivative_windows(x,centers,widths,cutoff,max_work=40_000_000):
    if np.isnan(cutoff) or cutoff<=0:
        raise ValueError("Profile cutoff must be positive or infinity.")
    left=np.searchsorted(x,centers-cutoff*widths,side='left')
    right=np.searchsorted(x,centers+cutoff*widths,side='right')
    work=int(np.sum(right-left))
    if work>max_work:
        raise ValueError(f"Derivative support contains {work} point/reflection pairs, cap is {max_work}.")
    return left,right


def _profile_values_and_derivatives(x, center, width, eta, derivatives=True):
    z = (x-center)/width
    gauss = _GAUSS/width*np.exp(-4*_LOG2*z*z)
    denom = 1+4*z*z
    lorentz = 2/(np.pi*width)/denom
    g, l = (1-eta)*gauss, eta*lorentz
    if not derivatives:
        return g+l
    dcenter = g*(8*_LOG2*z/width) + l*(8*z/(width*denom))
    dwidth = g/width*(-1+8*_LOG2*z*z) + l/width*(-1+8*z*z/denom)
    return g+l, dcenter, dwidth, lorentz-gauss


def _derivative_grid(two_theta, scale=1.0):
    x=np.asarray(two_theta,dtype=float)
    if x.ndim!=1 or len(x)<1 or not np.isfinite(x).all() or (np.diff(x)<=0).any() or x[0]<=0 or x[-1]>=180:
        raise ValueError("2theta must increase strictly within (0,180) degrees.")
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("Scale must be finite and non-negative.")
    return x


def _scale_terms(crystal, r, current_scale, polarization):
    """Intensity and angle terms shared by the scale and fused Jacobians."""
    f,df=structure_factors_with_scale_derivative(crystal,r.hkl,current_scale)
    theta=np.radians(r.two_theta/2);tangent=np.tan(theta)
    dtheta=-tangent/current_scale
    if polarization:
        lp=lorentz_polarization(r.two_theta)
        cosine = np.cos(2*theta)
        loglp = -4*cosine*np.sin(2*theta)/(1+cosine**2)-2/tangent+tangent
        dlp=lp*loglp*dtheta
    else:
        lp=np.ones(len(r));dlp=np.zeros(len(r))
    f2=np.abs(f)**2
    intensity=r.multiplicity*f2*lp
    di=r.multiplicity*(2*np.real(np.conj(f)*df)*lp+f2*dlp)
    return intensity, di, tangent, dtheta


_INSTRUMENT_KEYS = ('zero', 'u', 'v', 'w', 'eta')


def _add_slice(out, rows, values):
    out[rows] += values


def _profile_jacobian(x, instrument, centers, widths, left, right, intensity, tangent,
                      *, cell=None, instrument_terms=True):
    """Accumulate only the requested observables in the original peak order."""
    keys = _INSTRUMENT_KEYS if instrument_terms else ()
    if cell is not None:
        di, dtheta = cell
        dcenter = 2*np.degrees(dtheta)
        dwidth = (2*instrument.u*tangent+instrument.v)*(1+tangent**2)/(2*widths)*dtheta
        keys = (('pattern', 'cell_scale') if instrument_terms else ('cell_scale',)) + keys
    out = {name: np.zeros(len(x)) for name in keys}
    # For overlapping short peaks add.at preserves the individual additions.
    if len(left) > 3 and (right-left).sum() < 256*len(left):
        indptr = _column_starts(right-left)
        groups = ((j, rows) for _, j, rows in _packed_support(left, indptr))
        add = np.add.at
    else:
        groups = ((j, slice(a, b)) for j, (a, b) in enumerate(zip(left, right)) if b > a)
        add = _add_slice
    if instrument_terms:
        # Match the scalar exponentiation used by the individual-peak Jacobian.
        tangent_sq = np.fromiter((t**2 for t in tangent), float, count=len(tangent))
    for j, rows in groups:
        profile, dc, dh, de = _profile_values_and_derivatives(x[rows], centers[j], widths[j], instrument.eta)
        strength = intensity[j]
        if cell is not None:
            add(out['cell_scale'], rows, di[j]*profile + strength*(dcenter[j]*dc+dwidth[j]*dh))
            if instrument_terms:
                add(out['pattern'], rows, strength*profile)
        if instrument_terms:
            add(out['zero'], rows, strength*dc)
            add(out['eta'], rows, strength*de)
            common = strength/(2*widths[j])*dh
            add(out['w'], rows, common)
            add(out['v'], rows, common*tangent[j])
            add(out['u'], rows, common*tangent_sq[j])
    return out


def calculate_pattern_instrument_derivatives(crystal, two_theta, instrument, reflections=None,
                                             scale=1.0, polarization=True, cutoff=50.0):
    """Analytic profile Jacobian for zero,U,V,W,eta (fixed hkl and structure).

    Accumulates the five required vectors directly in local peak windows, without
    constructing three derivative CSR matrices. Physical Bragg angles determine
    LP and Caglioti widths; zero shifts only observed centers. A fitted linear
    phase scale and nuisance-parameter projection remain the caller's task.
    """
    x = _derivative_grid(two_theta, scale)
    r = _current_reflections(crystal, x, instrument, reflections, cutoff)
    widths=peak_widths(r.two_theta,instrument)
    intensity=reflection_intensities(crystal,r,polarization)
    centers=r.two_theta+instrument.zero
    left,right=_derivative_windows(x,centers,widths,cutoff)
    tangent=np.tan(np.radians(r.two_theta/2))
    out = _profile_jacobian(x, instrument, centers, widths, left, right, intensity, tangent)
    return {name:scale*values for name,values in out.items()}


def calculate_pattern_cell_scale_derivative(crystal, two_theta, instrument, reflections=None,
                                             current_scale=1.0, scale=1.0,
                                             polarization=True, cutoff=50.0):
    """Analytic d(ycalc)/dalpha for A=alpha*A0, fixed fractional atoms and Uiso.

    Includes radial atomic f0 and Debye-Waller changes, LP variation, Bragg-center
    movement in DEGREES, and Caglioti width changes. The hkl list/support is held
    piecewise fixed. No volume normalization is introduced: phase scale follows
    the same convention as calculate_pattern.
    """
    x = _derivative_grid(two_theta, scale)
    if not np.isfinite(current_scale) or current_scale<=0:
        raise ValueError("current_scale must be finite and positive.")
    r = _current_reflections(crystal, x, instrument, reflections, cutoff)
    intensity, di, tangent, dtheta = _scale_terms(crystal, r, current_scale, polarization)
    widths=peak_widths(r.two_theta,instrument)
    centers = r.two_theta + instrument.zero
    left, right = _derivative_windows(x, centers, widths, cutoff)
    out = _profile_jacobian(x, instrument, centers, widths, left, right, intensity, tangent,
                            cell=(di, dtheta), instrument_terms=False)
    return scale*out['cell_scale']


def calculate_pattern(crystal, two_theta, instrument, scale=1.0, background=0.0,
                      reflections=None, polarization=True, cutoff=50.0):
    x = np.asarray(two_theta, dtype=float)
    if x.ndim != 1 or len(x) < 1 or (np.diff(x) <= 0).any() or x[0] <= 0 or x[-1] >= 180:
        raise ValueError("2theta must be a strictly increasing grid in (0,180) degrees.")
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("Scale must be finite and non-negative.")
    reflections = _current_reflections(crystal, x, instrument, reflections, cutoff)
    centers = reflections.two_theta+instrument.zero
    widths = peak_widths(reflections.two_theta, instrument)
    intensity = reflection_intensities(crystal, reflections, polarization=polarization)
    p = profile_matrix(x, centers, widths, instrument.eta, cutoff=cutoff)
    bg = np.broadcast_to(np.asarray(background, dtype=float), x.shape)
    if not np.isfinite(bg).all():
        raise ValueError("Background must be finite.")
    return np.asarray(scale*(p @ intensity)+bg)


def calculate_pattern_bundle(crystal, two_theta, instrument, reflections=None,
                             current_scale=1.0, polarization=True, cutoff=50.0):
    """Fused unit-scale pattern and six analytic nonlinear derivatives.

    Return ``{'pattern': y, 'derivatives': {'cell_scale', 'zero', 'u', 'v',
    'w', 'eta'}, 'diagnostics': reflection_counts}``. The current crystal must
    equal alpha*A0, where ``current_scale`` is alpha. No background or fitted
    phase scale is applied; the separable solver owns those linear parameters.

    The supplied hkl list is retained externally. Internally, reflections with
    empty sampled profile support are removed BEFORE structure-factor work.
    One batched F/dF sum and one peak-window loop produce all seven vectors.
    Derivatives are exact on a fixed finite-support branch, with the same
    truncation convention as calculate_pattern and the derivative APIs.
    """
    x = _derivative_grid(two_theta)
    if not np.isfinite(current_scale) or current_scale<=0:
        raise ValueError("current_scale must be finite and positive.")
    crystal.validate()
    r = _current_reflections(crystal, x, instrument, reflections, cutoff)
    widths=peak_widths(r.two_theta,instrument)
    centers=r.two_theta+instrument.zero
    left,right=_derivative_windows(x,centers,widths,cutoff)
    keep = right > left
    n_input = len(r)
    supported = int(np.count_nonzero(keep))
    if supported:
        if supported < n_input:
            r = ReflectionSet(r.hkl[keep], r.d[keep], r.two_theta[keep], r.multiplicity[keep])
            centers, widths, left, right = centers[keep], widths[keep], left[keep], right[keep]
        intensity, di, tangent, dtheta = _scale_terms(crystal, r, current_scale, polarization)
        values = _profile_jacobian(x, instrument, centers, widths, left, right,
                                   intensity, tangent, cell=(di, dtheta))
    else:
        values = {name: np.zeros(len(x)) for name in ('pattern', 'cell_scale') + _INSTRUMENT_KEYS}
    passes = int(supported > 0)
    return {'pattern': values.pop('pattern'), 'derivatives': values,
            'diagnostics': {'n_input_reflections': n_input, 'n_supported_reflections': supported,
                            'structure_factor_passes': passes, 'profile_window_passes': passes,
                            'profile_cutoff_fwhm': float(cutoff)}}
