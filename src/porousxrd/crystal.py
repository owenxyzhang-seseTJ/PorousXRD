"""Validated crystallographic data models.

Lengths are angstrom, angles degrees, Uiso angstrom squared and fractional
coordinates dimensionless. Lattice vectors are the columns of ``Cell.matrix``.
The native model deliberately represents elastic, non-anomalous X-ray scattering.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
from functools import lru_cache
import numpy as np


def _gemmi():
    try:
        import gemmi
    except ImportError as exc:
        raise ImportError("Exact symmetry and X-ray factors require gemmi; install porousxrd dependencies.") from exc
    return gemmi


@lru_cache(maxsize=256)
def _spacegroup(name):
    sg = _gemmi().find_spacegroup_by_name(name)
    if sg is None:
        raise ValueError(f"Unrecognized space group/setting {name!r}.")
    return sg


@lru_cache(maxsize=256)
def _check_metric_symmetry(parameters, spacegroup, tolerance):
    g = Cell(*parameters).metric
    for op in _spacegroup(spacegroup).operations().sym_ops:
        r = np.asarray(op.rot, dtype=float) / op.DEN
        if not np.allclose(r.T @ g @ r, g, rtol=tolerance,
                           atol=tolerance*np.max(np.diag(g))):
            raise ValueError("Cell metric is incompatible with the selected space-group setting.")
    return True


@dataclass
class Cell:
    a: float
    b: float
    c: float
    alpha: float = 90.0
    beta: float = 90.0
    gamma: float = 90.0

    def __post_init__(self):
        self.validate()

    @property
    def parameters(self):
        return (self.a, self.b, self.c, self.alpha, self.beta, self.gamma)

    def validate(self):
        p = np.asarray(self.parameters, dtype=float)
        if not np.all(np.isfinite(p)) or np.any(p[:3] <= 0):
            raise ValueError("Cell lengths must be finite and positive.")
        if np.any(p[3:] <= 0) or np.any(p[3:] >= 180):
            raise ValueError("Cell angles must lie strictly between 0 and 180 degrees.")
        ca, cb, cg = np.cos(np.radians(p[3:]))
        determinant_factor = 1 + 2*ca*cb*cg - ca*ca - cb*cb - cg*cg
        if determinant_factor <= 1e-10:
            raise ValueError("Cell metric must be positive definite and non-degenerate.")
        return self

    @property
    def matrix(self):
        self.validate()
        ca, cb, cg = np.cos(np.radians([self.alpha, self.beta, self.gamma]))
        sg = np.sin(np.radians(self.gamma))
        z2 = 1 - cb*cb - ((ca - cb*cg)/sg)**2
        return np.array([[self.a, self.b*cg, self.c*cb],
                         [0., self.b*sg, self.c*(ca-cb*cg)/sg],
                         [0., 0., self.c*np.sqrt(max(z2, 0.))]], dtype=float)

    @property
    def metric(self):
        m = self.matrix
        return m.T @ m

    @property
    def reciprocal_metric(self):
        return np.linalg.inv(self.metric)

    @property
    def volume(self):
        return float(np.linalg.det(self.matrix))

    def to_gemmi(self):
        return _gemmi().UnitCell(*self.parameters)

    def d_spacings(self, hkl):
        hkl = np.asarray(hkl, dtype=float)
        if hkl.ndim != 2 or hkl.shape[1] != 3 or not np.all(np.isfinite(hkl)):
            raise ValueError("Miller indices must have shape (N,3) and be finite.")
        invd2 = np.einsum('ni,ij,nj->n', hkl, self.reciprocal_metric, hkl)
        with np.errstate(divide='ignore'):
            return np.where(invd2 > 0, 1/np.sqrt(invd2), np.inf)


@dataclass
class Atom:
    element: str
    frac: np.ndarray
    occupancy: float = 1.0
    u_iso: float = 0.02
    label: str = ''

    def __post_init__(self):
        self.frac = np.asarray(self.frac, dtype=float).copy()
        self.validate()

    def validate(self):
        if self.frac.shape != (3,) or not np.all(np.isfinite(self.frac)):
            raise ValueError("An atomic fractional position must contain three finite numbers.")
        if not np.isfinite(self.occupancy) or not 0 <= self.occupancy <= 1:
            raise ValueError("Site occupancy must lie in [0,1].")
        if not np.isfinite(self.u_iso) or self.u_iso < 0:
            raise ValueError("Uiso must be finite and non-negative, in angstrom squared.")
        el = _gemmi().Element(str(self.element))
        if el.atomic_number == 0 or el.it92 is None:
            raise ValueError(f"No supported neutral X-ray form factor for element {self.element!r}.")
        self.element = el.name
        return self


@dataclass
class Crystal:
    cell: Cell
    atoms: list[Atom]
    spacegroup: str = 'P 1'
    name: str = ''
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.atoms = list(self.atoms)
        self.validate()

    @property
    def group(self):
        return _spacegroup(self.spacegroup)

    def validate(self, symmetry_tolerance=1e-5):
        self.cell.validate()
        if not self.atoms:
            raise ValueError("A crystal must contain at least one asymmetric-unit site.")
        for a in self.atoms:
            a.validate()
        _check_metric_symmetry(tuple(self.cell.parameters), self.spacegroup, symmetry_tolerance)
        return self

    def copy(self):
        return copy.deepcopy(self)

    def expanded_atoms(self, tolerance=1e-7):
        """Generate every unique image *per asymmetric-unit site*.

        A site on a special position appears only once per distinct fractional
        coordinate; physical occupancy remains unchanged. Different ASU records
        remain distinct (needed for substitutional disorder). ``tolerance`` is
        fractional, not a chemical-distance merging threshold.
        """
        if not 0 < tolerance < 1e-2:
            raise ValueError("Symmetry duplicate tolerance must be in (0,0.01).")
        ops = list(self.group.operations())
        out = []
        for a in self.atoms:
            for x in _site_images(ops, a.frac.tolist(), tolerance):
                out.append(Atom(a.element, x, a.occupancy, a.u_iso, a.label))
        return out


def _site_images(ops, frac, tolerance=1e-7):
    """Keep the first image at each periodic position, independently for each site."""
    xyz = np.mod([op.apply_to_xyz(frac) for op in ops], 1.)
    xyz[np.abs(xyz - 1.) <= tolerance] = 0.
    count = 0
    for x in xyz:
        if count and np.any(np.all(np.abs((x-xyz[:count]+0.5) % 1 - 0.5) < tolerance, axis=1)):
            continue
        xyz[count] = x
        count += 1
    return xyz[:count]


@dataclass
class PowderData:
    two_theta: np.ndarray
    intensity: np.ndarray
    sigma: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.two_theta = np.asarray(self.two_theta, dtype=float).copy()
        self.intensity = np.asarray(self.intensity, dtype=float).copy()
        if self.sigma is None:
            self.sigma = np.sqrt(np.maximum(self.intensity, 1.0))
            self.metadata = dict(self.metadata, sigma_source='sqrt(max(intensity,1)); counting approximation')
        else:
            self.sigma = np.asarray(self.sigma, dtype=float).copy()
        self.validate()

    def validate(self):
        x, y, s = self.two_theta, self.intensity, self.sigma
        if x.ndim != 1 or len(x) < 3 or y.shape != x.shape or s.shape != x.shape:
            raise ValueError("Powder x, intensity and sigma must be equal one-dimensional arrays with >=3 points.")
        if not all(np.all(np.isfinite(a)) for a in (x, y, s)):
            raise ValueError("Powder arrays must contain only finite values.")
        if np.any(np.diff(x) <= 0) or np.any(s <= 0):
            raise ValueError("2theta must increase strictly and sigma must be positive.")
        if x[0] <= 0 or x[-1] >= 180:
            raise ValueError("Native constant-wavelength 2theta must lie in (0,180) degrees.")
        return self


@dataclass
class Instrument:
    wavelength: float = 1.5406
    u: float = 0.0
    v: float = 0.0
    w: float = 0.0144
    eta: float = 0.5
    zero: float = 0.0

    def __post_init__(self):
        self.validate()

    def validate(self):
        if not np.all(np.isfinite([self.wavelength, self.u, self.v, self.w, self.eta, self.zero])):
            raise ValueError("Instrument parameters must be finite.")
        if self.wavelength <= 0 or not 0 <= self.eta <= 1:
            raise ValueError("Wavelength must be positive and pseudo-Voigt eta in [0,1].")
        # U,V may be negative if H² remains positive across the measured interval.
        # This interval-dependent requirement is checked by peak_widths.
        return self


def symmetry_coordinate_basis(crystal, atom_index, tolerance=1e-7):
    """Allowed local fractional displacement directions on the current Wyckoff site.

    For every stabilizer (R,t) of x, preserving the site requires (R-I) dx=0.
    Columns span that nullspace. Generic positions have three columns; a fixed
    inversion center has none. This avoids a discontinuous multiplicity change
    when fitting coordinates of atoms occupying special positions.
    """
    from scipy.linalg import null_space
    a = crystal.atoms[atom_index]
    equations = []
    for op in crystal.group.operations():
        image = np.asarray(op.apply_to_xyz(a.frac.tolist()), dtype=float)
        delta = (image-a.frac+0.5) % 1 - 0.5
        if np.max(np.abs(delta)) < tolerance:
            r = np.asarray(op.rot, dtype=float)/op.DEN
            equations.append(r-np.eye(3))
    if not equations:
        raise RuntimeError("Identity operation missing from site stabilizer.")
    return null_space(np.concatenate(equations, axis=0), rcond=1e-10)
