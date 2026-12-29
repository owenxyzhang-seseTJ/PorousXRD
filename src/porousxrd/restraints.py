"""Periodic chemical restraints with an exact (bounded-enumeration) nearest image.

Lengths are angstrom; angles are degrees. These are explicit priors, not energies
or experimental evidence. All indices refer to asymmetric-unit atom ordering.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=16)
def _integer_shifts(radius):
    grid = np.indices((2*radius + 1,) * 3, dtype=float)
    grid -= radius
    return grid.reshape(3, -1).T.copy()


def minimum_image_displacement(delta_fractional, cell, max_images: int = 250000):
    """Return the shortest Cartesian periodic displacement, including skew cells.

    Componentwise rounding alone is not correct for a general triclinic cell.
    The least singular value of A bounds a finite exhaustive search. Pathological
    nearly singular lattices are rejected instead of silently approximated.
    """
    delta = np.asarray(delta_fractional, dtype=float)
    if delta.shape[-1:] != (3,) or not np.all(np.isfinite(delta)):
        raise ValueError("fractional displacements must have finite last dimension 3")
    matrix = np.asarray(cell.matrix, dtype=float)
    singular_min = float(np.linalg.svd(matrix, compute_uv=False)[-1])
    if singular_min <= 0 or not np.isfinite(singular_min):
        raise ValueError("cell matrix must be nonsingular")
    reduced = delta.reshape(-1, 3) - np.rint(delta.reshape(-1, 3))
    initial = reduced @ matrix.T
    radii = np.floor(np.linalg.norm(initial, axis=1) / singular_min + 0.5 + 1e-12).astype(int)
    output = np.empty_like(initial)
    for radius in (radii if radii.size == 1 else np.unique(radii)):
        count = (2 * int(radius) + 1) ** 3
        if count > max_images:
            raise ValueError("nearest-image enumeration exceeds max_images; reduce the lattice basis")
        indices = np.flatnonzero(radii == radius)
        if radius == 0:
            # A single candidate still needs the same matrix product and rounding.
            output[indices] = (reduced[indices, None, :] @ matrix.T)[:, 0]
            continue
        shifts = _integer_shifts(int(radius))
        chunk = max(1, min(256, 1_000_000 // count))
        for start in range(0, len(indices), chunk):
            selected = indices[start:start + chunk]
            candidate = (reduced[selected, None, :] - shifts) @ matrix.T
            norms = np.einsum("nmi,nmi->nm", candidate, candidate)
            output[selected] = candidate[np.arange(len(selected)), np.argmin(norms, axis=1)]
    return output.reshape(delta.shape)


@dataclass(frozen=True)
class BondRestraint:
    atom_i: int
    atom_j: int
    target: float
    sigma: float = 0.05
    image: tuple[int, int, int] | None = None

    def __post_init__(self):
        if self.atom_i < 0 or self.atom_j < 0 or not np.all(np.isfinite([self.target,self.sigma])) or self.target <= 0 or self.sigma <= 0:
            raise ValueError("bond indices, target and sigma must be valid and positive")


@dataclass(frozen=True)
class AngleRestraint:
    atom_i: int
    atom_j: int
    atom_k: int
    target: float
    sigma: float = 3.0

    def __post_init__(self):
        if min(self.atom_i, self.atom_j, self.atom_k) < 0 or not np.all(np.isfinite([self.target,self.sigma])) or not 0 < self.target <= 180 or self.sigma <= 0:
            raise ValueError("angle indices, target and sigma are invalid")


@dataclass
class GeometryRestraints:
    """Soft bond/angle priors and a minimum-distance overlap penalty.

    ``contact_minimum`` is an explicitly chosen hard-sphere distance. It is not
    an automatically inferred MOF bond model. Bonded pairs can be excluded from
    contacts with ``contact_exclusions``. Contacts include symmetry mates when
    requested; bond/angle atom indices always refer to the asymmetric unit.
    """
    bonds: list[BondRestraint] = field(default_factory=list)
    angles: list[AngleRestraint] = field(default_factory=list)
    contact_minimum: float = 0.0
    contact_sigma: float = 0.1
    contact_exclusions: set[tuple[int, int]] = field(default_factory=set)
    expand_contacts: bool = False

    def __post_init__(self):
        if not np.all(np.isfinite([self.contact_minimum,self.contact_sigma])) or self.contact_minimum < 0 or self.contact_sigma <= 0:
            raise ValueError("contact minimum must be nonnegative and sigma positive")
        if self.expand_contacts and self.contact_exclusions:
            raise ValueError("asymmetric-unit contact exclusions cannot index expanded symmetry atoms")

    def residuals(self, crystal):
        coords = np.asarray([a.frac for a in crystal.atoms], dtype=float)
        n = len(coords)
        residual = []
        def check(*ids):
            if any(i >= n for i in ids):
                raise IndexError("restraint atom index is outside the asymmetric unit")
        for bond in self.bonds:
            check(bond.atom_i, bond.atom_j)
            delta = coords[bond.atom_j] - coords[bond.atom_i]
            if bond.image is None:
                displacement = minimum_image_displacement(delta, crystal.cell)
            else:
                displacement = crystal.cell.matrix @ (delta + np.asarray(bond.image))
            residual.append((np.linalg.norm(displacement) - bond.target) / bond.sigma)
        for angle in self.angles:
            check(angle.atom_i, angle.atom_j, angle.atom_k)
            v = minimum_image_displacement(np.array([coords[angle.atom_i] - coords[angle.atom_j],
                                                    coords[angle.atom_k] - coords[angle.atom_j]]), crystal.cell)
            lengths = np.linalg.norm(v, axis=1)
            if min(lengths) < 1e-12:
                residual.append(180.0 / angle.sigma)
            else:
                actual = np.degrees(np.arccos(np.clip(np.dot(v[0], v[1]) / np.prod(lengths), -1, 1)))
                residual.append((actual - angle.target) / angle.sigma)
        if self.contact_minimum > 0:
            contact_atoms = crystal.expanded_atoms() if self.expand_contacts else crystal.atoms
            positions = np.asarray([a.frac for a in contact_atoms], dtype=float)
            first, second = np.triu_indices(len(positions), 1)
            if self.contact_exclusions:
                keep = np.asarray([(i,j) not in self.contact_exclusions and (j,i) not in self.contact_exclusions
                                   for i,j in zip(first,second)])
                first,second=first[keep],second[keep]
            if len(first):
                distances = np.linalg.norm(minimum_image_displacement(positions[second] - positions[first], crystal.cell), axis=1)
                residual.extend(np.maximum(0., self.contact_minimum - distances) / self.contact_sigma)
        return np.asarray(residual, dtype=float)

    def penalty(self, crystal):
        residual = self.residuals(crystal)
        return float(residual @ residual)
