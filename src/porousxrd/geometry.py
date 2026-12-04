"""Explicit chemical checks for candidate structures and direct-space search."""

from collections import Counter
from dataclasses import dataclass

import gemmi
import numpy as np

from porousxrd.restraints import minimum_image_displacement


LABEL = {"type": "string", "minLength": 1, "maxLength": 128}
GEOMETRY = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "composition": {"type": "object", "minProperties": 1, "maxProperties": 50,
                        "propertyNames": {"pattern": "^[A-Z][a-z]?$"},
                        "additionalProperties": {"type": "number", "exclusiveMinimum": 0, "maximum": 20000}},
        "min_contact": {"type": "number", "minimum": .05, "maximum": 5.},
        "contact_exclusions": {"type": "array", "maxItems": 100,
                               "items": {"type": "array", "minItems": 2, "maxItems": 2, "uniqueItems": True,
                                         "items": LABEL}},
        "distances": {"type": "array", "minItems": 1, "maxItems": 100, "items": {
            "type": "object", "additionalProperties": False, "required": ["atom", "partners", "range"],
            "properties": {"atom": LABEL,
                           "partners": {"type": "array", "items": LABEL, "minItems": 1, "maxItems": 20,
                                        "uniqueItems": True},
                           "range": {"type": "array", "items": {"type": "number", "minimum": .05, "maximum": 30},
                                     "minItems": 2, "maxItems": 2},
                           "sigma": {"type": "number", "minimum": .01, "maximum": 2.},
                           "symmetry_mates": {"type": "boolean"}},
        }},
        "coordination": {"type": "array", "minItems": 1, "maxItems": 40, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["center", "element", "count", "range"],
            "properties": {"center": LABEL, "element": {"type": "string", "pattern": "^[A-Z][a-z]?$"},
                           "count": {"type": "integer", "minimum": 0, "maximum": 20},
                           "range": {"type": "array", "minItems": 2, "maxItems": 2,
                                     "items": {"type": "number", "minimum": .05, "maximum": 8.}},
                           "inspect_to": {"type": "number", "minimum": .05, "maximum": 10.}},
        }},
    },
}


@dataclass(frozen=True)
class DistanceRule:
    atom: str
    partners: tuple[str, ...]
    lower: float
    upper: float
    sigma: float
    symmetry_mates: bool


class GeometryChecks:
    """Admit a selected donor list when any member lies in its declared interval."""

    def __init__(self, settings):
        self.composition = settings.get("composition")
        self.min_contact = settings.get("min_contact")
        self.exclusions = {frozenset(pair) for pair in settings.get("contact_exclusions", [])}
        self.coordination = settings.get("coordination", [])
        for item in self.coordination:
            lo, hi = item["range"]
            if not lo < hi or item.get("inspect_to", hi) < hi:
                raise ValueError("coordination requires an increasing range and inspect_to at least its upper bound")
        self.rules = []
        for item in settings.get("distances", []):
            lower, upper = item["range"]
            if not lower < upper or item["atom"] in item["partners"]:
                raise ValueError("distance rules need an increasing range and distinct source/partner labels")
            self.rules.append(DistanceRule(item["atom"], tuple(item["partners"]), lower, upper,
                                           item.get("sigma", .10), item.get("symmetry_mates", False)))

    def _distances(self, crystal):
        sites = {atom.label: atom for atom in crystal.atoms if atom.occupancy > 0}
        for rule in self.rules:
            missing = {rule.atom, *rule.partners}.difference(sites)
            if missing:
                raise ValueError(f"distance rule needs occupied labels: {', '.join(sorted(missing))}")
            source = sites[rule.atom].frac
            candidates = []
            partners = []
            for label in rule.partners:
                atom = sites[label].frac
                positions = ([operation.apply_to_xyz(atom.tolist()) for operation in crystal.group.operations()]
                             if rule.symmetry_mates else [atom])
                candidates.extend(positions)
                partners.extend([label] * len(positions))
            displacement = minimum_image_displacement(np.asarray(candidates) - source, crystal.cell)
            all_distances = np.linalg.norm(displacement, axis=-1)
            violations = np.maximum(0., np.maximum(rule.lower - all_distances, all_distances - rule.upper))
            best = np.lexsort((abs(all_distances - (rule.lower + rule.upper) / 2), violations))[0]
            yield rule, partners[best], float(all_distances[best]), float(violations[best])

    def penalty(self, crystal):
        return sum((violation / rule.sigma) ** 2 for rule, _, _, violation in self._distances(crystal))

    def _contacts(self, expanded, cell):
        # Gemmi batches neighbour searches over the symmetry-expanded P1 sites.
        # A local clash check does not require a dense all-pairs array.
        structure = gemmi.Structure()
        structure.cell = cell.to_gemmi()
        structure.spacegroup_hm = "P 1"
        model, chain, residue = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
        residue.name = "PXRD"
        residue.seqid = gemmi.SeqId(1, " ")
        for site in expanded:
            atom = gemmi.Atom()
            atom.name = site.label or site.element
            atom.element = gemmi.Element(site.element)
            atom.pos = structure.cell.orthogonalize(gemmi.Fractional(*site.frac))
            atom.occ = site.occupancy
            residue.add_atom(atom)
        chain.add_residue(residue)
        model.add_chain(chain)
        structure.add_model(model)
        structure.setup_cell_images()
        search = gemmi.NeighborSearch(structure, self.min_contact).populate(include_h=True)
        for i, site in enumerate(expanded):
            origin = structure[0][0][0][i].pos
            for mark in search.find_atoms(origin, radius=self.min_contact):
                j = mark.atom_idx
                if j <= i or frozenset((site.label, expanded[j].label)) in self.exclusions:
                    continue
                distance = search.dist(origin, mark.pos)
                if distance < self.min_contact - 1e-7:
                    yield {"labels": [site.label, expanded[j].label], "distance_angstrom": float(distance)}

    def _coordination(self, crystal, expanded):
        cell = crystal.cell.to_gemmi()
        sites = {atom.label: atom for atom in crystal.atoms if atom.occupancy > 0}
        for item in self.coordination:
            center = item["center"]
            if center not in sites:
                raise ValueError(f"coordination needs occupied center label: {center}")
            origin = gemmi.Fractional(*sites[center].frac)
            lower, upper = item["range"]
            radius = item.get("inspect_to", upper)
            contacts = []
            for atom in expanded:
                if atom.element != item["element"]:
                    continue
                position = gemmi.Fractional(*atom.frac)
                for image in cell.find_nearest_pbc_images(origin, radius + 1e-7, position, 0):
                    distance = image.dist()
                    if atom.label == center and distance < 1e-7:
                        continue
                    contacts.append({"label": atom.label, "fractional_site": atom.frac.tolist(),
                                     "image": list(image.pbc_shift), "distance_angstrom": distance,
                                     "in_primary_range": lower - 1e-7 <= distance <= upper + 1e-7})
            counts = sum(contact["in_primary_range"] for contact in contacts)
            has_too_short = any(contact["distance_angstrom"] < lower - 1e-7 for contact in contacts)
            yield {"center": center, "element": item["element"], "expected": item["count"],
                   "count": counts, "range_angstrom": [lower, upper],
                   "passed": counts == item["count"] and not has_too_short,
                   "contacts": sorted(contacts, key=lambda contact: contact["distance_angstrom"])}

    def assess(self, crystal):
        expanded = [atom for atom in crystal.expanded_atoms() if atom.occupancy > 0]
        composition = Counter()
        for atom in expanded:
            composition[atom.element] += atom.occupancy
        issues = []
        if self.composition and (set(composition) != set(self.composition)
                                or any(abs(composition[k] - self.composition[k]) > .01 for k in composition)):
            issues.append("cell composition outside declared values")
        rules = []
        for rule, partner, distance, violation in self._distances(crystal):
            rules.append({"atom": rule.atom, "partner": partner, "distance_angstrom": distance,
                          "range_angstrom": [rule.lower, rule.upper], "passed": violation <= 1e-7})
        if any(not entry["passed"] for entry in rules):
            issues.append("distance rule outside declared interval")
        coordination = list(self._coordination(crystal, expanded))
        if any(not entry["passed"] for entry in coordination):
            issues.append("coordination count or primary bond range outside declared values")
        clashes = []
        if self.min_contact and len(expanded) >= 2:
            for clash in self._contacts(expanded, crystal.cell):
                clashes.append(clash)
                if len(clashes) == 25:
                    break
        if clashes:
            issues.append("nonbonded contact shorter than the declared limit")
        active = [name for name, configured in (("composition", self.composition), ("distances", self.rules),
                                                ("coordination", self.coordination), ("min_contact", self.min_contact))
                  if configured]
        return {"status": "failed" if issues else "passed" if active else "not_assessed", "checks": active,
                "issues": issues, "cell_composition": dict(composition), "distances": rules, "coordination": coordination,
                "min_contact_angstrom": self.min_contact, "clashes": clashes}
