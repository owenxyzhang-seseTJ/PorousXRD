"""Explicit, round-trippable CIF, JSON and whitespace powder-pattern I/O."""
from __future__ import annotations
from pathlib import Path
import json
import re
import warnings
import numpy as np
from porousxrd.crystal import Cell, Atom, Crystal, PowderData, _gemmi


def crystal_to_dict(crystal):
    return {'schema_version': 1, 'name': crystal.name,
            'cell': dict(zip(('a','b','c','alpha','beta','gamma'), crystal.cell.parameters)),
            'spacegroup': crystal.spacegroup,
            'atoms': [{'element': a.element, 'frac': a.frac.tolist(), 'occupancy': float(a.occupancy),
                       'u_iso': float(a.u_iso), 'label': a.label} for a in crystal.atoms],
            'metadata': crystal.metadata}


def crystal_from_dict(data):
    if data.get('schema_version', 1) != 1:
        raise ValueError("Unsupported crystal JSON schema version.")
    return Crystal(Cell(**data['cell']), [Atom(**a) for a in data['atoms']],
                   data.get('spacegroup', 'P 1'), data.get('name', ''), data.get('metadata', {}))


def to_gemmi(crystal):
    """Build a SmallStructure retaining physical chemical occupancies."""
    gemmi = _gemmi()
    crystal.validate()
    st = gemmi.SmallStructure()
    # CIF data-block identifiers cannot contain whitespace. Keep the human name
    # separately in a quoted CIF value when exporting.
    st.name = re.sub(r'[^A-Za-z0-9_.-]', '_', crystal.name or 'porousxrd')[:120]
    st.cell = crystal.cell.to_gemmi()
    st.spacegroup_hm = crystal.group.xhm()
    st.spacegroup_hall = crystal.group.hall
    st.spacegroup_number = crystal.group.number
    st.symops = [op.triplet() for op in crystal.group.operations()]
    st.determine_and_set_spacegroup('SH2')
    st.setup_cell_images()
    for i, atom in enumerate(crystal.atoms):
        site = gemmi.SmallStructure.Site()
        site.label = atom.label or f'{atom.element}{i+1}'
        site.element = gemmi.Element(atom.element)
        site.type_symbol = atom.element
        site.fract = gemmi.Fractional(*atom.frac)
        site.occ = atom.occupancy
        site.u_iso = atom.u_iso
        st.add_site(site)
    return st


def read_cif(path, block=None, allow_anisotropic_to_isotropic=False):
    """Read an explicitly identified small-molecule CIF data block.

    Anisotropic ADPs are rejected by default. The opt-in approximation requires
    an explicitly supplied Uiso/Ueq or Biso/Beq in the CIF atom-site loop and logs
    the approximation in metadata. Nonstandard unrecognized origin settings and
    contradictory space-group metadata are rejected rather than silently reset.
    """
    gemmi = _gemmi()
    doc = gemmi.cif.read(str(path))
    candidates = [b for b in doc if b.find_value('_cell_length_a') is not None]
    if block is None:
        if len(candidates) != 1:
            raise ValueError(f"CIF contains {len(candidates)} structure blocks; specify block explicitly.")
        selected = candidates[0]
    elif isinstance(block, int):
        selected = doc[block]
    else:
        selected = doc.find_block(str(block))
        if selected is None:
            raise ValueError(f"CIF block {block!r} not found.")
    small = gemmi.make_small_structure_from_block(selected)
    discrepancy = small.check_spacegroup()
    if discrepancy:
        raise ValueError(f"Inconsistent CIF symmetry metadata: {discrepancy.strip()}")
    if small.spacegroup is None:
        raise ValueError("CIF has no recognized tabulated space-group setting; supply a standardized CIF or use GSAS-II.")
    anisotropic = [s.label for s in small.sites if s.aniso.nonzero()]
    if anisotropic and not allow_anisotropic_to_isotropic:
        raise ValueError("Native kernel supports isotropic ADPs; anisotropic CIF requires GSAS-II or explicit isotropic approximation.")
    if anisotropic:
        has_iso = any(len(selected.find_values(tag)) for tag in ('_atom_site_U_iso_or_equiv','_atom_site_B_iso_or_equiv'))
        if not has_iso:
            raise ValueError("Anisotropic-to-isotropic approximation requires explicit Ueq or Beq values in the CIF.")
        warnings.warn("Using CIF Uiso/Ueq instead of anisotropic tensors by explicit request.", UserWarning, stacklevel=2)
    atoms = [Atom(s.element.name, [s.fract.x, s.fract.y, s.fract.z], s.occ, s.u_iso, s.label) for s in small.sites]
    metadata = {'source': str(Path(path).resolve()), 'cif_block': selected.name,
                'form_factors': 'neutral IT92', 'anisotropic_approximated': anisotropic}
    charges = {s.label: s.charge for s in small.sites if s.charge}
    if charges:
        metadata['formal_charges_in_source'] = charges
        metadata['charge_note'] = 'Neutral elastic form factors used; formal charge is not used as f0 charge state.'
    return Crystal(Cell(*small.cell.parameters), atoms, small.spacegroup.xhm(), selected.name, metadata)


def write_cif(crystal, path):
    """Write chemical occupancy, Uiso and the exact tabulated symmetry setting."""
    if isinstance(crystal, (str, Path)) and isinstance(path, Crystal):
        # Permit the conventional write(path, value) order without ambiguity.
        crystal, path = path, crystal
    st = to_gemmi(crystal)
    block = st.make_cif_block()
    if crystal.name:
        block.set_pair('_chemical_name_common', _gemmi().cif.quote(crystal.name))
    block.set_pair('_audit_creation_method', "'PorousXRD native isotropic elastic X-ray model'")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(block.as_string(), encoding='utf-8')
    return Path(path)


def load_crystal(path, **kwargs):
    p = Path(path)
    if p.suffix.lower() == '.json':
        return crystal_from_dict(json.loads(p.read_text(encoding='utf-8')))
    return read_cif(p, **kwargs)


def save_crystal(crystal, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == '.json':
        p.write_text(json.dumps(crystal_to_dict(crystal), indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        return p
    return write_cif(crystal, p)


def read_pattern(path, *, delimiter=None, skiprows=0, sigma_column=2):
    """Read x y [sigma] text, preserving raw intensities and their supplied sigma.

    Columns are zero-based. Prefix textual headers with '#', or set skiprows.
    A missing third column uses the documented counting approximation; supplied
    variance, weight or intensity-normalization columns are never guessed.
    """
    a = np.loadtxt(path, comments='#', delimiter=delimiter, skiprows=skiprows, ndmin=2)
    if a.shape[1] < 2:
        raise ValueError("Powder input needs at least two columns: 2theta and intensity.")
    sigma = a[:, sigma_column] if sigma_column is not None and a.shape[1] > sigma_column else None
    return PowderData(a[:, 0], a[:, 1], sigma,
                      {'source': str(Path(path).resolve()), 'angle_unit': 'degree',
                       'x_axis': '2theta', 'processing': 'none'})


def write_pattern(path, data, calculated=None):
    if isinstance(path, PowderData):
        path, data = data, path
    columns = [data.two_theta, data.intensity, data.sigma]
    header = 'two_theta_deg intensity sigma'
    if calculated is not None:
        calculated = np.asarray(calculated, dtype=float)
        if calculated.shape != data.two_theta.shape or not np.all(np.isfinite(calculated)):
            raise ValueError("Calculated profile must be finite and match data shape.")
        columns += [calculated, data.intensity-calculated]
        header += ' calculated observed_minus_calculated'
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(p, np.column_stack(columns), fmt='%.10g', header=header)
    return p


read_xy = read_pattern
write_xy = write_pattern
