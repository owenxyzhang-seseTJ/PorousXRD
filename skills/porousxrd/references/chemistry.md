# Chemical structure and search scheduling

## Evidence before geometry optimization

Use the reported composition, relevant CIF and known ligand structures to define each hypothesis. Track the formula and charge per chemical unit and its count per conventional cell. Include adsorbate loading, alternate sites, and proton or solvent changes only where supported. Record the assumed identities and occupancies when powder data leave them unresolved.

Audit each whole ligand's atom list and covalent graph. Apply the crystallographic symmetry and periodic image shifts before connecting atoms. Two donors sharing a label can be distinct periodic neighbors. Two equally close atoms can represent alternative occupancies. Keep these cases explicit in the structure model.

For each metal, record the primary donors, allowed bond intervals, expected element counts, and secondary contacts. Set element- and coordination-specific ranges from the known chemistry. Close contact and valence screens are separate evidence. A close contact alone cannot establish protonation, valence or a new bond.

## Project checks

- `geometry.composition` verifies occupancy-weighted element counts in the conventional cell.
- `geometry.distances` checks a declared atom or donor assignment. Use a single partner for an identified covalent bond and a list for genuinely equivalent donors. With `symmetry_mates` enabled, the partner orbit is searched as well as its periodic images.
- `geometry.coordination` counts every occupied periodic donor image in the specified range. Its `inspect_to` cutoff can also list more distant contacts for review. Counts refer to modeled sites, so an explicitly split site needs a physically consistent occupancy model first.
- `geometry.min_contact` screens short distances. Declare `contact_exclusions` only for established mutually exclusive pairs.
- `quality.require_geometry` prevents a model with missing required checks from being promoted. Use `composition`, `distances`, `coordination`, and `min_contact` as applicable to the claim. Passing these checks supports the declared geometry. Valence, ligand completeness and alternative topologies still need chemical review.

For a material with two known primary O donors, a reviewed coordination declaration can look like this.

```json
{"center":"Zn1","element":"O","count":2,"range":[1.8,2.35],"inspect_to":2.8}
```

After GSAS-II refinement, compare the exported CIF with the native candidate. Check any remapped labels by atom identity and periodic position, then rerun the distances and coordination assessment. Keep a chemistry failure in the candidate ledger even when its profile fit improves.
