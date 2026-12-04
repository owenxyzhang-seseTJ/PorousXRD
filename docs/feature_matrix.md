# Supported powder workflows

| Task | Native PorousXRD | GSAS-II bridge |
| --- | --- | --- |
| Constant-wavelength X-ray inputs | 2θ/intensity/ESD, calculation, candidate scoring | XYE plus modern `.instprm` in project mode |
| Cell search | Cubic, tetragonal, orthorhombic, hexagonal, monoclinic | Upstream Bravais indexing including triclinic |
| Given structural models | Whole-profile refinement, chemical checks, native Pawley-style baseline | Rietveld and Le Bail crosschecks with GPX and CIF export |
| Given rigid fragments | Multi-seed direct-space search, optional torsions and interval restraints | Selected CIFs can be evaluated with the upstream profile |
| Large libraries | NumPy and optional Numba fixed-physics CPU scoring | Selected candidates can enter a refinement recipe |
| Phasing experiments | P1 charge flipping from indexed scalar amplitudes | Upstream GUI and scripting capabilities depend on the original installation |

The native physical model uses isotropic elastic X-ray scattering, one wavelength, and a symmetric pseudo-Voigt peak profile. Native recovery tests do not cover anomalous scattering, TOF, neutron diffraction, magnetic structure, or a priori unknown chemical topology.
