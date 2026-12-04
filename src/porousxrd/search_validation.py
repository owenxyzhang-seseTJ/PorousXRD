"""Finite input and work limits for agent-facing structure-search tools.

The numerical Python interfaces remain available for explicit larger HPC jobs.
These guards bound common malformed-model and accidental work-explosion cases;
they do not promise a fixed wall-clock runtime.
"""
from __future__ import annotations
import math
from jsonschema import Draft202012Validator
import numpy as np

_number={"type":"number"}
_xyz={"type":"array","items":_number,"minItems":3,"maxItems":3}
_bounds={"type":"array","items":_number,"minItems":2,"maxItems":2}
_atom={"type":"object","additionalProperties":False,"required":["element","frac"],"properties":{
    "element":{"type":"string","minLength":1,"maxLength":3},"frac":_xyz,
    "occupancy":{"type":"number","minimum":0,"maximum":1},
    "u_iso":{"type":"number","minimum":0,"maximum":10},
    "label":{"type":"string","maxLength":128}}}
_torsion={"type":"object","additionalProperties":False,"required":["axis","rotating_indices"],"properties":{
    "axis":{"type":"array","items":{"type":"integer","minimum":0,"maximum":1999},"minItems":2,"maxItems":2,"uniqueItems":True},
    "rotating_indices":{"type":"array","items":{"type":"integer","minimum":0,"maximum":1999},"minItems":1,"maxItems":2000,"uniqueItems":True},
    "bounds":_bounds}}
_fragment={"type":"object","additionalProperties":False,"required":["elements","cartesian"],"properties":{
    "elements":{"type":"array","items":{"type":"string","minLength":1,"maxLength":3},"minItems":1,"maxItems":2000},
    "cartesian":{"type":"array","items":_xyz,"minItems":1,"maxItems":2000},
    "name":{"type":"string","maxLength":128},"occupancy":{"type":"number","exclusiveMinimum":0,"maximum":1},
    "u_iso":{"type":"number","minimum":0,"maximum":10},
    "torsions":{"type":"array","items":_torsion,"maxItems":32},"orientable":{"type":"boolean"},
    "translation_bounds":{"type":"array","items":_bounds,"minItems":3,"maxItems":3}}}
MODEL_SCHEMA={"type":"object","additionalProperties":False,"required":["cell","fragments"],"properties":{
    "cell":{"type":"object","additionalProperties":False,"required":["a","b","c"],"properties":{
        **{k:{"type":"number","exclusiveMinimum":0,"maximum":500} for k in ("a","b","c")},
        **{k:{"type":"number","exclusiveMinimum":0,"exclusiveMaximum":180} for k in ("alpha","beta","gamma")}}},
    "fragments":{"type":"array","items":_fragment,"minItems":1,"maxItems":20},
    "fixed_atoms":{"type":"array","items":_atom,"maxItems":2000},
    "spacegroup":{"type":"string","minLength":1,"maxLength":100},
    "fix_first_origin":{"type":"boolean"},"name":{"type":"string","maxLength":128}}}


def _require_finite(value):
    if isinstance(value,float) and not np.isfinite(value):
        raise ValueError('fragment model contains a nonfinite number')
    if isinstance(value,dict):
        for item in value.values():_require_finite(item)
    elif isinstance(value,(list,tuple)):
        for item in value:_require_finite(item)


def validate_fragment_spec(spec):
    Draft202012Validator(MODEL_SCHEMA).validate(spec)
    _require_finite(spec)
    count=sum(len(f['elements']) for f in spec['fragments'])+len(spec.get('fixed_atoms',[]))
    if count>2000:raise ValueError('2000 asymmetric-unit atom tool budget exceeded')
    from porousxrd.crystal import _spacegroup
    order=len(_spacegroup(spec.get('spacegroup','P 1')).operations())
    if count*order>20000:
        raise ValueError('20000 possible symmetry-expanded atom tool budget exceeded')
    return spec


def build_fragment_model(spec, cell=None):
    """Construct the same validated model for the solver and project workflow."""
    from porousxrd.crystal import Atom, Cell
    from porousxrd.search import FragmentModel, RigidFragment, Torsion

    spec = validate_fragment_spec(spec)
    fragments = []
    for source in spec['fragments']:
        settings = dict(source)
        settings['torsions'] = [Torsion(**term) for term in source.get('torsions', [])]
        fragments.append(RigidFragment(**settings))
    model = FragmentModel(cell or Cell(**spec['cell']), fragments, spec.get('spacegroup', 'P 1'),
                          [Atom(**atom) for atom in spec.get('fixed_atoms', [])],
                          spec.get('fix_first_origin', False), spec.get('name', 'candidate'))
    if len(model.bounds) > 120:
        raise ValueError('120-dimensional tool budget exceeded')
    return model


def validate_phase_budget(table,args):
    table=np.asarray(table)
    if table.ndim!=2 or table.shape[1]!=4 or len(table)<3:
        raise ValueError('amplitude text needs at least three h k l absolute_F rows')
    if len(table)>2_200_000:
        raise ValueError('2.2 million amplitude-row tool budget exceeded')
    if not np.all(np.isfinite(table)):
        raise ValueError('amplitude table must contain finite numbers')
    if 'grid_shape' in args:
        shape=tuple(args['grid_shape'])
    else:
        shape=tuple(int(max(9,2*np.max(np.abs(table[:,i]))+3)) for i in range(3))
    if any(n<3 or n>129 or n%2==0 for n in shape):
        raise ValueError('phase-retrieval tool requires odd grid dimensions between 3 and 129')
    work=math.prod(shape)*(args.get('n_iterations',1000)+args.get('cleanup_cycles',10))*args.get('n_starts',4)
    if work>500_000_000:
        raise ValueError('phase-retrieval tool budget exceeds 500 million voxel-iterations; reduce grid, cycles or starts')
    return {'grid_shape':list(shape),'voxel_iterations':int(work),'maximum_voxel_iterations':500_000_000}
