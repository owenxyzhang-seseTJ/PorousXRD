"""Typed, local tools for agent/CLI/MCP use; numerical work stays in Python."""
from __future__ import annotations
from pathlib import Path
from dataclasses import is_dataclass, asdict
from datetime import datetime, timezone
from time import perf_counter
import json
import uuid
import csv
import numpy as np
from jsonschema import Draft202012Validator
from porousxrd import __version__
from porousxrd.audit import DIGEST_ALGORITHM, audit_lock, audit_path, event_digest, file_digest, read_audit
from porousxrd.crystal import Instrument,Crystal,PowderData
from porousxrd.io import load_crystal,crystal_to_dict,write_pattern,write_cif
from porousxrd.index_pattern import INDEX_OPTIONS
from porousxrd.powder_input import PATTERN_OPTIONS, list_scans, pattern_instrument


def jsonable(value):
    if isinstance(value,Crystal): return crystal_to_dict(value)
    if isinstance(value,np.ndarray): return jsonable(value.tolist())
    if isinstance(value,(np.integer,np.floating,np.bool_)): return jsonable(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    if isinstance(value,Path): return str(value)
    if is_dataclass(value): return jsonable(asdict(value))
    if isinstance(value,dict): return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [jsonable(v) for v in value]
    if value is None or isinstance(value,(str,int,float,bool)): return value
    raise TypeError(f"cannot serialize {type(value).__name__}")


def save_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(jsonable(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    temporary=path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        temporary.write_text(payload,encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


_path={"type":"string","minLength":1,"maxLength":1024}
_instrument={"type":"object","additionalProperties":False,"properties":{
    "wavelength":{"type":"number","exclusiveMinimum":0,"maximum":10},
    "u":{"type":"number","minimum":-10,"maximum":10},
    "v":{"type":"number","minimum":-10,"maximum":10},
    "w":{"type":"number","minimum":-10,"maximum":10},
    "eta":{"type":"number","minimum":0,"maximum":1},
    "zero":{"type":"number","minimum":-1,"maximum":1}}}
_budget={"type":"integer","minimum":1,"maximum":2000}
_seed={"type":"integer","minimum":0,"maximum":2**32-1}
_groups={"type":"array","uniqueItems":True,"maxItems":12,"items":{"enum":["cell","cell_scale","zero","profile","atoms","u_iso","occupancy","instrument_u","instrument_v","instrument_w","instrument_eta"]}}
_threads={"type":"integer","minimum":1,"maximum":8}
_batch_size={"type":"integer","minimum":1,"maximum":256}
_batch_backend={"enum":["auto","numpy","numba"]}
_batch_engine={"enum":["reference","auto","numpy","numba"]}


def _tool(name,description,properties,required=()):
    return {"name":name,"description":description,"inputSchema":{"type":"object","properties":properties,
        "required":list(required),"additionalProperties":False}}


TOOLS=[
_tool('inspect','Inspect a powder file, list its scans and axes, or inspect a selected profile and optional CIF.',
      {'data':_path,'cif':_path,'list_scans':{'type':'boolean'},**PATTERN_OPTIONS},('data',)),
_tool('simulate','Compute an explicitly specified monochromatic X-ray powder pattern.',
      {'cif':_path,'instrument':_instrument,'start':{'type':'number','exclusiveMinimum':0,'maximum':170},
       'stop':{'type':'number','exclusiveMinimum':0,'exclusiveMaximum':180},
       'points':{'type':'integer','minimum':10,'maximum':50000},
       'scale':{'type':'number','exclusiveMinimum':0},'background':{'type':'number','minimum':0}},('cif',)),
_tool('refine','Refine crystal and instrument parameters; return fit, uncertainty, diagnostics and CIF.',
      {'data':_path,'cif':_path,'cifs':{'type':'array','items':_path,'minItems':1,'maxItems':8},**PATTERN_OPTIONS,
       'instrument':_instrument,'parameters':_groups,'background_degree':{'type':'integer','minimum':0,'maximum':12},
       'max_nfev':_budget,'absolute_sigma':{'type':'boolean'},'likelihood':{'enum':['gaussian','poisson']},'loss':{'enum':['linear','soft_l1']}},('data',)),
_tool('index','Generate bounded crystal-cell candidates from an explicit calibrated peak list.',
      {'two_theta':{'type':'array','items':{'type':'number'},'minItems':3,'maxItems':80},
       'wavelength':{'type':'number','exclusiveMinimum':0,'maximum':10},
       'systems':{'type':'array','items':{'enum':['cubic','tetragonal','orthorhombic','hexagonal','monoclinic']},'minItems':1,'maxItems':5},
       'centerings':{'type':'array','items':{'enum':['P','I','F','A','B','C','R']},'minItems':1,'maxItems':7},
       'length_bounds':{'type':'array','items':{'type':'number','minimum':1,'maximum':150},'minItems':2,'maxItems':2},
       'maxiter':_budget,'seed':_seed,'keep':{'type':'integer','minimum':1,'maximum':30},
       'allowed_impurities':{'type':'integer','minimum':0,'maximum':10}},('two_theta','wavelength')),
_tool('index_pattern', 'Find powder peaks and index them with the native or GSAS-II backend. Return competing unit cells.',
      {'data':_path,'instrument':dict(_instrument,required=['wavelength']),'options':INDEX_OPTIONS,
       **PATTERN_OPTIONS},('data','instrument')),
_tool('workflow', 'Run a powder project with indexing, declared structural hypotheses, geometry gates and optional GSAS-II refinement.',
      {'config':_path},('config',)),
_tool('solve','Known-cell known-fragment direct-space search; returns competing structures, not a uniqueness certificate.',
      {'data':_path,'model':_path,'instrument':_instrument,'maxiter':_budget,'seed':_seed,**PATTERN_OPTIONS,
       'n_initial':{'type':'integer','minimum':8,'maximum':4096},'keep':{'type':'integer','minimum':1,'maximum':20},
       'max_evaluations':{'type':'integer','minimum':100,'maximum':200000},
       'batch_engine':_batch_engine,'threads':_threads,'batch_size':_batch_size},('data','model')),
_tool('extract','Extract fixed-cell intensity groups and disclose exact/near powder overlaps.',
      {'data':_path,'cif':_path,'instrument':_instrument,'method':{'enum':['pawley','multiplicative']},
       'maxiter':_budget,**PATTERN_OPTIONS},('data','cif')),
_tool('phase_retrieve','P1 charge-flipping experiment from indexed amplitudes; does not resolve powder overlap automatically.',
      {'amplitudes':_path,'grid_shape':{'type':'array','items':{'type':'integer','minimum':3,'maximum':129},'minItems':3,'maxItems':3},
       'n_iterations':_budget,'n_starts':{'type':'integer','minimum':1,'maximum':16},
       'delta_sigma':{'type':'number','exclusiveMinimum':0,'maximum':5},'seed':_seed,
       'f000':{'type':'number','minimum':0},'cleanup_cycles':{'type':'integer','minimum':0,'maximum':1000}},('amplitudes',)),
_tool('screen','Filter CIF candidates by peak positions then compare whole-profile refinements on all raw observations.',
      {'data':_path,'cifs':{'type':'array','items':_path,'minItems':1,'maxItems':200},'instrument':_instrument,**PATTERN_OPTIONS,
       'keep':{'type':'integer','minimum':1,'maximum':20},'max_nfev':_budget},('data','cifs')),
_tool('screen_batch','Rank fixed CIF structures and fixed instrument parameters with a Gaussian score; fit only nonnegative scale and unconstrained Chebyshev background.',
      {'data':_path,'cifs':{'type':'array','items':_path,'minItems':1,'maxItems':2000},**PATTERN_OPTIONS,
       'instrument':_instrument,'keep':{'type':'integer','minimum':1,'maximum':100},
       'backend':_batch_backend,'threads':_threads,'batch_size':_batch_size,
       'projection':{'enum':['auto','profile','gram']},
       'background_degree':{'type':'integer','minimum':0,'maximum':12}},('data','cifs')),
_tool('backend_status','Probe the configured GSAS-II backend using real compiled-module/project operations.',{}),
_tool('gsasii_recipe','Execute an allowlisted GSAS-II JSON refinement recipe with outputs in this run directory.',{'recipe':_path},('recipe',))
]
TOOL_MAP={t['name']:t for t in TOOLS}


class ToolRunner:
    def __init__(self,workspace,*,gsasii_source=None):
        self.workspace=Path(workspace).resolve(); self.workspace.mkdir(parents=True,exist_ok=True)
        self.gsasii_source=gsasii_source
        self.runs=self.workspace/'runs'; self.runs.mkdir(exist_ok=True)
        self.audit_path=audit_path(self.workspace)

    def path(self,value):
        p=Path(value); p=p if p.is_absolute() else self.workspace/p
        p=p.resolve()
        if not p.is_relative_to(self.workspace): raise ValueError('path escapes the configured workspace')
        if not p.is_file(): raise FileNotFoundError(str(p))
        if p.stat().st_size>256*1024*1024: raise ValueError('input exceeds 256 MiB guard')
        return p

    def _resolve_gsasii_recipe(self, recipe_path):
        """Validate recipe data and resolve/hash every nested local input.

        Inputs are workspace-relative; adapter outputs remain run-relative.
        This runs before creating or mutating an upstream project.
        """
        from porousxrd.compatibility import validate_recipe
        recipe=validate_recipe(json.loads(self.path(recipe_path).read_text(encoding='utf-8')))
        inputs={}
        def resolve(value):
            path=self.path(value)
            inputs[str(path.relative_to(self.workspace))]=file_digest(path)
            return str(path)
        if recipe.get('project'):
            recipe['project']=resolve(recipe['project'])
        for histogram in recipe.get('histograms',[]):
            histogram['datafile']=resolve(histogram['datafile'])
            if isinstance(histogram.get('iparams'),str):
                histogram['iparams']=resolve(histogram['iparams'])
        for phase in recipe.get('phases',[]):
            if phase.get('phasefile'):
                phase['phasefile']=resolve(phase['phasefile'])
        return recipe,inputs

    def verify_audit(self):
        with audit_lock(self.audit_path):
            return read_audit(self.audit_path)

    def _audit(self,event):
        with audit_lock(self.audit_path):
            _,previous=read_audit(self.audit_path)
            entry=jsonable(dict(event,previous_hash=previous,version=__version__,
                                digest_algorithm=DIGEST_ALGORITHM,utc=datetime.now(timezone.utc).isoformat()))
            with self.audit_path.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(dict(entry,hash=event_digest(entry)),ensure_ascii=False,allow_nan=False)+'\n')

    def execute(self,name,arguments):
        start=perf_counter(); run_id=f'{name}_{uuid.uuid4().hex[:10]}'
        event={'id':run_id,'tool':name,'arguments':arguments,'input_digests':{}}
        try:
            if name not in TOOL_MAP: raise ValueError(f'unknown tool {name!r}')
            Draft202012Validator(TOOL_MAP[name]['inputSchema']).validate(arguments)
            for k in ('data','cif','model','amplitudes','recipe'):
                if k in arguments: event['input_digests'][arguments[k]]=file_digest(self.path(arguments[k]))
            for item in arguments.get('cifs',[]): event['input_digests'][item]=file_digest(self.path(item))
            prepared_gsasii_recipe=None
            prepared_project=None
            if name=='gsasii_recipe':
                prepared_gsasii_recipe,nested_inputs=self._resolve_gsasii_recipe(arguments['recipe'])
                event['input_digests'].update(nested_inputs)
            if name=='workflow':
                from porousxrd.workflow import load_project

                config=self.path(arguments['config'])
                prepared_project=load_project(config,self.path)
                event['input_digests'][arguments['config']]=file_digest(config)
                event['input_digests'].update({name:file_digest(path) for name,path in prepared_project.inputs.items()})
            out=self.runs/run_id; out.mkdir()
            result=self._execute(name,arguments,out,prepared_gsasii_recipe=prepared_gsasii_recipe,
                                 prepared_project=prepared_project)
            result=jsonable(dict(result,run_id=run_id))
            result_path=save_json(out/'result.json',result)
            event.update(status='completed',elapsed_seconds=perf_counter()-start,
                         result_digest=file_digest(result_path),result_path=str(result_path.relative_to(self.workspace)))
            self._audit(event)
            return dict(result,result_file=str(result_path))
        except Exception as exc:
            event.update(status='failed',elapsed_seconds=perf_counter()-start,error=f'{type(exc).__name__}: {exc}')
            self._audit(event)
            raise

    def _execute(self,name,args,out,prepared_gsasii_recipe=None,prepared_project=None):
        if name=='backend_status':
            from porousxrd.compatibility import probe_gsasii
            return probe_gsasii(self.gsasii_source).to_dict()
        if name=='gsasii_recipe':
            from porousxrd.compatibility import GSASIIAdapter
            recipe=prepared_gsasii_recipe
            if recipe is None:
                recipe,_=self._resolve_gsasii_recipe(args['recipe'])
            return GSASIIAdapter(self.gsasii_source).execute_recipe(recipe,out)
        if name=='index':
            from porousxrd.indexing import index_peaks
            candidates=index_peaks(**args)
            return {'candidates':[c.to_dict() for c in candidates],'unique_indexing_proven':False}
        if name=='index_pattern':
            from porousxrd.index_pattern import index_pattern
            from porousxrd.workflow import load_data, write_index_artifacts

            data=load_data(self.path(args['data']),args)
            inst=pattern_instrument(data,args['instrument'])
            result=index_pattern(data,inst,args.get('options'),gsasii_source=self.gsasii_source)
            result['input_data']=dict(data.metadata,model_wavelength_angstrom=inst.wavelength)
            write_index_artifacts(result,out)
            return result
        if name=='workflow':
            from porousxrd.workflow import load_project, run_project

            project=prepared_project or load_project(self.path(args['config']),self.path)
            return run_project(project,out,gsasii_source=self.gsasii_source)
        if name=='phase_retrieve':
            from porousxrd.phase_retrieval import charge_flip,density_peaks
            data=np.loadtxt(self.path(args['amplitudes']),comments='#',ndmin=2)
            from porousxrd.search_validation import validate_phase_budget
            budget=validate_phase_budget(data,args)
            kw={k:v for k,v in args.items() if k!='amplitudes'}
            results=charge_flip(data[:,:3],data[:,3],**kw)
            np.save(out/'density.npy',results[0].density)
            return {'candidates':[r.to_dict() for r in results],'density_file':str(out/'density.npy'),
                    'density_peaks':density_peaks(results[0].density),'unique_structure_proven':False,'work_budget':budget}
        crystal=load_crystal(self.path(args['cif'])) if 'cif' in args else None
        if name=='simulate':
            from porousxrd.diffraction import calculate_pattern
            inst=Instrument(**args.get('instrument',{}))
            x=np.linspace(args.get('start',3.),args.get('stop',60.),args.get('points',4000))
            y=calculate_pattern(crystal,x,inst,args.get('scale',1.),args.get('background',0.))
            data=PowderData(x,y,metadata={'origin':'synthetic forward calculation'})
            write_pattern(out/'simulated.xye',data)
            return {'data':str(out/'simulated.xye'),'crystal':crystal_to_dict(crystal),'origin':'synthetic forward calculation'}
        from porousxrd.workflow import load_data

        data_path=self.path(args['data'])
        if name=='inspect' and args.get('list_scans'):
            if 'scan' in args:
                raise ValueError('Use list_scans to list all scans or scan to inspect one.')
            scans=list_scans(data_path,input_format=args.get('input_format','auto'),
                             delimiter=',' if args.get('separator')=='comma' else None)
            result={'scan_count':len(scans),'scans':scans}
            if crystal is not None: result['crystal']=crystal_to_dict(crystal)
            return result
        data=load_data(data_path,args)
        if name=='inspect':
            from porousxrd.indexing import extract_peaks
            peaks,meta=extract_peaks(data)
            result={'n_points':len(data.two_theta),'range_degrees':[data.two_theta[0],data.two_theta[-1]],
                    'intensity_range':[data.intensity.min(),data.intensity.max()],
                    'negative_observations':int(np.sum(data.intensity<0)),
                    'sigma_metadata':data.metadata,'detected_peaks':peaks,
                    'median_step_degrees':np.median(np.diff(data.two_theta)),'preprocessing':data.metadata['processing']}
            if crystal is not None: result['crystal']=crystal_to_dict(crystal)
            return result
        inst=pattern_instrument(data,args.get('instrument',{}))
        input_data=dict(data.metadata,model_wavelength_angstrom=inst.wavelength)
        if name=='refine':
            from porousxrd.refinement import Refiner
            if ('cif' in args)==('cifs' in args): raise ValueError('provide exactly one of cif or cifs')
            crystals=crystal if crystal is not None else [load_crystal(self.path(p)) for p in args['cifs']]
            fit=Refiner(data,crystals,inst,args.get('background_degree',3)).fit(
                parameters=args.get('parameters',('cell','zero','profile')),max_nfev=args.get('max_nfev',120),
                likelihood=args.get('likelihood','gaussian'),loss=args.get('loss','linear'),absolute_sigma=args.get('absolute_sigma',False))
            write_pattern(out/'fit.xye',data,fit.calculated)
            cifs=[]
            for i,c in enumerate(fit.crystals):
                path=out/f'phase_{i}.cif'; write_cif(c,path); cifs.append(str(path))
            return {'metrics':fit.metrics,'diagnostics':fit.diagnostics,'success':fit.success,'message':fit.message,
                    'instrument':asdict(fit.instrument),'parameters':dict(zip(fit.parameter_names,fit.parameter_values)),
                    'standard_errors':dict(zip(fit.parameter_names,fit.standard_errors)),
                    'covariance':fit.covariance,'coefficients':fit.coefficients,
                    'crystals':[crystal_to_dict(c) for c in fit.crystals],
                    'cifs':cifs,'pattern':str(out/'fit.xye'),'elapsed_seconds':fit.elapsed_seconds,'history':fit.history,
                    'input_data':input_data}
        if name=='extract':
            from porousxrd.extraction import extract_intensities
            fit=extract_intensities(data,crystal.cell,crystal.spacegroup,inst,method=args.get('method','pawley'),maxiter=args.get('maxiter',500))
            write_pattern(out/'extracted.xye',data,fit.calculated)
            return {'metrics':fit.metrics,'diagnostics':fit.diagnostics,'hkl':fit.reflections.hkl,
                    'groups':fit.groups,'group_intensities':fit.group_intensities,'pattern':str(out/'extracted.xye'),
                    'input_data':input_data}
        if name=='solve':
            from porousxrd.search import solve_structure
            from porousxrd.search_validation import build_fragment_model

            model=build_fragment_model(json.loads(self.path(args['model']).read_text(encoding='utf-8')))
            kw={k:args[k] for k in ('seed','maxiter','n_initial','keep','max_evaluations',
                                  'batch_engine','threads','batch_size') if k in args}
            kw.setdefault('max_evaluations',20000)
            kw.setdefault('batch_engine','reference')
            kw.setdefault('threads',1)
            kw.setdefault('batch_size',128)
            candidates=solve_structure(data,model,inst,**kw)
            results=[]
            for i,c in enumerate(candidates):
                path=out/f'candidate_{i}.cif'
                write_cif(c.metadata['crystal'] if 'crystal' in c.metadata else model.decode(c.parameters),path)
                result=c.to_dict(); result['cif']=str(path);results.append(result)
            return {'candidates':results,'problem':'known-cell known-fragment search','unique_structure_proven':False,
                    'optimizer_max_full_evaluations':kw['max_evaluations'],
                    'batch_engine_requested':kw['batch_engine'],'threads_requested':kw['threads'],
                    'batch_size_requested':kw['batch_size'],'input_data':input_data}
        if name=='screen_batch':
            from porousxrd.batch import rank_fixed_candidates
            crystals=[load_crystal(self.path(p)) for p in args['cifs']]
            degree=args.get('background_degree',3)
            ranked,metadata=rank_fixed_candidates(
                data,crystals,inst,keep=args.get('keep',8),backend=args.get('backend','auto'),
                threads=args.get('threads',1),projection=args.get('projection','auto'),
                batch_size=args.get('batch_size',128),background_degree=degree)
            scores=np.asarray(metadata['all_scores'],dtype=float)
            if scores.shape!=(len(crystals),) or not np.all(np.isfinite(scores)):
                raise ValueError('batch scorer must return one finite score for each input CIF')
            best_score=float(np.min(scores))
            scores_path=out/'scores.csv'
            with scores_path.open('w',encoding='utf-8',newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(['index','cif','name','chi_squared','delta_chi_squared'])
                for index,(path,model,score) in enumerate(zip(args['cifs'],crystals,scores)):
                    writer.writerow([index,path,model.name,float(score),float(score-best_score)])
            candidates=[]
            for record in ranked:
                record=dict(record)
                index=int(record['index'])
                if not 0<=index<len(crystals):
                    raise ValueError('batch scorer returned an invalid candidate index')
                record['cif']=args['cifs'][index]
                candidates.append(record)
            return {'candidates':candidates,'screening':metadata,'scores_file':str(scores_path),
                    'total_candidates':len(crystals),'returned_candidates':len(candidates),
                    'problem':'fixed-cell and fixed-instrument Gaussian candidate ranking',
                    'ranking_scope':{'likelihood':'Gaussian with fixed pointwise sigma',
                        'sigma_source':data.metadata.get('sigma_source','supplied input sigma column'),
                        'cell':'fixed per candidate','instrument':'fixed',
                        'scale':'fitted nonnegative',
                        'background':'fitted unconstrained Chebyshev',
                        'background_degree':degree,'structure_relaxation':False},
                    'unique_structure_proven':False,'input_data':input_data}
        if name=='screen':
            from porousxrd.screening import screen_candidates
            crystals=[load_crystal(self.path(p)) for p in args['cifs']]
            candidates,meta=screen_candidates(data,crystals,inst,keep=args.get('keep',8),max_nfev=args.get('max_nfev',60))
            return {'candidates':[{'name':c.name,'bic':c.bic,'delta_bic':c.delta_bic,'metrics':c.result.metrics,
                                  'diagnostics':c.result.diagnostics,'crystal':crystal_to_dict(c.result.crystal)} for c in candidates],
                    'screening':meta,'input_data':input_data}
        raise ValueError('unimplemented tool')
