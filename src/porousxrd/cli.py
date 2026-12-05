"""Command-line entry point for numerical tools, policies and GSAS-II bridge."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from porousxrd import __version__
from porousxrd.api import ToolRunner,jsonable
from porousxrd.agent import AgentSession


def _pattern_options(parser):
    parser.add_argument('--scan',type=int,help='One-based scan number. Use inspect --list-scans to list scans.')
    parser.add_argument('--input-format',choices=['auto','text'],help='Use text for a verified numeric export.')
    parser.add_argument('--uniform-weights',action='store_true')
    parser.add_argument('--comma',action='store_true',help='Read comma-separated text with any extension.')
    parser.add_argument('--fit-limits',nargs=2,type=float,metavar=('MIN','MAX'))


def _pattern_settings(args):
    settings={key:getattr(args,key) for key in ('scan','input_format','fit_limits') if getattr(args,key) is not None}
    if args.uniform_weights:
        settings['weights']='uniform'
    if args.comma:
        settings['separator']='comma'
    return settings


def main(argv=None):
    p=argparse.ArgumentParser(description=f'PorousXRD {__version__}: PXRD numerical tools and agent interface')
    p.add_argument('--version', action='version', version=__version__)
    p.add_argument('--workspace',default='.',help='Root for inputs, immutable run outputs and audit log')
    p.add_argument('--gsasii-source',help='Trusted installed GSAS-II source directory')
    sub=p.add_subparsers(dest='command',required=True)
    call=sub.add_parser('call',help='Call any typed tool with JSON arguments');call.add_argument('tool');call.add_argument('arguments',help='JSON text or @path-to-json')
    inspect=sub.add_parser('inspect');inspect.add_argument('data');inspect.add_argument('--cif')
    inspect.add_argument('--list-scans',action='store_true',help='List scans, declared axes, and wavelengths.')
    sim=sub.add_parser('simulate');sim.add_argument('cif');sim.add_argument('--wavelength',type=float,default=1.5406);sim.add_argument('--start',type=float,default=3);sim.add_argument('--stop',type=float,default=60);sim.add_argument('--points',type=int,default=4000)
    ref=sub.add_parser('refine');ref.add_argument('data');ref.add_argument('cif');ref.add_argument('--wavelength',type=float);ref.add_argument('--parameters',nargs='*',default=['cell','zero','profile']);ref.add_argument('--max-nfev',type=int,default=120);ref.add_argument('--likelihood',choices=['gaussian','poisson'],default='gaussian')
    idx=sub.add_parser('index');idx.add_argument('peaks',help='JSON array of calibrated 2theta values');idx.add_argument('--wavelength',required=True,type=float);idx.add_argument('--systems',nargs='+',default=['cubic','tetragonal']);idx.add_argument('--seed',type=int,default=0)
    measured=sub.add_parser('index-pattern',help='Index a measured powder profile with GSAS-II or the native solver')
    measured.add_argument('data')
    measured.add_argument('--wavelength',required=True,type=float)
    measured.add_argument('--zero',type=float,default=0.)
    measured.add_argument('--backend',choices=['auto','gsasii','native'])
    measured.add_argument('--systems',nargs='+')
    measured.add_argument('--centerings',nargs='+')
    measured.add_argument('--volume-bounds',nargs=2,type=float,metavar=('MIN','MAX'))
    measured.add_argument('--length-bounds',nargs=2,type=float,metavar=('MIN','MAX'))
    measured.add_argument('--prominence',type=float)
    measured.add_argument('--options',help='Workspace-local JSON file with additional index settings')
    workflow=sub.add_parser('workflow',help='Index, fit and validate a complete powder project')
    workflow.add_argument('config',help='Workspace-local powder project JSON file')
    sub.add_parser('demo',help='Create an explicitly synthetic example in the workspace')
    sol=sub.add_parser('solve');sol.add_argument('data');sol.add_argument('model');sol.add_argument('--wavelength',type=float);sol.add_argument('--seed',type=int,default=0);sol.add_argument('--maxiter',type=int,default=100)
    sol.add_argument('--batch-engine',choices=['reference','auto','numpy','numba'],default='reference',
                     help='reference preserves the original search; batch engines use deferred DE updates')
    sol.add_argument('--threads',type=int,default=1)
    sol.add_argument('--batch-size',type=int,default=128)
    batch=sub.add_parser('screen-batch',help='Rank fixed CIFs; fit nonnegative scale and unconstrained Chebyshev background only')
    batch.add_argument('data');batch.add_argument('cifs',nargs='+')
    batch.add_argument('--backend',choices=['auto','numpy','numba'],default='auto')
    batch.add_argument('--threads',type=int,default=1)
    batch.add_argument('--batch-size',type=int,default=128)
    batch.add_argument('--keep',type=int,default=8)
    batch.add_argument('--wavelength',type=float)
    batch.add_argument('--projection',choices=['auto','profile','gram'],default='auto')
    batch.add_argument('--background-degree',type=int,default=3)
    ag=sub.add_parser('agent');ag.add_argument('data');ag.add_argument('cif');ag.add_argument('--wavelength',type=float);ag.add_argument('--release-atoms',action='store_true');ag.add_argument('--cell-mode',choices=['cell','cell_scale'],default='cell');ag.add_argument('--max-nfev',type=int,default=120)
    for parser in (inspect, ref, measured, sol, batch, ag):
        _pattern_options(parser)
    plan=sub.add_parser('plan');plan.add_argument('plan_file')
    sub.add_parser('backend-status')
    sub.add_parser('verify-audit')
    schema=sub.add_parser('schema')
    args=p.parse_args(argv)
    pattern=_pattern_settings(args) if hasattr(args,'scan') else {}
    wavelength=getattr(args,'wavelength',None)
    instrument={'wavelength':wavelength} if wavelength is not None else {}
    try:
        if args.command=='schema':
            from porousxrd.api import TOOLS
            from porousxrd.workflow import PROJECT_SCHEMA

            result={'tools':TOOLS,'workflow_project':PROJECT_SCHEMA}
        elif args.command=='demo':
            from porousxrd.demo import make_demo

            result=make_demo(args.workspace)
        else:
            runner=ToolRunner(args.workspace,gsasii_source=args.gsasii_source)
            if args.command=='call':
                text=Path(args.arguments[1:]).read_text() if args.arguments.startswith('@') else args.arguments
                with redirect_stdout(sys.stderr):
                    result=runner.execute(args.tool,json.loads(text))
            elif args.command=='backend-status': result=runner.execute('backend_status',{})
            elif args.command=='verify-audit':
                count,digest=runner.verify_audit();result={'records':count,'last_hash':digest,'valid':True}
            elif args.command=='plan':
                result=AgentSession(args.workspace,gsasii_source=args.gsasii_source).execute_plan(json.loads(runner.path(args.plan_file).read_text()))
            elif args.command=='agent':
                result=AgentSession(args.workspace,gsasii_source=args.gsasii_source).refine(
                    args.data,args.cif,instrument,release_atoms=args.release_atoms,cell_mode=args.cell_mode,
                    max_nfev=args.max_nfev,**pattern)
            elif args.command=='inspect':
                result=runner.execute('inspect',dict(data=args.data,list_scans=args.list_scans,**pattern,
                                                     **({'cif':args.cif} if args.cif else {})))
            elif args.command=='simulate':
                result=runner.execute('simulate',{'cif':args.cif,'instrument':{'wavelength':args.wavelength},'start':args.start,'stop':args.stop,'points':args.points})
            elif args.command=='refine':
                result=runner.execute('refine',{'data':args.data,'cif':args.cif,'instrument':instrument,
                    'parameters':args.parameters,'max_nfev':args.max_nfev,'likelihood':args.likelihood,**pattern})
            elif args.command=='index':
                result=runner.execute('index',{'two_theta':json.loads(args.peaks),'wavelength':args.wavelength,'systems':args.systems,'seed':args.seed})
            elif args.command=='index-pattern':
                options=json.loads(runner.path(args.options).read_text(encoding='utf-8')) if args.options else {}
                for key in ('backend','systems','centerings','volume_bounds','length_bounds','prominence'):
                    value=getattr(args,key)
                    if value is not None:
                        options[key]=value
                settings={'data':args.data,'instrument':dict(instrument,zero=args.zero),'options':options,**pattern}
                with redirect_stdout(sys.stderr):
                    result=runner.execute('index_pattern',settings)
            elif args.command=='workflow':
                with redirect_stdout(sys.stderr):
                    result=runner.execute('workflow',{'config':args.config})
            elif args.command=='solve':
                result=runner.execute('solve',{'data':args.data,'model':args.model,'instrument':instrument,**pattern,
                    'seed':args.seed,'maxiter':args.maxiter,'batch_engine':args.batch_engine,
                    'threads':args.threads,'batch_size':args.batch_size})
            elif args.command=='screen-batch':
                result=runner.execute('screen_batch',{'data':args.data,'cifs':args.cifs,
                    'instrument':instrument,'backend':args.backend,'threads':args.threads,**pattern,
                    'batch_size':args.batch_size,'keep':args.keep,'projection':args.projection,
                    'background_degree':args.background_degree})
        print(json.dumps(jsonable(result),ensure_ascii=False,indent=2,allow_nan=False))
        return 0
    except Exception as exc:
        p.exit(2,f'{type(exc).__name__}: {exc}\n')


if __name__=='__main__': main()
