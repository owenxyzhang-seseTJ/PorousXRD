"""Minimal MCP stdio tools server (JSON-RPC 2.0, one JSON object per line)."""
import argparse
import contextlib
import json
import sys
from porousxrd import __version__
from porousxrd.api import TOOLS,ToolRunner,jsonable


SUPPORTED_VERSIONS=('2025-11-25','2025-06-18','2024-11-05')


def handle(message,runner):
    if not isinstance(message,dict) or message.get('jsonrpc')!='2.0':
        return {'jsonrpc':'2.0','id':message.get('id') if isinstance(message,dict) else None,'error':{'code':-32600,'message':'Invalid Request'}}
    if 'id' not in message: return None
    ident=message['id']; method=message.get('method'); params=message.get('params',{})
    try:
        if method=='initialize':
            requested=params.get('protocolVersion',SUPPORTED_VERSIONS[0])
            result={'protocolVersion':requested if requested in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0],
                    'capabilities':{'tools':{'listChanged':False}},'serverInfo':{'name':'porousxrd','version':__version__}}
        elif method=='ping': result={}
        elif method=='tools/list': result={'tools':TOOLS}
        elif method=='tools/call':
            try:
                # Third-party engines may print progress. stdout is protocol only.
                with contextlib.redirect_stdout(sys.stderr):
                    output=runner.execute(params['name'],params.get('arguments',{}))
                result={'content':[{'type':'text','text':json.dumps(jsonable(output),ensure_ascii=False,allow_nan=False)}],
                        'structuredContent':jsonable(output),'isError':False}
            except Exception as exc:
                result={'content':[{'type':'text','text':f'{type(exc).__name__}: {exc}'}],'isError':True}
        else:
            return {'jsonrpc':'2.0','id':ident,'error':{'code':-32601,'message':'Method not found'}}
        return {'jsonrpc':'2.0','id':ident,'result':result}
    except Exception as exc:
        return {'jsonrpc':'2.0','id':ident,'error':{'code':-32602,'message':str(exc)}}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',required=True);p.add_argument('--gsasii-source')
    args=p.parse_args();runner=ToolRunner(args.workspace,gsasii_source=args.gsasii_source)
    for line in sys.stdin:
        if not line.strip(): continue
        if len(line)>4*1024*1024:
            response={'jsonrpc':'2.0','id':None,'error':{'code':-32600,'message':'Request too large'}}
        else:
            try: response=handle(json.loads(line),runner)
            except json.JSONDecodeError: response={'jsonrpc':'2.0','id':None,'error':{'code':-32700,'message':'Parse error'}}
        if response is not None:
            print(json.dumps(response,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=='__main__': main()
