import json
import subprocess
import sys
import numpy as np
import pytest
from porousxrd.api import ToolRunner
from porousxrd.crystal import Cell,Atom,Crystal,Instrument,PowderData
from porousxrd.io import write_cif,write_pattern
from porousxrd.diffraction import calculate_pattern
from porousxrd.mcp_server import handle


def fixture(tmp_path):
    c=Crystal(Cell(5.431,5.431,5.431),[Atom('Si',[.125,.125,.125],u_iso=.005)],'F d -3 m:2')
    x=np.linspace(15,80,800);y=calculate_pattern(c,x,Instrument())*.02+20
    write_cif(c,tmp_path/'sample.cif');write_pattern(tmp_path/'data.xye',PowderData(x,y))
    return ToolRunner(tmp_path)


def test_api_refinement_and_tamper_evident_record(tmp_path):
    runner=fixture(tmp_path)
    result=runner.execute('refine',{'data':'data.xye','cif':'sample.cif','parameters':[]})
    assert result['success'] and result['metrics']['r_wp']<1e-7
    assert runner.verify_audit()[0]==1
    assert len(result['cifs'])==1
    lines=runner.audit_path.read_text().replace('completed','modified')
    runner.audit_path.write_text(lines)
    with pytest.raises(ValueError,match='hash chain'): runner.verify_audit()


def test_api_schema_rejects_arbitrary_action_and_escape(tmp_path):
    runner=fixture(tmp_path)
    with pytest.raises(Exception): runner.execute('refine',{'data':'data.xye','cif':'sample.cif','shell':'rm -rf'})
    with pytest.raises(ValueError,match='escapes'): runner.path('../outside')
    with pytest.raises(ValueError,match='unknown tool'): runner.execute('__import__',{})
    assert runner.verify_audit()[0]==2


def test_mcp_handshake_tool_call_error_and_notifications(tmp_path):
    runner=fixture(tmp_path)
    result=handle({'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2025-11-25'}},runner)
    assert result['result']['protocolVersion']=='2025-11-25'
    assert handle({'jsonrpc':'2.0','method':'notifications/initialized'},runner) is None
    tools=handle({'jsonrpc':'2.0','id':2,'method':'tools/list'},runner)['result']['tools']
    assert 'refine' in [t['name'] for t in tools]
    reply=handle({'jsonrpc':'2.0','id':3,'method':'tools/call','params':{'name':'inspect','arguments':{'data':'data.xye'}}},runner)
    assert reply['result']['structuredContent']['n_points']==800
    bad=handle({'jsonrpc':'2.0','id':4,'method':'tools/call','params':{'name':'shell','arguments':{}}},runner)
    assert bad['result']['isError']


def test_stdio_real_process(tmp_path):
    req={'jsonrpc':'2.0','id':9,'method':'initialize','params':{'protocolVersion':'2025-11-25'}}
    p=subprocess.run([sys.executable,'-m','porousxrd.mcp_server','--workspace',str(tmp_path)],input=json.dumps(req)+'\n',capture_output=True,text=True,check=True)
    response=json.loads(p.stdout)
    assert response['id']==9 and response['result']['serverInfo']['name']=='porousxrd'
