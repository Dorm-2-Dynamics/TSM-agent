"""Cross-video behavior without external requests."""
import asyncio
import json
import sqlite3
from types import SimpleNamespace
import pytest
from core import config, jobs, library, qwen_client
from agents import grouping, sampling
from agents.consistency import check_labels
from agents.hierarchy import PROTOCOL
from agents.orchestrator import separate
from core.qwen_client import empty_usage


def test_cli_credentials(monkeypatch):
    endpoint = 'https://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1'
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'testkey')
    monkeypatch.setenv('DASHSCOPE_BASE_URL', endpoint + '/')
    assert config.credentials().api_key.get_secret_value() == 'testkey'
    assert config.credentials().endpoint == endpoint
    monkeypatch.setenv('DASHSCOPE_BASE_URL','https://workspace.cn-beijing.maas.aliyuncs.com.example.org/compatible-mode/v1')
    with pytest.raises(ValueError):
        config.credentials()


def test_check_labels_skips_noop():
    s=dict(id='SubS1',name='Original name',goal='Complete',modes=[dict(id='SubM1',name='Strategy',description='Direct',stages=[],
           segments=[dict(video_id='v',start=1,end=3)])])
    async def ask(role,data,**kw):
        assert data[0]['events']==[['Observed action']]
        resp=dict(fixes=[dict(id='SubS1',name='Corrected',description='Complete',reason='The action does not match.'),
                         dict(id='SubM1',name='Strategy',description='Direct',reason='No changes needed.')])
        kw['validate'](resp)
        return resp
    edits=asyncio.run(check_labels(SimpleNamespace(ask=ask),[dict(stages=[s])],
                   {'v':[dict(start=1,end=2,action='Observed action')]}))
    assert s['name']=='Corrected' and len(edits)==1


def test_identical_jobs_call_model_twice_and_discard_input_frames(tmp_path, monkeypatch):
    for module in (config, jobs):
        monkeypatch.setattr(module, 'DATA', tmp_path/'data')
        monkeypatch.setattr(module, 'OUTPUT', tmp_path/'outputs')
    monkeypatch.setattr(jobs, 'lookup', lambda vid: ({'video': dict(id=vid, duration=1)}, tmp_path/'input.mp4'))
    monkeypatch.setattr(jobs, 'export_bundle', lambda *args: None)
    monkeypatch.delenv('TSM_OFFLINE', raising=False)
    monkeypatch.setattr(qwen_client, 'credentials', lambda: config.make_access(config.PROVIDERS, provider='compatible', model='demo-vision', endpoint='https://example.invalid/v1', key='test'))
    monkeypatch.setattr(sqlite3, 'connect', lambda *a, **kw: pytest.fail('Accessed the inference cache from a previous run.'))
    requests, folders = [], []

    def sample_frames(path, folder, *args):
        folders.append(folder)
        frame = folder/'sample.jpg'
        frame.write_bytes(b'identical frame')
        return [(0, frame)]

    async def create(**args):
        requests.append(args['messages'])
        mode = dict(name='Fold in half', description='Fold along the center line.', ids=['V1'])
        stage = dict(name='Fold', goal='Align the edges.', ends={'V1':1}, modes=[mode])
        task = dict(name=f'Result from run {len(requests)}', description='Fold a shirt', stages=[stage])
        message = SimpleNamespace(content=json.dumps({'tasks':[task]}))
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=message)])

    def client(**kwargs):
        chat = SimpleNamespace(completions=SimpleNamespace(create=create))
        return SimpleNamespace(chat=chat, close=kwargs['http_client'].aclose)

    monkeypatch.setattr(sampling, 'sample_frames', sample_frames)
    monkeypatch.setattr(qwen_client.openai, 'AsyncOpenAI', client)
    for i in (1, 2):
        job = jobs.new_job('Repeat analysis', ['a'], strategy='baseline', refresh=False)
        asyncio.run(jobs.run(job))
        assert job['status'] == 'completed', job['error']
        assert jobs.detail(job)['result']['tasks'][0]['name'] == f'Result from run {i}'
        assert job['usage']['calls'] == 1 and job['usage']['cache_hits'] == 0
        assert job['usage']['by_role'] == {'baseline':1}
        assert not folders[-1].exists()
    assert len(requests) == 2 and requests[0] == requests[1]
    assert len(set(folders)) == 2
    assert not (config.DATA/'memory.sqlite').exists()


def test_offline_mode_does_not_fall_back_to_old_answers(monkeypatch):
    monkeypatch.setenv('TSM_OFFLINE', '1')
    monkeypatch.setattr(sqlite3, 'connect', lambda *a, **kw: pytest.fail('Read a cached result from an earlier run.'))
    monkeypatch.setattr(qwen_client, 'credentials', lambda: pytest.fail('Offline mode must not initialize the model client.'))
    model = qwen_client.Qwen(refresh=False)
    with pytest.raises(ValueError, match='Offline mode'):
        asyncio.run(model.ask('observer', {}))
    assert model.usage['calls'] == model.usage['cache_hits'] == 0


def test_mixed_reanalyzes_even_with_matching_history(tmp_path, monkeypatch):
    # This record satisfies the previous reuse rules for the first subgroup.
    for module in (config, grouping):
        monkeypatch.setattr(module, 'DATA', tmp_path/'data', raising=False)
        monkeypatch.setattr(module, 'OUTPUT', tmp_path/'outputs', raising=False)
    old = dict(id='abcdef012345', video_ids=['a'], status='completed', strategy='full',
               quality='standard', revision=0, created_at='2026-01-01')
    library.save(config.DATA/'jobs'/(old['id']+'.json'), old)
    previous = dict(id=old['id'], analysis_protocol=PROTOCOL, model=config.CFG['model'],
                    aliases={'V1':'a'}, label_fixes=[], warnings=[], tasks=[
                        dict(name='Previous result', description='Previous description', video_ids=['a'], stages=[])])
    library.save(config.OUTPUT/old['id']/'tsm.json', previous)
    calls=[]
    async def ask(role,data,frames,**kwargs):
        observation = data['observations']
        assert list(observation) == ['V1']
        calls.append((role, observation['V1']['E1']['action'], frames[0][1]))
        if role=='stage':
            return {'tasks':[dict(name='Move objects',description='Action in V1',stages=[dict(name='Move',goal='Reach the destination.',through={'V1':'E1'})])]}
        return {'groups':{'S1':[dict(name='Direct',description='Direct',ids=['V1'])]}}
    model=SimpleNamespace(usage=empty_usage(),ask=ask)
    videos=[dict(id=v,duration=1) for v in ['a','b']]
    captures=[(dict(events=[dict(start=0,end=1,action=act)]),[(0,frame)])
              for act,frame in [('Fold in half','a.jpg'),('Move','b.jpg')]]
    job=dict(id='x',strategy='lite',quality='standard',name='Mixed tasks')
    plan=dict(tasks=[dict(stages=[dict(ends={v:1})]) for v in ['V1','V2']])
    out=asyncio.run(separate(model,{'a':None,'b':None},videos,job,lambda *a:None,captures,plan,{'V1':'a','V2':'b'}))
    assert calls==[('stage','Fold in half','a.jpg'),('mode','Fold in half','a.jpg'),
                   ('stage','Move','b.jpg'),('mode','Move','b.jpg')]
    assert out['usage']['cache_hits'] == 0 and not out.get('reused_jobs')
    assert out['tasks'][1]['description']=='Action in V2'
    assert out['tasks'][0]['stages'][0]['id']!=out['tasks'][1]['stages'][0]['id']
    assert out['tasks'][1]['stages'][0]['modes'][0]['segments'][0]['video_id']=='b'
