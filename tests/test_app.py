"""Exercise the local app via real HTTP semantics and generated MP4. No cloud calls."""
import asyncio
from pathlib import Path
import io
import multiprocessing
import os
import re
import threading
import time
from types import SimpleNamespace
from zipfile import ZipFile
import av
from PIL import Image
import pytest
from fastapi.testclient import TestClient
import core.config
import core.library
import core.jobs
import core.qwen_client
from main import workbench_ready
import server.app as api
from tools import media


def generated_video(path):
    with av.open(str(path),'w') as f:
        s = f.add_stream('libx264', rate=10)
        s.width,s.height=128,96
        s.pix_fmt='yuv420p'
        for i in range(20):
            frame=av.VideoFrame.from_image(Image.new('RGB',(128,96),(0,i*10,0)))
            f.mux(s.encode(frame))
        f.mux(s.encode())
    return path.read_bytes()


def original_file():
    return {'files': ('Sample – demo.mp4', (core.library.ROOT/'v.mp4').read_bytes(), 'video/mp4')}


def upload_original(client):
    response = client.post('/api/upload', files=original_file())
    assert response.status_code == 200, response.text
    return response.json()['videos'][0]['id']


def reattach(client, jid, *, files=None):
    response = client.post(f'/api/jobs/{jid}/sources', files=files or original_file())
    assert response.status_code == 200, response.text
    assert response.json()['sources_available'] is True
    assert client.get(f'/api/jobs/{jid}/sources').json()['sources_available'] is True
    assert client.get('/api/library').json()['groups'] == []


def assert_released(client, vid):
    # Source files, generated previews and lookup entries must all be gone.
    for folder in ('uploads', 'library', 'cover', 'previews'):
        assert not any(p.is_file() for p in (core.config.DATA/folder).rglob('*')), folder
    assert client.get('/api/library').json()['groups'] == []
    assert client.get(f'/api/videos/{vid}/play').status_code in (400, 404, 410)
    assert client.get(f'/api/videos/{vid}/cover').status_code in (400, 404, 410)
    assert (core.library.ROOT/'v.mp4').is_file()


def wait(client,jid,expected='completed'):
    for _ in range(200):
        job=client.get('/api/jobs/'+jid).json()
        if job['status'] not in ('queued','running'):
            assert job['status']==expected,job
            if expected == 'completed':
                assert not job['error'],job
            return job
        time.sleep(.05)
    pytest.fail('Job did not complete')


@pytest.fixture
def local(tmp_path,monkeypatch):
    for m in (core.config,core.jobs,core.library,api):
        monkeypatch.setattr(m,'DATA',tmp_path/'data')
    monkeypatch.setattr(core.jobs,'OUTPUT',tmp_path/'results')
    monkeypatch.setitem(api.CFG,'max_parallel_jobs',2)
    monkeypatch.setattr(core.library,'ROOT',tmp_path)
    monkeypatch.setattr(api,'credentials',lambda: core.config.make_access(core.config.PROVIDERS, provider='qwen', key='test'))
    events=[dict(start=i,end=i+1,action=f'Action {i}',before='Before',after='After',uncertain=False) for i in range(2)]
    group=[dict(name='Standard',description='In a straight line',ids=['V1'])]
    plan=dict(tasks=[dict(name='Operation',description='Test',stages=[
        dict(name='Pick up',goal='Lift the object.',ends={'V1':1},modes=group),
        dict(name='Set down',goal='Set the object in place.',ends={'V1':2},modes=group)])])
    semantic = dict(tasks=[dict(name='Operation',description='Test',stages=[
        dict(name='Pick up',goal='Lift the object.',through={'V1':'E1'}),
        dict(name='Set down',goal='Set the object in place.',through={'V1':'E2'})])])
    replies=dict(stage=semantic,baseline=plan,observer=dict(events=events,task='Operation'),
                 split_review=dict(summary='All changes in progress are accounted for.',proposals=[]),
                 mode=dict(groups=dict(S1=group,S2=group)),
                 verifier=dict(reviews=[dict(video='V1',start=0,end=2,reason='Review this interval.')],warnings=[],revision=''),
                 inspect=dict(finding='The movement is visible.',boundaries=[dict(stage='S1',end=1.2)],uncertain=False),
                 mode_review=dict(proposals=[],summary='The two movements run in opposite directions. Each produces a visible state change. Keep the boundary.'),
                 mode_profile=dict(profiles={m:dict(progress_before='Before',progress_after='After',functional_goal='Action',
                     dynamics='Visible change',prerequisites=[],effects=[],constraints=[],remaining_goals=[],uncertainty='')
                     for m in ('M1','M2')}),
                 global_candidates=dict(groups=[],summary='The two actions have different effects.'))
    async def ask(self,role,data,frames=(),*,think=False,validate=None):
        if role in ('observer','inspect','mode','baseline','stage','mode_review'):
            assert frames and all(p.exists() for label,p in frames)
        if role == 'mode_review':
            assert data['observations'] and data['paths'] and data['modes']
        reply=replies[role]
        if validate:
            validate(reply)
        return reply
    monkeypatch.setattr(core.qwen_client.Qwen,'ask',ask)
    with TestClient(api.app) as client:
        generated_video(tmp_path/'v.mp4')
        yield client, upload_original(client)


def test_local_only(local):
    c,v=local
    assert workbench_ready(c)
    assert c.get('/').status_code==200
    assert c.get('/api/library').json()['configured']
    assert c.get('/api/library').json()['groups'] == []
    cover = c.get('/api/videos/'+v+'/cover')
    play = c.get('/api/videos/'+v+'/play',headers={'Range':'bytes=0-9'})
    assert cover.content.startswith(b'\xff\xd8')
    assert play.status_code == 206
    assert all('no-store' in r.headers['cache-control'] for r in (cover, play))
    assert c.get('/QWENapi.csv').status_code==404
    assert c.get('/api/videos/abc/cover').status_code==400
    assert c.post('/api/jobs',json={'video_ids':[v]},headers={'Origin':'https://example.org'}).status_code==403
    assert c.post('/api/jobs',json={'video_ids':[v,v]}).status_code==400


def test_release_clears_only_selected_upload_and_its_media(local, monkeypatch):
    client, vid = local
    another = upload_original(client)
    path = core.library.lookup(vid)[1]
    folder = path.parent
    assert folder.parent == core.config.DATA/'uploads'
    assert re.fullmatch(rf'upload-{os.getpid()}-[0-9a-f]{{32}}', folder.name)
    assert not (core.config.DATA/'library'/f'{vid}.json').exists()
    # Exercise the full-video browser preview path even for this tiny H.264 fixture.
    probe = media.probe
    monkeypatch.setattr(media, 'probe', lambda path: {**probe(path), 'audio_codec':'unsupported'})
    assert client.get(f'/api/videos/{vid}/cover').status_code == 200
    assert client.get(f'/api/videos/{vid}/play').status_code == 200
    assert list(folder.rglob('*.jpg'))
    assert any(p != path for p in folder.rglob('*.mp4'))
    assert not (core.config.DATA/'cover').exists()
    assert not (core.config.DATA/'previews').exists()
    release = '/api/uploads/release'
    assert client.post(release, json={'video_ids':[vid]}, headers={'Origin':'https://example.org'}).status_code == 403
    assert path.exists()
    for _ in range(2):
        assert client.post(release, json={'video_ids':[vid]}).is_success
    assert not folder.exists()
    assert core.library.lookup(another)[1].is_file()
    assert client.post(release, json={'video_ids':[another]}).is_success
    assert_released(client, vid)


def test_cancel_last_job_clears_upload_after_worker_stops(local, monkeypatch):
    client, vid = local
    source = core.library.lookup(vid)[1]
    entered = threading.Event()
    drained = threading.Event()

    async def paused(self, *args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            if source.is_file():
                drained.set()

    monkeypatch.setattr(core.qwen_client.Qwen, 'ask', paused)
    created = client.post('/api/jobs', json=dict(video_ids=[vid], strategy='baseline'))
    base = '/api/jobs/' + created.json()['id']
    assert entered.wait(5)
    # Page disposal after submission must not revoke a running job's files.
    assert client.post('/api/uploads/release', json={'video_ids':[vid]}).is_success
    assert source.is_file()
    assert client.post(base+'/cancel').json()['status'] == 'cancelled'
    assert drained.is_set()
    assert client.get(base+'/sources').json()['sources_available'] is False
    assert_released(client, vid)
    assert client.post(base+'/retry').status_code == 400


def test_reattach_requires_the_original_and_leaves_results_intact(local):
    client, vid = local
    jid = client.post('/api/jobs', json=dict(video_ids=[vid], strategy='baseline')).json()['id']
    job = wait(client, jid)
    base = '/api/jobs/' + jid
    report = client.get(base+'/files/report.html').content
    name, data, mime = original_file()['files']
    assert job['source_files'] == [{'id':vid, 'name':name}]
    assert client.get('/api/jobs').json()['jobs'][0]['source_files'] == job['source_files']
    modified = data[:-1] + bytes([data[-1] ^ 1])
    for wrong in [('unrelated.mp4', data + b'changed', mime), (name, modified, mime)]:
        response = client.post(base+'/sources', files={'files':wrong})
        assert response.status_code == 400, response.text
        assert client.get(base+'/sources').json()['sources_available'] is False
        assert_released(client, vid)
    reattach(client, jid, files={'files':('renamed.mp4', data, mime)})
    assert client.get(base).json()['source_files'] == job['source_files']
    assert client.get(f'/api/videos/{vid}/play').content == data
    assert client.post('/api/uploads/release', json={'video_ids':[vid]}).is_success
    assert client.get(base+'/sources').json()['sources_available'] is False
    assert client.get(base).json()['revision'] == job['revision']
    assert client.get(base+'/files/report.html').content == report
    assert_released(client, vid)


def test_fresh_requests_and_retry(local, monkeypatch):
    client, vid = local
    original = core.qwen_client.Qwen.ask
    samples = []
    async def record(self,role,data,frames=(),**kwargs):
        if role == 'observer':
            assert not data['previous']
            samples.append(frames[0][1])
        return await original(self,role,data,frames,**kwargs)
    monkeypatch.setattr(core.qwen_client.Qwen,'ask',record)
    jobs = []
    for options in ({}, {'refresh':False}):
        if jobs:
            assert client.post('/api/jobs', json=dict(video_ids=[vid])).status_code == 400
            vid = upload_original(client)
        answer = client.post('/api/jobs',json=dict(video_ids=[vid],strategy='lite',**options))
        jobs.append(wait(client,answer.json()['id']))
        assert jobs[-1]['sources_available'] is False
        assert_released(client, vid)
    assert jobs[0]['id'] != jobs[1]['id']
    assert jobs[0]['video_ids'] != jobs[1]['video_ids']
    vid = upload_original(client)
    async def interrupted(*args):
        raise ValueError('Previous attempt failed.')
    with monkeypatch.context() as patch:
        patch.setattr(core.jobs, 'analyze', interrupted)
        started = client.post('/api/jobs',json=dict(name='Interrupted run',video_ids=[vid],strategy='lite'))
        jid = started.json()['id']
        assert wait(client, jid, 'failed')['sources_available'] is False
    assert_released(client, vid)
    assert client.post(f'/api/jobs/{jid}/retry').status_code == 400
    failed = core.jobs.load_job(jid)
    failed.update(refresh=False, logs=['Previous attempt failed.'])
    failed['usage']['calls'] = 10
    core.jobs.persist(failed)
    old = core.jobs.directory(failed)
    old.mkdir(parents=True)
    (old/'interrupted').write_bytes(b'old')
    reattach(client, jid)
    retry = client.post('/api/jobs/'+failed['id']+'/retry').json()
    assert retry['logs'] == [] and retry['usage']['calls'] == 0
    jobs.append(wait(client,retry['id']))
    assert all(j['refresh'] and not j['usage']['cache_hits'] for j in jobs)
    assert core.jobs.directory(jobs[-1]) != old
    assert len(samples) == len(set(samples)) == 3
    assert all(not p.exists() for p in samples)
    assert not list(core.config.DATA.glob('frames*'))
    assert_released(client, vid)


def test_parallel_queue_and_independent_deletion(local, monkeypatch):
    client, vid = local
    original = core.qwen_client.Qwen.ask
    entered = [threading.Event() for _ in range(3)]
    release = threading.Event()
    calls = []

    async def gate(self, role, data, frames=(), **kwargs):
        assert role == 'baseline'
        calls.append((self, frames[0][1]))
        entered[len(calls)-1].set()
        while not release.is_set():
            await asyncio.sleep(.01)
        return await original(self, role, data, frames, **kwargs)

    monkeypatch.setattr(core.qwen_client.Qwen, 'ask', gate)
    def start():
        return client.post('/api/jobs', json=dict(video_ids=[vid], strategy='baseline')).json()['id']
    a, b, c, d = [start() for _ in range(4)]
    assert entered[1].wait(5)
    listing = client.get('/api/jobs').json()
    assert listing['max_parallel_jobs'] == 2
    assert {j['id']:j['status'] for j in listing['jobs']} == {
        a:'running', b:'running', c:'queued', d:'queued'}
    assert client.delete('/api/jobs/'+c).json() == dict(id=c, deleted=True)
    assert client.delete('/api/jobs/'+a).json() == dict(id=a, deleted=True)
    assert entered[2].wait(5)
    assert client.post('/api/jobs/'+b+'/cancel').json()['status'] == 'cancelled'
    assert client.delete('/api/jobs/'+b).status_code == 200
    # Job d is still using the shared input. Earlier tasks cannot remove it.
    assert core.library.lookup(vid)[1].is_file()
    release.set()
    wait(client, d)
    assert len({model for model,_ in calls}) == len({path for _,path in calls}) == 3
    assert all(not path.exists() for _,path in calls)
    remaining = client.get('/api/jobs').json()['jobs']
    assert [job['id'] for job in remaining] == [d]
    assert 'logs' in remaining[0] and 'usage' in remaining[0] and 'result' not in remaining[0]
    for jid in (a,b,c):
        assert client.get('/api/jobs/'+jid).status_code == 404
        assert not (core.jobs.OUTPUT / jid).exists()
    assert remaining[0]['sources_available'] is False
    assert_released(client, vid)


def test_delete_drains_writer(local, monkeypatch):
    client, vid = local
    writing, stopping, finished = (threading.Event() for _ in range(3))
    request_stop = api.request_stop
    def stop(*args):
        request_stop(*args)
        stopping.set()
    def export(result, folder, *args):
        writing.set()
        assert stopping.wait(5)
        folder.mkdir(parents=True)
        (folder/'late.txt').write_text('last write')
        finished.set()
    monkeypatch.setattr(core.jobs, 'export_bundle', export)
    monkeypatch.setattr(api, 'request_stop', stop)
    jid = client.post('/api/jobs', json=dict(video_ids=[vid], strategy='baseline')).json()['id']
    assert writing.wait(5)
    assert client.delete('/api/jobs/'+jid).status_code == 200
    assert finished.is_set()
    assert not core.jobs.job_path(jid).exists()
    assert not (core.jobs.OUTPUT / jid).exists()
    assert_released(client, vid)


def _offline_cli(root, vid):
    """Real separate process and job files, with no model or network access."""
    import main
    os.environ.update(TSM_PROVIDER='ollama', TSM_BASE_URL='http://127.0.0.1:11434/api',
                      TSM_MODEL='offline-model', TSM_API_KEY='', TSM_MAX_IMAGES='250')
    for module in (core.config, core.jobs, core.library):
        module.DATA = root/'data'
    core.jobs.OUTPUT = root/'results'
    main.CFG['max_parallel_jobs'] = 2
    main.register = lambda path: {'id': vid}
    inputs = [root/f'{name}.mp4' for name in 'abcde']
    for path in inputs:
        path.touch()

    async def analyze(model, sources, videos, job, update):
        if job['name'] == 'b':
            (root/'waiting').touch()
            await asyncio.sleep(15)
        return dict(id=job['id'], name=job['name'])

    def export(result, folder, *args):
        if result['name'] == 'a':
            marker = core.jobs.cli_stop_path(core.jobs.load_job(result['id']))
            (root/'writing').touch()
            deadline = time.monotonic()+15
            while not marker.is_file() and time.monotonic() < deadline:
                time.sleep(.02)
            time.sleep(.3)
            folder.mkdir(parents=True)
            (folder/'last.txt').touch()
            (root/'finished').touch()

    core.jobs.analyze, core.jobs.export_bundle = analyze, export
    args = SimpleNamespace(input=inputs, combine=False, quality='standard', strategy='baseline', clips=False)
    raise SystemExit(asyncio.run(main.batch(args)))


def test_web_controls_cli_queue_and_running_jobs(local, tmp_path):
    client, _ = local
    # The batch runner points at a user-owned source, never a staged web upload.
    vid = core.library.register(tmp_path/'v.mp4')['id']
    proc = multiprocessing.get_context('spawn').Process(target=_offline_cli, args=(tmp_path, vid))
    proc.start()
    try:
        deadline = time.monotonic()+12
        while not all((tmp_path/f).exists() for f in ('waiting','writing')):
            assert proc.is_alive() and time.monotonic() < deadline
            time.sleep(.05)
        rows = {j['name']:j for j in client.get('/api/jobs').json()['jobs']}
        assert {k:v['status'] for k,v in rows.items()} == {
            'a':'running','b':'running','c':'queued','d':'queued','e':'queued'}
        assert len({core.jobs.cli_stop_path(v) for v in rows.values()}) == 5
        urls = {k:'/api/jobs/'+v['id'] for k,v in rows.items()}
        assert client.delete(urls['c']).status_code == 200
        assert client.post(urls['d']+'/cancel').json()['status'] == 'cancelled'
        assert client.delete(urls['a']).status_code == 200
        assert (tmp_path/'finished').is_file()
        assert client.post(urls['b']+'/cancel').json()['status'] == 'cancelled'
    finally:
        proc.join(timeout=18)
    assert proc.exitcode == 1  # the batch included cancelled jobs
    for name in ('a','c'):
        assert client.get(urls[name]).status_code == 404
        assert not (core.jobs.OUTPUT/rows[name]['id']).exists()
    wait(client, rows['e']['id'])
    assert not list((core.jobs.DATA/'jobs').glob('*.stop'))
    retry = client.post(urls['b']+'/retry').json()
    assert 'cli_stop_token' not in retry
    wait(client, retry['id'])
    assert core.library.lookup(vid)[1] == (tmp_path/'v.mp4').resolve()


def test_restart_distinguishes_active_cli_from_interrupted_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(core.jobs, 'DATA', tmp_path)
    for jid, owner in [('000000000001',None), ('000000000002',os.getpid())]:
        core.library.save(core.jobs.job_path(jid),
            dict(id=jid, owner_pid=owner, status='running', action='analyze', created_at='2026-01-01'))
    with TestClient(api.app) as client:
        assert client.get('/api/jobs/000000000001').json()['status'] == 'failed'
        assert client.delete('/api/jobs/000000000001').status_code == 200
        assert client.delete('/api/jobs/000000000002').status_code == 409
        assert client.get('/api/jobs/000000000002').json()['status'] == 'running'


def test_delete_rejects_redirected_output_directory(local, monkeypatch):
    client, vid = local
    job = core.jobs.new_job('Incomplete', [vid])
    job['status'] = 'failed'
    core.jobs.persist(job)
    directory = core.jobs.directory(job)
    directory.mkdir(parents=True)
    redirected = core.library.lookup(vid)[1].parent
    resolve = Path.resolve
    def simulated_link(path, *args, **kwargs):
        return redirected if path == directory else resolve(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'resolve', simulated_link)
    assert client.delete('/api/jobs/'+job['id']).status_code == 400
    assert directory.is_dir() and core.jobs.job_path(job['id']).exists()
    assert core.library.lookup(vid)[1].is_file()


@pytest.mark.parametrize('missing', ['/', '/app.js', '/app.css'])
def test_launcher_rejects_stale_server(monkeypatch, missing):
    with TestClient(api.app) as client:
        head = client.head
        monkeypatch.setattr(client, 'head', lambda path: head('/missing' if path == missing else path))
        assert client.get('/api/health').json()['ok']
        assert not workbench_ready(client)


def check_flow_downloads(c, job, monkeypatch):
    prefix = '/api/jobs/'+job['id']+'/files/'
    assert 'href="flow.html"' in c.get(prefix+'report.html').text
    assert 'id="dataset"' in c.get(prefix+'flow.html').text
    manifest = c.get(prefix+'flow_manifest.json').json()
    assert manifest['levels'][0]['paths'] == [[0, 1]]
    assert manifest['segments'][0]['pts'] == [0, 1.1]
    with ZipFile(io.BytesIO(c.get(prefix+'flows.zip').content)) as archive:
        for stem in ['flows/overall', 'flows/V01']:
            for ext, mime in [('.svg', 'image/svg+xml'), ('.png', 'image/png')]:
                res = c.get(prefix+stem+ext)
                assert res.status_code == 200 and res.headers['content-type'].startswith(mime)
                assert res.content == archive.read(stem+ext)
    for seg in manifest['segments']:
        for key in ('first', 'last'):
            res = c.get(prefix+seg[key])
            assert res.status_code == 200 and res.content.startswith(b'\xff\xd8')
    base = core.jobs.directory(job)
    # The adjacent timestamp cache exists but isn't a public artifact.
    assert (base/'flows/frames/V01.json').is_file()
    for path in ['flows/frames/V01.json', 'flows/%2e%2e/report.html',
                 'flows%5C..%5Creport.html', 'flows/frames/%2e%2e/V01.png']:
        assert c.get(prefix+path).status_code == 404
    # Simulate a link to a file outside this revision. Windows runners do not
    # necessarily have symlink privileges, so substitute just this resolution.
    target = base.resolve()/'flows/overall.svg'
    elsewhere = core.library.ROOT/'v.mp4'
    assert elsewhere.is_file() and not elsewhere.is_relative_to(base)
    resolve = Path.resolve
    with monkeypatch.context() as patch:
        def redirected(self, *args, **kwargs):
            return elsewhere if self == target else resolve(self, *args, **kwargs)
        patch.setattr(Path, 'resolve', redirected)
        assert c.get(prefix+'flows/overall.svg').status_code == 404


@pytest.mark.parametrize('strategy',['baseline','lite','full'])
def test_lifecycle(local,strategy,monkeypatch):
    c,v=local
    calls=[]
    ask=core.qwen_client.Qwen.ask
    async def record(self,role,*args,**kwargs):
        calls.append(role)
        return await ask(self,role,*args,**kwargs)
    monkeypatch.setattr(core.qwen_client.Qwen,'ask',record)
    res=c.post('/api/jobs',json=dict(video_ids=[v],strategy=strategy))
    assert res.status_code==200,res.text
    jid=res.json()['id']
    base='/api/jobs/'+jid
    job=wait(c,jid)
    assert job['sources_available'] is False
    assert_released(c, v)
    assert calls.count('mode_review')==int(strategy=='full')
    assert job['result']['tasks'][0]['stages'][0]['modes'][0]['segments'][0]['end']==(1.2 if strategy=='full' else 1)
    assert 'motion' not in job['result']
    assert 'visual_motion' not in c.get('/api/health').json()
    assert c.get(base+'/files/motion.json').status_code==404
    assert c.post(base+'/motion',json={}).status_code in (404,405)
    assert 'motion.json' not in c.get(base+'/files/report.html').text
    assert c.get(base+'/files/report.html').status_code==200
    assert c.get(base+'/files/QWENapi.csv').status_code==404
    if strategy!='full':
        reattach(c, jid)
        assert c.post(base+'/hierarchy').status_code==400
        return
    assert calls[-5:]==['inspect','split_review','mode_review','mode_profile','global_candidates']
    assert c.get(base+'/files/split_review.json').json() == job['result']['split_review']
    assert c.get(base+'/files/global_review.json').json() == job['result']['global_review']
    assert c.get(base+'/files/mode_review.json').json() == job['result']['mode_review']
    check_flow_downloads(c, job, monkeypatch)
    assert c.patch(base+'/boundary',json=dict(stage_id='S1',video_id=v,end=.8)).status_code == 400
    reattach(c, jid)
    for start, end in [(1.5, .5), (-.5, 1), (0, 2.5)]:
        assert c.post(base+'/inspect',json=dict(video_id=v,start=start,end=end)).status_code==400
    assert c.patch(base+'/boundary',json=dict(stage_id='S1',video_id=v,end=3)).status_code==400
    edit=c.patch(base+'/boundary',json=dict(stage_id='S1',video_id=v,end=.8)).json()
    assert edit['result']['split_review']['stale'] and 'stale' not in job['result']['split_review']
    assert edit['result']['mode_review']['stale'] and 'stale' not in job['result']['mode_review']
    assert edit['result']['global_review']['stale'] and 'stale' not in job['result']['global_review']
    assert edit['revision']==1 and edit['result']['tasks'][0]['stages'][1]['modes'][0]['segments'][0]['start']==.8
    revised=c.get(base+'/files/flow_manifest.json').json()['segments']
    assert all('node_id' not in s for s in revised)
    assert [s['pts'] for s in revised] == [[0, .7], [.8, 1.9]]
    assert_released(c, v)
    assert c.post(base+'/inspect',json=dict(video_id=v,start=0,end=2)).status_code==400
    reattach(c, jid)
    assert c.post(base+'/inspect',json=dict(video_id=v,start=0,end=2)).status_code==200
    assert len(wait(c,jid)['result']['reviews'])==2
    assert_released(c, v)
    assert c.post(base+'/export').status_code==400
    reattach(c, jid)
    assert c.post(base+'/export').status_code==200
    assert wait(c,jid)['clips']
    assert_released(c, v)
    assert calls.count('mode_review')==1
    with ZipFile(io.BytesIO(c.get(base+'/files/clips.zip').content)) as z:
        assert len([n for n in z.namelist() if n.endswith('.mp4')])==2
    evidence=c.get(base+'/files/evidence.json').json()
    assert c.get(base+'/files/'+evidence[0]['clip']).status_code==200
    assert c.get(base+'/files/'+evidence[0]['evidence'][0]['path']).status_code==200
    assert c.delete(base, headers={'Origin':'https://example.org'}).status_code == 403
    assert c.delete('/api/jobs/invalid').status_code == 400
    assert c.delete(base).status_code == 200
    assert c.delete(base).status_code == 404
    assert c.get(base+'/files/report.html').status_code == 404
    assert not (core.jobs.OUTPUT / jid).exists()
    assert_released(c, v)


def test_rebuild_only_reads_saved_actions(local,monkeypatch):
    c,v=local
    job = wait(c,c.post('/api/jobs',json=dict(video_ids=[v],clips=True)).json()['id'])
    base = '/api/jobs/'+job['id']
    original = core.jobs.directory(job)/'tsm.json'
    saved = original.read_bytes()
    previous = job['result']['tasks'][0]['stages'][0]['modes'][0]['segments']
    assert previous[0]['end']==1.2  # Edited during automated review.
    calls=[]
    async def ask(self,role,data,frames=(),*,validate=None,**kwargs):
        calls.append(role)
        assert role=='substage' and not frames
        assert data['parent']['id']=='M1' and data['depth']==2
        assert data['parent']['events']=={'V1':['E1','E2']}
        assert list(data['observations']['V1'])==['E1','E2']
        reply=dict(decision='split',reason='The original segment spans two actions.',
                   stages=[dict(name=k,goal=k,through={'V1':k}) for k in ['E1','E2']])
        if validate:
            validate(reply)
        return reply
    monkeypatch.setattr(core.qwen_client.Qwen,'ask',ask)
    assert c.post(base+'/hierarchy',json={}).status_code == 400
    reattach(c, job['id'])
    assert c.post(base+'/hierarchy',json={}).status_code==200
    updated=wait(c,job['id'])
    assert_released(c, v)
    assert calls==['substage']  # One member per substage, local grouping suffices.
    assert updated['revision']==1 and updated['clips']
    assert original.read_bytes()==saved
    parent=updated['result']['tasks'][0]['stages'][0]['modes'][0]
    assert parent['segments']==previous
    assert [s['modes'][0]['segments'][0]['end'] for s in parent['stages']]==[1,1.2]
    manifest=c.get(base+'/files/flow_manifest.json').json()
    assert len(manifest['levels'])==1
    assert len(manifest['levels'][0]['paths'][0])==3
    assert 'id="level"' not in c.get(base+'/files/flow.html').text
    assert len(manifest['segments'])==4
    for part in manifest['segments']:
        assert c.get(base+'/files/'+part['clip']).status_code==200
