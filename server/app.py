import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
import threading
from typing import Literal
from uuid import uuid4
from zipfile import ZipFile, ZIP_STORED

from fastapi import FastAPI, UploadFile, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat, SecretStr
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agents.sampling import run_writer
from core.config import (ROOT, CFG, DATA, DEFAULT_ENDPOINT, MAX_DEPTH_LIMIT, VERSION,
                         depth_for, PROVIDERS)
from core.providers import ModelAccess, make_access
from core.connection_check import check_connection
from core.jobs import (ACTIVE, cli_stop_path, new_job, run, detail, directory, load_job,
                       list_jobs, prepare, persist, interrupt, remove_job)
from core.library import library, lookup
from core.uploads import UploadStore
from core.qwen_client import MAX_BASE64_IMAGES, empty_usage
from core.tree import move_boundary, require
from tools.media import browser_video, thumbnail

MODEL_ACTIONS = {'analyze', 'hierarchy', 'inspect', 'labels'}


def owner_alive(job):
    """CLI runs and other workbenches can share this directory."""
    pid = job.get('owner_pid')
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        if os.name == 'nt':
            # os.kill(pid, 0) on Windows would terminate the process.
            import _winapi
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
            try:
                return _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
            finally:
                _winapi.CloseHandle(handle)
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except (OSError, OverflowError):
        return False


def request_stop(task, flag):
    if not flag.is_set():
        flag.set()
        task.cancel()


@asynccontextmanager
async def lifespan(app):
    app.state.model_access = None
    app.state.model_jobs = set()
    app.state.processes = {}
    app.state.deleting = set()
    app.state.slots = asyncio.Semaphore(CFG['max_parallel_jobs'])
    store = app.state.uploads = UploadStore(DATA)
    store.recover(owner_alive)

    async def reap():
        while True:
            await asyncio.sleep(30)
            store.sweep()

    for job in list_jobs():
        if job['status'] in ACTIVE and not owner_alive(job):
            interrupt(job, restart=True)
            persist(job)
    cleanup = asyncio.create_task(reap())
    try:
        yield
    finally:
        cleanup.cancel()
        app.state.model_access = None
        running = list(app.state.processes.values())
        for task, flag in running:
            request_stop(task, flag)
        await asyncio.gather(cleanup, *(task for task, _ in running), return_exceptions=True)
        store.close()


app = FastAPI(title=f'TSM Agent {VERSION}', docs_url=None, redoc_url=None, lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost','127.0.0.1','testserver'])


@app.middleware('http')
async def local_only(request:Request, call_next):
    origin = request.headers.get('origin')
    if request.method not in ('HEAD','GET') and origin and origin != 'http://'+request.headers.get('host',''):
        return JSONResponse({'detail':'Only requests from the local workbench are allowed.'}, status_code=403)
    if request.headers.get('sec-fetch-site')=='cross-site' and request.url.path.startswith('/api/'):
        return JSONResponse({'detail':'Cross-site API requests are blocked.'},status_code=403)
    res = await call_next(request)
    res.headers['X-Content-Type-Options'] = 'nosniff'
    res.headers['X-Frame-Options'] = 'SAMEORIGIN'
    res.headers['Referrer-Policy'] = 'no-referrer'
    res.headers['Cache-Control'] = 'no-store'
    return res


@app.exception_handler(ValueError)
async def bad_request(_, exc):
    return JSONResponse({'detail':str(exc)[:200]},status_code=400)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    if request.url.path.startswith('/api/credentials'):
        return JSONResponse({'detail':'Check the provider, model ID, API key, base URL and image limit.'}, status_code=422)
    if any('max_depth' in err['loc'] for err in exc.errors()):
        return JSONResponse({'detail':f'Maximum depth (max_depth) must be an integer between 1 and {MAX_DEPTH_LIMIT}.'}, status_code=422)
    return JSONResponse({'detail':'Invalid request. Check the video format and time range.'},status_code=422)


class AccessSettings(BaseModel, extra='forbid'):
    provider: str = Field(default='qwen', max_length=48)
    model: str | None = Field(default=None, max_length=256)
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(''))
    endpoint: str | None = Field(default=None, max_length=512)
    max_images: int = Field(default=MAX_BASE64_IMAGES, strict=True, ge=1, le=MAX_BASE64_IMAGES)

    def resolve(self, *, test=False):
        return make_access(PROVIDERS, provider=self.provider, key=self.api_key.get_secret_value(),
                           endpoint=self.endpoint, model=self.model, max_images=self.max_images,
                           test_session=app.state.model_access if test else None)


def credentials() -> ModelAccess:
    """Web jobs never inherit credentials from the shell or a project file."""
    access = app.state.model_access
    if access is None:
        raise ValueError('Open API settings and configure a vision model to run an analysis.')
    return access


@app.get('/api/credentials')
def credential_status():
    try:
        return credentials().public()
    except ValueError:
        return dict(configured=False, provider='qwen', model=CFG['model'],
                    endpoint=DEFAULT_ENDPOINT, max_images=MAX_BASE64_IMAGES)


def require_idle_model():
    if app.state.model_jobs:
        raise HTTPException(409, 'Finish or cancel queued and running model jobs before changing API settings.')


@app.post('/api/credentials')
async def set_credentials(body: AccessSettings):
    require_idle_model()
    app.state.model_access = body.resolve()
    return credential_status()


@app.post('/api/credentials/test')
async def test_connection(body: AccessSettings):
    access = body.resolve(test=True)
    try:
        await check_connection(access)
    except (ValueError, ConnectionError) as exc:
        raise HTTPException(502, str(exc)[:240]) from None
    return dict(ok=True)


@app.delete('/api/credentials')
async def clear_credentials():
    require_idle_model()
    app.state.model_access = None
    return credential_status()


def read_job(jid):
    try:
        return load_job(jid)
    except FileNotFoundError:
        raise HTTPException(404,'Job not found.') from None


def editable_job(jid):
    require(jid not in app.state.deleting, 'This job is being deleted.')
    require(jid not in app.state.processes, 'This job is already running.')
    return read_job(jid)


def sources_available(job):
    if not job.get('source_files'):
        return True
    return all(vid in app.state.uploads.items for vid in job['video_ids'])


def require_sources(job):
    require(sources_available(job), 'Select the original videos for this job before continuing.')


def public_job(job):
    if not job.get('source_files'):
        return job
    # Content fingerprints are only used to verify reselected files locally.
    files = [dict(id=f['id'], name=f['name']) for f in job['source_files']]
    return dict(job, source_files=files, sources_available=sources_available(job))


def schedule(job):
    jid = job['id']
    require(jid not in app.state.processes,'This job is already running.')
    flag = threading.Event()
    store = app.state.uploads
    claimed = store.claim(job['video_ids'])

    def release():
        store.finish(claimed)
        claimed.clear()

    async def worker():
        try:
            async with app.state.slots:
                await run(job, flag.is_set, credential_provider=credentials)
        finally:
            release()
    task = asyncio.create_task(worker())
    app.state.processes[jid] = task, flag
    if job['action'] in MODEL_ACTIONS:
        app.state.model_jobs.add(jid)
    def cleanup(finished):
        release()  # A task can be canceled before entering worker().
        if app.state.processes.get(jid,(None,))[0] is finished:
            app.state.processes.pop(jid,None)
            app.state.model_jobs.discard(jid)
            # Cancellation before entering run() never reaches its finally.
            if job['status'] == 'queued':
                interrupt(job)
                persist(job)
    task.add_done_callback(cleanup)
    return public_job(job.copy())


async def stop(job):
    running = app.state.processes.get(job['id'])
    if running:
        task, flag = running
        request_stop(task, flag)
        # Never interrupt a writer twice if cancellation and deletion overlap.
        await asyncio.shield(asyncio.gather(task, return_exceptions=True))
    elif job['status'] in ACTIVE:
        await stop_external(job)


async def stop_external(job):
    marker = cli_stop_path(job)
    if marker is not None:
        marker.touch()
    deadline = asyncio.get_running_loop().time() + 60
    while True:
        # The owner publishes a terminal state only after draining all writers.
        # Check its liveness first, in case it completed just before exiting.
        alive = owner_alive(job)
        current = read_job(job['id'])
        if current['status'] not in ACTIVE:
            if marker is not None:
                marker.unlink(missing_ok=True)
            return
        if current.get('owner_pid') != job.get('owner_pid') or cli_stop_path(current) != marker:
            raise HTTPException(409, 'This job has restarted. Refresh the page and try again.')
        if not alive:
            interrupt(current)
            persist(current)
            return
        if marker is None:
            raise HTTPException(409, 'This job is running in another process. Wait for it to finish and try again.')
        if asyncio.get_running_loop().time() >= deadline:
            raise HTTPException(409, 'The CLI job has been asked to stop. Wait for it to finish writing files and try again.')
        await asyncio.sleep(.1)


@app.get('/api/jobs')
def jobs():
    return dict(jobs=[public_job(job) for job in list_jobs()], max_parallel_jobs=CFG['max_parallel_jobs'])


@app.get('/api/library')
def get_library():
    return dict(groups=library(), **jobs(), providers=list(PROVIDERS.values()), **credential_status(),
                max_depth=CFG['max_depth'], max_depth_limit=MAX_DEPTH_LIMIT,
                split_review_rounds=CFG['split_review_rounds'], split_review_max_frames=CFG['split_review_max_frames'],
                mode_review_rounds=CFG['mode_review_rounds'], global_review_rounds=CFG['global_review_rounds'])


@app.get('/api/health')
def health():
    return {'app':'tsmagent','version':VERSION,'ok':True,'independent_analysis':True,'leaf_graph':True,
            'session_credentials':True,'multi_provider':True,'temporary_uploads':True,
            'neutral_prompts':True,'event_review':True,
            'split_review':True,'split_review_rounds':CFG['split_review_rounds'],
            'split_review_max_frames':CFG['split_review_max_frames'],
            'mode_review':True,'mode_review_rounds':CFG['mode_review_rounds'],
            'global_review':True,'global_review_rounds':CFG['global_review_rounds'],
            'global_review_max_frames':CFG['global_review_max_frames'],
            'event_review_max_frames':min(CFG['event_review_max_frames'], MAX_BASE64_IMAGES)}


class VideoResponse(FileResponse):
    """Hold a read lease through the last byte of a ranged preview."""

    def __init__(self, path, media_type, store, item):
        super().__init__(path, media_type=media_type)
        self.store, self.item = store, item

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.store.end_read(self.item)


async def video_response(vid, *, cover):
    store = app.state.uploads
    item = store.begin_read(vid)
    try:
        _, src = lookup(vid)
        if cover:
            dest = item.folder/'cover.jpg' if item else DATA/'cover'/f'{vid}.jpg'
            if not dest.is_file():
                await run_writer(thumbnail, src, dest)
            return VideoResponse(dest, 'image/jpeg', store, item)
        cache = item.folder if item else DATA/'previews'
        dest = await run_writer(browser_video, src, cache)
        return VideoResponse(dest, 'video/mp4', store, item)
    except BaseException:
        store.end_read(item)
        raise


@app.get('/api/videos/{vid}/cover')
async def cover(vid:str):
    return await video_response(vid, cover=True)


@app.get('/api/videos/{vid}/play')
async def play(vid:str):
    return await video_response(vid, cover=False)


async def stage_files(files, job=None):
    store = app.state.uploads
    staged = []
    expected = job['source_files'] if job is not None else None
    try:
        # Keep ownership of even a completed copy if the client disconnects
        # before the decoder thread returns.
        await run_writer(lambda: staged.extend(store.stage(files, expected)))
        if job is not None:
            current = editable_job(job['id'])
            require(current.get('source_files') == expected, 'Refresh this job and try again.')
        store.install(staged)
        return [item.video for item in staged]
    except BaseException:
        for item in staged:
            store.discard(item.folder)
        raise


@app.post('/api/upload')
async def upload(files:list[UploadFile]):
    return dict(videos=await stage_files(files))


class VideoIds(BaseModel):
    video_ids: list[str]


@app.post('/api/uploads/release')
async def release_uploads(body:VideoIds):
    app.state.uploads.release(body.video_ids)
    return {'ok':True}


@app.post('/api/uploads/keepalive')
async def keep_uploads(body:VideoIds):
    app.state.uploads.touch(body.video_ids)
    return {'ok':True}


@app.get('/api/jobs/{jid}/sources')
async def sources_status(jid:str):
    return dict(sources_available=sources_available(read_job(jid)))


@app.post('/api/jobs/{jid}/sources')
async def attach_sources(jid:str, files:list[UploadFile]):
    job = editable_job(jid)
    require(job.get('source_files') and job['status'] not in ACTIVE, 'This job cannot accept source videos.')
    await stage_files(files, job)
    return status(jid)


class JobBody(BaseModel):
    name: str = Field(default='Video analysis',max_length=140)
    video_ids: list[str]
    quality: Literal['fast','standard','fine']='standard'
    strategy: Literal['baseline','lite','full']='full'
    max_depth: int = Field(default_factory=lambda: CFG['max_depth'], strict=True, ge=1, le=MAX_DEPTH_LIMIT)
    clips: bool=False
    refresh: bool=True  # accepted for old clients, cannot turn off independent analysis


@app.post('/api/jobs')
async def create_job(body:JobBody):
    require(len(body.video_ids) <= credentials().max_images,
            'Increase Max images per request to at least the number of selected videos.')
    return schedule(new_job(**body.model_dump()))


@app.get('/api/jobs/{jid}')
def status(jid:str):
    try:
        return public_job(detail(read_job(jid)))
    except FileNotFoundError:
        raise HTTPException(404, 'The analysis results are missing or have been deleted.') from None


@app.post('/api/jobs/{jid}/cancel')
async def cancel(jid:str):
    require(jid not in app.state.deleting, 'This job is being deleted.')
    job = read_job(jid)
    require(job['status'] in ACTIVE,'Only queued or running jobs can be canceled.')
    await stop(job)
    return public_job(read_job(jid))


@app.delete('/api/jobs/{jid}')
async def delete_job(jid:str):
    require(jid not in app.state.deleting, 'This job is being deleted.')
    job = read_job(jid)
    app.state.deleting.add(jid)
    try:
        await stop(job)
        # A disconnected client must not release the guard during removal.
        await run_writer(remove_job, jid)
        if job.get('source_files'):
            app.state.uploads.release(job['video_ids'])
        return dict(id=jid, deleted=True)
    except OSError:
        raise HTTPException(409, 'Could not delete the job files. Close any open reports or clips and try again.') from None
    finally:
        app.state.deleting.discard(jid)


@app.post('/api/jobs/{jid}/retry')
async def retry(jid:str):
    job = editable_job(jid)
    require(job['status'] in {'failed','cancelled'},'Only failed or canceled jobs can be retried.')
    require_sources(job)
    if job['action'] in MODEL_ACTIONS:
        credentials()
    job['max_depth'] = depth_for(job)
    if job['action']=='analyze':
        # A failed export can leave clips cut at obsolete model boundaries.
        while directory(job).exists():
            job['revision'] += 1
    job.update(status='queued',step='Queued for retry',error='',progress=0,refresh=True,
               logs=[],usage=empty_usage())
    persist(job)
    return schedule(job)


class Boundary(BaseModel):
    video_id:str
    stage_id:str
    end:FiniteFloat
    start:FiniteFloat|None=None


@app.patch('/api/jobs/{jid}/boundary')
async def patch_boundary(jid:str, body:Boundary):
    job = editable_job(jid)
    require(job['status']=='completed','This operation requires a completed analysis.')
    result = detail(job)['result']
    move_boundary(result['tasks'],body.video_id,body.stage_id,body.end)
    require_sources(job)
    prepare(job,'boundary',body.model_dump())
    schedule(job)
    task, _ = app.state.processes[jid]
    await asyncio.shield(asyncio.gather(task, return_exceptions=True))
    job = read_job(jid)
    if job['error']:
        raise ValueError(job['error'])
    return status(jid)


class Review(BaseModel):
    video_id:str
    start:FiniteFloat
    end:FiniteFloat


@app.post('/api/jobs/{jid}/inspect')
async def inspect(jid:str,body:Review):
    job = editable_job(jid)
    require_sources(job)
    require(body.video_id in job['video_ids'],'Select a video from this job.')
    require(0<=body.start<body.end<=lookup(body.video_id)[0]['video']['duration']+0.01,'The review interval must fall within the video and end after it starts.')
    credentials()
    prepare(job,'inspect',body.model_dump())
    return schedule(job)


@app.post('/api/jobs/{jid}/hierarchy')
async def hierarchy(jid:str):
    job = editable_job(jid)
    require(job['status']=='completed','This operation requires a completed analysis.')
    require(job['strategy']=='full','Only Full analysis supports rebuilding substages.')
    require(depth_for(job) > 1,'Maximum depth is set to one. Rebuilding substages requires at least two levels.')
    result = detail(job)['result']
    require(all(result.get('events',{}).get(v) for v in job['video_ids']),'Saved event records are missing for one or more videos.')
    credentials()
    require_sources(job)
    prepare(job,'hierarchy')
    return schedule(job)


@app.post('/api/jobs/{jid}/export')
async def export(jid:str):
    job = editable_job(jid)
    require_sources(job)
    prepare(job,'export')
    return schedule(job)


ALLOWED = {'report.html','tsm_graph.svg','tsm.json','segments.csv','modes.csv',
           'flow.html','flow_manifest.json','flows.zip',
           'usage.json','events.json','event_review.json','split_review.json','mode_review.json','global_review.json',
           'evidence.json','clips.zip'}


@app.get('/api/jobs/{jid}/files/{name:path}')
def files(jid:str,name:str):
    job = read_job(jid)
    require(job['status']=='completed','Results are not ready yet.')
    base = directory(job).resolve()
    patterns = (r'keyframes/V\d+/\d+\.jpg',r'clips/(?:[TSM]\d+/)+V[\d_-]+\.mp4',
                r'flows/(?:overall|V\d+)(?:_L\d+)?\.(?:svg|png)',r'flows/frames/V\d+_\d+_[ab]\.jpg')
    if name not in ALLOWED and not any(re.fullmatch(pattern,name) for pattern in patterns):
        raise HTTPException(404)
    path = (base/name).resolve()
    if not path.is_relative_to(base):
        raise HTTPException(404)
    if name=='clips.zip':
        require(job['clips'],'Export the video clips first.')
        if not path.is_file():
            tmp = base/(uuid4().hex+'.zip')
            with ZipFile(tmp,'w',ZIP_STORED,allowZip64=True) as z:
                for p in sorted((base/'clips').rglob('*.mp4')):
                    z.write(p,p.relative_to(base))
                z.write(base/'segments.csv','segments.csv')
            tmp.replace(path)
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path,media_type={'html':'text/html','svg':'image/svg+xml','mp4':'video/mp4',
                                          'csv':'text/csv'}.get(path.suffix[1:]))


app.mount('/', StaticFiles(directory=ROOT/'frontend'/'dist', html=True), name='ui')
