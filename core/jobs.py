"""Persisted local job state. Each completed revision is immutable."""
import asyncio
from datetime import datetime
import os
import re
import shutil
import threading
import time
from uuid import uuid4

from agents.orchestrator import analyze
from agents.consistency import check_labels
from agents.hierarchy import rebuild
from agents.observer import sample_windows
from agents.sampling import frame_workspace, run_writer, sample
from agents.verifier import inspect
from core.config import DATA, OUTPUT, CFG, depth_for
from core.library import load, save, lookup
from core.qwen_client import ModelClient, empty_usage, public_usage
from core.tree import require, move_boundary, walk, word
from tools.exporter import export_bundle


# Windows may deny os.replace while another thread has the JSON file open.
# Only serialize the short metadata reads and writes, never analysis or export.
_metadata = threading.Lock()
ACTIVE = {'running', 'queued'}
_DEFAULT_DEPTH = object()


def job_path(jid):
    require(re.fullmatch('[0-9a-f]{12}',jid),'Invalid job ID.')
    return DATA/'jobs'/(jid+'.json')


def cli_stop_path(job):
    """Only the batch runner opts into cooperative stopping, once per run."""
    token = job.get('cli_stop_token')
    if isinstance(token, str) and re.fullmatch('[0-9a-f]{32}', token):
        return job_path(job['id']).with_suffix(f'.{token}.stop')
    return None


def persist(job):
    marker = None
    if job['status'] in ACTIVE:
        job['owner_pid'] = os.getpid()
    else:
        job.pop('owner_pid', None)
        marker = cli_stop_path(job)
        job.pop('cli_stop_token', None)
    with _metadata:
        save(job_path(job['id']),job)
    if marker is not None:
        marker.unlink(missing_ok=True)


def load_job(jid):
    with _metadata:
        job = load(job_path(jid))
    require(isinstance(job, dict) and job.get('id') == jid, 'The job ID does not match the record on disk.')
    if 'usage' in job:
        job['usage'] = public_usage(job['usage'])
    return job


def list_jobs():
    jobs = []
    for path in (DATA/'jobs').glob('????????????.json'):
        if not re.fullmatch('[0-9a-f]{12}', path.stem):
            continue
        try:
            job = load_job(path.stem)
            if isinstance(job.get('created_at'), str) and isinstance(job.get('status'), str):
                jobs.append(job)
        except (OSError, ValueError, KeyError):
            # A concurrent deletion or one damaged record must not hide other jobs.
            continue
    return sorted(jobs, key=lambda job: job['created_at'], reverse=True)


def remove_job(jid):
    """After all writers have stopped, remove this job's revisions and record."""
    path = job_path(jid)
    folder = OUTPUT / jid
    require(folder.resolve() == OUTPUT.resolve() / jid and not folder.is_symlink(),
            'Cannot delete the job because its output directory is invalid.')
    if folder.exists():
        shutil.rmtree(folder)
    with _metadata:
        path.unlink()


def interrupt(job, *, restart=False):
    if job.get('action', 'analyze') != 'analyze':
        job.update(status='completed', step='Operation interrupted. Previous results are still available.')
    elif restart:
        job.update(status='failed', step='Analysis interrupted', error='The analysis process exited before it finished. Retry the job.')
    else:
        job.update(status='cancelled', step='Canceled')


def directory(job):
    base = OUTPUT / job['id']
    return base / f"rev{job['revision']}" if job['revision'] else base


def detail(job):
    info = job.copy()
    if job['status']=='completed':
        info['result'] = load(directory(job)/'tsm.json')
        if 'usage' in info['result']:
            info['result']['usage'] = public_usage(info['result']['usage'])
    return info


def new_job(name, video_ids, quality='standard', strategy='full', clips=False, refresh=True,
            *, cli=False, max_depth=_DEFAULT_DEPTH):
    # Always run fresh, including requests from older clients passing refresh=False.
    require(0<len(video_ids)<=24 and len(set(video_ids))==len(video_ids),'Select 1 to 24 distinct videos.')
    require(quality in CFG['quality'] and strategy in {'full','lite','baseline'},'Invalid sampling quality or analysis strategy.')
    if max_depth is _DEFAULT_DEPTH:
        max_depth = CFG['max_depth']
    depth = depth_for(dict(strategy=strategy, max_depth=max_depth))
    uploads = []
    for v in video_ids:
        record = lookup(v)
        if record and record[0].get('upload_digest'):
            uploads.append(dict(id=v, name=record[0]['video']['name'], sha256=record[0]['upload_digest']))
    require(not uploads or len(uploads) == len(video_ids), 'Select all videos from the current upload.')
    job = dict(id=uuid4().hex[:12], name=name.strip() or 'Video analysis',video_ids=video_ids, quality=quality,
               strategy=strategy, max_depth=depth, clips=clips, refresh=True, usage=empty_usage(), status='queued',
               created_at=datetime.now().isoformat(timespec='microseconds'), step='Queued for analysis', progress=0,
               logs=[],error='',revision=0,action='analyze',params={})
    if uploads:
        job['source_files'] = uploads
    if cli:
        job['cli_stop_token'] = uuid4().hex
    persist(job)
    return job


def prepare(job, action, params=None):
    require(job['status']=='completed','This operation requires a completed analysis.')
    job['max_depth'] = depth_for(job)
    if action == 'hierarchy':
        require(job['max_depth'] > 1, 'Maximum depth is set to one. Rebuilding substages requires at least two levels.')
    job.update(action=action,params=params or {},status='queued',error='',progress=0,step='Queued')
    persist(job)


class Stopped(Exception):
    pass


async def run(job, cancelled=lambda:False, verbose=False, *, credential_provider=None):
    tick = time.monotonic()
    previous_elapsed = job['usage']['elapsed_seconds']
    def check():
        if cancelled():
            raise Stopped()
    def update(p, message):
        check()
        job['usage']['elapsed_seconds'] = round(previous_elapsed + time.monotonic()-tick,2)
        job.update(step=message,progress=max(p,job['progress']))
        if not message.startswith('Exporting clips') or p==100:
            job['logs'].append(message)
        if p < 100:
            persist(job)
        if verbose:
            print(job['id'],p,message,flush=True)

    job['usage'] = public_usage(job['usage'])
    model = ModelClient(job['usage'], check, credential_provider=credential_provider)
    action = job['action']
    try:
        if (credential_provider is not None or job.get('cli_stop_token')) and action in ('analyze', 'labels', 'hierarchy', 'inspect'):
            model.configure()
        job['max_depth'] = depth_for(job)
        job.update(status='running', error='', progress=0)
        update(1,'Checking source videos and analysis settings')
        rows = [lookup(v) for v in job['video_ids']]
        videos = [r['video'] for r,_ in rows]
        sources = {r['video']['id']:path for r,path in rows}
        target = job.copy()
        if action=='analyze':
            result = await analyze(model, sources, videos, job,update)
        else:
            target['revision'] += 1
            result = load(directory(job)/'tsm.json')
            if action != 'export' and 'split_review' in result:
                result['split_review']['stale'] = 'This split review is from the original analysis. Later revisions did not repeat it.'
            if action != 'export' and 'mode_review' in result:
                result['mode_review']['stale'] = 'This boundary review is from the original analysis. Later revisions did not repeat it.'
            if action != 'export' and 'global_review' in result:
                result['global_review']['stale'] = 'This revision changed the evidence. The graph now uses the original tree nodes. The global review below is for reference only.'
            params = job['params']
            target['clips'] = action=='export'
            if action=='hierarchy':
                require(job['strategy']=='full','Only Full analysis supports rebuilding substages.')
                update(15,'Reading saved events and locating evidence in the source videos')
                q = CFG['quality'][job['quality']]
                evidence = {}
                with frame_workspace() as frame_dir:
                    for v in videos:
                        check()
                        stamps = evidence[v['id']] = []
                        for a,b in sample_windows(v['duration'],q):
                            frames = await sample(sources[v['id']],frame_dir,a,b,q['fps'],q['width'])
                            stamps.extend(t for t,_ in frames)
                update(40,'Rebuilding substages from saved events while preserving top-level stages')
                count = await rebuild(model, result, evidence, think=job['quality']!='fast',
                                      max_depth=depth_for(job))
                target['clips'] = job['clips']
                update(80,f'Parent modes expanded: {count}. Locating segments in each video')
            if action in ('labels','annotate'):
                update(40,'Checking substage labels against the recorded actions')
                if action=='labels':
                    fixes = await check_labels(model,result['tasks'],result['events'])
                    result.setdefault('label_fixes',[]).extend(fixes)
                else:
                    fixes = [annotate(result, params)]
                result['label_fixes'] = [f for f in result.get('label_fixes',[])
                     if f['original'] != [f['name'],f['description']]]
                update(74,f'Label review complete. Descriptions updated: {len(fixes)}')
                target['clips'] = job['clips']
                # This operation never changes a time range. Reuse the verified encodings.
                if target['clips']:
                    for src in (directory(job)/'clips').rglob('*.mp4'):
                        dst = directory(target)/src.relative_to(directory(job))
                        dst.parent.mkdir(parents=True,exist_ok=True)
                        try:
                            os.link(src,dst)
                        except OSError:
                            pass  # exporter will encode missing clips on non-NTFS volumes
            if action=='boundary':
                update(35,'Adjusting adjacent stage and substage boundaries')
                move_boundary(result['tasks'],params['video_id'],params['stage_id'],params['end'])
                for task in result['tasks']:
                    for _,mode,seg in walk(task['stages']):
                        if seg['video_id']!=params['video_id'] or not seg.get('edited'):
                            continue
                        ev = [e for e in result['events'][seg['video_id']]
                              if e['end']>seg['start'] and e['start']<seg['end']]
                        seg['reason']=' → '.join(e['action'] for e in ev) or mode['description']
                        seg['uncertain']=not ev or any(e.get('uncertain') for e in ev)
                result.setdefault('edits',[]).append(params)
            if action=='inspect':
                v = params['video_id']
                length = next(r['duration'] for r in videos if r['id']==v)
                require(0<=params['start']<params['end']<=length+0.01,'The review interval falls outside the video.')
                update(20,'Sampling more frames to review the selected interval')
                finding = await inspect(model,result['tasks'],sources,v,params['start'],min(length,params['end']),
                                        'Check whether the boundaries and modes in the selected interval match the visible evidence.', CFG['quality'][job['quality']]['review_fps'])
                result.setdefault('reviews',[]).append(finding)
                if finding['revision']:
                    result['warnings'].append(str(finding['revision']))
                update(80,'Review findings: '+finding['finding'])
        check()
        if model.reduced_limits:
            roles = ', '.join(sorted(model.reduced_limits))
            result.setdefault('warnings', []).append(
                f'The provider rejected a large request. Fewer frames were used for these steps: {roles}.')
        update(88,'Exporting evidence frames and segment data')
        result['max_depth'] = job['max_depth']
        result['usage'] = job['usage']
        def progress(done,total):
            update(88+int(done/total*10), f'Exporting clips ({done}/{total})')
        # Drain the writer before a concurrent DELETE can remove its directory.
        await run_writer(export_bundle,result,directory(target),sources,target['clips'],progress)
        check()
        job.update(revision=target['revision'],clips=target['clips'],status='completed')
        update(100,'Analysis report ready'+(' with clips grouped by mode' if job['clips'] else ''))
        save(directory(job)/'usage.json',job['usage'])
        save(directory(job)/'tsm.json',result)
    except (Stopped, asyncio.CancelledError):
        interrupt(job)
    except Exception as exc:
        msg = str(exc)[:360] if isinstance(exc,(ValueError,ConnectionError)) else 'Processing failed. Check the input files and available disk space. Error: '+type(exc).__name__
        job.update(status='failed',step='Processing failed',error=msg)
        job['logs'].append(msg)
        if verbose:
            print(msg,flush=True)
    finally:
        if action!='analyze' and job['status']=='failed':
            interrupt(job)
        try:
            await model.close()
        finally:
            persist(job)
    return job


def annotate(result, params):
    for task in result['tasks']:
        for s,m,_ in walk(task['stages']):
            for node,field in ((s,'goal'),(m,'description')):
                if node['id']!=params['node']:
                    continue
                previous = [node['name'], node[field]]
                node['name'] = word(params['name'])
                if params.get('description'):
                    node[field] = word(params['description'])
                edit = dict(original=previous,id=node['id'],name=node['name'],description=node[field],
                            reason=word(params['reason']),source='reviewer')
                result.setdefault('label_fixes',[]).append(edit)
                return edit
    raise ValueError('Stage or mode not found.')
