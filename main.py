import argparse
import asyncio
from pathlib import Path
import httpx
from core.config import CFG, DEFAULT_PORT, MAX_DEPTH_LIMIT, VERSION
from core.jobs import ACTIVE, cli_stop_path, directory, interrupt, new_job, persist, run
from core.library import register, EXT


async def batch(args):
    groups = []
    combined = []
    for index,folder in enumerate(args.input):
        paths = [folder] if folder.is_file() else sorted(f for f in folder.iterdir() if f.suffix.lower() in EXT and f.is_file())
        ids = [register(p)['id'] for p in paths]
        if args.combine:
            combined.extend(ids)
            if index+1 != len(args.input):
                continue
            ids = list(dict.fromkeys(combined))
        if not 1 <= len(ids) <= 24:
            raise ValueError(f'Expected 1 to 24 videos for the job created from {folder}.')
        groups.append(('Combined analysis' if args.combine else folder.stem, ids))

    slots = asyncio.Semaphore(CFG['max_parallel_jobs'])

    async def watch(task, marker):
        # Interrupt a semaphore wait or a pending network request promptly.
        while not marker.is_file():
            await asyncio.sleep(.15)
        task.cancel()

    async def process(job):
        marker = cli_stop_path(job)
        watcher = asyncio.create_task(watch(asyncio.current_task(), marker))
        try:
            async with slots:
                await run(job, cancelled=marker.is_file, verbose=True)
        except asyncio.CancelledError:
            # Queued jobs have not entered run() and need their own final state.
            if job['status'] in ACTIVE:
                interrupt(job)
                persist(job)
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        print(job['id'], job['status'], job['usage'], directory(job), flush=True)
        return job['status'] == 'completed'

    jobs = [new_job(name, ids, args.quality, args.strategy, args.clips, cli=True,
                    max_depth=getattr(args, 'max_depth', CFG['max_depth']))
            for name, ids in groups]
    completed = await asyncio.gather(*(process(job) for job in jobs))
    return 0 if all(completed) else 1


def workbench_ready(client):
    # A server left running after a move can still answer /api/health.
    try:
        health = client.get('/api/health').raise_for_status().json()
        return (isinstance(health, dict) and health.get('app') == 'tsmagent'
                and health.get('version') == VERSION
                and health.get('session_credentials') is True and health.get('multi_provider') is True
                and health.get('temporary_uploads') is True
                and health.get('ok') is True and health.get('independent_analysis') is True
                and health.get('leaf_graph') is True and health.get('mode_review') is True
                and health.get('global_review') is True and health.get('split_review') is True
                and all(client.head(path).status_code == 200 for path in ('/', '/app.js', '/app.css')))
    except (httpx.HTTPError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(
        description=f'TSM Agent {VERSION} analyzes tasks, stages and modes in demonstration videos.',
        epilog='Configure the workbench under API settings. For --input set TSM_PROVIDER (qwen, openai, responses, '
               'openrouter, gemini, anthropic, ollama or compatible), TSM_MODEL, TSM_BASE_URL, TSM_API_KEY '
               'and optionally TSM_MAX_IMAGES. Qwen also accepts DASHSCOPE_API_KEY and DASHSCOPE_BASE_URL.')
    parser.add_argument('--input', type=Path, nargs='+', help='Create a separate job for each input file or directory.')
    parser.add_argument('--clips', action='store_true', help='Export MP4 clips grouped by mode.')
    parser.add_argument('--combine',action='store_true',help='Analyze all inputs in one job and let the model identify distinct tasks.')
    parser.add_argument('--quality', choices=('fast','standard','fine'), default='standard',
                        help='Frame sampling preset (default: %(default)s).')
    parser.add_argument('--strategy', choices=('baseline','lite','full'), default='full',
                        help='Analysis strategy (default: %(default)s). Use baseline for Direct analysis.')
    parser.add_argument('--max-depth', type=int, choices=range(1, MAX_DEPTH_LIMIT+1),
                        default=CFG['max_depth'], metavar=f'1–{MAX_DEPTH_LIMIT}',
                        help='Maximum stage depth for Full analysis (default: %(default)s). Lite and Direct use one level.')
    parser.add_argument('--refresh',action='store_true',help='Retained for compatibility. Every analysis samples new frames and calls the selected model.')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='Local workbench port (default: %(default)s).')
    parser.add_argument('--open', action='store_true', help='Open the local workbench in your default browser.')
    args = parser.parse_args()
    if args.input:
        return asyncio.run(batch(args))
    import uvicorn
    from server.app import app
    if args.open:
        import threading, time, webbrowser
        url = f'http://127.0.0.1:{args.port}'
        with httpx.Client(base_url=url, trust_env=False, timeout=1) as client:
            if workbench_ready(client):
                webbrowser.open(url)
                return 0

        def launch():
            with httpx.Client(base_url=url, trust_env=False, timeout=1) as client:
                for _ in range(40):
                    time.sleep(.25)
                    if workbench_ready(client):
                        webbrowser.open(url)
                        return

        threading.Thread(target=launch, daemon=True).start()
    uvicorn.run(app,host='127.0.0.1',port=args.port,access_log=False)


if __name__=='__main__':
    raise SystemExit(main())
