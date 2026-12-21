"""Print fresh observations without saving them for subsequent jobs."""
import asyncio
import sys
from agents.observer import observe
from agents.sampling import temporary_frames
from core.config import CFG
from core.library import sample_videos
from core.qwen_client import Qwen
from tools.media import probe


@temporary_frames
async def run(*, frame_dir):
    parts = sorted(sample_videos(), reverse=True)
    if not parts:
        print('No sample videos found. Add a video to Sample/1 and try again.', file=sys.stderr)
        return 1
    model = Qwen()
    sem = asyncio.Semaphore(CFG['max_concurrency'])
    async def one(path):
        async with sem:
            obs, _ = await observe(model, path, round(probe(path)['duration'],4), CFG['quality']['standard'], frame_dir)
            print(path.name, obs['task'], [e['action'] for e in obs['events']], flush=True)
    try:
        await one(parts[0])
        if '--all' in sys.argv:
            async with asyncio.TaskGroup() as group:
                for path in parts[1:]:
                    group.create_task(one(path))
    finally:
        await model.close()
        print(model.usage)

if __name__ == '__main__':
    raise SystemExit(asyncio.run(run()))
