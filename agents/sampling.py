"""Short-lived input images. Exported evidence is handled separately."""
import asyncio
import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory

from core import config
from tools.media import sample_frames


@contextmanager
def frame_workspace():
    config.DATA.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'frames-{os.getpid()}-', dir=config.DATA) as folder:
        yield Path(folder)


def temporary_frames(fn):
    @wraps(fn)
    async def run(*args, **kwargs):
        with frame_workspace() as frame_dir:
            return await fn(*args, **kwargs, frame_dir=frame_dir)
    return run


async def sample(path, frame_dir, start, end, fps, width):
    return await run_writer(sample_frames, path, frame_dir, start, end, fps, width)


async def run_writer(fn, *args):
    """Do not remove a job's workspace or outputs until its writer has stopped."""
    writer = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(writer)
    except asyncio.CancelledError:
        # Cancellation cannot stop a thread. A sibling and the job can both
        # request cancellation while the decoder or exporter is still writing.
        drained = asyncio.gather(writer, return_exceptions=True)
        while not drained.done():
            try:
                await asyncio.shield(drained)
            except asyncio.CancelledError:
                continue
        raise
