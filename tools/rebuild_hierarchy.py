"""Revisit saved event descriptions without sending any new frames to the model."""
import asyncio
import sys

from core.jobs import directory, job_path, prepare, run
from core.library import load
from core.tree import require


async def main(jid):
    job = load(job_path(jid))
    require(job['strategy']=='full' and job['status']=='completed','Select a completed job that used Full analysis.')
    result = load(directory(job)/'tsm.json')
    require(all(result.get('events',{}).get(v) for v in job['video_ids']),'The job is missing saved event records.')
    prepare(job,'hierarchy')
    await run(job,verbose=True)
    if job['error']:
        raise SystemExit(job['error'])
    print(directory(job))


if __name__=='__main__':
    asyncio.run(main(sys.argv[1]))
