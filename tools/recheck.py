"""Recheck label consistency in an existing run without rescanning or retransmitting video."""
import asyncio
import sys
from core.jobs import job_path, run, prepare
from core.library import load

async def main(ids):
    for jid in ids:
        job = load(job_path(jid))
        prepare(job,'labels')
        await run(job,verbose=True)
        if job['error']:
            raise RuntimeError(job['error'])

if __name__=='__main__':
    asyncio.run(main(sys.argv[1:]))
