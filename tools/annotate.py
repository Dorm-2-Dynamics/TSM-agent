"""Create a documented, local-only label correction. No model invocation."""
import argparse
import asyncio
from core.jobs import job_path, run, prepare
from core.library import load


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('job_id')
    parser.add_argument('node')
    parser.add_argument('name')
    parser.add_argument('--description')
    parser.add_argument('--reason',required=True)
    args=parser.parse_args()
    job=load(job_path(args.job_id))
    prepare(job,'annotate',vars(args))
    asyncio.run(run(job))
    if job['error']:
        raise RuntimeError(job['error'])
    print(job['id'],job['revision'],job['step'])


if __name__=='__main__':
    main()
