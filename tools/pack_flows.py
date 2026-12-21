"""Build a portable, playable set of flow diagrams from completed local analyses."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from agents.grouping import rename_text, rename_tree
from core.config import OUTPUT
from core.jobs import directory, job_path
from core.library import load, lookup
from core.tree import walk
from tools import media
from tools.exporter import _index
from tools.flow import publish
from tools.flow_data import shared_mapping


def combine(results):
    """Use disjoint tasks as separate branches. Preserve the saved boundaries at every depth."""
    videos, tasks, shared = [], [], {}
    for number, result in enumerate(results,1):
        mapping = {f'V{i+1}': f'V{len(videos)+i+1}' for i in range(len(result['videos']))}
        videos.extend(result['videos'])
        reviewed = shared_mapping(result)
        for task in result['tasks']:
            combined = rename_tree(task,len(tasks)+1,mapping) if len(results)>1 else task
            tasks.append(combined)
            if not reviewed:
                continue
            # Independent analyses can both use e.g. G1 and D1 for unrelated phenomena.
            prefix = f'R{number}-' if len(results)>1 else ''
            codes = {m['id'] for _,m,_ in walk(task['stages'])}
            for code in sorted(codes & reviewed.keys()):
                row = reviewed[code]
                ident = combined['id']+code if len(results)>1 else code
                shared[ident] = dict(node_id=prefix+row['node_id'], dynamics_id=prefix+row['dynamics_id'],
                                     name=rename_text(row['name'],mapping,{}),
                                     description=rename_text(row['description'],mapping,{}))
    if not videos or not tasks:
        raise ValueError('No analysis results are available.')
    if len({v['id'] for v in videos}) != len(videos):
        raise ValueError('The selected jobs contain duplicate videos. Choose one analysis per video.')
    output = dict(videos=videos,tasks=tasks)
    if shared:
        output['global_review'] = dict(mapping=shared)
    return output


def pack(results, target, title):
    if target.suffix.lower()!='.zip' or target.exists():
        raise ValueError('Choose a .zip filename that is not already in use.')
    combined = combine(results)
    videos = combined['videos']
    sources = [lookup(v['id'])[1] for v in videos]
    nodes, rows, _, _ = _index(combined, clips=False)
    urls = ['' if media.is_upload(path) else f'media/V{i+1:02d}.mp4' for i, path in enumerate(sources)]
    target.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        out = Path(folder)
        publish(out,videos,sources,urls,nodes,rows,title,portable=True)
        if 'global_review' in combined:
            # Only the active mapping belongs in a portable graph, not private review evidence.
            (out/'global_review.json').write_text(json.dumps(combined['global_review'],
                ensure_ascii=False, indent=2, allow_nan=False),'utf-8')
        with media._atomic(target) as tmp:
            with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=2) as archive:
                for path in sorted(out.rglob('*')):
                    if path.is_file() and not (path.parent.name=='frames' and path.suffix=='.json'):
                        archive.write(path,path.relative_to(out))
                for path,url in zip(sources,urls):
                    if not url:
                        continue
                    playable = media.browser_video(path,out/'previews')
                    archive.write(playable,url,compress_type=ZIP_STORED)
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs',nargs='+')
    parser.add_argument('--output',type=Path,default=OUTPUT/'tsm-graphs.zip')
    parser.add_argument('--title',default='Video mode paths')
    args=parser.parse_args()
    results=[]
    for jid in args.jobs:
        job=load(job_path(jid))
        if job['status']!='completed':
            parser.error(f'Job {jid} has not finished.')
        results.append(load(directory(job)/'tsm.json'))
    print(pack(results,args.output,args.title))


if __name__=='__main__':
    main()
