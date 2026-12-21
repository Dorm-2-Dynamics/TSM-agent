"""Observed transitions, including their supporting trajectory identities."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from tools import media


def shared_mapping(result):
    """Edits can invalidate the previous review. Keep its audit out of the live graph."""
    review = result.get('global_review') or {}
    return {} if review.get('stale') else review.get('mapping', {})


def segments(nodes, rows):
    """Numeric keys are local to this snapshot. User/model text never becomes a path."""
    items, shared_keys = [], {}
    for i, row in enumerate(rows):
        stage, mode = (nodes[j] for j in row['chain'][-2:])
        vid = row['video']
        stem = f'flows/frames/V{vid+1:02d}_{i:05d}'
        items.append(dict(index=i, video=vid, start=row['start'], end=row['end'],
                          key='n'+str(row['chain'][-1]), depth=(len(row['chain'])-1)//2,
                          chain=row['chain'], task=nodes[row['chain'][0]]['name'],
                          stage=stage['name'], name=mode['name'], code=mode['id'],
                          description=mode['desc'], uncertain=row['uncertain'],
                          first=stem+'_a.jpg', last=stem+'_b.jpg', pts=None, clip=row['clip']))
        if shared := mode.get('shared'):
            # Intern IDs instead of embedding arbitrary external identifiers in SVG attributes.
            # A dynamics class may contain several distinct progress states.
            key = shared_keys.setdefault(shared['node_id'], 'g'+str(len(shared_keys)))
            items[-1].update(key=key, node_id=shared['node_id'], dynamics_id=shared['dynamics_id'],
                             name=shared['name'], description=shared['description'],
                             tree_name=mode['name'], tree_description=mode['desc'])
    return items


def capture(out, sources, items):
    """One forward decode per recording for every level of its hierarchy."""
    jobs = defaultdict(list)
    for row in items:
        jobs[row['video']].append(row)

    def one(entry):
        vid, records = entry
        path = sources[vid]
        if not path.is_file():
            # An imported annotation set can still be inspected without its original video.
            return
        pairs = [(r['start'],r['end'],out/r['first'],out/r['last']) for r in records]
        stamp = media._key(path,'flow-v1',[(a,b) for a,b,_,_ in pairs])
        manifest = out/'flows'/'frames'/f'V{vid+1:02d}.json'
        times = None
        if manifest.exists() and all(p.is_file() for pair in pairs for p in pair[2:]):
            try:
                data = json.loads(manifest.read_text('utf-8'))
                if data['stamp']==stamp and len(data['pts'])==len(records):
                    times=data['pts']
            except (ValueError,OSError,KeyError):
                pass
        if times is None:
            times = media.mode_frames(path,pairs)
            with media._atomic(manifest) as file:
                file.write_text(json.dumps(dict(stamp=stamp,pts=times)),'utf-8')
        for r,pts in zip(records,times):
            r['pts']=pts
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(one,jobs.items()))


def paths_at(items, n_videos, depth):
    """Choose a non-overlapping cut of the tree, retaining unsplit leaves on shorter branches."""
    by_video = [[] for _ in range(n_videos)]
    for r in items:
        if r['depth']<=depth:
            by_video[r['video']].append(r)
    result=[]
    for group in by_video:
        chosen=[]
        for r in group:
            if r['depth']<depth and any(
                    q['depth']==r['depth']+1 and q['chain'][:len(r['chain'])]==r['chain']
                    and q['start']>=r['start'] and q['end']<=r['end'] for q in group):
                continue
            chosen.append(r)
        result.append([r['index'] for r in sorted(chosen,key=lambda r:(r['start'],r['end'],r['index']))])
    return result


def transitions(items, paths):
    """Each directed edge counts distinct videos and retains every occurrence for playback."""
    nodes, edges, routes = {}, {}, []
    shared = any('node_id' in items[i] for path in paths for i in path)
    for v,path in enumerate(paths):
        if not path:
            continue
        order = ['start'] + [items[i]['key'] for i in path] + ['end']
        routes.append(order)
        for pos, key in enumerate(order):
            item = nodes.setdefault(key,dict(members=[],segments=[]))
            if not item['members'] or item['members'][-1]!=v:
                item['members'].append(v)
            if key not in ('start','end'):
                index = path[pos-1]
                item['segments'].append(index)
                if shared:
                    # A pair of incident edges alone does not imply an observed passage.
                    # Store every visit, including several visits in the same recording.
                    seg = items[index]
                    if 'node_id' in seg and 'node_id' not in item:
                        item.update({k:seg[k] for k in ('node_id','dynamics_id','name','description')})
                    item.setdefault('occurrences', []).append(dict(
                        video=v, segment=index, previous=path[pos-2] if pos>1 else None,
                        next=path[pos] if pos<len(path) else None,
                        previous_key=order[pos-1], next_key=order[pos+1]))
            if pos:
                a,b=order[pos-1:pos+1]
                edge = edges.setdefault((a,b),dict(source=a,target=b,members=[],segments=[],occurrences=[]))
                if not edge['members'] or edge['members'][-1]!=v:
                    edge['members'].append(v)
                before = path[pos-2] if pos>1 else None
                after = path[pos-1] if pos<=len(path) else None
                edge['occurrences'].append([before,after])
                edge['segments'].append(after if after is not None else before)
    return dict(paths=paths,nodes=nodes,edges=list(edges.values())), routes
