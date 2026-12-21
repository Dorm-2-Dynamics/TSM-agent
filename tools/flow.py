"""Publish one complete TSM graph using the deepest available segments per video."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from tools import media
from tools.flow_data import capture, paths_at, segments, transitions
from tools.flow_svg import overview, quantity, route, write_view


def with_playback(template):
    """Inline the shared media resolver so downloaded reports remain standalone."""
    script = Path(__file__).with_name('playback.js').read_text('utf-8')
    return template.replace('/* PLAYBACK */', script)


def flow_template():
    return with_playback(Path(__file__).with_name('flow.html').read_text('utf-8'))


def publish(out, videos, sources, local_urls, nodes, rows, name, *, portable=False):
    items=segments(nodes,rows)
    # Color the primary paths first, independent of how many children a mode has.
    modes=sorted((i for i,n in enumerate(nodes) if n['kind']=='M'),
                 key=lambda i:nodes[i]['code'].count('/'))
    keys={node:color for color,node in enumerate(modes)}
    colors={}
    for item in items:
        item['color']=colors.setdefault(item['key'], keys[item['chain'][-1]])
    capture(out,sources,items)
    depth=max((r['depth'] for r in items),default=1)
    paths=paths_at(items,len(videos),depth)
    graph,routes=transitions(items,paths)
    count=len(graph['nodes'].keys()-{'start','end'})
    parts=sum(map(len,paths))
    info = " / ".join((quantity(len(routes), "video"), quantity(parts, "leaf segment"), quantity(count, "mode")))
    info += "  ·  Edge labels count videos."
    if any('node_id' in n for n in graph['nodes'].values()):
        info += " See each video for its path."
    total=write_view(out,'overall','Full TSM graph  ·  '+name,info,overview(items,graph,routes))
    singles=[]
    for v,path in enumerate(paths):
        video=videos[v]
        info = f"{quantity(len(path), 'segment')} / {video['duration']:.2f} s  ·  First frame on the left, last on the right."
        singles.append(write_view(out,f'V{v+1:02d}','Mode path  ·  '+video['name'],info,
                                  route(items,path,video)))
    # Preserve the manifest format for existing replay and downstream readers.
    graph.update(depth=depth,overview=total['src'],figures=[v['src'] for v in singles])
    views=[dict(overview=total,videos=singles)]
    index=dict(name=name,videos=videos,segments=items,levels=[graph])
    images=[graph['overview'],*graph['figures']]
    with media._atomic(out/'flow_manifest.json') as tmp:
        tmp.write_text(json.dumps(index,ensure_ascii=False,indent=2,allow_nan=False),'utf-8')
    with media._atomic(out/'flows.zip') as tmp:
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=2) as archive:
            archive.write(out/'flow_manifest.json','flow_manifest.json')
            for stem in images:
                for ext in ('.svg','.png'):
                    archive.write(out/(stem+ext),stem+ext)
    # Only external CLI sources may have a persistent playback URL or preview.
    playback=['' if media.is_upload(path) else url for path, url in zip(sources, local_urls, strict=True)]
    if not portable:
        for vid,path in enumerate(sources):
            if not playback[vid] or not path.is_file() or not any(i['video']==vid and not i['clip'] for i in items):
                continue
            playable=media.browser_video(path,out/'flows'/'media')
            if playable!=path:
                playback[vid]=playable.relative_to(out).as_posix()
    payload=json.dumps(dict(**index,sources=playback,views=views,portable=portable),ensure_ascii=False,
                       separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    with media._atomic(out/'flow.html') as tmp:
        tmp.write_text(flow_template().replace('<!--DATA-->',payload),'utf-8')
