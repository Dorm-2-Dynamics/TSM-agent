"""Editable SVG views for one recording and the set of observed transitions."""
from __future__ import annotations
import base64
from html import escape
from math import ceil
import os
from pathlib import Path
import re
from unicodedata import east_asian_width

from tools import media
from tools.flow_layout import layout

INK, MUTED, LINE = '#15263f', '#546982', '#768ca6'
PALETTE = [
    ('#2554c7','#eef4ff'), ('#087869','#e6f7f2'), ('#8543a3','#f7f0fd'), ('#ac5216','#fff4e7'),
    ('#056f9a','#e9f7fb'), ('#ad3863','#fdf0f6'), ('#4855b1','#eff0ff'), ('#61761e','#f5f9e4'),
    ('#8e413c','#fdf1ed'), ('#126c46','#eff8f1'), ('#6742c4','#f3f0ff'), ('#63512f','#fcf7ea')]
FONT = "'Segoe UI',Arial,'Helvetica Neue',sans-serif"


def clean(value):
    return escape(re.sub('[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]', '', str(value)))


def quantity(count, noun):
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def wrap(value, limit, lines=1):
    """Wrap English labels at word boundaries and fit unbroken IDs and wide glyphs."""
    rest = str(value).strip().replace("\n", " ")
    rows = []
    while rest and len(rows) < lines:
        width = 0
        for i, char in enumerate(rest):
            if east_asian_width(char) in "WF":
                width += 1
            elif char in " .,:;·|ilIjt'":
                width += .32
            elif char in "MWmw":
                width += .9
            else:
                width += .68 if char.isupper() else .58
            if width <= limit:
                continue
            if len(rows) == lines - 1:
                rows.append(rest[:max(0, i - 1)].rstrip() + "…")
                return rows
            gap = rest.rfind(" ", 0, i + 1)
            cut = gap if gap > 0 else max(1, i)
            rows.append(rest[:cut])
            rest = rest[cut:].lstrip()
            break
        else:
            rows.append(rest)
            break
    return rows or [""]


def text(x,y,value,size=14,color=INK,weight=400,anchor='start'):
    return (f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{clean(value)}</text>')


def rect(x,y,w,h,r,bg,stroke='none',sw=1,cls=''):
    return (f'<rect class="{cls}" x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" '
            f'fill="{bg}" stroke="{stroke}" stroke-width="{sw:g}"/>')


def symbol(x,y,k,color):
    shapes = ['<circle r="6.5"/>','<rect x="-6" y="-6" width="12" height="12" rx="2"/>',
              '<path d="M0 -8L8 0L0 8L-8 0Z"/>','<path d="M0 -8L8 6H-8Z"/>',
              '<path d="M-7 -6H7L0 7Z"/>','<path d="M-7 -2H-2V-7H2V-2H7V2H2V7H-2V2H-7Z"/>',
              '<path d="M-7 0L-4 -6H4L7 0L4 6H-4Z"/>']
    return f'<g transform="translate({x:g} {y:g})" fill="{color}">{shapes[k%len(shapes)]}</g>'


def timecode(t):
    cs=round(t*100)
    return f'{cs//6000:02}:{(cs//100)%60:02}.{cs%100:02}'


def graphics(w,h,content):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{w:g}" height="{h:g}" viewBox="0 0 {w:g} {h:g}" font-family="{FONT}" '
            'lang="en" role="group"><defs><marker id="tip" markerUnits="userSpaceOnUse" markerWidth="10" '
            'markerHeight="12" orient="auto" refX="8" refY="6"><path fill="#768ca6" '
            'd="M0 1 L9 6 L0 11 L2 6 Z"/></marker></defs>'+content+'</svg>')


def route(items, path, video):
    """A compact serpentine path. Keep the camera's full field of view in both cells."""
    n=len(path)
    cols=n if n<=4 else min(4,ceil(n/ceil(n/4)))
    cols=max(1,cols)
    rows=ceil(max(n,1)/cols)
    cell=160
    ratio=video['height']/max(video['width'],1)
    frame_h=round(max(76,min(177,cell*ratio)))
    w,h,gx,gy,pad=364,frame_h+118,46,48,18
    W=cols*w+(cols-1)*gx+pad*2
    H=rows*h+(rows-1)*gy+pad*2
    arrows,boxes=[],[]
    prev=None
    for i,pos in enumerate(path):
        seg=items[pos]
        row,col=divmod(i,cols)
        if row%2:
            col=cols-1-col
        x=pad+col*(w+gx)
        y=pad+row*(h+gy)
        if prev is not None:
            a,b=prev
            if b==y:
                d=f'M{a+w+7} {y+h/2}H{x-8}' if a<x else f'M{a-7} {y+h/2}H{x+w+8}'
            else:
                d=f'M{x+w/2} {b+h+6}V{y-8}'
            arrows.append(f'<path d="{d}" stroke="{LINE}" stroke-width="2.3" marker-end="url(#tip)"/>')
        prev=x,y
        k=seg['color']
        c,bg=PALETTE[k%len(PALETTE)]
        code=wrap(seg.get('node_id',seg['code']),5.1)[0]
        badge=max(58,36+sum(14 if east_asian_width(ch) in 'WF' else 10 for ch in code))
        stage_x=15+badge+12
        detail = seg['stage']
        if 'node_id' in seg:
            detail = f"{seg['code']} · {seg['dynamics_id']} · {detail}"
        title=clean(f"{seg.get('node_id',seg['code'])} · {seg['name']} · {detail} · "
                    f"{timecode(seg['start'])} – {timecode(seg['end'])}")
        parts=[f'<g transform="translate({x} {y})" class="hit" data-part="{pos}" role="button" '
               f'tabindex="0" aria-label="Play {title}"><title>{title}</title>',
               rect(0,0,w,h,16,'#ffffff',c,1.6,'panel'),
               rect(15,14,badge,26,7,bg),symbol(28,27,k,c),
               text(41,32,code,14,c,700),
               text(stage_x,32,wrap(detail,(w-54-stage_x)/13)[0],13,MUTED,500),
               f'<circle cx="{w-29}" cy="28" r="14" fill="{c}"/><path d="M{w-33} 22l10 6-10 6Z" fill="white"/>',
               text(16,65,wrap(seg['name'],17.8)[0],18,INK,700)]
        for j,field in enumerate(('first','last')):
            u = 16+j*(cell+12)
            v = 79
            key=f'frame{pos}_{j}'
            parts.append(rect(u,v,cell,frame_h,7,'#f0f4f8'))
            if seg['pts']:
                parts.append(f'<clipPath id="{key}">{rect(u,v,cell,frame_h,7,"white")}</clipPath>'
                             f'<image x="{u}" y="{v}" width="{cell}" height="{frame_h}" '
                             f'clip-path="url(#{key})" preserveAspectRatio="xMidYMid meet" '
                             f'xlink:href="{seg[field]}"/>')
                stamp = timecode(seg['pts'][j])
            else:
                stamp = 'No frame'
            parts += [text(u,h-15,'Last frame' if j else 'First frame',13,c,700),
                      text(u+cell,h-15,stamp,14,MUTED,500,'end')]
        parts.append('</g>')
        boxes.extend(parts)
    return W,H,''.join(arrows+boxes)


def overview(items, level, routes):
    w,h=214,112
    g = layout(routes,w,h,84,38)
    W,H=g['width'],g['height']
    edges = {(e['source'],e['target']):i for i,e in enumerate(level['edges'])}
    lines,labels,boxes=[],[],[]
    for edge in g['edges']:
        idx=edges[(edge['source'],edge['target'])]
        e=level['edges'][idx]
        total=len(e['members'])
        x,y=edge['label']
        desc = f'Transition observed in {quantity(total, "video")}'
        path = edge['d']
        thickness=1.65+min(2.2,total*.25)
        lines.append(f'<g data-edge="{idx}" class="wire"><path d="{path}" stroke="{LINE}" fill="none" '
                     f'stroke-width="{thickness:g}" marker-end="url(#tip)"/>'
                     f'<path d="{path}" stroke="transparent" stroke-width="15" fill="none"/></g>')
        labels.extend([f'<g class="hit" data-edge="{idx}" role="button" tabindex="0" aria-label="{desc}">',
                       f'<title>{desc}</title>',rect(x-16,y-11,32,22,11,'white','#c5d2e2',1.2,'panel'),
                       text(x,y+5,total,14,'#405677',700,'middle'),'</g>'])
    for key,(x,y) in g['nodes'].items():
        n = level['nodes'][key]
        qty = quantity(len(n['members']), 'video')
        if key in ('start','end'):
            name='Start' if key=='start' else 'End'
            x0 = w-108 if key=='start' else 0
            color = '#244261' if key=='start' else '#12685d'
            boxes += [f'<g class="hit" data-node="{key}" tabindex="0" role="button" aria-label="{name}, {qty}" '
                      f'transform="translate({x+x0:g} {y+16:g})">',
                      rect(0,0,108,h-32,16,color,cls='panel'),text(54,35,name,17,'white',700,'middle'),
                      text(54,55,qty,12,'#e2f0f7',500,'middle'),'</g>']
            continue
        seg=items[n['segments'][0]]
        k=seg['color']
        c,bg=PALETTE[k%len(PALETTE)]
        code=seg.get('node_id',seg['code'])
        detail=seg['stage']
        if 'node_id' in seg:
            detail=f"{seg['dynamics_id']} · {quantity(len(n['segments']), 'segment')}"
        title=clean(f"{code} · {seg['name']} · {detail} · {qty}")
        boxes += [f'<g transform="translate({x:g} {y:g})" class="hit" data-node="{key}" role="button" '
                  f'tabindex="0" aria-label="{title}"><title>{title}</title>',
                  rect(0,0,w,h,14,bg,c,1.8,'panel'),symbol(20,22,k,c),
                  text(34,28,wrap(code,5.5)[0],17,c,700),
                  text(w-14,27,qty,14,c,600,'end')]
        label=seg['name']
        parts=wrap(label, (w-28)/15.6, 2)
        for i,part in enumerate(parts):
            boxes.append(text(14,54+i*21+(10 if len(parts)==1 else 0),part,15.6,INK,600))
        boxes += [text(14,98,wrap(detail,14.5)[0],12.5,MUTED),'</g>']
    # Terminal pills are slimmer than regular modes. Trim their unused outer space.
    trim = w-120 if routes and all(r[0]=='start' and r[-1]=='end' for r in routes) else 0
    return W-2*trim,H,f'<g transform="translate(-{trim} 0)">'+''.join(lines+labels+boxes)+'</g>'


def png(svg,width,height):
    import resvg_py
    fonts = Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    options = {}
    if (fonts/'segoeui.ttf').exists() and (fonts/'segoeuib.ttf').exists():
        options=dict(skip_system_fonts=True,font_files=[str(fonts/'segoeui.ttf'),str(fonts/'segoeuib.ttf')])
    zoom=min(2.0,6400/max(width,height),(22000000/max(1,width*height))**.5)
    return resvg_py.svg_to_bytes(svg_string=svg,zoom=zoom,background='white',**options)


def write_view(out, stem, title, info, drawing):
    w,h,body=drawing
    ui=graphics(w,h,body)
    W,H=max(830,w+32),h+104
    title=wrap(title,(W-70)/24)[0]
    head=(rect(0,0,W,H,0,'white')+rect(28,25,5,46,2,'#2c57cb')+
          text(48,43,title,22,INK,700)+text(48,68,wrap(info,(W-78)/14)[0],14,MUTED,500))
    doc=graphics(W,H,head+f'<g transform="translate({(W-w)/2:g} 84)">'+body+'</g>')
    def embed(m):
        return 'data:image/jpeg;base64,'+base64.b64encode((out/m[0]).read_bytes()).decode()
    doc=re.sub(r'flows/frames/V\d+_\d+_[ab]\.jpg(?=")',embed,doc)
    name='flows/'+stem
    svg_path, png_path = out/(name+'.svg'), out/(name+'.png')
    # When refreshing a report, regenerate the raster only if the drawing changed.
    # Commit the SVG last so an interrupted render can be retried safely.
    if not (png_path.is_file() and png_path.stat().st_size and svg_path.is_file()
            and svg_path.read_bytes()==doc.encode('utf-8')):
        with media._atomic(png_path) as f:
            f.write_bytes(png(doc,W,H))
        with media._atomic(svg_path) as f:
            f.write_text(doc,'utf-8')
    return dict(src=name,svg=ui,width=w,height=h)
