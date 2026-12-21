from core.qwen_client import image_budget
from core.tree import walk, move_boundary, require
from agents.observer import labels
from agents.sampling import sample, temporary_frames


@temporary_frames
async def inspect(model, tasks, sources, v, a, b, reason, fps, *, frame_dir):
    require(v in sources and 0 <= a < b, 'Invalid video or time interval for review')
    samples = await sample(sources[v], frame_dir, a, b, min(fps, image_budget(model, 120)/(b-a)), 896)
    affected = [(stage,mode,seg) for task in tasks for stage,mode,seg in walk(task['stages'])
                if seg['video_id']==v and seg['start']<b and seg['end']>a]
    segments = [[s['id'],s['name'],m['name'],part['start'],part['end']] for s,m,part in affected]
    alias = f'V{list(sources).index(v)+1}'
    data = dict(request=reason, video=alias, start=a,end=b,segments=segments)
    check = await model.ask('inspect',data,labels(alias,samples),think=True,
                            validate=lambda x: require(isinstance(x['finding'],str) and
                              isinstance(x.get('revision',''), str) and
                              isinstance(x.get('boundaries',[]),list),'Invalid review finding or revision format'))
    changed = []
    for edit in check.get('boundaries',[]):
        try:
            sid, t = edit['stage'], float(edit['end'])
            if a < t < b and any(row[0]==sid and a<row[-1]<b for row in segments):
                move_boundary(tasks, v, sid, t, manual=False)
                changed.append(sid)
        except (ValueError, KeyError, TypeError):
            continue
    for s, _, part in affected:
        times = [t for t,_ in samples if part['start']<=t<part['end']]
        if times:
            part['reason'] = part['reason'].split(' · Review finding - ')[0]+' · Review finding - '+check['finding']
            part['evidence'] = sorted(set(part['evidence']+[times[len(times)//2]]))
            if check.get('uncertain') or (a<=part['start'] and b>=part['end']):
                part['uncertain'] = bool(check.get('uncertain'))
    return dict(video=v, start=a, end=b, finding=check['finding'], changed=changed,
                revision=check.get('revision',''), uncertain=bool(check.get('uncertain')))
