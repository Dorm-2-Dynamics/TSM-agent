"""Alternate stages and modes, one bounded event window per parent and call."""
import asyncio
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
import re

from agents import count_label
from agents.sequence import event_id, ordinal, pictures
from core.config import CFG, depth_for
from core.qwen_client import RequestLimit, requests_left
from core.tree import mode_layout, require, subtree_builder, walk, word

OLD_WARNING = 'Substages violated timing or membership constraints. Kept only the verified parent structure in this round.'
PROTOCOL = 'event-order-v5'
INVALID = (KeyError, ValueError, TypeError, IndexError, AttributeError)


def ordered(events):
    """Only this representation crosses the semantic inference boundary."""
    return {v: {event_id(i): {k: e[k] for k in ('action','before','after','uncertain') if k in e}
                for i, e in enumerate(rows, 1)} for v, rows in events.items()}


def windows(events, limits):
    return {v: [event_id(i) for i,e in enumerate(events[v],1) if e['end']>a and e['start']<b]
            for v,(a,b) in limits.items()}


@dataclass
class Branch:
    stage: dict
    mode: dict
    keys: dict
    ancestors: list

    @property
    def bounds(self):
        return {s['video_id']:(s['start'],s['end']) for s in self.mode['segments']}

    def record(self):
        path = [a['mode'] for a in self.ancestors] + [self.mode['id']]
        return dict(mode_id=self.mode['id'], depth=len(path), members=list(self.keys),
                    path=path, decision='stop', source='local', retained={})

    def children(self, index):
        ancestors = self.ancestors + [dict(stage=self.stage.get('name',''), mode=self.mode['id'],
                                           name=self.mode['name'])]
        for stage,row in zip(self.mode['stages'], index.values()):
            for mode in stage['modes']:
                keys = {p['video_id']:row['spans'][p['video_id']] for p in mode['segments']}
                yield Branch(stage, mode, keys, ancestors)


def _index(answer, allowed, events, bounds):
    """Validate each member independently. A bad cut cannot shift another video."""
    word(answer['reason'])
    stages = answer['stages']
    if answer['decision'] == 'stop':
        require(stages == [], 'stages must be an empty list when the decision is stop')
        return {}, {}
    require(answer['decision']=='split' and isinstance(stages,list) and len(stages)>=2,
            'A split requires at least two distinct subgoals')
    rows = []
    for step in stages:
        through = step['through']
        require(isinstance(through,dict) and through and through.keys() <= allowed.keys(),
                'Substage members must be eligible videos from this parent mode')
        rows.append(dict(name=word(step['name']),goal=word(step['goal']),spans={}))
    retained = {}
    for v,keys in allowed.items():
        path = [(i,s['through'][v]) for i,s in enumerate(stages) if v in s['through']]
        try:
            require(len(path)>=2,'Fewer than two distinct subgoals')
            pos, cuts = 0, []
            for i,ref in path:
                require(ref in keys, f'Event {str(ref)[:25]} does not belong to this branch')
                end = keys.index(ref)+1
                require(pos < end, f'Event {ref} is repeated or out of order')
                cuts.append((i,keys[pos:end]))
                pos = end
            require(pos==len(keys), f'The final segment must cover through {keys[-1]}')
            a,b = bounds[v]
            marks = [a]+[float(events[v][ordinal(part[-1])-1]['end']) for _,part in cuts[:-1]]+[b]
            require(all(isfinite(y) and x<y for x,y in zip(marks,marks[1:])),
                    'The original events are discontinuous or extend beyond the parent segment')
        except INVALID as exc:
            retained[v] = str(exc)
            continue
        for i,part in cuts:
            rows[i]['spans'][v] = part
    index = {f'S{i}':s for i,s in enumerate((s for s in rows if s['spans']),1)}
    require(len(index)>=2, 'No valid substage path. '+' '.join(f'{v} {msg}' for v,msg in retained.items()))
    return index, retained


def _timed(index, groups, events, branch):
    """Keep only the approved level. No model-supplied nested nodes or seconds."""
    result = []
    bounds = branch.bounds
    for key, row in index.items():
        ends = {v:bounds[v][1] if part[-1]==branch.keys[v][-1] else events[v][ordinal(part[-1])-1]['end']
                for v,part in row['spans'].items()}
        modes = [dict(name=m['name'],description=m['description'],ids=m['ids']) for m in groups[key]]
        result.append(dict(name=row['name'],goal=row['goal'],ends=ends,modes=modes))
    return result


def _verifier_rows(stages):
    return [dict(name=s['name'],goal=s['goal'],
                 ends={p['video_id']:p['end'] for m in s['modes'] for p in m['segments']},
                 modes=[dict(name=m['name'], description=m['description'],
                             ids=[p['video_id'] for p in m['segments']], stages=_verifier_rows(m['stages']))
                        for m in s['modes']]) for s in stages]


async def expand(model, tasks, events, evidence, *, think, max_depth=None, frames=None,
                 preserve=False, log=None):
    """Run a breadth-first traversal. Only the commit loop allocates tree IDs."""
    limit = depth_for({} if max_depth is None else {'max_depth':max_depth})
    observations = ordered(events)
    offset = max((int(hit[1]) for task in tasks for s,m,_ in walk(task['stages'])
                  for node in (s,m) if (hit:=re.fullmatch(r'(?:T\d+)?Sub[SM](\d+)',node['id']))),default=0)
    build = subtree_builder(evidence, events, offset, max_depth=limit)
    roots = {}
    layer = []
    for task in tasks:
        for stage in task['stages']:
            for mode in stage['modes']:
                branch = Branch(stage,mode,{},[])
                branch.keys = windows(events,branch.bounds)
                roots[mode['id']] = mode
                layer.append(branch)
    notes, records = [], []
    semaphore = asyncio.Semaphore(CFG['max_concurrency'])
    remaining = requests_left(model)

    async def ask(role, branch, allowed, validate, index=None):
        nonlocal remaining
        if remaining <= 0 or not requests_left(model):
            raise RequestLimit('Insufficient requests. Kept the current mode')
        remaining -= 1
        parent = dict(id=branch.mode['id'], name=branch.mode['name'],description=branch.mode['description'],
                      stage=branch.stage.get('name',''),goal=branch.stage.get('goal',''),events=allowed)
        data = dict(parent=parent, depth=len(branch.ancestors)+2, ancestors=branch.ancestors,
                    observations={v:{key:observations[v][key] for key in keys} for v,keys in allowed.items()})
        if index is not None:
            data['stages'] = index
        images = []
        if frames:
            cap = min(14,150//len(allowed)) if index else min(10,140//len(allowed))
            for v, keys in allowed.items():
                a,b = branch.bounds[v]
                local = [(t,p) for t,p in frames[v] if a<=t<b]
                images.extend(pictures(v, local, events[v], cap, index, keys=keys))
        return await model.ask(role, data, frames=images, think=think, validate=validate)

    async def propose(branch, record):
        if record['depth']>=limit:
            record['reason'] = f'Reached the maximum depth of {limit} for this task'
            return
        allowed = {v:k for v,k in branch.keys.items() if len(k)>=2}
        if not allowed:
            record['reason'] = 'Each trajectory has fewer than two events, so no further split is possible'
            return
        record['retained'] = {v:'Fewer than two events' for v in branch.keys if v not in allowed}
        async with semaphore:
            try:
                def validate(answer):
                    return _index(answer,allowed,events,branch.bounds)
                answer = await ask('substage',branch,allowed,validate)
                index, retained = validate(answer)
                record.update(reason=answer['reason'],source='substage')
                if not index:
                    return
                record['retained'].update(retained)
                if all(len(s['spans'])==1 for s in index.values()):
                    groups = {k:[dict(name=s['name'], description=s['goal'], ids=list(s['spans']))]
                              for k,s in index.items()}
                    record['grouping'] = 'local'
                else:
                    active = {v:k for v,k in allowed.items() if v not in retained}
                    reply = await ask('submode',branch,active,
                                      lambda x:mode_layout(x['groups'],index),index)
                    groups = reply['groups']
                    mode_layout(groups,index)
                    record['grouping'] = 'submode'
                return index, _timed(index,groups,events,branch)
            except RequestLimit as exc:
                record.update(source='budget',reason=str(exc))
            except (*INVALID, ConnectionError) as exc:
                record.update(source='error',reason=f'The split failed validation. Kept the current mode. {exc}')

    while layer:
        rows = [b.record() for b in layer]
        records.extend(rows)
        depth = rows[0]['depth']
        if log and depth < limit:
            log(f'Branch decisions · Depth {depth} · Checking {count_label(len(layer), "mode")} '
                'for possible substages and submodes')
        pending = [asyncio.create_task(propose(b,r)) for b,r in zip(layer,rows)]
        try:
            proposals = await asyncio.gather(*pending)
        except BaseException:
            for work in pending:
                work.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise
        next_layer = []
        for branch,record,proposal in zip(layer,rows,proposals):
            mid = record['mode_id']
            if proposal:
                index,steps = proposal
                active = set().union(*(s['ends'] for s in steps))
                try:
                    if preserve and branch.mode['stages']:
                        prior = {seg['video_id'] for _,_,seg in walk(branch.mode['stages'])}
                        require(prior<=active,'The new result must cover all previously split videos')
                    bounds = {v:span for v,span in branch.bounds.items() if v in active}
                    branch.mode['stages'] = build(steps,bounds,depth+1)
                except INVALID as exc:
                    record.update(source='error', reason=f'Could not locate the segments. Kept the original branch. {exc}')
                else:
                    record['decision'] = 'split'
                    next_layer.extend(branch.children(index))
                    for v,reason in record['retained'].items():
                        if len(branch.keys[v])>=2:
                            notes.append(f'{mid} · Kept the parent mode for {v}. {reason}')
            if record['source'] in ('budget','error'):
                notes.append(f"{mid} · {record['reason']}")
        layer = next_layer

    changed = {r['mode_id']:_verifier_rows(roots[r['mode_id']]['stages'])
               for r in records if r['depth']==1 and r['decision']=='split'}
    return changed,notes,records


async def rebuild(model, result, evidence, think, *, max_depth=None):
    """Rebuild from saved actions on a copy. Retain untouched parents and their history."""
    aliases = {f'V{i}':v['id'] for i,v in enumerate(result['videos'],1)}
    reverse = {v:k for k,v in aliases.items()}
    events = {k:result['events'][v] for k,v in aliases.items()}
    tasks = deepcopy(result['tasks'])
    for task in tasks:
        for _,_,part in walk(task['stages']):
            part['video_id'] = reverse[part['video_id']]
    limit = depth_for(result) if max_depth is None else depth_for(dict(max_depth=max_depth))
    timed,issues,records = await expand(model,tasks,events,{k:evidence[v] for k,v in aliases.items()},
                                        think=think,preserve=True,max_depth=limit)
    if not timed:
        raise ValueError('No distinct subgoals could be added. Kept the original result. '+' '.join(issues))
    for task in tasks:
        for _,_,part in walk(task['stages']):
            part['video_id'] = aliases[part['video_id']]
    kept = [r for r in result.get('recursion',[]) if r['path'][0] not in timed and
            any(p['depth']==1 and p['decision']=='split' and p['mode_id']==r['path'][0]
                for p in result['recursion'])]
    prior = {r['mode_id'] for r in kept}
    old = [OLD_WARNING,*result.get('hierarchy_notes',[])]
    result.update(tasks=tasks, max_depth=limit, hierarchy_protocol=PROTOCOL, hierarchy_notes=issues,
                  warnings=[w for w in result.get('warnings',[]) if w not in old]+issues,
                  recursion=[r for r in records if r['mode_id'] not in prior]+kept)
    return sum(r['decision']=='split' for r in records)
