"""Discover same-task identities across every branch without modifying the segment tree."""
from agents import count_label
from agents.dual_review import Evidence, batches, compare_batch
from agents.equivalence import Projection, comparisons
from agents.merge_tree import Index
from agents.mode_review import _context, _overview, _translate, confirmed_boundaries
from core.config import CFG
from core.qwen_client import image_budget, RequestLimit, VisualLimitError, requests_left, reserve_requests
from core.tree import require, word


# One profile batch, candidate discovery, both independent judges and a group check.
FIRST_PASS = 5


def _profiles(reply, requested):
    raw = reply['profiles']
    require(isinstance(raw, dict) and raw.keys() == set(requested), 'Provide exactly one profile for each requested mode ID')
    out = {}
    for mid in requested:
        row = raw[mid]
        item = {k:word(row[k]) for k in ('progress_before','progress_after','functional_goal','dynamics')}
        for key in ('prerequisites','effects','constraints','remaining_goals'):
            require(isinstance(row[key],list), f'{key} must be an array')
            item[key] = [word(v) for v in row[key]]
        require(isinstance(row['uncertainty'],str), 'uncertainty must be a string')
        out[mid] = dict(item, uncertainty=row['uncertainty'])
    return out


def _candidates(reply, modes):
    summary = word(reply['summary'])
    require(isinstance(reply['groups'], list), 'groups must be an array')
    groups = []
    for row in reply['groups']:
        ids = row['ids']
        require(isinstance(ids,list) and 2 <= len(ids) == len(set(ids)) and set(ids) <= modes.keys(),
                'A candidate group must contain at least two distinct mode IDs from this task')
        groups.append(dict(ids=ids, reason=word(row['reason'])))
    return summary, groups


def _checks(reply, groups):
    raw = reply['checks']
    require(isinstance(raw, dict) and raw.keys() == groups.keys(), 'Check every group proposed for node sharing')
    result = {}
    for key in groups:
        row = raw[key]
        decision = word(row['decision'])
        require(decision in ('confirm','reject','incompatible','uncertain'), 'Invalid global check decision')
        check = dict(decision=decision, reason=word(row['reason']))
        if decision == 'confirm':
            check.update(name=word(row['name']), description=word(row['description']))
        result[int(key[1:])] = check
    return result


async def _ask_overview(model, role, data, source, think, parse, audit):
    limit = image_budget(model, CFG['global_review_max_frames'])
    while True:
        gallery = _overview(source.tree, source.events, source.frames, limit)
        try:
            reply = await model.ask(role, data, gallery, think=think, validate=parse)
            audit['frames'] += len(gallery)
            return parse(reply)
        except VisualLimitError:
            if len(gallery) <= len(source.events):
                raise
            limit = max(len(source.events), len(gallery)//2)


async def _group_check(model, source, context, profiles, nodes, think, row):
    groups = {f'G{i}':g for i,g in enumerate(nodes) if len(g)>1}
    if not groups:
        return {}
    assignment = {m:key for key, group in groups.items() for m in group}
    projected = {v:[assignment.get(m,m) for m in route] for v, route in source.tree.leaves.items()}
    data = dict(context, profiles=profiles, groups=groups, projected=projected)
    checks = await _ask_overview(model, 'global_check', data, source, think,
                                 lambda x: _checks(x,groups), row)
    row['checks'] = [dict(members=nodes[i], **value) for i,value in checks.items()]
    row['audit'] = ' '.join(', '.join(c['members']) + (' confirmed. ' if c['decision']=='confirm' else ' sharing revoked. ')
                           + c['reason'] for c in row['checks'])
    return checks


def _shared(groups):
    return [g for g in groups if len(g)>1]


async def _discover(model, source, context, profiles, projection, think):
    data = dict(task=context['task'], profiles=profiles, paths=context['paths'],
                node_groups=_shared(projection.nodes), dynamics_groups=_shared(projection.dynamics),
                checked=list(projection.checked))
    def parse(reply):
        return _candidates(reply, source.tree.modes)
    reply = await model.ask('global_candidates', data, think=think, validate=parse)
    return parse(reply)


async def _run(model, projection, source, audit, think, log):
    if len(source.tree.modes) < 2:
        return 'Only one mode. No comparison across nodes is needed'
    context = _context(source.tree, source.events)
    task_id = audit['task_id']
    profiles = audit['profiles']
    mids = list(source.tree.modes)
    log(87, f'{task_id} · Global mode review · Identifying states, progress and visible dynamics for '
            f'{count_label(len(mids), "mode")}')
    for start in range(0, len(mids), 30):
        if requests_left(model)<2:
            raise RequestLimit('Insufficient requests to describe the modes and find candidates')
        requested = mids[start:start+30]
        profiles.update(await _ask_overview(model, 'mode_profile', dict(context, requested=requested),
                        source, think, lambda x: _profiles(x, requested), audit))

    rounds = CFG['global_review_rounds']
    for n in range(1, rounds+1):
        # Do not spend the tail of a job on candidates we cannot review.
        # Discovery, two judgements and a possible group check need four calls.
        left = requests_left(model)
        limited = n > 1 and left < 4
        final_check = (rounds >= 3 and (n == rounds or limited) and
                       left > 0 and _shared(projection.nodes))
        if limited and not final_check:
            return 'Insufficient requests for another round of review. Kept the verified results'
        row = dict(round=n, frames=0, comparisons=[], summary='')
        if final_check:
            row['summary'] = 'Checking all shared nodes again for conflicting progress, dynamics or paths'
            log(87, f'{task_id} · Global mode review · Round {n} · Checking shared nodes for counterexamples')
            audit['rounds'].append(row)
            checks = await _group_check(model, source, context, profiles, projection.nodes, think, row)
            projection.commit(projection.dynamics, projection.nodes, checks)
            return 'Used the remaining requests to check shared nodes for counterexamples' if limited else 'Completed the check for counterexamples'
        if not requests_left(model):
            raise RequestLimit('No requests remaining')
        log(87, f'{task_id} · Global mode review · Round {n} · Looking for equivalent modes across branches and levels')
        row['summary'], row['groups'] = await _discover(model, source, context, profiles, projection, think)
        audit['rounds'].append(row)
        pending = comparisons(row['groups'], projection.dynamics, projection.checked)
        row['candidate_pairs'] = len(pending)
        if not pending:
            return 'No new candidate pairs'
        log(87, f'{task_id} · Global mode review · Independently checking dynamics and progress at entry and exit for '
                f'{count_label(len(pending), "mode pair")}')
        previous = (projection.nodes, projection.dynamics)
        # Honest partial coverage when the request cap is tight. An unreviewed
        # pair is never inferred from its neighbours, even within a proposed group.
        groups = list(batches(source.tree, pending, model))
        with reserve_requests(1):
            for i, batch in enumerate(groups):
                if requests_left(model)<2:
                    break
                decisions = await compare_batch(model, source, context, profiles, batch, think, row,
                    allow_dense=requests_left(model)>=2*(len(groups)-i)+1)
                projection.checked.update(decisions)
                row['comparisons'].extend(decisions.values())
        dynamics, nodes = projection.propose()
        if _shared(nodes):
            log(87, f'{task_id} · Global mode review · Checking each group for progress conflicts along all observed paths')
        checks = await _group_check(model, source, context, profiles, nodes, think, row)
        projection.commit(dynamics, nodes, checks)
        skipped = len(pending)-len(row['comparisons'])
        if skipped:
            audit['incomplete'] = True
            return f'Insufficient requests. Kept the original nodes for {count_label(skipped, "unverified pair")}'
        if previous == (projection.nodes, projection.dynamics):
            return 'No new equivalences found in this round'
        if len(projection.checked) == audit['possible_pairs']:
            return 'All mode pairs have been checked'
    return 'Reached the global mode review round limit'


async def review_global(model, result, captures, paths, folder, q, log):
    reverse = {v:k for k,v in result['aliases'].items()}
    durations = {v:obs['duration'] for v,(obs,_) in captures.items()}
    report = dict(tasks=[], mapping={})
    for i, task in enumerate(result['tasks']):
        tree = Index(_translate(task, reverse), durations)
        projection = Projection(tree, confirmed_boundaries(result))
        events = {v:captures[v][0]['events'] for v in tree.leaves}
        frames = {v:captures[v][1] for v in tree.leaves}
        source = Evidence(tree, events, frames, {v:paths[v] for v in tree.leaves}, folder, q)
        count = len(tree.modes)
        audit = dict(task_id=task['id'], before=count, possible_pairs=count*(count-1)//2,
                     profiles={}, rounds=[], frames=0, paths=tree.leaves)
        remaining = len(result['tasks'])-i-1
        reserve = min(remaining*FIRST_PASS, max(0, requests_left(model)-FIRST_PASS))
        try:
            with reserve_requests(reserve):
                audit['stop'] = await _run(model, projection, source, audit, result['quality']!='fast', log)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError) as exc:
            detail = str(exc)[:180] if isinstance(exc,(ValueError,ConnectionError)) else type(exc).__name__
            audit.update(incomplete=True, stop='Global mode review was incomplete. Kept the previously verified structure. '+detail)
        if audit.get('incomplete'):
            result['warnings'].append(f"{task['id']} · {audit['stop']}")
        mapping = projection.mapping()
        audit.update(after=len(projection.nodes), dynamics_count=len(projection.dynamics),
                     compared_pairs=len(projection.checked),
                     projected={v:[mapping[m]['node_id'] for m in route] for v,route in tree.leaves.items()})
        report['mapping'].update(mapping)
        report['tasks'].append(audit)
        log(87, f"{task['id']} · Global mode review · Mapped {count_label(count, 'tree mode')} to "
                f"{count_label(audit['after'], 'graph node')} · {audit['stop']}")
    result['global_review'] = report
