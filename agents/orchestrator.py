import asyncio
from agents import count_label
from agents.observer import observe, spread, labels
from agents.verifier import inspect
from agents.consistency import check_labels
from agents.event_review import review_events
from agents.split_review import REBUILD_CALLS, review_splits
from agents.mode_review import review_modes
from agents.global_review import FIRST_PASS, review_global
from agents.grouping import rename_tree, rename_records, rename_text
from agents.hierarchy import PROTOCOL, expand, ordered
from agents.sequence import pictures, stage_index, timed_plan
from core.config import CFG, depth_for
from core.qwen_client import InvalidReply, RequestLimit, requests_left, reserve_requests
from core.tree import layout, make_tree, mode_layout, require, walk
from agents.sampling import sample, temporary_frames


def _model_metadata(model):
    """Record the client used for this run without saving connection details."""
    return dict(model=getattr(model, 'model_name', CFG['model']),
                provider=getattr(model, 'provider', 'qwen'))


def _final_budget(spare, groups=1, *, include_split=True, branches=0):
    requested = (FIRST_PASS if CFG['global_review_rounds'] else 0) + (2 if CFG['mode_review_rounds'] else 0)
    if include_split and CFG['split_review_rounds']:
        # Keep a discovery call. Reserve the check and rebuild only from
        # capacity beyond the first layer of actual multi-event branches.
        base = (requested+1)*groups
        return max(0, min(spare, base + min((REBUILD_CALLS+1)*groups, max(0,spare-branches-base))))
    return max(0, min(spare, requested*groups))


@temporary_frames
async def analyze(model, sources, videos, job, log, *, frame_dir, subset=None):
    depth_for(job)
    # Model aliases keep filenames private and prevent grouping based on file naming.
    actual = {f'V{i+1}':v['id'] for i,v in enumerate(videos)}
    durations = {alias:video['duration'] for alias,video in zip(actual, videos)}
    paths = {k:sources[v] for k,v in actual.items()}
    q = CFG['quality'][job['quality']]
    semaphore = asyncio.Semaphore(CFG['max_concurrency'])
    image_limit = getattr(model, 'max_images', 250)
    require(len(actual) <= image_limit, 'Increase Max images per request to at least the number of selected videos.')
    baseline = job['strategy']=='baseline'
    full = job['strategy']=='full'
    think = (full or subset is not None) and job['quality']!='fast'
    done = 0

    async def one(v):
        nonlocal done
        async with semaphore:
            if baseline:
                fps = min(q['fps'], min(180, image_limit)/len(actual)/durations[v])
                frames = await sample(paths[v], frame_dir, 0, durations[v], fps, q['width'])
                summary = dict(events=[])
            else:
                summary, frames = await observe(model, paths[v], durations[v], q, frame_dir)
            done += 1
            log(5+int(35*done/len(actual)), f'{v} · Sampled {count_label(len(frames), "frame")}' +
                ('' if baseline else f', detected {count_label(len(summary["events"]), "event")}') +
                f' · {done}/{len(actual)}')
            return dict(duration=durations[v],**summary), frames

    if subset is not None:
        captures = [subset[v] for v in actual.values()]
    else:
        log(4, 'Sampling fresh frames from the source videos for this run')
        work = [asyncio.create_task(one(v)) for v in actual]
        try:
            captures = await asyncio.gather(*work)
        except BaseException:
            for worker in work:
                worker.cancel()
            await asyncio.gather(*work, return_exceptions=True)
            raise
    # Review the whole batch once. Both mixed-task recursion and verifier
    # revisions must consume the same corrected captures and event numbering.
    review = {}
    if not baseline and subset is None and len(captures) > 1:
        revised, audit = await review_events(model, dict(zip(actual, captures)), think, log)
        captures = [revised[v] for v in actual]
        review['event_review'] = audit
        rows = list(audit['trajectories'].values())
        updated = sum(bool(r['edits']) for r in rows)
        log(42, f"Event review complete · Updated {count_label(updated, 'trajectory', 'trajectories')} · "
                f"Events {sum(r['before_count'] for r in rows)} → {sum(r['after_count'] for r in rows)}")
    result = await _structure(model, sources, videos, job, log, actual, captures, subset, think)
    result.update(review)
    # Wait for mixed-task renumbering. Review each task separately, once, with
    # global aliases, while the original JPEGs still exist.
    if full and subset is None:
        pool = dict(zip(actual, captures))
        if CFG['split_review_rounds']:
            async def rebuild(index, fresh, required):
                # Keep global aliases even when rebuilding a single mixed-task group.
                names = {v:k for v,k in actual.items() if v in fresh}
                members = [video for video in videos if video['id'] in names.values()]
                def note(_, message):
                    log(85, f'Rebuilding · {message}')
                group = await _structure(model, sources, members, job, note, names,
                    [fresh[v] for v in names], fresh, think, required=required)
                return _replace_group(result, index, group)

            protect = _final_budget(requests_left(model), len(result['tasks']), include_split=False)
            with reserve_requests(protect):
                await review_splits(model, result, pool, paths, frame_dir, q, log, rebuild)
        # Boundary edits determine the final intervals. Shared identities are
        # a projection over that tree and never reassign an interval.
        if CFG['mode_review_rounds']:
            protect = min(requests_left(model), FIRST_PASS*len(result['tasks'])) if CFG['global_review_rounds'] else 0
            with reserve_requests(protect):
                await review_modes(model, result, pool, paths, frame_dir, q, log)
        if CFG['global_review_rounds']:
            await review_global(model, result, pool, paths, frame_dir, q, log)
    result['warnings'].extend(review.get('event_review', {}).get('warnings', []))
    return result


async def _structure(model, sources, videos, job, log, actual, captures, subset, think, *, required=None):
    max_depth = depth_for(job)
    baseline, full = job['strategy']=='baseline', job['strategy']=='full'
    durations = {alias:video['duration'] for alias,video in zip(actual, videos)}
    paths = {k:sources[v] for k,v in actual.items()}
    q = CFG['quality'][job['quality']]
    obs = {v:c[0] for v,c in zip(actual,captures)}
    events = {v:r['events'] for v,r in obs.items()}
    times = {v:[t for t,_ in c[1]] for v,c in zip(actual,captures)}
    gallery = []
    for v, (_, frames) in zip(actual,captures):
        gallery.extend(labels(v, frames if baseline else spread(frames, min(10,140//len(actual)))))
    warnings, history, feedback = [], [], []
    hierarchy_notes, recursion = [], []
    if baseline:
        log(45,'Comparing all demonstrations in a single pass')
        def direct_tasks(x):
            groups = {f'S{i}':s['modes'] for i,s in enumerate(
                    (s for t in x['tasks'] for s in t['stages']),1)}
            return make_tree(x, groups, {}, durations,times,events)
        answer = await model.ask('baseline',dict(durations=durations),gallery,think=job['quality']=='fine',validate=direct_tasks)
        tasks = direct_tasks(answer)
    else:
        order = ordered(events)
        overview = [pair for v,(_,frames) in zip(actual,captures)
                    for pair in pictures(v,frames,events[v],min(10,140//len(actual)))]
        remaining = CFG['max_auto_reviews']
        rounds = CFG['max_review_rounds'] if full and not required else 0
        def validate_stage(answer):
            rows = stage_index(answer,order)
            if required:
                require(len(answer['tasks']) == 1, 'Split review must preserve the existing task groups')
                for v, ends in required.items():
                    present = {r['spans'][v][-1] for r in rows.values() if v in r['spans']}
                    missing = set(ends) - present
                    require(not missing, f'{v} must retain the verified stage endpoints {sorted(missing)}')
            return rows
        final_budget = label_budget = 0
        for iteration in range(rounds+1):
            log(43 if not iteration else 80,'Aligning functional goals to identify shared stages' if not iteration else 'Revising stages and modes using the review evidence')
            context = dict(observations=order,feedback=feedback)
            if required:
                context['required'] = required
            available = requests_left(model)
            # A revision is optional. Keep the last tree (including inspected
            # boundaries) and its branch records until the replacement is valid.
            try:
                with reserve_requests(final_budget + label_budget):
                    proposal = await model.ask('stage',context,overview,think=think,
                                               validate=validate_stage)
                index = validate_stage(proposal)
                plan = timed_plan(proposal,events)
                if len(proposal['tasks'])>1 and subset is None:
                    # Never compare unrelated motions in the same mode prompt.
                    spare = requests_left(model) - 3*len(proposal['tasks'])
                    reserve = _final_budget(spare, len(proposal['tasks'])) if full else 0
                    with reserve_requests(max(reserve, final_budget + label_budget)):
                        return await separate(model,sources,videos,job,log,captures,plan,actual)
                log(54 if not iteration else 81,
                    f'Identified {count_label(len(proposal["tasks"]), "task")} and {count_label(len(index), "stage")}. '
                    'Comparing modes in the order of the observed actions')
                anchors = [pair for v,(_,frames) in zip(actual,captures)
                           for pair in pictures(v,frames,events[v],min(14,150//len(actual)),index)]
                with reserve_requests(final_budget + label_budget):
                    groups = (await model.ask('mode',dict(**context,stages=index),anchors,think=think,
                                              validate=lambda x:mode_layout(x['groups'],index)))['groups']
                candidate = make_tree(plan,groups,{},durations,times,events)
            except (ValueError, ConnectionError) as exc:
                if not iteration:
                    raise
                message = f'Segmentation failed in round {iteration+1}. We kept the structure from round {iteration} and the local review findings. {str(exc)[:220]}'
                warnings.extend([message, *feedback['revision']])
                log(84, message)
                break
            tasks = candidate
            if not full:
                break
            rows = layout(plan,durations)
            parents = mode_layout(groups,rows)
            label_budget = int(job['quality']!='fast' and max_depth>1)
            # Outer mixed-task processing already holds its own reservation.
            if subset is None:
                branches = 0
                if max_depth > 1:
                    for sid, modes in groups.items():
                        for mode in modes:
                            active = sum(len(index[sid]['spans'][v])>1 for v in mode['ids'])
                            branches += min(active, 2)
                final_budget = _final_budget(requests_left(model)-1-label_budget, branches=branches)
            with reserve_requests(1+label_budget+final_budget):
                children,hierarchy_notes,recursion = await expand(model,tasks,events,times,
                    think=think, max_depth=max_depth,frames={v:c[1] for v,c in zip(actual,captures)},
                    log=lambda msg:log(65 if not iteration else 82,msg))
            structure_calls = max(2, available - requests_left(model))
            if not children:
                label_budget = 0
            expanded = sum(r['decision']=='split' for r in recursion)
            log(72 if not iteration else 83,
                f"Branch decisions · Expanded {count_label(expanded, 'mode')} · "
                f"Reached depth {max(r['depth'] for r in recursion)}")
            log(73 if not iteration else 84, 'Independently checking groups, object states and stage boundaries')
            try:
                with reserve_requests(min(label_budget+final_budget, max(0, requests_left(model)-1))):
                    report = await model.ask('verifier', dict(observations=obs,feedback=feedback,stages=rows,
                                    modes=parents,children=children,limit=remaining), gallery,
                                    validate=lambda r:require(isinstance(r['reviews'],list) and isinstance(r['warnings'],list)
                                           and isinstance(r['revision'],str), 'Missing review fields'))
            except RequestLimit:
                if required:
                    raise
                warnings.append('Insufficient requests to complete structural verification.')
                break
            except (InvalidReply, ConnectionError) as exc:
                if required:
                    raise
                warnings.append(f'Structural review was incomplete. Kept the locally validated segmentation. {exc}')
                break
            warnings.extend(str(w) for w in report['warnings'])
            revisions = [report['revision']] if report['revision'] else []
            if iteration >= rounds:
                warnings.extend(revisions)
                warnings.extend(f"Review {r.get('video','')} - {r.get('reason','')}" for r in report['reviews'] if isinstance(r,dict))
                break
            for req in report['reviews'][:remaining]:
                if requests_left(model)<=label_budget+final_budget:
                    warnings.append('Insufficient requests. Skipped some local reviews.')
                    break
                try:
                    v = req['video']
                    a = max(0.,float(req['start']))
                    b = min(durations[v],float(req['end']),a+10)
                    require(b>a,'Invalid time interval')
                except (ValueError,TypeError,KeyError):
                    warnings.append('Skipped an automatic review with an invalid time range or video ID.')
                    continue
                remaining -= 1
                log(78, f'Reviewing additional frames from {v} · {a:.1f}–{b:.1f} s')
                try:
                    with reserve_requests(label_budget+final_budget):
                        finding = await inspect(model,tasks,paths,v,a,b,req.get('reason',''),q['review_fps'])
                except RequestLimit:
                    warnings.append('Insufficient requests to complete the local review.')
                    break
                except (InvalidReply, ConnectionError) as exc:
                    warnings.append(f'Local review of {v} was incomplete. Kept the original segmentation in this interval. {exc}')
                    continue
                history.append(finding)
                if finding['revision']:
                    revisions.append(finding['revision'])
            if not revisions:
                break
            if CFG['split_review_rounds'] and len(events)==1 and len(next(iter(events.values())))==1:
                # With a single video and a single event even regrouping is
                # impossible. Multiple videos may still need mode corrections.
                warnings.extend(revisions)
                break
            # Budget for a comparable tree, not just a new pair of top-level
            # calls that could discard a much richer, already reviewed hierarchy.
            if requests_left(model)<structure_calls+1+label_budget+final_budget:
                message = 'Insufficient requests to repeat segmentation and review at the same scale. Kept the current result and review findings.'
                warnings.extend([message,*revisions])
                log(84, message)
                break
            feedback = dict(previous=index,groups=groups,revision=revisions,
                            review=[dict(video=h['video'],finding=h['finding']) for h in history])
    fixes = []
    if full and job['quality'] != 'fast' and any(r['decision']=='split' for r in recursion):
        log(85,'Checking each substage name against the observed events')
        try:
            with reserve_requests(final_budget):
                fixes = await check_labels(model,tasks,events)
        except RequestLimit:
            warnings.append('Insufficient requests to finish checking substage names.')
        except (InvalidReply, ConnectionError) as exc:
            warnings.append(f'Substage name review was incomplete. Kept the original names. {exc}')
    for task in tasks:
        task['video_ids'] = [actual[v] for v in task['video_ids']]
        for _,_,part in walk(task['stages']):
            part['video_id'] = actual[part['video_id']]
    for record in history:
        record['video'] = actual[record['video']]
    return dict(id=job['id'], name=job['name'], quality=job['quality'],strategy=job['strategy'],
                analysis_protocol='baseline' if baseline else PROTOCOL,hierarchy_notes=hierarchy_notes,
                **_model_metadata(model), videos=videos, tasks=tasks, events={actual[k]:e for k,e in events.items()},
                warnings=list(dict.fromkeys(warnings+hierarchy_notes)),usage=model.usage, reviews=history, aliases=actual,
                max_depth=max_depth,recursion=recursion,label_fixes=fixes)


def _replace_group(result, index, group):
    """Prepare a replacement without modifying the live tree or sibling records."""
    task, = group['tasks']
    old = result['tasks'][index]
    require(set(old['video_ids']) == set(task['video_ids']), 'Task membership changed')
    if len(result['tasks']) == 1:
        return {k:group[k] for k in ('tasks','events','recursion','hierarchy_notes',
                                     'warnings','reviews','label_fixes')}
    number = index+1
    translation = {v:v for v in group['aliases']}
    nodes = {n['id']:old['id']+n['id'] for s,m,_ in walk(task['stages']) for n in (s,m)}
    obsolete = {n['id'] for s,m,_ in walk(old['stages']) for n in (s,m)}
    def label(text):
        return rename_text(text,translation,nodes)
    tasks = list(result['tasks'])
    tasks[index] = rename_tree(task,number,translation)
    recursion = [r for r in result['recursion'] if r['mode_id'] not in obsolete]
    recursion.extend(rename_records(task,group['recursion'],number,translation))
    fixes = [f for f in result['label_fixes'] if f['id'] not in obsolete]
    fixes.extend(dict(f,id=nodes[f['id']],original=[label(x) for x in f['original']],
                      name=label(f['name']),description=label(f['description']),reason=label(f['reason']))
                 for f in group['label_fixes'])
    return dict(tasks=tasks,events={**result['events'],**group['events']},recursion=recursion,
                label_fixes=fixes,reviews=[r for r in result['reviews'] if r['video'] not in old['video_ids']],
                warnings=result['warnings']+[label(w) for w in group['warnings']],
                hierarchy_notes=result['hierarchy_notes']+[label(w) for w in group['hierarchy_notes']])


async def separate(model,sources,videos,job,log,captures,plan,actual):
    log(50, f"Identified {count_label(len(plan['tasks']), 'distinct task')}. Comparing actions within each task")
    pool = dict(zip(actual.values(), captures))
    names = {v:k for k,v in actual.items()}
    tasks, reviews, warnings, recursion, hierarchy_notes = [], [], [], [], []
    fixes = []
    if requests_left(model)<2*len(plan['tasks']):
        raise RequestLimit('Insufficient requests to identify stages and modes in every group. Use fewer videos or analyze tasks separately.')
    for index, item in enumerate(plan['tasks'],1):
        members = {actual[k] for s in item['stages'] for k in s['ends']}
        selected = [v for v in videos if v['id'] in members]
        def note(p,msg):
            log(50+int(35*(index-1+p/100)/len(plan['tasks'])),f'Task {index} · {msg}')
        # Only observations from this job and this group may enter its prompts.
        with reserve_requests(2*(len(plan['tasks'])-index)):
            group = await analyze(model,sources,selected,job,note,subset={v:pool[v] for v in members})
        translation = {k:names[v] for k,v in group['aliases'].items()}
        nodes = {}
        for task in group['tasks']:
            prefix = f'T{len(tasks)+1}'
            nodes.update({node['id']:prefix+node['id'] for s,m,_ in walk(task['stages']) for node in (s,m)})
            recursion.extend(rename_records(task,group['recursion'],len(tasks)+1,translation))
            tasks.append(rename_tree(task,len(tasks)+1,translation,shallow=job['strategy']=='lite'))
        def label(value):
            return rename_text(value,translation,nodes)
        hierarchy_notes.extend(label(note) for note in group['hierarchy_notes'])
        warnings.extend(label(w) for w in group['warnings'])
        for review in group['reviews']:
            reviews.append(dict(review, changed=[nodes.get(k,k) for k in review['changed']],
                                finding=label(review['finding']),revision=label(review['revision'])))
        for fix in group['label_fixes']:
            fixes.append(dict(fix, id=nodes[fix['id']], original=[label(x) for x in fix['original']],
                              name=label(fix['name']),description=label(fix['description']),reason=label(fix['reason'])))
    return dict(id=job['id'], name=job['name'], quality=job['quality'],strategy=job['strategy'],analysis_protocol=PROTOCOL,
                **_model_metadata(model), videos=videos, tasks=tasks, events={k:v[0]['events'] for k,v in pool.items()},
                warnings=warnings,usage=model.usage,reviews=reviews,aliases=actual,
                max_depth=depth_for(job),recursion=recursion,hierarchy_notes=hierarchy_notes,label_fixes=fixes)
