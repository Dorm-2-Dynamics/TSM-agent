import { createContext, useContext, useState } from 'react'
import { Download, Eye, SplitSquareHorizontal, TriangleAlert, Workflow } from 'lucide-react'
import { count, Dialog, Event, media, ModeEvidence, ModeIdentity, ModeProfile, Result, Stage, time, Video } from './common'

export function ReviewEvents({title,events}:{title:string;events:Event[]}){
  return <div>
    <b>{title}</b>
    {events.map((event,i)=><p key={i}>
      <small>{+event.start.toFixed(4)} – {+event.end.toFixed(4)} s{event.uncertain&&' · Uncertain'}</small>
      {event.action}
      <small>{event.before} → {event.after}</small>
    </p>)}
  </div>
}

type ReviewPoint = ModeEvidence | Pick<ModeEvidence,'event'|'video'|'time'>
export const OriginalsAvailable = createContext(true)
export function ReviewFrames({result,frames,label='Review frames'}:{result:Result;frames?:ReviewPoint[];label?:string}){
  const available=useContext(OriginalsAvailable)
  const [preview,setPreview]=useState<{video:Video;ref:ReviewPoint}>()
  if(!frames?.length)return null
  return <div className="row wrap evidence">
    <b><Eye/>{label}</b>
    {frames.map((ref,i)=>{
      const video=result.videos.find(v=>v.id===(result.aliases?.[ref.video]??ref.video))
      const id=('mode' in ref&&ref.mode)||ref.event
      return <button key={i} disabled={!available||!video} className="small" title={available?video?.name:'Select original videos to replay review frames.'}
        aria-label={'Replay '+label+' '+ref.video+' '+id+' '+time(ref.time,3)} onClick={()=>video&&setPreview({video,ref})}>
        {ref.video} · {id} · {time(ref.time,3)}
      </button>
    })}
    {available&&preview&&<Dialog title={label+' · '+preview.ref.video+' '+preview.video.name} wide close={()=>setPreview(undefined)}>
      <video controls muted playsInline preload="auto" src={media(preview.video)}
        onLoadedMetadata={e=>{e.currentTarget.currentTime=preview.ref.time}}/>
      <span>{'frame' in preview.ref?[preview.ref.mode,preview.ref.event,preview.ref.frame].filter(Boolean).join(' · '):preview.ref.event} · Video time {time(preview.ref.time,3)}</span>
    </Dialog>}
  </div>
}

const splitDecisions = {split:'Split recommended',keep:'Keep original segment',uncertain:'Insufficient evidence'}
export function SplitReview({result,base}:{result:Result;base:string}){
  const review=result.split_review
  if(!review)return null
  return <details className="reviewNotes eventReview">
    <summary><SplitSquareHorizontal/> Split review{review.stale&&' (archived)'} · Events {review.before} → {review.after} · {count(review.after-review.before,'new boundary','new boundaries')}</summary>
    {review.stale&&<div className="warning"><span><TriangleAlert/>{review.stale}</span></div>}
    {review.warnings?.map((warning,i)=><div key={i} className="warning"><span><TriangleAlert/>{warning}</span></div>)}
    <div className="between wrap">
      <span>Event IDs reflect the order at the start of each round. Accepted splits become stage boundaries that later merges must preserve.</span>
      <a className="link row" href={base+'/files/split_review.json'} download="split_review.json"><Download/>Download split review (JSON)</a>
    </div>
    {review.stop&&<p><b>Why the review stopped</b> {review.stop}</p>}
    {review.rounds.map((round,i)=><details key={i}>
      <summary>Round {round.round} · {round.task_id} · Events {round.before} → {round.after} · {count(round.proposals.length,'proposal')}
        {' · '+count(round.frames,'frame')+' reviewed'}{!!round.check_frames&&' · '+count(round.check_frames,'frame')+' for verification'}</summary>
      {round.summary&&<p>{round.summary}</p>}
      {round.proposals.map((item,j)=><div key={j} className="branchRow">
        <div className="row wrap">
          <span className={'state '+(item.applied?'completed':'cancelled')}>{item.applied?'Split applied':'Kept intact'}</span>
          <b>{item.video} · {item.event} {time(item.start,3)} – {time(item.end,3)}</b>
          <span>{result.videos.find(v=>v.id===result.aliases?.[item.video])?.name}</span>
        </div>
        <p><b>Rationale</b> {item.reason}</p>
        <ReviewFrames result={result} label="Candidate frames"
          frames={item.anchors?.map(time=>({video:item.video,event:item.event,time}))}/>
        {(item.decision||item.verdict)&&<p><b>Review outcome</b> {item.decision&&splitDecisions[item.decision]} {item.verdict}</p>}
        {!!item.replacements?.length&&<div className="duo">
          {item.original_event&&<ReviewEvents title="Original event" events={[item.original_event]}/>}
          <ReviewEvents title={item.applied?'After split':'Proposed split (unused)'} events={item.replacements}/>
        </div>}
        <ReviewFrames result={result} label={item.applied?'New boundaries':'Proposed boundaries'}
          frames={item.cuts?.map(time=>({video:item.video,event:item.event,time}))}/>
        <ReviewFrames result={result} frames={item.evidence}/>
      </div>)}
    </details>)}
  </details>
}

const verdicts = {same:'same',different:'different',uncertain:'uncertain'}

// A shared node may occur at multiple stages. Keep the full original path visible.
function modePaths(stages:Stage[]){
  const labels=new Map<string,string>()
  function visit(scope:Stage[],ancestors:string[]){
    for(const stage of scope)for(const mode of stage.modes){
      const path=[...ancestors,stage.id+' '+stage.name]
      labels.set(mode.id,path.join(' › ')+' · '+mode.id+' '+mode.name)
      visit(mode.stages,path)
    }
  }
  visit(stages,[])
  return labels
}

function Profiles({profiles,paths}:{profiles:Record<string,ModeProfile>;paths:Map<string,string>}){
  const [id,setId]=useState('')
  const ids=Object.keys(profiles)
  if(!ids.length)return null
  const selected=ids.includes(id)?id:ids[0]
  const item=profiles[selected]
  return <details>
    <summary><b>Mode profiles</b> · Progress and dynamics for {count(ids.length,'mode')}</summary>
    <select aria-label="Select a mode profile" value={selected} onChange={e=>setId(e.target.value)}>
      {ids.map(mid=><option key={mid} value={mid}>{paths.get(mid)??mid}</option>)}
    </select>
    <p><b>Functional goal</b> {item.functional_goal}</p>
    <p><b>Progress</b> {item.progress_before} → {item.progress_after}</p>
    <p><b>Dynamics</b> {item.dynamics}</p>
    {!!item.prerequisites.length&&<p><b>Prerequisites</b> {item.prerequisites.join(', ')}</p>}
    {!!item.constraints.length&&<p><b>Constraints</b> {item.constraints.join(', ')}</p>}
    {!!item.effects.length&&<p><b>Effects</b> {item.effects.join(', ')}</p>}
    {!!item.remaining_goals.length&&<p><b>Remaining goals</b> {item.remaining_goals.join(', ')}</p>}
    {item.uncertainty&&<p><b>Uncertainty</b> {item.uncertainty}</p>}
  </details>
}

function SharedNodes({mapping,paths}:{mapping:Record<string,ModeIdentity>;paths:Map<string,string>}){
  const byNode=new Map<string,string[]>()
  const byDynamics=new Map<string,Set<string>>()
  for(const mid of paths.keys()){
    const identity=mapping[mid]
    if(!identity)continue
    const {node_id:node,dynamics_id:dynamics}=identity
    if(!byNode.has(node))byNode.set(node,[])
    byNode.get(node)!.push(mid)
    if(!byDynamics.has(dynamics))byDynamics.set(dynamics,new Set())
    byDynamics.get(dynamics)!.add(node)
  }
  const shared=Array.from(byNode).filter(([,ids])=>ids.length>1)
  const distinct=Array.from(byDynamics).filter(([,nodes])=>nodes.size>1)
  return <>
  {!!shared.length&&<details>
    <summary><b>Shared nodes</b> · {count(shared.length,'node')} with multiple original modes</summary>
    {shared.map(([node,ids])=>{
      const identity=mapping[ids[0]]
      return <div key={node} className="branchRow">
        <div className="row wrap">
          <span className="state completed">{node}</span><b>{identity.name}</b>
          <span>Dynamics class {identity.dynamics_id}</span>
        </div>
        <p>{identity.description}</p>
        {ids.map(id=><small key={id}>{paths.get(id)}</small>)}
      </div>
    })}
  </details>}
  {!!distinct.length&&<details>
    <summary><b>Distinct nodes with matching dynamics</b> · {count(distinct.length,'dynamics class','dynamics classes')}</summary>
    {distinct.map(([dynamics,nodes])=><div key={dynamics} className="branchRow">
      <b>{dynamics}</b> · {count(nodes.size,'graph node')}
      {Array.from(nodes).map(node=><p key={node}>
        <b>{node}</b> {byNode.get(node)?.map(id=>paths.get(id)).join(', ')}
      </p>)}
    </div>)}
  </details>}
  </>
}

export function GlobalReview({result,base}:{result:Result;base:string}){
  const review=result.global_review
  if(!review?.tasks?.length)return null
  const before=review.tasks.reduce((sum,t)=>sum+t.before,0)
  const after=review.tasks.reduce((sum,t)=>sum+t.after,0)
  return <details className="reviewNotes eventReview">
    <summary><Workflow/> Global mode review{review.stale&&' (archived)'} · {count(before,'mode')} → {count(after,'graph node')}</summary>
    {review.stale&&<div className="warning"><span><TriangleAlert/>{review.stale}</span></div>}
    <div className="between wrap">
      <span>Counts include every level. Modes with matching dynamics but different progress keep separate nodes.</span>
      <a className="link row" href={base+'/files/global_review.json'} download="global_review.json"><Download/>Download global mode review (JSON)</a>
    </div>
    {review.tasks.map(task=>{
      const original=result.tasks.find(t=>t.id===task.task_id)
      const paths=modePaths(review.stale?[]:original?.stages??[])
      const label=(id:string)=>paths.get(id)??id
      return <div key={task.task_id} className="branchRow">
        <b>{task.task_id} {original?.name}</b> · {count(task.before,'mode')} → {count(task.after,'graph node')} · {count(task.rounds.length,'round')}
        {task.dynamics_count!=null&&<small>{count(task.dynamics_count,'dynamics class','dynamics classes')}
          {task.possible_pairs!=null&&task.compared_pairs!=null&&' · Compared '+task.compared_pairs+' of '+count(task.possible_pairs,'mode pair')}
        </small>}
        <p><b>Why the review stopped</b> {task.stop}</p>
        {!review.stale&&<SharedNodes mapping={review.mapping} paths={paths}/>}
        {task.profiles&&<Profiles profiles={task.profiles} paths={paths}/>}
        {task.rounds.map(round=><details key={round.round}>
          <summary>Round {round.round} · {round.audit&&!round.comparisons.length?'Global check for counterexamples':count(round.comparisons.length,'mode pair')+' compared'}
            {!!round.frames&&' · '+count(round.frames,'frame')}
          </summary>
          {round.summary&&<p>{round.summary}</p>}
          {round.audit&&<p><b>Global consistency check</b> {round.audit}</p>}
          {round.notes?.map((note,i)=><p key={i}>{note}</p>)}
          {round.comparisons.map((item,i)=>{
            const separate=item.dynamics==='same'&&item.progress==='different'
            return <div key={i} className="branchRow">
              <div className="row wrap">
                <b>{item.a} ↔ {item.b}</b>
                <span className={separate?'differentProgress':''}>{item.status}</span>
              </div>
              {[item.a,item.b].map(id=>{
                const identity=review.stale?undefined:review.mapping[id]
                return <small key={id}>{label(id)}
                  {identity&&' · Final node '+identity.node_id+' · Dynamics class '+identity.dynamics_id}
                </small>
              })}
              <div className="duo">
                <div>
                  <b>Dynamics · {verdicts[item.dynamics]}</b>
                  {item.initial?.dynamics_reviewer&&<small>Initial uncertainty · {item.initial.dynamics_reviewer.reason}</small>}
                  <p>{item.dynamics_reason}</p>
                </div>
                <div>
                  <b>Progress · {verdicts[item.progress]}</b>
                  {item.conditions&&<small>Entry ({verdicts[item.conditions.entry]}) · Exit ({verdicts[item.conditions.exit]}) · Context ({verdicts[item.conditions.context]})</small>}
                  {item.initial?.progress_reviewer&&<small>Initial uncertainty · {item.initial.progress_reviewer.reason}</small>}
                  <p>{item.progress_reason}</p>
                </div>
              </div>
              <ReviewFrames result={result} frames={item.evidence}/>
            </div>
          })}
        </details>)}
      </div>
    })}
  </details>
}
