import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Download, ExternalLink, Eye, FileDown, Film, GripVertical, History, Pause, Play, ScanSearch, SplitSquareHorizontal, Timer, TriangleAlert, Workflow } from 'lucide-react'
import { api, count, Dialog, Job, jobPath, media, Mode, ModeIdentity, Result, Run, Segment, Stage, Task, time, UsageLine, Video } from './common'
import { GlobalReview, OriginalsAvailable, ReviewEvents, ReviewFrames, SplitReview } from './reviews'

interface Span {
  scope:Stage[]; stage:Stage; mode:Mode; seg:Segment
}
interface Entry extends Span {
  path:Span[]; v:Video; key:string; color:string; identity?:ModeIdentity
}
const colors=['#395de7','#058b87','#a76a14','#8751c3','#c05371','#3d759d']
function extract(task:Task,r:Result){
  const rows:Entry[]=[]
  const palette=new Map<Stage,string>()
  const videos=new Map(r.videos.map(v=>[v.id,v]))
  const mapping=r.global_review?.stale?undefined:r.global_review?.mapping
  function visit(scope:Stage[],ancestors:Span[]){
    const parent=ancestors.at(-1)?.seg
    for(const stage of scope)for(const mode of stage.modes){
      mode.segments.forEach((seg,n)=>{
        const v=videos.get(seg.video_id)
        if(!v||parent&&(seg.video_id!==parent.video_id||seg.start<parent.start||seg.end>parent.end))return
        const item={scope,stage,mode,seg}
        const path=[...ancestors,item]
        const before=rows.length
        if(mode.stages?.length)visit(mode.stages,path)
        // A mode can be subdivided for only some of the videos that reached it.
        if(rows.length!==before)return
        if(!palette.has(stage))palette.set(stage,colors[palette.size%colors.length])
        rows.push({...item,path,v,key:stage.id+'/'+mode.id+'/'+n,color:palette.get(stage)!,identity:mapping?.[mode.id]})
      })
    }
  }
  visit(task.stages,[])
  return rows
}

// The server edits the boundary between siblings, then adjusts the touching leaves.
function boundary(entry:Entry,next:Entry){
  if(entry.v!==next.v||Math.abs(entry.seg.end-next.seg.start)>1e-6)return
  for(let i=0;i<entry.path.length;i++){
    const left=entry.path[i],right=next.path[i]
    if(!right||left.scope!==right.scope)return
    if(left.seg===right.seg)continue
    if(left.stage!==right.stage&&left.seg.end===entry.seg.end&&right.seg.start===next.seg.start)return left
    return
  }
}
type Edit={entry:Entry;end:number;next:Entry;target:Span;lo:number;hi:number}
function Timeline({selected,choose,rows,edit,order}:{selected:Entry,choose:(e:Entry)=>void,rows:Entry[],edit?:(value:Edit)=>void,order:Video[]}){
  const [drag,setDrag]=useState<Edit>()
  const stages=Array.from(new Set(rows.map(row=>row.stage)))
  const videos=order.filter(v=>rows.some(x=>x.v===v))
  const sorted=(v:Video)=>rows.filter(x=>x.v===v).sort((a,b)=>a.seg.start-b.seg.start)
  const longest=Math.max(...videos.map(v=>v.duration),1)
  const bars=(v:Video)=>sorted(v).map((entry,i,list)=>{
    const {seg,stage,mode,key,identity}=entry
    const next=list[i+1]
    const target=next&&boundary(entry,next)
    const lo=+(seg.start+.05).toFixed(2)
    const hi=next?+(next.seg.end-.05).toFixed(2):0
    const start=drag?.next===entry?drag.end:seg.start
    const end=drag?.entry===entry?drag.end:seg.end
    const title=stage.id+' '+stage.name+' · '+mode.id+' '+mode.name+' '+time(seg.start)+'–'+time(seg.end)
      +(identity?' · Node '+identity.node_id+' · Dynamics class '+identity.dynamics_id:'')
    function moveBoundary(e:React.PointerEvent<HTMLButtonElement>){
      if(!target||!e.currentTarget.hasPointerCapture(e.pointerId))return
      const box=e.currentTarget.parentElement!.getBoundingClientRect()
      const at=longest*(e.clientX-box.left)/box.width
      setDrag({entry,next,target,lo,hi,end:+Math.min(hi,Math.max(lo,at)).toFixed(2)})
    }
    return <div key={key}>
      <button aria-pressed={entry===selected} className={'bar '+(entry===selected?'selected ':'')+(seg.uncertain?'uncertain':'')}
        onClick={()=>choose(entry)} title={title} aria-label={title} style={{backgroundColor:entry.color,left:start/longest*100+'%',width:(end-start)/longest*100+'%'}}>
        <span>{identity&&identity.node_id+' · '}{stage.id} · {mode.id}</span>
      </button>
      {edit&&target&&hi>lo&&
        <button className="handle" aria-label={'Adjust end time for '+stage.name} title="Drag or click to adjust this boundary" style={{left:end/longest*100+'%'}}
          onPointerDown={e=>{e.currentTarget.setPointerCapture(e.pointerId);setDrag({entry,next,target,lo,hi,end:seg.end})}}
          onPointerMove={moveBoundary} onPointerCancel={()=>setDrag(undefined)}
          onClick={e=>{if(e.detail===0)edit({entry,next,target,lo,hi,end:seg.end})}}
          onPointerUp={()=>{if(drag)edit(drag);setDrag(undefined)}}>
          <GripVertical/>{drag?.entry===entry&&<span>{time(end,2)}</span>}
        </button>}
    </div>
  })
  return <section className="panel timeline">
    <div className="between wrap"><h2><Timer/>Segment timeline</h2>
      <span className="meta">Select a segment to preview it. {edit&&'Drag a boundary to adjust timing. '}Stripes indicate uncertainty.</span></div>
    <div className="stageKey row wrap">
      {stages.map(stage=>{
        const options=rows.filter(x=>x.stage===stage)
        return <button key={stage.id} className="plain" aria-pressed={selected.stage===stage}
          onClick={()=>choose(options.find(x=>x.v===selected.v)||options[0])}>
          <b style={{background:options[0].color}}>{stage.id}</b>{stage.name}
        </button>
      })}
    </div>
    <div className="scrollAxis"><div className="axis">
      <div className="lane axisTop"><span></span><div>{Array.from({length:6},(_,i)=><span key={i}>{time(longest*i/5,0)}</span>)}</div></div>
      {videos.map(v=><div className="lane" key={v.id}>
        <button title={v.name} className="plain" onClick={()=>choose(sorted(v).find(e=>e.stage===selected.stage)||sorted(v)[0])}>
          <span>{v.name}</span></button>
        <div className="track">{bars(v)}</div>
      </div>)}
    </div></div>
  </section>
}

function relation(a:Entry,b:Entry){
  if(a.key===b.key||a.v.id===b.v.id&&a.seg.start===b.seg.start&&a.seg.end===b.seg.end)return
  if(a.identity?.node_id&&a.identity.node_id===b.identity?.node_id)return 'Same node'
  if(a.identity?.dynamics_id&&a.identity.dynamics_id===b.identity?.dynamics_id)return 'Same dynamics'
  if(a.stage===b.stage&&a.v!==b.v)return 'Same stage'
}

function Compare({a,others,close}:{a:Entry;others:Entry[];close:()=>void}){
  const [idx,setIndex]=useState(0)
  const [playing,setPlaying]=useState(false)
  const [problem,setProblem]=useState('')
  const left=useRef<HTMLVideoElement>(null),right=useRef<HTMLVideoElement>(null)
  const b=others[idx]
  const [offset,setOffset]=useState(0)
  const duration=Math.min(a.seg.end-a.seg.start,b.seg.end-b.seg.start)
  function seek(t:number){
    if(left.current)left.current.currentTime=a.seg.start+t
    if(right.current)right.current.currentTime=b.seg.start+t
    setOffset(t)
  }
  function pause(){left.current?.pause();right.current?.pause();setPlaying(false)}
  useEffect(()=>{pause();seek(0)},[idx])
  async function toggle(){
    if(playing){pause();return}
    if(offset>=duration-.05)seek(0)
    try{
      await Promise.all([left.current!.play(),right.current!.play()])
      setProblem('');setPlaying(true)
    }catch{pause();setProblem('Could not play these videos in sync. Check the file formats or reload the page.')}
  }
  useEffect(()=>{
    if(!playing)return
    let timer=0
    const tick=()=>{
      if(!left.current||!right.current)return
      const t=left.current.currentTime-a.seg.start
      if(t>=duration-.01||left.current.ended||right.current.ended){pause();seek(duration);return}
      if(Math.abs(right.current.currentTime-b.seg.start-t)>.12)right.current.currentTime=b.seg.start+t
      setOffset(t)
      timer=requestAnimationFrame(tick)
    }
    timer=requestAnimationFrame(tick)
    return ()=>cancelAnimationFrame(timer)
  },[playing,idx])
  return <Dialog title={'Compare segments · '+relation(a,b)} close={close} wide>
    <label className="row wrap">Compare with
      <select value={idx} onChange={e=>setIndex(+e.target.value)}>{others.map((x,i)=><option key={x.key} value={i}>
        {relation(a,x)} · {x.v.name} · {x.stage.name} · {x.mode.name} · {time(x.seg.start)}
      </option>)}</select>
    </label>
    <div className="duo">{[a,b].map((entry,i)=>
      <div key={entry.key}>
        <video preload="auto" playsInline muted ref={i?right:left} src={media(entry.v)} onLoadedMetadata={e=>{e.currentTarget.currentTime=entry.seg.start}}/>
        <b>{entry.stage.name} · {entry.mode.name}</b>
        {entry.identity&&<small>Node {entry.identity.node_id} · Dynamics class {entry.identity.dynamics_id}</small>}
        <small>{entry.v.name} {time(entry.seg.start)} – {time(entry.seg.end)}</small>
      </div>)}</div>
    <div className="row scrubbing"><button onClick={toggle}>{playing?<Pause/>:<Play/>}{playing?'Pause':'Play in sync'}</button>
      <input aria-label="Playback position" type="range" max={duration} step=".01" value={offset} onChange={e=>seek(+e.target.value)}/>
      <span>{time(offset)} / {time(duration)}</span></div>
    <small>Both segments play from their own start times. Playback stops when the shorter segment ends.</small>
    {problem&&<div className="error">{problem}</div>}
  </Dialog>
}

function FlowFrame({url}:{url:string}){
  const frame=useRef<HTMLIFrameElement>(null)
  const [height,setHeight]=useState(660)
  useLayoutEffect(()=>{
    function resize(event:MessageEvent){
      const source=frame.current?.contentWindow
      if(!source||event.origin!==window.location.origin||event.source!==source)return
      const data=event.data
      if(data?.type!=='tsm-flow-size'||!Number.isFinite(data.height)||data.height<=0)return
      setHeight(Math.min(1150,Math.ceil(data.height)))
    }
    window.addEventListener('message',resize)
    return ()=>window.removeEventListener('message',resize)
  },[])
  return <iframe className="flowFrame" title="Full TSM graph and segment playback"
    src={url+'?embed=1'} height={height} allowFullScreen/>
}

function EventReview({result,base}:{result:Result;base:string}){
  const review=result.event_review
  if(!review)return null
  const trajectories=Object.entries(review.trajectories)
  const changed=trajectories.filter(([,row])=>row.edits.length>0).length
  const fallback=trajectories.filter(([,row])=>row.fallback).length
  return <details className="reviewNotes eventReview">
    <summary><ScanSearch/> Event review · {count(trajectories.length,'trajectory','trajectories')} · {changed} revised
      {!!fallback&&' · '+fallback+' reverted to the original segmentation'}</summary>
    <div className="between wrap">
      <span>The model reviewed {count(review.frame_count,'frame')} before aligning stages. Event IDs refer to the initial observations.{result.split_review&&' Counts exclude splits added in later reviews.'}</span>
      <a className="link row" href={base+'/files/event_review.json'} download="event_review.json"><Download/>Download event review (JSON)</a>
    </div>
    {trajectories.map(([alias,row])=>{
      const video=result.videos.find(v=>v.id===result.aliases?.[alias])
      return <details key={alias}>
        <summary>
          <b>{alias} {video?.name}</b> · Events {row.before_count} → {row.after_count}
          {row.frame_times&&' · '+count(row.frame_times.length,'frame')} · {row.fallback?'Original segmentation retained':row.edits.length?count(row.edits.length,'change'):'No changes'}
          {!row.fallback&&!!row.skipped?.length&&' · '+row.skipped.length+' skipped'}
        </summary>
        <p>{row.reason}</p>
        {row.skipped?.map((reason,i)=><p key={i}><b>{row.fallback?'Why the review failed':'Why this change was skipped'}</b> {reason}</p>)}
        {row.edits.map((change,i)=>{
          const first=Number(change.first.slice(1)),last=Number(change.last.slice(1))
          return <div key={i}>
            <p><b>{change.first}{first!==last&&' – '+change.last}</b> {change.reason}</p>
            <div className="duo">
              <ReviewEvents title="Original events" events={row.original.slice(first-1,last)}/>
              <ReviewEvents title="Reviewed events" events={change.replacement}/>
            </div>
          </div>
        })}
      </details>
    })}
  </details>
}

const mergeKinds = {parallel:'Merge parallel modes',serial:'Merge adjacent modes',absorb:'Merge a supporting segment'}
function ModeReview({result,base}:{result:Result;base:string}){
  const review=result.mode_review
  if(!review)return null
  const before=review.tasks.reduce((sum,t)=>sum+t.before,0)
  const after=review.tasks.reduce((sum,t)=>sum+t.after,0)
  const proposals=review.tasks.flatMap(t=>t.rounds.flatMap(r=>r.proposals))
  const videos=new Map(result.videos.map(v=>[v.id,v]))
  const videoFor=(alias:string)=>videos.get(result.aliases?.[alias]??'')
  return <details className="reviewNotes eventReview">
    <summary><ScanSearch/> Boundary review{review.stale&&' (archived)'} · Modes {before} → {after} · {count(proposals.length,'proposal')} · {proposals.filter(p=>p.applied).length} merged</summary>
    {review.stale&&<div className="warning"><TriangleAlert/> {review.stale}</div>}
    <div className="between wrap">
      <span>Counts include all levels. Merging a supporting segment in one video can leave the original mode intact in others.</span>
      <a className="link row" href={base+'/files/mode_review.json'} download="mode_review.json"><Download/>Download boundary review (JSON)</a>
    </div>
    {review.tasks.map(task=><div className="branchRow" key={task.task_id}>
      <b>{task.task_id} {result.tasks.find(t=>t.id===task.task_id)?.name}</b> · Modes {task.before} → {task.after} · {count(task.rounds.length,'round')}
      <p><b>Why the review stopped</b> {task.stop}</p>
      {task.rounds.map(round=><details key={round.round}>
        <summary>Round {round.round} · {count(round.frames,'frame')} · {count(round.proposals.length,'proposal')} · {round.proposals.filter(p=>p.applied).length} merged</summary>
        {round.summary&&<p>{round.summary}</p>}
        {round.proposals.map((item,i)=><div key={i} className="branchRow">
          <div className="row wrap">
            <span className={'state '+(item.applied?'completed':'cancelled')}>{item.applied?'Merged':'Kept separate'}</span>
            <b>{mergeKinds[item.kind]} {item.source} {item.source_name} → {item.target} {item.target_name}</b>
          </div>
          <small>{item.videos?.map(alias=>alias+' '+(videoFor(alias)?.name||'')).join(' · ')}</small>
          {item.applied&&<p><b>Merged mode</b> {item.name}</p>}
          {item.applied&&item.survivors?.some(mid=>mid!==item.target)&&<p><b>Modes after this round</b> {item.survivors.join(', ')}</p>}
          <p><b>Rationale</b> {item.reason}</p>
          {item.verdict&&<p><b>Review outcome</b> {item.verdict}</p>}
          <ReviewFrames result={result} frames={item.evidence}/>
        </div>)}
      </details>)}
    </div>)}
  </details>
}

function BranchReview({result}:{result:Result}){
  const [video,setVideo]=useState('')
  const records=result.recursion
  if(!records?.length)return null
  const names=new Map<string,string>()
  function visit(stages:Stage[]){
    for(const stage of stages)for(const mode of stage.modes){
      names.set(mode.id,mode.name)
      visit(mode.stages)
    }
  }
  result.tasks.forEach(task=>visit(task.stages))
  const videos=Array.from(new Set(records.flatMap(row=>[...row.members,...Object.keys(row.retained??{})])))
  // A shared mode may split for some members while another video ends here.
  const visible=video?records.flatMap(row=>{
    const reason=row.retained?.[video]
    if(reason!==undefined)return [{...row,decision:'stop' as const,reason}]
    return row.members.includes(video)?[row]:[]
  }):records
  const depth=visible.reduce((max,row)=>Math.max(max,row.depth),0)
  const splits=visible.filter(row=>row.decision==='split').length
  return <details className="reviewNotes branchReview">
    <summary><Workflow/> Branch decisions · {video||'All videos'} · Max depth reached {depth} · {splits} expanded · {visible.length-splits} stopped</summary>
    {videos.length>1&&<label className="row">Filter by video
      <select value={video} onChange={e=>setVideo(e.target.value)}>
        <option value="">All videos</option>
        {videos.map(alias=><option key={alias} value={alias}>
          {alias} {result.videos.find(v=>v.id===result.aliases?.[alias])?.name}
        </option>)}
      </select>
    </label>}
    {visible.map(row=><div className="branchRow" key={row.mode_id}>
      <div className="row wrap">
        <span className={'state '+(row.decision==='split'?'':'cancelled')}>{row.decision==='split'?'Expanded':'Stopped'}</span>
        <b>Level {row.depth} · {row.mode_id} {names.get(row.mode_id)}</b>
        <small>{video||row.members.join(', ')}</small>
      </div>
      {row.path.length>1&&<small>Mode path {row.path.join(' → ')}</small>}
      <p>{row.reason}</p>
      {!video&&Object.entries(row.retained??{}).map(([alias,reason])=>
        <p key={alias}><b>{alias} kept the parent mode</b> {reason}</p>)}
    </div>)}
  </details>
}

type SavedSegment = {
  video_id:string; mode_id:string; stage_id:string; start:number; end:number
  clip?:string; evidence:{time:number;path:string}[]
}

function SavedFrames({row,base}:{row?:SavedSegment;base:string}){
  const [index,setIndex]=useState(0)
  const pictures=row?.evidence?.filter(f=>/^keyframes\/V\d+\/\d+\.jpg$/.test(f.path))??[]
  const current=pictures[index]||pictures[0]
  if(!current)return <small>Select original videos to preview this segment.</small>
  return <>
    <img className="evidenceStill" src={base+'/files/'+current.path} alt={'Evidence at '+time(current.time,2)}/>
    <div className="row wrap evidence"><b><Eye/>Saved frames</b>
      {pictures.map((picture,i)=><button key={i} className="small" aria-pressed={current===picture}
        onClick={()=>setIndex(i)}>{time(picture.time,2)}</button>)}
    </div>
  </>
}

export default function Results({job,working,run}:{job:Job;working:boolean;run:Run}){
  const r=job.result!,base=jobPath(job)
  const originals=job.sources_available!==false
  const [saved,setSaved]=useState<SavedSegment[]>()
  const flowUrl=base+'/files/flow.html'
  const [flow,setFlow]=useState(true)
  const [index,setIndex]=useState(0)
  const task=r.tasks[index]
  const rows=useMemo(()=>task?extract(task,r):[],[task,r])
  const [key,setKey]=useState('')
  const [edit,setEdit]=useState<Edit>()
  const [inspect,setInspect]=useState<{start:number;end:number}>()
  const [modal,setModal]=useState('')
  const [msg,setMsg]=useState('')
  const player=useRef<HTMLVideoElement>(null)
  const stopAt=useRef<number>()
  const chosen=rows.find(e=>e.key===key)||rows[0]
  const {v,seg,mode,stage}=chosen||{}
  // Match the exact leaf interval. A parent clip may span several child modes.
  const row=!originals&&chosen?saved?.find(s=>s.video_id===v.id&&s.stage_id===stage.id&&s.mode_id===mode.id
    &&s.start===seg.start&&s.end===seg.end):undefined
  const clip=job.clips&&row?.clip&&/^clips\/(?:[TSM]\d+\/)+V[\d_-]+\.mp4$/.test(row.clip)?row.clip:undefined
  const playable=originals&&chosen?media(v):clip?base+'/files/'+clip:undefined
  const offset=clip?seg.start:0
  useEffect(()=>{
    if(originals||flow||saved)return
    let active=true
    api<SavedSegment[]>(base+'/files/evidence.json')
      .then(rows=>{if(active)setSaved(Array.isArray(rows)?rows:[])})
      .catch(()=>{if(active)setSaved([])})
    return ()=>{active=false}
  },[base,flow,originals,saved])
  const close=()=>{setModal('');setEdit(undefined);setInspect(undefined)}
  const choose=(e:Entry)=>{
    setKey(e.key)
    if(e===chosen||originals&&e.v===chosen.v)jump(e.seg.start)
  }
  const jump=(t:number,until?:number)=>{
    const p=player.current
    if(!p)return
    p.pause();p.currentTime=Math.max(0,t-offset);stopAt.current=until==null?undefined:until-offset
    if(until)p.play().catch(()=>setMsg('Playback failed. Try again or check the video format.'))
  }
  useEffect(()=>{
    if(!chosen)return
    setMsg('');jump(chosen.seg.start)
  },[chosen,playable])
  useEffect(()=>{
    if(!originals){
      setEdit(undefined);setInspect(undefined)
      setModal(value=>value==='compare'?'':value)
    }
  },[originals])
  const others=rows.filter(e=>relation(chosen,e)).sort((a,b)=>Number(a.mode===mode)-Number(b.mode===mode))
  const completed=job.clips
  const files=['report.html','tsm_graph.svg','segments.csv','modes.csv','events.json','evidence.json','tsm.json','usage.json']
  if(r.event_review)files.push('event_review.json')
  if(r.split_review)files.push('split_review.json')
  if(r.mode_review)files.push('mode_review.json')
  if(r.global_review)files.push('global_review.json')
  if(completed)files.push('clips.zip')
  const previous=!!job.error||job.step?.startsWith('Operation interrupted')
  const notes=r.warnings||[]
  return <>
    <div className="between wrap actions">
      <UsageLine usage={job.usage||r.usage}/>
      <div className="row wrap">
        <button onClick={()=>setModal('logs')}><History/>Logs</button>
        <button className="primary" onClick={()=>setModal('export')}><Download/>Export results</button>
      </div>
    </div>
    {previous&&<div className="banner error">{job.step} {job.error}</div>}
    <EventReview result={r} base={base}/>
    <OriginalsAvailable.Provider value={originals} key={String(originals)}>
      <SplitReview result={r} base={base}/>
      <BranchReview result={r}/>
      <ModeReview result={r} base={base}/>
      <GlobalReview result={r} base={base}/>
    </OriginalsAvailable.Provider>
    {!!r.reviews?.length&&<details className="reviewNotes" open={!previous&&job.action==='inspect'}>
      <summary><ScanSearch/> Segment reviews · {r.reviews.length}</summary>
      {r.reviews.slice().reverse().map((note,i)=><p key={i}>
        <b>{r.videos.find(video=>video.id===note.video)?.name} {time(note.start)} – {time(note.end)}</b>
        {note.changed?.length>0&&' · Adjusted '+note.changed.join(', ')}
        {note.uncertain&&' · Still uncertain'}<br/>{note.finding}
      </p>)}
    </details>}
    {!!notes.length&&<details className="warning"><summary><TriangleAlert/>Review {count(notes.length,'warning')}</summary>
      {notes.map((w,i)=><p key={i}>{w}</p>)}</details>}
    <div className="resultSwitcher between wrap">
      <div role="group" aria-label="Results view" className="tabs">
        <button aria-pressed={flow} onClick={()=>setFlow(true)}><Workflow/>TSM graph</button>
        <button aria-pressed={!flow} onClick={()=>setFlow(false)}><Timer/>Timeline &amp; playback</button>
      </div>
      {flow&&<a className="link row" href={flowUrl} target="_blank" rel="noopener noreferrer">
        <ExternalLink/>Open in new tab
      </a>}
    </div>
    {flow?<FlowFrame key={job.revision+'-'+originals} url={flowUrl}/>:<>
    {r.tasks.length>1&&<div className="tasks row wrap">
      {r.tasks.map((t,i)=><button key={t.id} className={i===index?'active':''} onClick={()=>{setIndex(i);setKey('')}}>{t.name} · {t.video_ids.length}</button>)}
    </div>}
    {task&&<div className="description"><strong>{task.name}</strong> {task.description}</div>}
    {chosen?<>
      <section className="panel viewer">
        <div className="between wrap">
          <select aria-label="Choose a segment" value={chosen.key} onChange={e=>choose(rows.find(x=>x.key===e.target.value)!)}>
            {r.videos.map(video=>{
              const options=rows.filter(x=>x.v===video).sort((a,b)=>a.seg.start-b.seg.start)
              return options.length>0&&<optgroup key={video.id} label={video.name}>
                {options.map(x=><option key={x.key} value={x.key}>
                  {video.name} · {time(x.seg.start)} – {time(x.seg.end)} · {x.identity&&x.identity.node_id+' · '}{x.mode.name}
                </option>)}
              </optgroup>
            })}
          </select>
          <div className="row">
            <button className="small" disabled={!playable} onClick={()=>jump(seg.start,seg.end)}><Play/>{clip?'Play saved clip':'Play segment'}</button>
            <button className="small" disabled={!originals||!others.length} onClick={()=>{player.current?.pause();setModal('compare')}}><SplitSquareHorizontal/>Compare</button>
          </div>
        </div>
        <div className="review">
          <div>
            {playable?<><video key={playable} controls muted playsInline preload="metadata" ref={player} src={playable}
              onLoadedMetadata={()=>jump(seg.start)} onError={()=>setMsg('Your browser could not decode this video. Check the file or try an MP4 version.')}
              onTimeUpdate={e=>{if(stopAt.current!=null&&e.currentTarget.currentTime>=stopAt.current)jump(stopAt.current+offset)}}/>
            {clip&&<small>Saved clip · Original time {time(seg.start,2)} – {time(seg.end,2)}</small>}
            {msg&&<small className="error">{msg}</small>}
            <div className="row wrap evidence"><b><Eye/>Evidence</b>
              {seg.evidence?.map((t,i)=><button key={i} onClick={()=>jump(t)} className="small">{time(t,2)}</button>)}
              {!seg.evidence?.length&&<small>No evidence frames</small>}
            </div>
            </>:saved?<SavedFrames key={chosen.key} row={row} base={base}/>:<small>Loading saved frames…</small>}
          </div>
          <div className="facts">
            <h3 style={{color:chosen.color}}>{stage.name}</h3><p>{stage.goal}</p>
            <h3>{mode.id} {mode.name}</h3><p>{mode.description}</p>
            {chosen.identity&&<>
              <div className="row wrap"><span className="state">Node {chosen.identity.node_id}</span>
                <span className="state completed">Dynamics class {chosen.identity.dynamics_id}</span>
              </div>
              <p><b>{chosen.identity.name}</b> {chosen.identity.description}</p>
            </>}
            {!!seg.reason&&<p><b>Rationale </b>{seg.reason}</p>}
            {seg.uncertain&&<span className="state failed">Needs review</span>}
            {seg.edited&&<span className="state">Edited</span>}
            {originals?<button className="small" onClick={()=>setInspect({start:seg.start,end:seg.end})}><ScanSearch/>Review segment</button>
              :<small>Select original videos to compare segments, edit boundaries or run a review.</small>}
          </div>
        </div>
      </section>
      <Timeline rows={rows} selected={chosen} order={r.videos} choose={entry=>{
        choose(entry)
        const rect=player.current?.getBoundingClientRect()
        if(rect&&(rect.top<0||rect.bottom>window.innerHeight))player.current?.scrollIntoView({block:'center',behavior:'smooth'})
      }} edit={originals?setEdit:undefined}/>
      <section className="panel eventList">
        <h2><Film/>{r.split_review?'Final events':r.event_review?'Reviewed events':'Event log'} <small>{v.name}</small></h2>
        {(r.events?.[v.id]||[]).map((evt,i)=>
          <button className="event" key={i} disabled={!originals} onClick={()=>{jump(evt.start,evt.end);player.current?.scrollIntoView({block:'center',behavior:'smooth'})}}>
            <span>{time(evt.start)} – {time(evt.end)}</span><b>{evt.action}</b><span>{evt.before} → {evt.after}</span>
          </button>)}
      </section>
    </>:<p>No segments are available for this task. Check the job logs and exported data.</p>}
    </>}

    {originals&&modal==='compare'&&<Compare a={chosen} others={others} close={close}/>}
    {modal==='logs'&&<Dialog title="Job logs" close={close}>
      <div className="logs">{job.logs?.map((l,i)=><div key={i}>{l}</div>)}</div>
    </Dialog>}
    {modal==='export'&&<Dialog title="Export results" close={close}>
      <div className="files">
        <a className="flowLink" href={flowUrl} target="_blank" rel="noopener noreferrer"><ExternalLink/>Open full TSM graph</a>
        <a className="flowLink" href={base+'/files/flows.zip'} download="flows.zip"><Download/>Download graph bundle</a>
        {files.map(f=><a key={f} href={base+'/files/'+f} download={f}><FileDown/>{f}</a>)}
      </div>
      {!originals?<p>Select original videos to generate new clips.</p>:!completed&&<p>Generate clips to download segments with the current boundaries.</p>}
      <button className="primary" disabled={!originals||working} onClick={()=>{close();run(base+'/export',{})}}><Film/>{completed?'Export clips again':'Generate clips'}</button>
    </Dialog>}
    {originals&&edit&&<Dialog title="Adjust stage boundary" close={close}>
      <p>{edit.entry.v.name}</p>
      <strong>{edit.entry.stage.name} → {edit.next.stage.name}</strong>
      <label className="stack">Boundary time (seconds)
        <input type="number" step=".01" min={edit.lo} max={edit.hi} value={edit.end} onChange={e=>setEdit({...edit,end:+e.target.value})}/>
      </label>
      <small>The current boundary is at {edit.entry.seg.end.toFixed(2)} s. Choose a time between {edit.lo} and {edit.hi} s. Export the clips again after saving.</small>
      <button className="primary" disabled={working||edit.end<edit.lo||edit.end>edit.hi||edit.end===edit.entry.seg.end}
        onClick={()=>{close();run(base+'/boundary',{video_id:edit.entry.v.id,stage_id:edit.target.stage.id,start:edit.target.seg.start,end:edit.end},'PATCH')}}>Save boundary</button>
    </Dialog>}
    {originals&&inspect&&<Dialog title="Review segment" close={close}>
      <p>{v.name} · Duration {v.duration.toFixed(2)} s</p>
      <div className="duo">{(['start','end'] as const).map(k=><label key={k} className="stack">{k==='start'?'Start':'End'} time (seconds)
        <input type="number" min={0} max={v.duration} step=".01" value={inspect[k]} onChange={e=>setInspect({...inspect,[k]:+e.target.value})}/></label>)}</div>
      <small>The selected model receives sampled frames and may adjust boundaries in this interval. Export the clips again after the review.</small>
      <button className="primary" disabled={working||inspect.start<0||inspect.end>v.duration||inspect.start>=inspect.end}
        onClick={()=>{close();run(base+'/inspect',{video_id:v.id,...inspect})}}>Start review</button>
    </Dialog>}
  </>
}
