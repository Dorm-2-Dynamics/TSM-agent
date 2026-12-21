import { ReactNode, useEffect, useRef } from 'react'
import { X } from 'lucide-react'

export type Video = {id:string; name:string; duration:number; width:number; height:number; fps:number}
export type Segment = {video_id:string; start:number; end:number; evidence:number[]; reason:string; uncertain:boolean; edited?:boolean}
export type Stage = {id:string; name:string; goal:string; modes:Mode[]}
export type Mode = {id:string; name:string; description:string; segments:Segment[]; stages:Stage[]}
export type Task = {id:string; name:string; description:string; video_ids:string[]; stages:Stage[]}
export type Event = {start:number; end:number; action:string; before:string; after:string; uncertain?:boolean}
type TrajectoryReview = {
  before_count:number; after_count:number; reason:string; original:Event[]; frame_times?:number[]
  edits:{first:string;last:string;reason:string;replacement:Event[]}[]
  skipped?:string[]; fallback?:boolean
}
export type ModeEvidence = {frame:string; video:string; event:string; mode:string; time:number}
type SplitProposal = {
  video:string; event:string; start:number; end:number; reason:string
  original_event?:Event; replacements?:Event[]; anchors?:number[]
  applied:boolean; decision?:'split'|'keep'|'uncertain'|''; verdict?:string; cuts?:number[]; evidence?:ModeEvidence[]
}
type SplitRound = {
  round:number; task_id:string; summary:string; frames:number; check_frames?:number; before:number; after:number; proposals:SplitProposal[]
}
type ModeProposal = {
  kind:'parallel'|'serial'|'absorb'; source:string; target:string
  source_name:string; target_name:string; videos:string[]; name:string
  reason:string; verdict?:string; applied:boolean
  survivors?:string[]; evidence?:ModeEvidence[]
}
type ModeReviewTask = {
  task_id:string; before:number; after:number; stop:string
  rounds:{round:number; summary:string; frames:number; proposals:ModeProposal[]}[]
}
export type ModeIdentity = {node_id:string; dynamics_id:string; name:string; description:string}
export type ModeProfile = {
  progress_before:string; progress_after:string; functional_goal:string; dynamics:string
  prerequisites:string[]; effects:string[]; constraints:string[]; remaining_goals:string[]; uncertainty:string
}
type Decision = 'same'|'different'|'uncertain'
type GlobalComparison = {
  a:string; b:string; dynamics:Decision; progress:Decision
  dynamics_reason:string; progress_reason:string; status:string; evidence?:ModeEvidence[]
  conditions?:{entry:Decision; exit:Decision; context:Decision}
  initial?:Partial<Record<'dynamics_reviewer'|'progress_reviewer',{reason:string}>>
}
type GlobalReviewTask = {
  task_id:string; before:number; after:number; stop:string
  profiles?:Record<string,ModeProfile>; dynamics_count?:number; possible_pairs?:number; compared_pairs?:number
  rounds:{round:number; summary:string; comparisons:GlobalComparison[]; audit?:string; frames?:number; notes?:string[]}[]
}
type Usage = {input_tokens:number; output_tokens:number; calls:number; cache_hits:number; by_role?:Record<string,number>; elapsed_seconds:number}
type Review = {video:string;start:number;end:number;finding:string;changed:string[];uncertain:boolean}
type BranchDecision = {
  mode_id:string; depth:number; decision:'split'|'stop'; reason:string
  members:string[]; path:string[]; source:string; retained?:Record<string,string>
}
export type Result = {
  videos:Video[]; tasks:Task[]; events:Record<string,Event[]>; warnings:string[]; usage:Usage; reviews?:Review[]
  aliases?:Record<string,string>
  event_review?:{trajectories:Record<string,TrajectoryReview>;frame_count:number;warnings?:string[]}
  split_review?:{before:number;after:number;rounds:SplitRound[];stop:string;stale?:string;warnings?:string[]}
  mode_review?:{tasks:ModeReviewTask[];stale?:string}
  global_review?:{mapping:Record<string,ModeIdentity>;tasks:GlobalReviewTask[];stale?:string}
  recursion?:BranchDecision[]
}
export type Job = {
  id:string; name:string; status:'queued'|'running'|'completed'|'failed'|'cancelled'
  progress:number; step:string; logs:string[]; created_at:string; error?:string; usage?:Usage
  quality:'fast'|'standard'|'fine'; strategy:'baseline'|'lite'|'full'; clips:boolean; max_depth:number
  video_ids:string[]; result?:Result; action?:string; revision?:number
  sources_available?:boolean
  source_files?:{id:string;name:string}[]
}
export type Provider = {id:string; name:string; endpoint:string; model:string; key_required:boolean}
export type ApiStatus = {configured:boolean; provider:string; endpoint:string; model:string; max_images:number}
export type Library = ApiStatus & {
  providers:Provider[]; max_depth?:number
  split_review_rounds:number; split_review_max_frames:number; mode_review_rounds:number; global_review_rounds:number
}
export type Run = (path:string,body?:unknown,method?:string)=>Promise<void>
export const qualityNames = { fast:'Fast', standard:'Standard', fine:'Fine' }
export const strategyNames = { baseline:'Direct', lite:'Lite', full:'Full' }
export const statusNames = {queued:'Queued', running:'Running', completed:'Completed', failed:'Failed', cancelled:'Canceled'}
export const count = (n:number, noun:string, plural=noun+'s')=>
  n.toLocaleString('en-US')+' '+(n===1?noun:plural)

const jobDate = (withYear:boolean)=>new Intl.DateTimeFormat('en-US', {
  year:withYear?'numeric':undefined, month:'short', day:'numeric',
  hour:'2-digit', minute:'2-digit', second:'2-digit', hourCycle:'h23'
})
const shortDate = jobDate(false), fullDate = jobDate(true)
export function createdAt(value:string, withYear=false){
  const date=new Date(value)
  return Number.isNaN(date.getTime()) ? value : (withYear?fullDate:shortDate).format(date)
}

export const busy = (j:Job)=>j.status==='queued'||j.status==='running'
export const total = (videos:Video[])=>videos.reduce((s,v)=>s+v.duration,0)
export const time = (t:number,d=1)=>{
  const u=Number((t||0).toFixed(d))
  return String(Math.floor(u/60)).padStart(2,'0')+':'+(u%60).toFixed(d).padStart(d?3+d:2,'0')
}
export const media = (v:Video,what='play')=>'/api/videos/'+encodeURIComponent(v.id)+'/'+what
export const jobPath = (job:Job)=>'/api/jobs/'+encodeURIComponent(job.id)
export async function api<T>(path:string,body?:unknown,method?:string):Promise<T>{
  const form = body instanceof FormData
  const resp = await fetch(path,{method:method||(!body?'GET':'POST'),
    body:form?body:JSON.stringify(body),headers:body&&!form?{'Content-Type':'application/json'}:{},cache:'no-store'})
  const json=await resp.json().catch(()=>null)
  if(!resp.ok||json===null) throw new Error(typeof json?.detail==='string'?json.detail:'Request failed (HTTP '+resp.status+')')
  return json
}

export function Dialog({title,close,children,wide=false}:{title:string; close:()=>void; children:ReactNode; wide?:boolean}){
  const ref=useRef<HTMLDialogElement>(null)
  useEffect(()=>{ const d=ref.current!;d.showModal();return ()=>d.close() },[])
  return <dialog aria-label={title} className={wide?'wide':''} ref={ref} onCancel={e=>{e.preventDefault();close()}} onClick={e=>{if(e.target===e.currentTarget)close()}}>
    <div className="dialogBody">
      <div className="between"><h2>{title}</h2><button className="plain icon" aria-label="Close" onClick={close}><X/></button></div>
      {children}
    </div>
  </dialog>
}

const roleNames:Record<string,string>={
  observer:'Observation', event_review:'Event review', stage:'Stage detection', mode:'Mode grouping',
  substage:'Substage detection', submode:'Submode grouping', hierarchy:'Hierarchy',
  verifier:'Verification', inspect:'Segment review', labels:'Label review', baseline:'Direct analysis',
  mode_review:'Merge proposals', mode_check:'Merge verification', mode_profile:'Mode profiles',
  split_review:'Split review', split_check:'Split verification',
  global_candidates:'Candidate search', dynamics_reviewer:'Dynamics review',
  progress_reviewer:'Progress review', global_check:'Global consistency check'
}
export function UsageLine({usage:u}:{usage?:Usage}){
  if (!u) return null
  return <div className="usage">
    <span>Elapsed <b>{time(u.elapsed_seconds,0)}</b></span>
    <span>Calls <b>{(u.calls||0).toLocaleString('en-US')}</b></span>
    <span>Tokens in / out <b>{(u.input_tokens||0).toLocaleString('en-US')} / {(u.output_tokens||0).toLocaleString('en-US')}</b></span>
    {u.by_role&&<span>Calls by role · {Object.entries(u.by_role).map(([role,n])=>(roleNames[role]||role)+' '+n).join(' · ')}</span>}
  </div>
}
