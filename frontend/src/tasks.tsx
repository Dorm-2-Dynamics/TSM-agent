import { useCallback, useEffect, useRef, useState } from 'react'
import { Check, CircleSlash, Clock3, ListChecks, ListTodo, LoaderCircle, Plus, Trash2, TriangleAlert } from 'lucide-react'
import { api, busy, createdAt, Job, statusNames } from './common'

type Queue = {jobs:Job[]; max_parallel_jobs:number}

// One poll for all statuses. Only fetch the selected result when its revision changes.
export function useTasks(active:string) {
  const [queue,setQueue]=useState<Queue>()
  const [result,setResult]=useState<Job>()
  const [listError,setListError]=useState('')
  const [detailError,setDetailError]=useState('')
  const [version,setVersion]=useState(0)
  const generation=useRef(0)
  const refresh=useCallback(()=>{
    generation.current++
    setVersion(v=>v+1)
  },[])
  useEffect(()=>{
    const current=++generation.current
    let timer=0
    async function poll(){
      let delay=4000
      try{
        const data=await api<Queue>('/api/jobs')
        if(generation.current!==current)return
        setQueue(data)
        setListError('')
        if(data.jobs.some(busy))delay=1500
      }catch(e){
        if(generation.current===current)setListError('Could not refresh job status. Reconnecting…')
      }
      if(generation.current===current)timer=window.setTimeout(poll,delay)
    }
    poll()
    window.addEventListener('focus',refresh)
    return ()=>{generation.current++;clearTimeout(timer);window.removeEventListener('focus',refresh)}
  },[version])
  const summary=queue?.jobs.find(job=>job.id===active)
  const completed=summary?.status==='completed'
  const revision=summary?.revision
  useEffect(()=>{
    setDetailError('')
    setResult(undefined)
    if(!completed)return
    let valid=true,timer=0
    async function read(){
      try{
        const item=await api<Job>('/api/jobs/'+encodeURIComponent(active))
        if(!valid)return
        if(item.status==='completed'&&item.revision===revision){
          setDetailError('')
          setResult(item)
        }else {
          refresh()
          timer=window.setTimeout(read,1500)
        }
      }catch(e){
        if(!valid)return
        setDetailError('Could not load results. Retrying…')
        timer=window.setTimeout(read,4000)
      }
    }
    read()
    return ()=>{valid=false;clearTimeout(timer)}
  },[active,completed,revision])
  function update(item:Job){
    // Invalidate any in-flight list request before applying a mutation locally.
    refresh()
    setQueue(q=>{
      if(!q)return q
      const {result,...row}=item
      const jobs=q.jobs.some(j=>j.id===row.id)
        ?q.jobs.map(j=>j.id===row.id?row:j)
        :[row,...q.jobs]
      return {...q,jobs}
    })
  }
  function remove(id:string){
    refresh()
    setQueue(q=>q&&{...q,jobs:q.jobs.filter(j=>j.id!==id)})
  }
  const job=completed&&result?.id===active&&result.revision===revision
    ?{...summary,result:result.result}:summary
  return {queue,job,update,remove,refresh,problem:listError||detailError}
}

const symbols={queued:Clock3,running:LoaderCircle,completed:Check,failed:TriangleAlert,cancelled:CircleSlash}
type ListProps={
  queue?:Queue;active:string;close:()=>void;onDelete:(job:Job)=>void;pending:Record<string,string>
}
export function TaskList({queue,active,close,onDelete,pending}:ListProps){
  const jobs=queue?.jobs||[]
  const running=jobs.filter(j=>j.status==='running').length
  const queued=jobs.filter(j=>j.status==='queued').length
  const names=new Map<string,number>()
  for(const j of jobs)names.set(j.name,(names.get(j.name)||0)+1)
  return <>
    <a className="newTask" href="#new" onClick={close}><Plus/>New analysis</a>
    <div className="queueHeading between">
      <h2><ListTodo/>Jobs</h2>
      {queue&&<small>{jobs.length} total</small>}
    </div>
    <div className="queueStats">
      <span title="Each workbench and command-line batch has its own concurrency limit."><i/>Running <b>{running}{queue&&running<=queue.max_parallel_jobs&&' / '+queue.max_parallel_jobs}</b></span>
      <span><i/>Queued <b>{queued}</b></span>
    </div>
    <nav className="jobList" aria-label="Analysis jobs">
      {!queue?<p className="loading row"><LoaderCircle className="spin"/>Loading jobs…</p>:
        jobs.length===0?<div className="emptyList">
          <ListChecks/><b>No jobs yet</b><small>Start an analysis to see progress and results here.</small>
        </div>:jobs.map(j=>{
          const Icon=symbols[j.status]
          const selected=active===j.id
          return <div key={j.id} className={'jobItem '+j.status+(selected?' current':'')}>
            <a href={'#job/'+j.id} onClick={close} aria-current={selected?'page':undefined}>
              <div className="jobName">
                <strong title={j.name+' · '+j.id}>{j.name}</strong>
                {(names.get(j.name)??0)>1&&<small>#{j.id.slice(-4)}</small>}
              </div>
              <div className="jobMeta">
                <span><Icon className={j.status==='running'?'spin':''}/>{pending[j.id]||statusNames[j.status]}</span>
                <time dateTime={j.created_at} title={createdAt(j.created_at,true)}>{createdAt(j.created_at)}</time>
              </div>
              {busy(j)&&<div className="jobStep">
                <div className="between"><span title={j.step}>{j.step}</span><b>{Math.round(j.progress)}%</b></div>
                <progress max={100} value={j.progress} aria-label={'Progress for '+j.name}/>
              </div>}
              {j.error&&<small className="error" title={j.error}>{j.error}</small>}
            </a>
            <button className="plain icon deleteTask" aria-label={'Delete job '+j.name} title="Delete job"
              disabled={!!pending[j.id]} onClick={()=>onDelete(j)}><Trash2/></button>
          </div>
        })}
    </nav>
  </>
}
