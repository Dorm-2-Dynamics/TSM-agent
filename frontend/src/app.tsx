import { useEffect, useState, useRef } from 'react'
import { Check, CircleStop, Clock3, CloudUpload, FileVideo, Settings, LoaderCircle, Play, RefreshCw, SlidersHorizontal, TriangleAlert, X, PanelLeft } from 'lucide-react'
import { api, ApiStatus, busy, count, createdAt, Dialog, Job, jobPath, Library, media, qualityNames, Run, statusNames, strategyNames, time, total, UsageLine, Video } from './common'
import { ApiDialog } from './credentials'
import { discardUploads, extensions, JobSources, useTemporaryUploads, videoTypes } from './uploads'
import Results from './results'
import { TaskList, useTasks } from './tasks'
import './style.css'

function Brand(){
  return <a className="brand" href="#new" aria-label="Back to the video library">
    <svg width="35" height="35" viewBox="0 0 36 36" fill="none">
      <rect width="36" height="36" rx="10" fill="currentColor"/>
      <path d="M8 9v18M13 11v14M18 10l11 8-11 8z" stroke="white" strokeWidth="2.6" strokeLinejoin="round" strokeLinecap="round"/>
    </svg>
    <strong>TSM Agent</strong><span className="version">V14</span>
  </a>
}

const tips = {
  full:'Find substages and review modes.',
  lite:'Find top-level stages and modes.',
  baseline:'Analyze in a single pass.'
}
function ReviewSettings({library}:{library:Library}){
  const limits = [
    ['Split review', library.split_review_rounds],
    ['Boundary review', library.mode_review_rounds],
    ['Global mode review', library.global_review_rounds]
  ] as const
  const disabled=limits.filter(([,limit])=>limit===0).length
  return <details className="reviewSettings">
    <summary>Review limits{disabled>0&&' · '+disabled+' off'}</summary>
    <dl className="reviewLimits">
      {limits.map(([name,limit])=><div key={name}><dt>{name}</dt><dd>{limit?'up to '+count(limit,'round'):'off'}</dd></div>)}
    </dl>
    {library.global_review_rounds>0&&<small>Modes share a graph node only when review confirms matching dynamics and progress.</small>}
  </details>
}
function NewJob({library,run,working,notify,setup}:{library:Library,run:Run,working:boolean,notify:(text:string)=>void,setup:()=>void}){
  const held=useTemporaryUploads()
  const suggestedName=useRef('')
  const [name,setName]=useState('')
  const [videos,setVideos]=useState<Video[]>([])
  const [omitted,setOmitted]=useState<string[]>([])
  const [preview,setPreview]=useState<Video>()
  const [upload,setUpload]=useState(false)
  const [drag,setDrag]=useState(false)
  const [quality,setQuality]=useState<Job['quality']>('standard')
  const [strategy,setStrategy]=useState<Job['strategy']>('full')
  const [depth,setDepth]=useState(String(library.max_depth??8))
  const maxDepth=strategy==='full'?Number(depth):1
  const validDepth=Number.isInteger(maxDepth)&&maxDepth>=1&&maxDepth<=16
  const [clips,setClips]=useState(true)
  const [append,setAppend]=useState(false)
  const file=useRef<HTMLInputElement>(null)
  const folder=useRef<HTMLInputElement>(null)
  const selected=videos.filter(v=>!omitted.includes(v.id))
  const selectionLimit=Math.min(24,library.max_images)
  const all=selected.length===videos.length
  function replaceVideos(next:Video[]){
    const ids=next.map(video=>video.id)
    discardUploads(held.current.ids.filter(id=>!ids.includes(id)))
    held.current.ids=ids
    setVideos(next)
  }
  const clear=()=>{
    replaceVideos([]);setName('');setOmitted([]);setAppend(false);setPreview(undefined)
  }
  const submit=async()=>{
    if(!validDepth||working||upload)return
    const ids=selected.map(v=>v.id)
    const generation=held.current.generation
    // Don't race an in-flight submission if the user navigates to a different job.
    held.current.ids=held.current.ids.filter(id=>!ids.includes(id))
    try{
      await run('/api/jobs',{name:name.trim()||'Video analysis',video_ids:ids,quality,strategy,max_depth:maxDepth,clips})
    }finally{
      if(held.current.generation===generation)held.current.ids.push(...ids)
      else discardUploads(ids)
    }
  }
  async function addFiles(files:FileList|null){
    if(!files?.length||upload||working)return
    const generation=held.current.generation
    const valid=Array.from(files).filter(f=>extensions.includes(f.name.split('.').pop()!.toLowerCase()))
    if(!valid.length){notify('Choose an MP4, MOV, M4V, AVI, WebM, or MKV file.');return}
    if(valid.length>24){notify('Import up to 24 videos at a time. Select fewer files and try again.');return}
    setUpload(true)
    try{
      const body=new FormData()
      valid.forEach(v=>body.append('files',v))
      const data=await api<{videos:Video[]}>('/api/upload',body)
      if(held.current.generation!==generation){
        discardUploads(data.videos.map(v=>v.id))
        return
      }
      const previous=append?videos:[]
      const merged=new Map([...previous,...data.videos].map(x=>[x.id,x]))
      replaceVideos(Array.from(merged.values()))
      if(!previous.length)setOmitted([])
      const fallback=(valid[0].webkitRelativePath.split('/')[0]||valid[0].name.replace(/\.[^.]*$/,'')).slice(0,60)
      if(!previous.length||!name){
        const old=suggestedName.current
        suggestedName.current=fallback
        setName(current=>!current||current===old?fallback:current)
      }
    }catch(e){if(held.current.generation===generation)notify(String(e))}
    finally{if(held.current.generation===generation)setUpload(false)}
  }
  const hiddenProps={multiple:true,disabled:upload||working,type:'file',accept:videoTypes,
    onChange:(e:React.ChangeEvent<HTMLInputElement>)=>{addFiles(e.target.files);e.target.value=''}}
  return <>
    <div className="intro">
      <h1>New analysis</h1>
      <p>Turn demonstration videos into a graph of tasks, stages, and modes.</p>
    </div>
    <div className="columns">
      <div className="panel source">
        <h2><FileVideo/>Video library</h2>
        <small className="uploadNote">Uploads are temporary. Keep your original files for playback or editing after analysis.</small>
        <input ref={file} hidden {...hiddenProps}/>
        <input ref={folder} hidden {...hiddenProps} {...{webkitdirectory:''}}/>
        <div className={'drop '+(drag?'over':'')+(!videos.length?' empty':'')}
          onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)}
          onDrop={e=>{e.preventDefault();setDrag(false);addFiles(e.dataTransfer.files)}}>
          {upload?<><LoaderCircle className="spin"/>Importing videos…</>:<>
           <CloudUpload/>
           <div><div className="droplinks">Drop videos here or <button className="link" onClick={()=>file.current?.click()}>choose files</button>
             <span aria-hidden="true">/</span><button className="link" onClick={()=>folder.current?.click()}>choose a folder</button>
           </div>
           <div className="meta">MP4, MOV, M4V, AVI, WebM, and MKV</div></div>
          </>}
        </div>
        {!!videos.length&&<div className="importOption"><label><input type="checkbox" checked={append} onChange={e=>setAppend(e.target.checked)}/> Keep current videos</label>
          <span>{append?'New imports will be added to this list.':'New imports will replace this list.'}</span></div>}
        {!!videos.length&&<>
          <div className="between selection">
            <label><input type="checkbox" checked={all} ref={el=>{if(el)el.indeterminate=!!selected.length&&!all}} onChange={()=>setOmitted(all?videos.map(v=>v.id):[])}/>
              {selected.length} of {videos.length} selected</label>
            <span className="meta row"><Clock3/>{time(total(selected),0)}</span>
            <button className="plain" onClick={clear} disabled={upload||working}>Clear</button>
          </div>
          <div className="grid">
            {videos.map((v,i)=>{
              const chosen=!omitted.includes(v.id)
              return <div key={v.id} className={'videoTile '+(!chosen?'omitted':'')}>
                <button className="shot" aria-label={'Preview '+v.name} onClick={()=>setPreview(v)}>
                  <img src={media(v,'cover')} alt="" loading={i>5?'lazy':'eager'}/>
                  <span className="badge">{time(v.duration,0)}</span><span className="play"><Play fill="white"/></span>
                </button>
                <button aria-pressed={chosen} aria-label={'Select '+v.name} className="pick" onClick={()=>setOmitted(chosen?[...omitted,v.id]:omitted.filter(x=>x!==v.id))}>
                  {chosen&&<Check strokeWidth={3.5}/>}
                </button>
                <button className="file" title={v.name} onClick={()=>setPreview(v)}><span>{String(i+1).padStart(2,'0')}</span><b>{v.name}</b></button>
              </div>
            })}
          </div>
        </>}
      </div>
      <aside className="panel config">
        <h2><SlidersHorizontal/>Analysis settings</h2>
        <label className="stack">Job name<input value={name} onChange={e=>setName(e.target.value)} placeholder="Video analysis" maxLength={60}/></label>
        <div className="stack">Sampling quality
          <div className="tabs">{(Object.keys(qualityNames) as Job['quality'][]).map(q=>
            <button key={q} aria-pressed={quality===q} onClick={()=>setQuality(q)}>{qualityNames[q]}</button>)}</div>
        </div>
        <div className="stack">Analysis strategy
          {(['full','lite','baseline'] as const).map(s=>
            <label key={s} className={'strategy '+(strategy===s?'active':'')}>
              <input type="radio" checked={strategy===s} onChange={()=>setStrategy(s)} name="strategy"/>
              <span><b>{strategyNames[s]}</b><small>{tips[s]}</small></span>
            </label>)}
          {selected.length>1&&strategy!=='baseline'&&<small>Events are reviewed before stages are aligned.</small>}
        </div>
        {strategy==='full'?<div className="stack depthSetting">
          <label className="between">Max depth (1–16)
            <input name="max_depth" type="number" inputMode="numeric" required min={1} max={16} step={1}
              aria-invalid={!validDepth} aria-describedby="depthHint" value={depth} onChange={e=>setDepth(e.target.value)}/>
          </label>
          <small id="depthHint">Set 1 for a single level. Branches can stop early.</small>
          <ReviewSettings library={library}/>
          {!validDepth&&<small role="alert" className="error">Enter a whole number from 1 to 16.</small>}
        </div>:<small>{strategyNames[strategy]} analysis returns only top-level stages and modes.</small>}
        <div className="between switchBox">
          <div>Export video clips<small>Organize clips by stage and mode.</small></div>
          <button role="switch" aria-label="Export video clips" aria-checked={clips} className="switch" onClick={()=>setClips(!clips)}><i/></button>
        </div>
        {library.configured?<button className="primary submit" onClick={submit} disabled={!selected.length||selected.length>selectionLimit||!validDepth||working||upload}>
          {working?<LoaderCircle className="spin"/>:<Play fill="currentColor" size={16}/>}{selected.length>selectionLimit?'Select up to '+count(selectionLimit,'video'):selected.length?'Start analysis':'Select videos to start'}
        </button>:<button className="primary submit" onClick={setup}><Settings/>Set up API</button>}
        {library.configured&&selectionLimit<24&&selected.length>selectionLimit&&<small className="error">Each video needs at least one image. Select fewer videos or increase the image limit in API settings.</small>}
        <small className="notice">{library.configured?'Each job sends sampled frames and observations to the selected provider.':'You can preview videos and browse saved results before setting up a model.'}</small>
      </aside>
    </div>
    {preview&&<Dialog wide title={preview.name} close={()=>setPreview(undefined)}>
      <video autoPlay muted controls playsInline src={media(preview)} poster={media(preview,'cover')}/>
      <div className="meta">{preview.width} × {preview.height} · {time(preview.duration,2)} · {preview.fps.toFixed(1)} fps</div>
    </Dialog>}
  </>
}

function Progress({job:j,run,working}:{job:Job,run:Run,working:boolean}){
  const live=busy(j)
  return <section className="panel progress">
    <div className="between wrap"><h2>{live?<LoaderCircle className="spin"/>:<TriangleAlert/>}{j.step||statusNames[j.status]}</h2>
      <button onClick={()=>run(jobPath(j)+(live?'/cancel':'/retry'),{})} disabled={working||(!live&&j.sources_available===false)}>{live?<CircleStop/>:<RefreshCw/>}{live?'Cancel job':'Retry'}</button>
    </div>
    <div className="row"><progress aria-label="Job progress" value={j.progress} max={100}/><b>{Math.round(j.progress)}%</b></div>
    {j.error&&<div className="error">{j.error}</div>}
    <UsageLine usage={j.usage}/>
    {!!j.logs?.length&&<div className="logs">{j.logs.slice().reverse().map((x,i)=><div key={i}>{x}</div>)}</div>}
  </section>
}

const route=()=>location.hash.startsWith('#job/')?location.hash.slice(5):''
function publicSettings({configured,provider,endpoint,model,max_images}:ApiStatus){
  return {configured,provider,endpoint,model,max_images}
}
function App(){
  const [lib,setLib]=useState<Library>()
  const [modal,setModal]=useState('')
  const [error,setError]=useState('')
  const [pending,setPending]=useState<Record<string,string>>({})
  const [confirm,setConfirm]=useState<Job>()
  const [active,setActive]=useState(route)
  const firstLoad=useRef(true)
  const settingsRevision=useRef(0)
  const {queue,job:j,refresh,update,remove,problem}=useTasks(active)
  const working=!!pending[active]
  function finish(id:string){
    setPending(current=>{
      const next={...current}
      delete next[id]
      return next
    })
  }
  const close=()=>setModal('')
  const setup=()=>setModal('api')
  function updateSettings(status:ApiStatus){
    settingsRevision.current++
    setLib(current=>current&&{...current,...publicSettings(status)})
  }
  useEffect(()=>{
    function onChange(){
      setActive(route());setError('');close();setConfirm(undefined);window.scrollTo(0,0)
    }
    window.addEventListener('hashchange',onChange)
    return ()=>window.removeEventListener('hashchange',onChange)
  },[])
  useEffect(()=>{
    let valid=true
    const revision=settingsRevision.current
    api<Library>('/api/library').then(data=>{
      if(!valid)return
      const {providers,max_depth,split_review_rounds,split_review_max_frames,mode_review_rounds,global_review_rounds}=data
      if(!Array.isArray(providers)||!providers.length)throw new Error('Restart the local server to load the available API providers.')
      const fresh={providers,max_depth,split_review_rounds,split_review_max_frames,mode_review_rounds,global_review_rounds}
      setLib(current=>({...fresh,...publicSettings(revision===settingsRevision.current||!current?data:current)}))
      if(firstLoad.current&&!data.configured)setModal(current=>current||'api')
      firstLoad.current=false
    }).catch(e=>{if(valid)setError(String(e))})
    return ()=>{valid=false}
  },[!!active])
  useEffect(()=>{
    // Another tab can change or clear this server's session settings.
    function sync(){
      if(firstLoad.current)return
      const revision=settingsRevision.current
      api<ApiStatus>('/api/credentials').then(status=>{
        if(revision===settingsRevision.current)updateSettings(status)
      }).catch(()=>{})
    }
    window.addEventListener('focus',sync)
    return ()=>window.removeEventListener('focus',sync)
  },[])

  // An export, edit or cancellation must never block actions on another job.
  const run:Run=async (path,body,method)=>{
    if(working)return
    setPending(current=>({...current,[active]:path.endsWith('/cancel')?'Canceling…':'Submitting…'}));setError('')
    try{
      const next=await api<Job>(path,body,method)
      update(next)
      if(!active&&!route())location.hash='job/'+next.id
    }catch(e){setError(String(e));refresh()}
    finally{finish(active)}
  }
  async function deleteTask(job:Job){
    setConfirm(undefined)
    setPending(current=>({...current,[job.id]:'Deleting…'}));setError('')
    try{
      await api(jobPath(job),undefined,'DELETE')
      remove(job.id)
      if(route()===job.id)location.replace('#new')
    }catch(e){setError('Could not delete “'+job.name+'”. '+String(e));refresh()}
    finally{finish(job.id)}
  }
  const list=<TaskList queue={queue} active={active} close={close} pending={pending}
    onDelete={job=>{close();setConfirm(job)}}/>
  return <>
    <header><div className="shell between">
      <button className="plain icon showTasks" aria-label="Show jobs" onClick={()=>setModal('tasks')}><PanelLeft/></button>
      <Brand/><span className="subbrand">Video task analysis</span>
      <div className="row tools">
        {lib&&<span title={lib.configured?lib.model:'API setup required'} className="row model"><i className={lib.configured?'ready':''}/><bdi>{lib.configured?lib.model:'No model set'}</bdi></span>}
        {lib&&<button className={lib.configured?'plain':'active'} aria-haspopup="dialog" onClick={setup}><Settings/>API settings</button>}
      </div>
    </div></header>
    <div className="workbench">
      <aside className="taskPanel" aria-label="Jobs">{list}</aside>
      <main>
        {error&&<div role="alert" className="banner error between"><span>{error}</span><button onClick={()=>setError('')} className="plain icon" aria-label="Dismiss error"><X/></button></div>}
        {problem&&<div role="status" className="warning">{problem}</div>}
        {lib&&!active&&<NewJob library={lib} run={run} working={working} notify={setError} setup={setup}/>}
        {active&&j&&<>
          <div className="between wrap jobTitle"><h1>{j.name}</h1>
            <span className={'state '+j.status}>{statusNames[j.status]}</span>
            <span className="meta">{count(j.video_ids.length,'video')} · {qualityNames[j.quality]} sampling · {strategyNames[j.strategy]}
              {j.strategy!=='full'?' · 1 level':j.max_depth?' · Max depth '+j.max_depth:''}</span>
          </div>
          {!busy(j)&&!!j.source_files?.length&&<JobSources key={j.id} job={j} working={working} update={update} refresh={refresh}
            pending={step=>step?setPending(current=>({...current,[j.id]:step})):finish(j.id)}/>}
          {pending[j.id]==='Deleting…'?<p className="loading row"><LoaderCircle className="spin"/>Deleting job files…</p>:j.status==='completed'
            ?j.result?<Results key={j.id+'-'+j.revision} job={j} working={working} run={run}/>:<p>Loading results…</p>
            :<Progress job={j} working={working} run={run}/>}
        </>}
        {active&&queue&&!j&&<div className="panel missingJob">
          <h2>Job not found</h2><p>This job may have been deleted. Choose another job or <a href="#new" className="link">start a new analysis</a>.</p>
        </div>}
        {(!lib&&!active||active&&!queue)&&!error&&<p className="loading row"><LoaderCircle className="spin"/>Loading workspace…</p>}
        {error&&!lib&&<button onClick={()=>location.reload()}><RefreshCw/>Reconnect</button>}
        <footer>TSM Agent <span>Task · Stage · Mode</span></footer>
      </main>
    </div>
    {modal==='tasks'&&<Dialog title="Jobs" close={close}><div className="taskDrawer">{list}</div></Dialog>}
    {confirm&&<Dialog title="Delete job" close={()=>setConfirm(undefined)}>
      <p>Delete <strong>“{confirm.name}”</strong>? {busy(confirm)&&'This will stop the job first. '}This permanently deletes the job record and all versions of its results, including graphs and clips.</p>
      <small>Created {createdAt(confirm.created_at,true)} · Job ID {confirm.id}</small>
      <small>Your original files and other jobs will be kept.</small>
      <div className="row confirmActions"><button onClick={()=>setConfirm(undefined)}>Cancel</button>
        <button className="danger" onClick={()=>deleteTask(confirm)}>Delete job</button></div>
    </Dialog>}
    {modal==='api'&&lib&&<ApiDialog key={JSON.stringify(publicSettings(lib))} saved={lib} providers={lib.providers} onChange={updateSettings} close={close}/>}
  </>
}
import { createRoot } from 'react-dom/client'
createRoot(document.getElementById('root')!).render(<App/>)
