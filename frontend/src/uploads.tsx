import { useEffect, useRef, useState } from 'react'
import { FileVideo, LoaderCircle, Unlink } from 'lucide-react'
import { api, count, Job, jobPath } from './common'

export const extensions=['mp4','mov','m4v','avi','webm','mkv']
export const videoTypes=extensions.map(x=>'.'+x).join(',')

// Each import can add up to 24 files. A draft can contain several imports.
async function signalUploads(action:'release'|'keepalive',ids:string[]){
  const requests=[]
  for(let i=0;i<ids.length;i+=24){
    const body=JSON.stringify({video_ids:ids.slice(i,i+24)})
    requests.push(fetch('/api/uploads/'+action,{
      method:'POST',headers:{'Content-Type':'application/json'},body,
      mode:'same-origin',redirect:'error',cache:'no-store',keepalive:action==='release'
    }))
  }
  const responses=await Promise.all(requests)
  if(responses.some(response=>!response.ok))throw new Error('Could not reach the upload service.')
}

export function discardUploads(ids:string[]){
  // A disconnected tab cannot retry. The server also expires abandoned copies.
  return signalUploads('release',ids).catch(()=>{})
}

export function useTemporaryUploads(refresh?:()=>void){
  const held=useRef({ids:[] as string[],generation:0})
  useEffect(()=>{
    function release(){
      held.current.generation++
      if(held.current.ids.length)void discardUploads(held.current.ids).then(refresh)
      held.current.ids=[]
    }
    function restore(event:PageTransitionEvent){
      // The previous draft no longer exists after leaving the page.
      if(event.persisted)location.reload()
    }
    const timer=window.setInterval(()=>{
      if(held.current.ids.length)void signalUploads('keepalive',held.current.ids).catch(()=>{})
    },90000)
    window.addEventListener('pagehide',release)
    window.addEventListener('pageshow',restore)
    return ()=>{
      window.removeEventListener('pagehide',release)
      window.removeEventListener('pageshow',restore)
      window.clearInterval(timer)
      release()
    }
  },[refresh])
  return held
}

type SourceProps={job:Job;working:boolean;update:(job:Job)=>void;refresh:()=>void;pending:(step:string)=>void}
export function JobSources({job,working,update,refresh,pending}:SourceProps){
  const held=useTemporaryUploads(refresh)
  const input=useRef<HTMLInputElement>(null)
  const [error,setError]=useState('')
  const files=job.source_files!
  const available=job.sources_available===true
  useEffect(()=>{
    if(!available)held.current.ids=[]
  },[available,held])
  async function change(selection?:File[]){
    if(working||selection?.length===0)return
    setError('')
    if(selection&&selection.length!==files.length){
      setError('Select '+count(files.length,'original video')+' together for this job.')
      return
    }
    const generation=held.current.generation
    pending(selection?'Checking videos…':'Releasing videos…')
    try{
      if(selection){
        const form=new FormData()
        selection.forEach(file=>form.append('files',file))
        const next=await api<Job>(jobPath(job)+'/sources',form)
        if(held.current.generation!==generation){
          void discardUploads(next.video_ids).then(refresh)
          return
        }
        held.current.ids=next.video_ids
        update(next)
      }else{
        await signalUploads('release',job.video_ids)
        held.current.ids=[]
        if(held.current.generation===generation)update({...job,sources_available:false})
      }
    }catch(e){
      if(held.current.generation===generation)setError(String(e))
    }finally{
      pending('')
    }
  }
  return <section className="originals" aria-label="Original videos">
    <div className="between wrap">
      <div className="sourceNote">
        <strong>{available?'Originals connected temporarily':'Original uploads removed'}</strong>
        <small>{available?'Temporary copies are removed when you leave this job or finish an operation.':
          job.status==='completed'?'Select the originals for full playback, editing or new exports. Saved results remain available.':
          'Select the original videos to retry this job.'}</small>
        {!available&&<details>
          <summary>View {count(files.length,'file name')}</summary>
          <ul>{files.map(file=><li key={file.id}>{file.name}</li>)}</ul>
        </details>}
      </div>
      <input type="file" hidden multiple ref={input} accept={videoTypes}
        onChange={e=>{const selection=Array.from(e.target.files||[]);e.target.value='';void change(selection)}}/>
      <button className="small" disabled={working} onClick={()=>available?change():input.current?.click()}>
        {working?<LoaderCircle className="spin"/>:available?<Unlink/>:<FileVideo/>}
        {available?'Release originals':'Select original videos'}
      </button>
    </div>
    {error&&<small className="error" role="alert">{error}</small>}
  </section>
}
