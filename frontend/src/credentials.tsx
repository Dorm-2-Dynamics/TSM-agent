import { useEffect, useRef, useState } from 'react'
import { Check, LoaderCircle, LockKeyhole, PlugZap } from 'lucide-react'
import { ApiStatus, Dialog, Provider } from './common'

type Props={saved:ApiStatus; providers:Provider[]; onChange:(status:ApiStatus)=>void; close:()=>void}
type Action='test'|'save'|'clear'
const base=(value:string)=>value.trim().replace(/\/+$/,'')

function validEndpoint(value:string){
  if(!/^https?:\/\//i.test(value)||/[\s\\?#]/.test(value))return false
  try{
    const url=new URL(value)
    if(url.username||url.password)return false
    return url.protocol==='https:'||['localhost','127.0.0.1','[::1]'].includes(url.hostname)
  }catch{return false}
}

function requestError(status:number,detail:unknown,key:string){
  if(status===409)return 'Wait for queued and running model jobs to finish or cancel them before changing settings.'
  // The local server supplies short, static messages. Never show raw provider output.
  const sensitive=/[\x00-\x1f<>{}]|https?:\/\/\S+|bearer\s+\S+|\bsk-|\bAIza|[a-z0-9_-]{32,}|(?:key|token|secret)\s*[:=]/i
  if([400,422,502].includes(status)&&typeof detail==='string'&&detail.trim()&&detail.length<300&&
    (!key||!detail.includes(key))&&!sensitive.test(detail))return detail
  return status===502?'Connection test failed. Check the model, endpoint and API key.':'Check your API settings and try again.'
}

export function ApiDialog({saved,providers,onChange,close}:Props){
  const initial=providers.find(p=>p.id===saved.provider)||providers[0]
  const [provider,setProvider]=useState(initial)
  const providerField=useRef<HTMLSelectElement>(null)
  const keyField=useRef<HTMLInputElement>(null)
  const modelField=useRef<HTMLInputElement>(null)
  const endpointField=useRef<HTMLInputElement>(null)
  const limitField=useRef<HTMLInputElement>(null)
  const advanced=useRef<HTMLDetailsElement>(null)
  const request=useRef<AbortController>()
  const [pending,setPending]=useState<Action>()
  const [error,setError]=useState('')
  const [tested,setTested]=useState(false)
  const [endpointChanged,setEndpointChanged]=useState(false)
  const canTestSaved=saved.configured&&saved.provider===provider.id&&!endpointChanged

  useEffect(()=>{
    providerField.current?.focus()
    return ()=>request.current?.abort()
  },[])

  function resetFeedback(){
    setError('')
    setTested(false)
  }

  function selectProvider(id:string){
    const next=providers.find(p=>p.id===id)!
    setProvider(next)
    keyField.current!.value=''
    endpointField.current!.value=next.endpoint
    modelField.current!.value=next.model
    limitField.current!.value='250'
    setEndpointChanged(base(next.endpoint)!==base(saved.endpoint))
    resetFeedback()
  }

  function closeDialog(){
    if(pending==='save'||pending==='clear')return
    request.current?.abort()
    close()
  }

  function readFields(test:boolean){
    const key=keyField.current!.value.trim()
    const endpoint=base(endpointField.current!.value)
    const model=modelField.current!.value.trim()
    const maxImages=limitField.current!.valueAsNumber
    if(!model){
      setError('Enter the model ID from your provider.')
      modelField.current!.focus()
      return
    }
    if(!validEndpoint(endpoint)){
      setError('Use an HTTPS base URL without credentials, a query or a fragment. HTTP is allowed on localhost.')
      endpointField.current!.focus()
      return
    }
    if(key&&(model===key||(key.length>=8&&(endpoint.includes(key)||model.includes(key))))){
      setError('Enter the API key only in the masked field.')
      return
    }
    if(!key&&provider.key_required&&!(test&&canTestSaved&&endpoint===base(saved.endpoint))){
      setError('Enter your API key to '+(test?'test this connection.':'save these settings.'))
      keyField.current!.focus()
      return
    }
    if(!Number.isInteger(maxImages)||maxImages<1||maxImages>250){
      advanced.current!.open=true
      setError('Enter a whole number from 1 to 250 for the image limit.')
      limitField.current!.focus()
      return
    }
    return {provider:provider.id,endpoint,model,max_images:maxImages,api_key:key}
  }

  async function update(action:Action){
    if(pending)return
    resetFeedback()
    const test=action==='test',clear=action==='clear'
    const fields=clear?undefined:readFields(test)
    if(!clear&&!fields)return
    // The secret stays in the masked input between testing and saving. It never enters React state.
    const controller=new AbortController()
    request.current=controller
    const timer=window.setTimeout(()=>controller.abort(),test?90000:15000)
    setPending(action)
    try{
      const response=await fetch(test?'/api/credentials/test':'/api/credentials',{
        method:clear?'DELETE':'POST',body:JSON.stringify(fields),
        headers:clear?{}:{'Content-Type':'application/json'},
        cache:'no-store',mode:'same-origin',redirect:'error',signal:controller.signal
      })
      const data=await response.json().catch(()=>null)
      if(!response.ok){
        setError(requestError(response.status,data?.detail,fields?.api_key||''))
        return
      }
      if(test){
        if(data?.ok!==true)throw new Error()
        setTested(true)
        return
      }
      if(data?.configured!==!clear||typeof data.endpoint!=='string'||typeof data.model!=='string'||
          !providers.some(p=>p.id===data.provider)||!Number.isInteger(data.max_images))throw new Error()
      keyField.current!.value=''
      const {configured,provider,endpoint,model,max_images}=data
      onChange({configured,provider,endpoint,model,max_images})
      close()
    }catch{
      setError(test?'Could not complete the test. Check the server and try again.':'Could not confirm the update. Check the local server and refresh the page.')
    }finally{
      clearTimeout(timer)
      request.current=undefined
      setPending(undefined)
    }
  }

  return <Dialog title="API settings" close={closeDialog}>
    <form className="apiForm" method="dialog" autoComplete="off" noValidate onInput={resetFeedback}
      onSubmit={e=>{e.preventDefault();update('save')}}>
      {saved.configured&&<div className="between apiStatus">
        <span className="row"><Check/>Configured for this session</span>
        <button type="button" className="small" disabled={!!pending} onClick={()=>update('clear')}>
          {pending==='clear'&&<LoaderCircle className="spin"/>}Clear
        </button>
      </div>}
      <div className="providerFields">
        <label className="stack">Provider
          <select id="apiProvider" ref={providerField} value={provider.id} disabled={!!pending} onChange={e=>selectProvider(e.target.value)}>
            {providers.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
        </label>
        <label className="stack">Model ID
          <input id="apiModel" ref={modelField} autoComplete="off" autoCapitalize="none" spellCheck={false}
            defaultValue={saved.model||provider.model} placeholder="Vision model ID" required disabled={!!pending}/>
        </label>
      </div>
      <label className="stack">Base URL
        <input id="apiEndpoint" ref={endpointField} type="url" autoComplete="off" autoCapitalize="none" spellCheck={false}
          defaultValue={saved.endpoint||provider.endpoint} placeholder="https://…" required disabled={!!pending}
          onChange={e=>{
            keyField.current!.value=''
            setEndpointChanged(base(e.target.value)!==base(saved.endpoint))
          }}/>
      </label>
      <div className="stack">
        <label htmlFor="apiKey">API key{!provider.key_required&&' (optional)'}</label>
        <input id="apiKey" ref={keyField} type="password" autoComplete="off" autoCapitalize="none" spellCheck={false}
          aria-describedby="apiPrivacy apiHint" placeholder={canTestSaved?'Leave blank to test the saved connection':'Paste your API key'}
          disabled={!!pending}/>
        <small id="apiHint">{canTestSaved?(provider.key_required?'Re-enter the key to save changes.':
          'Re-enter your key to keep it when saving. A blank key saves without authentication.'):
          'Use a trusted URL. Changing it clears this field.'}</small>
      </div>
      <details ref={advanced} className="apiAdvanced">
        <summary>Advanced settings</summary>
        <label className="between">Max images per request
          <input id="apiLimit" type="number" min={1} max={250} step={1} ref={limitField} className="apiLimit"
            defaultValue={saved.max_images||250} disabled={!!pending} aria-describedby="apiLimitHint"/>
        </label>
        <small id="apiLimitHint">Use 1–250. Lower limits can reduce the number of sampled frames.</small>
      </details>
      <div className="apiPrivacy" id="apiPrivacy">
        <LockKeyhole/><span>All tabs share settings in memory until you clear them or stop the server. Testing sends generated color samples to check vision and JSON. Your videos stay local during the test.</span>
      </div>
      {error&&<div role="alert" className="error">{error}</div>}
      {tested&&<div role="status" className="testPassed row"><Check/>Vision and JSON checks passed.</div>}
      <div className="row apiActions">
        <button type="button" disabled={!!pending} onClick={()=>update('test')}>
          {pending==='test'?<LoaderCircle className="spin"/>:<PlugZap/>}{pending==='test'?'Testing…':'Test connection'}
        </button>
        <button type="button" disabled={!!pending&&pending!=='test'} onClick={closeDialog}>{saved.configured||pending?'Cancel':'Not now'}</button>
        <button className="primary" disabled={!!pending} type="submit">
          {pending==='save'&&<LoaderCircle className="spin"/>}Save
        </button>
      </div>
    </form>
  </Dialog>
}
