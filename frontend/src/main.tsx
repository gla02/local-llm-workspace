import React, {useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import 'katex/dist/katex.min.css'
import {api, stream, ApiError, type Conversation, type Detail, type Message, type Provider, type ProviderKind, type ReasoningOptions, type ChatImage, type Document, type Source, type EmbeddingConfig, type LoadedModel, type ToolEvent, type ToolDefinition, type OllamaContext, uploadImage, uploadDocument} from './api'
import './style.css'


// Match the backend's conservative loopback classification; a local URL can
// still forward requests elsewhere, so this is not a network-isolation promise.
function isLocalEndpoint(value:string):boolean{
 try{
  const url=new URL(value)
  return /^https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?(?:[/?#]|$)/i.test(value)&&!url.username&&!url.password
 }catch{return false}
}
function BlockedMarkdownImage({alt}:{alt?:string}){
 return <span className="blocked-markdown-image" title="Markdown images are not loaded automatically">[Image omitted{alt?`: ${alt}`:''}]</span>
}

type CitationNode = {type:string;value?:string;url?:string;children?:CitationNode[]}
function remarkVerifiedCitations(sources:Source[], messageKey:string){
 const valid = new Set(sources.map(s=>s.reference))
 return () => (tree:CitationNode) => {
  const visit = (node:CitationNode):void => {
   if(!node.children || node.type==='link' || node.type==='linkReference')return
   const next:CitationNode[] = []
   for(const child of node.children){
    if(child.type!=='text'||typeof child.value!=='string'){visit(child);next.push(child);continue}
    const text = child.value
    const pattern = /\[(S\d+)\]/g
    let start=0, hit:RegExpExecArray|null
    while((hit=pattern.exec(text))!==null){
     if(!valid.has(hit[1]))continue
     if(hit.index>start)next.push({type:'text',value:text.slice(start,hit.index)})
     next.push({type:'link',url:`#citation-${messageKey}-${hit[1]}`,children:[{type:'text',value:hit[0]}]})
     start=pattern.lastIndex
    }
    if(start===0){next.push(child)}else if(start<text.length){next.push({type:'text',value:text.slice(start)})}
   }
   node.children=next
  }
  visit(tree)
 }
}
function CitedAnswer({text,sources,messageKey}:{text:string;sources:Source[];messageKey:string}){
 return <ReactMarkdown remarkPlugins={[remarkGfm,remarkMath,remarkVerifiedCitations(sources,messageKey)]} rehypePlugins={[rehypeKatex]} components={{
  img:BlockedMarkdownImage,
  a:({href,children,...other}) => <a {...other} href={href} className={href?.startsWith('#citation-')?'citation-link':undefined} onClick={event=>{
   if(!href?.startsWith('#citation-'))return
   event.preventDefault()
   const item=document.getElementById(href.slice(1))
   const details=item?.closest('details.sources') as HTMLDetailsElement|null
   if(details)details.open=true
   requestAnimationFrame(()=>{item?.scrollIntoView({behavior:'smooth',block:'center'});item?.classList.add('source-highlight')})
   window.setTimeout(()=>item?.classList.remove('source-highlight'),1900)
  }}>{children}</a>
 }}>{text}</ReactMarkdown>
}
function HeaderContextUsage({message,windowTokens,busy}:{message:Message|undefined;windowTokens:number|null;busy:boolean}){
 const rounds=message?.token_usage??[]
 const last=rounds.at(-1)
 const input=last?.input_tokens??null
 const ratio=input!==null&&windowTokens!==null&&windowTokens>0?Math.min(input/windowTokens*100,100):null
 const inputLabel=input===null?'Not measured':`${input.toLocaleString()} tokens`
 const windowLabel=windowTokens!==null?` / ${windowTokens.toLocaleString()}`:''
 return <details className="header-context" title="Latest model request, not a prediction of the next request">
  <summary><span>Context · {inputLabel}{windowLabel}{busy?' · generating':''}</span>{ratio!==null&&<span className="header-meter" aria-hidden="true"><span style={{width:`${ratio}%`}}/></span>}</summary>
  <div className="header-context-popover">
   <strong>Most recent model request</strong>
   {last?<>
    <div>{input?.toLocaleString()} input tokens · {last.origin==='provider'?'provider-reported':'estimated'}</div>
    {last.output_tokens!==null&&<div>{last.output_tokens.toLocaleString()} generated output tokens</div>}
    {windowTokens!==null?<><div>Loaded context window: {windowTokens.toLocaleString()} tokens (local runtime)</div>
     {ratio!==null&&<div className="context-track" role="progressbar" aria-valuenow={Math.round(ratio)} aria-valuemin={0} aria-valuemax={100} aria-label="Last prompt input as a percentage of the loaded context window"><span style={{width:`${ratio}%`}}/></div>}
    </>:<div>Loaded context-window size unknown; this is not a percentage of capacity.</div>}
    {rounds.length>1&&<div>{rounds.length} separate model requests used for this turn; this shows the last request, not their sum.</div>}
    <div>{message?.request_context_budget!==null&&message?.request_context_budget!==undefined?`Application budget: ${message.request_context_budget.toLocaleString()} tokens, including reserved output.`:'No application-side context budget configured.'}</div>
    {message?.request_context_budget!==null&&message?.request_context_budget!==undefined&&<div>{(message?.omitted_messages??0)} older messages omitted by the application budget{(message?.omitted_sources??0)>0?`; ${message?.omitted_sources} retrieved passages omitted`:''}.</div>}
    <small>Input-token counts describe the previous request, not the next one. The loaded window also needs room for the response.</small>
   </>:<small>No model token-usage data yet.</small>}
  </div>
 </details>
}

function parseToolArgs(raw:string):Record<string,unknown>{try{const value=JSON.parse(raw);return value&&typeof value==='object'&&!Array.isArray(value)?value:{}}catch{return {raw}}}
function App() {
 const [providers,setProviders]=useState<Provider[]>([])
 const [availableTools,setAvailableTools]=useState<ToolDefinition[]>([])
 const [repositoryDraft,setRepositoryDraft]=useState('')
 const [repositoryBusy,setRepositoryBusy]=useState(false)
 const [liveToolEvents,setLiveToolEvents]=useState<ToolEvent[]>([])
 const [conversations,setConversations]=useState<Conversation[]>([])
 const [active,setActive]=useState<Conversation|null>(null)
 const [messages,setMessages]=useState<Message[]>([])
 const [models,setModels]=useState<string[]>([])
 const [discovering,setDiscovering]=useState(false)
 const [discoveryError,setDiscoveryError]=useState('')
 const discoverySequence=useRef(0)
 const [savedWindow,setSavedWindow]=useState<number|null>(null)
 const [localModels,setLocalModels]=useState<LoadedModel[]|null>(null)
 const [localWindow,setLocalWindow]=useState('')
 const [loadedContextWindow,setLoadedContextWindow]=useState<number|null>(null)
 const [localModelBusy,setLocalModelBusy]=useState(false)
 const [localModelStatus,setLocalModelStatus]=useState('')
 const [text,setText]=useState('')
 const [busy,setBusy]=useState(false)
 const [regeneratingId,setRegeneratingId]=useState<number|null>(null)
 const [partial,setPartial]=useState('')
 const [liveReasoning,setLiveReasoning]=useState('')
 const [sendingUser,setSendingUser]=useState<string|null>(null)
 const [documents,setDocuments]=useState<Document[]>([])
 const [docMode,setDocMode]=useState<'direct'|'searchable'>('direct')
 const [documentsOpen,setDocumentsOpen]=useState(false)
 const [documentsBusy,setDocumentsBusy]=useState(false)
 const [embeddingConfig,setEmbeddingConfig]=useState<EmbeddingConfig>({base_url:'http://127.0.0.1:1234/v1',model:'',api_key_env:null})
 const [indexStatus,setIndexStatus]=useState('')
 const [activeSources,setActiveSources]=useState<Source[]>([])
 const documentInput=useRef<HTMLInputElement>(null)
 const [pendingImages,setPendingImages]=useState<ChatImage[]>([])
 const [sendingImages,setSendingImages]=useState<ChatImage[]>([])
 const [uploading,setUploading]=useState(false)
 const [draggingImages,setDraggingImages]=useState(false)
 const dragDepth=useRef(0)
 const fileInput=useRef<HTMLInputElement>(null)
 const [error,setError]=useState('')
 const [generationNotice,setGenerationNotice]=useState('')
 const generationNoticeKey=useRef<string|null>(null)
 const dismissedNotices=useRef(new Set<string>())
 function showGenerationNotice(data:Record<string,unknown>){
  const message=String(data.message??'Provider settings were adjusted for this turn.')
  // Only suppress repeated reasoning compatibility notices, not context failures.
  const key=data.code==='reasoning_provider_fallback'?'llm-chat:dismissed-notice:'+message:null
  if(key){
   if(dismissedNotices.current.has(key))return
   try{if(sessionStorage.getItem(key)==='1')return}catch{/* storage unavailable */}
  }
  generationNoticeKey.current=key
  setGenerationNotice(message)
 }
 function dismissGenerationNotice(){
  const key=generationNoticeKey.current
  if(key){dismissedNotices.current.add(key);try{sessionStorage.setItem(key,'1')}catch{/* in-memory fallback */}}
  generationNoticeKey.current=null
  setGenerationNotice('')
 }
 const [settings,setSettings]=useState(false)
 const [providerEditor,setProviderEditor]=useState(false)
 const [editingProvider,setEditingProvider]=useState<number|null>(null)
 const [providerError,setProviderError]=useState('')
 const [providerSaving,setProviderSaving]=useState(false)
 const [conversationMenu,setConversationMenu]=useState<number|null>(null)
 const [newProvider,setNewProvider]=useState<{name:string;base_url:string;api_key_env:string;kind:ProviderKind}>({name:'',base_url:'',api_key_env:'',kind:'generic'})
 const [ollamaReasoning,setOllamaReasoning]=useState<ReasoningOptions|null>(null)
 const [reasoningInfo,setReasoningInfo]=useState('')
 const [editing,setEditing]=useState<number|null>(null)
 const [editText,setEditText]=useState('')
 const [editImages,setEditImages]=useState<ChatImage[]>([])
 const [editUploading,setEditUploading]=useState(false)
 const editInput=useRef<HTMLInputElement>(null)
 const editNewUploads=useRef<ChatImage[]>([])
 const [ollamaContext,setOllamaContext]=useState<OllamaContext|null>(null)
 const [ollamaWindow,setOllamaWindow]=useState('')
 const [ollamaContextStatus,setOllamaContextStatus]=useState('')
 const controller=useRef<AbortController|null>(null)
 const endRef=useRef<HTMLDivElement>(null)
 const activeRef=useRef<number|null>(null)
 const settingsWrites=useRef<Promise<void>>(Promise.resolve())
 useEffect(()=>{activeRef.current=active?.id??null},[active])
 useEffect(()=>{setRepositoryDraft(active?.repository_root??'')},[active?.id,active?.repository_root])
 useEffect(()=>{void refresh().catch(e=>setError(String(e)));void api<ToolDefinition[]>('/tools').then(setAvailableTools).catch(()=>{});void api<EmbeddingConfig>('/embeddings/config').then(setEmbeddingConfig).catch(()=>{})},[])
 useEffect(()=>{endRef.current?.scrollIntoView({behavior:'smooth'})},[messages,partial])
 useEffect(()=>{setLocalModels(null);setLocalWindow('');setLocalModelStatus('');setOllamaReasoning(null);setReasoningInfo('')},[active?.provider_id,active?.model])
 async function refreshModels(providerId:number|null|undefined){
  const seq=++discoverySequence.current
  setModels([]);setDiscoveryError('');setDiscovering(!!providerId)
  if(!providerId)return
  try{const result=await api<{models:string[]}>(`/providers/${providerId}/models`);if(seq===discoverySequence.current)setModels(result.models)}
  catch(e){if(seq===discoverySequence.current)setDiscoveryError(String(e))}
  finally{if(seq===discoverySequence.current)setDiscovering(false)}
 }
 useEffect(()=>{void refreshModels(active?.provider_id);return()=>{discoverySequence.current++}},[active?.provider_id,providers])
 useEffect(()=>{
  let cancelled=false
  setSavedWindow(null);setOllamaContext(null);setOllamaWindow('');setOllamaContextStatus('')
  if(active?.provider_id&&active.model)void api<{context_length:number|null}>(`/providers/${active.provider_id}/window-preference?model=${encodeURIComponent(active.model)}`).then(r=>{if(!cancelled)setSavedWindow(r.context_length)}).catch(()=>{})
  return()=>{cancelled=true}
 },[active?.provider_id,active?.model,providers])
 async function clearSavedWindow(){
  if(!active?.provider_id)return
  setLocalModelBusy(true)
  try{await api(`/providers/${active.provider_id}/window-preference?model=${encodeURIComponent(active.model)}`,'DELETE');setSavedWindow(null);setLocalModelStatus('Saved preference cleared. Current allocation unchanged.');setOllamaContextStatus('Saved preference cleared. Current allocation unchanged.')}
  catch(e){setError(String(e))}finally{setLocalModelBusy(false)}
 }
 // Read LM Studio's loaded context opportunistically. Failure only means we
 // cannot show a reliable denominator; chat and the header remain usable.
 useEffect(()=>{
  let cancelled=false
  setLoadedContextWindow(null)
  const provider=providers.find(p=>p.id===active?.provider_id)
  const model=active?.model
  if(!['lm_studio','ollama'].includes(provider?.kind??'')||!active?.provider_id||!model)return
  if(provider?.kind==='ollama'){
   void api<OllamaContext>(`/providers/${active.provider_id}/ollama/context?model=${encodeURIComponent(model)}`).then(data=>{if(!cancelled)setLoadedContextWindow(data.context_length)}).catch(()=>{if(!cancelled)setLoadedContextWindow(null)})
  }else{
   void api<{models:LoadedModel[]}>(`/providers/${active.provider_id}/lm-studio/models`).then(data=>{
    if(cancelled)return
    const entry=data.models.find(m=>m.key===model||m.loaded_instances.some(i=>i.id===model))
    setLoadedContextWindow(entry?.loaded_instances[0]?.context_length??null)
   }).catch(()=>{if(!cancelled)setLoadedContextWindow(null)})
  }
  return ()=>{cancelled=true}
 },[active?.id,active?.provider_id,active?.model,providers,localModelBusy,messages.length])

 async function inspectLocalModel() {
  if(!active?.provider_id)return
  setLocalModelBusy(true);setLocalModelStatus('');setLocalModels(null)
  try {
   const result=await api<{models:LoadedModel[]}>(`/providers/${active.provider_id}/lm-studio/models`)
   setLocalModels(result.models)
   const entry=result.models.find(m=>m.key===active.model||m.loaded_instances.some(i=>i.id===active.model))
   setLocalWindow((savedWindow??entry?.loaded_instances[0]?.context_length)?.toString()??'')
  }catch(e){setLocalModelStatus(`Unavailable: ${String(e)}`)}finally{setLocalModelBusy(false)}
 }
 async function applyLocalWindow() {
  if(!active?.provider_id||!localModels)return
  const entry=localModels.find(m=>m.key===active.model||m.loaded_instances.some(i=>i.id===active.model))
  if(!entry){setLocalModelStatus('Selected chat model was not found in LM Studio.');return}
  const newLength=Number(localWindow)
  if(!Number.isInteger(newLength)||newLength<1024||(entry.max_context_length!==null&&newLength>entry.max_context_length)){
   setLocalModelStatus('Choose a valid context window within the reported model limit.');return
  }
  const instance=entry.loaded_instances[0]
  if(entry.loaded_instances.length>1){setLocalModelStatus('Multiple loaded instances: change their settings in LM Studio.');return}
  if(!window.confirm(`Reload ${entry.display_name} with ${newLength.toLocaleString()} tokens?\n\nThis unloads the current model instance, may temporarily interrupt other clients, and can increase RAM/VRAM use. A failed reload may leave the model unloaded.`))return
  setLocalModelBusy(true);setLocalModelStatus('Applying model context window…')
  try{
   const result=await api<{status:string;context_length:number}>(`/providers/${active.provider_id}/lm-studio/reload`,'POST',{model_key:entry.key,context_length:newLength,expected_instance:instance?.id??null,model:active.model})
   setSavedWindow(newLength);setLoadedContextWindow(result.context_length)
   setLocalModelStatus(`Saved preference. LM Studio reports ${result.context_length.toLocaleString()} tokens (${result.status}).`)
   const refreshed=await api<{models:LoadedModel[]}>(`/providers/${active.provider_id}/lm-studio/models`)
   setLocalModels(refreshed.models)
  }catch(e){setLocalModelStatus(`Reload failed: ${String(e)}. Check LM Studio's loaded models.`)}finally{setLocalModelBusy(false)}
 }
 async function inspectOllamaContext(){
  if(!active?.provider_id||!active.model)return
  setLocalModelBusy(true);setOllamaContextStatus('Inspecting Ollama loaded context…')
  try{
   const data=await api<OllamaContext>(`/providers/${active.provider_id}/ollama/context?model=${encodeURIComponent(active.model)}`)
   setOllamaContext(data);setOllamaWindow((savedWindow??data.context_length)?.toString()??'')
   setOllamaContextStatus(data.loaded?'Loaded allocation reported by Ollama.':'Model is not currently loaded.')
  }catch(e){setOllamaContextStatus(String(e))}finally{setLocalModelBusy(false)}
 }
 async function applyOllamaContext(){
  if(!active?.provider_id||!active.model)return
  const length=Number(ollamaWindow)
  if(!Number.isInteger(length)||length<1024||(ollamaContext?.max_context_length!==null&&ollamaContext?.max_context_length!==undefined&&length>ollamaContext.max_context_length)){
   setOllamaContextStatus('Choose a valid context length.');return
  }
  if(!confirm(`Preload ${active.model} in Ollama with ${length.toLocaleString()} context tokens? This may reallocate RAM/VRAM. Future app requests will use this saved window until you clear it.`))return
  setLocalModelBusy(true)
  try{
   const data=await api<OllamaContext>(`/providers/${active.provider_id}/ollama/context`,'POST',{model:active.model,context_length:length})
   setOllamaContext(data);setLoadedContextWindow(data.context_length);setSavedWindow(length)
   setOllamaContextStatus(`Verified loaded context: ${data.context_length?.toLocaleString()??'unknown'} tokens. Preference saved for future requests.`)
  }catch(e){setOllamaContextStatus(String(e))}finally{setLocalModelBusy(false)}
 }
 async function refresh() {const [ps,cs]=await Promise.all([api<Provider[]>('/providers'),api<Conversation[]>('/conversations')]);setProviders(ps);setConversations(cs)}
 async function open(id:number) {if(busy||uploading)return;setSettings(false);setDocumentsOpen(false);const d=await api<Detail>(`/conversations/${id}`);setActive(d.conversation);setMessages(d.messages);setDocuments(d.documents??[]);setError('');setGenerationNotice('');setPartial('');setLiveReasoning('');setPendingImages([]);setActiveSources([]);setLiveToolEvents([])}
 async function create() {setSettings(false);setDocumentsOpen(false);try{const c=await api<Conversation>('/conversations','POST',{});await refresh();await open(c.id)}catch(e){setError(String(e))}}
 async function update(patch:Partial<Conversation>) {
  if(!active)return
  const target=active.id
  let remoteAcknowledged=false
  if(patch.provider_id!=null&&patch.provider_id!==active.provider_id){
   const provider=providers.find(p=>p.id===patch.provider_id)
   if(provider&&!isLocalEndpoint(provider.base_url)){
    if(!confirm(`Switch to remote endpoint ${provider.base_url}? Future requests may send conversation history, images, attached documents and repository excerpts outside this computer.`))return
    remoteAcknowledged=true
   }
  }
  // Serialize quick blur/select updates from this tab. The backend still
  // rejects conflicting operations initiated by another tab or API client.
  const write=settingsWrites.current.then(async()=>{
   try{
    const c=await api<Conversation>(`/conversations/${target}`,'PATCH',{...patch,remote_acknowledged:remoteAcknowledged})
    setActive(current=>current?.id===c.id?c:current);setConversations(old=>old.map(x=>x.id===c.id?c:x))
   }catch(e){
    setError(String(e))
    // Reconcile optimistic input fields after a conflicting write.
    try{const d=await api<Detail>(`/conversations/${target}`);setActive(current=>current?.id===target?d.conversation:current)}catch{/* keep original error */}
   }
  })
  settingsWrites.current=write
  await write
 }
 async function remove(id=active?.id) {if(!id||busy||uploading||editUploading||!confirm('Delete this conversation?'))return;setConversationMenu(null);try{await api(`/conversations/${id}`,'DELETE');if(active?.id===id){setSettings(false);setDocumentsOpen(false);setActive(null);setMessages([]);setDocuments([])}await refresh()}catch(e){setError(String(e))}}
 async function conversationAction(id:number,panel:'settings'|'context') {
  if(busy||uploading||editUploading)return;setConversationMenu(null)
  try{if(active?.id!==id)await open(id);setError('');setSettings(panel==='settings');setDocumentsOpen(panel==='context')}catch(e){setError(String(e))}
 }
 function selectConnection(id:number|null){setEditingProvider(id);setProviderError('');const p=providers.find(x=>x.id===id);setNewProvider(p?{name:p.name,base_url:p.base_url,api_key_env:p.api_key_env??'',kind:p.kind}:{name:'',base_url:'',api_key_env:'',kind:'generic'})}
 async function saveProvider() {
  const previous=providers.find(p=>p.id===editingProvider)
  let remoteAcknowledged=false
  if(!isLocalEndpoint(newProvider.base_url)&&previous?.base_url!==newProvider.base_url){
   if(!confirm(`Use remote endpoint ${newProvider.base_url}? Requests to this connection, including future requests from any linked conversations, may send private history, images, documents and repository excerpts outside this computer.`))return
   remoteAcknowledged=true
  }
  setProviderSaving(true);setProviderError('')
  try{await api(editingProvider===null?'/providers':`/providers/${editingProvider}`,editingProvider===null?'POST':'PATCH',{...newProvider,api_key_env:newProvider.api_key_env||null,...(editingProvider===null?{}:{remote_acknowledged:remoteAcknowledged})});await refresh();setLocalModels(null);setOllamaReasoning(null);setReasoningInfo('');setProviderEditor(false)}catch(e){setProviderError(String(e))}finally{setProviderSaving(false)}
 }
 async function deleteProvider(){if(editingProvider===null||!confirm('Delete this connection?'))return;setProviderSaving(true);setProviderError('');try{await api(`/providers/${editingProvider}`,'DELETE');await refresh();selectConnection(null)}catch(e){setProviderError(String(e))}finally{setProviderSaving(false)}}
 async function inspectOllamaReasoning(){
  if(!active?.provider_id||!active.model.trim())return
  setReasoningInfo('Checking Ollama model capabilities…')
  try{
   const result=await api<ReasoningOptions>(`/providers/${active.provider_id}/reasoning-options?model=${encodeURIComponent(active.model)}`)
   setOllamaReasoning(result)
   setReasoningInfo(result.reported ? `Ollama reports: ${result.options.join(', ')||'no configurable reasoning modes'}.` : 'Ollama did not report configurable reasoning modes.')
  }catch(e){setOllamaReasoning(null);setReasoningInfo(`Could not inspect model: ${String(e)}`)}
 }
 async function addDocument(file:File) {
  if(!active||documentsBusy||busy)return
  setDocumentsBusy(true);setError('')
  try{const doc=await uploadDocument(active.id,file,docMode);setDocuments(old=>[...old,doc])}
  catch(e){setError(String(e))}
  finally{setDocumentsBusy(false);if(documentInput.current)documentInput.current.value=''}
 }
 async function updateDocumentMode(doc:Document,mode:'direct'|'searchable'){
  if(!active||busy||documentsBusy)return
  setDocumentsBusy(true);setError('')
  try{const next=await api<Document>(`/conversations/${active.id}/documents/${doc.id}`,'PATCH',{mode});setDocuments(old=>old.map(x=>x.id===doc.id?next:x))}
  catch(e){setError(String(e))}finally{setDocumentsBusy(false)}
 }
 async function deleteDocument(doc:Document){
  if(!active||busy||documentsBusy)return
  setDocumentsBusy(true);setError('')
  try{await api(`/conversations/${active.id}/documents/${doc.id}`,'DELETE');setDocuments(old=>old.filter(x=>x.id!==doc.id))}
  catch(e){setError(String(e))}finally{setDocumentsBusy(false)}
 }
 async function saveEmbeddingConfig(){
  const remote=!isLocalEndpoint(embeddingConfig.base_url)
  if(remote&&!confirm(`Use remote embedding endpoint ${embeddingConfig.base_url}? Indexing and retrieval may send document passages and search queries outside this computer.`))return
  setDocumentsBusy(true);setError('');setIndexStatus('')
  try{const c=await api<EmbeddingConfig>('/embeddings/config','PUT',{...embeddingConfig,remote_acknowledged:remote});setEmbeddingConfig(c);setIndexStatus('Embedding settings saved. Reindex documents if the model or endpoint changed.')}
  catch(e){setError(String(e))}finally{setDocumentsBusy(false)}
 }
 async function indexDocuments(){
  if(!active||documentsBusy||busy)return
  setDocumentsBusy(true);setError('');setIndexStatus('Indexing searchable documents…')
  try{
   const result=await api<{documents:number;chunks:number;embedding_model:string}>(`/conversations/${active.id}/documents/index`,'POST',{})
   const d=await api<Detail>(`/conversations/${active.id}`)
   setDocuments(d.documents);setIndexStatus(`Indexed ${result.chunks} chunks from ${result.documents} documents using ${result.embedding_model}.`)
  }catch(e){setIndexStatus('');setError(String(e))}finally{setDocumentsBusy(false)}
 }
 async function addImages(files:File[]) {
  if(!active||!files.length||busy||uploading)return
  if(files.some(file=>!['image/png','image/jpeg','image/webp'].includes(file.type))){
   setError('Only PNG, JPEG and WebP images are supported.');return
  }
  if(files.some(file=>file.size>8*1024*1024)){
   setError('Each image must be under 8 MiB.');return
  }
  if(pendingImages.length+files.length>4){setError('Up to 4 images per message.');return}
  setUploading(true);setError('')
  try{
   for(const file of files){
    const added=await uploadImage(active.id,file)
    setPendingImages(old=>[...old,added])
   }
  }catch(e){setError(String(e))}
  finally{setUploading(false);if(fileInput.current)fileInput.current.value=''}
 }
 // All three input methods reuse addImages(), including the existing backend validation.
 function handleDrop(event:React.DragEvent<HTMLDivElement>) {
  if(!event.dataTransfer.types.includes('Files'))return
  event.preventDefault()
  dragDepth.current=0;setDraggingImages(false)
  void addImages(Array.from(event.dataTransfer.files))
 }
 function handleDragEnter(event:React.DragEvent<HTMLDivElement>) {
  if(!event.dataTransfer.types.includes('Files'))return
  event.preventDefault()
  dragDepth.current+=1
  setDraggingImages(true)
 }
 function handleDragOver(event:React.DragEvent<HTMLDivElement>) {
  if(!event.dataTransfer.types.includes('Files'))return
  event.preventDefault() // Prevent browser navigation when files are dropped.
  event.dataTransfer.dropEffect=(busy||uploading||pending||!active)?'none':'copy'
 }
 function handleDragLeave(event:React.DragEvent<HTMLDivElement>) {
  if(!event.dataTransfer.types.includes('Files'))return
  dragDepth.current=Math.max(0,dragDepth.current-1)
  if(dragDepth.current===0)setDraggingImages(false)
 }
 function handlePaste(event:React.ClipboardEvent<HTMLTextAreaElement>) {
  const files=Array.from(event.clipboardData.items)
   .filter(item=>item.kind==='file'&&item.type.startsWith('image/'))
   .map(item=>item.getAsFile())
   .filter((file):file is File=>file!==null)
  if(!files.length)return // Native text paste remains unchanged.
  // Preserve text if the clipboard contains both a textual and image representation.
  if(!event.clipboardData.getData('text/plain'))event.preventDefault()
  void addImages(files)
 }
 async function removePendingImage(imageId:number) {
  if(!active||busy||uploading)return
  try{await api(`/conversations/${active.id}/images/${imageId}`,'DELETE');setPendingImages(old=>old.filter(x=>x.id!==imageId))}
  catch(e){setError(String(e))}
 }
 async function generate(action:'send'|'regenerate'|'retry') {
  if(!active || busy || !active.model.trim()) {setError('Select a model in settings first.');return}
  if(action==='send'&&!text.trim()&&!pendingImages.length)return
  const content=text.trim()
  const target=active.id
  const signal=new AbortController();controller.current=signal
  if(action==='regenerate')setRegeneratingId(messages[messages.length-1]?.id??null)
  setBusy(true);setPartial('');setLiveReasoning('');setActiveSources([]);setLiveToolEvents([]);setError('');setGenerationNotice('')
  if(action==='send') {setText('');setSendingUser(content);setSendingImages(pendingImages);setPendingImages([])}
  try {
   await settingsWrites.current
   await stream(`/conversations/${target}/${action}`,action==='send'?{content,image_ids:pendingImages.map(im=>im.id)}:{},(kind,data)=>{
     if(kind==='delta')setPartial(p=>p+String(data.text??''))
     if(kind==='reasoning_delta')setLiveReasoning(p=>p+String(data.text??''))
     if(kind==='sources')setActiveSources((data.sources??[]) as Source[])
     if(kind==='tool_started')setLiveToolEvents(old=>[...old,{name:String(data.name??'unknown'),arguments:parseToolArgs(String(data.arguments??'{}')),result:{ok:false},status:'complete'}])
     if(kind==='tool_completed')setLiveToolEvents(old=>{const index=old.findIndex(e=>e.name===String(data.name)&&!('data' in e.result)&&!('error' in e.result));if(index<0)return old;return old.map((e,i)=>i===index?{...e,result:data.result as ToolEvent['result'],status:data.status as ToolEvent['status']}:e)})
     if(kind==='notice')showGenerationNotice(data)
     if(kind==='failed')setError(String(data.error??'Provider error'))
   },signal.signal)
  }catch(e){
   if((e as Error).name==='AbortError')setError('Generation cancelled.');else setError(String(e))
   // These HTTP rejections occur before a new user message is committed.
   // Keep the draft and pending uploads when another tab owns the conversation.
   if(action==='send'&&e instanceof ApiError&&[403,409].includes(e.status)&&activeRef.current===target){
    setText(current=>current?`${text}\n${current}`:text);setPendingImages(pendingImages)
   }
  }
  finally{
   if(activeRef.current===target) {
    try{const d=await api<Detail>(`/conversations/${target}`);setMessages(d.messages);setActive(d.conversation)}catch(e){setError(String(e))}
   }
   // Keep the replacement in position until the persisted outcome is known.
   setBusy(false);setRegeneratingId(null);controller.current=null;setPartial('');setLiveReasoning('');setLiveToolEvents([]);setSendingUser(null);setSendingImages([])
  }
 }
 function startEdit(m:Message){editNewUploads.current=[];setEditing(m.id);setEditText(m.content);setEditImages(m.images??[]);setError('')}
 async function uploadEditImages(files:File[]){
  if(!active||!files.length||editUploading)return
  if(files.some(f=>!['image/png','image/jpeg','image/webp'].includes(f.type)||f.size>8*1024*1024)){
   setError('Only PNG/JPEG/WebP images up to 8 MiB are allowed.');return
  }
  if(editImages.length+files.length>4){setError('Up to four images per message.');return}
  setEditUploading(true)
  try{for(const file of files){const result=await uploadImage(active.id,file);editNewUploads.current.push(result);setEditImages(p=>[...p,result])}}
  catch(e){setError(String(e))}finally{setEditUploading(false);if(editInput.current)editInput.current.value=''}
 }
 function editPaste(event:React.ClipboardEvent<HTMLTextAreaElement>){
  const files=Array.from(event.clipboardData.items).filter(i=>i.kind==='file'&&i.type.startsWith('image/')).map(i=>i.getAsFile()).filter((f):f is File=>f!==null)
  if(files.length){if(!event.clipboardData.getData('text/plain'))event.preventDefault();void uploadEditImages(files)}
 }
 function editDrop(event:React.DragEvent<HTMLDivElement>){event.preventDefault();void uploadEditImages(Array.from(event.dataTransfer.files))}
 async function cancelEdit(){
  if(active){for(const img of editNewUploads.current){try{await api(`/conversations/${active.id}/images/${img.id}`,'DELETE')}catch{}}}
  editNewUploads.current=[];setEditing(null);setEditImages([])
 }
 async function edit() {if(!active||editing===null||busy||editUploading||(!editText.trim()&&!editImages.length))return; if(messages.some(m=>m.id>editing)&&!confirm('Editing this message removes later messages. Continue?'))return;try{await api(`/conversations/${active.id}/messages/${editing}`,'PATCH',{content:editText,image_ids:editImages.map(i=>i.id)});for(const img of editNewUploads.current.filter(i=>!editImages.some(x=>x.id===i.id))){try{await api(`/conversations/${active.id}/images/${img.id}`,'DELETE')}catch{}}editNewUploads.current=[];const d=await api<Detail>(`/conversations/${active.id}`);setMessages(d.messages);setEditing(null);setEditImages([])}catch(e){setError(String(e))}}
 const selectedProvider=providers.find(p=>p.id===active?.provider_id)
 const remoteProvider=!!selectedProvider&&!isLocalEndpoint(selectedProvider.base_url)
 const pending=messages.length>0 && messages[messages.length-1].role==='user'
 const canRegenerate=messages.length>=2 && messages[messages.length-1].role==='assistant'
 return <div className="shell">
  <aside className="sidebar"><div className="brand"><img src="/logo.svg" alt="" width={26} height={26}/><span>Local LLM Workspace</span></div><button className="primary full" onClick={()=>void create()} disabled={busy}>+ New conversation</button>
  <div className="navtitle">Conversations</div><div className="conversationlist">{conversations.map(c=><div key={c.id} className={'conv-row '+(active?.id===c.id?'selected':'')}><button disabled={busy||uploading||editUploading} className="conv" onClick={()=>{setConversationMenu(null);void open(c.id)}}>{c.title||'Untitled'}</button><button className="conv-menu-toggle" aria-label={`Actions for ${c.title||'Untitled'}`} aria-expanded={conversationMenu===c.id} disabled={busy||uploading||editUploading} onClick={()=>setConversationMenu(v=>v===c.id?null:c.id)}>⋯</button>{conversationMenu===c.id&&<div className="conv-menu"><button onClick={()=>void conversationAction(c.id,'context')}>▤ Context</button><button onClick={()=>void conversationAction(c.id,'settings')}>⚙ Settings</button><button className="danger" onClick={()=>void remove(c.id)}>Delete</button></div>}</div>)}</div>
  <button className="ghost full" disabled={busy||uploading||editUploading} onClick={()=>{selectConnection(providers[0]?.id??null);setProviderEditor(true);setConversationMenu(null)}}>Manage connections</button>
  {providerEditor&&<div className="connection-backdrop" onClick={()=>{if(!providerSaving)setProviderEditor(false)}}><section className="connection-dialog" role="dialog" aria-modal="true" aria-label="Manage connections" onClick={e=>e.stopPropagation()} onKeyDown={e=>{if(e.key==='Escape'&&!providerSaving)setProviderEditor(false)}}><div className="connection-dialog-head"><h2>Manage connections</h2><button aria-label="Close connections" disabled={providerSaving} onClick={()=>setProviderEditor(false)}>×</button></div>{providerError&&<div className="panelerror" role="alert">{providerError}</div>}<label>Connection<select autoFocus disabled={providerSaving} value={editingProvider??''} onChange={e=>selectConnection(e.target.value===''?null:Number(e.target.value))}><option value="">+ New connection</option>{providers.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></label><label>Connection name<input disabled={providerSaving} value={newProvider.name} onChange={e=>setNewProvider({...newProvider,name:e.target.value})}/></label><label>Provider type<select disabled={providerSaving} value={newProvider.kind} onChange={e=>setNewProvider({...newProvider,kind:e.target.value as ProviderKind})}><option value="generic">Generic OpenAI-compatible</option><option value="lm_studio">LM Studio</option><option value="ollama">Ollama</option><option value="openai">OpenAI API</option></select></label><label>Base URL<input disabled={providerSaving} placeholder="https://provider.example/v1" value={newProvider.base_url} onChange={e=>setNewProvider({...newProvider,base_url:e.target.value})}/></label><label>API key environment variable (optional)<input disabled={providerSaving} placeholder="MY_API_KEY" value={newProvider.api_key_env} onChange={e=>setNewProvider({...newProvider,api_key_env:e.target.value})}/></label><div className="connection-dialog-actions">{editingProvider!==null&&<button className="danger" disabled={providerSaving} onClick={()=>void deleteProvider()}>Delete connection</button>}<span/><button disabled={providerSaving} onClick={()=>setProviderEditor(false)}>Cancel</button><button className="primary" disabled={providerSaving||!newProvider.name.trim()||!newProvider.base_url.trim()} onClick={()=>void saveProvider()}>{providerSaving?'Saving…':editingProvider===null?'Create connection':'Save changes'}</button></div></section></div>}
  <small className="hint">Local by default · Extensible by design</small>
  </aside>
  <main className="main"><header><div className="header-title"><strong>{active?.title||'Welcome'}</strong><div className="sub">{active ? `${providers.find(p=>p.id===active.provider_id)?.name||'No provider'} · ${active.model||'Choose a model'}${remoteProvider?' · Remote endpoint':''}`:'Start a conversation to begin'}</div></div>{active&&<><HeaderContextUsage message={[...messages].reverse().find(m=>m.role==='assistant'&&m.token_usage?.length>0)} windowTokens={loadedContextWindow} busy={busy}/><div className="headerbuttons"><button onClick={()=>{setError('');setDocumentsOpen(v=>!v);setSettings(false)}}>▤ Context {documents.length?`(${documents.length})`:''}</button><button onClick={()=>{setError('');setSettings(v=>!v);setDocumentsOpen(false)}} disabled={busy}>⚙ Settings</button><button className="danger" onClick={()=>void remove()} disabled={busy}>Delete</button></div></>}</header>
  {active&&settings&&<section className="settings">{error&&<div className="panelerror" role="alert">{error}<button className="tiny" onClick={()=>setError('')}>×</button></div>}<label>Conversation title<input value={active.title} onChange={e=>setActive({...active,title:e.target.value})} onBlur={()=>void update({title:active.title})}/></label><div className="provider-setting"><label>Provider<select value={active.provider_id??''} onChange={e=>void update({provider_id:Number(e.target.value),model:''})}>{providers.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></label>{remoteProvider&&<small className="privacy-notice" role="status">Remote inference endpoint. Future requests may send conversation history, attached images and documents, and repository excerpts outside this computer.</small>}</div><div className="model-setting"><label htmlFor="chat-model">Model</label><div className="model-picker-row"><div className="modelpicker"><input id="chat-model" placeholder="Select or enter a model identifier" value={active.model} onChange={e=>setActive({...active,model:e.target.value})} onBlur={()=>void update({model:active.model})}/>{models.length>0&&<select aria-label={`Select a discovered model (${models.length} found)`} title={`${models.length} models discovered — choose one from this field`} value="" onChange={e=>{if(e.target.value)void update({model:e.target.value})}}><option value="" disabled>▾ {models.length} found</option>{models.map(m=><option key={m} value={m}>{m}</option>)}</select>}</div><button type="button" className="model-refresh" title="Refresh model discovery" aria-label="Refresh model discovery" disabled={discovering||busy||!active.provider_id} onClick={()=>void refreshModels(active.provider_id)}>{discovering?'…':'↻'}</button></div><small role="status">{discovering?'Discovering models…':discoveryError?`Discovery unavailable: ${discoveryError}`:models.length>0?`${models.length} models discovered. Select from the dropdown or enter an ID manually.`:'No models discovered. Enter an ID manually or refresh.'}</small></div><label className="system-instructions">System instructions<textarea value={active.system_prompt} onChange={e=>setActive({...active,system_prompt:e.target.value})} onBlur={()=>void update({system_prompt:active.system_prompt})} rows={4}/></label><div className="settingrow"><label>Temperature <input type="number" min="0" max="2" step="0.1" placeholder="Provider default (unknown)" title="Empty: use model/server default; actual value varies by provider" value={active.temperature??''} onChange={e=>setActive({...active,temperature:e.target.value===''?null:Number(e.target.value)})} onBlur={()=>void update({temperature:active.temperature})}/></label><label>Max output tokens <input type="number" min="1" placeholder="Provider default (unknown)" title="Empty: use model/server default; actual value varies by provider" value={active.max_tokens??''} onChange={e=>setActive({...active,max_tokens:e.target.value===''?null:Number(e.target.value)})} onBlur={()=>void update({max_tokens:active.max_tokens})}/></label></div><div className="settingrow"><label>Maximum request budget (tokens, optional)<input type="number" min="1024" max="131072" step="1024" placeholder="No application limit" value={active.context_budget??''} onChange={e=>setActive({...active,context_budget:e.target.value===''?null:Number(e.target.value)})} onBlur={()=>void update({context_budget:active.context_budget})}/><small>Limits estimated input (including tool schemas and results) plus reserved output for each model request. Trims oldest turns; does not change the loaded context window.</small></label></div><small className="generation-defaults-hint">Leave generation settings blank to use model/server defaults. Actual defaults may not be available.</small>{providers.find(p=>p.id===active.provider_id)?.kind==='lm_studio'&&<div className="localmodelpanel"><strong>Loaded model context (LM Studio only)</strong><small>Applying a window saves it for this connection and model. The app restores it before generation if needed. Available only when the selected connection is a local LM Studio /v1 endpoint.</small><div><button type="button" disabled={busy||localModelBusy||!active.provider_id} onClick={()=>void inspectLocalModel()}>{localModelBusy?'Checking…':'Inspect loaded model'}</button></div>{localModels&&(()=>{const entry=localModels.find(m=>m.key===active.model||m.loaded_instances.some(i=>i.id===active.model));return entry?<><small>Model: {entry.display_name} · Loaded: {entry.loaded_instances.length?entry.loaded_instances.map(i=>i.context_length?.toLocaleString()??'unknown').join(', '):'not loaded'} · Reported max: {entry.max_context_length?.toLocaleString()??'unknown'} tokens</small><div className="localmodelactions"><label>Requested loaded window (tokens)<input type="number" min="1024" step="1024" max={entry.max_context_length??1048576} value={localWindow} placeholder="e.g. 32768" onChange={e=>setLocalWindow(e.target.value)}/></label><button type="button" disabled={busy||localModelBusy||!localWindow} onClick={()=>void applyLocalWindow()}>{entry.loaded_instances.length?'Apply & save window':'Load & save window'}</button></div></>:<small>The selected chat model was not found in the native model list.</small>})()}{savedWindow!==null&&<div className="window-preference"><small>Saved window: {savedWindow.toLocaleString()} tokens</small><button type="button" disabled={busy||localModelBusy} onClick={()=>void clearSavedWindow()}>Use server defaults</button></div>}{localModelStatus&&<small role="status">{localModelStatus}</small>}</div>}{providers.find(p=>p.id===active.provider_id)?.kind==='ollama'&&<div className="localmodelpanel"><strong>Loaded model context (Ollama)</strong><small>Inspect the actual allocation. Applying a window saves it for this connection and model; future chat requests use native Ollama num_ctx.</small>
<div><button disabled={busy||localModelBusy} onClick={()=>void inspectOllamaContext()}>{localModelBusy?'Checking…':'Inspect loaded Ollama model'}</button></div>
{ollamaContext&&<><small>{ollamaContext.loaded?`Loaded: ${ollamaContext.context_length?.toLocaleString()??'unknown'} tokens`:'Not loaded'} · Reported maximum: {ollamaContext.max_context_length?.toLocaleString()??'unknown'} tokens</small>
<div className="localmodelactions"><label>Preferred context window (tokens)<input type="number" min="1024" step="1024" value={ollamaWindow} onChange={e=>setOllamaWindow(e.target.value)}/></label><button disabled={busy||localModelBusy||!ollamaWindow} onClick={()=>void applyOllamaContext()}>Apply & save window</button></div></>}
{savedWindow!==null&&<div className="window-preference"><small>Saved window: {savedWindow.toLocaleString()} tokens</small><button type="button" disabled={busy||localModelBusy} onClick={()=>void clearSavedWindow()}>Use server defaults</button></div>}{ollamaContextStatus&&<small role="status">{ollamaContextStatus}</small>}</div>}<div className="reasoningsettings"><strong>Reasoning control</strong><small>Settings depend on the provider and model. LM Studio uses its native API without tools; Ollama supports reasoning with tools through compatible or native chat. Generic endpoints use provider defaults unless a protocol is selected.</small>
{providers.find(p=>p.id===active.provider_id)?.kind==='ollama'&&<div><button type="button" disabled={busy} onClick={()=>void inspectOllamaReasoning()}>Inspect Ollama reasoning modes</button>{reasoningInfo&&<small role="status">{reasoningInfo}</small>}</div>}
<label>Reasoning mode<select value={active.reasoning_mode??'default'} disabled={busy} onChange={e=>void update({reasoning_mode:e.target.value as Conversation['reasoning_mode']})}><option value="default">Provider default</option>{(()=>{
 const kind=providers.find(p=>p.id===active.provider_id)?.kind
 const lm=localModels?.find(m=>m.key===active.model||m.loaded_instances.some(i=>i.id===active.model))
 const opts=kind==='lm_studio'?lm?.reasoning?.allowed_options??[]:kind==='ollama'?ollamaReasoning?.options??[]:kind==='openai'?['off','low','medium','high','on']:[]
 const selected=active.reasoning_mode??'default'
 return [...new Set([...opts, ...(selected!=='default'?[selected]:[])])].map(value=><option key={value} value={value}>{value==='off'?'Off':value==='on'?'On':value[0].toUpperCase()+value.slice(1)}</option>)
})()}</select></label>
<small>{providers.find(p=>p.id===active.provider_id)?.kind==='lm_studio'?'Use “Inspect loaded model” above to discover supported reasoning modes.':providers.find(p=>p.id===active.provider_id)?.kind==='ollama'?'Inspect Ollama model capabilities to discover supported modes.': 'Unsupported modes are reported or fall back with a visible notice.'}</small></div>
{(active.enabled_tools??[]).length>0 && (active.reasoning_mode??'default')!=='default' && providers.find(p=>p.id===active.provider_id)?.kind==='lm_studio' && <div role="status" className="settings-compat-note">⚠ LM Studio tool-enabled turns use provider-default reasoning; your saved preference remains unchanged.</div>}
<div className="toolspanel"><strong>Enabled tools</strong><small>Only selected tools are available to the model. Developer-added Python tools run as trusted backend code, not inside a sandbox.</small><div className="tooloptions">{availableTools.filter(t=>!t.integration).map(t=><label key={t.name} className="tooloption"><input type="checkbox" disabled={busy} checked={(active.enabled_tools??[]).includes(t.name)} onChange={e=>void update({enabled_tools:e.target.checked?[...(active.enabled_tools??[]),t.name]:(active.enabled_tools??[]).filter(x=>x!==t.name)}).catch(e=>setError(String(e)))}/><span><b>{t.name}</b><small>{t.description}</small></span></label>)}</div>
{availableTools.some(t=>t.integration==='codebase_indexer')&&(()=>{const group=availableTools.filter(t=>t.integration==='codebase_indexer');const names=group.map(t=>t.name);const installed=group.every(t=>t.available);const enabled=names.every(n=>active.enabled_tools.includes(n));return <div className="optional-integration"><label className="integration-heading"><input type="checkbox" disabled={busy||repositoryBusy||!installed||!active.repository_root} checked={installed&&!!active.repository_root&&enabled} onChange={e=>void update({enabled_tools:[...active.enabled_tools.filter(n=>!names.includes(n)),...(e.target.checked?names:[])]}).catch(e=>setError(String(e)))}/><strong>Codebase Indexer</strong><small>{group[0].availability_note}</small></label><p>Read-only structural exploration of one authorized Python project. <a href={group[0].install_url} target="_blank" rel="noreferrer">Project and installation instructions</a>.</p>{installed&&<><label>Authorized repository directory<input value={repositoryDraft} disabled={busy||repositoryBusy} placeholder="C:\\Projects\\example" onChange={e=>setRepositoryDraft(e.target.value)}/></label><small>Only indexed Python files inside this directory can be inspected. Source excerpts may be sent to your selected inference provider and stored in chat history. No project code is executed.</small><div className="integration-actions"><button type="button" disabled={busy||repositoryBusy||!repositoryDraft.trim()||repositoryDraft===active.repository_root} onClick={async()=>{setRepositoryBusy(true);try{await update({repository_root:repositoryDraft,enabled_tools:active.enabled_tools.filter(n=>!names.includes(n))})}catch(e){setError(String(e))}finally{setRepositoryBusy(false)}}}>Authorize directory</button><button type="button" disabled={busy||repositoryBusy||!active.repository_root} onClick={async()=>{setRepositoryBusy(true);try{await update({repository_root:null,enabled_tools:active.enabled_tools.filter(n=>!names.includes(n))})}catch(e){setError(String(e))}finally{setRepositoryBusy(false)}}}>Revoke access</button></div>{active.repository_root&&<small>Authorized: {active.repository_root}</small>}</>}</div>})()}</div></section>}
  {active&&documentsOpen&&<section className="documentpanel">{error&&<div className="panelerror" role="alert">{error}<button className="tiny" onClick={()=>setError('')}>×</button></div>}
    <div className="documentpanelhead"><div><strong>Conversation context</strong><small> Text and Markdown · Stored locally in SQLite</small></div><div className="documentupload"><label className="new-doc-mode">New document mode<select aria-label="New document mode" value={docMode} onChange={e=>setDocMode(e.target.value as 'direct'|'searchable')}><option value="direct">Always include</option><option value="searchable">Searchable (RAG)</option></select></label><input ref={documentInput} className="hiddenfile" type="file" accept=".txt,.md,text/plain,text/markdown" onChange={e=>{const file=e.target.files?.[0];if(file)void addDocument(file)}}/><button disabled={documentsBusy||busy||documents.length>=12} onClick={()=>documentInput.current?.click()}>+ Add document</button></div></div>
    <p className="contextnotice">Always include: text is supplied with each future model request (up to 24,000 characters across direct documents). Searchable: supports larger UTF-8 files (up to 512 KiB each). Index its passages with the embedding model below, then relevant excerpts are supplied when answering. Unindexed files are stored but not retrieved.</p>
    {documents.length===0?<p className="hint">No documents attached to this conversation.</p>:<div className="documentlist">{documents.map(doc=><div className="documentitem" key={doc.id}><span title={doc.filename}>▤ {doc.filename} <small>({doc.characters.toLocaleString()} chars · {doc.mode==='searchable'?`${doc.indexed_chunks} chunks indexed`:'direct context'})</small></span><select value={doc.mode} disabled={documentsBusy||busy} aria-label={`Mode for ${doc.filename}`} onChange={e=>void updateDocumentMode(doc,e.target.value as 'direct'|'searchable')}><option value="direct">Always include</option><option value="searchable">Searchable (RAG)</option></select><button className="tiny danger" disabled={documentsBusy||busy} onClick={()=>void deleteDocument(doc)} title={`Remove ${doc.filename}`}>Remove</button></div>)}</div>}
    <div className="embeddingpanel"><strong>Search embeddings</strong><small> Independent of the chat model; point this at an OpenAI-compatible embeddings endpoint. LM Studio requires an embedding model to be loaded.</small>
      <div className="embeddingfields">
       <label>Base URL<input value={embeddingConfig.base_url} disabled={documentsBusy||busy} onChange={e=>setEmbeddingConfig(v=>({...v,base_url:e.target.value}))}/></label>
       {!isLocalEndpoint(embeddingConfig.base_url)&&<small className="privacy-notice">Remote embedding endpoint: document passages and retrieval queries may be sent outside this computer.</small>}<label>Embedding model ID<input value={embeddingConfig.model} disabled={documentsBusy||busy} placeholder="e.g. text-embedding-nomic-embed-text-v1.5" onChange={e=>setEmbeddingConfig(v=>({...v,model:e.target.value}))}/></label>
       <label>API key env (optional)<input value={embeddingConfig.api_key_env??''} disabled={documentsBusy||busy} placeholder="MY_EMBEDDING_KEY" onChange={e=>setEmbeddingConfig(v=>({...v,api_key_env:e.target.value||null}))}/></label>
      </div>
      <div className="embeddingbuttons"><button onClick={()=>void saveEmbeddingConfig()} disabled={documentsBusy||busy}>Save embedding settings</button><button className="primary" disabled={documentsBusy||busy||!documents.some(d=>d.mode==='searchable')} onClick={()=>void indexDocuments()}>{documentsBusy?'Working…':'Index searchable files'}</button><small>{indexStatus}</small></div>
    </div>
    <div className="rag-control"><label>Automatic RAG <select value={active.rag_mode??"always"} disabled={busy||documentsBusy} onChange={e=>void update({rag_mode:e.target.value as "always"|"off"})}><option value="always">On (always retrieve)</option><option value="off">Off (manual tool search available)</option></select></label></div>
   </section>}
  <div className="messages">{!active&&<div className="empty"><h1>Your models, your conversations.</h1><p>Local-first chat with configurable OpenAI-compatible endpoints, conversation context, and vision support. Document retrieval is available; optional developer tools are available.</p><button className="primary" onClick={()=>void create()}>Start a conversation</button></div>}{active&&messages.length===0&&!busy&&<div className="empty"><h2>Ready when you are</h2><p>Choose a model using Settings and start chatting.</p></div>}{messages.map(m=><article key={m.id} className={'message '+m.role}><div className="messagehead">{m.id===regeneratingId&&busy?'Assistant · regenerating':m.role==='user'?'You':m.model||'Assistant'} {m.id!==regeneratingId&&m.status==='interrupted'&&<span className="interrupted"> · Interrupted</span>} {m.role==='user'&&!busy&&<button className="tiny" onClick={()=>startEdit(m)}>Edit</button>}</div>{m.id===regeneratingId&&busy?<div className="prose">{liveReasoning&&<ReasoningPanel text={liveReasoning} live={!partial}/>}<CitedAnswer text={partial||(!liveReasoning?'…':'')} sources={activeSources} messageKey={String(regeneratingId??"live")}/>{activeSources.length>0&&<SourceList sources={activeSources} messageKey={String(regeneratingId??"live")}/>} {liveToolEvents.length>0&&<ToolEvents events={liveToolEvents}/>}</div>:editing===m.id?<div className="message-edit" onDragOver={e=>e.preventDefault()} onDrop={editDrop}>
  <div className="pendingimages">{editImages.map(im=><div key={im.id} className="pendingimage"><img src={im.url} alt={im.filename}/><button type="button" title="Remove from edited message" onClick={()=>setEditImages(p=>p.filter(x=>x.id!==im.id))}>×</button></div>)}</div>
  <input ref={editInput} className="hiddenfile" type="file" accept="image/png,image/jpeg,image/webp" multiple onChange={e=>void uploadEditImages(Array.from(e.target.files??[]))}/>
  <textarea rows={4} value={editText} onPaste={editPaste} onChange={e=>setEditText(e.target.value)} placeholder="Optional text; attach, paste or drop an image"/>
  <button disabled={editUploading||editImages.length>=4} onClick={()=>editInput.current?.click()}>+ Image</button>
  <button disabled={editUploading||(!editText.trim()&&!editImages.length)} onClick={()=>void edit()}>Save and truncate later messages</button>
  <button disabled={editUploading} onClick={()=>void cancelEdit()}>Cancel</button>
 </div>:<div className="prose">{m.role==='assistant'&&m.reasoning_text&&<ReasoningPanel text={m.reasoning_text} live={false} seconds={m.reasoning_seconds}/>}<CitedAnswer text={m.content} sources={m.sources??[]} messageKey={String(m.id)}/>{m.sources?.length>0&&<SourceList sources={m.sources} messageKey={String(m.id)}/>} {m.tool_events?.length>0&&<ToolEvents events={m.tool_events}/>} {m.images?.length>0&&<div className="imagegrid">{m.images.map(im=><a key={im.id} href={im.url} target="_blank" rel="noreferrer"><img src={im.url} alt={im.filename} title={im.filename}/></a>)}</div>}</div>}</article>)}{busy&&sendingUser!==null&&<article className="message user"><div className="messagehead">You</div><div className="prose"><ReactMarkdown remarkPlugins={[remarkGfm,remarkMath]} rehypePlugins={[rehypeKatex]} components={{img:BlockedMarkdownImage}}>{sendingUser}</ReactMarkdown>{sendingImages.length>0&&<div className="imagegrid">{sendingImages.map(im=><img key={im.id} src={im.url} alt={im.filename}/>)}</div>}</div></article>}{busy&&regeneratingId===null&&<article className="message assistant"><div className="messagehead">Assistant · generating</div><div className="prose">{liveReasoning&&<ReasoningPanel text={liveReasoning} live={!partial}/>}<CitedAnswer text={partial||(!liveReasoning?'…':'')} sources={activeSources} messageKey={String(regeneratingId??"live")}/>{activeSources.length>0&&<SourceList sources={activeSources} messageKey={String(regeneratingId??"live")}/>} {liveToolEvents.length>0&&<ToolEvents events={liveToolEvents}/>}</div></article>}<div ref={endRef}/></div>
  <div className="bottom">{generationNotice&&<div role="status" className="generation-notice">⚠ {generationNotice}<button type="button" className="tiny" title="Dismiss notice" onClick={dismissGenerationNotice}>×</button></div>}{error&&!settings&&!documentsOpen&&<div role="alert" className="error">{error}</div>}{active&&<><div className={"composer"+(draggingImages?" dragging":"")} onDragEnter={handleDragEnter} onDragOver={handleDragOver} onDragLeave={handleDragLeave} onDrop={handleDrop}><input ref={fileInput} className="hiddenfile" type="file" accept="image/png,image/jpeg,image/webp" multiple onChange={e=>void addImages(Array.from(e.target.files??[]))}/>{pendingImages.length>0&&<div className="pendingimages">{pendingImages.map(im=><div key={im.id} className="pendingimage"><img src={im.url} alt={im.filename}/><button title="Remove image" onClick={()=>void removePendingImage(im.id)} disabled={busy||uploading}>×</button></div>)}</div>}<textarea onPaste={handlePaste} placeholder="Write a message… (Enter to send, Shift+Enter for newline)" rows={3} value={text} onChange={e=>setText(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();if(!pending&&!busy&&!uploading)void generate('send')}}} disabled={busy||pending||uploading}/><div className="composerbuttons"><button title="Attach image" disabled={busy||pending||uploading||pendingImages.length>=4} onClick={()=>fileInput.current?.click()}>📎 Image</button>{uploading&&<small>Uploading…</small>}{busy?<button onClick={()=>controller.current?.abort()}>Stop</button>:<>{pending?<button onClick={()=>void generate('retry')}>Retry pending message</button>:<><button disabled={!canRegenerate} onClick={()=>void generate('regenerate')}>↻ Regenerate</button><button className="primary" disabled={(!text.trim()&&!pendingImages.length)||!active.model.trim()||uploading} onClick={()=>void generate('send')}>Send ↗</button></>}</>}</div></div><small className="hint">Attach, drag or paste screenshots · PNG/JPEG/WebP (max 8 MiB each) · Local history stored in SQLite</small></>}</div>
  </main></div>
}

function ReasoningPanel({text,live,seconds}:{text:string;live:boolean;seconds?:number|null}){
 const [elapsed,setElapsed]=useState(0)
 const start=useRef<number>(Date.now())
 useEffect(()=>{if(!live)return;const tick=()=>setElapsed((Date.now()-start.current)/1000);tick();const timer=window.setInterval(tick,500);return ()=>window.clearInterval(timer)},[live])
 const [opened,setOpened]=useState(live)
 useEffect(()=>{if(live)setOpened(true);else setOpened(false)},[live])
 return <details className="reasoningpanel" open={opened} onToggle={e=>setOpened(e.currentTarget.open)}><summary>{live?'Reasoning…':'Reasoning'} · {(seconds??(live?elapsed:null))!==null?`${Math.max(0,Math.round(seconds??elapsed))}s · `:''}{text.length.toLocaleString()} chars</summary><div className="reasoningbody">{text}</div></details>
}
function ToolEvents({events}:{events:ToolEvent[]}){
 return <details className="sources toolcalls" open><summary>Tool calls ({events.length})</summary><div className="sourcesinner">{events.map((event,i)=><section key={i} className={'toolcall '+(event.status==='error'||event.result?.ok===false&&'error' in event.result?'toolcall-error':'toolcall-success')}>
  <div className="toolcallhead"><strong>{event.name}</strong><span className="toolstatus">{!('data' in event.result)&&!('error' in event.result)?'Running':event.status==='error'||event.result?.ok===false?'Error':'Completed'}</span></div>
  <details className="toolsection" open><summary>Arguments</summary><pre>{JSON.stringify(event.arguments,null,2)}</pre></details>
  <details className="toolsection" open><summary>Result</summary><pre>{JSON.stringify(event.result,null,2)}</pre></details>
 </section>)}</div></details>
}

function SourceList({sources,messageKey}:{sources:Source[];messageKey:string}){
 return <details className="sources"><summary>Retrieved sources ({sources.length})</summary><div className="sourcesinner">{sources.map(src=><div key={src.reference} id={`citation-${messageKey}-${src.reference}`} className="sourceitem"><strong>[{src.reference}] {src.filename} · lines {src.start_line}–{src.end_line}</strong><pre>{src.excerpt}</pre></div>)}</div></details>
}

createRoot(document.getElementById('root')!).render(<React.StrictMode><App/></React.StrictMode>)
