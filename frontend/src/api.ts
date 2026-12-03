export type LoadedModel = {key:string; display_name:string; max_context_length:number|null; reasoning?:{allowed_options:string[];default:string}|null; loaded_instances:{id:string;context_length:number|null}[]}
export type LoadedModels = {models:LoadedModel[]}
export type OllamaContext = {model:string;loaded:boolean;context_length:number|null;max_context_length:number|null}

export type ProviderKind = 'generic'|'lm_studio'|'ollama'|'openai'
export type Provider = { id:number; name:string; base_url:string; api_key_env:string|null; kind:ProviderKind }
export type ReasoningOptions = {options:string[];default:string|null;reported:boolean}
export type Conversation = {id:number; title:string; provider_id:number|null; model:string; system_prompt:string; temperature:number|null; max_tokens:number|null; context_budget:number|null;rag_mode:'always'|'off';reasoning_mode:'default'|'off'|'on'|'low'|'medium'|'high';enabled_tools:string[];repository_root:string|null}
export type ChatImage = {id:number; filename:string; url:string}
export type Source = {reference:string; filename:string; start_line:number; end_line:number; excerpt:string; score?:number}
export type EmbeddingConfig = {base_url:string; model:string; api_key_env:string|null}
export type ToolEvent = {name:string; arguments:Record<string,unknown>;result:{ok:boolean;data?:unknown;error?:string};status:'complete'|'error'}
export type ToolDefinition = {name:string;description:string;available?:boolean;availability_note?:string;install_url?:string;integration?:string}
export type TokenUse = {input_tokens:number;output_tokens:number|null;origin:'provider'|'estimate'}
export type Message = {token_usage:TokenUse[];request_context_budget:number|null;omitted_messages:number;omitted_sources:number;id:number; conversation_id:number; role:'user'|'assistant'; content:string; model:string|null; status:string; reasoning_text:string; reasoning_seconds:number|null; images:ChatImage[]; sources:Source[];tool_events:ToolEvent[]}
export type Document = {id:number; conversation_id:number; filename:string; mode:'direct'|'searchable'; characters:number; indexed_chunks:number}
export type Detail = { conversation:Conversation; messages:Message[]; documents:Document[] }
// A same-origin custom header prevents simple cross-site form submissions.
const mutationHeader = {'X-Local-LLM-Chat':'1'}
export class ApiError extends Error {
  constructor(public readonly status:number, detail:string){super(`${status}: ${detail}`);this.name='ApiError'}
}
async function httpError(response:Response):Promise<ApiError>{
  const text=await response.text()
  let detail=text
  try{const parsed=JSON.parse(text);if(typeof parsed.detail==='string')detail=parsed.detail}catch{/* non-JSON upstream/proxy error */}
  return new ApiError(response.status,detail.slice(0,400))
}
export async function api<T>(path:string, method='GET', body?:unknown): Promise<T> {
  const r = await fetch(`/api${path}`, {method, headers:{...(!['GET','HEAD','OPTIONS'].includes(method.toUpperCase())?mutationHeader:{}),...(body===undefined?{}:{'Content-Type':'application/json'})}, body: body===undefined ? undefined : JSON.stringify(body)})
  if(!r.ok)throw await httpError(r)
  return r.status===204 ? undefined as T : await r.json() as T
}
export async function stream(path:string, body:unknown, onEvent:(event:string, data:Record<string,unknown>)=>void, signal:AbortSignal) {
  const response = await fetch(`/api${path}`, {method:'POST', headers:{...mutationHeader,'Content-Type':'application/json'}, body:JSON.stringify(body), signal})
  if(!response.ok)throw await httpError(response)
  if(!response.body) throw new Error('No response stream')
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let complete = false
  while(true) {
    const {value, done} = await reader.read()
    if(done) break
    buffer += decoder.decode(value, {stream:true}).replace(/\r\n/g,'\n')
    const frames = buffer.split('\n\n')
    buffer = frames.pop() ?? ''
    for(const frame of frames) {
      const type = frame.split('\n').find(line=>line.startsWith('event: '))?.slice(7)
      const json = frame.split('\n').find(line=>line.startsWith('data: '))?.slice(6)
      if(type && json) {
        const data = JSON.parse(json) as Record<string,unknown>
        onEvent(type,data)
        if(type==='completed' || type==='failed') complete=true
      }
    }
  }
  if(!complete) throw new Error('Stream ended before completion')
}

export async function uploadImage(conversationId:number, file:File):Promise<ChatImage>{
  const body = new FormData()
  body.append('file', file)
  const response=await fetch(`/api/conversations/${conversationId}/images`,{method:'POST',headers:mutationHeader,body})
  if(!response.ok)throw await httpError(response)
  return await response.json() as ChatImage
}

export async function uploadDocument(conversationId:number, file:File, mode:'direct'|'searchable'):Promise<Document>{
  const form = new FormData()
  form.append('file',file)
  const response = await fetch(`/api/conversations/${conversationId}/documents?mode=${mode}`,{method:'POST',headers:mutationHeader,body:form})
  if(!response.ok)throw await httpError(response)
  return await response.json() as Document
}
