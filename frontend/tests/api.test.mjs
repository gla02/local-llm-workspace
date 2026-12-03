import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createRequire} from 'node:module'
const require = createRequire(import.meta.url)
const ts = require('typescript')
// Exercise the actual TypeScript API client without browser or model dependencies.
const compiled = ts.transpileModule(readFileSync(new URL('../src/api.ts', import.meta.url), 'utf8'), {
  compilerOptions: {target:ts.ScriptTarget.ES2022, module:ts.ModuleKind.ESNext}
}).outputText
const {api, stream, uploadImage, uploadDocument, ApiError} = await import('data:text/javascript;base64,'+Buffer.from(compiled).toString('base64'))

// Tests share a mock fetch; run serially and restore it automatically.
test('safe reads need no header; all JSON mutations include the local guard', async t => {
  const requests=[]
  t.mock.method(globalThis, 'fetch', async (path, init) => {requests.push({path,init});return Response.json({ok:true})})
  await api('/health')
  for(const method of ['POST','PATCH','PUT','DELETE'])await api('/conversations/1',method,method==='DELETE'?undefined:{})
  assert.equal(new Headers(requests[0].init.headers).has('X-Local-LLM-Chat'),false)
  for(const request of requests.slice(1))assert.equal(new Headers(request.init.headers).get('X-Local-LLM-Chat'),'1')
  assert.equal(new Headers(requests[4].init.headers).has('Content-Type'),false)
})

test('stream uses the guard and dispatches SSE events', async t => {
  t.mock.method(globalThis,'fetch',async (path,init)=>{
    assert.equal(new Headers(init.headers).get('X-Local-LLM-Chat'),'1')
    assert.equal(path,'/api/conversations/1/send')
    return new Response('event: delta\ndata: {"text":"Hello"}\n\nevent: completed\ndata: {"message_id":1}\n\n')
  })
  const events=[]
  await stream('/conversations/1/send',{content:'Hi'},(kind,data)=>events.push([kind,data]),new AbortController().signal)
  assert.deepEqual(events,[['delta',{text:'Hello'}],['completed',{message_id:1}]])
})

test('image and document uploads include the guard without overriding multipart boundaries',async t=>{
  const paths=[]
  t.mock.method(globalThis,'fetch',async(path,init)=>{
    const headers=new Headers(init.headers)
    assert.equal(headers.get('X-Local-LLM-Chat'),'1')
    assert.equal(headers.has('Content-Type'),false)
    assert.ok(init.body instanceof FormData)
    assert.ok(init.body.get('file') instanceof File)
    paths.push(path)
    return Response.json({id:1})
  })
  await uploadImage(1,new File(['image'],'image.png',{type:'image/png'}))
  await uploadDocument(1,new File(['document'],'notes.txt',{type:'text/plain'}),'searchable')
  assert.deepEqual(paths,['/api/conversations/1/images','/api/conversations/1/documents?mode=searchable'])
})

test('HTTP conflicts retain a typed status for draft recovery',async t=>{
  t.mock.method(globalThis,'fetch',async()=>Response.json({detail:'Another operation is in progress'},{status:409}))
  const check=err=>err instanceof ApiError&&err.status===409&&err.message.includes('Another operation')
  await assert.rejects(api('/conversations/1','PATCH',{}),check)
  await assert.rejects(stream('/conversations/1/send',{},()=>{},new AbortController().signal),check)
})
