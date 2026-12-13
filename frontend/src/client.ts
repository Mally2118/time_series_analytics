import type { Comparison, Dataset, Result } from './types';
export const progressEvent = 'forecast-progress';

declare const __GITHUB_PAGES__: boolean;
export const browserMode=__GITHUB_PAGES__;
type BrowserResult=Result & {histograms:unknown[]};
let worker:Worker|undefined;
let id=0;
const pending=new Map<number,{resolve:(value:unknown)=>void;reject:(reason:Error)=>void}>();
let dataset:Dataset|null=null;
let comparison:Comparison|null=null;
let upload:File|null=null;
const results=new Map<string,BrowserResult>();
const forecastKeys=new Map<string,string>();

export function restoreClient(data:Dataset|null, comp:Comparison|null, ...saved:(Result|null)[]){
  dataset=data; comparison=comp; results.clear();forecastKeys.clear();
  for(const result of saved) if(result) results.set(result.id,result as BrowserResult);
}
export function clearClient(){
  restoreClient(null,null);upload=null;
}

export function cancelClient(message='Расчёт отменён.'){
  worker?.terminate();worker=undefined;
  for(const item of pending.values())item.reject(new Error(message));
  pending.clear();
}

function request(path:string,payload:object={},file?:ArrayBuffer){
  if(!worker){
    worker=new Worker(new URL('./browser.worker.ts',import.meta.url),{type:'module'});
    worker.onmessage=({data})=>{
      const item=pending.get(data.id);
      if(data.progress){
        if(item)window.dispatchEvent(new CustomEvent(progressEvent,{detail:data.progress}));
        return;
      }
      pending.delete(data.id);
      if(data.error)item?.reject(new Error(data.error));
      else item?.resolve(data.value);
    };
    worker.onerror=()=>cancelClient('Не удалось запустить вычислительный модуль.');
  }
  return new Promise<unknown>((resolve,reject)=>{
    pending.set(++id,{resolve,reject});
    worker!.postMessage({id,path,payload,dataset,upload:file},file?[file]:[]);
  });
}

export async function browserApi(url:string,init?:RequestInit){
  const [path,query]=url.split('?');
  const params=Object.fromEntries(new URLSearchParams(query));
  const body=typeof init?.body==='string'?JSON.parse(init.body):{};
  if(path==='/upload'){
    const file=(init!.body as FormData).get('file') as File;
    const value=await request(path,{filename:file.name,header:1},await file.arrayBuffer());
    upload=file;return value;
  }
  if(path==='/preview'||path==='/validate'){
    if(!upload)throw new Error('Загрузите файл.');
    const value=await request(path,{header:1,...params,...body,
      ...(params.header?{header:Number(params.header)}:{}),filename:upload.name},await upload.arrayBuffer());
    if(path==='/validate'&&!(value as {report?:unknown}).report)restoreClient(value as Dataset,null);
    return value;
  }
  if(path.startsWith('/demo/')){
    const value=await request(path);
    restoreClient(value as Dataset,null);return value;
  }
  if(path==='/compare'){
    comparison=await request(path,{...body,comparison}) as Comparison;return comparison;
  }
  if(path==='/forecast'){
    const key=JSON.stringify(body);
    const saved=results.get(forecastKeys.get(key)??'');
    if(saved){comparison=saved.comparison;return saved;}
    const result=await request(path,{...body,comparison}) as BrowserResult;
    comparison=result.comparison;
    results.set(result.id,result);
    forecastKeys.set(key,result.id);
    if(results.size>5){
      const evicted=results.keys().next().value!;
      results.delete(evicted);
      for(const [request,id] of forecastKeys)if(id===evicted)forecastKeys.delete(request);
    }
    return result;
  }
  if(path.startsWith('/calculations/')){
    const result=results.get(path.split('/').at(-1)!);
    if(!result)throw new Error('Расчёт недоступен.');
    return {histogram:result.histograms[Number(params.step)-1]};
  }
  return request(path,{...params,...body});
}

export async function downloadResult(result:Result|null,kind:string){
  const encoded=await request('/export',{forecast:result?.forecast,prepared:!result,kind}) as string;
  const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
  const url=URL.createObjectURL(new Blob([bytes]));
  const link=document.createElement('a');
  link.href=url;link.download=(result?'forecast.':'prepared.')+kind;link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

