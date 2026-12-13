import type { Comparison, Dataset, Result, Settings } from './types';
export type Snapshot={version?:2|3;data:Dataset;comparison:Comparison|null;result:Result|null;audit:Result|null;settings:Settings;applied?:Settings|null};
function access<T>(mode:IDBTransactionMode, operation:(store:IDBObjectStore)=>IDBRequest<T>):Promise<T>{
  return new Promise((resolve,reject)=>{
    const open=indexedDB.open('timeseries-analytics',1);
    open.onupgradeneeded=()=>open.result.createObjectStore('session');
    open.onerror=()=>reject(open.error);
    open.onsuccess=()=>{
      const db=open.result;
      const tx=db.transaction('session',mode);
      const request=operation(tx.objectStore('session'));
      tx.oncomplete=()=>{db.close();resolve(request.result);};
      tx.onabort=()=>{db.close();reject(tx.error);};
    };
  });
}
export const loadState=()=>access<Snapshot|undefined>('readonly',s=>s.get('current'));
export const saveState=(value:Snapshot|null)=>value
  ?access('readwrite',s=>s.put(value,'current'))
  :access('readwrite',s=>s.delete('current'));

