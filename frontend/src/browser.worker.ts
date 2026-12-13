/// <reference types="vite/client" />
import data from '../../backend/data.py?raw';
import engine from '../../backend/engine.py?raw';
import econometric from '../../backend/econometric.py?raw';
import bridge from '../../backend/browser.py?raw';
const examples=import.meta.glob('../../examples/*.tsv',{eager:true,query:'?raw',import:'default'}) as Record<string,string>;

const runtime = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';
async function setup(){
  const {loadPyodide}=await import(/* @vite-ignore */ runtime+'pyodide.mjs');
  const py=await loadPyodide({indexURL:runtime});
  await py.loadPackage(['statsmodels','pandas','python-calamine','micropip']);
  py.FS.mkdirTree('/app/backend');
  py.FS.mkdirTree('/app/examples');
  for(const [name,source] of Object.entries({
    'backend/__init__.py':'','backend/data.py':data,'backend/engine.py':engine,
    'backend/econometric.py':econometric,'backend/browser.py':bridge,
    ...Object.fromEntries(Object.entries(examples).map(([name,value])=>[name.replace('../../',''),value])),
  })) py.FS.writeFile('/app/'+name,source);
  await py.runPythonAsync("import sys, json\nsys.path.insert(0, '/app')\nfrom backend.browser import dispatch");
  return py;
}
let boot:ReturnType<typeof setup>|undefined;
self.onmessage=async({data:{id,path,payload,dataset,upload}})=>{
  try{
    const py=await (boot??=setup());
    if(path==='/export' && payload.kind==='xlsx'){
      await py.runPythonAsync("import micropip\nawait micropip.install('openpyxl==3.1.5')");
    }
    py.FS.writeFile('/upload.bin',new Uint8Array(upload??new ArrayBuffer(0)));
    try {
      py.globals.set('request_json',JSON.stringify([path,payload,dataset]));
      py.globals.set('report_progress',(step:number,total:number,model:string)=>self.postMessage({id,progress:{step,total,model}}));
      const value=py.runPython("from pathlib import Path\njson.dumps(dispatch(*json.loads(request_json), Path('/upload.bin').read_bytes(), report_progress), allow_nan=False)");
      self.postMessage({id,value:JSON.parse(value)});
    }finally{
      py.globals.delete('request_json');py.globals.delete('report_progress');py.FS.unlink('/upload.bin');
    }
  }catch(error){
    const message=String(error).trim().split('\n').at(-1)??'';
    self.postMessage({id,error:message.replace(/^[\w.]+(?:Error|Exception):\s*/, '')});
  }
};

