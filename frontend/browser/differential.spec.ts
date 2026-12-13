import { expect,test } from '@playwright/test';
import { readFile,writeFile } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';

test.skip(!process.env.PAGES_TEST,'Проверка WebAssembly');
test.setTimeout(240_000);
test('ядро WebAssembly и нативный Statsmodels на 12 рядах',async({page},info)=>{
  const reference=JSON.parse(await readFile('browser/reference.json','utf8'));
  const worker=page.waitForEvent('worker',{timeout:15_000});
  await page.goto('./');
  const script=(await worker).url();
  const actual=await page.evaluate(async({script,reference})=>{
    const worker=new Worker(script,{type:'module'});
    let id=0;
    async function call(path:string,payload:object,dataset:unknown=null,upload?:ArrayBuffer):Promise<any>{
      return new Promise((resolve,reject)=>{
        worker.onmessage=({data})=>{
          if(data.progress)return;
          if(data.error)reject(new Error(data.error));
          else resolve(data.value);
        };
        worker.onerror=()=>reject(new Error('Worker initialization failed'));
        worker.postMessage({id:++id,path,payload,dataset,upload});
      });
    }
    const output:Record<string,any>={};
    try {
      for(const [key,fixture] of Object.entries(reference as Record<string,{file:string}>)){
        try {
          const dataset=await call('/validate',{filename:'series.tsv',header:1,date:'Date',value:'Value'},null,new TextEncoder().encode(fixture.file).buffer);
          if(dataset.report){
            output[key]={gaps:dataset.report.gaps.map((gap:{date:string})=>gap.date)};
            continue;
          }
          const settings={learningWindow:null,validationMode:'walk'};
          const comparison=await call('/compare',settings,dataset);
          const forecasts:Record<string,unknown>={};
          for(const score of comparison.scores){
            if(score.excluded)continue;
            const result=await call('/forecast',{...settings,horizon:5,confidence:.95,seed:42,model:score.id,comparison},dataset);
            forecasts[score.id]={point:result.forecast.map((row:{point:number})=>row.point),sse:result.details.sse,params:result.details.params,
              ...(score.id==='arima'?{arima:{...result.details.arima,bias:result.details.econometric.bias},
                search:result.details.econometric.candidates,
                bounds:result.forecast.map((row:{lower:number;upper:number})=>[row.lower,row.upper])}:{})};
          }
          output[key]={winner:comparison.winner,forecasts,mae:Object.fromEntries(comparison.scores.map((s:{id:string;mae?:number})=>[s.id,s.mae??null]))};
        }catch(e){output[key]={error:String(e)};}
      }
    }finally{worker.terminate();}
    return output;
  },{script,reference});
  const report=info.outputPath('comparison.json');
  await writeFile(report,JSON.stringify({reference,actual},null,2));
  await info.attach('comparison.json',{path:report,contentType:'application/json'});
  const arima=Object.fromEntries(Object.entries(actual).flatMap(([key,value])=>{
    const spec=value.forecasts?.arima?.arima;
    return spec?[[key,spec]]:[];
  }));
  expect(Object.keys(arima).length).toBeGreaterThan(0);
  const filtered=JSON.parse(execFileSync(process.env.PYTHON??'python',['-m','tests.arima_filter_reference'],
    {cwd:'..',input:JSON.stringify(arima),encoding:'utf8'}));
  for(const [key,expected] of Object.entries(reference as Record<string,any>)){
    const row=actual[key];
    if(key==='gap'){
      expect(row.gaps).toEqual(['1995-11-01']);
      continue;
    }
    if(expected.error){expect(row.error,key).toContain(expected.error);continue;}
    expect(row.error,key).toBeUndefined();
    for(const [model,mae] of Object.entries(expected.mae as Record<string,number|null>)){
      if(model==='arima'){
        const found=row.forecasts.arima;
        if(!found){
          expect(row.mae.arima).toBeNull();
          continue;
        }
        const fit=filtered[key];
        const tolerance=expected.scale*.0001;
        expect(found.search.length).toBeLessThanOrEqual(16);
        expect(found.search.some((c:{aicc?:number})=>Number.isFinite(c.aicc))).toBe(true);
        for(let i=0;i<5;i++){
          expect(Math.abs(found.point[i]-fit.point[i]),key+'/ARIMA point').toBeLessThan(tolerance);
          for(let side=0;side<2;side++)expect(Math.abs(found.bounds[i][side]-fit.bounds[i][side]),key+'/ARIMA bounds').toBeLessThan(tolerance);
        }
        expect(Math.abs(found.sse-fit.sse),key+'/ARIMA SSE').toBeLessThan(Math.max(.01,fit.sse*.001));
        continue;
      }
      if(mae===null){expect(row.mae[model],key).toBeNull();continue;}
      expect(Math.abs(row.mae[model]-mae),key+'/'+model).toBeLessThan(expected.scale*.02);
      const target=expected.forecasts[model];
      const found=row.forecasts[model];
      expect(Math.max(...found.point.map((v:number,i:number)=>Math.abs(v-target.point[i]))),key+'/'+model).toBeLessThan(expected.scale*.03);
      expect(Math.abs(found.sse-target.sse),key+'/'+model).toBeLessThan(Math.max(.01,target.sse*.05));
    }
    if(['monthly','flat'].includes(key))expect(row.winner,key).toBe(expected.winner);
  }
});

