import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import type { FormEvent, ReactNode } from 'react';
import { Activity, BarChart3, BookOpen, Calculator, CalendarDays, Database, FileSpreadsheet, Gauge, LineChart, TrendingUp, UploadCloud } from 'lucide-react';
import '@fontsource-variable/manrope';
import 'katex/dist/katex.min.css';
import './style.css';
import { api, fmt, post } from './types';
import type { Comparison, Config, Dataset, Model, Preview, Result, Settings } from './types';
import { Chart, History, ValidationChart, line, modelColors } from './charts';
import { Empty, ForecastTable, Metrics, Panel, SeriesMetrics, Table } from './components';
import { EconomicDiagnostics, Mathematics, Methodology } from './maths';
import { MetricHelp } from './MetricHelp';
import { seriesHelp } from './metricDefinitions';
import { forecastHelp, intervalSettings, residualHelp, sampleHelp, scoreHelp, validationHelp } from './modelHelp';

import { browserMode, cancelClient, clearClient, downloadResult, progressEvent, restoreClient } from './client';
import { GapReview,methods,repairHelp } from './Gaps';
import type { GapReport,Repair } from './types';
import { loadState, saveState } from './storage';

const pages = [
  ['overview','Обзор',Gauge,'Анализ и прогнозирование экономических временных рядов'],
  ['upload','Загрузка данных',UploadCloud,'Выберите исходную таблицу и проверьте структуру ряда'],
  ['analysis','Анализ временного ряда',Activity,'Описательная статистика, тренд и структура ряда'],
  ['forecast','Прогнозирование',TrendingUp,'Постройте прогноз и оцените неопределённость будущих значений'],
  ['compare','Сравнение моделей',BarChart3,'Историческая проверка прогнозов на общих целевых датах'],
  ['math','Математические расчёты',Calculator,'Параметры, состояния модели и воспроизводимый расчёт прогноза'],
  ['method','Методология',BookOpen,'Формулы, статистические предпосылки и источники'],
] as const;
type Page=typeof pages[number][0];
const currentPage=():Page => pages.find(([id])=>'#'+id===location.hash)?.[0] ?? 'overview';
const indicators=['Индекс','Базовый индекс цен','Темп роста или прироста','Денежный показатель',
  'Абсолютный количественный показатель','Процентная ставка'];
const validationParams=(settings:Settings)=>{
  const validationMode=settings.validationMode??'walk';
  return {validationMode,validationHorizon:settings.validationHorizon??null,
    learningWindow:settings.learningWindow===undefined?'auto' as const:settings.learningWindow,
    trainingPreset:settings.trainingPreset??'all',trainingFrom:settings.trainingFrom??'',trainingTo:settings.trainingTo??''};
};
const forecastParams=(s:Settings)=>({
  horizon:s.horizon,confidence:s.confidence,model:s.model,seed:s.seed,...validationParams(s),
  residualWindow:s.residualWindow??'all',
  ...(s.residualWindow==='custom'?{residualFrom:s.residualFrom,residualTo:s.residualTo}:{}),
});

function App(){
  const [page,setPage]=useState<Page>(currentPage);
  const [config,setConfig]=useState<Config|null>(null);
  const [data,setData]=useState<Dataset|null>(null);
  const [preview,setPreview]=useState<Preview|null>(null);
  const [report,setReport]=useState<GapReport|null>(null);
  const [date,setDate]=useState('');
  const [value,setValue]=useState('');
  const [frequency,setFrequency]=useState('');
  const [comparison,setComparison]=useState<Comparison|null>(null);
  const [focus,setFocus]=useState<Model>();
  const [result,setResult]=useState<Result|null>(null);
  const [audit,setAudit]=useState<Result|null>(null);
  const [settings,setSettings]=useState<Settings>({horizon:1,confidence:.95,model:'auto',seed:42});
  const [busy,setBusy]=useState('');
  const [error,setError]=useState('');
  const [drag,setDrag]=useState(false);
  const [header,setHeader]=useState(1);
  const [units,setUnits]=useState('');
  const [indicator,setIndicator]=useState('');
  const [lower,setLower]=useState('');
  const [upper,setUpper]=useState('');
  const [ready,setReady]=useState(!browserMode);
  const [metric,setMetric]=useState<'mae'|'rmse'|'mse'|'mape'>('mae');
  const [applied,setApplied]=useState<Settings|null>(null);
  const [forecastStep,setForecastStep]=useState(0);
  const [horizonPreset,setHorizonPreset]=useState('default');
  const [endDate,setEndDate]=useState('');
  const lock=useRef(false);
  useEffect(()=>{
    setEndDate('');
    if(page!=='forecast'||!data||busy||!Number.isInteger(settings.horizon)||settings.horizon<1)return;
    let active=true;
    const query=new URLSearchParams({horizon:String(settings.horizon),trainingPreset:settings.trainingPreset??'all',
      trainingFrom:settings.trainingFrom??'',trainingTo:settings.trainingTo??''});
    const timer=setTimeout(()=>void api<{date:string}>('/forecast-end?'+query)
      .then(value=>{if(active)setEndDate(value.date);}).catch(()=>{}),250);
    return ()=>{active=false;clearTimeout(timer);};
  },[page,data,busy,settings.horizon,settings.trainingPreset,settings.trainingFrom,settings.trainingTo]);
  const picker=useRef<HTMLInputElement>(null);

  useEffect(()=>{
    if(browserMode){
      loadState().then(saved=>{
        if(saved){
          const {data}=saved;
          const settings=saved.version===3?saved.settings:{...saved.settings,
            model:'auto' as const,validationMode:'walk' as const,validationHorizon:null,learningWindow:'auto' as const};
          const current=(comp?:Comparison|null)=>comp?.key?.[6]==='economy-v3';
          const comparison=current(saved.comparison)?saved.comparison:null;
          const result=current(saved.result?.comparison)?saved.result:null;
          const audit=current(saved.audit?.comparison)?saved.audit:null;
          restoreClient(data,comparison,result,audit);
          setData(data);setComparison(comparison);setResult(result);setAudit(audit);setSettings(settings);
          setHorizonPreset(settings.horizon===Math.max(1,Math.floor(data.stats.count/5))?'default':'custom');
          if(result)setApplied(saved.applied??{horizon:result.horizon,confidence:result.confidence,model:result.choice??result.model,seed:result.seed,
            residualWindow:result.details.residual_sample?.source,
            residualFrom:result.details.residual_sample?.requestedStart,residualTo:result.details.residual_sample?.requestedEnd,
            validationMode:settings.validationMode,validationHorizon:settings.validationHorizon,
            learningWindow:settings.learningWindow,
            trainingPreset:result.comparison.training?.preset,
            trainingFrom:result.comparison.training?.preset==='custom'?result.comparison.training.start:undefined,
            trainingTo:result.comparison.training?.preset==='custom'?result.comparison.training.end:undefined});
        }
      }).catch(e=>setError(String(e))).finally(()=>setReady(true));
    }
    if(browserMode)setBusy('Загрузка вычислительного модуля…');
    api<Config>('/config').then(setConfig).catch(e=>setError(e.message)).finally(()=>{if(!lock.current)setBusy('');});
    const sync=()=>{setPage(currentPage());setError('');};
    const report=(event:Event)=>{
      const {step,total,model}=(event as CustomEvent).detail;
      setBusy(`Валидация · ${model} · шаг ${step} из ${total}`);
    };
    window.addEventListener('hashchange',sync);
    window.addEventListener(progressEvent,report);
    return ()=>{window.removeEventListener('hashchange',sync);window.removeEventListener(progressEvent,report);};
  },[]);
  useEffect(()=>{
    if(browserMode&&ready)void saveState(data?{version:3,data,comparison,result,audit,settings,applied}:null).catch(e=>setError(String(e)));
  },[ready,data,comparison,result,audit,settings,applied]);
  const go=(next:Page)=>{
    if(next!==page){location.hash=next;setPage(next);setError('');window.scrollTo(0,0);}
  };
  const run=async(label:string,job:()=>Promise<void>)=>{
    if(lock.current)return;
    lock.current=true;setBusy(label);setError('');
    try{await job();}
    catch(e){setError(e instanceof Error?e.message:'Произошла ошибка.');}
    finally{lock.current=false;setBusy('');}
  };
  const accept=(next:Dataset)=>{
    setData(next);setComparison(null);setResult(null);setAudit(null);setApplied(null);
    setHorizonPreset('default');
    setSettings({horizon:Math.min(config?.maxHorizon??2000,Math.max(1,Math.floor(next.stats.count/5))),
      confidence:.95,model:'auto',seed:42,validationMode:'walk',validationHorizon:null,learningWindow:'auto'});
    setFocus(undefined);
  };
  const demo=(key:string)=>run('Загрузка демонстрационных данных…',async()=>{
    accept(await api<Dataset>('/demo/'+key,post()));go('overview');
  });
  const displayPreview=(next:Preview)=>{
    setReport(null);
    setPreview(next);setDate(next.columns[0]??'');setValue(next.columns[1]??'');setFrequency('');
  };
  const upload=(file?:File)=>{
    if(!file)return;
    if(file.size>8*1024*1024){setError('Файл превышает 8 МБ.');return;}
    const body=new FormData();body.append('file',file);
    void run('Чтение файла…',async()=>{
      displayPreview(await api<Preview>('/upload',{method:'POST',body}));
      setHeader(1);setUnits('');setIndicator('');setLower('');setUpper('');
    });
  };
  const validate=(repair?:Repair)=>{
    void run('Проверка календарной сетки…',async()=>{
      const validated=await api<Dataset|{report:GapReport}>('/validate',post({sheet:preview!.sheet,date,value,frequency:frequency||null,header,
        units,indicator,repair,lowerBound:lower===''?null:Number(lower),upperBound:upper===''?null:Number(upper)}));
      if('report' in validated){setReport(validated.report);return;}
      accept(validated);
      setReport(null);
      go('analysis');
    });
  };
  const build=(event:FormEvent)=>{
    event.preventDefault();
    void run('Обучение моделей и моделирование траекторий…',async()=>{
      const request=forecastParams(settings);
      const next=await api<Result>('/forecast',post(request));
      setApplied(request);
      setForecastStep(0);
      next.choice=settings.model;
      setResult(next);setAudit(next);
    });
  };
  const calculateModel=(model:Model)=>{
    if(model===result!.model){setAudit(result);return;}
    void run('Расчёт состояний и прогнозного интервала…',async()=>{
      const next=await api<Result>('/forecast',post({model,horizon:result!.horizon,confidence:result!.confidence,seed:result!.seed,
        residualWindow:applied?.residualWindow,residualFrom:applied?.residualFrom,residualTo:applied?.residualTo,
        ...(applied?validationParams(applied):{}),validationMode:result!.comparison.mode,validationHorizon:result!.comparison.key?.[1]}));
      setAudit(next);
    });
  };
  const demoButtons = config?.demos.map((item,i)=>{
    const Icon=[TrendingUp,CalendarDays,Activity][i%3];
    return <button className="demo-button" key={item.id} disabled={!!busy} onClick={()=>void demo(item.id)}>
      <span className="demo-icon"><Icon size={20}/></span><span>{item.name}</span>
    </button>;
  });
  const forecastExplanations=result?forecastHelp(result,Math.min(forecastStep,result.forecast.length-1)):{};
  const residualExplanations=result?residualHelp(result):null;
  const resultScore=result?.comparison.scores.find(s=>s.id===result.model);
  const ranked=(comparison?.scores??[]).filter(s=>!s.excluded).sort((a,b)=>a.mae!-b.mae!);
  const inspected=ranked.find(s=>s.id===focus)??ranked[0];
  const scoped=(comp?:Comparison|null)=>({...data!,...comp?.analysis});
  const sampleExplanations=data?sampleHelp(data,comparison?.split,result?.horizon):null;
  const settingsExplanations=intervalSettings(settings.confidence,settings.seed);
  const keys={'MAE':'mae','RMSE':'rmse','MAPE, %':'mape','Преимущество к наивной':'skill','DA, %':'da'} as const;
  const comparisonMetric=(label:string,i?:number)=>{
    const key=keys[label as keyof typeof keys];
    if(key)return scoreHelp(key,i==null?undefined:ranked[i],comparison?.scores.find(s=>s.id==='naive'));
  };
  const learningFields=<>
    <label>Обучающее окно<select value={settings.trainingPreset==='custom'?'range':
      settings.learningWindow===null?'expanding':settings.learningWindow===undefined||settings.learningWindow==='auto'?'auto':String(settings.learningWindow)}
      onChange={e=>{const option=e.target.value;setSettings({...settings,trainingPreset:option==='range'?'custom':'all',
        learningWindow:option==='auto'?'auto':option==='expanding'||option==='range'?null:Number(option)});}}>
      <option value="auto">Автоматический выбор</option><option value="expanding">Вся история</option>
      <option value="range">Пользовательский диапазон</option>
      {typeof settings.learningWindow==='number'&&<option value={settings.learningWindow}>Последние {settings.learningWindow} наблюдений</option>}
    </select></label>
    {settings.trainingPreset==='custom'&&<>
      <label>Начало истории<input type="date" required value={settings.trainingFrom??''} onChange={e=>setSettings({...settings,trainingFrom:e.target.value})}/></label>
      <label>Конец истории<input type="date" required value={settings.trainingTo??''} onChange={e=>setSettings({...settings,trainingTo:e.target.value})}/></label>
    </>}
  </>;
  const validationFields=<>
    <label><span>Режим валидации <MetricHelp help={validationHelp(comparison)}/></span>
      <select aria-label="Режим валидации" value={settings.validationMode??'walk'}
        onChange={e=>{const validationMode=e.target.value as Settings['validationMode'];setSettings({...settings,validationMode,
          validationHorizon:validationMode==='rolling'&&data?.stats.period===12&&data.stats.count>=32?12:null});}}>
        <option value="walk">Последовательная проверка</option><option value="holdout">Многошаговая проверка 80/20</option>
        <option value="rolling">Скользящая многошаговая проверка</option>
      </select>
    </label>
    <label>Горизонт проверки<select value={settings.validationHorizon==null?'default':[1,3,6,12,24].includes(settings.validationHorizon)?String(settings.validationHorizon):'custom'}
      onChange={e=>setSettings({...settings,validationHorizon:e.target.value==='default'?null:e.target.value==='custom'?2:Number(e.target.value)})}>
      <option value="default">{settings.validationMode==='holdout'||!settings.validationMode?'Весь проверочный отрезок':'1 период'}</option>
      {[1,3,6,12,24].map(h=><option key={h} value={h}>{h}{h===12&&data?.stats.period===12?' · рекомендуется для месячного ряда':''}</option>)}
      <option value="custom">Пользовательский</option></select></label>
    <label>Горизонт валидации, периодов<input type="number" min={1} max={config?.maxHorizon}
      value={settings.validationHorizon??''} onChange={e=>setSettings({...settings,validationHorizon:e.target.value===''?null:e.target.valueAsNumber})}/></label>
    {settings.trainingPreset!=='custom'&&<label>Фиксированная длина окна<input type="number" min={6} max={10000}
      placeholder="По настройке обучения" value={typeof settings.learningWindow==='number'?settings.learningWindow:''}
      onChange={e=>setSettings({...settings,learningWindow:e.target.value?e.target.valueAsNumber:'auto'})}/></label>}
    <p className="muted small">Недавняя история учитывает смену режима ценой меньшей выборки. В пределах выбранного диапазона модели проверяются на общих датах.</p>
  </>;
  let content:ReactNode;
  if(page==='overview'){
    content=<>
      <section className="intro">
        <div><h2>Рабочее пространство</h2><p>Загрузите временной ряд, сравните эконометрические модели и получите прогноз с оценкой неопределённости.</p>
          <a href="./guide.pdf" download>Как получить первый прогноз (PDF)</a></div>
        <button className="primary" onClick={()=>go('upload')}><UploadCloud size={18}/> Загрузить данные</button>
      </section>
      {data&&<SeriesMetrics data={data}/>}
      {result&&config&&<Metrics help={{...forecastExplanations,'MAE на проверке':scoreHelp('mae',resultScore),...(sampleExplanations?{'Горизонт':sampleExplanations.horizon}:{})}} items={[[ 'Модель',config.models[result.model]],['MAE на проверке',result.mae],
        ['Горизонт',result.horizon],['Уровень интервала',Math.round(result.confidence*100)+'%']]}/>}
      <Panel title="Динамика временного ряда">
        {data?<History data={scoped(result?.comparison)} result={result} modelName={result&&config?config.models[result.model]:undefined}/>:<Empty go={()=>go('upload')}/>}
      </Panel>
      <Panel title="Демонстрационные данные">
        <div className="demos">{demoButtons}</div>
      </Panel>
    </>;
  }else if(page==='upload'){
    content=<>
      <Panel title="Исходный файл">
        <div className={'drop '+(drag?'drag':'')} onDragOver={e=>{e.preventDefault();setDrag(true);}}
          onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);upload(e.dataTransfer.files[0]);}}>
          <span className="empty-icon"><FileSpreadsheet size={25}/></span>
          <strong>Перетащите файл сюда</strong><p>XLSX, XLS, TSV или CSV до 8 МБ</p>
          <button className="primary" disabled={!!busy} onClick={()=>picker.current?.click()}>Выбрать файл</button>
          <input ref={picker} type="file" aria-label="Файл временного ряда" hidden accept=".xlsx,.xls,.tsv,.csv"
            onChange={e=>{upload(e.target.files?.[0]);e.target.value='';}}/>
        </div>
      </Panel>
      {preview&&<Panel title={preview.filename} extra={<span className="muted">{preview.count} строк</span>}>
        <form onSubmit={event=>{event.preventDefault();if(!report)validate();}}>
          <div className="fields" onChange={()=>setReport(null)}>
            {browserMode&&<label>Строка заголовков<input type="number" min={1} max={10000} defaultValue={header} key={preview.filename}
              onBlur={e=>{const row=e.target.valueAsNumber;if(Number.isInteger(row)&&row>0&&row<=10000&&row!==header)
                void run('Чтение заголовков…',async()=>{
                  const params=new URLSearchParams({header:String(row),sheet:preview.sheet??''});
                  displayPreview(await api<Preview>('/preview?'+params));setHeader(row);
                });}}/></label>}
            {!!preview.sheets.length&&<label>Лист Excel<select value={preview.sheet??''} disabled={!!busy}
              onChange={e=>{const sheet=e.target.value;void run('Чтение листа…',async()=>displayPreview(await api<Preview>('/preview?sheet='+encodeURIComponent(sheet)+'&header='+header)));}}>
              {preview.sheets.map(s=><option key={s}>{s}</option>)}</select></label>}
            {!preview.issue&&<><label>Столбец дат<select value={date} onChange={e=>setDate(e.target.value)}>{preview.columns.map(c=><option key={c}>{c}</option>)}</select></label>
            <label>Столбец значений<select value={value} onChange={e=>setValue(e.target.value)}>{preview.columns.map(c=><option key={c}>{c}</option>)}</select></label>
            <label>Тип показателя<select value={indicator} onChange={e=>setIndicator(e.target.value)}>
              <option value="">Автоматический</option>{indicators.map(kind=><option key={kind}>{kind}</option>)}
            </select></label>
            <label>Единицы измерения<input value={units} maxLength={60} onChange={e=>setUnits(e.target.value)}/></label>
            <label>Допустимый минимум<input type="number" step="any" value={lower} onChange={e=>setLower(e.target.value)}/></label>
            <label>Допустимый максимум<input type="number" step="any" value={upper} onChange={e=>setUpper(e.target.value)}/></label>
            <label>Частота<select value={frequency} onChange={e=>setFrequency(e.target.value)}><option value="">Автоматически</option>
              {Object.entries(config?.frequencies??{}).map(([id,label])=><option value={id} key={id}>{label}</option>)}</select></label></>}
          </div>
          {preview.issue?<p role="alert">{preview.issue} Проверьте лист и строку заголовков.</p>:<Table headers={preview.columns} rows={preview.rows}/>}
          <p className="muted">Укажите, например, «2015 = 100», «% к предыдущему месяцу» или «% к тому же месяцу прошлого года».
            Отрицательный темп изменения цен может означать дефляцию. Границы используются для предупреждений.</p>
          {report?<GapReview report={report} submit={validate} busy={!!busy} cancel={()=>{setReport(null);setPreview(null);setError('');}}/>:<>
            <p className="muted">Проверим порядок дат и календарную сетку. При пропусках можно выбрать способ восстановления и проверить результат.</p>
            <button className="primary" disabled={!!busy||!!preview.issue||date===value}>Подтвердить загрузку</button>
          </>}
        </form>
      </Panel>}
      <Panel title="Демонстрационные данные"><div className="demos">{demoButtons}</div></Panel>
    </>;
  }else if(page==='method'){
    content=<Methodology/>;
  }else if(!data||!config){
    content=<Panel><Empty go={()=>go('upload')}/></Panel>;
  }else if(page==='analysis'){
    const active=scoped(comparison??result?.comparison);
    const seriesExplanations=seriesHelp(active);
    const s=active.stats;
    content=<><SeriesMetrics data={active}/>
      {!!data.repairs?.length&&<p className="notice">Восстановлено наблюдений · {data.repairs.length}. Метод · {methods[data.repairs[0].method]}
        <MetricHelp help={repairHelp(data.repairs[0])}/>. Описательные показатели включают восстановленные точки. Точность оценивается по исходным фактам.</p>}
      <div className="actions"><button className="primary" onClick={()=>go('forecast')}>Перейти к автоматическому прогнозу</button>
      {browserMode?<button disabled={!!busy} onClick={()=>void run('Подготовка Excel…',()=>downloadResult(null,'xlsx'))}>Скачать подготовленный ряд в Excel</button>:
        <a className="button" href="/api/prepared.xlsx" download>Скачать подготовленный ряд в Excel</a>}</div>
      <Panel title="Описательная статистика"><Metrics help={{...seriesExplanations,'Календарная сетка':seriesExplanations['Частота']}} items={[[ 'Среднее',s.mean],['Медиана',s.median],['Минимум',s.min],
        ['Максимум',s.max],['Стандартное отклонение',s.std],['Выборочная дисперсия',s.variance],
        ['Абсолютное изменение',s.change],['Относительное изменение',s.relative==null?null:fmt(s.relative)+'%'],
        ['Возможный сезонный цикл',s.period],['Календарная сетка',s.freq]]}/>
        <p className="muted">Календарный цикл задаёт возможную длину сезона. Его наличие в данных оценивают по графикам и качеству прогноза.</p>
      </Panel>
      <Panel title="Исходный ряд и тренды" extra={<span className="muted small">Линейный наклон {fmt(active.slope)} за период <MetricHelp help={seriesExplanations['Наклон']}/></span>}><History data={active} trend/>
        {active.diagnostics&&<>
          <p>МНК: ŷ(t) = {fmt(active.diagnostics.intercept)} <MetricHelp help={seriesExplanations['Свободный член']}/> + ({fmt(active.slope)}) <MetricHelp help={seriesExplanations['Наклон']}/> × t, где первый период имеет t = 0.</p>
          <p>R² <MetricHelp help={seriesExplanations['R²']}/> = {fmt(active.diagnostics.r2)}. Это доля разброса ряда, объяснённая линейным трендом. Для постоянного ряда показатель не определён.</p>
          <p>Сила сезонности <MetricHelp help={seriesExplanations['Сила сезонности']}/>: {fmt(active.diagnostics.seasonal_strength)}. Значения ближе к 1 означают более выраженную сезонную составляющую.</p>
          <p>Потенциальные выбросы <MetricHelp help={seriesExplanations['Потенциальные выбросы']}/> после удаления линейного тренда: {active.diagnostics.outliers.length?active.diagnostics.outliers.slice(0,12).join(', ')+' (всего '+active.diagnostics.outliers.length+')':'не отмечены'}. Исходные значения сохранены.</p>
        </>}
        {s.count<20&&<p>История короткая. Оценки тренда, качества прогноза и свойств ошибок могут быть нестабильными.</p>}
      </Panel>
      {active.decomposition?<Panel title="Аддитивная декомпозиция">
        {([['trend','Тренд'],['seasonal','Сезонная составляющая'],['resid','Остатки']] as const).map(([key,title])=>
          <div key={key}><h3>{title} <MetricHelp help={seriesExplanations[title]}/></h3><Chart labels={active.dates} series={[line(title,active.decomposition![key])]} label={title}/></div>)}
      </Panel>:<Panel title="Аддитивная декомпозиция"><p className="muted">Требуются заданный сезонный период и минимум два полных цикла.</p></Panel>}
      <Panel title="Автокорреляционная функция" help={seriesExplanations['Автокорреляционная функция']}>{active.acf?<Chart label="Автокорреляции по лагам" labels={active.acf.map((_,i)=>i)}
        series={[{name:'ACF',type:'bar',data:active.acf}]} zoom={false}/>:<p>Для постоянного ряда автокорреляция не определена.</p>}</Panel>
      {result&&<details><summary>Расширенная диагностика</summary><Panel title={'Диагностика остатков · '+config.models[result.model]}>
        {result.details.diagnostics?<><p>Льюнг — Бокс: Q <MetricHelp help={residualExplanations?.q}/> = {fmt(result.details.diagnostics.q)}, лагов <MetricHelp help={residualExplanations?.lag}/> {result.details.diagnostics.lag}, p <MetricHelp help={residualExplanations?.p}/> ≈ {fmt(result.details.diagnostics.p)}. {result.details.diagnostics.p<.05?'Есть признаки зависимости остатков.':'На уровне 5% тест не выявил существенной зависимости.'} p-значение ориентировочное, без поправки на оценивание параметров.</p>
          <h3>ACF остатков <MetricHelp help={residualExplanations?.acf}/></h3>
          <Chart label="ACF остатков" labels={result.details.diagnostics.acf.map((_,i)=>i)} series={[{type:'bar',name:'ACF',active:result.details.diagnostics.acf}]} zoom={false}/></>:
          <p>Для диагностики нужны минимум 15 непостоянных остатков.</p>}
      </Panel></details>}
    </>;
  }else if(page==='forecast'){
    content=<><Panel title="Параметры прогноза"><p>{[data.valueName,data.indicator,data.units].filter(Boolean).join(' · ')} · {data.stats.start} — {data.stats.end} · {data.stats.frequency}</p><form onSubmit={build}>
      <div className="fields">
        <label>Быстрый горизонт<select aria-label="Быстрый горизонт" value={horizonPreset}
          onChange={e=>{const preset=e.target.value;setHorizonPreset(preset);if(preset!=='custom')setSettings({...settings,horizon:preset==='default'?Math.max(1,Math.floor(data.stats.count/5)):Number(preset)});}}>
          <option value="custom">Пользовательский горизонт</option>
          {[3,6,12,24].map(h=><option key={h} value={h}>{h} периодов</option>)}
          <option value="default">20% исходного ряда</option>
        </select></label>
        <label><span>Горизонт, периодов <MetricHelp help={sampleHelp(data,undefined,Number.isFinite(settings.horizon)?settings.horizon:undefined).horizon}/></span><input aria-label="Горизонт, периодов" type="number" min={1} max={config.maxHorizon} required value={Number.isNaN(settings.horizon)?'':settings.horizon}
          onChange={e=>{setHorizonPreset('custom');setSettings({...settings,horizon:e.target.valueAsNumber});}}/></label>
        <label>Модель<select aria-label="Модель" value={settings.model} onChange={e=>setSettings({...settings,model:e.target.value as Settings['model']})}>
          <option value="auto">Автоматически по MAE</option>{Object.entries(config.models).map(([key,name])=><option key={key} value={key}>{name}</option>)}</select></label>
        {learningFields}
      </div>
      <details><summary>Дополнительные настройки</summary><div className="fields">{validationFields}
        <label><span>Уровень интервала <MetricHelp help={settingsExplanations['Уровень интервала']}/></span><select aria-label="Уровень интервала" value={settings.confidence} onChange={e=>setSettings({...settings,confidence:Number(e.target.value)})}>
          {[.8,.9,.95,.99].map(c=><option key={c} value={c}>{Math.round(c*100)}%</option>)}</select></label>
        <label>Источник остатков<select value={settings.residualWindow??'all'} onChange={e=>setSettings({...settings,residualWindow:e.target.value})}>
          <option value="all">Вся история</option>
          {[24,36,60].map(size=><option key={size} value={size} disabled={data.stats.count-(settings.model==='auto'||settings.model==='naive'?1:0)<size}>Последние {size} {size===24?'остатка':'остатков'}</option>)}
          <option value="custom" disabled={data.stats.count<25}>Пользовательский диапазон</option>
        </select></label>
        {settings.residualWindow==='custom'&&<>
          <label>Начало выборки остатков<input required type="date" value={settings.residualFrom??''} onChange={e=>setSettings({...settings,residualFrom:e.target.value})}/></label>
          <label>Конец выборки остатков<input required type="date" value={settings.residualTo??''} onChange={e=>setSettings({...settings,residualTo:e.target.value})}/></label>
        </>}
        <label><span>Начальное число <MetricHelp help={settingsExplanations['Начальное число']}/></span><input aria-label="Начальное число" type="number" min={0} max={4294967295} required value={Number.isNaN(settings.seed)?'':settings.seed}
          onChange={e=>setSettings({...settings,seed:e.target.valueAsNumber})}/></label>
      </div></details>
      {endDate&&<p className="muted">Последний прогнозный период · {endDate}{data.stats.period===12&&' · Для месячных показателей сравните также горизонт 12 месяцев.'}</p>}
      <button className="primary" disabled={!!busy}><TrendingUp size={17}/> Построить прогноз</button>
    </form></Panel>
    {result&&<>
      {(!applied||JSON.stringify(forecastParams(settings))!==JSON.stringify(forecastParams(applied)))&&<p className="notice">Показан прежний прогноз. Выполните расчёт, чтобы применить новые настройки.</p>}
      <Panel title={'Прогноз · '+config.models[result.model]} help={forecastExplanations['Модель']} extra={<span className="small muted">MAE <MetricHelp help={scoreHelp('mae',resultScore)}/> {fmt(result.mae)} · {result.horizon} периодов <MetricHelp help={sampleExplanations?.horizon}/></span>}>
        <p>{result.reason}</p><p>Горизонт проверки <MetricHelp help={validationHelp(result.comparison)}/> {result.comparison.horizon} периодов.
          Будущий прогноз · {result.forecast[0].date} — {result.forecast.at(-1)!.date}. Интервал <MetricHelp help={forecastExplanations['Уровень интервала']}/> {Math.round(result.confidence*100)}%.</p>
        <p className="muted">Валидация оценивает историческое качество. Одномерный ряд даёт ограниченную информацию о будущих неожиданных экономических событиях.</p>
        {!!(result.warnings?.length||result.comparison.warnings?.length)&&<ul className="notice">
          {[...(result.warnings??[]),...(result.comparison.warnings??[])].map(w=><li key={w}>{w}</li>)}</ul>}
        {result.comparison.training&&<p>История · {result.comparison.training.start} — {result.comparison.training.end} · {result.comparison.training.count} наблюдений · исключено {result.comparison.training.excluded}.</p>}
        {!!result.details.states.length&&<p>Итоговое обучение · {result.details.states.length} наблюдений с {result.details.states[0].date}
          {(result.details.econometric?.members.length??0)>1?' · основное окно комбинированного прогноза':''}.</p>}
        <Metrics items={[[ 'RMSE',resultScore?.rmse],['MAPE, %',resultScore?.mape],['DA, %',resultScore?.da],['Преимущество к наивной',resultScore?.skill]]}
          help={{RMSE:scoreHelp('rmse',resultScore),'MAPE, %':scoreHelp('mape',resultScore),
            'DA, %':scoreHelp('da',resultScore),
            'Преимущество к наивной':scoreHelp('skill',resultScore,result.comparison.scores.find(s=>s.id==='naive'))}}/>
        <History data={scoped(result.comparison)} result={result} modelName={config.models[result.model]}/>
        <label>Будущий период <select value={forecastStep} onChange={e=>setForecastStep(Number(e.target.value))}>
          {result.forecast.map((row,i)=><option key={row.date} value={i}>{row.date}</option>)}
        </select></label>
        {(()=>{const row=result.forecast[Math.min(forecastStep,result.horizon-1)];return <Metrics help={forecastExplanations}
          items={[[ 'Точечный прогноз',row.point],['К последнему наблюдению',row.point-result.details.final.last],
            ['Нижняя граница',row.lower],['Верхняя граница',row.upper],['Ширина интервала',row.upper-row.lower]]}/>;})()}
        {result.details.residual_sample&&<details><summary>Расширенная диагностика</summary>
          <p>Остатки · {result.details.residual_sample.count} · {result.details.residual_sample.start} — {result.details.residual_sample.end}.
          Среднее до центрирования {fmt(result.details.residual_mean)} · σ {fmt(result.details.residual_sample.std)} · дисперсия {fmt(result.details.residual_sample.variance)}.
          Минимум {fmt(result.details.residual_sample.min)} · максимум {fmt(result.details.residual_sample.max)}.
          Квантили 2,5%, 50%, 97,5% · {result.details.residual_sample.quantiles.map(fmt).join(' / ')}.</p>
          <p>{result.details.residual_sample.source==='all'?'Вся история учитывает наблюдавшиеся исторические колебания.':
            'Выбранное окно предполагает сохранение недавнего режима волатильности и может недооценить риск повторения кризисов.'}</p>
        </details>}
        {result.details.econometric&&<details><summary>Расширенная диагностика</summary>
          <EconomicDiagnostics setup={result.details.econometric} squared={result.details.sse}
            config={result.details.arima} selected={forecastStep}/></details>}
      </Panel><ForecastTable result={result}/>
      {!!result.inflation?.length&&<details><summary>Производный годовой темп инфляции</summary>
        <p>Годовой темп рассчитан из прогнозируемого базового индекса цен. Если базовый месяц ещё не наблюдался, используется его прогноз.</p>
        <Table headers={['Период','Темп год к году, %','Индекс текущего месяца','Индекс год назад','Подстановка']}
          rows={result.inflation.map(row=>[row.date,row.point,row.numerator,row.denominator,
            `100 × (${fmt(row.numerator)} / ${fmt(row.denominator)} − 1)${row.projected?' · прогнозная база':''}`])}/>
      </details>}
    </>}</>;
  }else if(page==='compare'){
    content=<><Panel title="Сравнение применимых моделей"><form onSubmit={event=>{
      event.preventDefault();
      void run('Сравнение моделей…',async()=>{setComparison(await api<Comparison>('/compare',post(validationParams(settings))));setFocus(undefined);});
    }}><div className="fields">{learningFields}</div><details><summary>Дополнительные настройки</summary><div className="fields">{validationFields}</div></details>
      <button className="primary" disabled={!!busy}>Сравнить модели</button></form></Panel>
      {comparison&&<><Panel title="Проверочная выборка" extra={<span className="small muted">Отбор по MAE</span>}>
      <p>{comparison.mode==='walk'?'Адаптивная историческая проверка':comparison.mode==='rolling'?'Скользящая проверка':'Проверка 80/20'} <MetricHelp help={validationHelp(comparison)}/> ·
        отсечений {comparison.origins?.length??1} · шагов на точку {comparison.horizon} · прогнозов на модель {ranked[0]?.validation?.length}. Лучший результат у модели «{config.models[comparison.winner]}».</p>
      <p>Первое обучение · {scoped(comparison).stats.start} — {scoped(comparison).dates[comparison.split-1]}.
        Выбранная история до {comparison.training?.end} · наблюдений {comparison.training?.count} · исключено {comparison.training?.excluded}.
        Валидация оценивает историческое качество.</p>
      {!!comparison.warnings?.length&&<ul className="notice">{comparison.warnings.map(w=><li key={w}>{w}</li>)}</ul>}
      <Table headers={['Модель','MAE','RMSE','MAPE, %','DA, %','Преимущество к наивной','Окно','Результат']}
        help={Object.fromEntries(Object.keys(keys).map(label=>[label,comparisonMetric(label)!]))}
        cellHelp={(i,label)=>comparisonMetric(label,i)}
        onRow={i=>setFocus(ranked[i].id)} marker={i=>modelColors[ranked[i].id]}
        rowStyle={i=>'model-row'+(ranked[i].id===comparison.winner?' model-winner':'')}
        rows={ranked.map(s=>[config.models[s.id],s.mae,s.rmse,s.mape,s.da,s.skill,
          (s.econometric?.members.length??0)>1?'Несколько окон':s.window??'Вся доступная история',
          s.id===comparison.winner?'Минимальная MAE':s.id==='naive'?'Базовая модель':'Рассчитано'])}/>
      {ranked.find(s=>s.id==='arima')?.econometric&&<details><summary>Расширенная диагностика ARIMA/SARIMA</summary>
        <EconomicDiagnostics setup={ranked.find(s=>s.id==='arima')!.econometric!}/></details>}
      <details><summary>Направление и запаздывание</summary>
        <p>e = факт − прогноз. Положительное среднее e соответствует занижению прогноза. ACF(1) рассчитана по отдельным горизонтам. Крупные изменения — ненулевые |факт − последнее наблюдение| от 90-го процентиля проверки.</p>
        <Table headers={['Модель','Шаг','MAE','DA, %','ACF(1)','Средняя ошибка по всем шагам','MAE крупных изменений']}
          rows={ranked.flatMap(s=>(s.horizon_da??[]).map((da,i)=>[config.models[s.id],i+1,s.horizon_mae?.[i],da,s.lag1?.[i],s.bias,s.large_mae]))}/>
        {ranked.some(s=>s.window_candidates?.length)&&<Table headers={['Модель','Внутреннее окно','Шагов','Внутренняя MAE']}
          rows={ranked.flatMap(s=>(s.window_candidates??[]).map(c=>[config.models[s.id],c.window??'Расширяющееся',c.horizon,c.mae]))}/>}
        {!!inspected?.large_count&&<div><h3>Крупные изменения · {config.models[inspected.id]}</h3>
          <Table headers={['Отсечение','Дата','Шаг','Изменение от отсечения','Ошибка']}
            rows={(inspected.validation??[]).filter(r=>r.last!=null&&r.actual!==r.last&&Math.abs(r.actual-r.last)>=(inspected.large_threshold??0))
              .sort((a,b)=>b.absolute-a.absolute).slice(0,12).map(r=>[r.origin,r.date,r.step,r.actual-r.last!,r.error])}/></div>}
      </details>
      {comparison.scores.some(s=>s.excluded)&&<details><summary>Неприменимые модели</summary>
        <Table headers={['Модель','Причина']} rows={comparison.scores.filter(s=>s.excluded).map(s=>[config.models[s.id],s.excluded])}/></details>}
      <p className="muted">MAPE не определяется при нулевых фактических значениях.</p>
      {comparison.scores.some(s=>s.warnings?.length)&&<ul className="notice">
        {comparison.scores.flatMap(s=>(s.warnings??[]).map(w=><li key={s.id+w}>{config.models[s.id]} · {w}</li>))}</ul>}
      <details><summary>Оценки на точках отсечения</summary>
        <Table headers={['Модель','Отсечение','Обучение','Оптимизация','SSE','α','β','γ','φ','ℓ₀','b₀','ℓₜ','bₜ','Сезон в конце']}
          rows={comparison.scores.flatMap(score=>(score.fits??[]).map(fit=>[
            config.models[score.id],fit.origin,fit.train,fit.optimization?.converged?
              fit.optimization.method+' · '+fit.optimization.iterations+' ит.':null,fit.sse,
            fit.params.alpha,fit.params.beta,fit.params.gamma,fit.params.phi,fit.initial.level,fit.initial.trend,
            fit.final.level,fit.final.trend,fit.final.seasonal?.map(fmt).join(', '),
          ]))}/>
      </details>
    </Panel>
    <details><summary>Расширенная диагностика</summary><Panel title="Сравнение ошибок" extra={<label>Метрика <select value={metric} onChange={e=>setMetric(e.target.value as typeof metric)}>
      {(['mae','rmse','mse','mape'] as const).map(key=><option key={key} value={key}>{key.toUpperCase()}</option>)}
    </select></label>}><Chart label="Ошибки прогнозирования по моделям" zoom={false}
      labels={comparison.scores.filter(s=>!s.excluded).map(s=>config.models[s.id])}
      series={[{name:metric.toUpperCase(),type:'bar',
        data:ranked.map(s=>({value:s[metric]??null,itemStyle:{color:modelColors[s.id]}}))}]}/></Panel></details>
    <Panel title="Прогнозы на проверочном периоде"><p className="muted">Пунктирная линия отмечает начало проверочного периода.</p>
      <ValidationChart key={JSON.stringify(comparison.key)} data={scoped(comparison)} comparison={comparison} names={config.models} focus={focus}/></Panel></>}</>;
  }else{
    content=audit?<Mathematics key={audit.id} result={audit} config={config} data={scoped(audit.comparison)} busy={!!busy} onModel={calculateModel}/>:
      <Panel><Empty forecast go={()=>go('forecast')}/></Panel>;
  }
  const descriptor=pages.find(([id])=>id===page)!;
  return <div className="shell">
    <aside className="sidebar">
      <a href="#overview" className="brand"><span className="brand-icon"><LineChart size={23}/></span>
        <span>TimeSeries<small>Analytics</small></span></a>
      <nav aria-label="Разделы приложения">{pages.map(([id,label,Icon])=><a href={'#'+id} key={id}
        aria-current={page===id?'page':undefined} onClick={e=>{e.preventDefault();go(id);}}><Icon size={18}/>{label}</a>)}</nav>
      <div className="side-footer"><Database size={16}/> <span>Анализ временных рядов</span></div>
    </aside>
    <div className="workspace">
      <header className="top"><span>{descriptor[1]}</span><div className="dataset" title={data?.name}><i className={data?'loaded':''}/>{data?.name??'Данные не загружены'}</div></header>
      <main>
        <div className="page-title"><h1>{page==='overview'?'TimeSeries Analytics':descriptor[1]}</h1><p>{descriptor[3]}</p></div>
        {busy&&<div role="status" className="notice"><div className="spinner"/>{busy}
          {browserMode&&lock.current&&<button onClick={()=>cancelClient()}>Отменить</button>}</div>}
        {browserMode&&data&&<div><button disabled={!!busy} onClick={()=>{
          clearClient();cancelClient();setData(null);setComparison(null);setResult(null);setAudit(null);setPreview(null);setApplied(null);go('overview');
        }}>Очистить данные</button></div>}
        {error&&<div role="alert" className="notice error">{error}</div>}
        {content}
      </main>
    </div>
  </div>;
}

createRoot(document.getElementById('root')!).render(<App/>);

