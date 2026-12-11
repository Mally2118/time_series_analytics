import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import type { FormEvent, ReactNode } from 'react';
import { Activity, BarChart3, BookOpen, Calculator, CalendarDays, Database, FileSpreadsheet, Gauge, LineChart, TrendingUp, UploadCloud } from 'lucide-react';
import '@fontsource-variable/manrope';
import 'katex/dist/katex.min.css';
import './style.css';
import { api, fmt, post } from './types';
import type { Comparison, Config, Dataset, Model, Preview, Result, Settings } from './types';
import { Chart, History, ValidationChart, line } from './charts';
import { Empty, ForecastTable, Metrics, Panel, SeriesMetrics, Table } from './components';
import { Mathematics, Methodology } from './maths';

declare const __GITHUB_PAGES__: boolean;

const pages = [
  ['overview','Обзор',Gauge,'Анализ и прогнозирование экономических временных рядов'],
  ['upload','Загрузка данных',UploadCloud,'Выберите исходную таблицу и проверьте структуру ряда'],
  ['analysis','Анализ временного ряда',Activity,'Описательная статистика, тренд и структура ряда'],
  ['forecast','Прогнозирование',TrendingUp,'Постройте прогноз и оцените неопределённость будущих значений'],
  ['compare','Сравнение моделей',BarChart3,'Точность многошагового прогноза на отложенной выборке'],
  ['math','Математические расчёты',Calculator,'Параметры, состояния модели и воспроизводимый расчёт прогноза'],
  ['method','Методология',BookOpen,'Формулы, статистические предпосылки и источники'],
] as const;
type Page=typeof pages[number][0];
const currentPage=():Page => pages.find(([id])=>'#'+id===location.hash)?.[0] ?? 'overview';

function App(){
  const [page,setPage]=useState<Page>(currentPage);
  const [config,setConfig]=useState<Config|null>(null);
  const [data,setData]=useState<Dataset|null>(null);
  const [preview,setPreview]=useState<Preview|null>(null);
  const [date,setDate]=useState('');
  const [value,setValue]=useState('');
  const [frequency,setFrequency]=useState('');
  const [comparison,setComparison]=useState<Comparison|null>(null);
  const [result,setResult]=useState<Result|null>(null);
  const [audit,setAudit]=useState<Result|null>(null);
  const [settings,setSettings]=useState<Settings>({horizon:1,confidence:.95,model:'auto',seed:42});
  const [busy,setBusy]=useState('');
  const [error,setError]=useState('');
  const [drag,setDrag]=useState(false);
  const lock=useRef(false);
  const picker=useRef<HTMLInputElement>(null);

  useEffect(()=>{
    api<Config>('/config').then(setConfig).catch(e=>setError(e.message));
    const sync=()=>{setPage(currentPage());setError('');};
    window.addEventListener('hashchange',sync);
    return ()=>window.removeEventListener('hashchange',sync);
  },[]);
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
    setData(next);setComparison(null);setResult(null);setAudit(null);
    setSettings({horizon:Math.max(1,Math.floor(next.stats.count/5)),confidence:.95,model:'auto',seed:42});
  };
  const demo=(key:string)=>run('Загрузка демонстрационных данных…',async()=>{
    accept(await api<Dataset>('/demo/'+key,post()));go('overview');
  });
  const displayPreview=(next:Preview)=>{
    setPreview(next);setDate(next.columns[0]??'');setValue(next.columns[1]??'');setFrequency('');
  };
  const upload=(file?:File)=>{
    if(!file)return;
    if(file.size>8*1024*1024){setError('Файл превышает 8 МБ.');return;}
    const body=new FormData();body.append('file',file);
    void run('Чтение файла…',async()=>{displayPreview(await api<Preview>('/upload',{method:'POST',body}));});
  };
  const confirm=(event:FormEvent)=>{
    event.preventDefault();
    void run('Проверка календарной сетки…',async()=>{
      accept(await api<Dataset>('/validate',post({sheet:preview!.sheet,date,value,frequency:frequency||null})));go('analysis');
    });
  };
  const build=(event:FormEvent)=>{
    event.preventDefault();
    void run('Обучение моделей и моделирование траекторий…',async()=>{
      const next=await api<Result>('/forecast',post(settings));
      setResult(next);setAudit(next);setComparison(next.comparison);
    });
  };
  const calculateModel=(model:Model)=>{
    if(model===result!.model){setAudit(result);return;}
    void run('Расчёт состояний и прогнозного интервала…',async()=>{
      const next=await api<Result>('/forecast',post({model,horizon:result!.horizon,confidence:result!.confidence,seed:result!.seed}));
      setAudit(next);
    });
  };
  const demoButtons = config?.demos.map((item,i)=>{
    const Icon=[TrendingUp,CalendarDays,Activity][i];
    return <button className="demo-button" key={item.id} disabled={!!busy} onClick={()=>void demo(item.id)}>
      <span className="demo-icon"><Icon size={20}/></span><span>{item.name}</span>
    </button>;
  });
  let content:ReactNode;
  if(page==='overview'){
    content=<>
      <section className="intro">
        <div><h2>Рабочее пространство</h2><p>Загрузите временной ряд, сравните эконометрические модели и получите прогноз с оценкой неопределённости.</p></div>
        <button className="primary" onClick={()=>go('upload')}><UploadCloud size={18}/> Загрузить данные</button>
      </section>
      {data&&<SeriesMetrics data={data}/>}
      {result&&config&&<Metrics items={[[ 'Модель',config.models[result.model]],['MAE на проверке',result.mae],
        ['Горизонт',result.horizon],['Уровень интервала',Math.round(result.confidence*100)+'%']]}/>}
      <Panel title="Динамика временного ряда">
        {data?<History data={data} result={result}/>:<Empty go={()=>go('upload')}/>}
      </Panel>
      <Panel title="Демонстрационные данные" extra={<span className="muted small">Синтетические наборы</span>}>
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
        <form onSubmit={confirm}>
          <div className="fields">
            {!!preview.sheets.length&&<label>Лист Excel<select value={preview.sheet??''} disabled={!!busy}
              onChange={e=>{const sheet=e.target.value;void run('Чтение листа…',async()=>displayPreview(await api<Preview>('/preview?sheet='+encodeURIComponent(sheet))));}}>
              {preview.sheets.map(s=><option key={s}>{s}</option>)}</select></label>}
            {!preview.issue&&<><label>Столбец дат<select value={date} onChange={e=>setDate(e.target.value)}>{preview.columns.map(c=><option key={c}>{c}</option>)}</select></label>
            <label>Столбец значений<select value={value} onChange={e=>setValue(e.target.value)}>{preview.columns.map(c=><option key={c}>{c}</option>)}</select></label>
            <label>Частота<select value={frequency} onChange={e=>setFrequency(e.target.value)}><option value="">Автоматически</option>
              {Object.entries(config?.frequencies??{}).map(([id,label])=><option value={id} key={id}>{label}</option>)}</select></label></>}
          </div>
          {preview.issue?<p role="alert">{preview.issue} Выберите другой лист.</p>:<Table headers={preview.columns} rows={preview.rows}/>}
          <p className="muted">Наблюдения будут отсортированы по дате. При пропусках, дубликатах или ошибочных значениях потребуется исправить файл.</p>
          <button className="primary" disabled={!!busy||!!preview.issue||date===value}>Подтвердить загрузку</button>
        </form>
      </Panel>}
      <Panel title="Демонстрационные данные" extra={<span className="muted small">Синтетические наборы</span>}><div className="demos">{demoButtons}</div></Panel>
    </>;
  }else if(page==='method'){
    content=<Methodology/>;
  }else if(!data||!config){
    content=<Panel><Empty go={()=>go('upload')}/></Panel>;
  }else if(page==='analysis'){
    const s=data.stats;
    content=<><SeriesMetrics data={data}/>
      <Panel title="Описательная статистика"><Metrics items={[[ 'Среднее',s.mean],['Медиана',s.median],['Минимум',s.min],
        ['Максимум',s.max],['Стандартное отклонение',s.std],['Выборочная дисперсия',s.variance],
        ['Абсолютное изменение',s.change],['Относительное изменение',s.relative==null?null:fmt(s.relative)+'%'],
        ['Возможный сезонный цикл',s.period],['Календарная сетка',s.freq]]}/>
        <p className="muted">Календарный цикл задаёт возможную длину сезона. Его наличие в данных оценивают по графикам и качеству прогноза.</p>
      </Panel>
      <Panel title="Исходный ряд и линейный тренд" extra={<span className="muted small">{fmt(data.slope)} за период</span>}><History data={data} trend/></Panel>
      {data.decomposition?<Panel title="Аддитивная декомпозиция">
        {([['trend','Тренд'],['seasonal','Сезонная составляющая'],['resid','Остатки']] as const).map(([key,title])=>
          <div key={key}><h3>{title}</h3><Chart labels={data.dates} series={[line(title,data.decomposition![key])]} label={title}/></div>)}
      </Panel>:<Panel title="Аддитивная декомпозиция"><p className="muted">Требуются заданный сезонный период и минимум два полных цикла.</p></Panel>}
      <Panel title="Автокорреляционная функция">{data.acf?<Chart label="Автокорреляции по лагам" labels={data.acf.map((_,i)=>i)}
        series={[{name:'ACF',type:'bar',data:data.acf}]} zoom={false}/>:<p>Для постоянного ряда автокорреляция не определена.</p>}</Panel>
    </>;
  }else if(page==='forecast'){
    content=<><Panel title="Параметры прогноза"><form onSubmit={build}>
      <div className="fields">
        <label>Горизонт, периодов<input type="number" min={1} max={config.maxHorizon} required value={Number.isNaN(settings.horizon)?'':settings.horizon}
          onChange={e=>setSettings({...settings,horizon:e.target.valueAsNumber})}/></label>
        <label>Уровень интервала<select value={settings.confidence} onChange={e=>setSettings({...settings,confidence:Number(e.target.value)})}>
          {[.8,.9,.95,.99].map(c=><option key={c} value={c}>{Math.round(c*100)}%</option>)}</select></label>
        <label>Модель<select value={settings.model} onChange={e=>setSettings({...settings,model:e.target.value as Settings['model']})}>
          <option value="auto">Автоматически по MAE</option>{Object.entries(config.models).map(([key,name])=><option key={key} value={key}>{name}</option>)}</select></label>
        <label>Начальное число<input type="number" min={0} max={4294967295} required value={Number.isNaN(settings.seed)?'':settings.seed}
          onChange={e=>setSettings({...settings,seed:e.target.valueAsNumber})}/></label>
      </div>
      <button className="primary" disabled={!!busy}><TrendingUp size={17}/> Построить прогноз</button>
    </form></Panel>
    {result&&<>
      <Panel title={'Прогноз · '+config.models[result.model]} extra={<span className="small muted">MAE {fmt(result.mae)} · {result.horizon} периодов</span>}>
        <p>{result.reason}</p><History data={data} result={result}/>
        <p className="muted">Полоса показывает неопределённость будущего наблюдения на каждом шаге. Фактическое покрытие зависит от свойств остатков модели.</p>
      </Panel><ForecastTable result={result}/>
    </>}</>;
  }else if(page==='compare'){
    content=comparison?<><Panel title="Проверочная выборка" extra={<span className="small muted">Отбор по MAE</span>}>
      <p>Первые {comparison.split} наблюдений использованы для обучения, следующие {data.stats.count-comparison.split} — для проверки. Лучший результат у модели «{config.models[comparison.winner]}».</p>
      <Table headers={['Модель','MAE','RMSE','MSE','MAPE, %','Результат']}
        rows={comparison.scores.map(s=>[config.models[s.id],s.mae,s.rmse,s.mse,s.mape,s.excluded??(s.id===comparison.winner?'Минимальная MAE':s.id==='naive'?'Базовая модель':'Рассчитано')])}/>
      <p className="muted">MAPE не определяется при нулевых фактических значениях.</p>
    </Panel>
    <Panel title="Сравнение ошибок"><Chart label="Ошибки прогнозирования по моделям" zoom={false}
      labels={comparison.scores.filter(s=>!s.excluded).map(s=>config.models[s.id])}
      series={(['mae','rmse','mse','mape'] as const).map(k=>({name:k.toUpperCase(),type:'bar',
        data:comparison.scores.filter(s=>!s.excluded).map(s=>s[k]??null)}))}/></Panel>
    <Panel title="Прогнозы на проверочном периоде"><p className="muted">Пунктирная линия отмечает начало проверочного периода.</p>
      <ValidationChart data={data} comparison={comparison} names={config.models}/></Panel></>:
      <Panel title="Сравнение применимых моделей"><p>Модели обучаются на первых 80% ряда и проверяются на оставшихся наблюдениях.</p>
        <button className="primary" disabled={!!busy} onClick={()=>void run('Сравнение моделей…',async()=>setComparison(await api<Comparison>('/compare',post())))}>
          Сравнить модели</button></Panel>;
  }else{
    content=audit?<Mathematics key={audit.id} result={audit} config={config} busy={!!busy} onModel={calculateModel}/>:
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
        {busy&&<div role="status" className="notice"><div className="spinner"/>{busy}</div>}
        {error&&<div role="alert" className="notice error">{error}</div>}
        {content}
      </main>
    </div>
  </div>;
}

function PagesPreview(){
  return <main>
    <div className="page-title"><h1>TimeSeries Analytics</h1><p>Анализ и прогнозирование экономических временных рядов</p></div>
    <Panel title="Запуск приложения">
      <p>На GitHub Pages доступна методология проекта. Для загрузки данных, анализа и построения прогнозов запустите приложение с FastAPI по инструкции в README.</p>
      <p><a href="https://github.com/Mally2118/time_series_analytics#readme">Исходный код и инструкция запуска</a></p>
    </Panel>
    <Methodology/>
  </main>;
}

createRoot(document.getElementById('root')!).render(__GITHUB_PAGES__?<PagesPreview/>:<App/>);

