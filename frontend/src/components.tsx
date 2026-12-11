import { useState } from 'react';
import type { ReactNode } from 'react';
import { ArrowDownToLine, FileUp, LineChart } from 'lucide-react';
import type { Cell, Dataset, Result } from './types';
import { fmt } from './types';
import { browserMode, downloadResult } from './client';

export function Panel({title,extra,children}:{title?:string;extra?:ReactNode;children:ReactNode}) {
  return <section className="panel">{(title||extra)&&<div className="panel-head"><h2>{title}</h2>{extra}</div>}{children}</section>;
}
export function Table({headers,rows,limit=20}:{headers:string[];rows:(Cell|undefined)[][];limit?:number}) {
  const [page,setPage]=useState(0);
  const pages=Math.max(1,Math.ceil(rows.length/limit));
  const index=Math.min(page,pages-1);
  return <><div className="table-scroll"><table><thead><tr>{headers.map(h=><th key={h}>{h}</th>)}</tr></thead>
    <tbody>{rows.slice(index*limit,(index+1)*limit).map((cells,i)=><tr key={i}>{cells.map((v,j)=><td key={j}>{fmt(v)}</td>)}</tr>)}</tbody></table></div>
    {pages>1&&<div className="pagination"><span>{index*limit+1}–{Math.min((index+1)*limit,rows.length)} из {rows.length}</span>
    <button disabled={index===0} onClick={()=>setPage(index-1)}>Назад</button>
    <button disabled={index+1===pages} onClick={()=>setPage(index+1)}>Далее</button></div>}</>;
}
export function Metrics({items}:{items:[string,Cell|undefined][]}) {
  return <div className="metrics">{items.map(([label,value])=><div className="metric" key={label}><span>{label}</span><strong>{fmt(value)}</strong></div>)}</div>;
}
export function SeriesMetrics({data}:{data:Dataset}) {
  const s=data.stats;
  return <Metrics items={[[ 'Наблюдения',s.count],['Частота',s.frequency],['Начало ряда',s.start],['Конец ряда',s.end]]}/>;
}
export function Empty({go,forecast=false}:{go:()=>void;forecast?:boolean}) {
  return <div className="empty"><div className="empty-icon">{forecast?<LineChart size={25}/>:<FileUp size={25}/>}</div>
    <h3>{forecast?'Постройте прогноз':'Загрузите временной ряд'}</h3>
    <p>{forecast?'После расчёта здесь появятся результаты для текущего ряда.':'Выберите файл с датами и значениями или загрузите демонстрационные данные.'}</p>
    <button className="primary" onClick={go}>{forecast?'Перейти к прогнозированию':'Перейти к загрузке'}</button>
  </div>;
}
export function ForecastTable({result}:{result:Result}) {
  const [exporting,setExporting]=useState(false);
  const [error,setError]=useState('');
  return <Panel title="Прогнозные значения" extra={<div className="actions">
    {['xlsx','csv'].map(kind=>browserMode?<button key={kind} disabled={exporting} onClick={async()=>{
      setExporting(true);setError('');
      try{await downloadResult(result,kind);}catch(e){setError(String(e));}finally{setExporting(false);}
    }}><ArrowDownToLine size={16}/> {kind==='xlsx'?'Excel':'CSV'}</button>:
      <a key={kind} className="button" href={'/api/export/'+result.id+'/'+kind} download><ArrowDownToLine size={16}/> {kind==='xlsx'?'Excel':'CSV'}</a>)}</div>}>
    {error&&<p role="alert">{error}</p>}
    <Table key={result.id} headers={['Дата','Точечный прогноз','Нижняя граница','Верхняя граница']}
      rows={result.forecast.map(r=>[r.date,r.point,r.lower,r.upper])}/>
  </Panel>;
}

