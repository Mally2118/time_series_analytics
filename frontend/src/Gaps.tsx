import {useState} from 'react';
import type {Gap,GapReport,Repair} from './types';
import {MetricHelp} from './MetricHelp';
import {definition,n} from './metricDefinitions';

export const methods:Record<string,string>={linear:'Линейная интерполяция',forward:'Последнее известное значение',manual:'Ручной ввод',range:'Непрерывный диапазон'};
export const calendarDate=(date:string)=>date.slice(0,10).split('-').reverse().join('.')+date.slice(10);
const exact=(value:number)=>String(value).replace('.',',');

export function repairHelp(g:Gap){
  const linear=g.method==='linear';
  return definition(methods[g.method],linear?'Доля пути между соседними фактами измеряется в календарных шагах.':
    g.method==='forward'?'Используется ближайший предыдущий факт.':'Оценка введена пользователем.',
    linear?String.raw`y_t=y_a+\frac{t-a}{b-a}(y_b-y_a)`:g.method==='forward'?'y_t=y_a':'y_t=x',
    g.value,[['a',g.a,g.left],['b',g.b,g.right],['t',g.date,g.value]],
    {substitution:linear?String.raw`${n(g.left)}+\frac{${g.step}}{${g.span}}(${n(g.right)}-(${n(g.left)}))=${n(g.value)}`:
      `y_t=${n(g.value)}`,limit:'Восстановленные точки исключаются из оценки точности.'});
}

export function GapReview({report,submit,cancel,busy}:{report:GapReport;submit:(repair:Repair)=>void;cancel:()=>void;busy:boolean}){
  const [choice,setChoice]=useState<Repair>({method:''});
  const [reviewed,setReviewed]=useState<{choice:Repair;previous:GapReport}>();
  const ready=reviewed?.choice===choice&&report!==reviewed.previous&&report.gaps[0].method===choice.method;
  const range=choice.method==='range';
  return <section>
    <h3>Пропущенные наблюдения</h3>
    <p>Предполагаемая частота · {report.frequency}. Ожидается {report.expected}, фактически {report.actual}, пропусков {report.gaps.length}.</p>
    <div className="fields">
      <label>Обработка пропусков<select value={choice.method} disabled={busy}
        onChange={e=>setChoice({method:e.target.value,start:report.ranges[0]?.[0],end:report.ranges[0]?.[1]})}>
        <option value="">Выберите способ</option>
        {Object.entries(methods).map(([id,name])=><option key={id} value={id} disabled={id==='range'&&!report.ranges.length}>{name}</option>)}
      </select></label>
      {range&&<>
        <label>Непрерывный участок<select disabled={busy} onChange={e=>{
          const [start,end]=report.ranges[Number(e.target.value)];setChoice({...choice,start,end});
        }}>{report.ranges.map(([a,b],i)=><option key={a} value={i}>{calendarDate(a)} — {calendarDate(b)}</option>)}</select></label>
        <label>От<input value={choice.start} disabled={busy} onChange={e=>setChoice({...choice,start:e.target.value})}/></label>
        <label>До<input value={choice.end} disabled={busy} onChange={e=>setChoice({...choice,end:e.target.value})}/></label>
      </>}
    </div>
    <div className="table-scroll" style={{maxHeight:340}}><table><thead><tr>
      <th>Пропущенная дата</th><th>Перед пропуском</th><th>После пропуска</th><th>Восстановленное значение</th>
    </tr></thead><tbody>{report.gaps.map(g=><tr key={g.date}>
      <td>{calendarDate(g.date)}</td><td>{calendarDate(g.a)} · {exact(g.left)}</td><td>{calendarDate(g.b)} · {exact(g.right)}</td>
      <td>{choice.method==='manual'&&!ready?<input aria-label={'Значение за '+g.date} disabled={busy} inputMode="decimal"
        value={choice.manual?.[g.date]??''} onChange={e=>setChoice({...choice,manual:{...choice.manual,[g.date]:e.target.value}})}/>:
        ready&&g.value!=null?<>{exact(g.value)} <MetricHelp help={repairHelp(g)}/></>:range?'Вне диапазона':'—'}</td>
    </tr>)}</tbody></table></div>
    {ready&&report.range&&<p>Выбрано {report.range[2]} наблюдений · {report.range[0]} — {report.range[1]}</p>}
    <div className="actions">
      {ready?<><button type="button" className="primary" disabled={busy} onClick={()=>submit({...choice,confirmed:true})}>Подтвердить подготовку</button>
        <button type="button" disabled={busy} onClick={()=>setReviewed(undefined)}>Изменить</button></>:
        <button className="primary" type="button" disabled={busy||!choice.method} onClick={()=>{setReviewed({choice,previous:report});submit(choice);}}>Предпросмотр</button>}
      <button type="button" disabled={busy} onClick={cancel}>Отменить загрузку</button>
    </div>
  </section>;
}
