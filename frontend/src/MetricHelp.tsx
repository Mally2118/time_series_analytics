import { useId,useRef,useState } from 'react';
import { createPortal } from 'react-dom';
import { CircleHelp, X } from 'lucide-react';
import katex from 'katex';
import type { Help } from './metricDefinitions';
import { fmt } from './types';
import { Table } from './components';

function MathText({latex}:{latex:string}){
  return <div className="formula" dangerouslySetInnerHTML={{__html:katex.renderToString(latex,{displayMode:true,throwOnError:true})}}/>;
}
function CalculationTable({table}:{table:NonNullable<Help['table']>}){
  const [expanded,setExpanded]=useState(false);
  return <details onToggle={e=>setExpanded(e.currentTarget.open)}><summary>Промежуточные вычисления</summary>
    {expanded&&<Table {...(typeof table==='function'?table():table)}/>}
  </details>;
}
export function MetricHelp({help}:{help?:Help}){
  const dialog=useRef<HTMLDialogElement>(null);
  const trigger=useRef<HTMLButtonElement>(null);
  const id=useId();
  const [open,setOpen]=useState(false);
  if(!help)return null;
  return <>
    <button ref={trigger} className="metric-help" type="button" title="Как рассчитывается показатель?"
      aria-label={'Как рассчитывается показатель? '+help.title} aria-haspopup="dialog" aria-expanded={open}
      onClick={()=>{dialog.current?.showModal();setOpen(true);}}><CircleHelp size={15}/></button>
    {createPortal(<dialog ref={dialog} className="metric-dialog" aria-labelledby={id}
      onClose={()=>{setOpen(false);trigger.current?.focus();}}
      onClick={e=>{if(e.target===e.currentTarget)dialog.current?.close();}}>
      {open&&<article>
        <header><h2 id={id}>{help.title}</h2><button autoFocus type="button" aria-label="Закрыть пояснение"
          onClick={()=>dialog.current?.close()}><X size={18}/></button></header>
        <h3>Что означает показатель</h3><p>{help.meaning}</p>
        <h3>Формула расчёта</h3><MathText latex={help.formula}/>
        <h3>Обозначения</h3><Table headers={['Обозначение','Описание','Значение для текущего ряда']} rows={help.vars}/>
        <h3>Источник данных</h3><p>{help.source}</p>
        <h3>Подстановка значений</h3>
        {help.substitution?<MathText latex={help.substitution}/>:<p>{help.unavailable??'Выберите строку таблицы или выполните расчёт, чтобы получить численную подстановку.'}</p>}
        <h3>Результат</h3><p className="metric-result">{help.value==null?help.unavailable??'Значение недоступно для текущего расчёта.':fmt(help.value)}</p>
        <h3>Интерпретация</h3><p>{help.interpretation??help.meaning}</p>
        {help.limit&&<><h3>Ограничения</h3><p>{help.limit}</p></>}
        {help.table&&<CalculationTable table={help.table}/>}
      </article>}
    </dialog>,document.body)}
  </>;
}

