import { useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { init, use } from 'echarts/core';
import type { EChartsCoreOption } from 'echarts/core';
import { LineChart, BarChart } from 'echarts/charts';
import { GridComponent, LegendComponent, LegendScrollComponent, TooltipComponent, ToolboxComponent, DataZoomComponent, MarkLineComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { Download } from 'lucide-react';
import type { Comparison, Dataset, Model, Result, ValidationRow } from './types';
import { chartNumber as short } from './types';
import {methods,calendarDate} from './Gaps';
const repairedName='Восстановлено';
function restoredMarkers(data:Dataset){
  const gaps=new Map(data.repairs?.map(g=>[g.date,g.value]));
  return line(repairedName,data.dates.map(date=>gaps.get(date)??null),{
    symbol:'diamond',symbolSize:13,showSymbol:true,showAllSymbol:true,z:8,
    lineStyle:{opacity:0},itemStyle:{color:'#c36117',borderColor:'#fff',borderWidth:1}
  });
}
export const modelColors:Record<Model,string>={naive:'#008581',ses:'#ba394f',holt:'#ba641d',
  damped_holt:'#397531',winters:'#803bba',arima:'#434b59',ensemble:'#9f6319'};
const modelStyle=(model:Model)=>({id:model,triggerLineEvent:true,itemStyle:{color:modelColors[model]},
  symbol:({naive:'circle',ses:'rect',holt:'triangle',damped_holt:'diamond',winters:'roundRect',arima:'pin',ensemble:'diamond'})[model],
  lineStyle:{color:modelColors[model],type:({naive:'dotted',ses:'solid',holt:'dashed',
    damped_holt:'solid',winters:'dashed',arima:'solid',ensemble:'dashed'})[model],width:2},
  emphasis:{focus:'series',lineStyle:{width:4},scale:true}});

use([LineChart,BarChart,GridComponent,LegendComponent,LegendScrollComponent,TooltipComponent,ToolboxComponent,DataZoomComponent,MarkLineComponent,CanvasRenderer]);
const colors = ['#264fdd','#07a296','#ca7733','#803bba','#a94653','#526e27','#54647a'];
export const line = (name:string, data:(number|null)[], extra:object = {}) =>
  ({name, data,type:'line',showSymbol:data.filter(v=>v!=null).length < 2,lineStyle:{width:2},...extra});
const boundary = (date:string) => ({silent:true,symbol:'none',label:{show:false},
  lineStyle:{color:'#7686a2',type:'dashed'},data:[{xAxis:date}]});

type TipItem = {axisValue:string|number;seriesName:string;value:number|null;color?:string};
const display = (value:number, full:boolean) => full ? String(value) : short.format(value);
const escapeTip = (value:string) => value.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');

export function Chart({labels, series, label, zoom = true, legend, calendar, units, validation, band, future, forecastName, controls,
  tooltipModel, forecastComparison=false,repairs}:{
  repairs?:Dataset['repairs'];
  labels:(string|number)[];series:object[];label:string;zoom?:boolean;legend?:string[];
  calendar?:string[];units?:string;validation?:Map<string,Map<string,ValidationRow>>;band?:[string,string];
  future?:Result['forecast'];forecastName?:string;controls?:ReactNode;tooltipModel?:string;forecastComparison?:boolean;
}) {
  const block=useRef<HTMLDivElement>(null);
  const element = useRef<HTMLDivElement>(null);
  const chart = useRef<ReturnType<typeof init>|null>(null);
  const [from,setFrom]=useState('');
  const [to,setTo]=useState('');
  const [rangeError,setRangeError]=useState('');
  const [full,setFull]=useState(false);
  const [minY,setMinY]=useState('');
  const [maxY,setMaxY]=useState('');
  const [expanded,setExpanded]=useState(false);
  const precision=useRef(false);
  const hovered=useRef('');
  useEffect(()=>{
    const node=element.current!;
    const instance=init(node);
    chart.current=instance;
    const observer=new ResizeObserver(()=>instance.resize());
    observer.observe(node);
    return ()=>{observer.disconnect();instance.dispose();chart.current=null;};
  },[]);
  useEffect(()=>{
    const option:EChartsCoreOption={
      animation:false,color:colors,textStyle:{fontFamily:'Manrope Variable, sans-serif',color:'#55647e'},
      grid:{left:66,right:calendar?52:24,top:49,bottom:zoom?74:45},
      legend:{top:8,left:0,right:70,type:'scroll',data:legend,itemWidth:16,itemHeight:8,textStyle:{color:'#43516a'}},
      tooltip:{trigger:'axis',renderMode:'html',confine:true,className:'chart-tooltip',formatter:(items:TipItem[])=>{
        const date=String(items[0]?.axisValue??'');
        const number=(value:number)=>display(value,precision.current);
        const suffix=units?' '+units:'';
        const repair=repairs?.find(g=>g.date===date);
        if(repair&&repair.value!=null){
          const sources=repair.method==='manual'?'Введено пользователем':
            calendarDate(repair.a)+' · '+number(repair.left)+(repair.method==='linear'?
              ' → '+calendarDate(repair.b)+' · '+number(repair.right):'');
          return [calendarDate(date),'Восстановлено · '+number(repair.value)+suffix,methods[repair.method],sources].map(escapeTip).join('<br>');
        }
        if(forecastComparison){
          const entries=items.flatMap(item=>{
            const row=validation?.get(item.seriesName)?.get(date);
            return row&&typeof item.value==='number'?[{item,row}]:[];
          });
          const actual=entries[0]?.row.actual??items.find(item=>item.seriesName==='Фактические значения')?.value;
          const selected=entries.find(({item})=>item.seriesName===hovered.current)??entries.find(({item})=>item.seriesName===tooltipModel);
          const rows=tooltipModel?(selected?[selected]:[]):entries;
          const html=rows.map(({item,row})=>{
            const color=typeof item.color==='string'&&/^#[a-f0-9]{6}$/i.test(item.color)?item.color:'#434b59';
            return '<tr><td><span class="model-dot" style="background:'+color+'"></span>'+escapeTip(item.seriesName)+'</td><td>'+
              number(row.point)+'</td><td>'+number(row.error)+'</td></tr>';
          }).join('');
          return '<strong>'+escapeTip(date)+'</strong><div>Факт: '+(actual==null?'—':escapeTip(number(actual)+suffix))+'</div>'+
            (rows.length?'<div>Построен '+escapeTip(rows[0].row.origin??'—')+
              ' · последний факт '+escapeTip(rows[0].row.last==null?'—':number(rows[0].row.last)+suffix)+
              '</div><table><thead><tr><th>Модель</th><th>Прогноз</th><th>Ошибка</th></tr></thead><tbody>'+html+'</tbody></table>':'');
        }
        const forecast=future?.find(row=>row.date===date);
        return [date,...items.flatMap(item=>{
          if(band?.includes(item.seriesName)){
            return item.seriesName===band[1]&&forecast
              ? [item.seriesName+'  '+number(forecast.lower)+' … '+number(forecast.upper)+suffix] : [];
          }
          if(item.seriesName===forecastName&&!forecast)return [];
          if(typeof item.value!=='number')return [];
          const row=validation?.get(item.seriesName)?.get(date);
          if(!row)return [item.seriesName+'  '+number(item.value)+suffix];
          const relative=100*(row.absolute/Math.abs(row.actual));
          return [item.seriesName+(row.origin?' · отсечение '+row.origin:'')+(row.step?' · шаг '+row.step:''),
            '  Факт '+number(row.actual)+suffix+' · прогноз '+number(row.point)+suffix,
            '  Ошибка '+number(row.error)+suffix+' · |ошибка| '+number(row.absolute)+suffix+
              ' · относительная '+(!Number.isFinite(relative)?'—':number(relative)+'%')];
        })].map(escapeTip).join('<br>');
      }},
      toolbox:{top:0,right:0,feature:zoom&&!calendar?{restore:{title:'Сбросить масштаб'}}:{}},
      xAxis:{type:'category',data:labels,axisLabel:{hideOverlap:true,color:'#63728a'},axisLine:{lineStyle:{color:'#dce3ee'}}},
      yAxis:{type:'value',scale:true,axisLabel:{color:'#63728a',formatter:(v:number)=>String(v)},splitLine:{lineStyle:{color:'#edf0f5'}}},
      dataZoom:zoom?[
        {id:'time',type:'inside',xAxisIndex:0,filterMode:'filter',zoomOnMouseWheel:'ctrl',moveOnMouseMove:true},
        {id:'range',type:'slider',xAxisIndex:0,filterMode:'filter',height:18,bottom:12,showDetail:false,brushSelect:true},
        ...(calendar?[{id:'vertical',type:'slider',orient:'vertical',yAxisIndex:0,filterMode:'none',
          width:16,right:8,showDetail:false,brushSelect:false}]:[]),
      ]:[],
      series
    };
    const instance=chart.current!;
    instance.setOption(option,{replaceMerge:['series']});
    if(band){
      const onLegend=(event:unknown)=>{
        const {name,selected}=event as {name:string;selected:Record<string,boolean>};
        if(name===band[1])instance.dispatchAction({type:selected[band[1]]?'legendSelect':'legendUnSelect',name:band[0]});
      };
      instance.on('legendselectchanged',onLegend);
      return ()=>{instance.off('legendselectchanged',onLegend);};
    }
  },[labels,series,zoom,legend,calendar,units,validation,band,future,forecastName,tooltipModel,forecastComparison,repairs]);
  useEffect(()=>{
    const instance=chart.current!;
    const mark=(event:unknown)=>{hovered.current=(event as {seriesName?:string}).seriesName??'';};
    const clear=()=>{hovered.current='';};
    instance.on('mouseover','series',mark);
    instance.on('globalout',clear);
    return ()=>{instance.off('mouseover',mark);instance.off('globalout',clear);};
  },[]);
  useEffect(()=>{
    const min=minY===''?null:Number(minY), max=maxY===''?null:Number(maxY);
    if((min!=null&&!Number.isFinite(min))||(max!=null&&!Number.isFinite(max))||
       (min!=null&&max!=null&&min>=max))return;
    chart.current?.setOption({yAxis:{min,max}});
  },[minY,maxY]);
  useEffect(()=>{
    const update=()=>setExpanded(document.fullscreenElement===block.current);
    document.addEventListener('fullscreenchange',update);
    return ()=>document.removeEventListener('fullscreenchange',update);
  },[]);
  useEffect(()=>{
    if(!calendar)return;
    const instance=chart.current!;
    let previous='';
    const resetOnDateZoom=()=>{
      const zooms=instance.getOption().dataZoom as {id:string;start:number;end:number}[]|undefined;
      const horizontal=zooms?.find(option=>option.id==='time');
      if(!horizontal)return;
      const current=horizontal.start+':'+horizontal.end;
      if(previous===current)return;
      previous=current;
      if(zooms?.some(option=>option.id==='vertical'&&(option.start!==0||option.end!==100))){
        instance.dispatchAction({type:'dataZoom',dataZoomId:'vertical',start:0,end:100},{silent:true});
      }
    };
    resetOnDateZoom();
    instance.on('datazoom',resetOnDateZoom);
    return ()=>{instance.off('datazoom',resetOnDateZoom);};
  },[Boolean(calendar)]);
  const resetY=()=>{
    setMinY('');setMaxY('');
    chart.current?.dispatchAction({type:'dataZoom',dataZoomId:'vertical',start:0,end:100});
  };
  const range=(start:string,end:string,resetVertical=true)=>{
    if(!calendar?.length)return;
    if(start&&end&&start>end){
      setRangeError('Начальная дата должна быть не позже конечной.');
      return;
    }
    const a=calendar.findIndex(date=>date.slice(0,10)>=start);
    const after=end?calendar.findIndex(date=>date.slice(0,10)>end):-1;
    const b=after<0?calendar.length-1:after-1;
    if(a>=0&&b>=a){
      setRangeError('');
      if(resetVertical)chart.current?.dispatchAction({type:'dataZoom',dataZoomId:'vertical',start:0,end:100});
      chart.current?.dispatchAction({type:'dataZoom',dataZoomId:'time',startValue:a,endValue:b});
    }else setRangeError('В выбранном диапазоне нет наблюдений.');
  };
  const recent=(years:number)=>{
    const end=calendar!.at(-1)!.slice(0,10);
    const date=new Date(end+'T00:00:00Z');
    const month=date.getUTCMonth();
    date.setUTCFullYear(date.getUTCFullYear()-years);
    if(date.getUTCMonth()!==month)date.setUTCDate(0);
    const start=date.toISOString().slice(0,10);
    setFrom(start);setTo(end);range(start,end);
  };
  const save=()=>{
    const url=chart.current?.getDataURL({type:'png',pixelRatio:2,backgroundColor:'#fff',excludeComponents:['toolbox']});
    if(url){
      const link=document.createElement('a');
      link.href=url;link.download='timeseries.png';link.click();
    }
  };
  return <div ref={block} className="chart-block">
    {controls}
    {calendar&&<div className="chart-controls">
      <label>Начальная дата<input type="date" value={from} max={to||undefined} onChange={e=>{setFrom(e.target.value);range(e.target.value,to);}}/></label>
      <label>Конечная дата<input type="date" value={to} min={from||undefined} onChange={e=>{setTo(e.target.value);range(from,e.target.value);}}/></label>
      {future?.length?<>
        <button type="button" onClick={()=>{const start=future[0].date.slice(0,10);setFrom(start);setTo('');range(start,'');}}>Только прогноз</button>
        {[12,24,60].map(n=><button type="button" key={n} onClick={()=>{
          const start=calendar[Math.max(0,calendar.length-future.length-n)].slice(0,10);
          setFrom(start);setTo('');range(start,'');
        }}>Последние {n} + прогноз</button>)}
      </>:[1,3,5,10].map(years=><button type="button" key={years} onClick={()=>recent(years)}>{years} {years===1?'год':years<5?'года':'лет'}</button>)}
      <button type="button" onClick={()=>{setFrom('');setTo('');range('','',false);}}>Весь период</button>
      <button type="button" onClick={()=>{setFrom('');setTo('');resetY();range('','');}}>Сбросить масштаб</button>
      {(future?.length||forecastComparison)?<>
        <label>Минимум Y<input type="number" step="any" value={minY} onChange={e=>setMinY(e.target.value)}/></label>
        <label>Максимум Y<input type="number" step="any" value={maxY} onChange={e=>setMaxY(e.target.value)}/></label>
        <button type="button" onClick={resetY}>Автомасштаб Y</button>
        <button type="button" onClick={()=>void (expanded?document.exitFullscreen():block.current?.requestFullscreen())}>
          {expanded?'Свернуть график':'Развернуть график'}
        </button>
      </>:null}
      <label className="chart-precision"><input type="checkbox" checked={full} onChange={e=>{precision.current=e.target.checked;setFull(e.target.checked);}}/> Полная точность</label>
    </div>}
    {future?.length?<p className="muted small">Ctrl + колесо меняет масштаб времени. Перетаскивайте график или выделите диапазон на нижнем ползунке. Правый ползунок управляет осью Y.</p>:null}
    {rangeError&&<p role="status" className="muted small">{rangeError}</p>}
    <button className="chart-download" aria-label="Сохранить график в PNG" title="Сохранить график в PNG" onClick={save}><Download size={15}/></button>
    <div ref={element} className="chart" role="img" aria-label={label}/>
  </div>;
}

export function History({data,result,trend=false,modelName}:{data:Dataset;result?:Result|null;trend?:boolean;modelName?:string}) {
  const [mode,setMode]=useState('point');
  const future=result?.forecast ?? [];
  const labels=[...data.dates,...future.map(row=>row.date)];
  const pad=Array<number|null>(data.dates.length).fill(null);
  const forecastName=modelName?'Прогноз · '+modelName:'Прогноз';
  const series:object[]=[line('История', data.values, {sampling:'minmax',...(result ? {markLine:boundary(data.dates.at(-1)!)}:{})})];
  const growth=useMemo(()=>{
    if(!trend || !data.values.every(v=>v>0)) return null;
    const logs=data.values.map(Math.log);
    const mid=(logs.length-1)/2;
    const mean=logs.reduce((a,b)=>a+b,0)/logs.length;
    const rate=logs.reduce((s,v,i)=>s+(i-mid)*(v-mean),0)/logs.reduce((s,_,i)=>s+(i-mid)**2,0);
    const curve=logs.map((_,i)=>Math.exp(mean+rate*(i-mid)));
    if(!curve.every(v=>Number.isFinite(v)&&v>0)) return null;
    const mae=(fit:number[])=>fit.reduce((s,v,i)=>s+Math.abs(v-data.values[i]),0)/fit.length;
    return {curve,rate,expError:mae(curve),linearError:mae(data.trend)};
  },[trend,data]);
  if(trend) series.push(line('Линейный тренд',data.trend,{lineStyle:{type:'dashed'}}));
  if(growth) series.push(line('Экспоненциальный тренд',growth.curve,{lineStyle:{type:'dotted',width:3}}));
  if(future.length){
    const beforeBoundary=pad.slice(1);
    const lower=[...pad,...future.map(row=>row.lower)];
    const upper=[...pad,...future.map(row=>row.upper)];
    const width=[...pad,...future.map(row=>row.upper-row.lower)];
    if(mode==='band'){
      const style={stack:'band',stackStrategy:'all',lineStyle:{color:'#7998de',width:1},showSymbol:true,symbolSize:3,z:2};
      series.push(line('Нижняя граница',lower,style));
      series.push(line('Интервал',width,{...style,itemStyle:{color:'#7998de'},areaStyle:{color:'#aec8ff',opacity:.15}}));
    }
    if(mode==='lines'){
      const style={lineStyle:{color:'#7998de',type:'dashed',width:1},showSymbol:true,symbolSize:3};
      series.push(line('Нижняя граница',lower,style),line('Верхняя граница',upper,style));
    }
    series.push(line(forecastName,[...beforeBoundary,data.values.at(-1)!,...future.map(row=>row.point)],
      {lineStyle:{color:'#178451',type:'dashed',width:2.5},itemStyle:{color:'#178451'},showSymbol:true,symbolSize:5,z:5}));
  }
  if(data.repairs?.length)series.push(restoredMarkers(data));
  const legend=['История',...(data.repairs?.length?[repairedName]:[]),...(trend?['Линейный тренд']:[]),
    ...(growth?['Экспоненциальный тренд']:[]),...(result?[forecastName]:[]),...(mode==='band'?['Интервал']:mode==='lines'?['Нижняя граница','Верхняя граница']:[])];
  return <Chart labels={labels} calendar={labels} series={series} legend={legend} units={data.units} future={future} forecastName={forecastName} repairs={data.repairs}
    band={mode==='band'?['Нижняя граница','Интервал']:undefined}
    controls={growth?<p className="muted small">Экспоненциальный тренд по логарифмам ряда даёт изменение {short.format(100*Math.expm1(growth.rate))}% за период.
      Средняя ошибка описания истории для экспоненты {short.format(growth.expError)}, для прямой {short.format(growth.linearError)}.
      Точность прогноза проверяется отдельно.</p>:result&&<div className="fields"><label>Режим прогноза<select aria-label="Режим прогноза" value={mode} onChange={e=>setMode(e.target.value)}>
      <option value="point">Точечный прогноз</option><option value="band">Прогноз с интервалом</option>
      <option value="lines">Прогноз с линиями границ</option>
    </select></label></div>}
    label="График истории и прогноза"/>;
}

export function ValidationChart({data,comparison,names,focus}:{data:Dataset;comparison:Comparison;names:Record<string,string>;focus?:Model}) {
  const [mode,setMode]=useState('best');
  const [selected,setSelected]=useState(comparison.winner);
  const [chosen,setChosen]=useState<Model[]>([comparison.winner]);
  const [singleTip,setSingleTip]=useState(false);
  useEffect(()=>{if(focus){setSelected(focus);setChosen([focus]);setMode('selected');}},[focus]);
  const [step,setStep]=useState(1);
  const rolling=comparison.mode==='rolling'||comparison.mode==='walk';
  const oneStep=comparison.mode==='walk'&&comparison.horizon===1;
  useEffect(()=>setStep(1),[comparison]);
  const scores=useMemo(()=>comparison.scores.filter(score=>score.validation),[comparison]);
  const selection=scores.find(score=>score.id===selected)??scores.find(score=>score.id===comparison.winner)!;
  const byModel=useMemo(()=>new Map(scores.map(score=>[names[score.id],
    new Map(score.validation!.filter(row=>!rolling||row.step===step).map(row=>[row.date,row]))])),[scores,names,rolling,step]);
  const plotted=(chosen:typeof scores, metric:'point'|'error'|'absolute')=>{
    const series=chosen.map(score=>line(names[score.id],
      data.dates.map(date=>byModel.get(names[score.id])?.get(date)?.[metric]??null),
      {...modelStyle(score.id),connectNulls:false,showSymbol:rolling&&!oneStep,symbolSize:7,...(!rolling||oneStep?{sampling:'minmax'}:{})}));
    if(metric==='point')series.unshift(line('Фактические значения',data.values,
      {sampling:'minmax',markLine:boundary(data.dates[comparison.split])}));
    if(metric==='point'&&data.repairs?.length)series.push(restoredMarkers(data));
    return series;
  };
  const timeChart=(chosen:typeof scores, metric:'point'|'error'|'absolute',label:string)=>
    <Chart key={metric}
      calendar={data.dates} labels={data.dates} label={label} repairs={metric==='point'?data.repairs:undefined}
      series={plotted(chosen,metric)} validation={byModel} units={data.units} forecastComparison={metric==='point'}
      tooltipModel={singleTip?names[selection.id]:undefined}/>;
  const errors=selection.validation!.map(r=>r.error);
  const min=errors.reduce((a,b)=>Math.min(a,b),Infinity);
  const max=errors.reduce((a,b)=>Math.max(a,b),-Infinity);
  const bins=Array<number>(min===max?1:20).fill(0);
  const width=(max-min)/bins.length;
  for(const error of errors)bins[width?Math.min(bins.length-1,Math.floor((error-min)/width)):0]++;
  return <>
    <div className="fields">
      <label>Режим графика<select value={mode} onChange={e=>setMode(e.target.value)}>
        <option value="all">Все модели</option><option value="best">Лучшая модель и факт</option>
        <option value="selected">Выбранные модели и факт</option>
        <option value="errors">Графики ошибок</option>
      </select></label>
      {(mode==='selected'||mode==='errors'||singleTip)&&<label>Модель на графике<select value={selection.id}
        onChange={e=>{const model=e.target.value as Model;setSelected(model);if(mode==='selected')setChosen([model]);}}>
        {scores.map(score=><option key={score.id} value={score.id}>{names[score.id]}</option>)}
      </select></label>}
      {mode!=='errors'&&<label>Подсказка<select value={singleTip?'single':'all'} onChange={e=>setSingleTip(e.target.value==='single')}>
        <option value="all">Все видимые модели</option><option value="single">Только выбранная модель</option>
      </select></label>}
      {rolling&&(comparison.horizon??1)>1&&<label>Шаг прогноза на графике<select value={step} onChange={e=>setStep(Number(e.target.value))}>
        {Array.from({length:comparison.horizon!},(_,i)=><option key={i} value={i+1}>{i+1}</option>)}
      </select></label>}
    </div>
    {rolling&&<p className="muted">{comparison.mode==='walk'?'Последовательная проверка. Между отсечениями модель получает новые наблюдения. ':''}
      Каждая точка построена на выбранный шаг из отдельной точки отсечения.</p>}
    {mode==='selected'&&<div className="actions">{scores.map(score=><label key={score.id}>
      <input type="checkbox" checked={chosen.includes(score.id)} onChange={e=>setChosen(e.target.checked?[...chosen,score.id]:chosen.filter(id=>id!==score.id))}/>
      <span className="model-dot" style={{background:modelColors[score.id]}}/>{names[score.id]}</label>)}</div>}
    {mode==='errors'?<>
      <h3>Ошибка по времени · факт − прогноз</h3>{timeChart([selection],'error','Ошибка по времени')}
      <h3>Абсолютная ошибка по времени</h3>{timeChart([selection],'absolute','Абсолютная ошибка по времени')}
      <h3>Распределение ошибок по всем прогнозам</h3>
      <Chart label="Распределение ошибок" zoom={false} labels={bins.map((_,i)=>width?
        short.format(min+i*width)+' … '+short.format(min+(i+1)*width):short.format(min))}
        series={[{type:'bar',name:'Частота',data:bins}]}/>
      {rolling&&<><h3>MAE по прогнозным горизонтам</h3><Chart label="MAE по прогнозным горизонтам"
        labels={selection.horizon_mae!.map((_,i)=>i+1)}
        series={scores.map(s=>line(names[s.id],s.horizon_mae!,modelStyle(s.id)))} units={data.units}/></>}
    </>:timeChart(mode==='all'?scores:mode==='best'?scores.filter(s=>s.id===comparison.winner):scores.filter(s=>chosen.includes(s.id)),
      'point','Прогнозы на проверочном периоде')}
  </>;
}

