import { useEffect, useRef } from 'react';
import { init, use } from 'echarts/core';
import type { EChartsCoreOption } from 'echarts/core';
import { LineChart, BarChart } from 'echarts/charts';
import { GridComponent, LegendComponent, LegendScrollComponent, TooltipComponent, ToolboxComponent, DataZoomComponent, MarkLineComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { Download } from 'lucide-react';
import type { Comparison, Dataset, Result } from './types';

use([LineChart,BarChart,GridComponent,LegendComponent,LegendScrollComponent,TooltipComponent,ToolboxComponent,DataZoomComponent,MarkLineComponent,CanvasRenderer]);
const colors = ['#264fdd','#07a296','#ca7733','#803bba'];
export const line = (name:string, data:(number|null)[], extra:object = {}) =>
  ({name, data,type:'line',showSymbol:data.filter(v=>v!=null).length < 2,lineStyle:{width:2},...extra});
const boundary = (date:string) => ({silent:true,symbol:'none',label:{show:false},
  lineStyle:{color:'#7686a2',type:'dashed'},data:[{xAxis:date}]});

export function Chart({labels, series, label, zoom = true, legend}:{labels:(string|number)[];series:object[];label:string;zoom?:boolean;legend?:string[]}) {
  const element = useRef<HTMLDivElement>(null);
  const chart = useRef<ReturnType<typeof init>|null>(null);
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
      grid:{left:66,right:24,top:49,bottom:zoom?74:45},
      legend:{top:8,left:0,right:70,type:'scroll',data:legend,itemWidth:16,itemHeight:8,textStyle:{color:'#43516a'}},
      tooltip:{trigger:'axis',renderMode:'richText',confine:true},
      toolbox:{top:0,right:0,feature:zoom?{restore:{title:'Сбросить масштаб'}}:{}},
      xAxis:{type:'category',data:labels,axisLabel:{hideOverlap:true,color:'#63728a'},axisLine:{lineStyle:{color:'#dce3ee'}}},
      yAxis:{type:'value',scale:true,axisLabel:{color:'#63728a'},splitLine:{lineStyle:{color:'#edf0f5'}}},
      dataZoom:zoom?[{type:'inside'},{type:'slider',height:18,bottom:12,showDetail:false,brushSelect:false}]:[],
      series
    };
    chart.current?.setOption(option,true);
  },[labels,series,zoom,legend]);
  const save=()=>{
    const url=chart.current?.getDataURL({type:'png',pixelRatio:2,backgroundColor:'#fff',excludeComponents:['toolbox']});
    if(url){
      const link=document.createElement('a');
      link.href=url;link.download='timeseries.png';link.click();
    }
  };
  return <div className="chart-block">
    <button className="chart-download" aria-label="Сохранить график в PNG" title="Сохранить график в PNG" onClick={save}><Download size={15}/></button>
    <div ref={element} className="chart" role="img" aria-label={label}/>
  </div>;
}

export function History({data,result,trend=false}:{data:Dataset;result?:Result|null;trend?:boolean}) {
  const future=result?.forecast ?? [];
  const labels=[...data.dates,...future.map(row=>row.date)];
  const pad=Array<number|null>(data.dates.length).fill(null);
  const series:object[]=[line('История', data.values, result ? {markLine:boundary(data.dates.at(-1)!)}:{})];
  if(trend) series.push(line('Линейный тренд',data.trend,{lineStyle:{type:'dashed'}}));
  if(future.length){
    const beforeBoundary=pad.slice(1);
    const lower=[...beforeBoundary,data.values.at(-1)!,...future.map(row=>row.lower)];
    const width=[...beforeBoundary,0,...future.map(row=>row.upper-row.lower)];
    series.push(line('Основание интервала',lower,{stack:'band',stackStrategy:'all',silent:true,lineStyle:{opacity:0},tooltip:{show:false}}));
    series.push(line('Интервал '+Math.round(result!.confidence*100)+'%',width,{stack:'band',stackStrategy:'all',
      silent:true,lineStyle:{opacity:0},itemStyle:{color:'#aec8ff'},areaStyle:{color:'#aec8ff',opacity:.65},tooltip:{show:false}}));
    series.push(line('Прогноз',[...beforeBoundary,data.values.at(-1)!,...future.map(row=>row.point)],
      {lineStyle:{color:'#07a296',type:'dashed',width:2},itemStyle:{color:'#07a296'}}));
    series.push(line('Нижняя граница',[...pad,...future.map(row=>row.lower)],{lineStyle:{opacity:0},itemStyle:{color:'#7998de'}}));
    series.push(line('Верхняя граница',[...pad,...future.map(row=>row.upper)],{lineStyle:{opacity:0},itemStyle:{color:'#7998de'}}));
  }
  const legend=['История',...(trend?['Линейный тренд']:[]),
    ...(result?['Прогноз','Интервал '+Math.round(result.confidence*100)+'%']:[])];
  return <Chart labels={labels} series={series} legend={legend} label="График истории и прогноза"/>;
}

export function ValidationChart({data,comparison,names}:{data:Dataset;comparison:Comparison;names:Record<string,string>}) {
  const pad=Array<null>(comparison.split).fill(null);
  return <Chart labels={data.dates} label="Прогнозы на проверочном периоде" series={[
    line('Фактические значения',data.values,{markLine:boundary(data.dates[comparison.split])}),
    ...comparison.scores.filter(s=>s.validation).map(s=>line(names[s.id],[...pad,...s.validation!.map(r=>r.point)]))
  ]}/>;
}

