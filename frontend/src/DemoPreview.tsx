/// <reference types="vite/client" />
import { ArrowUpRight } from 'lucide-react';

const files = import.meta.glob<string>('../../examples/*.tsv', {
  eager: true, query: '?raw', import: 'default'
});
const sources: Record<string,string> = {hicp:'Евростат', inflation:'Банк России', gdp:'МВФ'};

function preview(file: string) {
  const rows = file.trim().split(/\r?\n/).slice(1).map(row => row.split('\t'));
  const values = rows.map(row => Number(row[1]));
  const low = Math.min(...values), span = Math.max(...values) - low;
  const points = values.map((v,i) =>
    [300*i/(values.length-1), span ? 60-56*(v-low)/span : 32].join(',')
  ).join(' ');
  return {points, years: rows[0][0].slice(0,4)+'–'+rows.at(-1)![0].slice(0,4)};
}

const previews = Object.fromEntries(Object.entries(files).map(([path,file]) =>
  [path.split('/').pop()!.replace('.tsv',''), preview(file)]));

export function DemoPreview({id,name}:{id:string;name:string}) {
  const chart = previews[id==='hicp'?'hicp-de':id];
  return <>
    <span className="demo-heading">{name.split(' · ')[0]}<ArrowUpRight size={16}/></span>
    {chart && <svg viewBox="0 0 300 64" preserveAspectRatio="none" aria-hidden="true">
      <path d="M0 4H300 M0 32H300 M0 60H300" stroke="var(--line)" fill="none"/>
      <polyline points={chart.points} stroke="var(--blue)" strokeWidth="1.7" fill="none"
        strokeLinejoin="round" vectorEffect="non-scaling-stroke"/>
    </svg>}
    <small>{sources[id]??'Синтетический ряд'}<span>{chart?.years}</span></small>
  </>;
}
