export type Model = 'naive' | 'holt' | 'winters' | 'ses' | 'damped_holt' | 'arima' | 'ensemble';
export type Cell = string | number | null;
export type Row = Record<string, Cell>;
export type Config = { frequencies: Record<string,string>; models: Record<Model,string>; maxHorizon:number; demos:{id:string;name:string}[] };
export type Preview = { filename:string; sheets:string[]; sheet:string|null; columns:string[]; rows:Cell[][]; count:number; issue?:string };
export type Gap={date:string;a:string;b:string;left:number;right:number;step:number;span:number;method:string;value:number|null};
export type GapReport={frequency:string;expected:number;actual:number;gaps:Gap[];ranges:[string,string][];range?:[string,string,number]};
export type Repair={method:string;manual?:Record<string,string>;start?:string;end?:string;confirmed?:boolean};
export type Dataset = {
  repairs?:Gap[];
  name:string; valueName:string; units?:string; indicator?:string; lowerBound?:number|null; upperBound?:number|null;
  dates:string[]; values:number[]; trend:number[]; slope:number;
  stats:{count:number; start:string; end:string; freq:string; frequency:string; period:number|null;
    mean:number; median:number; min:number; max:number; std:number; variance:number; change:number; relative:number|null};
  acf:number[]|null; decomposition:Record<'trend'|'seasonal'|'resid',(number|null)[]>|null;
  diagnostics?:{intercept:number;r2:number|null;seasonal_strength:number|null;outliers:string[]};
  explanation?:Record<string,number>;
};
export type ForecastRow = {date:string;point:number;lower:number;upper:number};
export type ValidationRow = {date:string;actual:number;point:number;error:number;absolute:number;square:number;origin?:string;step?:number;last?:number;direction?:boolean};
export type ValidationFit = Pick<Details,'params'|'initial'|'final'|'sse'|'optimization'> & {origin:string;train:number};
export type Economic = {transform:string;order:number[];seasonal:number[];bias:number;refitEvery:number;
  members:{window:number|null;weight:number;points?:number[];coefficients?:number[]}[];
  candidates:{transform:string;order:number[];seasonal:number[];aicc?:number;excluded?:string}[];
  transformHorizon:number;transformScores:{transform:string;mae:number}[];
  trendACF:number[];trendPACF:number[];seasonStrength:number|null;
  intervalMethod?:'paired'|'state-space';intervalCount?:number;
  calibration:{method?:string;horizon?:number;tuning?:number;checking?:number;singleMAE?:number;
    validationMAE?:number;bias?:number;biasMAE?:number;biasApplied?:boolean;blendScores?:{method:string;mae:number}[]}};
export type Score = {id:Model;excluded?:string;mae?:number;mse?:number;rmse?:number;mape?:number|null;skill?:number|null;
  da?:number;horizon_da?:(number|null)[];window?:number|null;window_candidates?:{window:number|null;mae:number;horizon:number}[];refits?:number;
  bias?:number;lag1?:(number|null)[];large_mae?:number|null;large_count?:number;large_threshold?:number;
  absolute_sum?:number;square_sum?:number;relative_sum?:number|null;validation?:ValidationRow[];
  horizon_mae?:(number|null)[];fits?:ValidationFit[];warnings?:string[];econometric?:Economic};
export type Member = {id:Model;weight:number;window:number|null};
export type Comparison = { split:number; scores:Score[]; winner:Model; mode?:'holdout'|'rolling'|'walk';
  horizon?:number; origins?:string[]; warnings?:string[];key?:[string,number|null,number,number,(number|'auto'|null)?,boolean?,string?];
  ensemble?:Score & {weights?:Member[];calibration?:{origins:number;horizon:number;end:string}};
  training?:{start:string;end:string;count:number;excluded:number;preset:string};analysis?:Partial<Dataset> };
export type ValidationSettings = {validationMode?:'holdout'|'rolling'|'walk'; validationHorizon?:number|null;
  learningWindow?:number|'auto'|null;ensemble?:boolean;
  trainingPreset?:string;trainingFrom?:string;trainingTo?:string};
export type Settings = ValidationSettings & {horizon:number; confidence:number; model:Model|'auto'; seed:number;
  residualWindow?:string;residualFrom?:string;residualTo?:string};
export type Details = {
  econometric?:Economic;
  ensemble?:{members:(Member & {points:number[]})[]; count:number;start:string;end:string};
  arima?:{order:number[];ar:number[];ma:number[];mean?:number|null;aic:number;aicc?:number;llf:number;k:number;scale:number;center:number;
    intercept?:number;seasonalAr?:number[];seasonalMa?:number[];
    adf:{d:number;p:number[];statistic:number[]}[];candidates:{p:number;q:number;aic:number|null}[]} | null;
  standard_errors?:number[];
  params:Record<string,number>; initial:{level?:number;trend?:number;seasonal?:number[]};
  final:{last:number;level?:number;trend?:number;seasonal?:number[]};
  states:Row[]; sse:number; period:number|null; components:{step:number;base:number;trend:number;seasonal:number;factor?:number}[];
  residual_mean:number; centered:number[]; quantiles:number[]; paths:number;
  residual_indices?:number[];
  residual_sample?:{source:string;start:string;end:string;count:number;std:number;variance:number;min:number;max:number;quantiles:number[];
    requestedStart?:string;requestedEnd?:string};
  residual_sum?:number;
  quantileNeighbors?:{leftRank:number;rightRank:number;weight:number;left:number;right:number}[][];
  optimization?:{method:string;converged:boolean;iterations:number;level:number;trend:number|null;seasonal:number[];
    gridStart?:boolean;starts?:number}|null;
  diagnostics?:{acf:number[];lag:number;q:number;p:number;count?:number;cross?:number;total?:number}|null;
};
export type Result = {id:string;model:Model;choice?:Settings['model'];trajectory?:number[];reason:string;mae:number;confidence:number;horizon:number;seed:number;
  forecast:ForecastRow[];details:Details;comparison:Comparison;warnings?:string[];
  inflation?:{date:string;point:number;numerator:number;denominator:number;projected:boolean}[]};
export type Bin = {lower:number;upper:number;count:number};

export async function api<T>(url:string, init?:RequestInit):Promise<T> {
  if(browserMode)return browserApi(url,init) as Promise<T>;
  const response = await fetch('/api' + url, init);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : 'Ошибка сервера. Повторите запрос.');
  }
  return response.json();
}
export const post = (body?:unknown):RequestInit => body === undefined ? {method:'POST'} :
  {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)};
export const metricNumber = new Intl.NumberFormat('ru-RU',{maximumFractionDigits:2});
const decimal = new Intl.NumberFormat('ru-RU',{minimumFractionDigits:2,maximumFractionDigits:2});
const scientific = (n:number) => n !== 0 && (Math.abs(n) < 0.005 || Math.abs(n) >= 1e10);
export const chartNumber = {format:(n:number)=>scientific(n)?n.toExponential(3):decimal.format(n)};
export const fmt = (n:Cell|undefined) => {
  if (n == null) return '—';
  if (typeof n === 'string') return n;
  if (scientific(n)) return n.toExponential(3);
  return metricNumber.format(n);
};

import { browserApi, browserMode } from './client';
