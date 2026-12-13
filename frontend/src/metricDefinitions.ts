import { fmt } from './types';
import type { Cell, Dataset } from './types';

export type Help={
  title:string; meaning:string; formula:string; value?:Cell; source:string; vars:(Cell|undefined)[][];
  substitution?:string; interpretation?:string; limit?:string; unavailable?:string;
  table?:{headers:string[];rows:(Cell|undefined)[][]}|(()=>{headers:string[];rows:(Cell|undefined)[][]});
};
const f=String.raw;
const n=(x:Cell|undefined)=>typeof x==='number'?fmt(x).replace(/[\s\u00a0]/g,'').replace(',','{,}').replace(/e([+-]?\d+)$/,'\\times 10^{$1}'):'\\text{—}';
const text=(x:Cell|undefined)=>'\\text{'+String(x??'—').replace(/[\\{}%$#&_~^]/g,' ')+'}';
const history='Подтверждённый исходный ряд в хронологическом порядке.';
export { n, text };
export const definition=(title:string,meaning:string,formula:string,value:Cell|undefined,vars:Help['vars'],extra:Partial<Help>={}):Help=>
  ({title,meaning,formula,value,source:history,vars,...extra});

export function seriesHelp(d:Dataset):Record<string,Help>{
  const s=d.stats,e=d.explanation??{},u=d.diagnostics,y=d.values,t=d.trend;
  const nv=['N','Число наблюдений',s.count], first=['y_1','Первое значение',y[0]],last=['y_N','Последнее значение',y.at(-1)];
  const inputs=[first,last,nv];
  const slopeVars=[['t','Номер шага, начиная с нуля','0…'+(s.count-1)],['t̄','Средний номер шага',e.meanTime],['ȳ','Среднее значение',s.mean],
    ['C','Сумма произведений центрированных значений времени и ряда',e.cross],['D','Сумма квадратов центрированного времени',e.timeSquares]];
  const sorted=(s.count%2?e.medianLeft==null?undefined:n(e.medianLeft):e.medianLeft==null?undefined:f`\frac{${n(e.medianLeft)}+${n(e.medianRight)}}{2}`);
  const variance=e.total==null?undefined:f`\frac{${n(e.total)}}{${s.count}-1}`;
  const chartTable=(values:(number|null)[])=>({headers:['Дата','Значение ряда','Компонента'],rows:d.dates.map((date,i)=>[date,y[i],values[i]])});
  const sampleTable=()=>({headers:['Дата','Исходное значение'],rows:d.dates.map((date,i)=>[date,y[i]])});
  const decomposition=(key:'trend'|'seasonal'|'resid',title:string,meaning:string,formula:string):Help=>{
    const values=d.decomposition?.[key], i=values?.findIndex(x=>x!=null)??-1;
    const m=s.period??0, phase=i%m, phaseMean=e['phase'+phase];
    const window=i<0?[]:y.slice(i-Math.floor(m/2),i+Math.floor(m/2)+1);
    const weights=window.map((_,j)=>m%2===0&&(j===0||j===window.length-1)?0.5:1);
    const terms=window.map((v,j)=>n(weights[j])+'('+n(v)+')');
    const trendSub=i>=0?'\\frac{'+(terms.length>6?[...terms.slice(0,3),'\\cdots',...terms.slice(-2)]:terms).join('+')+'}{'+m+'}='+n(values?.[i]):undefined;
    const seasonalSub=phaseMean==null?undefined:n(phaseMean)+'-('+n(e.phaseMean)+')='+n(values?.[i]);
    return definition(title,meaning,formula,i>=0?values?.[i]:null,[['m','Календарный цикл',s.period],['t','Пример даты',d.dates[i]],['y_t','Наблюдение',y[i]],['T_t','Тренд',d.decomposition?.trend[i]],['S_t','Сезонность',d.decomposition?.seasonal[i]]],
      {substitution:i<0?undefined:key==='resid'?f`${n(y[i])}-${n(d.decomposition?.trend[i])}-${n(d.decomposition?.seasonal[i])}=${n(values?.[i])}`:f`${key==='trend'?'T_t':'S_t'}=${n(values?.[i])}`,
       ...(key==='trend'?{substitution:trendSub}:key==='seasonal'&&seasonalSub?{substitution:seasonalSub}:{}),
       table:values?()=>chartTable(values):undefined,limit:'Требуются два полных цикла. На краях центрированное среднее и остаток могут отсутствовать.'});
  };
  return {
    'Наблюдения':definition('Количество наблюдений','Число строк подтверждённого ряда.',f`N=\#\{t:y_t\text{ наблюдается}\}`,s.count,[nv],{substitution:f`N=${s.count}`}),
    'Начало ряда':definition('Начальная дата','Самая ранняя дата ряда.',f`d_1=\min_t d_t`,s.start,[['d_t','Даты наблюдений',s.start+' … '+s.end]],{substitution:f`d_1=${text(s.start)}`}),
    'Конец ряда':definition('Конечная дата','Самая поздняя дата ряда.',f`d_N=\max_t d_t`,s.end,[['d_t','Даты наблюдений',s.start+' … '+s.end]],{substitution:f`d_N=${text(s.end)}`}),
    'Частота':definition('Частота наблюдений','При пропусках сравниваются календарные шаги соседних дат. Для автоматического выбора нужно минимум 65% совпадений, отрыв от альтернативы в 10 процентных пунктов и заполненность сетки от 60%. Неоднозначную частоту можно подтвердить вручную.',f`d_{t+1}=d_t\oplus\Delta`,s.frequency,[['Δ','Код календарного смещения',s.freq],['d_1','Начало',s.start],['d_N','Конец',s.end]],{substitution:f`\Delta=${text(s.freq)}`,limit:'Для месяца или квартала важна календарная привязка. Число дней между датами может различаться.'}),
    'Возможный сезонный цикл':definition('Продолжительность сезонного цикла','Число шагов в возможном календарном цикле.',f`m=m(\Delta)`,s.period,[['Δ','Частота',s.frequency],['m','Шагов в цикле',s.period]],{substitution:s.period?f`m=${s.period}`:undefined,unavailable:'Для этой частоты сезонный цикл не задан.',limit:'Месяц — 12, квартал — 4, календарный день — 7, рабочий день — 5, час — 24. Календарная привязка сама по себе не подтверждает сезонность.'}),
    'Среднее':definition('Среднее арифметическое','Типичный уровень в единицах ряда; чувствителен к экстремальным наблюдениям.',f`\bar y=\frac{1}{N}\sum_{t=1}^N y_t`,s.mean,[nv,['Σy','Сумма значений',e.sum]],{substitution:e.sum==null?undefined:f`\frac{${n(e.sum)}}{${s.count}}=${n(s.mean)}`,table:sampleTable()}),
    'Медиана':definition('Медиана','Середина упорядоченных значений.',f`\operatorname{Med}(y)=\begin{cases}y_{((N+1)/2)}&N\text{ нечётно}\\ (y_{(N/2)}+y_{(N/2+1)})/2&N\text{ чётно}\end{cases}`,s.median,[nv,['y₍ₖ₎','Центральное значение или пара',e.medianLeft==null?null:s.count%2?fmt(e.medianLeft):fmt(e.medianLeft)+' и '+fmt(e.medianRight)]],{substitution:sorted?sorted+'='+n(s.median):undefined}),
    'Минимум':definition('Минимальное значение','Наименьший наблюдавшийся уровень.',f`\min_t y_t`,s.min,[['y_t','Дата первого минимума',d.dates[y.indexOf(s.min)]]],{substitution:f`y_{${y.indexOf(s.min)+1}}=${n(s.min)}`}),
    'Максимум':definition('Максимальное значение','Наибольший наблюдавшийся уровень.',f`\max_t y_t`,s.max,[['y_t','Дата первого максимума',d.dates[y.indexOf(s.max)]]],{substitution:f`y_{${y.indexOf(s.max)+1}}=${n(s.max)}`}),
    'Стандартное отклонение':definition('Выборочное стандартное отклонение','Разброс в исходных единицах.',f`s_y=\sqrt{\frac{\sum_t(y_t-\bar y)^2}{N-1}}`,s.std,[nv,['s²','Выборочная дисперсия',s.variance]],{substitution:f`\sqrt{${n(s.variance)}}=${n(s.std)}`}),
    'Выборочная дисперсия':definition('Выборочная дисперсия','Средний квадрат отклонения с поправкой на число степеней свободы.',f`s_y^2=\frac{\sum_t(y_t-\bar y)^2}{N-1}`,s.variance,[nv,['ȳ','Среднее',s.mean],['SST','Сумма квадратов отклонений',e.total]],{substitution:variance?variance+'='+n(s.variance):undefined}),
    'Абсолютное изменение':definition('Абсолютное изменение','Разность последнего и первого наблюдений.',f`\Delta y=y_N-y_1`,s.change,inputs,{substitution:f`${n(y.at(-1))}-(${n(y[0])})=${n(s.change)}`}),
    'Относительное изменение':definition('Относительное изменение','Изменение в процентах от стартового значения.',f`100\frac{y_N-y_1}{y_1}`,s.relative==null?null:fmt(s.relative)+'%',inputs,{substitution:s.relative==null?undefined:f`100\frac{${n(s.change)}}{${n(y[0])}}=${n(s.relative)}\%`,unavailable:y[0]===0?'Начальное значение равно нулю; деление невозможно.':'Значение не представимо числом.',limit:'При отрицательной базе знак процента требует экономической интерпретации.'}),
    'Наклон':definition('Коэффициент наклона линейного тренда','Оценённое изменение уровня за один календарный шаг.',f`\hat y_t=a+bt,\quad (a,b)=\arg\min_{a,b}\sum_t(y_t-a-bt)^2,\quad b=\frac{\sum_t(t-\bar t)(y_t-\bar y)}{\sum_t(t-\bar t)^2}`,d.slope,slopeVars,{substitution:e.cross==null?undefined:f`b=\frac{${n(e.cross)}}{${n(e.timeSquares)}}=${n(d.slope)}`,interpretation:fDirection(d.slope,d.units),table:chartTable(t)}),
    'Свободный член':definition('Свободный член линейного тренда','Уровень прямой МНК в первом периоде, при t = 0.',f`a=\bar y-b\bar t`,u?.intercept,[...slopeVars,['b','Наклон',d.slope]],{substitution:e.meanTime==null?undefined:f`${n(s.mean)}-(${n(d.slope)})\cdot${n(e.meanTime)}=${n(u?.intercept)}`}),
    'R²':definition('Коэффициент детерминации R²','Доля разброса исходного ряда, описываемая линейным трендом.',f`R^2=1-\frac{\sum_t(y_t-\hat y_t)^2}{\sum_t(y_t-\bar y)^2}`,u?.r2,[['SSE','Квадраты остатков тренда',e.trendSse],['SST','Общий разброс вокруг среднего',e.total]],{substitution:u?.r2!=null&&e.total!=null?f`1-\frac{${n(e.trendSse)}}{${n(e.total)}}=${n(u.r2)}`:undefined,unavailable:'Для постоянного ряда общий разброс равен нулю.'}),
    'Сила сезонности':definition('Сила сезонности','Доля разброса сезонно изменяющегося остатка, связанная с сезонной составляющей.',f`F_S=\max\left(0,1-\frac{\operatorname{Var}(R)}{\operatorname{Var}(S+R)}\right)`,u?.seasonal_strength,[['Var(R)','Дисперсия остатков на внутреннем участке',e.varResid],['Var(S+R)','Дисперсия сезонности плюс остатки',e.varSeasonResid]],{substitution:u?.seasonal_strength!=null&&e.varResid!=null?f`\max(0,1-\frac{${n(e.varResid)}}{${n(e.varSeasonResid)}})=${n(u.seasonal_strength)}`:undefined,limit:'Используются даты с доступными остатками и дисперсия со знаменателем N. Оценка силы сезонности не является вероятностью.'}),
    'Тренд':decomposition('trend','Трендовая составляющая','Центрированное скользящее среднее длины m. При чётном m крайние точки получают половинный вес.',f`T_t=\sum_j w_j y_{t+j},\quad \sum_j w_j=1`),
    'Сезонная составляющая':decomposition('seasonal','Сезонная составляющая','Отклонения от тренда усредняются по фазе цикла, затем сезонные средние центрируются.',f`S_t=\overline{(y-T)}_{j(t)}-\frac1m\sum_{j=1}^m\overline{(y-T)}_j`),
    'Остатки':decomposition('resid','Остаточная составляющая','Часть ряда после вычитания тренда и сезонности.',f`R_t=y_t-T_t-S_t`),
    'Автокорреляционная функция':acfHelp(d.acf,'Исходный временной ряд',s.count,e.acfCross,e.total),
    'Потенциальные выбросы':definition('Потенциальные выбросы (MAD)','Отмечаются крупные отклонения от медианы остатков линейного тренда.',f`\operatorname{MAD}=\operatorname{med}|r_t-\operatorname{med}(r)|,\quad |r_t-\operatorname{med}(r)|>3.5\frac{\operatorname{MAD}}{0.67448975}`,u?.outliers.length,[['med(r)','Медиана остатков',e.medianResid],['MAD','Медианное абсолютное отклонение',e.mad],['Порог','Абсолютное отклонение',e.threshold]],{substitution:e.mad==null?undefined:f`3.5\frac{${n(e.mad)}}{0.67448975}=${n(e.threshold)}`,limit:'При нулевом MAD правило не применяется. Выбросы не удаляются; сезонность может влиять на отклонения.',table:{headers:['Потенциальный выброс'],rows:(u?.outliers??[]).map(date=>[date])}}),
  };
}
function fDirection(slope:number,units?:string){
  return (slope<0?'Тренд снижается':slope>0?'Тренд растёт':'Наклон равен нулю')+'; оценка изменения за шаг: '+fmt(slope)+(units?' '+units:'.');
}

export function acfHelp(acf:number[]|null|undefined, source:string,count:number,cross?:number,total?:number){
    return definition('Автокорреляционная функция (ACF)','Измеряет линейную связь значений ряда с их сдвинутой копией.',f`\rho_j=\frac{\sum_{t=j+1}^{N}(x_t-\bar x)(x_{t-j}-\bar x)}{\sum_{t=1}^{N}(x_t-\bar x)^2}`,acf?.[1],[['N','Размер ряда',count],['j','Пример лага',1],['ρ₁','ACF на первом лаге',acf?.[1]]],{source,substitution:acf?(cross==null?f`\rho_1=${n(acf[1])}`:'\\frac{'+n(cross)+'}{'+n(total)+'}='+n(acf[1])):undefined,unavailable:'ACF недоступна для постоянного ряда или при недостатке данных.',table:acf?{headers:['Лаг','ACF'],rows:acf.map((r,j)=>[j,r])}:undefined});
}

