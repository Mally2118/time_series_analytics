import { acfHelp, definition as make, n, text } from './metricDefinitions';
import type { Help } from './metricDefinitions';
import { fmt } from './types';
import type { Cell, Comparison, Dataset, Result, Score } from './types';

const f=String.raw;
const names={naive:'Наивная модель',holt:'Метод Холта',winters:'Метод Хольта–Уинтерса',
  ses:'Простое экспоненциальное сглаживание',damped_holt:'Метод Холта с затуханием',
  arima:'Адаптивная ARIMA/SARIMA',ensemble:'Ансамбль'};
const testSource='Модель обучается на наблюдениях до соответствующей точки отсечения включительно.';
const fittedSource='Результат обучения указанной модели на всём подтверждённом ряде.';
const bootstrap='Одношаговый остаток — наблюдение минус прогноз модели. Из остатков вычитается среднее, затем ошибки выбираются с возвращением. Каждая траектория добавляет ошибку к прогнозу и обновляет состояния (у наивной модели ошибки накапливаются). Границы — квантили значений траекторий на выбранном шаге.';
const intervalLimit='Интервал поточечный и условный на оценённых параметрах. Зависимость, неоднородность и сдвиги в ошибках могут нарушить фактическое покрытие.';

export function sampleHelp(data:Dataset,split=Math.floor(.8*data.stats.count),h?:number){
  const count=data.stats.count;
  const defaultH=Math.max(1,Math.floor(count/5));
  return {
    train:make('Размер обучающей выборки','Число первых наблюдений для оценки модели при сравнении.',f`N_{\mathrm{train}}=\lfloor 0.8N\rfloor`,split,[['N','Всего наблюдений',count],['Даты','Обучающий диапазон',data.dates[0]+' — '+data.dates[split-1]]],{substitution:f`\lfloor 0.8\cdot${count}\rfloor=${split}`}),
    test:make('Размер проверочной выборки','Число последних наблюдений, отложенных для проверки.',f`k=N-N_{\mathrm{train}}`,count-split,[['N','Всего наблюдений',count],['Даты','Проверочный диапазон',data.dates[split]+' — '+data.stats.end]],{substitution:f`${count}-${split}=${count-split}`}),
    horizon:make('Горизонт прогнозирования','Количество будущих шагов в единицах календарной частоты ряда.',f`H_0=\max(1,\lfloor N/5\rfloor)`,h??defaultH,[['N','Всего наблюдений',count],['Δ','Календарный шаг',data.stats.frequency],['H₀','По умолчанию',defaultH],['H','Текущая настройка',h??defaultH]],{substitution:f`H_0=\max(1,\lfloor ${count}/5\rfloor)=${defaultH}`,interpretation:h!=null&&h!==defaultH?'Текущий горизонт задан пользователем: '+h+'.':'Текущий горизонт совпадает со значением по умолчанию.'}),
  };
}

export function scoreHelp(key:'mae'|'mse'|'rmse'|'mape'|'delta'|'skill'|'da',s?:Score,base?:Score):Help{
  const k=s?.validation?.length;
  const unavailable=s?.excluded??(key==='mape'&&s?.validation?.some(row=>row.actual===0)?'MAPE не определена: в проверочной выборке есть нулевые значения.':key==='delta'&&base?.mae===0?'MAE наивной модели равна нулю; деление невозможно.':'Выберите ячейку модели с доступным расчётом.');
  const valid=s?.validation;
  const vars:Help['vars']=[['yᵢ','Фактическое значение',valid?.[0]?.actual],['ŷᵢ','Проверочный прогноз',valid?.[0]?.point],['k','Размер проверки',k],['eᵢ','Первая ошибка факт минус прогноз',valid?.[0]?.error]];
  const table=valid?()=>({headers:['Дата','Отсечение','Шаг','Факт','Прогноз','Ошибка','Абсолютная ошибка','Квадрат ошибки','|eᵢ/yᵢ|'],rows:valid.map(r=>[r.date,r.origin,r.step,r.actual,r.point,r.error,r.absolute,r.square,r.actual===0?null:r.absolute/Math.abs(r.actual)])}):undefined;
  const common={source:testSource+(s?' '+names[s.id]+'.':''),table,unavailable};
  if(key==='da')return make('Точность направления (DA)','Знаки изменений считаются от последнего наблюдения в отсечении. Нуль совпадает только с нулём.',
    f`100\cdot\frac{\sum_i \mathbf{1}[\mathrm{sgn}(y_i-y_{T_i})=\mathrm{sgn}(\hat y_i-y_{T_i})]}{k}`,s?.da,
    [['k','Прогнозов',k],['Попаданий','Совпадений направления',valid?.filter(x=>x.direction).length]],
    {substitution:k?f`100\cdot\frac{${valid!.filter(x=>x.direction).length}}{${k}}=${n(s?.da)}\%` :undefined,
      table:valid?()=>({headers:['Отсечение','Последний факт','Целевая дата','Шаг','Прогноз','Факт','Ошибка','Совпадение'],
        rows:valid.map(r=>[r.origin,r.last,r.date,r.step,r.point,r.actual,r.error,r.direction?'Да':'Нет'])}):undefined});
  if(key==='mae')return make('Средняя абсолютная ошибка (MAE)','Средний модуль ошибки в исходных единицах.',f`\mathrm{MAE}=\frac1k\sum_i |y_i-\hat y_i|`,s?.mae,[...vars,['Σ|e|','Сумма абсолютных ошибок',s?.absolute_sum]],{...common,substitution:k?f`\frac{${n(s?.absolute_sum)}}{${k}}=${n(s?.mae)}`:undefined,interpretation:s?.mae!=null?'Среднее отклонение на проверочном отрезке составило '+fmt(s.mae)+' единиц показателя.':undefined,limit:'Эта MAE используется при выборе модели и не служит независимой оценкой после выбора.'});
  if(key==='mse')return make('Средняя квадратичная ошибка (MSE)','Средний квадрат ошибки; сильнее реагирует на крупные ошибки.',f`\mathrm{MSE}=\frac1k\sum_i e_i^2`,s?.mse,[...vars,['Σe²','Сумма квадратов ошибок',s?.square_sum]],{...common,substitution:k?f`\frac{${n(s?.square_sum)}}{${k}}=${n(s?.mse)}`:undefined,limit:'Измеряется в квадратах исходных единиц.'});
  if(key==='rmse')return make('Корень из средней квадратичной ошибки (RMSE)','Масштаб ошибки в исходных единицах с большим весом крупных промахов.',f`\mathrm{RMSE}=\sqrt{\mathrm{MSE}}`,s?.rmse,[...vars,['MSE','Средний квадрат ошибок',s?.mse]],{...common,substitution:k?f`\sqrt{${n(s?.mse)}}=${n(s?.rmse)}`:undefined});
  if(key==='mape')return make('Средняя абсолютная процентная ошибка (MAPE)','Средний модуль ошибки относительно масштаба факта.',f`\mathrm{MAPE}=\frac{100}{k}\sum_i\left|\frac{e_i}{y_i}\right|`,s?.mape==null?null:fmt(s.mape)+'%',[...vars,['Σ|e/y|','Сумма относительных ошибок',s?.relative_sum]],{...common,substitution:k&&s?.relative_sum!=null?f`\frac{100}{${k}}\cdot${n(s.relative_sum)}=${n(s.mape)}\%`:undefined,limit:'Требуются ненулевые фактические значения. Значения около нуля делают MAPE нестабильной.'});
  if(key==='skill')return make('Преимущество к наивной','Положительный Skill означает меньшую MAE. Нуль означает равенство, отрицательное значение — большую MAE.',
    f`S=1-\frac{\mathrm{MAE}_{\mathrm{model}}}{\mathrm{MAE}_{\mathrm{naive}}}`,s?.skill,
    [['MAE модели','Проверочная ошибка',s?.mae],['MAE наивной','Базовая ошибка',base?.mae]],
    {substitution:s?.skill!=null?f`1-\frac{${n(s.mae)}}{${n(base?.mae)}}=${n(s.skill)}`:undefined,
      unavailable:'При нулевой MAE наивной модели Skill не определён.'});
  const delta=base?.mae&&s?.mae!=null?100*(s.mae/base.mae-1):null;
  return make('Изменение MAE относительно наивной модели','Отрицательное значение означает уменьшение ошибки относительно базового прогноза.',f`\Delta_{\mathrm{MAE}}=100\left(\frac{\mathrm{MAE}_{\mathrm{model}}}{\mathrm{MAE}_{\mathrm{naive}}}-1\right)`,delta==null?null:fmt(delta)+'%',[['MAE модели','Текущая модель',s?.mae],['MAE наивной','Базовая модель',base?.mae]],{...common,substitution:delta==null?undefined:f`100\left(\frac{${n(s?.mae)}}{${n(base?.mae)}}-1\right)=${n(delta)}\%`});
}

export function validationHelp(comp:Comparison|null):Help{
  const k=comp?.origins?.length, h=comp?.horizon;
  const best=comp?.scores.find(s=>s.id===comp.winner);
  return make('Хронологическая проверка',
    'Последовательная проверка строит прогноз из первых ⌊0,8N⌋ наблюдений и после каждой отсечки получает новый факт. Многошаговая проверка 80/20 строит одну траекторию. Скользящая проверка берёт до шести отсечений. Подбор окна заканчивается до внешней проверки.',
    f`e_{j,h}=y_{T_j+h}-\hat y_{T_j+h|T_j},\qquad \mathrm{MAE}=\frac{\sum_{(j,h)\in A}|e_{j,h}|}{|A|}`,
    best?.mae,[['K','Точек отсечения',k],['H','Горизонт проверки',h],['Σ|e|','Сумма по лучшей модели',best?.absolute_sum]],
    {substitution:k&&h&&best?f`\frac{${n(best.absolute_sum)}}{${best.validation?.length}}=${n(best.mae)}`:undefined,
      source:comp?'Точки отсечения '+comp.origins?.join(', '):undefined,
      limit:'A включает пары отсечение–шаг с исходным фактом. Восстановленные даты исключаются из числителя и знаменателя. До появления правой границы пропуска в обучении доступен только предыдущий факт.'});
}

export function forecastHelp(r:Result,i=0):Record<string,Help>{
  const row=r.forecast[i],d=r.details,c=d.components[i],h=i+1,m=d.period??0;
  if(d.econometric&&d.arima){
    const setup=d.econometric;
    const terms=setup.members.map(member=>f`${n(member.weight)}\cdot(${n(member.points?.[i])})`).join('+');
    const point=make('Прогноз ARIMA/SARIMA · '+row.date,
      'Модель восстанавливает исходную шкалу по состоянию фильтра. При логарифмировании обратное преобразование даёт условную медиану, соответствующую выбору по MAE.',
      f`\hat y_{T+h}=\sum_j w_j\hat y_{j,T+h}+\bar e,\qquad w_j\ge0,\ \sum_jw_j=1`,row.point,
      setup.members.map(x=>[x.window==null?'Вся история':String(x.window),'Вес окна',x.weight]),
      {substitution:terms+f`+(${n(setup.bias)})=${n(row.point)}`});
    const bound=(key:'lower'|'upper')=>{
      const paired=setup.intervalMethod==='paired', log=setup.transform==='log';
      return make(key==='lower'?'Нижняя граница':'Верхняя граница',paired?
        'Квантиль совместных ошибок окон оценивается на совпадающих исторических траекториях.':
        'Statsmodels получает поточечные квантили из распределения прогноза фильтра Калмана. Они переводятся в исходные единицы.',
        paired?(log?f`B_h=\hat y_hQ_q(y_h/\hat y_h)`:f`B_h=\hat y_h+Q_q(e_h)`):
          (log?f`B_h=\exp(\mu_h+z_q\sigma_h)`:f`B_h=\mu_h+z_q\sigma_h+\bar e`),row[key],
        [['q','Уровень квантиля',d.quantiles[key==='lower'?0:1]],['N','Совместных исторических траекторий',setup.intervalCount]],
        {substitution:log?f`${n(row.point)}\cdot(${n(row[key]/row.point)})=${n(row[key])}`:
          f`${n(row.point)}+(${n(row[key]-row.point)})=${n(row[key])}`,limit:intervalLimit});
    };
    return {'Модель':point,'Точечный прогноз':point,'Нижняя граница':bound('lower'),'Верхняя граница':bound('upper'),
      'Уровень интервала':make('Прогнозный интервал','Поточечный уровень покрытия при допущениях модели.',
        f`q_L=(1-c)/2,\qquad q_U=(1+c)/2`,r.confidence,[['c','Уровень интервала',r.confidence]],
        {substitution:f`q_L=${n(d.quantiles[0])},\qquad q_U=${n(d.quantiles[1])}`}),
      'Ширина интервала':make('Ширина интервала','Разность квантилей.',f`U_h-L_h`,row.upper-row.lower,[],
        {substitution:f`${n(row.upper)}-(${n(row.lower)})=${n(row.upper-row.lower)}`}),
      'К последнему наблюдению':make('Изменение к последнему наблюдению','Разность прогноза и факта.',f`\hat y_{T+h}-y_T`,
        row.point-d.final.last,[],{substitution:f`${n(row.point)}-(${n(d.final.last)})=${n(row.point-d.final.last)}`})};
  }
  if(d.ensemble){
    const terms=d.ensemble.members.map(member=>f`${n(member.weight)}\cdot(${n(member.points[i])})`).join('+');
    const point=make('Взвешенный прогноз','Неотрицательные веса минимизируют MAE на внутренних отсечениях.',
      f`\hat y_{T+h}=\sum_j w_j\hat y_{j,T+h},\qquad \sum_j w_j=1,\quad w_j\ge0`,row.point,
      d.ensemble.members.map(x=>[names[x.id],'Вес компонента',x.weight]),
      {substitution:terms+'='+n(row.point)});
    const bound=(key:'lower'|'upper')=>make(key==='lower'?'Нижняя граница':'Верхняя граница',
      'Квантиль совместных исторических ошибок на совпадающих датах прибавляется к точке ансамбля.',
      f`B_h=\hat y_{T+h}+Q_q(y_{T_j+h}-\sum_i w_i\hat y_{i,T_j+h})`,
      row[key],[['Прогнозов','Совместных исторических ошибок',d.ensemble!.count]],
      {substitution:f`${n(row.point)}+(${n(row[key]-row.point)})=${n(row[key])}`});
    return {'Модель':point,'Точечный прогноз':point,'Нижняя граница':bound('lower'),'Верхняя граница':bound('upper'),
      'Прогнозный шаг':make('Прогнозный шаг','Дата по календарю.',f`T+h`,h,[['Дата','Целевое наблюдение',row.date]])};
  }
  if(d.arima){
    const [p,diff,q]=d.arima.order, se=d.standard_errors![i];
    const interval=(side:'lower'|'upper')=>make(side==='lower'?'Нижняя граница':'Верхняя граница',
      'Гауссовский интервал условен на оценённых параметрах. Стандартную ошибку выдаёт фильтр Калмана Statsmodels.',
      f`B_h=\hat y_{T+h|T}\pm z_{(1+c)/2}\sigma_h`,row[side],
      [['ŷ','Точечный прогноз',row.point],['σ','Стандартная ошибка',se],['c','Доверительный уровень',r.confidence]],
      {substitution:f`${n(row.point)}+\left(${n((row[side]-row.point)/se)}\right)\cdot${n(se)}=${n(row[side])}`});
    return {
      'Модель':make('ARIMA','Порядки подбираются на обучении. Автовыбор модели использует MAE на проверке.',f`\mathrm{ARIMA}(p,d,q)`,
        `ARIMA(${p}, ${diff}, ${q})`,[['p','Порядок AR',p],['d','Разности',diff],['q','Порядок MA',q]]),
      'Точечный прогноз':make('Точечный прогноз · '+row.date,'Условное среднее из прогноза состояния Statsmodels.',
        f`\Phi(B)(1-B)^d(y_t-\mu)=\Theta(B)\varepsilon_t`,row.point,
        [['φ','AR',d.arima.ar.map(fmt).join(', ')],['θ','MA',d.arima.ma.map(fmt).join(', ')],['μ','Средний уровень',d.arima.mean],['h','Шаг',h]],
        {substitution:f`\hat y_{T+${h}|T}=${n(row.point)}`}),
      'Нижняя граница':interval('lower'),'Верхняя граница':interval('upper'),
      'Ширина интервала':make('Ширина интервала','Разность квантилей.',f`U_h-L_h`,row.upper-row.lower,[],
        {substitution:f`${n(row.upper)}-(${n(row.lower)})=${n(row.upper-row.lower)}`}),
      'К последнему наблюдению':make('Изменение к последнему наблюдению','Разность точки и наблюдения.',f`\hat y_{T+h|T}-y_T`,row.point-d.final.last,[],
        {substitution:f`${n(row.point)}-(${n(d.final.last)})=${n(row.point-d.final.last)}`}),
      'Прогнозный шаг':make('Прогнозный шаг','Дата по календарной частоте.',f`T+h`,h,[['Дата','Целевое наблюдение',row.date]]),
    };
  }
  const smooth=r.model!=='naive',winter=m>0,trend=d.params.beta!=null,phi=d.params.phi;
  const position=m?(i%m)+1:null;
  const factor=phi!=null?f`\sum_{j=1}^h\phi^j`:'h';
  const factorSub=phi!=null?f`\sum_{j=1}^{${h}}(${n(phi)})^j`:String(h);
  const seasonalTerm=winter?f`+s_{T-m+1+((h-1)\bmod m)}`:'';
  const forecastFormula=f`\hat y_{T+h|T}=${smooth?f`\ell_T`:'y_T'}${trend?f`+b_T(${factor})`:''}${seasonalTerm}`;
  const forecastVars=[['h','Шаг для даты '+row.date,h],['T','Последняя дата истории',d.states.at(-1)?.date],['ℓ_T / y_T','Базовый уровень',c.base],['b_T','Последний тренд',d.final.trend],['hb_T','Вклад тренда',c.trend],['s','Сезонный вклад',winter?c.seasonal:null],['j','Позиция в конечном сезонном массиве',position]];
  forecastVars.push(['φ','Затухание тренда',phi]);
  const forecastSub=f`\hat y=${n(c.base)}${trend?f`+(${n(d.final.trend)})(${factorSub})`:''}${winter?'+('+n(c.seasonal)+')':''}=${n(row.point)}`;
  const interval=(side:'lower'|'upper')=>{
    const j=side==='lower'?0:1, q=d.quantiles[j], sign=j===0?'-':'+';
    const neighbor=d.quantileNeighbors?.[i]?.[j];
    const order:Help['vars']=neighbor?[
      ['a','Ранг слева (от 1)',neighbor.leftRank],['b','Ранг справа (от 1)',neighbor.rightRank],
      ['Y₍ₐ₎','Значение слева',neighbor.left],['Y₍ᵦ₎','Значение справа',neighbor.right],['w','Вес правого значения',neighbor.weight],
    ]:[];
    const interpolation=neighbor?'(1-'+n(neighbor.weight)+')('+n(neighbor.left)+')+'+n(neighbor.weight)+'('+n(neighbor.right)+')='+n(row[side]):undefined;
    return make(j===0?'Нижняя граница прогнозного интервала':'Верхняя граница прогнозного интервала','Квантиль распределения смоделированных будущих значений на указанную дату.',f`q=\frac{1${sign}c}{2},\qquad B_h=Q_q(Y_h^*)`,row[side],
      [['h','Шаг для даты '+row.date,h],['c','Уровень',Math.round(r.confidence*100)+'%'],['M','Траекторий',d.paths],['q','Уровень квантиля',q],...order],
      {source:bootstrap+(phi!=null?' При каждом обновлении предыдущий тренд умножается на φ = '+fmt(phi)+'.':'')
        +(r.model==='ses'?' В SES обновляется уровень с α = '+fmt(d.params.alpha)+'.':''),
        substitution:interpolation??f`q=\frac{1${sign}${n(r.confidence)}}{2}=${n(q)},\quad Q_{${n(q)}}(Y^*_{${h}})=${n(row[side])}`,limit:intervalLimit});
  };
  return {
    'Модель':make('Выбранная модель','В автоматическом режиме выигрывает применимая модель с наименьшей MAE. При равенстве сохраняется порядковый приоритет списка.',f`j^*=\arg\min_j\operatorname{MAE}_j`,names[r.model],r.comparison.scores.map(s=>[s.id,names[s.id],s.mae??s.excluded]),
      {source:testSource,substitution:r.choice==='auto'||r.reason.startsWith('Минимальная')?f`\operatorname{MAE}_{\mathrm{chosen}}=${n(r.mae)}`:f`j=\mathrm{${r.model}}`,interpretation:r.reason}),
    'Точечный прогноз':make('Точечный прогноз · '+row.date,'Прогноз модели без добавления случайной инновации.',forecastFormula,row.point,forecastVars,{source:fittedSource,substitution:forecastSub}),
    'Вклад тренда':make('Вклад тренда',phi!=null?'Вес тренда уменьшается с каждым шагом. Сумма весов стремится к φ/(1−φ).':
      'При линейном тренде каждый шаг добавляет одно и то же приращение.',trend?f`B_h=b_T(${factor})`:f`B_h=0`,
      c.trend,forecastVars,{source:fittedSource,substitution:trend?f`(${n(d.final.trend)})(${factorSub})=${n(c.trend)}`:f`B_h=0`}),
    'Вклад сезонности':make('Сезонный вклад и используемый коэффициент','Аддитивная поправка для соответствующей позиции последнего цикла.',f`j=1+((h-1)\bmod m),\quad S_h=s_{T-m+j}`,winter?c.seasonal:null,forecastVars,{source:fittedSource,substitution:winter?f`1+((${h}-1)\bmod${m})=${position},\quad S_h=${n(c.seasonal)}`:undefined,unavailable:'Выбранная модель не содержит сезонной составляющей.'}),
    'Прогнозный шаг':make('Номер прогнозного шага','Позиция даты в календарной сетке после конца истории.',f`d_{T+h}=d_T\oplus h\Delta`,h,forecastVars,{source:fittedSource,substitution:f`h=${h},\quad d_{T+h}=${text(row.date)}`}),
    'Нижняя граница':interval('lower'),'Верхняя граница':interval('upper'),
    'К последнему наблюдению':make('Изменение к последнему наблюдению','Разность точечного прогноза и последнего наблюдения.',
      f`\Delta_h=\hat y_{T+h|T}-y_T`,row.point-d.final.last,[['ŷ','Прогноз',row.point],['yₜ','Последнее наблюдение',d.final.last]],
      {substitution:f`${n(row.point)}-(${n(d.final.last)})=${n(row.point-d.final.last)}`}),
    'Ширина интервала':make('Ширина интервала','Разность верхней и нижней границ на выбранном шаге.',
      f`W_h=U_h-L_h`,row.upper-row.lower,[['U','Верхняя граница',row.upper],['L','Нижняя граница',row.lower]],
      {substitution:f`${n(row.upper)}-(${n(row.lower)})=${n(row.upper-row.lower)}`}),
    ...intervalSettings(r.confidence,r.seed,d.paths,d.quantiles),
  };
}
export function intervalSettings(confidence:number,seed:number,paths?:number,quantiles?:number[]):Record<string,Help>{
  const vars:Help['vars']=[['c','Уровень интервала',confidence],['M','Число траекторий',paths],['seed','Состояние инициализации RNG',seed]];
  const q=(j:number)=>make(j===0?'Нижний квантиль':'Верхний квантиль','Доля распределения ниже соответствующей границы.',j===0?f`q_L=(1-c)/2`:f`q_U=(1+c)/2`,quantiles?.[j],vars,{source:bootstrap,substitution:quantiles?f`\frac{1${j===0?'-':'+'}${n(confidence)}}2=${n(quantiles[j])}`:undefined,limit:intervalLimit});
  return {
    'Уровень интервала':make('Уровень прогнозного интервала','Центральная доля распределения будущего значения между двумя квантилями.',f`c=q_U-q_L`,Math.round(confidence*100)+'%',vars,{source:'Настройка пользователя. После расчёта применяется к одному набору траекторий.',substitution:quantiles?f`${n(quantiles[1])}-${n(quantiles[0])}=${n(confidence)}`:f`c=${n(confidence)}`,limit:intervalLimit}),
    'Симуляции':make('Количество симуляций','Число будущих траекторий в бутстрэп-распределении.',f`M=\#\{Y^{*(b)}:1\le b\le M\}`,paths,vars,{source:bootstrap,substitution:paths?f`M=${paths}`:undefined}),
    'Начальное число':make('Начальное число генератора (seed)','Делает выборку ошибок воспроизводимой при одинаковых данных и настройках.',f`U=\operatorname{PCG64}(\mathrm{seed})`,Number.isFinite(seed)?seed:null,vars,{source:'Настройка пользователя передаётся в numpy.random.default_rng.',substitution:Number.isFinite(seed)?f`\mathrm{seed}=${seed}`:undefined,limit:'Это управляющий параметр, а не статистическая оценка.'}),
    'Нижний квантиль':q(0),'Верхний квантиль':q(1),
  };
}

export function modelHelp(r:Result,history:number):Record<string,Help>{
  const d=r.details, current=d.states[history], previous=d.states[history-1],m=d.period??0;
  const level=previous?.level??d.initial.level,trend=previous?.trend??d.initial.trend;
  const season=m?d.states[history-m]?.seasonal??d.initial.seasonal?.[history]:0;
  const phi=d.params.phi, hasTrend=trend!=null;
  const previousTrend=hasTrend?(phi==null?f`b_{t-1}`:f`\phi b_{t-1}`):'';
  const trendSub=hasTrend?(phi==null?n(trend):f`${n(phi)}\cdot(${n(trend)})`):'';
  const vars:Help['vars']=[['yₜ','Фактическое значение',current.actual],['ℓₜ₋₁','Предыдущий уровень',level],['bₜ₋₁','Предыдущий тренд',trend],['sₜ₋ₘ','Предыдущая сезонность',season],['α','Сглаживание уровня',d.params.alpha],['β','Сглаживание тренда',d.params.beta],['γ','Сглаживание сезонности',d.params.gamma]];
  const objective=f`\mathrm{SSE}=\sum_t e_t^2,\quad e_t=y_t-\hat y_{t|t-1}`;
  vars.push(['φ','Затухание тренда',phi]);
  const before=f`\ell_{t-1}${hasTrend?'+'+previousTrend:''}`;
  const alpha=f`\ell_t=\alpha(y_t${m?'-s_{t-m}':''})+(1-\alpha)(${before})`;
  const beta=f`b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)${previousTrend}`;
  const gamma=f`s_t=\gamma(y_t-(${before}))+(1-\gamma)s_{t-m}`;
  const levelSub=f`${n(level)}${hasTrend?'+'+trendSub:''}`;
  const updateLevel=f`${n(d.params.alpha)}(${n(current.actual)}${m?' - '+n(season):''})+(1-${n(d.params.alpha)})(${levelSub})=${n(current.level)}`;
  const opt=d.optimization;
  const at=(title:string,meaning:string,formula:string,value:Cell|undefined,v:Help['vars']=vars,extra:Partial<Help>={})=>
    make(title,meaning,formula,value,v,{source:fittedSource,...extra});
  const coef=(name:'alpha'|'beta'|'gamma',symbol:string,formula:string,meaning:string)=>at('Коэффициент сглаживания '+({alpha:'α',beta:'β',gamma:'γ'}[name]),meaning,
    formula+f`,\qquad \theta^*=\arg\min_\theta \mathrm{SSE}(\theta)`,d.params[name],[...vars,['SSE','Целевая функция',d.sse]],
    {substitution:name==='alpha'?updateLevel:symbol+'='+n(d.params[name]),limit:'Оценивание '+(opt?.method??'численным методом')+'. Допустимые значения 0 ≤ α ≤ 1, 0 ≤ β ≤ α для тренда и 0 ≤ γ ≤ 1 − α для сезонности.'});
  const initial=(part:'level'|'trend'|'seasonal',end=false)=>{
    const state=end?d.final:d.initial;
    const value=(x:number|number[]|null|undefined)=>Array.isArray(x)?x.map(fmt).join('; '):x;
    const title=(end?'Конечное':'Начальное')+' состояние: '+({level:'уровень',trend:'тренд',seasonal:'сезонный цикл'}[part]);
    return at(title,end?'Последнее состояние после обновлений на истории.':'Совместно оценённое начальное состояние для минимизации одношаговой SSE.',
      end?f`x_T=F_\theta(x_{T-1},y_T)`:f`x_0^*=\arg\min_{x_0,\theta}\mathrm{SSE}`,value(state[part]),
      [['x₀','Стартовое приближение оптимизатора',value(opt?.[part])],['x₀*','Оценённое начальное состояние',value(d.initial[part])],['x_T','Конечное состояние',value(d.final[part])]],
      {substitution:Array.isArray(state[part])?f`x=\left[${(state[part] as number[]).slice(0,4).map(n).join(',')}${(state[part] as number[]).length>4?',\\ldots':''}\right]`:f`x=${n(state[part] as number)}`,
        limit:'Стартовое приближение задаёт начальную точку поиска и может отличаться от оценённого начального состояния.'});
  };
  const errorRows=d.centered;
  const mean=d.residual_mean;
  const errors=()=>({headers:['Дата','Факт','Одношаговый прогноз','Остаток','Квадрат остатка'],
    rows:d.states.filter(x=>x.error!=null).map(x=>[x.date,x.actual,x.point,x.error,Number(x.error)**2])});
  const errIndex=d.residual_indices?.indexOf(history)??(history-(r.model==='naive'?1:0));
  const centered=d.centered[errIndex];
  const sse=at('Сумма квадратов ошибок (SSE)','Целевая функция оптимизации сглаживания; для наивной модели описывает размер ошибок без оптимизации.',objective,d.sse,[['Nₑ','Количество остатков',d.states.filter(row=>row.error!=null).length],['Σe²','Сумма квадратов',d.sse]],{substitution:f`\sum_t e_t^2=${n(d.sse)}`,table:errors});
  return {
    'SSE по истории':sse,'Значение целевой функции':sse,
    'α':coef('alpha',f`\alpha`,alpha,'Вес нового наблюдения при обновлении уровня; большее значение ускоряет реакцию уровня.'),
    'β':coef('beta',f`\beta`,beta,'Вес нового приращения уровня при обновлении тренда.'),
    'γ':coef('gamma',f`\gamma`,gamma,'Вес нового сезонного отклонения при обновлении сезонного состояния.'),
    'Начальный уровень':initial('level'),'Начальный тренд':initial('trend'),'Начальное состояние':initial('seasonal'),
    'Последний уровень':initial('level',true),'Последний тренд':initial('trend',true),'Конечное состояние':initial('seasonal',true),
    'Итерации':at('Количество итераций оптимизации','Число итераций, сообщённое оптимизатором.',f`k=\operatorname{nit}`,opt?.iterations,[['nit','Итерации',opt?.iterations]],{substitution:opt?f`k=${opt.iterations}`:undefined,limit:'Число итераций отличается от числа вычислений целевой функции.'}),
    'Сходимость':at('Статус сходимости','Statsmodels проверяет успешное завершение оптимизации по флагу SciPy.',f`\mathrm{accepted}=\mathrm{success}\wedge\operatorname{finite}(\mathrm{SSE})`,opt?.converged?'Подтверждена':null,[['success','Статус оптимизатора',opt?.converged?'Да':null]],{substitution:opt?.converged?f`\mathrm{success}=\mathrm{true}`:undefined,limit:'Успех оптимизации не гарантирует глобальный минимум.'}),
    'φ':at('Коэффициент затухания φ','Вес предыдущего тренда при переходе на один шаг. Численно оценён вместе с остальными состояниями и параметрами по одношаговой SSE.',
      f`\phi^*=\arg\min_{\phi\in[0.8,\,0.995]}\mathrm{SSE},\quad \lim_{h\to\infty}\sum_{j=1}^h\phi^j=\frac{\phi}{1-\phi}`,
      phi,[...vars,['SSE','Одношаговая SSE',d.sse]],{substitution:phi!=null?f`\phi=${n(phi)},\quad \frac{${n(phi)}}{1-${n(phi)}}=${n(phi/(1-phi))}`:undefined,
        limit:'У обычного Холта вес равен единице на каждом шаге и трендовый вклад равен hb. Сезонная поправка повторяется и в модели с затуханием.'}),
    'Уровень':at('Обновлённый уровень · '+current.date,'Сглаженный уровень после текущего наблюдения.',alpha,current.level,vars,{substitution:updateLevel}),
    'Тренд':at('Обновлённый тренд · '+current.date,'Сглаженное приращение уровня после текущего наблюдения.',beta,current.trend,vars,{substitution:f`${n(d.params.beta)}(${n(current.level)}-${n(level)})+(1-${n(d.params.beta)})\cdot(${trendSub})=${n(current.trend)}`}),
    'Сезонность':at('Сезонное состояние · '+current.date,'Обновление сезонного эффекта текущей фазы.',gamma,current.seasonal,vars,{substitution:f`${n(d.params.gamma)}(${n(current.actual)}-(${levelSub}))+(1-${n(d.params.gamma)})\cdot${n(season)}=${n(current.seasonal)}`}),
    'Одношаговый прогноз':at('Одношаговый прогноз · '+current.date,'Прогноз, вычисленный из состояний до обновления текущим наблюдением.',
      r.model==='naive'?f`\hat y_{t|t-1}=y_{t-1}`:f`\hat y_{t|t-1}=${before}${m?'+s_{t-m}':''}`,current.point,vars,
      {substitution:current.point==null?undefined:r.model==='naive'?n(previous?.actual)+'='+n(current.point):f`${levelSub}${m?'+('+n(season)+')':''}=${n(current.point)}`,unavailable:'Для первого наблюдения наивной модели предыдущего значения нет.'}),
    'Ошибка':at('Одношаговый остаток · '+current.date,'Разность наблюдения и одношагового прогноза.',f`e_t=y_t-\hat y_{t|t-1}`,current.error,[['y','Факт',current.actual],['ŷ','Прогноз',current.point]],{substitution:current.error==null?undefined:f`${n(current.actual)}-(${n(current.point)})=${n(current.error)}`}),
    'Средний остаток':at('Средний остаток','Среднее одношаговых остатков до центрирования.',f`\bar e=\frac1{N_e}\sum_t e_t`,mean,[['Nₑ','Доступные остатки',errorRows.length]],{substitution:f`\frac{${d.residual_sum==null?'\\sum_t e_t':n(d.residual_sum)}}{${errorRows.length}}=${n(mean)}`,table:errors}),
    'Центрированный остаток':at('Центрированный остаток · '+current.date,'Остаток за вычетом среднего, используемый в бутстрэпе.',f`e_t^c=e_t-\bar e`,centered,[['eₜ','Исходный остаток',current.error],['ē','Средний остаток',mean]],{substitution:centered==null?undefined:f`${n(current.error)}-(${n(mean)})=${n(centered)}`}),
    'Последнее наблюдение':at('Последнее наблюдение','База для наивного прогноза.',f`\hat y_{T+h}=y_T`,d.final.last,[['T','Конец истории',d.states.at(-1)?.date]],{substitution:f`y_T=${n(d.final.last)}`}),
  };
}

export function residualHelp(r:Result){
  const d=r.details, test=d.diagnostics, count=test?.count??d.centered.length;
  const a=acfHelp(test?.acf,'Одношаговые остатки модели «'+names[r.model]+'», оценённой на всём ряде.',count,test?.cross,test?.total);
  const vars:Help['vars']=[['Nₑ','Количество остатков',count],['L','Количество учитываемых лагов',test?.lag],['Q','Статистика Льюнга — Бокса',test?.q],['p','Ориентировочное p-значение',test?.p]];
  const interpretation=test?(test.p<.05?'На уровне 5% отвергается гипотеза нулевых автокорреляций на рассматриваемых лагах.':'На уровне 5% оснований отвергнуть гипотезу нулевых автокорреляций недостаточно. Это не доказывает независимость.'):'Диагностика недоступна.';
  const extra={source:a.source,interpretation,limit:'Приближение χ² с L степенями свободы без поправки на оценивание параметров. Требуются хотя бы 15 непостоянных остатков.',table:test?{headers:['Лаг','ACF остатков'],rows:test.acf.slice(1,test.lag+1).map((v,i)=>[i+1,v])}:undefined};
  return {
    acf:a,
    q:make('Статистика Q Льюнга — Бокса','Проверяет совместную гипотезу нулевых автокорреляций на лагах от 1 до L.',f`Q=N_e(N_e+2)\sum_{j=1}^{L}\frac{\rho_j^2}{N_e-j}`,test?.q,vars,{...extra,substitution:test?f`${count}(${count}+2)\sum_{j=1}^{${test.lag}}\frac{\rho_j^2}{${count}-j}=${n(test.q)}`:undefined}),
    p:make('p-значение теста Льюнга — Бокса','Вероятность не меньшего Q при нулевой гипотезе и используемом приближении.',f`p=P(\chi^2_L\ge Q)`,test?.p,vars,{...extra,substitution:test?f`P(\chi^2_{${test.lag}}\ge${n(test.q)})=${n(test.p)}`:undefined}),
    lag:make('Число лагов теста','Глубина совместной проверки автокорреляций.',f`L=\min(10,\lfloor N_e/5\rfloor)`,test?.lag,vars,{...extra,substitution:test?f`\min(10,\lfloor ${count}/5\rfloor)=${test.lag}`:undefined}),
  };
}

