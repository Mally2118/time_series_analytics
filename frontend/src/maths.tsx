import { useEffect, useState } from 'react';
import katex from 'katex';
import { api, fmt } from './types';
import type { Bin, Config, Dataset, Model, Result } from './types';
import { Chart } from './charts';
import { Metrics, Panel, Table } from './components';
import { MetricHelp } from './MetricHelp';
import { n as mathNumber, seriesHelp } from './metricDefinitions';
import { forecastHelp, modelHelp, scoreHelp } from './modelHelp';

export function Formula({children}:{children:string}) {
  return <div className="formula" dangerouslySetInnerHTML={{__html:katex.renderToString(children,{displayMode:true,throwOnError:true})}}/>;
}

const f=String.raw;
const undamped = {
  naive: [String.raw ` \hat y_{t|t-1}=y_{t-1},\qquad \hat y_{T+h|T}=y_T `],
  holt: [
    String.raw ` \hat y_{t|t-1}=\ell_{t-1}+b_{t-1} `,
    String.raw ` \ell_t=\alpha y_t+(1-\alpha)(\ell_{t-1}+b_{t-1}) `,
    String.raw ` b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1} `,
    String.raw ` \hat y_{T+h|T}=\ell_T+hb_T `
  ],
  winters: [
    String.raw ` \hat y_{t|t-1}=\ell_{t-1}+b_{t-1}+s_{t-m} `,
    String.raw ` \ell_t=\alpha(y_t-s_{t-m})+(1-\alpha)(\ell_{t-1}+b_{t-1}) `,
    String.raw ` b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1} `,
    String.raw ` s_t=\gamma(y_t-\ell_{t-1}-b_{t-1})+(1-\gamma)s_{t-m} `,
    String.raw ` \hat y_{T+h|T}=\ell_T+hb_T+s_{T-m+1+((h-1)\bmod m)} `
  ]
};
const damp = (formula:string)=>formula.replaceAll(f`b_{t-1}`,f`\phi b_{t-1}`).replace('hb_T',f`b_T\sum_{j=1}^h\phi^j`);
const formulas:Record<Model,string[]> = {...undamped,
  ses:[f`\hat y_{t|t-1}=\ell_{t-1},\qquad \ell_t=\alpha y_t+(1-\alpha)\ell_{t-1},\qquad \hat y_{T+h|T}=\ell_T`],
  damped_holt:undamped.holt.map(damp),
  arima:[f`\Phi(B)(1-B)^d(y_t-\mu)=\Theta(B)\varepsilon_t`],
  ensemble:[f`\hat y_{T+h}=\sum_j w_j\hat y_{j,T+h}`],
};
const scale = String.raw ` \operatorname{MAE}=\frac{\sum|e_i|}{k},\quad
  \operatorname{MSE}=\frac{\sum e_i^2}{k},\quad
  \operatorname{RMSE}=\sqrt{\operatorname{MSE}},\quad
  \operatorname{MAPE}=\frac{100}{k}\sum\left|\frac{e_i}{y_i}\right| `;
const residualFormula = String.raw `e_t=y_t-\hat y_{t|t-1},\quad e_t^c=e_t-\bar e`;
const quantileFormula = String.raw `[Q_{(1-c)/2}(Y_h^*),\,Q_{(1+c)/2}(Y_h^*)]`;

export function ModelFormula({model}:{model:Model}) {
  return <>{formulas[model].map(f=><Formula key={f}>{f}</Formula>)}
    <p>{model==='naive'?'y — фактическое наблюдение, t — шаг внутри истории, T — конец истории, h — шаг вперёд. На первом наблюдении одношаговая ошибка не определена.':
      'y — наблюдение, ŷ — прогноз, ℓ — сглаженный уровень, α — коэффициент сглаживания. t — шаг внутри ряда, T — конец истории, h — шаг вперёд.'}
    {(model!=='naive'&&model!=='ses')&&' b — тренд на шаг, β — вес изменения уровня в его обновлении.'}
    {model==='winters'&&' s — аддитивное сезонное состояние, γ — коэффициент его обновления, m — длина цикла.'}
    {model.startsWith('damped')&&' φ — коэффициент затухания. Оптимизатор оценивает его в границах Statsmodels [0,8; 0,995]. Сумма весов тренда стремится к φ/(1−φ).'}</p>
    {model!=='naive'&&<>
      <Formula>{String.raw`\operatorname{SSE}=\sum_{t=1}^{N}(y_t-\hat y_{t\mid t-1})^2`}</Formula>
      <p>Statsmodels совместно оценивает коэффициенты сглаживания и начальные состояния минимизацией SSE одношаговых ошибок. Оптимизатор ограничивает β ≤ α и, для сезонной модели, γ ≤ 1 − α.</p>
      <details><summary>Как задаются стартовые приближения</summary>
        <p>При длине ряда меньше 10 + 2⌊m/2⌋ библиотека использует простой старт. Для Холта m = 0, начальный уровень равен первому наблюдению, тренд — разности первых двух наблюдений. Для Хольта–Уинтерса уровень равен среднему первого цикла, тренд — среднему межцикловому приращению на шаг, сезонные состояния — отклонения первого цикла от его среднего.</p>
        <p>На более длинном ряде стартовая эвристика использует регрессию по первым десяти доступным наблюдениям. Для сезонной модели перед регрессией выделяется сезонность по отклонениям от центрированного скользящего среднего. В таблице показаны состояния, полученные после численной оптимизации.</p>
      </details>
    </>}
  </>;
}

export function Methodology() {
  return <div className="methodology">
    <Panel title="Компоненты временного ряда"><p>Временной ряд — последовательность наблюдений, упорядоченных по времени. Тренд описывает долгосрочное направление изменений. Сезонность описывает повторяющиеся колебания с фиксированным периодом. Календарная частота задаёт возможную длину цикла. На странице анализа аддитивная декомпозиция оценивается скользящим средним, а ACF показывает связь ряда с его собственными лагами.</p></Panel>
    <Panel title="Наивная модель"><p>Последнее наблюдение переносится на все будущие периоды. Эта модель служит базой сравнения.</p><ModelFormula model="naive"/></Panel>
    <Panel title="Метод Холта"><p>Экспоненциальное сглаживание обновляет состояния с учётом текущего наблюдения. Метод Холта оценивает уровень и линейный тренд.</p><ModelFormula model="holt"/></Panel>
    <Panel title="Метод Хольта–Уинтерса"><p>Аддитивная модель добавляет к уровню и тренду повторяющиеся сезонные сдвиги. Для обучения нужны минимум два полных цикла и запас наблюдений для оценки состояний.</p><ModelFormula model="winters"/></Panel>
    <Panel title="Простое экспоненциальное сглаживание"><ModelFormula model="ses"/></Panel>
    <Panel title="Метод Холта с затуханием"><ModelFormula model="damped_holt"/></Panel>
    <Panel title="ARIMA"><Formula>{formulas.arima[0]}</Formula><p>p задаёт порядок авторегрессии, d — число разностей, q — порядок скользящего среднего.
      Порядок разностей проверяется только на обучении. При фиксированном d сравнивается AIC кандидатов.</p></Panel>
    <Panel title="Оценка точности и выбор модели"><p>Первые ⌊0,8N⌋ наблюдений используются для обучения, остальные — для проверки многошагового прогноза из одной точки. Перемешивание нарушает порядок времени и позволяет использовать будущие значения при обучении. После сравнения по MAE модель обучается на всей истории.</p>
    <Formula>{scale}</Formula><p>Здесь k — размер проверки, e — разность факта и прогноза. MAE усредняет абсолютные отклонения, MSE — квадраты отклонений, RMSE возвращает ошибку к исходной шкале. MAPE измеряется в процентах и требует ненулевых фактических значений. Значения около нуля делают MAPE нестабильной.</p></Panel>
    <Panel title="Прогнозные интервалы и ограничения"><Formula>{residualFormula}</Formula><Formula>{quantileFormula}</Formula>
    <p>Интервал описывает неопределённость отдельного будущего наблюдения на каждом шаге. Для каждой из 5000 траекторий ошибки выбираются с возвращением из центрированных остатков. Наивная модель накапливает ошибки, а модели сглаживания обновляют уровень, тренд и сезонность по смоделированному наблюдению. Квантили берутся отдельно на каждом шаге.</p>
    <p>Бутстрэп предполагает независимые ошибки с устойчивым распределением. Покрытие зависит от автокорреляции, изменчивости дисперсии и структурных сдвигов. Интервалы условны на оценённых параметрах. Модели используют один регулярный ряд, аддитивную сезонность и линейный тренд. Внешние факторы и ограничения диапазона не моделируются.</p></Panel>
    <Panel title="Источники"><ul>
      <li><a href="https://otexts.com/fpp3/exponential-smoothing.html" target="_blank" rel="noreferrer">Hyndman, Athanasopoulos. Forecasting: Principles and Practice. Экспоненциальное сглаживание</a></li>
      <li><a href="https://otexts.com/fpp3/toolbox.html" target="_blank" rel="noreferrer">Hyndman, Athanasopoulos. Оценка точности, проверка и прогнозные интервалы</a></li>
      <li><a href="https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html" target="_blank" rel="noreferrer">Statsmodels. Аддитивные модели экспоненциального сглаживания</a></li>
    </ul></Panel>
  </div>;
}

type MathProps={result:Result;config:Config;data:Dataset;busy:boolean;onModel:(m:Model)=>void};
export function Mathematics(props:MathProps){
  if(props.result.details.ensemble)return <EnsembleMath {...props}/>;
  return props.result.details.arima?<ArimaMath {...props}/>:<SmoothingMath {...props}/>;
}

function EnsembleMath({result,config}:MathProps){
  const [step,setStep]=useState(0);
  const info=result.details.ensemble!;
  const row=result.forecast[step];
  return <Panel title="Веса и прогноз ансамбля" help={forecastHelp(result,step)['Модель']}>
    <Formula>{formulas.ensemble[0]}</Formula>
    <label>Прогнозный период<select value={step} onChange={e=>setStep(Number(e.target.value))}>
      {result.forecast.map((r,i)=><option value={i} key={r.date}>{r.date}</option>)}
    </select></label>
    <Table headers={['Модель','Окно','Вес','Прогноз','Вклад']}
      rows={info.members.map(m=>[config.models[m.id],m.window??'Вся история',m.weight,m.points[step],m.weight*m.points[step]])}/>
    <Metrics help={forecastHelp(result,step)} items={[[ 'Точечный прогноз',row.point],['Нижняя граница',row.lower],['Верхняя граница',row.upper]]}/>
    <p>Совместные ошибки компонентов взяты на {info.count} отсечениях с {info.start} до {info.end}. Интервал условен на выбранных весах. Перекрывающиеся окна дают зависимые ошибки.</p>
  </Panel>;
}

function ArimaMath({result,config,busy,onModel}:MathProps){
  const [step,setStep]=useState(0);
  const model=result.details.arima!;
  const [p,d,q]=model.order;
  const row=result.forecast[step];
  const help=forecastHelp(result,step);
  const ar=model.ar.map((value,i)=>f`-(${mathNumber(value)})B^{${i+1}}`).join('');
  const ma=model.ma.map((value,i)=>f`+(${mathNumber(value)})B^{${i+1}}`).join('');
  return <>
    <Panel title={`ARIMA(${p}, ${d}, ${q})`} help={help['Модель']}>
      <label>Модель<select aria-label="Модель" value={result.model} disabled={busy} onChange={e=>onModel(e.target.value as Model)}>
        {result.comparison.scores.map(s=><option key={s.id} value={s.id} disabled={!!s.excluded}>{config.models[s.id]}</option>)}
      </select></label>
      <Formula>{formulas.arima[0]}</Formula>
      <Formula>{f`(1${ar})(1-B)^{${d}}(y_t-${mathNumber(model.mean??0)})=(1${ma})\varepsilon_t`}</Formula>
      <p>B — оператор лага. μ оценивается при d = 0. Для d &gt; 0 модель без дрейфа.
        При оценке из ряда вычтено {fmt(model.center)} и результат поделён на {fmt(model.scale)}.</p>
      <Formula>{f`\mathrm{AIC}=2k-2\ln L=2\cdot${model.k}-2(${mathNumber(model.llf)})=${mathNumber(model.aic)}`}</Formula>
      <p>AIC рассчитан на масштабированном ряде при фиксированном d. Меньшее значение предпочтительно среди сошедшихся кандидатов с тем же d.</p>
      <Table headers={['p','q','AIC']} rows={model.candidates.map(c=>[c.p,c.q,c.aic??'Исключён'])}/>
      <h3>ADF на обучении</h3>
      <p>Нулевая гипотеза ADF — единичный корень. Малое p даёт основания её отклонить. Разность добавляется, если обе проверки с лагами 0 и 3 дают p ≥ 0,05, а дисперсия следующей разности падает хотя бы на 10%. Проверка требует 20 значений после дифференцирования. На коротких рядах мощность ADF ограничена.</p>
      <Table headers={['Разностей','ADF (0)','p (0)','ADF (3)','p (3)']} rows={model.adf.map(a=>[a.d,a.statistic[0],a.p[0],a.statistic[1],a.p[1]])}/>
    </Panel>
    <Panel title="Будущий прогноз">
      <label>Прогнозный период<select value={step} onChange={e=>setStep(Number(e.target.value))}>
        {result.forecast.map((r,i)=><option key={r.date} value={i}>{r.date}</option>)}
      </select></label>
      <Metrics help={help} items={[[ 'Точечный прогноз',row.point],['Нижняя граница',row.lower],['Верхняя граница',row.upper]]}/>
      <p>Фильтр Калмана даёт условное среднее и стандартную ошибку прогноза. Границы рассчитаны по нормальному распределению ошибки при оценённых параметрах. У моделей сглаживания интервалы получены из бутстрэпа остатков.</p>
    </Panel>
    <Panel title="Одношаговая история"><p>SSE = {fmt(result.details.sse)}. Начальные шаги фильтра исключаются из расчёта остатков.</p>
      <Table headers={['Дата','Факт','Прогноз','Остаток']} rows={result.details.states.map(r=>[r.date,r.actual,r.point,r.error])}/>
    </Panel>
  </>;
}

function SmoothingMath({result,config,data,busy,onModel}:MathProps) {
  const [step,setStep]=useState(1);
  const [history,setHistory]=useState(0);
  const [bins,setBins]=useState<Bin[]>([]);
  const [issue,setIssue]=useState('');
  const d=result.details;
  const row=result.forecast[step-1];
  const component=d.components[step-1];
  const score=result.comparison.scores.find(s=>s.id===result.model)!;
  useEffect(()=>{
    const controller=new AbortController();
    setBins([]);setIssue('');
    api<{histogram:Bin[]}>('/calculations/'+result.id+'?step='+step,{signal:controller.signal})
      .then(data=>setBins(data.histogram)).catch(e=>{if(!controller.signal.aborted)setIssue(e.message);});
    return ()=>controller.abort();
  },[result.id,step]);
  const seasonal=d.period!=null;
  const smooth=result.model!=='naive';
  const trending=d.params.beta!=null;
  const subs = fmt(component.base)+(trending?' + '+fmt(component.factor??step)+' × ('+fmt(d.final.trend)+')':'')+
    (seasonal?' + ('+fmt(component.seasonal)+')':'');
  const stateFields = ['date','actual',...(smooth?['level']:[]),...(trending?['trend']:[]),...(seasonal?['seasonal']:[]),'point','error'];
  const t=d.states[history];
  const prior=d.states[history-1];
  const l=fmt(prior?.level??d.initial.level);
  const b=fmt(prior?.trend??d.initial.trend);
  const carriedTrend=d.params.phi==null?b:fmt(d.params.phi)+' × ('+b+')';
  const carriedLevel=l+(trending?' + ('+carriedTrend+')':'');
  const m=d.period??0;
  const s=fmt(m?(d.states[history-m]?.seasonal??d.initial.seasonal?.[history]):0);
  const a=fmt(d.params.alpha), beta=fmt(d.params.beta), gamma=fmt(d.params.gamma);
  const y=fmt(t.actual), fitted=fmt(t.point), nextLevel=fmt(t.level);
  const predHelp=forecastHelp(result,step-1);
  const stateHelp=modelHelp(result,history);
  const residualRows=d.residual_indices?.map(i=>({r:d.states[i],i}))??
    d.states.map((r,i)=>({r,i})).filter(({r})=>r.error!=null);
  return <>
    <Panel title="Модель и прогнозный период"><div className="fields">
    <label><span>Модель <MetricHelp help={predHelp['Модель']}/></span><select aria-label="Модель" value={result.model} disabled={busy} onChange={e=>onModel(e.target.value as Model)}>
      {result.comparison.scores.map(s=><option key={s.id} value={s.id} disabled={!!s.excluded}>{config.models[s.id]}</option>)}
    </select></label>
    <label><span>Прогнозный период <MetricHelp help={predHelp['Прогнозный шаг']}/></span><select aria-label="Прогнозный период" value={step} onChange={e=>setStep(Number(e.target.value))}>
      {result.forecast.map((r,i)=><option key={r.date} value={i+1}>{i+1} · {r.date}</option>)}
    </select></label></div></Panel>
    <Panel title="Оценивание параметров модели">
      <ModelFormula model={result.model}/>
      <Metrics help={{...stateHelp,'Сезонный период':seriesHelp(data)['Возможный сезонный цикл']}} items={[[ 'SSE по истории',d.sse],...(smooth?[
        ['α',d.params.alpha],['Начальный уровень',d.initial.level],['Последний уровень',d.final.level],
      ] as [string,number|undefined][]:[['Последнее наблюдение',d.final.last]] as [string,number][]),
      ...(trending?[['β',d.params.beta],['Начальный тренд',d.initial.trend],['Последний тренд',d.final.trend]] as [string,number][]:[]),
      ...(d.params.phi!=null?[['φ',d.params.phi]] as [string,number][]:[]),
      ...(seasonal?[['γ',d.params.gamma],['Сезонный период',d.period]] as [string,number|null][]:[])]}/>
      {seasonal&&<Table help={stateHelp} headers={['Позиция в цикле','Начальное состояние','Конечное состояние']}
        cellHelp={(i,label)=>{
          if(!stateHelp[label])return;
          const value=(label==='Начальное состояние'?d.initial:d.final).seasonal![i];
          return {...stateHelp[label],value,substitution:'s_{'+(i+1)+'}='+mathNumber(value),
            vars:[...stateHelp[label].vars,['j','Позиция в цикле',i+1]]};
        }}
        rows={d.initial.seasonal!.map((n,i)=>[i+1,n,d.final.seasonal![i]])}/>}
      {d.optimization&&<p>{d.optimization.method} · Сходимость <MetricHelp help={stateHelp['Сходимость']}/> подтверждена · Итераций <MetricHelp help={stateHelp['Итерации']}/> {d.optimization.iterations}.
        {d.optimization.starts===2&&(' Выбрана меньшая SSE среди сошедшихся решений с двумя стартами Statsmodels. Выбранный старт '+(d.optimization.gridStart?'с поиском по сетке.':'со стандартной инициализацией.'))}
        {' '}Стартовые состояния · уровень {fmt(d.optimization.level)}{trending?', тренд '+fmt(d.optimization.trend):''}{seasonal?', сезонные состояния '+d.optimization.seasonal.map(fmt).join(', '):''}.</p>}
    </Panel>
    <Panel title="Итоговый точечный прогноз" help={predHelp['Точечный прогноз']}>
      <h3>Подстановка для {row.date}</h3><div className="substitution">{subs} = <strong>{fmt(row.point)}</strong></div>
      <p>Шаг <MetricHelp help={predHelp['Прогнозный шаг']}/> {step}. Вклад тренда <MetricHelp help={predHelp['Вклад тренда']}/> {fmt(component.trend)}.{seasonal&&<> Вклад сезонности <MetricHelp help={predHelp['Вклад сезонности']}/> {fmt(component.seasonal)}. Позиция сезонного состояния в конечном массиве: {((step-1)%m)+1}.</>}</p>
      <p className="muted">Уровень, тренд и сезонное состояние берутся из последних состояний модели, обученной на всей истории. В таблице показаны состояния после обработки соответствующего наблюдения. В подстановке значения округлены для отображения.</p>
    </Panel>
    <Panel title="Одношаговые расчёты по истории">
      <div className="fields"><label>Историческая дата<select value={history} onChange={e=>setHistory(Number(e.target.value))}>
        {d.states.map((r,i)=><option key={i} value={i}>{r.date}</option>)}
      </select></label></div>
      <div className="substitution">
        <p>Факт: {y}. Прогноз <MetricHelp help={stateHelp['Одношаговый прогноз']}/>: {smooth?carriedLevel+(seasonal?' + ('+s+')':'')+' = ':prior?fmt(prior.actual)+' = ':''}{fitted}.</p>
        {t.error!=null&&<p>Ошибка <MetricHelp help={stateHelp['Ошибка']}/>: {y} − ({fitted}) = {fmt(t.error)}.</p>}
        {smooth&&<>
          <p>Уровень <MetricHelp help={stateHelp['Уровень']}/>: {a} × ({y}{seasonal?' − ('+s+')':''}) + (1 − {a}) × ({carriedLevel}) = {nextLevel}.</p>
          {trending&&<p>Тренд <MetricHelp help={stateHelp['Тренд']}/>: {beta} × ({nextLevel} − ({l})) + (1 − {beta}) × ({carriedTrend}) = {fmt(t.trend)}.</p>}
          {seasonal&&<p>Сезонность <MetricHelp help={stateHelp['Сезонность']}/>: {gamma} × ({y} − ({carriedLevel})) + (1 − {gamma}) × ({s}) = {fmt(t.seasonal)}.</p>}
        </>}
      </div>
      <Table help={stateHelp} cellHelp={(i,label)=>stateHelp[label]?modelHelp(result,i)[label]:undefined}
      headers={['Дата','Факт',...(smooth?['Уровень']:[]),...(trending?['Тренд']:[]),...(seasonal?['Сезонность']:[]),'Одношаговый прогноз','Ошибка']}
      rows={d.states.map(r=>stateFields.map(key=>r[key]))}/></Panel>
    <Panel title="Бутстрэп остатков"><Formula>{residualFormula}</Formula><Formula>{quantileFormula}</Formula>
      {smooth&&<Formula>{f`y_t^*=\hat y_{t|t-1}^*+\varepsilon_t,\quad
        \ell_t^*=\ell_{t-1}^*+${trending?f`\phi b_{t-1}^*+`:''}\alpha\varepsilon_t
        ${trending?f`,\quad b_t^*=\phi b_{t-1}^*+\alpha\beta\varepsilon_t`:''}
        ${seasonal?f`,\quad s_t^*=s_{t-m}^*+\gamma\varepsilon_t`:''}`}</Formula>}
      {smooth&&result.trajectory&&<p>Первая симуляция · ε₁ = {fmt(result.trajectory[0])} − ({fmt(result.forecast[0].point)}) =
        {' '}{fmt(result.trajectory[0]-result.forecast[0].point)}. α = {a}{trending?', β = '+beta+', φ = '+fmt(d.params.phi??1):''}{seasonal?', γ = '+gamma:''}.</p>}
      <Metrics help={{...stateHelp,...predHelp,'Уровень':predHelp['Уровень интервала']}} items={[[ 'Средний остаток',d.residual_mean],['Симуляции',d.paths],['Начальное число',result.seed],
        ['Уровень',Math.round(result.confidence*100)+'%'],['Нижний квантиль',d.quantiles[0]],['Верхний квантиль',d.quantiles[1]],
        ['Нижняя граница',row.lower],['Верхняя граница',row.upper]]}/>
      <p>Границы получены как эмпирические квантили отсортированных симуляций на выбранном шаге. Интервалы поточечные и условные на оценённых параметрах. Покрытие зависит от устойчивости распределения остатков и их зависимости во времени.</p>
      {result.trajectory&&<details><summary>Первая смоделированная траектория</summary>
        <Table headers={['Дата','Смоделированное значение']} rows={result.trajectory.map((x,i)=>[result.forecast[i].date,x])}/>
      </details>}
      {issue?<p role="alert">{issue}</p>:bins.length?<Chart labels={bins.map(b=>fmt(b.lower)+' – '+fmt(b.upper))}
        series={[{type:'bar',name:'Траектории',data:bins.map(b=>b.count)}]} zoom={false} label="Гистограмма смоделированных прогнозных значений"/>:<p>Загрузка гистограммы…</p>}
      <details><summary>Центрированные остатки</summary><Table headers={['Дата','Исходный остаток','Центрированный остаток']}
        help={{'Исходный остаток':stateHelp['Ошибка'],'Центрированный остаток':stateHelp['Центрированный остаток']}}
        cellHelp={(i,label)=>label==='Дата'?undefined:modelHelp(result,residualRows[i].i)[label==='Исходный остаток'?'Ошибка':label]}
        rows={residualRows.map(({r},i)=>[r.date,r.error,d.centered[i]])}/></details>
    </Panel>
    <Panel title="Ошибки на проверочной выборке"><Formula>{scale}</Formula>
      <p className="substitution">MAE <MetricHelp help={scoreHelp('mae',score)}/> = {fmt(score.absolute_sum)} / {score.validation!.length} = {fmt(score.mae)}<br/>
        MSE <MetricHelp help={scoreHelp('mse',score)}/> = {fmt(score.square_sum)} / {score.validation!.length} = {fmt(score.mse)}<br/>
        RMSE <MetricHelp help={scoreHelp('rmse',score)}/> = √({fmt(score.mse)}) = {fmt(score.rmse)}<br/>
        MAPE <MetricHelp help={scoreHelp('mape',score)}/> {score.mape!=null?'= '+fmt(score.mape)+'%':'не определена'}</p>
      <Table headers={['Дата','Отсечение','Шаг','Факт','Прогноз','Ошибка','Абсолютная ошибка','Квадрат ошибки']}
        rows={score.validation!.map(r=>[r.date,r.origin,r.step,r.actual,r.point,r.error,r.absolute,r.square])}/>
    </Panel>
  </>;
}

