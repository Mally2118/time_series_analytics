// Run with node guide.mjs after installing Playwright Chromium.
import { chromium } from '@playwright/test';
import { mkdirSync } from 'node:fs';
mkdirSync('public',{recursive:true});
const browser = await chromium.launch();
try {
  const page = await browser.newPage({viewport:{width:793,height:1122}});
  await page.setContent(`<!doctype html><html lang="ru"><meta charset="utf-8">
  <title>TimeSeries Analytics — первый прогноз</title>
  <style>
  @page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;padding:40px 56px;font:16px/1.4 Arial,sans-serif;color:#233249}
  header,footer{display:flex;justify-content:space-between;color:#435575;font-size:15px}
  header{border-bottom:1px solid #ccd5e2;padding-bottom:16px}
  h1{font-size:38px;letter-spacing:-1px;margin:28px 0 4px}p{margin:4px 0}
  h2{font-size:21px;margin:24px 0 4px}b,a{color:#2049bc}h2 b{margin-right:12px}
  aside{background:#f1f5fb;padding:16px 20px;margin-top:24px;border-radius:12px}
  footer{margin-top:32px;border-top:1px solid #ccd5e2;padding-top:16px}
  </style><header><b>TimeSeries Analytics</b><span>Краткое руководство</span></header>
  <h1>Как получить первый прогноз</h1>
  <p>Посмотрите, как менялся показатель, сравните модели на известных данных и получите оценку на следующие месяцы, кварталы или годы.</p>
  <h2><b>1</b>Подготовьте таблицу</h2>
  <p>В Excel или CSV укажите дату и значение в отдельных столбцах. Например, для продаж за январь внесите 01.01.2025 и 120, за февраль — 01.02.2025 и 135. Можно начать с демопримера на обзоре.</p>
  <h2><b>2</b>Загрузите и проверьте данные</h2>
  <p>В разделе «Загрузка данных» выберите файл и оба столбца. Проверьте даты, единицы и пропуски. Подтвердите загрузку. Проверьте на графике возможные опечатки.</p>
  <h2><b>3</b>Сравните модели</h2>
  <p>Модель с наименьшей MAE в среднем ошибалась меньше остальных на проверке. Если продажи измеряются в штуках, MAE = 4 означает среднюю абсолютную ошибку в четыре штуки. Запись 2e−6 означает 0,000002.</p>
  <h2><b>4</b>Постройте прогноз</h2>
  <p>Откройте «Прогнозирование», оставьте автоматический выбор модели и задайте горизонт. Для месячного ряда 6 периодов — это полгода. Нажмите «Построить прогноз». Значения по датам приведены в таблице.</p>
  <aside><svg viewBox="0 0 630 92" width="100%" role="img" aria-label="Условный пример истории и прогноза">
  <path d="M0 74H630M0 42H630" stroke="#d6dfec"/><path d="M360 0V90" stroke="#8495ae" stroke-dasharray="3 4"/>
  <path d="M0 68L60 57L120 65L180 39L240 50L300 22L360 34" stroke="#2453ca" stroke-width="3" fill="none"/>
  <path d="M360 34L625 5V54Z" fill="#148364" opacity=".12"/>
  <path d="M360 34L625 24" stroke="#117553" stroke-width="3" stroke-dasharray="8 5"/>
  <text x="0" y="20" fill="#2453ca">История</text><text x="375" y="82" fill="#117553">Прогноз · условный пример</text></svg>
  <p>Включите интервал, чтобы увидеть диапазон неопределённости. Чем он шире, тем осторожнее стоит использовать точечную оценку. Успех на один шаг вперёд не гарантирует точность на год.</p></aside>
  <footer><a href="https://mally2118.github.io/time_series_analytics/">Открыть TimeSeries Analytics</a><span>Значок «?» поясняет расчёты</span></footer></html>`);
  if(await page.evaluate(()=>document.body.offsetHeight)>1120) throw Error('Guide exceeds one page');
  await page.pdf({path:'public/guide.pdf',preferCSSPageSize:true,printBackground:true});
} finally { await browser.close(); }
