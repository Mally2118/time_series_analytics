import { expect,test } from '@playwright/test';

test.skip(!process.env.PAGES_TEST,'Проверка статической сборки');
test.setTimeout(240_000);
test('статический сайт: импорт Excel и TSV, прогноз, формулы, экспорт и восстановление',async({page})=>{
  const errors:string[]=[];
  const backend:string[]=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{
    const url=new URL(r.url());
    if(url.pathname.startsWith('/api/')||(process.env.ANALYTICS_URL?.startsWith('https:')&&['localhost','127.0.0.1'].includes(url.hostname)))
      backend.push(r.url());
  });
  await page.goto('./');
  await page.getByRole('link',{name:'Загрузка данных'}).click();
  await page.locator('input[type=file]').setInputFiles('../examples/monthly.xlsx');
  await expect(page.getByRole('combobox',{name:'Лист Excel'})).toHaveValue('Sheet1',{timeout:150_000});
  await page.getByRole('button',{name:'Подтвердить загрузку'}).click();
  await expect(page.getByRole('heading',{name:'Описательная статистика'})).toBeVisible();
  await page.getByRole('link',{name:'Прогнозирование'}).click();
  await page.getByRole('button',{name:'Построить прогноз'}).click();
  await expect(page.getByRole('heading',{name:'Прогноз · Хольта–Уинтерса'})).toBeVisible({timeout:50_000});
  await page.getByLabel('Горизонт, периодов').fill('5');
  await page.getByRole('combobox',{name:'Уровень интервала'}).selectOption('0.99');
  await expect(page.getByText('Показан прежний прогноз.',{exact:false})).toBeVisible();
  await page.getByRole('button',{name:'Построить прогноз'}).click();
  await expect(page.locator('tbody tr')).toHaveCount(5);
  for(const [label,ext] of [['CSV','csv'],['Excel','xlsx']]){
    const download=page.waitForEvent('download',{timeout:60_000});
    await page.getByRole('button',{name:label,exact:true}).click();
    expect((await download).suggestedFilename()).toBe('forecast.'+ext);
  }
  await page.getByRole('link',{name:'Математические расчёты'}).click();
  await expect(page.getByRole('img',{name:'Гистограмма смоделированных прогнозных значений'})).toBeVisible();
  await expect(page.locator('annotation').filter({hasText:'\\operatorname{SSE}'})).toHaveCount(1);
  await page.reload();
  await expect(page.getByRole('img',{name:'Гистограмма смоделированных прогнозных значений'})).toBeVisible({timeout:100_000});
  await page.getByRole('link',{name:'Сравнение моделей'}).click();
  await expect(page.getByText('Минимальная MAE',{exact:true})).toBeVisible();
  await page.getByRole('link',{name:'Загрузка данных'}).click();
  await page.locator('input[type=file]').setInputFiles('../examples/annual.tsv');
  await page.getByRole('button',{name:'Подтвердить загрузку'}).click();
  await expect(page.getByRole('heading',{name:'Описательная статистика'})).toBeVisible();
  await page.getByRole('button',{name:'Очистить данные'}).click();
  await expect(page.getByText('Данные не загружены',{exact:true})).toBeVisible();
  expect(errors).toEqual([]);
  expect(backend).toEqual([]);
});

test('экстремальный прогноз, масштабы и скользящая проверка на длинном ряде',async({page})=>{
  const errors:string[]=[];
  page.on('pageerror',error=>errors.push(error.message));
  const observations=Array.from({length:540},(_,i)=>{
    const date=new Date(Date.UTC(1980,i,1)).toISOString().slice(0,10);
    const value=i<427?70+Math.sin(2*Math.PI*i/12):i<432?70-14*(i-426):12.123456789;
    return date+'\t'+value;
  });
  await page.goto('./#upload');
  await page.locator('input[type=file]').setInputFiles({
    name:'turn.tsv',mimeType:'text/tab-separated-values',buffer:Buffer.from(['Date\tValue',...observations].join('\n')),
  });
  await page.getByLabel('Тип показателя').selectOption('Темп прироста',{timeout:150_000});
  await page.getByLabel('Единицы измерения').fill('% год к году');
  await page.getByRole('button',{name:'Подтвердить загрузку'}).click();
  await expect(page.getByRole('heading',{name:'Описательная статистика'})).toBeVisible();
  await page.getByRole('link',{name:'Сравнение моделей'}).click();
  await page.getByRole('button',{name:'Сравнить модели'}).click();
  const chart=page.getByRole('img',{name:'Прогнозы на проверочном периоде'});
  await expect(chart).toBeVisible({timeout:60_000});
  await expect(page.getByText('Сильная линейная экстраполяция.',{exact:false}).first()).toBeVisible();
  await chart.scrollIntoViewIfNeeded();
  const all=await chart.screenshot();
  await page.getByLabel('Режим графика').selectOption('selected');
  await page.getByLabel('Модель на графике').selectOption('holt');
  await expect(chart).toBeVisible();
  expect(await chart.screenshot()).not.toEqual(all);
  const block=chart.locator('..');
  await block.getByRole('button',{name:'1 год',exact:true}).click();
  await expect(block.getByLabel('Конечная дата')).toHaveValue('2024-12-01');
  const zoomed=await chart.screenshot();
  await chart.hover({position:{x:120,y:120}});
  const tooltip=block.locator('.chart-tooltip');
  await expect(tooltip).toContainText('12,1235 % год к году');
  await expect(tooltip).toContainText('относительная');
  await block.getByLabel('Полная точность').check();
  await chart.hover({position:{x:130,y:120}});
  await expect(tooltip).toContainText('12.123456789');
  await block.getByRole('button',{name:'Сбросить масштаб'}).click();
  await expect(block.getByLabel('Начальная дата')).toHaveValue('');
  expect(await chart.screenshot()).not.toEqual(zoomed);
  const beforeVertical=await chart.screenshot();
  const box=(await chart.boundingBox())!;
  await page.mouse.move(box.x+box.width-16,box.y+55);
  await page.mouse.down();
  await page.mouse.move(box.x+box.width-16,box.y+115,{steps:6});
  await page.mouse.up();
  await page.mouse.move(box.x+box.width/2,box.y+3);
  expect(await chart.screenshot()).not.toEqual(beforeVertical);
  await block.getByRole('button',{name:'Сбросить масштаб'}).click();
  const validationPoint={position:{x:Math.floor(box.width*.9),y:120}};
  await chart.hover(validationPoint);
  await expect(tooltip).toContainText('Фактические значения');
  await chart.click({position:{x:20,y:15}});
  await chart.hover(validationPoint);
  await expect(tooltip).not.toContainText('Фактические значения');
  await expect(tooltip).toContainText('Холта');
  await chart.click({position:{x:20,y:15}});
  await page.getByLabel('Режим графика').selectOption('separate');
  await expect(page.getByRole('img',{name:'Прогноз · Холта',exact:true})).toBeVisible();
  await page.getByLabel('Режим графика').selectOption('errors');
  await expect(page.getByRole('img',{name:'Распределение ошибок'})).toBeVisible();

  await page.getByLabel('Режим валидации').selectOption('rolling');
  await page.getByLabel('Горизонт валидации, периодов').fill('6');
  await page.getByRole('button',{name:'Сравнить модели'}).click();
  await expect(page.getByRole('status')).toContainText('Валидация',{timeout:60_000});
  await page.getByRole('button',{name:'Отменить'}).click();
  await expect(page.getByRole('alert')).toContainText('Расчёт отменён');
  await page.getByRole('button',{name:'Сравнить модели'}).click();
  await expect(page.getByLabel('Шаг прогноза на графике')).toBeVisible({timeout:120_000});
  await page.getByLabel('Шаг прогноза на графике').selectOption('6');
  await page.getByLabel('Режим графика').selectOption('errors');
  await expect(page.getByRole('img',{name:'MAE по прогнозным горизонтам'})).toBeVisible();
  await page.getByRole('link',{name:'Прогнозирование'}).click();
  await page.getByLabel('Горизонт, периодов',{exact:true}).fill('12');
  await page.getByLabel('Модель',{exact:true}).selectOption('damped_holt');
  await page.getByRole('button',{name:'Построить прогноз'}).click();
  await expect(page.getByRole('heading',{name:'Прогноз · Холта с затуханием'})).toBeVisible({timeout:60_000});
  await page.getByRole('link',{name:'Математические расчёты'}).click();
  await page.getByRole('button',{name:/Коэффициент затухания φ/}).click();
  await expect(page.getByRole('dialog')).toContainText('0.995');
  expect(errors).toEqual([]);
});

