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

