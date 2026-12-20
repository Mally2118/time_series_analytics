import { expect, test } from '@playwright/test';

test('экспонента и малые ошибки в научной записи', async ({page})=>{
  test.setTimeout(240_000);
  const errors:string[]=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto('./');
  await expect(page.getByRole('link',{name:/PDF/})).toHaveAttribute('href','./guide.pdf');
  await page.getByRole('link',{name:'Загрузка данных'}).click();
  const rows=Array.from({length:72},(_,i)=>
    new Date(Date.UTC(2010,i,1)).toISOString().slice(0,10)+'\t'+(1e-10*1.05**i).toExponential(15));
  await page.locator('input[type=file]').setInputFiles({
    name:'growth.tsv',mimeType:'text/tab-separated-values',
    buffer:Buffer.from(['date\tvalue',...rows].join('\n'))
  });
  await page.getByRole('button',{name:'Подтвердить загрузку'}).click({timeout:150_000});
  await expect(page.getByText(/Экспоненциальный тренд по логарифмам/)).toBeVisible();
  await page.getByRole('link',{name:'Прогнозирование'}).click();
  await page.getByRole('button',{name:'Построить прогноз'}).click();
  await expect(page.getByRole('heading',{name:/Прогноз · .*ARIMA/})).toBeVisible({timeout:60_000});
  await page.getByRole('link',{name:'Сравнение моделей'}).click();
  await page.getByRole('button',{name:'Сравнить модели'}).click();
  await expect(page.locator('.model-winner')).toContainText('ARIMA',{timeout:45_000});
  await expect(page.locator('.model-winner')).toContainText(/e-\d+/);
  expect(errors).toEqual([]);
});
