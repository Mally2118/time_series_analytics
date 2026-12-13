import { expect, test } from '@playwright/test';

test('демонстрация, все разделы, прогноз, расчёты и экспорт',async({page})=>{
  const errors:string[]=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto('/');
  const nav=page.getByRole('navigation');
  await expect(page.getByRole('heading',{name:'TimeSeries Analytics'})).toBeVisible();
  await expect(page.getByText('Данные не загружены')).toBeVisible();
  await expect(page.locator('canvas')).toHaveCount(0);
  await page.getByRole('button',{name:'Месячный ряд с трендом и сезонностью'}).click();
  await expect(page.getByText('60',{exact:true})).toBeVisible();
  await nav.getByRole('link',{name:'Анализ временного ряда'}).click();
  await expect(page.getByRole('heading',{name:'Автокорреляционная функция'})).toBeVisible();
  await expect(page.getByRole('img',{name:'Сезонная составляющая'})).toBeVisible();
  await nav.getByRole('link',{name:'Сравнение моделей'}).click();
  await page.getByRole('button',{name:'Сравнить модели'}).click();
  await expect(page.getByText('Минимальная MAE',{exact:true})).toBeVisible();
  await nav.getByRole('link',{name:'Прогнозирование'}).click();
  await expect(page.getByLabel('Горизонт, периодов')).toHaveValue('12');
  await page.getByLabel('Горизонт, периодов').fill('7');
  await page.getByText('Дополнительные настройки',{exact:true}).click();
  await page.getByLabel('Уровень интервала').selectOption('0.9');
  await page.getByRole('button',{name:'Построить прогноз'}).click();
  await expect(page.getByRole('heading',{name:'Прогноз · Хольта–Уинтерса'})).toBeVisible();
  await expect(page.locator('tbody tr')).toHaveCount(7);
  const png=page.waitForEvent('download');
  await page.getByRole('button',{name:'Сохранить график в PNG'}).click();
  expect((await png).suggestedFilename()).toBe('timeseries.png');
  for(const name of ['Excel','CSV']){
    const download=page.waitForEvent('download');
    await page.getByRole('link',{name,exact:true}).click();
    expect((await download).suggestedFilename()).toMatch(/forecast\.(xlsx|csv)/);
  }
  await nav.getByRole('link',{name:'Математические расчёты'}).click();
  await expect(page.getByRole('img',{name:'Гистограмма смоделированных прогнозных значений'})).toBeVisible();
  await page.getByLabel('Прогнозный период').selectOption('3');
  await expect(page.getByRole('heading',{name:'Подстановка для 2000-03-01'})).toBeVisible();
  await page.getByText('Центрированные остатки',{exact:true}).click();
  await expect(page.getByRole('columnheader',{name:'Центрированный остаток'})).toBeVisible();
  await page.getByRole('combobox',{name:'Модель',exact:true}).selectOption('holt');
  await expect(page.getByRole('combobox',{name:'Модель',exact:true})).toHaveValue('holt');
  await expect(page.getByRole('heading',{name:'Прогнозные значения'})).toHaveCount(0);
  await nav.getByRole('link',{name:'Методология'}).click();
  await expect(page.locator('.katex').first()).toBeVisible();
  await expect(page.getByRole('heading',{name:'Источники'})).toBeVisible();
  await nav.getByRole('link',{name:'Обзор',exact:true}).click();
  await expect(page.getByText('90%',{exact:true})).toBeVisible();
  expect(errors).toEqual([]);
});

test('выбор файла, перетаскивание и адаптация на мобильном',async({page})=>{
  await page.setViewportSize({width:390,height:844});
  await page.goto('/');
  await page.getByRole('button',{name:'Загрузить данные'}).click();
  await expect(page.getByRole('heading',{name:'Загрузка данных'})).toBeVisible();
  const chooser=page.waitForEvent('filechooser');
  await page.getByRole('button',{name:'Выбрать файл'}).click();
  await (await chooser).setFiles('../examples/monthly.xlsx');
  await expect(page.getByLabel('Лист Excel')).toHaveValue('Sheet1');
  const transfer=await page.evaluateHandle(()=>{
    const file=new File(['year,value\n'+Array.from({length:10},(_,i)=>(2000+i)+','+(10+i)).join('\n')],'series.csv',{type:'text/csv'});
    const dt=new DataTransfer();dt.items.add(file);return dt;
  });
  await page.locator('.drop').dispatchEvent('drop',{dataTransfer:transfer});
  await expect(page.getByRole('heading',{name:'series.csv'})).toBeVisible();
  await page.getByLabel('Столбец дат').selectOption('value');
  await expect(page.getByRole('button',{name:'Подтвердить загрузку'})).toBeDisabled();
  await page.getByLabel('Столбец дат').selectOption('year');
  await page.getByRole('combobox',{name:'Частота',exact:true}).selectOption('YS');
  await page.getByRole('button',{name:'Подтвердить загрузку'}).click();
  await expect(page.getByRole('heading',{name:'Анализ временного ряда'})).toBeVisible();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});
