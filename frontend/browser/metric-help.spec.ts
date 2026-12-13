import { expect,test } from '@playwright/test';

test.skip(!process.env.PAGES_TEST,'Проверка статической сборки');
test.setTimeout(240_000);
test('пояснения показателей согласованы с рядом, моделью и прогнозным шагом',async({page})=>{
  const errors:string[]=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.setViewportSize({width:390,height:844});
  await page.goto('./');
  const nav=page.getByRole('navigation');
  const dialog=page.getByRole('dialog');
  const about=(name:string)=>page.getByRole('button',{name:'Как рассчитывается показатель? '+name,exact:true});
  await page.getByRole('button',{name:'Постоянный ряд'}).click({timeout:150_000});
  await about('Количество наблюдений').click();
  await expect(dialog.locator('.metric-result')).toHaveText('30');
  await expect(dialog.locator('.katex').first()).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(dialog).toHaveCount(0);
  await expect(about('Количество наблюдений')).toBeFocused();
  await nav.getByRole('link',{name:'Анализ временного ряда'}).click();
  for(const name of ['Среднее арифметическое','Медиана','Выборочная дисперсия','Коэффициент наклона линейного тренда']){
    await about(name).first().click();
    await expect(dialog.locator('.katex').first()).toBeVisible();
    await dialog.getByRole('button',{name:'Закрыть пояснение'}).click();
  }
  await nav.getByRole('link',{name:'Обзор',exact:true}).click();
  await page.getByRole('button',{name:'Месячный ряд с трендом и сезонностью'}).click();
  await expect(page.getByText('60',{exact:true})).toBeVisible();
  await nav.getByRole('link',{name:'Прогнозирование'}).click();
  await page.getByLabel('Горизонт, периодов').fill('5');
  await page.getByText('Дополнительные настройки',{exact:true}).click();
  await page.getByRole('combobox',{name:'Уровень интервала'}).selectOption('0.99');
  await page.getByRole('button',{name:'Построить прогноз'}).click();
  const forecast=page.getByRole('row').filter({hasText:'2000-02-01'});
  await forecast.getByRole('button',{name:/Точечный прогноз/}).click();
  await expect(dialog.getByRole('heading',{name:'Точечный прогноз · 2000-02-01'})).toBeVisible();
  expect((await forecast.locator('td').nth(1).innerText()).trim()).toBe((await dialog.locator('.metric-result').innerText()).trim());
  await page.keyboard.press('Escape');
  await forecast.getByRole('button',{name:/Нижняя граница/}).click();
  await expect(dialog.getByText('99%',{exact:true})).toBeVisible();
  await expect(dialog.getByText('Ранг слева (от 1)',{exact:true})).toBeVisible();
  await page.mouse.click(1,1);
  await expect(dialog).toHaveCount(0);
  await nav.getByRole('link',{name:'Сравнение моделей'}).click();
  await page.getByRole('button',{name:'Сравнить модели'}).click();
  for(const label of ['Холта с затуханием','Хольта–Уинтерса']){
    const row=page.getByRole('row').filter({has:page.getByRole('cell',{name:label,exact:true})});
    const cell=row.locator('td').nth(1);
    await cell.getByRole('button',{name:/MAE/}).click();
    expect((await cell.innerText()).trim()).toBe((await dialog.locator('.metric-result').innerText()).trim());
    await dialog.getByText('Промежуточные вычисления',{exact:true}).click();
    await expect(dialog.getByRole('columnheader',{name:'Абсолютная ошибка'})).toBeVisible();
    await page.keyboard.press('Escape');
  }
  await nav.getByRole('link',{name:'Математические расчёты'}).click();
  await about('Коэффициент сглаживания γ').click();
  await expect(dialog.locator('.katex').first()).toBeVisible();
  await page.keyboard.press('Escape');
  await nav.getByRole('link',{name:'Загрузка данных'}).click();
  const buffer=Buffer.from('Year,Value\n'+Array.from({length:12},(_,i)=>(2000+i)+',0').join('\n'));
  await page.locator('input[type=file]').setInputFiles({name:'constant.csv',mimeType:'text/csv',buffer});
  await page.getByRole('button',{name:'Подтвердить загрузку'}).click();
  await about('Относительное изменение').click();
  await expect(dialog.locator('.metric-result')).toContainText('равно нулю');
  await page.keyboard.press('Escape');
  await about('Коэффициент детерминации R²').click();
  await expect(dialog.locator('.metric-result')).toContainText('разброс равен нулю');
  expect(errors).toEqual([]);
});

