# Раунд 2 · исследование vova_005 · 18 декабря 2026

**Решение — оставить vova_002 основным вариантом без подбора по Public.** Новый CSV не формировал. В [журнале](EXPERIMENTS.md) Public у vova_002, vova_003 и vova_004 равны 0.827, 0.826 и 0.825. Разница мала. Оснований ранжировать по ней Private нет. В расчётах ниже оценки платформы не участвуют.

## Проверка переноса

На каждом старте модель видит только предыдущие наблюдения. A и B — прогноз на 363 дня со стартом на id 725 и 1088. Отдельно шесть раз переобучаемся через каждые 121 день со старта 725, включая последний старт 1330. У шести блоков нет общих целей между собой, но в сумме они покрывают те же даты, что A и B. Параметры базовых моделей уже выбирали с учётом этой истории. Это проверка чувствительности к смене режима и длине горизонта. Локальная ошибка равна среднему 2|y−p|/(|y|+|p|). Меньше лучше.

|Модель|A|B|Среднее шести блоков|Последние 121|
|---|---:|---:|---:|---:|
|vova_002|0.035104|0.033483|0.034615|0.025866|
|vova_003|0.034221|0.031722|0.033338|0.026334|
|vova_004|**0.034163**|0.031662|0.033433|0.026911|
|Среднее трёх цен|0.034221|0.031863|0.033326|0.026019|
|Ridge по ценам|0.034777|0.033559|0.034499|0.025692|
|Ridge с объёмами|0.034762|0.033443|0.035012|**0.025635**|
|Выбор по прошлым 30-дневным прогнозам|0.035104|0.031662|0.033474|0.026911|
|Веса по прошлым 30-дневным прогнозам|0.034683|0.031670|**0.033319**|0.026753|
|Веса по прошлым 121-дневным прогнозам|0.034793|0.031855|0.033426|0.026596|
|Веса по прошлым 363-дневным прогнозам|0.034221|0.032053|0.033544|0.026426|
|Медиана роста между фазами в логарифмах|0.035051|0.032336|0.034115|0.026106|

## Что меняли

1. **Обучение на ошибках предыдущих прогнозов.** Для шести диапазонов горизонта обучаем отдельную ridge-регрессию среднего логарифма отношения факта к прогнозу vova_002. Входы — три разности последних средних цен в логарифмах, волатильность и, во второй версии, последний логарифм объёма и средние за 5 и 30 дней. Стандартизация внутри обучающей части. Разрешены только полностью завершённые диапазоны прошлых прогнозов, иначе поправка нулевая. В таблице штраф равен числу примеров. Десятикратный штраф почти обнуляет эффект. Добавка объёмов помогает последнему блоку, но ухудшает среднюю ошибку шести блоков.
2. **Выбор и смешивание по прошлым ошибкам.** Каждые 5 дней строим прогноз из префикса. В момент выбора доступны только уже завершившиеся горизонты. Сравниваем старты за 363 дня до последнего допустимого старта. Берём победителя или веса, пропорциональные exp(−SMAPE/0.001). Если истории нет, веса равны. Преимущество адаптивной смеси на шести блоках перед простым средним всего 0.000007. При оценке на A и B оно не повторяется одновременно.
3. **Рост между одинаковыми фазами.** Для каждого периода 600, 625, 650, 675 оцениваем среднее или медиану прироста между днями через один период. После вычитания линейного тренда обучаем гармоники с частичной регуляризацией. Проверены цена, корень и логарифм, уровень по всей истории и по последнему циклу. Лучший из рассмотренных по среднему шести блоков вариант с медианой логарифмического прироста уступает vova_003 и vova_004 на обоих полных блоках.

У простого среднего ошибка на 16 пересекающихся окнах команды 0.036820 против 0.036947 у vova_004. На полном B оно проигрывает обеим последним моделям. На реальном горизонте среднее меняет цену vova_002 в среднем по модулю всего на 6.72. Само по себе улучшение на перекрывающихся окнах слабо обосновывает очередную отправку.

## Воспроизведение

Python 3.14.7, NumPy 2.5.5, pandas 3.1.2. Запуск из round_2 на версии 7623d42. Скрипт выполняет определения функций из [ноутбука vova_004](runs/vova_004/solution.ipynb), не читает сохранённые прогнозы. Первые четыре столбца вывода — средняя ошибка 16 окон, A, B и среднее шести блоков. Последние 12 строк — A, B, среднее шести блоков и последний блок.

```python
from pathlib import Path
import numpy as np,pandas as pd,json,os
root=Path.cwd()
df=pd.read_csv(root/'materials/Train.csv')
y=df['<CLOSE>'].values
v=np.log(df['<VOL>'].values)
H=363
for c in json.loads((root/'runs/vova_004/solution.ipynb').read_text())['cells']:
 s=''.join(c['source'])
 if c['cell_type']=='code' and ('def component(' in s or 'def predict(' in s):exec(s)
def features(n):
 b=np.log(y[:n])
 return [b[-1]-b[-5:].mean(),b[-5:].mean()-b[-20:].mean(),b[-20:].mean()-b[-60:].mean(),np.diff(b[-30:]).std(),v[n-5:n].mean(),v[n-30:n].mean(),v[n-1]]
origins=sorted(set(range(500,1451,5))|set(range(725,1451,121))|set(range(488,1089,40))|{1451})
F={}
for n in origins:
 a=y[:n]
 F[n]=np.array([forecast(a,cycles=(),robust=True),forecast(a),predict(a)])
def results(n):
 b=F[n]
 out=dict(zip(['002','003','004'],b))
 out['mean']=b.mean(0)
 # Для каждого горизонта учим поправку к базовому прогнозу по доступным исходам.
 for size in (4,7):
  for regularizer in [1,10]:
   f=b[0].copy()
   for l,r in [(0,5),(5,20),(20,60),(60,120),(120,240),(240,363)]:
    past=[k for k in range(500,n-r+1,5)]
    if len(past)<20:continue
    X=np.array([features(k)[:size] for k in past])
    z=(features(n)[:size]-X.mean(0))/X.std(0)
    X=(X-X.mean(0))/X.std(0)
    target=np.array([np.log(y[k+l:k+r]/F[k][0,l:r]).mean() for k in past])
    beta=np.linalg.solve(X.T@X+np.eye(size)*len(X)*regularizer,X.T@target)
    f[l:r]*=np.exp(z@beta)
   out[f'R{size}/{regularizer}']=f
 for horizon in [30,121,363]:
  past=[k for k in range(500,n-horizon+1,5) if k>=n-horizon-363]
  if past:
   E=np.mean([daily(F[k][:,:horizon],y[k:k+horizon]).mean(1) for k in past],axis=0)
   out[f'win{horizon}']=b[E.argmin()]
   out[f'blend{horizon}']=np.average(b,axis=0,weights=np.exp(-E/.001))
  else:out[f'win{horizon}']=out[f'blend{horizon}']=b.mean(0)
 return out
starts=sorted(set(range(725,1451,121))|set(range(488,1089,40)))
D={n:pd.DataFrame({k:daily(y[n:n+H],f[:len(y[n:n+H])]) for k,f in results(n).items()}) for n in starts}
six=pd.DataFrame({n:D[n].iloc[:121].mean() for n in range(725,1451,121)})
cv=pd.DataFrame({n:D[n].mean() for n in range(488,1089,40)})
print(pd.concat([cv.mean(axis=1),D[725].mean(),D[1088].mean(),six.mean(axis=1),six],axis=1).round(6).to_string())
print('full forecast diff')
for k,f in results(1451).items():print(k,round(np.abs(f-F[1451][0]).mean(),2))
def phase(n,lag,trans,anchor,method):
 a=y[:n]/y[:n].mean()
 b=np.log(a) if trans==0 else (a**trans-1)/trans
 t=np.arange(n+H)
 # Сравниваем значения в одной фазе длинной волны
 r=b[lag:]-b[:-lag]
 slope=np.median(r) if method=='median' else np.mean(r)
 center=np.median(b[-lag:] - (t[n-lag:n]-n)*slope/lag) if anchor=='recent' else np.mean(b-(t[:n]-n)*slope/lag)
 residual=b-center-(t[:n]-n)*slope/lag
 X=np.array([func(2*np.pi*t/p) for p in (lag,256,50,52,54) for func in (np.sin,np.cos)]).T
 Z=X[:n]
 coeff=np.linalg.solve(Z.T@Z+np.diag([0]*4+[n/4]*6),Z.T@residual)
 f=center+np.arange(H)*slope/lag+X[n:]@coeff
 return y[:n].mean()*(np.exp(f) if trans==0 else (1+trans*f)**(1/trans))
def estimate(n,trans,anchor,method):
 return np.mean([phase(n,p,trans,anchor,method) for p in (600,625,650,675)],0)
for trans in [0,.5,1]:
 for anchor in ['recent','all']:
  for method in ['median','mean']:
   def loss(n):
    b=y[n:n+H]
    return daily(b,estimate(n,trans,anchor,method)[:len(b)])
   print(trans,anchor,method,np.round([loss(725).mean(),loss(1088).mean(),np.mean([loss(n)[:121].mean() for n in six]),loss(1330).mean()],6))
```
