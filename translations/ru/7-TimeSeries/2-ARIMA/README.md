# Прогнозирование временных рядов с помощью ARIMA

В предыдущем уроке вы немного узнали о прогнозировании временных рядов и загрузили набор данных, показывающий колебания электрической нагрузки за определённый период времени.

[![Введение в ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Нажмите на изображение выше, чтобы посмотреть видео: краткое введение в модели ARIMA. Пример выполнен на R, но концепции универсальны.

## [Тест перед лекцией](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Введение

В этом уроке вы узнаете о конкретном способе создания моделей с помощью [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Модели ARIMA особенно хорошо подходят для описания данных, демонстрирующих [нестационарность](https://wikipedia.org/wiki/Stationary_process).

## Общие понятия

Чтобы работать с ARIMA, нужно знать несколько понятий:

- 🎓 **Стационарность**. В статистике стационарностью называют свойство данных, распределение которых не меняется при сдвиге во времени. Нестационарные данные, соответственно, колеблются из-за тенденций, которые необходимо устранить перед анализом. Например, сезонность может вызывать колебания данных; от неё можно избавиться с помощью «сезонного дифференцирования».

- 🎓 **[Дифференцирование](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. В статистике дифференцирование данных — это процесс преобразования нестационарных данных в стационарные путём устранения изменяющейся тенденции. «Дифференцирование устраняет изменения уровня временного ряда, удаляя тренд и сезонность и тем самым стабилизируя среднее значение временного ряда». [Статья Shixiong и соавторов](https://arxiv.org/abs/1904.07632)

## ARIMA в контексте временных рядов

Разберём составляющие ARIMA, чтобы лучше понять, как эта модель помогает описывать временные ряды и строить прогнозы для них.

- **AR — авторегрессия**. Авторегрессионные модели, как следует из названия, обращаются к предыдущим значениям данных, чтобы проанализировать их и сделать предположения. Эти предыдущие значения называются «лагами». Например, данные могут показывать ежемесячные продажи карандашей. Общую сумму продаж за каждый месяц можно считать «изменяющейся переменной» в наборе данных. Эта модель строится так: «интересующая нас изменяющаяся переменная регрессируется на собственные запаздывающие (то есть предыдущие) значения». [Википедия](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — интегрированная составляющая**. В отличие от похожих моделей «ARMA», буква «I» в ARIMA обозначает её *[интегрированную](https://wikipedia.org/wiki/Order_of_integration)* составляющую. Данные являются «интегрированными», если к ним применили дифференцирование, чтобы устранить нестационарность.

- **MA — скользящее среднее**. Составляющая [скользящего среднего](https://wikipedia.org/wiki/Moving-average_model) этой модели относится к выходной переменной, значение которой определяется на основе текущих и прошлых значений лагов.

Итог: ARIMA используют, чтобы как можно точнее подогнать модель под особую форму данных временного ряда.

## Упражнение — построение модели ARIMA

Откройте [_/рабочую_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) папку этого урока и найдите файл [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Запустите ноутбук, чтобы загрузить библиотеку `statsmodels` Python; она понадобится для моделей ARIMA.

1. Загрузите необходимые библиотеки

1. Теперь загрузите ещё несколько библиотек, полезных для построения графиков:

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. Загрузите данные из файла `/data/energy.csv` в кадр данных Pandas и изучите их:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Постройте график всех доступных данных об энергопотреблении за период с января 2012 года по декабрь 2014 года. Ничего неожиданного быть не должно: мы уже видели эти данные в прошлом уроке:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Теперь построим модель!

### Создание обучающего и тестового наборов данных

Разделите почасовые показания по времени, не перемешивая их. Для обучения возьмите более ранние показания, а затем проверьте прогнозы по более поздним данным, которые ещё не были доступны на момент составления каждого прогноза.

1. Используйте данные с 1 ноября по 29 декабря 2014 года для обучения. Оставьте последние 48 часов — 30 и 31 декабря — для тестирования:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Визуализируйте различия:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![обучающие и тестовые данные](../../../../translated_images/ru/train-test.8928d14e5b91fc94.webp)

### Подготовка данных к обучению

Теперь нужно подготовить данные к обучению: выполнить фильтрацию и масштабирование. Отфильтруйте набор данных, оставив только нужные временные периоды и столбцы, и масштабируйте значения, чтобы они попадали в интервал от 0 до 1.

1. Отфильтруйте исходный набор данных, оставив только указанные выше временные периоды для каждого набора и нужные столбцы: «load» и дату:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Вы можете увидеть форму данных:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Масштабируйте данные, чтобы привести их к диапазону (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Визуализируйте исходные и масштабированные данные:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![исходные](../../../../translated_images/ru/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/ru/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Теперь, когда вы настроили масштабирование данных, можно масштабировать тестовые данные:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Реализация ARIMA

Пора реализовать ARIMA! Теперь вы воспользуетесь библиотекой `statsmodels` , установленной ранее.

Теперь нужно выполнить несколько шагов

   1. Определите модель, вызвав `SARIMAX()` и передав параметры модели: p, d и q, а также P, D и Q.
   2. Подготовьте модель к обучению на данных, вызвав функцию fit() .
   3. Сделайте прогнозы, вызвав функцию `forecast()` и указав число шагов (для `horizon`) прогнозирования.

> 🎓 Для чего нужны все эти параметры? В модели ARIMA используют 3 параметра, которые помогают описать основные характеристики временного ряда: сезонность, тренд и шум. Это параметры:

`p`: параметр, связанный с авторегрессионной составляющей модели, которая учитывает *прошлые* значения.
`d`: параметр, связанный с интегрированной составляющей модели и влияющий на степень *дифференцирования* (🎓 Помните дифференцирование 👆?) , применяемого к временному ряду.
`q`: параметр, связанный с составляющей скользящего среднего модели.

> Примечание: если в данных есть сезонность — а здесь она есть, — используйте сезонную модель ARIMA (SARIMA). В этом случае нужно использовать ещё один набор параметров: `P`, `D`, и `Q` , описывающие те же составляющие, что и `p`, `d`, и `q`, но относящиеся к сезонным компонентам модели.

1. Начните с выбора нужной длины горизонта прогноза. Попробуем 3 часа:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Выбрать подходящие значения параметров модели ARIMA непросто: это отчасти субъективная и трудоёмкая задача. Можно попробовать использовать функцию `auto_arima()` из библиотеки [`pyramid` .](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Пока попробуйте вручную подобрать подходящую модель.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Будет выведена таблица результатов.

Вы построили свою первую модель! Теперь нужно найти способ её оценить.

### Оценка модели

Сводка выше описывает подгонку модели к обучающим данным. Чтобы проверить, насколько хорошо модель прогнозирует последующие часы, используйте **скользящую оценку**. Цикл ниже подгоняет модель к 720 последним почасовым показаниям и прогнозирует следующие три часа, прежде чем будут известны значения нагрузки за эти часы.

После каждого прогноза добавляйте только первое вновь полученное значение нагрузки и удаляйте самое старое показание. Следующий прогноз начинается на час позже, а не на три часа. Размер обучающего окна при этом остаётся неизменным, хотя повторная подгонка модели на каждом шаге требует времени.

1. Сначала создайте тестовую точку данных для каждого шага HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | нагрузка | нагрузка+1 | нагрузка+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Сделайте прогнозы на тестовых данных с помощью этого подхода со скользящим окном, запустив цикл столько раз, сколько элементов в тестовых данных:

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    Вы можете наблюдать за процессом обучения:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Сравните прогнозы с фактической нагрузкой:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Результат
    |     |            | временная метка | ч   | прогноз | фактическое значение   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Проверка точности модели

Проверьте точность модели, вычислив среднюю абсолютную процентную ошибку (MAPE) для всех прогнозов.

> **🧮 Покажите мне формулу**
>
> ![MAPE](../../../../translated_images/ru/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) используется для оценки точности прогноза и представляет собой отношение, определяемое приведённой выше формулой. Разность между фактическим значением<sub>t</sub> и прогнозируемым значением<sub>t</sub> делится на фактическое значение<sub>t</sub>. «Абсолютные значения этой разности суммируются для каждой прогнозируемой точки во времени, а затем делятся на количество точек подгонки n». [Википедия](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Запишите уравнение в виде кода:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Вычислите MAPE для одного шага:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE прогноза на один шаг:  0.5570581332313952 %

1. Выведите MAPE многошагового прогноза:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Чем ниже MAPE, тем лучше. Для сравнения попробуйте в качестве базового прогноза использовать последнюю наблюдавшуюся нагрузку для всех трёх часов каждого прогноза. Сравните ошибку базового прогноза с ошибкой модели для тех же тестовых часов, рассматривая по одному горизонту прогноза за раз.

1. Но, как всегда, такую точность проще оценить визуально, поэтому построим график:

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![модели временного ряда](../../../../translated_images/ru/accuracy.2c47fe1bf15f44b3.webp)

В каких местах прогноз хорошо повторяет динамику нагрузки, а где не улавливает пик?

---

## 🚀Задание

Изучите способы проверки точности модели временного ряда. В этом уроке мы рассмотрели MAPE, но есть ли другие методы? Найдите информацию о них и сделайте заметки. Полезный документ можно найти [здесь](https://otexts.com/fpp2/accuracy.html)

## [Тест после лекции](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Повторение и самостоятельное изучение

В этом уроке рассматриваются лишь основы прогнозирования временных рядов с помощью ARIMA. Уделите время углублению знаний, изучив [этот репозиторий](https://microsoft.github.io/forecasting/) и различные типы моделей, представленные в нём, чтобы узнать о других способах построения моделей временных рядов.

## Задание

[Новая модель ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от ответственности**:
Этот документ был переведен с использованием сервиса машинного перевода [Co-op Translator](https://github.com/Azure/co-op-translator). Несмотря на наши усилия по обеспечению точности, имейте в виду, что автоматический перевод может содержать ошибки или неточности. Оригинальный документ на его исходном языке следует считать авторитетным источником. Для получения критически важной информации рекомендуется обратиться к профессиональному человеческому переводу. Мы не несем ответственности за любые недоразумения или неправильные толкования, возникшие в результате использования этого перевода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->