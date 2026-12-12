# Прогнозиране на времеви редове с ARIMA

В предишния урок научихте малко за прогнозирането на времеви редове и заредихте набор от данни, показващ колебанията в електрическото натоварване за даден период от време.

[![Въведение в ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Щракнете върху изображението по-горе за видео: Кратко въведение в моделите ARIMA. Примерът е реализиран в R, но концепциите са универсални.

## [Тест преди урока](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Въведение

В този урок ще откриете конкретен начин за изграждане на модели с [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Моделите ARIMA са особено подходящи за напасване към данни, които показват [нестационарност](https://wikipedia.org/wiki/Stationary_process).

## Общи понятия

За да можете да работите с ARIMA, трябва да знаете някои понятия:

- 🎓 **Стационарност**. В статистиката стационарност означава, че разпределението на данните не се променя при изместване във времето. Следователно нестационарните данни показват колебания поради тенденции, които трябва да бъдат преобразувани, за да бъдат анализирани. Например сезонността може да предизвика колебания в данните и може да бъде премахната чрез процес на „сезонно диференциране“.

- 🎓 **[Диференциране](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. В статистиката диференцирането на данни означава процес на преобразуване на нестационарни данни в стационарни чрез премахване на непостоянната им тенденция. „Диференцирането премахва промените в нивото на времевия ред, като елиминира тенденцията и сезонността и така стабилизира средната стойност на времевия ред.“ [Статия от Shixiong и съавтори](https://arxiv.org/abs/1904.07632)

## ARIMA в контекста на времевите редове

Нека разгледаме съставните части на ARIMA, за да разберем по-добре как ни помага да моделираме времеви редове и да правим прогнози за тях.

- **AR — от AutoRegressive (авторегресивен)**. Авторегресивните модели, както подсказва името им, се връщат назад във времето, за да анализират предишните стойности във вашите данни и да направят предположения за тях. Тези предишни стойности се наричат „закъснения“. Например данните може да показват месечните продажби на моливи. Общите продажби за всеки месец се считат за „променлива, която се развива“ в набора от данни. Този модел се изгражда така, че „интересуващата ни променлива се регресира спрямо собствените си изместени назад (т.е. предишни) стойности.“ [Уикипедия](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — от Integrated (интегриран)**. За разлика от подобните модели „ARMA“, „I“ в ARIMA се отнася до нейния *[интегриран](https://wikipedia.org/wiki/Order_of_integration)* аспект. Данните са „интегрирани“, когато се прилагат стъпки на диференциране, за да се премахне нестационарността.

- **MA — от Moving Average (плъзгаща средна)**. Аспектът на този модел, свързан с [плъзгащата средна](https://wikipedia.org/wiki/Moving-average_model) се отнася до изходната променлива, която се определя чрез наблюдение на текущите и предишните стойности със закъснение.

Накратко: ARIMA се използва, за да се напасне моделът възможно най-точно към специфичната форма на данните от времеви редове.

## Упражнение — изграждане на модел ARIMA

Отворете [_/работната_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) папка в този урок и намерете файла [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Стартирайте бележника, за да заредите библиотеката `statsmodels` на Python; тя ще ви е необходима за моделите ARIMA.

1. Заредете необходимите библиотеки

1. Сега заредете още няколко библиотеки, полезни за визуализиране на данни:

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

1. Заредете данните от файла `/data/energy.csv` във фрейм от данни на Pandas и разгледайте резултата:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Начертайте всички налични данни за енергията от януари 2012 г. до декември 2014 г. Не би трябвало да има изненади, тъй като разгледахме тези данни в предишния урок:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Сега нека изградим модел!

### Създайте обучаващ и тестов набор от данни

След като данните са заредени, можете да ги разделите на обучаващ и тестов набор. Ще обучите модела си върху обучаващия набор. Както обикновено, след като моделът завърши обучението, ще оцените точността му с помощта на тестовия набор. Трябва да се уверите, че тестовият набор обхваща по-късен период от обучаващия набор, за да не получава моделът информация от бъдещи периоди.

1. Отделете двумесечен период от 1 септември до 31 октомври 2014 г. за обучаващия набор. Тестовият набор ще включва двумесечния период от 1 ноември до 31 декември 2014 г.:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    Тъй като тези данни отразяват дневното потребление на енергия, в тях има силно изразен сезонен модел, но потреблението е най-близко до това от последните дни.

1. Визуализирайте разликите:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![обучаващите и тестовите данни](../../../../translated_images/bg/train-test.8928d14e5b91fc94.webp)

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### Подгответе данните за обучение

Сега трябва да подготвите данните за обучение, като ги филтрирате и мащабирате. Филтрирайте набора от данни, за да включва само необходимите периоди от време и колони, и мащабирайте данните, така че да попадат в интервала 0,1.

1. Филтрирайте първоначалния набор от данни така, че да включва само посочените по-горе периоди за всеки набор и само необходимата колона „load“ заедно с датата:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Можете да видите формата на данните:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Мащабирайте данните, така че да са в диапазона (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Визуализирайте първоначалните и мащабираните данни:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![първоначални](../../../../translated_images/bg/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/bg/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. След като мащабираните данни са калибрирани, можете да мащабирате и тестовите данни:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Реализирайте ARIMA

Време е да реализирате ARIMA! Сега ще използвате библиотеката `statsmodels` която инсталирахте по-рано.

Сега трябва да изпълните няколко стъпки

   1. Дефинирайте модела, като извикате `SARIMAX()` и зададете параметрите на модела: p, d и q, както и P, D и Q.
   2. Подгответе модела за обучаващите данни, като извикате функцията fit() .
   3. Направете прогнози, като извикате функцията `forecast()` и зададете броя стъпки (за `horizon`) прогнозиране.

> 🎓 За какво служат всички тези параметри? В модела ARIMA има 3 параметъра, които помагат за моделирането на основните характеристики на времевия ред: сезонност, тенденция и шум. Това са параметрите:

`p`: параметърът, свързан с авторегресивния аспект на модела, който включва *предишни* стойности.
`d`: параметърът, свързан с интегрираната част на модела, който влияе върху степента на *диференциране* (🎓 помните ли диференцирането 👆?) което да се приложи към времевия ред.
`q`: параметърът, свързан с частта на модела, представляваща плъзгаща средна.

> Забележка: Ако данните ви имат сезонен аспект — както в този случай — използваме сезонен модел ARIMA (SARIMA). В този случай трябва да използвате още един набор от параметри: `P`, `D`и `Q` които описват същите връзки като `p`, `d`и `q`, но се отнасят до сезонните компоненти на модела.

1. Започнете, като зададете предпочитания хоризонт. Нека опитаме 3 часа:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Избирането на най-подходящите стойности за параметрите на модел ARIMA може да бъде трудно, тъй като е донякъде субективно и отнема много време. Можете да опитате да използвате функцията `auto_arima()` от библиотеката [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Засега опитайте ръчно да изберете няколко стойности, за да намерите добър модел.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Ще се изведе таблица с резултати.

Изградихте първия си модел! Сега трябва да намерим начин да го оценим.

### Оценете модела си

За да оцените модела си, можете да извършите т.нар. `walk forward` валидация. На практика моделите за времеви редове се обучават отново всеки път, когато станат налични нови данни. Това позволява на модела да направи възможно най-добрата прогноза на всяка времева стъпка.

Започнете от началото на времевия ред и обучете модела върху обучаващия набор с помощта на тази техника. След това направете прогноза за следващата времева стъпка. Прогнозата се сравнява с известната стойност. След това обучаващият набор се разширява, като се добавя известната стойност, и процесът се повтаря.

> Забележка: За по-ефективно обучение оставяйте прозореца на обучаващия набор с фиксиран размер, така че всеки път, когато добавите ново наблюдение към набора, да премахвате наблюдението в началото му.

Този процес дава по-надеждна оценка на представянето на модела на практика. Той обаче изисква изчислителни ресурси за създаването на толкова много модели. Това е приемливо, ако данните са малко или моделът е прост, но при мащабиране може да се окаже проблем.

Валидацията с последователно придвижване напред е златният стандарт за оценяване на модели за времеви редове и се препоръчва за вашите собствени проекти.

1. Първо създайте тестова точка от данни за всяка стъпка на HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | натоварване | натоварване+1 | натоварване+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Направете прогнози за тестовите данни, като използвате този подход с плъзгащ се прозорец в цикъл, чиято дължина е равна на дължината на тестовите данни:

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

    Можете да наблюдавате обучението в ход:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Сравнете прогнозите с действителното натоварване:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Резултат
    |     |            | времеви отпечатък | h   | прогноза | действителна стойност   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Проверете точността на модела

Проверете точността на модела си, като изчислите средната абсолютна процентна грешка (MAPE) за всички прогнози.

> **🧮 Покажете ми математиката**
>
> ![MAPE](../../../../translated_images/bg/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) се използва за представяне на точността на прогнозата като отношение, дефинирано от горната формула. Разликата между действителната<sub>t</sub> и прогнозираната<sub>t</sub> се дели на действителната<sub>t</sub>. „Абсолютната стойност от това изчисление се сумира за всяка прогнозирана времева точка и се дели на броя на апроксимираните точки n.“ [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Запишете уравнението в код:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Изчислете MAPE за една стъпка:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE на прогнозата за една стъпка:  0.5570581332313952 %

1. Изведете MAPE на прогнозата за няколко стъпки:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Най-добре е стойността да е ниска: имайте предвид, че прогноза с MAPE 10 се отклонява с 10%.

1. Но както винаги, този вид измерване на точността е по-лесно да се види визуално, затова нека начертаем графиката:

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

    ![модел на времеви ред](../../../../translated_images/bg/accuracy.2c47fe1bf15f44b3.webp)

🏆 Страхотна графика, която показва модел с добра точност. Браво!

---

## 🚀Предизвикателство

Задълбочете се в методите за проверка на точността на модел на времеви ред. В този урок накратко разглеждаме MAPE, но има ли други методи, които бихте могли да използвате? Проучете ги и направете бележки. Полезен документ ще намерите [тук](https://otexts.com/fpp2/accuracy.html)

## [Тест след лекцията](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Преговор и самостоятелно учене

В този урок са разгледани само основите на прогнозирането на времеви редове с ARIMA. Отделете време да задълбочите знанията си, като разгледате [това хранилище](https://microsoft.github.io/forecasting/) и различните типове модели в него, за да научите други начини за създаване на модели на времеви редове.

## Задание

[Нов модел ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->