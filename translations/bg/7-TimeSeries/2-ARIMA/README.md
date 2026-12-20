# Прогнозиране на времеви редове с ARIMA

В предишния урок научихте малко за прогнозирането на времеви редове и заредихте набор от данни, показващ колебанията в електрическото натоварване за определен период.

[![Въведение в ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Щракнете върху изображението по-горе за видеоклип: Кратко въведение в моделите ARIMA. Примерът е направен на R, но концепциите са универсални.

## [Тест преди урока](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Въведение

В този урок ще откриете конкретен начин за изграждане на модели с [ARIMA: *А*вторегресивно*Р*егресивно *И*нтегрирано *П*лъзгаща се *С*редна](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Моделите ARIMA са особено подходящи за напасване към данни, които показват [нестационарност](https://wikipedia.org/wiki/Stationary_process).

## Общи понятия

За да можете да работите с ARIMA, трябва да познавате някои понятия:

- 🎓 **Стационарност**. В статистиката стационарност означава, че разпределението на данните не се променя при изместването им във времето. Нестационарните данни показват колебания, породени от тенденции, които трябва да бъдат преобразувани, за да могат да се анализират. Например сезонността може да предизвика колебания в данните и да бъде премахната чрез процес на „сезонно диференциране“.

- 🎓 **[Диференциране](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. В статистиката диференцирането на данни е процесът на преобразуване на нестационарни данни в стационарни чрез премахване на непостоянната им тенденция. „Диференцирането премахва промените в нивото на времеви ред, като елиминира тенденцията и сезонността и така стабилизира средната стойност на времевия ред.“ [Статия от Shixiong и съавтори](https://arxiv.org/abs/1904.07632)

## ARIMA в контекста на времевите редове

Нека разгледаме съставните части на ARIMA, за да разберем по-добре как ни помага да моделираме времеви редове и да правим прогнози за тях.

- **AR — авторегресивен модел**. Както подсказва името, авторегресивните модели се връщат назад във времето, за да анализират предишни стойности в данните и да правят предположения за тях. Тези предишни стойности се наричат „закъснения“. Например данните могат да показват месечните продажби на моливи. Общият обем на продажбите за всеки месец би се считал за „променлива във времето“ в набора от данни. Този модел се изгражда така, че „интересуващата ни променлива във времето се регресира спрямо собствените си изместени назад (т.е. предишни) стойности“. [Уикипедия](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — интегриран**. За разлика от подобните модели „ARMA“, I в ARIMA се отнася до нейния *[интегриран](https://wikipedia.org/wiki/Order_of_integration)* аспект. Данните са „интегрирани“, когато се прилагат стъпки на диференциране, за да се премахне нестационарността.

- **MA — пълзяща средна**. Аспектът на [пълзящата средна](https://wikipedia.org/wiki/Moving-average_model) в този модел се отнася до изходната променлива, определяна чрез наблюдение на текущите и миналите стойности на закъсненията.

Накратко: ARIMA се използва за напасване на модел към специфичната форма на данните от времеви редове възможно най-точно.

## Упражнение — изграждане на модел ARIMA

Отворете [_/работната_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) папка в този урок и намерете файла [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Изпълнете бележника, за да заредите `statsmodels` библиотеката на Python; тя ви е необходима за моделите ARIMA.

1. Заредете необходимите библиотеки

1. Сега заредете още няколко библиотеки, полезни за начертаване на данните:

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

1. Заредете данните от файла `/data/energy.csv` във фрейм от данни на Pandas и ги разгледайте:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Начертайте всички налични данни за енергията от януари 2012 г. до декември 2014 г. Няма да има изненади, тъй като видяхме тези данни в предишния урок:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Сега нека изградим модел!

### Създайте набори от данни за обучение и тестване

Разделете часовите показания по време, без да ги разбърквате. Започнете с по-ранните показания за обучението, след което сравнете прогнозите с по-късните показания, които още не са били налични към момента на всяка прогноза.

1. Използвайте периода от 1 ноември до 29 декември 2014 г. за обучението. Оставете последните 48 часа — 30 и 31 декември — за тестване:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Визуализирайте разликите:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![данните за обучението и тестването](../../../../translated_images/bg/train-test.8928d14e5b91fc94.webp)

### Подгответе данните за обучението

Сега трябва да подготвите данните за обучението, като ги филтрирате и мащабирате. Филтрирайте набора от данни, така че да включва само необходимите периоди и колони, а след това го мащабирайте, за да се уверите, че данните са преобразувани в интервала от 0 до 1.

1. Филтрирайте първоначалния набор от данни, така че да включва само споменатите периоди за всеки набор и само необходимата колона „load“ заедно с датата:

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

1. Мащабирайте данните така, че да попадат в диапазона (0, 1).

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

1. След като мащабирането на данните е готово, можете да мащабирате тестовите данни:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Реализирайте ARIMA

Време е да реализирате ARIMA! Сега ще използвате библиотеката `statsmodels` която сте инсталирали по-рано.

Сега трябва да изпълните няколко стъпки

   1. Дефинирайте модела, като извикате `SARIMAX()` и предадете параметрите на модела: p, d и q, както и P, D и Q.
   2. Подгответе модела за данните за обучение, като извикате функцията fit() .
   3. Направете прогнози, като извикате функцията `forecast()` и посочите броя стъпки (за `horizon`) прогнозиране.

> 🎓 За какво служат всички тези параметри? В модел ARIMA има 3 параметъра, които помагат да се моделират основните характеристики на времевия ред: сезонност, тенденция и шум. Тези параметри са:

`p`: параметърът, свързан с авторегресивния аспект на модела, който включва *минали* стойности.
`d`: параметърът, свързан с интегрираната част на модела, който влияе върху степента на *диференциране* (🎓 помните ли диференцирането 👆?) , прилагано към времеви ред.
`q`: параметърът, свързан с частта на модела с пълзяща средна.

> Забележка: Ако данните ви имат сезонен аспект — както е в този случай — използваме сезонен модел ARIMA (SARIMA). В такъв случай трябва да използвате още един набор от параметри: `P`, `D`, и `Q` които описват същите взаимовръзки като `p`, `d`, и `q`, но съответстват на сезонните компоненти на модела.

1. Започнете, като зададете предпочитаната стойност за хоризонта. Нека опитаме 3 часа:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Избирането на най-подходящите стойности за параметрите на модел ARIMA може да бъде предизвикателство, тъй като е донякъде субективно и отнема много време. Може да обмислите използването на функция `auto_arima()` от библиотеката [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Засега опитайте някои ръчни настройки, за да намерите добър модел.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Отпечатва се таблица с резултатите.

Създадохте първия си модел! Сега трябва да намерим начин да го оценим.

### Оценете модела си

Горното обобщение описва напасването към данните за обучение. За да разберете колко добре моделът прогнозира следващите часове, използвайте **оценяване с плъзгащ се прозорец**. Цикълът по-долу напасва модел към последните 720 часови показания и прогнозира следващите три часа, преди да види натоварването за тях.

След всяка прогноза добавяйте само първото новонаблюдавано натоварване и премахвайте най-старото показание. Следващата прогноза започва с един час по-късно, а не с три часа по-късно. Така размерът на прозореца за обучение остава същият, макар че повторното напасване на всяка стъпка отнема време.

1. Първо създайте тестова точка с данни за всяка стъпка от HORIZON.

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

1. Направете прогнози върху тестовите данни, като използвате този подход с плъзгащ се прозорец в цикъл с дължина, равна на дължината на тестовите данни:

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

    Можете да наблюдавате процеса на обучение:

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
    |     |            | времеви печат | ч   | прогноза | действителна стойност   |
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
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) се използва за показване на точността на прогнозата като отношение, определено чрез формулата по-горе. Разликата между действителното<sub>t</sub> и прогнозираното<sub>t</sub> се дели на действителното<sub>t</sub>. „Абсолютната стойност в това изчисление се сумира за всяка прогнозирана точка във времето и се дели на броя на напаснатите точки n.“ [Уикипедия](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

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

    MAPE за прогноза с една стъпка: 0.5570581332313952 %

1. Отпечатайте MAPE за прогнозата за няколко стъпки:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Колкото по-ниска е MAPE, толкова по-добре. За ориентир опитайте да прогнозирате последното наблюдавано натоварване за всичките три часа на всяка прогноза. Сравнете грешката му с грешката на модела за същите тестови часове, по един хоризонт на прогнозиране.

1. Но както винаги, този вид измерване на точността се вижда по-лесно, затова нека начертаем графика:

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

Къде прогнозата следва отблизо натоварването и къде пропуска връх?

---

## 🚀 Предизвикателство

Проучете начините за проверка на точността на модел на времеви ред. В този урок разглеждаме MAPE, но има ли други методи, които бихте могли да използвате? Проучете ги и си водете бележки. Полезен документ можете да намерите [тук](https://otexts.com/fpp2/accuracy.html)

## [Тест след урока](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Преговор и самостоятелно учене

Този урок засяга само основите на прогнозирането на времеви редове с ARIMA. Отделете време, за да задълбочите знанията си, като разгледате [това хранилище](https://microsoft.github.io/forecasting/) и различните му типове модели, за да научите други начини за изграждане на модели за времеви редове.

## Задание

[Нов модел ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->