# Предвиђање временских серија помоћу ARIMA модела

У претходној лекцији научили сте нешто о предвиђању временских серија и учитали скуп података који приказује промене електричног оптерећења током одређеног временског периода.

[![Увод у ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Кликните на слику изнад да бисте погледали видео: Кратак увод у ARIMA моделе. Пример је урађен у језику R, али су концепти универзални.

## [Квиз пре предавања](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Увод

У овој лекцији открићете посебан начин за изградњу модела помоћу [ARIMA: *А*уторегресивни*И*нтегрисани *П*окретни *П*росек *П*росек](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA модели су посебно погодни за прилагођавање подацима који показују [нестационарност](https://wikipedia.org/wiki/Stationary_process).

## Општи концепти

Да бисте могли да радите са ARIMA моделима, потребно је да познајете неколико концепата:

- 🎓 **Стационарност**. У статистичком контексту, стационарност се односи на податке чија се расподела не мења када се померају у времену. Нестационарни подаци, дакле, показују осцилације услед трендова које је потребно трансформисати да би се анализирали. Сезоналност, на пример, може да унесе осцилације у податке, а може се уклонити поступком „сезонског диференцирања“.

- 🎓 **[Диференцирање](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Диференцирање података, такође у статистичком контексту, односи се на поступак трансформације нестационарних података у стационарне уклањањем њиховог променљивог тренда. „Диференцирањем се уклањају промене нивоа временске серије, чиме се уклањају тренд и сезоналност и последично стабилизује средња вредност временске серије.“ [Рад аутора Shixiong и сарадника](https://arxiv.org/abs/1904.07632)

## ARIMA у контексту временских серија

Разложимо делове назива ARIMA да бисмо боље разумели како нам помаже да моделујемо временске серије и на основу њих правимо предвиђања.

- **AR — ауторегресивни део**. Ауторегресивни модели, као што им име говори, гледају „уназад“ у времену да би анализирали претходне вредности у подацима и изводили претпоставке о њима. Те претходне вредности називају се „заостајања“. Пример би били подаци који приказују месечну продају оловака. Укупна продаја за сваки месец сматрала би се „променљивом која се развија“ у скупу података. Овај модел се формира тако што се „променљива од интереса регресира на сопствену вредност са закашњењем (тј. претходне) вредности.“ [Википедија](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — интегрисани део**. За разлику од сличних ARMA модела, слово „I“ у називу ARIMA односи се на његов *[интегрисани](https://wikipedia.org/wiki/Order_of_integration)* аспект. Подаци су „интегрисани“ када се примењују кораци диференцирања ради уклањања нестационарности.

- **MA — покретни просек**. Аспект [покретног просека](https://wikipedia.org/wiki/Moving-average_model) овог модела односи се на излазну променљиву која се одређује посматрањем тренутних и прошлих вредности са закашњењем.

Укратко: ARIMA се користи да би се модел што боље прилагодио посебном облику података временских серија.

## Вежба — направите ARIMA модел

Отворите [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) фасциклу у овој лекцији и пронађите датотеку [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Покрените бележницу да бисте учитали библиотеку `statsmodels` Python; она ће вам бити потребна за ARIMA моделе.

1. Учитајте потребне библиотеке

1. Сада учитајте још неколико библиотека корисних за исцртавање података:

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

1. Учитајте податке из датотеке `/data/energy.csv` у Pandas оквир података и погледајте их:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Исцртајте све доступне податке о енергији од јануара 2012. до децембра 2014. Не би требало да буде изненађења, јер смо ове податке видели у претходној лекцији:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Сада направимо модел!

### Направите скупове за обучавање и тестирање

Поделите очитавања по сату према времену, без мешања њиховог редоследа. За обучавање прво користите ранија очитавања, а затим проверите предвиђања у односу на каснија очитавања која још нису била доступна у тренутку када је свако предвиђање направљено.

1. За обучавање користите период од 1. новембра до 29. децембра 2014. Последњих 48 сати, 30. и 31. децембар, оставите за тестирање:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Прикажите разлике:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![подаци за обучавање и тестирање](../../../../translated_images/sr/train-test.8928d14e5b91fc94.webp)

### Припремите податке за обучавање

Сада треба да припремите податке за обучавање тако што ћете их филтрирати и скалирати. Филтрирајте скуп података тако да обухвата само потребне временске периоде и колоне, а затим скалирајте податке како бисте осигурали да буду приказани у интервалу од 0 до 1.

1. Филтрирајте изворни скуп података тако да за сваки скуп обухвата само горенаведене временске периоде, као и потребну колону „load“ и датум:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Можете видети облик података:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Скалирајте податке тако да буду у опсегу (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Прикажите изворне и скалиране податке:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![изворни подаци](../../../../translated_images/sr/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/sr/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Сада када сте калибрисали скалиране податке, можете скалирати и тестне податке:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Имплементирајте ARIMA

Време је да имплементирате ARIMA! Сада ћете користити библиотеку `statsmodels` коју сте раније инсталирали.

Сада треба да следите неколико корака

   1. Дефинишите модел позивом функције `SARIMAX()` и прослеђивањем параметара модела: параметара p, d и q, као и параметара P, D и Q.
   2. Припремите модел за податке за обучавање позивом функције fit() .
   3. Направите предвиђања позивом функције `forecast()` и навођењем броја корака (које `horizon`) треба предвидети.

> 🎓 Чему служе сви ови параметри? У ARIMA моделу користе се 3 параметра за моделирање главних аспеката временске серије: сезоналности, тренда и шума. Ти параметри су:

`p`: параметар повезан са ауторегресивним аспектом модела, који обухвата *прошле* вредности.
`d`: параметар повезан са интегрисаним делом модела, који утиче на количину *диференцирања* (🎓 Сећате ли се диференцирања 👆?) које треба применити на временску серију.
`q`: параметар повезан са делом модела који користи покретни просек.

> Напомена: Ако ваши подаци имају сезонски аспект — а ови га имају — користимо сезонски ARIMA модел (SARIMA). У том случају треба користити још један скуп параметара: `P`, `D`, и `Q` који описују исте везе као `p`, `d`, и `q`, али одговарају сезонским компонентама модела.

1. Почните тако што ћете подесити жељени хоризонт. Покушајмо са 3 сата:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Избор најбољих вредности параметара ARIMA модела може бити изазован, јер је донекле субјективан и захтева доста времена. Размислите о коришћењу функције `auto_arima()` из библиотеке [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. За сада покушајте ручно да изаберете неке вредности како бисте пронашли добар модел.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Приказује се табела резултата.

Направили сте свој први модел! Сада треба да пронађемо начин да га оценимо.

### Оцените свој модел

Горњи сажетак описује прилагођавање подацима за обучавање. Да бисте видели колико добро модел предвиђа наредне сате, користите **евалуацију корак унапред**. Доња петља прилагођава модел најновијим очитавањима по сату за последњих 720 сати и предвиђа наредна три сата пре него што види њихове вредности оптерећења.

После сваког предвиђања додајте само прво новоочитано оптерећење и уклоните најстарије очитавање. Следеће предвиђање почиње сат времена касније, а не три сата касније. Тако се величина прозора за обучавање одржава истом, мада поновно прилагођавање у сваком кораку захтева време.

1. Прво направите тестну тачку података за сваки корак HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | оптерећење | оптерећење+1 | оптерећење+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Предвиђајте вредности за тестне податке овим приступом клизног прозора у петљи чија је дужина једнака дужини тестних података:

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

    Можете пратити ток обучавања:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Упоредите предвиђања са стварним оптерећењем:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Излаз
    |     |            | временска ознака | х   | предвиђање | стварна вредност   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Проверите тачност модела

Проверите тачност модела тако што ћете тестирати његову средњу апсолутну процентуалну грешку (MAPE) за сва предвиђања.

> **🧮 Прикажи ми математику**
>
> ![MAPE](../../../../translated_images/sr/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) се користи за приказ тачности предвиђања као односа дефинисаног горњом формулом. Разлика између стварне вредности<sub>t</sub> и предвиђене вредности<sub>t</sub> дели се стварном вредношћу<sub>t</sub>. „Апсолутна вредност у овом израчунавању сабира се за сваку предвиђену временску тачку и дели бројем прилагођених тачака n.“ [Википедија](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Запишите једначину у коду:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Израчунајте MAPE за један корак:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE предвиђања за један корак: 0.5570581332313952 %

1. Одштампајте MAPE за предвиђање у више корака:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Мања вредност MAPE-а је боља. Као основни модел, покушајте да предвидите последње уочено оптерећење за сва три сата сваког предвиђања. Упоредите његову грешку са грешком модела за исте тестне сате, хоризонт предвиђања по хоризонт.

1. Као и увек, овакву меру тачности лакше је сагледати визуелно, па је прикажимо на графикону:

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

    ![модел временске серије](../../../../translated_images/sr/accuracy.2c47fe1bf15f44b3.webp)

Где предвиђање добро прати оптерећење, а где пропушта врхунац?

---

## 🚀Изазов

Истражите начине за тестирање тачности модела временске серије. У овој лекцији помињемо MAPE, али постоје ли друге методе које бисте могли да користите? Истражите их и забележите своја сазнања. Корисан документ можете пронаћи [овде](https://otexts.com/fpp2/accuracy.html)

## [Квиз после предавања](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Понављање и самостално учење

Ова лекција се бави само основама предвиђања временских серија помоћу ARIMA модела. Одвојите мало времена да продубите своје знање истражујући [овај репозиторијум](https://microsoft.github.io/forecasting/) и његове различите типове модела да бисте сазнали на које се још начине могу правити модели временских серија.

## Задатак

[Нови ARIMA модел](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->