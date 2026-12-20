# Прогнозування часових рядів за допомогою ARIMA

На попередньому уроці ви трохи дізналися про прогнозування часових рядів і завантажили набір даних, що демонструє коливання електричного навантаження протягом певного періоду.

[![Вступ до ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Натисніть зображення вище, щоб переглянути відео: короткий вступ до моделей ARIMA. Приклад виконано в R, але концепції універсальні.

## [Тест перед лекцією](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Вступ

На цьому уроці ви дізнаєтеся про особливий спосіб створення моделей за допомогою [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Моделі ARIMA особливо добре підходять для даних, яким властива [нестаціонарність](https://wikipedia.org/wiki/Stationary_process).

## Загальні поняття

Щоб працювати з ARIMA, потрібно знати кілька понять:

- 🎓 **Стаціонарність**. У статистиці стаціонарність означає, що розподіл даних не змінюється зі зсувом у часі. Нестаціонарні дані демонструють коливання, зумовлені тенденціями, які потрібно усунути, перш ніж аналізувати їх. Наприклад, сезонність може спричиняти коливання в даних, які можна усунути за допомогою «сезонного диференціювання».

- 🎓 **[Диференціювання](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. У статистиці диференціювання даних — це процес перетворення нестаціонарних даних на стаціонарні шляхом усунення непостійної тенденції. «Диференціювання усуває зміни рівня часового ряду, прибираючи тенденцію та сезонність і, відповідно, стабілізуючи середнє значення часового ряду». [Стаття Шисіона та співавторів](https://arxiv.org/abs/1904.07632)

## ARIMA у контексті часових рядів

Розгляньмо складові ARIMA, щоб краще зрозуміти, як ця модель допомагає моделювати часові ряди та робити прогнози.

- **AR — авторегресійна складова**. Авторегресійні моделі, як випливає з назви, заглядають у минуле, щоб проаналізувати попередні значення даних і зробити припущення щодо них. Ці попередні значення називаються «лагами». Наприклад, це можуть бути дані про щомісячні продажі олівців. Загальний обсяг продажів за кожен місяць вважатиметься «змінною, що змінюється» в наборі даних. Ця модель будується так: «змінна, що нас цікавить, регресує на власні лагові (тобто попередні) значення». [Вікіпедія](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — інтегрована складова**. На відміну від схожих моделей ARMA, літера «I» в ARIMA позначає її *[інтегрований](https://wikipedia.org/wiki/Order_of_integration)* аспект. Дані є «інтегрованими», якщо до них застосовують кроки диференціювання для усунення нестаціонарності.

- **MA — ковзне середнє**. Аспект [ковзного середнього](https://wikipedia.org/wiki/Moving-average_model) цієї моделі стосується вихідної змінної, значення якої визначається на основі поточного та попередніх значень лагів.

Підсумок: ARIMA використовують, щоб якомога точніше пристосувати модель до особливої форми даних часового ряду.

## Вправа — побудуйте модель ARIMA

Відкрийте [_/робочу_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) папку цього уроку та знайдіть файл [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Запустіть блокнот, щоб завантажити `statsmodels` бібліотеку Python; вона знадобиться для моделей ARIMA.

1. Завантажте необхідні бібліотеки

1. Тепер завантажте ще кілька бібліотек, корисних для побудови графіків даних:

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

1. Завантажте дані з файлу `/data/energy.csv` у фрейм даних Pandas і перегляньте їх:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Побудуйте графік усіх доступних даних про енергоспоживання за період із січня 2012 року до грудня 2014 року. Тут не має бути сюрпризів, адже ми вже бачили ці дані на попередньому уроці:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Тепер побудуймо модель!

### Створіть навчальний і тестовий набори даних

Розділіть погодинні показники за часом, не перемішуючи їх. Для навчання візьміть спочатку ранніші показники, а потім перевірте прогнози на пізніших даних, які ще не були доступні на момент побудови кожного прогнозу.

1. Використайте дані з 1 листопада до 29 грудня 2014 року для навчання. Останні 48 годин — 30 і 31 грудня — залиште для тестування:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Візуалізуйте відмінності:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![навчальні та тестові дані](../../../../translated_images/uk/train-test.8928d14e5b91fc94.webp)

### Підготуйте дані до навчання

Тепер потрібно підготувати дані до навчання, відфільтрувавши та масштабувавши їх. Відфільтруйте набір даних, залишивши лише потрібні часові періоди й стовпці, а потім масштабуйте дані, щоб їхні значення потрапили в інтервал від 0 до 1.

1. Відфільтруйте початковий набір даних, залишивши для кожного набору лише згадані часові періоди та потрібний стовпець «load» разом із датою:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Можна побачити форму даних:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Масштабуйте дані до діапазону (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Візуалізуйте початкові та масштабовані дані:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![початкові дані](../../../../translated_images/uk/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/uk/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Тепер, коли ви налаштували масштабування даних, можна масштабувати тестові дані:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Реалізуйте ARIMA

Час реалізувати ARIMA! Тепер ви скористаєтеся бібліотекою `statsmodels` яку встановили раніше.

Тепер потрібно виконати кілька кроків

   1. Визначте модель за допомогою виклику `SARIMAX()` і передайте параметри моделі: p, d і q, а також P, D і Q.
   2. Підготуйте модель до навчальних даних, викликавши функцію fit() .
   3. Зробіть прогноз, викликавши функцію `forecast()` і вказавши кількість кроків (які потрібно `horizon`) спрогнозувати.

> 🎓 Для чого потрібні всі ці параметри? У моделі ARIMA є 3 параметри, які допомагають моделювати основні аспекти часового ряду: сезонність, тенденцію та шум. Це такі параметри:

`p`: параметр, пов’язаний з авторегресійною складовою моделі, яка враховує *попередні* значення.
`d`: параметр, пов’язаний з інтегрованою складовою моделі, який впливає на обсяг *диференціювання* (🎓 Пам’ятаєте диференціювання 👆?) яке застосовується до часового ряду.
`q`: параметр, пов’язаний зі складовою ковзного середнього моделі.

> Примітка. Якщо вашим даним властива сезонність — а в цьому прикладі саме так, — використовуйте сезонну модель ARIMA (SARIMA). У такому разі потрібно використовувати ще один набір параметрів: `P`, `D`, а також `Q` які описують ті самі залежності, що й `p`, `d`, а також `q`, але відповідають сезонним складовим моделі.

1. Спочатку задайте бажаний горизонт прогнозування. Спробуймо 3 години:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Вибрати найкращі значення параметрів моделі ARIMA може бути непросто, адже це потребує певної суб’єктивності та часу. Можна скористатися функцією `auto_arima()` з бібліотеки [`pyramid` бібліотекою](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Поки що спробуйте вручну підібрати значення, щоб знайти хорошу модель.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Виводиться таблиця результатів.

Ви побудували свою першу модель! Тепер потрібно знайти спосіб її оцінити.

### Оцініть модель

У зведенні вище описано підгонку моделі до навчальних даних. Щоб побачити, наскільки добре модель прогнозує наступні години, використайте **послідовне оцінювання з рухом уперед**. Наведений нижче цикл навчає модель на найновіших 720 погодинних показниках і прогнозує наступні три години, перш ніж побачити дані про навантаження за ці години.

Після кожного прогнозу додайте лише перше щойно отримане значення навантаження та вилучіть найстаріше. Наступний прогноз починається на годину пізніше, а не через три години. Так розмір навчального вікна залишається незмінним, хоча повторне навчання на кожному кроці потребує часу.

1. Спочатку створіть тестову точку даних для кожного кроку HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | навантаження | навантаження+1 | навантаження+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Зробіть прогнози для тестових даних за допомогою підходу зі зсувним вікном у циклі, довжина якого дорівнює довжині тестових даних:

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

    Можна спостерігати за процесом навчання:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Порівняйте прогнози з фактичним навантаженням:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Результат
    |     |            | часова позначка | година   | прогноз | фактичне значення   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Перевірте точність моделі

Перевірте точність моделі, обчисливши середню абсолютну відсоткову похибку (MAPE) для всіх прогнозів.

> **🧮 Покажіть мені математику**
>
> ![MAPE](../../../../translated_images/uk/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) використовують для відображення точності прогнозу як відношення, визначене наведеною вище формулою. Різницю між фактичним значенням<sub>t</sub> і прогнозованим значенням<sub>t</sub> ділять на фактичне значення<sub>t</sub>. «Абсолютне значення в цьому обчисленні підсумовують для кожної прогнозованої точки часу, а потім ділять на кількість точок, для яких виконано підгонку, n». [Вікіпедія](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Запишіть рівняння у вигляді коду:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Обчисліть MAPE для одного кроку:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE прогнозу на один крок: 0.5570581332313952 %

1. Виведіть MAPE багатокрокового прогнозу:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Чим нижче MAPE, тим краще. Для базового рівня спробуйте прогнозувати останнє спостережене значення навантаження для всіх трьох годин кожного прогнозу. Порівняйте похибку цього підходу з похибкою моделі для тих самих тестових годин, розглядаючи по одному горизонту прогнозу за раз.

1. Але, як завжди, такий показник точності легше побачити наочно, тож побудуймо графік:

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

    ![модель часового ряду](../../../../translated_images/uk/accuracy.2c47fe1bf15f44b3.webp)

Де прогноз добре відповідає навантаженню, а де не вловлює пікового значення?

---

## 🚀Завдання

Дослідіть способи перевірки точності моделі часового ряду. На цьому уроці ми розглянули MAPE, але чи є інші методи? Знайдіть інформацію про них і зробіть примітки. Корисний документ можна знайти [тут](https://otexts.com/fpp2/accuracy.html)

## [Тест після лекції](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Огляд і самостійне навчання

У цьому уроці розглянуто лише основи прогнозування часових рядів за допомогою ARIMA. Знайдіть час, щоб поглибити свої знання, дослідивши [цей репозиторій](https://microsoft.github.io/forecasting/) та його різні типи моделей, щоб дізнатися про інші способи побудови моделей часових рядів.

## Завдання

[Нова модель ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Відмова від відповідальності**:
Цей документ було перекладено за допомогою сервісу штучного інтелекту для перекладу [Co-op Translator](https://github.com/Azure/co-op-translator). Хоча ми прагнемо до точності, будь ласка, майте на увазі, що автоматичні переклади можуть містити помилки або неточності. Оригінальний документ рідною мовою слід вважати авторитетним джерелом. Для критично важливої інформації рекомендується професійний людський переклад. Ми не несемо відповідальності за будь-які непорозуміння або неправильні тлумачення, що виникли внаслідок використання цього перекладу.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->