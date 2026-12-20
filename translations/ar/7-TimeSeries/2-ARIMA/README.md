# التنبؤ بالسلاسل الزمنية باستخدام ARIMA

في الدرس السابق، تعلّمت قليلًا عن التنبؤ بالسلاسل الزمنية، وحمّلت مجموعة بيانات تعرض تقلبات الحمل الكهربائي خلال فترة زمنية.

[![مقدمة إلى ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 انقر على الصورة أعلاه لمشاهدة فيديو: مقدمة موجزة إلى نماذج ARIMA. المثال مكتوب بلغة R، لكن المفاهيم عامة.

## [اختبار ما قبل المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## مقدمة

في هذا الدرس، ستتعرّف على طريقة محددة لبناء النماذج باستخدام [ARIMA: *A*(ذاتي)*R*(انحداري) *I*(متكامل) *M*(متوسط متحرك) *A*(متوسط)](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). تناسب نماذج ARIMA بشكل خاص ملاءمة البيانات التي تُظهر [عدم الاستقرارية](https://wikipedia.org/wiki/Stationary_process).

## مفاهيم عامة

لتتمكن من العمل باستخدام ARIMA، عليك معرفة بعض المفاهيم:

- 🎓 **الاستقرارية**. في السياق الإحصائي، تشير الاستقرارية إلى البيانات التي لا يتغير توزيعها عند إزاحتها زمنيًا. أما البيانات غير المستقرة، فتُظهر تقلبات ناجمة عن اتجاهات يجب تحويلها كي يتسنى تحليلها. ويمكن للموسمية، على سبيل المثال، أن تُحدث تقلبات في البيانات، ويمكن التخلص منها بعملية «الفروق الموسمية».

- 🎓 **[أخذ الفروق](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. يشير أخذ الفروق في البيانات، أيضًا في السياق الإحصائي، إلى عملية تحويل البيانات غير المستقرة لجعلها مستقرة، وذلك بإزالة اتجاهها غير الثابت. «يزيل أخذ الفروق التغيرات في مستوى السلسلة الزمنية، ويتخلص من الاتجاه والموسمية، وبالتالي يثبت متوسط السلسلة الزمنية». [ورقة بحثية بقلم Shixiong وآخرين](https://arxiv.org/abs/1904.07632)

## ARIMA في سياق السلاسل الزمنية

لنفكك مكونات ARIMA كي نفهم على نحو أفضل كيف تساعدنا في نمذجة السلاسل الزمنية والتنبؤ بها.

- **AR — الانحدار الذاتي**. تنظر نماذج الانحدار الذاتي، كما يوحي اسمها، إلى الوراء زمنيًا لتحليل القيم السابقة في بياناتك ووضع افتراضات بشأنها. وتُسمى هذه القيم السابقة «الإزاحات». ومن الأمثلة على ذلك بيانات تعرض المبيعات الشهرية للأقلام. ويُعد إجمالي مبيعات كل شهر «متغيرًا متطورًا» في مجموعة البيانات. ويُبنى هذا النموذج على أن «متغير الاهتمام المتطور يُجرى انحداره على قيمه المتأخرة الخاصة (أي القيم السابقة) ». [ويكيبيديا](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — متكامل**. على عكس نماذج «ARMA» المشابهة، يشير الحرف «I» في ARIMA إلى جانبها *[التكاملي](https://wikipedia.org/wiki/Order_of_integration)* . وتكون البيانات «متكاملة» عند تطبيق خطوات أخذ الفروق للتخلص من عدم الاستقرارية.

- **MA — المتوسط المتحرك**. يشير جانب [المتوسط المتحرك](https://wikipedia.org/wiki/Moving-average_model) في هذا النموذج إلى متغير المخرجات الذي يُحدَّد بملاحظة القيم الحالية والسابقة للإزاحات.

الخلاصة: يُستخدم ARIMA لجعل النموذج يلائم الشكل الخاص لبيانات السلاسل الزمنية بأكبر قدر ممكن.

## تمرين — بناء نموذج ARIMA

افتح [_/العمل_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) المجلد في هذا الدرس، وابحث عن الملف [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. شغّل دفتر الملاحظات لتحميل `statsmodels` مكتبة Python؛ ستحتاج إليها لنماذج ARIMA.

1. حمّل المكتبات اللازمة

1. حمّل الآن عدة مكتبات أخرى مفيدة لرسم البيانات:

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

1. حمّل البيانات من الملف `/data/energy.csv` إلى إطار بيانات Pandas وألقِ نظرة عليها:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. ارسم جميع بيانات الطاقة المتاحة من يناير 2012 إلى ديسمبر 2014. لا يُفترض أن يكون هناك ما يثير الدهشة، فقد رأينا هذه البيانات في الدرس السابق:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    والآن، لنبنِ نموذجًا!

### إنشاء مجموعتي بيانات التدريب والاختبار

قسّم القراءات الساعية حسب الوقت، من دون خلطها. ابدأ بالقراءات الأقدم للتدريب، ثم تحقّق من التنبؤات بمقارنتها بقراءات لاحقة لم تكن متاحة بعد عند إصدار كل تنبؤ.

1. استخدم الفترة من 1 نوفمبر إلى 29 ديسمبر 2014 للتدريب. واحتفظ بالساعات الـ48 الأخيرة، أي يومي 30 و31 ديسمبر، للاختبار:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. اعرض الفروق بصريًا:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![بيانات التدريب والاختبار](../../../../translated_images/ar/train-test.8928d14e5b91fc94.webp)

### إعداد البيانات للتدريب

عليك الآن إعداد البيانات للتدريب بإجراء التصفية والتحجيم. صفِّ مجموعة البيانات لتشمل الفترات الزمنية والأعمدة التي تحتاج إليها فقط، ثم حوّل مقياسها لضمان وقوع البيانات ضمن المجال 0 إلى 1.

1. صفِّ مجموعة البيانات الأصلية لتشمل الفترات الزمنية المذكورة لكل مجموعة، ولتقتصر على العمود المطلوب «load» والتاريخ:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    يمكنك رؤية شكل البيانات:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. حوّل مقياس البيانات ليقع ضمن النطاق (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. اعرض البيانات الأصلية والبيانات المحوّلة بصريًا:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![الأصلية](../../../../translated_images/ar/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/ar/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. بعد معايرة البيانات المحوّلة مقياسيًا، يمكنك تحويل مقياس بيانات الاختبار:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### تنفيذ ARIMA

حان وقت تنفيذ ARIMA! ستستخدم الآن مكتبة `statsmodels` التي ثبّتها سابقًا.

عليك الآن اتباع عدة خطوات

   1. عرّف النموذج باستدعاء `SARIMAX()` ومرّر إليه معلمات النموذج: p وd وq، وكذلك P وD وQ.
   2. جهّز النموذج ببيانات التدريب عبر استدعاء الدالة() .
   3. أصدر التنبؤات باستدعاء الدالة `forecast()` وتحديد عدد الخطوات (التي `horizon`) ستتنبأ بها.

> 🎓 ما وظيفة كل هذه المعلمات؟ في نموذج ARIMA، توجد 3 معلمات تُستخدم لنمذجة الجوانب الرئيسية للسلسلة الزمنية: الموسمية والاتجاه والضجيج. وهذه المعلمات هي:

`p`: المعلمة المرتبطة بجانب الانحدار الذاتي في النموذج، والتي تتضمن *القيم السابقة* .
`d`: المعلمة المرتبطة بالجزء التكاملي من النموذج، والتي تؤثر في مقدار *أخذ الفروق* (🎓 تذكّر أخذ الفروق 👆؟) المطلوب تطبيقه على سلسلة زمنية.
`q`: المعلمة المرتبطة بجزء المتوسط المتحرك في النموذج.

> ملاحظة: إذا كانت بياناتك ذات جانب موسمي — كما هي الحال هنا — فنستخدم نموذج ARIMA موسميًا (SARIMA). وفي هذه الحالة، عليك استخدام مجموعة أخرى من المعلمات: `P`, `D`، و `Q` التي تصف الارتباطات نفسها التي تصفها `p`, `d`، و `q`، لكنها تقابل المكونات الموسمية في النموذج.

1. ابدأ بتحديد قيمة الأفق التي تفضلها. لنجرب 3 ساعات:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    قد يكون اختيار أفضل قيم لمعلمات نموذج ARIMA صعبًا، إذ يتطلب قدرًا من الاجتهاد والوقت. وقد تفكر في استخدام دالة `auto_arima()` من مكتبة [`pyramid` المكتبة](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. جرّب الآن بعض الاختيارات اليدوية للعثور على نموذج جيد.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    يُطبع جدول بالنتائج.

لقد بنيت نموذجك الأول! علينا الآن إيجاد طريقة لتقييمه.

### تقييم النموذج

يلخّص ما سبق مدى ملاءمة النموذج لبيانات التدريب. لمعرفة مدى جودة تنبؤ النموذج بالساعات اللاحقة، استخدم **التقييم التقدمي**. تلائم الحلقة أدناه نموذجًا مع أحدث 720 قراءة ساعية، وتتنبأ بالساعات الثلاث التالية قبل الاطلاع على أحمالها.

بعد كل تنبؤ، أضف الحمل الجديد الذي رُصد أولًا فقط، واحذف أقدم قراءة. يبدأ التنبؤ التالي بعد ساعة واحدة، لا بعد ثلاث ساعات. وبهذا يظل حجم نافذة التدريب ثابتًا، رغم أن إعادة الملاءمة في كل خطوة تستغرق وقتًا.

1. أولًا، أنشئ نقطة بيانات اختبار لكل خطوة من خطوات HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | الحمل | الحمل+1 | الحمل+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. أصدر تنبؤات لبيانات الاختبار باستخدام أسلوب النافذة المنزلقة هذا، ضمن حلقة بطول بيانات الاختبار:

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

    يمكنك مشاهدة عملية التدريب:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. قارن التنبؤات بالحمل الفعلي:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    المخرجات
    |     |            | الطابع الزمني | الساعة   | التنبؤ | الفعلي   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### تحقّق من دقة النموذج

تحقّق من دقة نموذجك بحساب متوسط نسبة الخطأ المطلق (MAPE) لجميع التنبؤات.

> **🧮 أرني طريقة الحساب**
>
> ![MAPE](../../../../translated_images/ar/mape.fd87bbaf4d346846.webp)
>
>  [يُستخدم MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) لإظهار دقة التنبؤ كنسبة تُعرّفها المعادلة أعلاه. ويُقسم الفرق بين القيمة الفعلية<sub>t</sub> والقيمة المتوقعة<sub>t</sub> على القيمة الفعلية<sub>t</sub>. «تُجمع القيمة المطلقة في هذا الحساب لكل نقطة زمنية جرى التنبؤ بها، ثم تُقسم على عدد النقاط التي جرت ملاءمتها n». [ويكيبيديا](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. عبّر عن المعادلة برمجيًا:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. احسب MAPE لخطوة واحدة:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE لتنبؤ خطوة واحدة:  0.5570581332313952 %

1. اطبع MAPE للتنبؤ متعدد الخطوات:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    كلما انخفضت قيمة MAPE كان ذلك أفضل. وللمقارنة، جرّب التنبؤ بالحمل المرصود أخيرًا لجميع الساعات الثلاث في كل تنبؤ. وقارن خطأه بخطأ النموذج للساعات نفسها في الاختبار، أفق تنبؤ واحدًا في كل مرة.

1. لكن كما هو الحال دائمًا، يسهل فهم هذا النوع من قياس الدقة عند رؤيته بصريًا، فلنرسمه:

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

    ![نموذج السلسلة الزمنية](../../../../translated_images/ar/accuracy.2c47fe1bf15f44b3.webp)

أين يتتبع التنبؤ الحمل عن كثب، وأين لا يرصد ذروة؟

---

## 🚀 تحدٍّ

تعمّق في طرق اختبار دقة نموذج السلاسل الزمنية. تناولنا MAPE في هذا الدرس، لكن هل توجد طرق أخرى يمكنك استخدامها؟ ابحث عنها ودوّن ملاحظاتك. يمكنك العثور على مستند مفيد [هنا](https://otexts.com/fpp2/accuracy.html)

## [اختبار ما بعد المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## مراجعة ودراسة ذاتية

يتناول هذا الدرس أساسيات التنبؤ بالسلاسل الزمنية باستخدام ARIMA فقط. خصص بعض الوقت لتعميق معرفتك من خلال التعمق في [هذا المستودع](https://microsoft.github.io/forecasting/) وأنواع نماذجه المختلفة لتتعلم طرقًا أخرى لبناء نماذج السلاسل الزمنية.

## التكليف

[نموذج ARIMA جديد](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->