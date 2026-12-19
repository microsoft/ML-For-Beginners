# ARIMA वापरून कालमालिकेचे पूर्वानुमान

मागील धड्यात तुम्ही कालमालिकेच्या पूर्वानुमानाबद्दल थोडे शिकला आणि एका कालावधीत विद्युत भारातील चढ-उतार दर्शवणारा डेटासेट लोड केला.

[![ARIMA ची ओळख](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 व्हिडिओ पाहण्यासाठी वरील प्रतिमेवर क्लिक करा: ARIMA मॉडेल्सची थोडक्यात ओळख. उदाहरण R मध्ये केले आहे, पण संकल्पना सर्वत्र लागू होतात.

## [पूर्व-व्याख्यान प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## ओळख

या धड्यात, तुम्ही मॉडेल तयार करण्याचा एक विशिष्ट मार्ग जाणून घ्याल [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA मॉडेल्स विशेषतः अशा डेटाला अनुरूप ठरतात ज्यात [अस्थिरता](https://wikipedia.org/wiki/Stationary_process).

## सामान्य संकल्पना

ARIMA वापरण्यासाठी तुम्हाला काही संकल्पना माहीत असणे आवश्यक आहे:

- 🎓 **स्थिरता**. सांख्यिकीय संदर्भात, स्थिरता म्हणजे वेळेत सरकवले असता ज्याचे वितरण बदलत नाही असा डेटा. त्यामुळे अस्थिर डेटामध्ये प्रवृत्तींमुळे चढ-उतार दिसतात; विश्लेषणासाठी त्याचे रूपांतर करणे आवश्यक असते. उदाहरणार्थ, ऋतुमानामुळे डेटामध्ये चढ-उतार येऊ शकतात आणि 'ऋतुमानानुसार फरक काढण्याच्या' प्रक्रियेद्वारे ते दूर करता येतात.

- 🎓 **[फरक काढणे](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. सांख्यिकीय संदर्भात, डेटामधील फरक काढणे म्हणजे स्थिर नसलेल्या डेटाची स्थिरता आणण्यासाठी त्याची स्थिर नसलेली प्रवृत्ती काढून त्याचे रूपांतर करण्याची प्रक्रिया. "फरक काढल्याने कालमालिकेच्या पातळीतील बदल दूर होतात, प्रवृत्ती आणि ऋतुमान नाहीसे होते आणि परिणामी कालमालिकेची सरासरी स्थिर होते." [Shixiong आणि सहलेखकांचा लेख](https://arxiv.org/abs/1904.07632)

## कालमालिकेच्या संदर्भात ARIMA

कालमालिकांचे मॉडेलिंग करण्यात आणि त्यावर आधारित पूर्वानुमान करण्यात ARIMA कशी मदत करते हे अधिक चांगल्या प्रकारे समजून घेण्यासाठी, त्याचे घटक उलगडून पाहूया.

- **AR — AutoRegressive साठी**. नावाप्रमाणेच, ऑटोरेग्रेसीव्ह मॉडेल्स तुमच्या डेटामधील मागील मूल्यांचे विश्लेषण करण्यासाठी आणि त्यांच्याविषयी गृहीतके मांडण्यासाठी वेळेत 'मागे' पाहतात. या मागील मूल्यांना 'लॅग' म्हणतात. पेन्सिलींच्या मासिक विक्रीची माहिती दाखवणारा डेटा हे याचे उदाहरण आहे. प्रत्येक महिन्याची एकूण विक्री डेटासेटमधील 'बदलणारा चल' मानली जाईल. या मॉडेलमध्ये, "अभ्यासाधीन बदलत्या चलाचे स्वतःच्या विलंबित (म्हणजेच, आधीच्या) मूल्यांवर प्रतिगमन केले जाते." [विकिपीडिया](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — Integrated साठी**. तत्सम 'ARMA' मॉडेल्सच्या उलट, ARIMA मधील 'I' म्हणजे त्याचा *[समाकलित](https://wikipedia.org/wiki/Order_of_integration)* पैलू. अस्थिरता दूर करण्यासाठी फरक काढण्याच्या पायऱ्या लागू केल्या जातात, तेव्हा डेटा 'समाकलित' होतो.

- **MA — Moving Average साठी**. या मॉडेलचा [चल सरासरीचा](https://wikipedia.org/wiki/Moving-average_model) पैलू म्हणजे चालू आणि मागील लॅग मूल्यांचे निरीक्षण करून निश्चित केला जाणारा आउटपुट चल.

थोडक्यात: कालमालिका डेटाच्या विशिष्ट स्वरूपाशी मॉडेल शक्य तितके जुळवण्यासाठी ARIMA वापरले जाते.

## सराव — ARIMA मॉडेल तयार करा

या धड्यातील [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) फोल्डर उघडा आणि [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) फाइल शोधा.

1. लोड करण्यासाठी नोटबुक चालवा `statsmodels` Python लायब्ररी; ARIMA मॉडेल्ससाठी तुम्हाला तिची आवश्यकता असेल.

1. आवश्यक लायब्ररी लोड करा

1. आता, डेटा आलेखात दाखवण्यासाठी उपयुक्त अशा आणखी काही लायब्ररी लोड करा:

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

1. यामधून डेटा लोड करा `/data/energy.csv` फाइल Pandas dataframe मध्ये वाचा आणि पाहा:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. जानेवारी 2012 ते डिसेंबर 2014 या कालावधीतील उपलब्ध सर्व ऊर्जा डेटाचा आलेख काढा. काही अनपेक्षित दिसायला नको, कारण मागील धड्यात आपण हा डेटा पाहिला होता:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    आता, मॉडेल तयार करूया!

### प्रशिक्षण आणि चाचणी डेटासेट तयार करा

तासागणिक नोंदी वेळेनुसार विभागा; त्यांचा क्रम बदलू नका. आधीच्या नोंदी प्रशिक्षणासाठी घ्या, मग प्रत्येक पूर्वानुमान करताना अद्याप उपलब्ध नसलेल्या नंतरच्या नोंदींशी पूर्वानुमानांची तुलना करा.

1. प्रशिक्षणासाठी 1 नोव्हेंबर ते 29 डिसेंबर 2014 हा कालावधी वापरा. शेवटचे 48 तास, म्हणजे 30 आणि 31 डिसेंबर, चाचणीसाठी ठेवा:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. फरकांचे दृश्यरूप पाहा:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![प्रशिक्षण आणि चाचणी डेटा](../../../../translated_images/mr/train-test.8928d14e5b91fc94.webp)

### प्रशिक्षणासाठी डेटा तयार करा

आता, फिल्टरिंग आणि स्केलिंग करून प्रशिक्षणासाठी डेटा तयार करा. आवश्यक कालखंड आणि स्तंभच समाविष्ट होतील असा डेटासेट फिल्टर करा आणि डेटा 0,1 या अंतरालात मांडला जाईल याची खात्री करण्यासाठी स्केल करा.

1. मूळ डेटासेट फिल्टर करून प्रत्येक संचासाठी वर नमूद केलेले कालखंड आणि फक्त आवश्यक असलेला 'load' स्तंभ व तारीख समाविष्ट करा:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    डेटाचा आकार तुम्ही पाहू शकता:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. डेटा या श्रेणीत आणण्यासाठी स्केल करा (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. मूळ आणि स्केल केलेल्या डेटाचे दृश्यरूप पाहा:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![मूळ](../../../../translated_images/mr/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/mr/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. आता स्केल केलेला डेटा समायोजित केला आहे, त्यामुळे चाचणी डेटाही स्केल करा:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA लागू करा

ARIMA लागू करण्याची वेळ आली आहे! आता तुम्ही वापराल `statsmodels` तुम्ही आधी स्थापित केलेली लायब्ररी.

आता तुम्हाला काही पायऱ्या पार पाडाव्या लागतील

   1. हे कॉल करून मॉडेल परिभाषित करा `SARIMAX()` आणि मॉडेलचे p, d, आणि q पॅरामीटर्स तसेच P, D, आणि Q पॅरामीटर्स द्या.
   2. fit कॉल करून प्रशिक्षण डेटासाठी मॉडेल तयार करा() फंक्शन.
   3. हे फंक्शन कॉल करून पूर्वानुमान करा `forecast()` आणि पायऱ्यांची संख्या निर्दिष्ट करा (ज्यांचा `horizon`) पूर्वानुमान करायचा आहे.

> 🎓 हे सर्व पॅरामीटर्स कशासाठी आहेत? ARIMA मॉडेलमध्ये कालमालिकेच्या प्रमुख पैलूंचे मॉडेलिंग करण्यासाठी 3 पॅरामीटर्स वापरले जातात: ऋतुमान, प्रवृत्ती आणि नॉइज. हे पॅरामीटर्स आहेत:

`p`: मॉडेलच्या ऑटोरेग्रेसीव्ह पैलूशी संबंधित पॅरामीटर, जो समाविष्ट करतो *मागील* मूल्ये.
`d`: मॉडेलच्या समाकलित भागाशी संबंधित पॅरामीटर, जो प्रमाणावर परिणाम करतो *फरक काढण्याच्या* (🎓 फरक काढणे आठवतेय ना 👆?) कालमालिकेवर लागू करायचे.
`q`: मॉडेलच्या चल-सरासरी भागाशी संबंधित पॅरामीटर.

> टीप: तुमच्या डेटामध्ये ऋतुमानाचा पैलू असल्यास—आणि या डेटामध्ये तो आहे—आम्ही ऋतुमानानुसार ARIMA मॉडेल वापरतो (SARIMA). अशा वेळी तुम्हाला पॅरामीटर्सचा आणखी एक संच वापरावा लागतो: `P`, `D`, आणि `Q` जे यांच्याप्रमाणेच संबंध दर्शवतात `p`, `d`, आणि `q`, पण ते मॉडेलच्या ऋतुमानाशी संबंधित घटकांना लागू होतात.

1. सुरुवातीला तुमच्या पसंतीचे पूर्वानुमान क्षितिज ठरवा. 3 तास वापरून पाहूया:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA मॉडेलच्या पॅरामीटर्ससाठी सर्वोत्तम मूल्ये निवडणे आव्हानात्मक असू शकते, कारण ते काहीसे व्यक्तिनिष्ठ आणि वेळखाऊ असते. तुम्ही वापरण्याचा विचार करू शकता `auto_arima()` या लायब्ररीमधील फंक्शन [`pyramid` लायब्ररी](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. आत्तासाठी, चांगले मॉडेल शोधण्यासाठी काही मूल्ये स्वतः निवडून पाहा.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    निकालांचा तक्ता दाखवला जातो.

तुम्ही तुमचे पहिले मॉडेल तयार केले आहे! आता त्याचे मूल्यमापन करण्याचा मार्ग शोधूया.

### तुमच्या मॉडेलचे मूल्यमापन करा

वरील सारांश प्रशिक्षण डेटाशी केलेले जुळवणी वर्णन करतो. नंतरच्या तासांचे पूर्वानुमान मॉडेल किती चांगले करते हे पाहण्यासाठी, वापरा **वॉक-फॉरवर्ड मूल्यमापन**. खालील लूप सर्वात अलीकडील 720 तासागणिक नोंदींवर मॉडेल बसवतो आणि त्यांपैकी कोणताही भार पाहण्यापूर्वी पुढील तीन तासांचे पूर्वानुमान करतो.

प्रत्येक पूर्वानुमानानंतर, नव्याने दिसलेल्या भारांपैकी फक्त पहिला जोडा आणि सर्वात जुनी नोंद काढून टाका. पुढील पूर्वानुमान तीन तासांनंतर नव्हे, तर एका तासानंतर सुरू होते. यामुळे प्रशिक्षण विंडोचा आकार तोच राहतो; मात्र प्रत्येक पायरीवर मॉडेल पुन्हा बसवायला वेळ लागतो.

1. प्रथम, प्रत्येक HORIZON पायरीसाठी एक चाचणी डेटा पॉइंट तयार करा.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | भार | भार+1 | भार+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. चाचणी डेटाच्या लांबीइतक्या लूपमध्ये ही स्लाइडिंग विंडो पद्धत वापरून तुमच्या चाचणी डेटावर पूर्वानुमान करा:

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

    प्रशिक्षणाची प्रक्रिया तुम्ही पाहू शकता:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. पूर्वानुमानांची प्रत्यक्ष भाराशी तुलना करा:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    आउटपुट
    |     |            | टाइमस्टॅम्प | तास   | पूर्वानुमान | प्रत्यक्ष   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### मॉडेलची अचूकता तपासा

तुमच्या मॉडेलची सरासरी निरपेक्ष टक्केवारी त्रुटी तपासून त्याची अचूकता मोजा (MAPE) सर्व पूर्वानुमानांवरील.

> **🧮 गणित दाखवा**
>
> ![MAPE](../../../../translated_images/mr/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) वरील सूत्रानुसार गुणोत्तर म्हणून परिभाषित केलेली पूर्वानुमानाची अचूकता दाखवण्यासाठी वापरले जाते. प्रत्यक्ष<sub>t</sub> आणि पूर्वानुमानित<sub>t</sub> यांतील फरकाला प्रत्यक्ष<sub>t</sub>ने भागले जाते. "या गणनेतील निरपेक्ष मूल्य प्रत्येक पूर्वानुमानित वेळेच्या बिंदूसाठी एकत्र केले जाते आणि जुळवलेल्या बिंदूंच्या n संख्येने भागले जाते." [विकिपीडिया](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. समीकरण कोडमध्ये लिहा:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. एका पायरीचा MAPE मोजा:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    एका पायरीच्या पूर्वानुमानाचा MAPE: 0.5570581332313952 %

1. अनेक पायऱ्यांच्या पूर्वानुमानाचा MAPE दाखवा:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE जितका कमी, तितके चांगले. आधाररेषा म्हणून, प्रत्येक पूर्वानुमानातील तिन्ही तासांसाठी शेवटचा निरीक्षण केलेला भार भाकीत करून पाहा. प्रत्येक पूर्वानुमान क्षितिजासाठी त्याच चाचणी तासांवरील या त्रुटीची मॉडेलच्या त्रुटीशी तुलना करा.

1. नेहमीप्रमाणे, अशा प्रकारचे अचूकतेचे मोजमाप दृश्यरूपात पाहणे अधिक सोपे असते; म्हणून त्याचा आलेख काढूया:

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

    ![कालमालिका मॉडेल](../../../../translated_images/mr/accuracy.2c47fe1bf15f44b3.webp)

पूर्वानुमान भाराशी कुठे जवळून जुळतो, आणि शिखर कुठे चुकवतो?

---

## 🚀 आव्हान

कालमालिका मॉडेलची अचूकता तपासण्याच्या पद्धतींचा शोध घ्या. या धड्यात आपण MAPE चा उल्लेख केला आहे, पण इतर कोणत्या पद्धती वापरता येतील? त्यांचे संशोधन करा आणि त्यांवर टिपणे लिहा. उपयुक्त दस्तऐवज [येथे](https://otexts.com/fpp2/accuracy.html)

## [उत्तर-व्याख्यान प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## पुनरावलोकन आणि स्व-अभ्यास

या धड्यात ARIMA सह टाइम सिरीज फोरकास्टिंगच्या फक्त मूलभूत बाबींचा समावेश आहे. तुमचे ज्ञान अधिक सखोल करण्यासाठी थोडा वेळ काढून [या रेपॉझिटरीचा](https://microsoft.github.io/forecasting/) आणि तिच्या विविध मॉडेल प्रकारांचा अभ्यास करा, जेणेकरून टाइम सिरीज मॉडेल्स तयार करण्याचे इतर मार्ग जाणून घेता येतील.

## असाइनमेंट

[एक नवीन ARIMA मॉडेल](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->