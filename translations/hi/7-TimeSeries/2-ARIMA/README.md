# ARIMA के साथ समय-श्रृंखला का पूर्वानुमान

पिछले पाठ में आपने समय-श्रृंखला के पूर्वानुमान के बारे में थोड़ा सीखा और एक ऐसा डेटासेट लोड किया जिसमें समय के साथ विद्युत भार में उतार-चढ़ाव दिखता है।

[![ARIMA का परिचय](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 वीडियो देखने के लिए ऊपर दी गई छवि पर क्लिक करें: ARIMA मॉडल का संक्षिप्त परिचय। उदाहरण R में दिया गया है, लेकिन अवधारणाएँ सार्वभौमिक हैं।

## [पाठ-पूर्व प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## परिचय

इस पाठ में, आप इनके साथ मॉडल बनाने का एक विशेष तरीका जानेंगे [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)। ARIMA मॉडल विशेष रूप से ऐसे डेटा के अनुरूप बनाए जाते हैं जो [गैर-स्थिरता](https://wikipedia.org/wiki/Stationary_process).

## सामान्य अवधारणाएँ

ARIMA के साथ काम करने के लिए आपको कुछ अवधारणाओं के बारे में जानना होगा:

- 🎓 **स्थिरता**. सांख्यिकीय संदर्भ में, स्थिरता उस डेटा को कहते हैं जिसका वितरण समय में आगे-पीछे खिसकाने पर नहीं बदलता। इसलिए, गैर-स्थिर डेटा में ऐसे रुझानों के कारण उतार-चढ़ाव दिखते हैं जिन्हें विश्लेषण के लिए बदलना पड़ता है। उदाहरण के लिए, मौसमी प्रभाव डेटा में उतार-चढ़ाव ला सकता है और इसे 'मौसमी अंतरकरण' प्रक्रिया से हटाया जा सकता है।

- 🎓 **[अंतरकरण](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. सांख्यिकीय संदर्भ में, डेटा का अंतरकरण गैर-स्थिर डेटा को उसके गैर-स्थिर रुझान को हटाकर स्थिर बनाने की प्रक्रिया है। "अंतरकरण समय-श्रृंखला के स्तर में होने वाले बदलावों को हटाता है, रुझान और मौसमी प्रभाव को समाप्त करता है और परिणामस्वरूप समय-श्रृंखला के माध्य को स्थिर करता है।" [Shixiong आदि का शोधपत्र](https://arxiv.org/abs/1904.07632)

## समय-श्रृंखला के संदर्भ में ARIMA

आइए ARIMA के विभिन्न हिस्सों को समझें, ताकि यह बेहतर ढंग से जान सकें कि यह समय-श्रृंखला का मॉडल बनाने और उसके आधार पर पूर्वानुमान करने में हमारी कैसे मदद करता है।

- **AR - AutoRegressive के लिए**. नाम से ही स्पष्ट है कि ऑटोरेग्रेसिव मॉडल आपके डेटा के पिछले मानों का विश्लेषण करने और उनके बारे में अनुमान लगाने के लिए समय में 'पीछे' देखते हैं। इन पिछले मानों को 'लैग' कहा जाता है। उदाहरण के लिए, ऐसा डेटा लें जो पेंसिलों की मासिक बिक्री दिखाता हो। प्रत्येक महीने की कुल बिक्री को डेटासेट में एक 'परिवर्ती चर' माना जाएगा। यह मॉडल इस प्रकार बनाया जाता है कि "रुचि के परिवर्ती चर का उसके अपने विलंबित (अर्थात, पिछले) मानों पर प्रतिगमन किया जाता है।" [विकिपीडिया](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - Integrated के लिए**. इसी तरह के 'ARMA' मॉडल से अलग, ARIMA में 'I' इसके *[समाकलित](https://wikipedia.org/wiki/Order_of_integration)* पहलू को दर्शाता है। अंतरकरण के चरण लागू करके गैर-स्थिरता हटाए जाने पर डेटा 'समाकलित' होता है।

- **MA - Moving Average के लिए**. इस मॉडल का [मूविंग एवरेज](https://wikipedia.org/wiki/Moving-average_model) पहलू उस आउटपुट चर को दर्शाता है जो लैग के वर्तमान और पिछले मानों को देखकर निर्धारित होता है।

निष्कर्ष: ARIMA का उपयोग समय-श्रृंखला डेटा के विशेष स्वरूप के अनुरूप मॉडल को यथासंभव सटीक बनाने के लिए किया जाता है।

## अभ्यास - ARIMA मॉडल बनाएँ

इस पाठ के [_/कार्यशील_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) फ़ोल्डर को खोलें और [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) फ़ाइल ढूँढ़ें।

1. नोटबुक चलाकर `statsmodels` Python लाइब्रेरी लोड करें; ARIMA मॉडल के लिए आपको इसकी आवश्यकता होगी।

1. आवश्यक लाइब्रेरी लोड करें

1. अब, डेटा का आलेख बनाने के लिए कुछ और उपयोगी लाइब्रेरी लोड करें:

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

1. डेटा को `/data/energy.csv` फ़ाइल से लोड करके Pandas डेटा फ़्रेम में रखें और उसे देखें:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. जनवरी 2012 से दिसंबर 2014 तक के सभी उपलब्ध ऊर्जा डेटा का आलेख बनाएँ। इसमें कोई आश्चर्य नहीं होना चाहिए, क्योंकि हमने यह डेटा पिछले पाठ में देखा था:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    अब, एक मॉडल बनाते हैं!

### प्रशिक्षण और परीक्षण डेटासेट बनाएँ

घंटेवार रीडिंग को समय के अनुसार बाँटें, उन्हें फेरबदल न करें। प्रशिक्षण के लिए पहले की रीडिंग लें, फिर बाद की उन रीडिंग के विरुद्ध पूर्वानुमानों की जाँच करें जो प्रत्येक पूर्वानुमान करते समय उपलब्ध नहीं थीं।

1. प्रशिक्षण के लिए 1 नवंबर से 29 दिसंबर 2014 तक का डेटा लें। परीक्षण के लिए आख़िरी 48 घंटे, यानी 30 और 31 दिसंबर, रखें:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. अंतर को दृश्य रूप में देखें:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![प्रशिक्षण और परीक्षण डेटा](../../../../translated_images/hi/train-test.8928d14e5b91fc94.webp)

### प्रशिक्षण के लिए डेटा तैयार करें

अब, आपको डेटा को फ़िल्टर और स्केल करके प्रशिक्षण के लिए तैयार करना होगा। अपने डेटासेट को फ़िल्टर करके केवल आवश्यक समयावधियाँ और कॉलम शामिल करें, और यह सुनिश्चित करने के लिए स्केल करें कि डेटा 0 और 1 के अंतराल में आए।

1. मूल डेटासेट को फ़िल्टर करके प्रत्येक सेट के लिए केवल ऊपर बताई गई समयावधियाँ और आवश्यक 'load' कॉलम के साथ तारीख शामिल करें:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    आप डेटा का आकार देख सकते हैं:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. डेटा को इस सीमा में स्केल करें (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. मूल और स्केल किए गए डेटा को दृश्य रूप में देखें:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![मूल](../../../../translated_images/hi/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/hi/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. अब जब आपने स्केल किए गए डेटा को कैलिब्रेट कर लिया है, तो परीक्षण डेटा को स्केल करें:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA लागू करें

अब ARIMA लागू करने का समय है! अब आप उस `statsmodels` लाइब्रेरी का उपयोग करेंगे जिसे आपने पहले इंस्टॉल किया था।

अब आपको कई चरणों का पालन करना होगा

   1. कॉल करके मॉडल परिभाषित करें `SARIMAX()` और मॉडल के पैरामीटर दें: p, d और q पैरामीटर, तथा P, D और Q पैरामीटर।
   2. fit() फ़ंक्शन को कॉल करके प्रशिक्षण डेटा के लिए मॉडल तैयार करें।
   3. कॉल करके पूर्वानुमान करें `forecast()` फ़ंक्शन और चरणों की संख्या निर्दिष्ट करें (जिस `horizon`) का पूर्वानुमान करना है।

> 🎓 इन सभी पैरामीटर का क्या काम है? ARIMA मॉडल में समय-श्रृंखला के मुख्य पहलुओं—मौसमी प्रभाव, रुझान और शोर—का मॉडल बनाने के लिए 3 पैरामीटर उपयोग किए जाते हैं। ये पैरामीटर हैं:

`p`: मॉडल के ऑटोरेग्रेसिव पहलू से जुड़ा पैरामीटर, जो शामिल करता है *पिछले* मान।
`d`: मॉडल के समाकलित हिस्से से जुड़ा पैरामीटर, जो अंतरकरण की मात्रा को प्रभावित करता है *अंतरकरण* (🎓 याद है, अंतरकरण क्या है 👆?) जिसे समय-श्रृंखला पर लागू करना है।
`q`: मॉडल के मूविंग एवरेज हिस्से से जुड़ा पैरामीटर।

> ध्यान दें: यदि आपके डेटा में मौसमी पहलू है—जैसा कि इस डेटा में है—तो हम मौसमी ARIMA मॉडल का उपयोग करते हैं (SARIMA)। इस स्थिति में आपको पैरामीटरों के एक और समूह का उपयोग करना होगा: `P`, `D`, और `Q` जो इनके समान संबंध दर्शाते हैं `p`, `d`, और `q`, लेकिन मॉडल के मौसमी घटकों के अनुरूप होते हैं।

1. सबसे पहले अपना पसंदीदा पूर्वानुमान क्षितिज निर्धारित करें। आइए 3 घंटे आज़माएँ:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA मॉडल के पैरामीटरों के लिए सर्वोत्तम मान चुनना चुनौतीपूर्ण हो सकता है, क्योंकि यह कुछ हद तक व्यक्तिपरक है और इसमें समय लगता है। आप `auto_arima()` लाइब्रेरी के [`pyramid` फ़ंक्शन का उपयोग करने पर विचार कर सकते हैं](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. अभी के लिए, एक अच्छा मॉडल खोजने हेतु कुछ मान स्वयं चुनकर देखें।

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    परिणामों की एक तालिका प्रिंट होती है।

आपने अपना पहला मॉडल बना लिया है! अब हमें इसका मूल्यांकन करने का तरीका ढूँढ़ना है।

### अपने मॉडल का मूल्यांकन करें

ऊपर दिया गया सारांश प्रशिक्षण डेटा पर किए गए फ़िट का वर्णन करता है। यह देखने के लिए कि मॉडल बाद के घंटों का पूर्वानुमान कितनी अच्छी तरह करता है, उपयोग करें **वॉक-फ़ॉरवर्ड मूल्यांकन**. नीचे दिया गया लूप सबसे हाल की 720 घंटेवार रीडिंग पर मॉडल फ़िट करता है और किसी भी नए लोड को देखने से पहले अगले तीन घंटों का पूर्वानुमान करता है।

हर पूर्वानुमान के बाद, केवल सबसे नया देखा गया लोड जोड़ें और सबसे पुरानी रीडिंग हटाएँ। अगला पूर्वानुमान तीन घंटे बाद नहीं, बल्कि एक घंटे बाद शुरू होता है। इससे प्रशिक्षण विंडो का आकार समान रहता है, हालाँकि हर चरण पर दोबारा फ़िट करने में समय लगता है।

1. पहले, प्रत्येक HORIZON चरण के लिए एक परीक्षण डेटा बिंदु बनाएँ।

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | लोड | लोड+1 | लोड+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. अपने परीक्षण डेटा पर, परीक्षण डेटा की लंबाई जितने आकार के लूप में इस स्लाइडिंग विंडो तरीके का उपयोग करके पूर्वानुमान करें:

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

    आप प्रशिक्षण की प्रक्रिया देख सकते हैं:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. पूर्वानुमानों की तुलना वास्तविक लोड से करें:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    आउटपुट
    |     |            | टाइमस्टैम्प | घंटा   | पूर्वानुमान | वास्तविक   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### मॉडल की सटीकता जाँचें

अपने मॉडल की सटीकता जाँचने के लिए सभी पूर्वानुमानों पर इसका माध्य निरपेक्ष प्रतिशत त्रुटि (MAPE) जाँचें।

> **🧮 गणित दिखाएँ**
>
> ![MAPE](../../../../translated_images/hi/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) का उपयोग ऊपर दिए गए सूत्र से परिभाषित अनुपात के रूप में पूर्वानुमान की सटीकता दिखाने के लिए किया जाता है। वास्तविक<sub>t</sub> और पूर्वानुमानित<sub>t</sub> के बीच के अंतर को वास्तविक<sub>t</sub>से विभाजित किया जाता है। "इस गणना में प्रत्येक पूर्वानुमानित समय-बिंदु के लिए निरपेक्ष मान जोड़ा जाता है और फ़िट किए गए बिंदुओं की संख्या n से विभाजित किया जाता है।" [विकिपीडिया](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. समीकरण को कोड में लिखें:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. एक चरण का MAPE निकालें:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    एक चरण के पूर्वानुमान का MAPE:  0.5570581332313952 %

1. बहु-चरणीय पूर्वानुमान का MAPE प्रिंट करें:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    कम MAPE बेहतर है। आधार-रेखा के रूप में, प्रत्येक पूर्वानुमान के तीनों घंटों के लिए आख़िरी देखे गए लोड का पूर्वानुमान करने का प्रयास करें। समान परीक्षण घंटों के लिए, एक बार में एक पूर्वानुमान क्षितिज लेकर, इसकी त्रुटि की तुलना मॉडल की त्रुटि से करें।

1. लेकिन हमेशा की तरह, इस तरह की सटीकता को दृश्य रूप में देखना आसान है, तो आइए इसका आलेख बनाएँ:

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

    ![एक समय-श्रृंखला मॉडल](../../../../translated_images/hi/accuracy.2c47fe1bf15f44b3.webp)

पूर्वानुमान कहाँ लोड का सटीक अनुसरण करता है, और कहाँ किसी शिखर से चूक जाता है?

---

## 🚀चुनौती

समय-श्रृंखला मॉडल की सटीकता जाँचने के तरीकों की पड़ताल करें। इस पाठ में हमने MAPE पर चर्चा की है, लेकिन क्या ऐसे अन्य तरीके भी हैं जिनका आप उपयोग कर सकते हैं? उनके बारे में शोध करें और टिप्पणियाँ लिखें। एक उपयोगी दस्तावेज़ यहाँ मिल सकता है [यहाँ](https://otexts.com/fpp2/accuracy.html)

## [पाठ-पश्चात प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## पुनरावलोकन और स्व-अध्ययन

यह पाठ ARIMA के साथ टाइम सीरीज़ पूर्वानुमान की केवल बुनियादी बातें बताता है। अपना ज्ञान और गहरा करने के लिए, कुछ समय निकालें और इसमें गहराई से जाएँ [यह रिपॉजिटरी](https://microsoft.github.io/forecasting/) और इसके विभिन्न मॉडल प्रकारों का अध्ययन करके टाइम सीरीज़ मॉडल बनाने के दूसरे तरीके जानें।

## असाइनमेंट

[एक नया ARIMA मॉडल](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->