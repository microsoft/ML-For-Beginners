# ARIMA प्रयोग गरेर समय शृङ्खलाको पूर्वानुमान

अघिल्लो पाठमा तपाईंले समय शृङ्खलाको पूर्वानुमानबारे केही कुरा सिक्नुभयो र एक अवधिमा विद्युत् भारमा हुने उतारचढाव देखाउने डेटासेट लोड गर्नुभयो।

[![ARIMA को परिचय](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 भिडियो हेर्न माथिको तस्बिरमा क्लिक गर्नुहोस्: ARIMA मोडेलहरूको संक्षिप्त परिचय। उदाहरण R मा गरिएको छ, तर अवधारणाहरू सबै ठाउँमा लागू हुन्छन्।

## [पाठअघिको प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## परिचय

यस पाठमा, तपाईंले मोडेलहरू निर्माण गर्ने एउटा विशिष्ट तरिका पत्ता लगाउनुहुनेछ [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)। ARIMA मोडेलहरू विशेष गरी यस्तो डेटा मिलाउन उपयुक्त हुन्छन् जसमा [अस्थिरता](https://wikipedia.org/wiki/Stationary_process).

## सामान्य अवधारणाहरू

ARIMA सँग काम गर्न तपाईंले केही अवधारणाबारे जान्न आवश्यक छ:

- 🎓 **स्थिरता**. सांख्यिकीय सन्दर्भमा, स्थिरता भन्नाले समयअनुसार सार्दा वितरण नबदलिने डेटालाई जनाउँछ। त्यसैले अस्थिर डेटामा प्रवृत्तिका कारण उतारचढाव देखिन्छ, जसलाई विश्लेषण गर्नुअघि रूपान्तरण गर्नुपर्छ। उदाहरणका लागि, मौसमीपनले डेटामा उतारचढाव ल्याउन सक्छ र यसलाई ‘मौसमी अन्तरकरण’ प्रक्रियाद्वारा हटाउन सकिन्छ।

- 🎓 **[अन्तरकरण](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. सांख्यिकीय सन्दर्भमा, डेटाको अन्तरकरण भन्नाले स्थिर नभएको डेटाको स्थिर प्रवृत्ति बनाउन त्यसको स्थिर नभएको प्रवृत्ति हटाउने रूपान्तरण प्रक्रियालाई जनाउँछ। “अन्तरकरणले समय शृङ्खलाको स्तरमा हुने परिवर्तनहरू हटाउँछ, प्रवृत्ति र मौसमीपन हटाउँछ र फलस्वरूप समय शृङ्खलाको माध्यलाई स्थिर बनाउँछ।” [Shixiong et al को शोधपत्र](https://arxiv.org/abs/1904.07632)

## समय शृङ्खलाको सन्दर्भमा ARIMA

समय शृङ्खलाको नमुना बनाउन र त्यसका आधारमा पूर्वानुमान गर्न यसले कसरी मद्दत गर्छ भन्ने कुरा बुझ्न ARIMA का भागहरूलाई विस्तारमा हेरौँ।

- **AR - AutoRegressive का लागि**. नामले जनाएझैँ, अटोरेग्रेसिभ मोडेलहरूले तपाईंको डेटाका अघिल्ला मानहरू विश्लेषण गर्न र तिनका बारेमा अनुमान लगाउन समयक्रममा ‘पछाडि’ हेर्छन्। यी अघिल्ला मानहरूलाई ‘ल्याग’ भनिन्छ। पेन्सिलको मासिक बिक्री देखाउने डेटा यसको एउटा उदाहरण हुन सक्छ। प्रत्येक महिनाको कुल बिक्रीलाई डेटासेटमा ‘परिवर्तनशील चल’ मानिन्छ। यो मोडेल यसरी बनाइन्छ: “चासोको परिवर्तनशील चललाई त्यसकै पछाडि सारिएका (अर्थात्, अघिल्ला) मानहरूमा प्रतिगमन गरिन्छ।” [विकिपिडिया](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - Integrated का लागि**. यस्तै ‘ARMA’ मोडेलहरूभन्दा फरक, ARIMA को ‘I’ ले यसको *[एकीकृत](https://wikipedia.org/wiki/Order_of_integration)* पक्षलाई जनाउँछ। अस्थिरता हटाउन अन्तरकरणका चरणहरू लागू गरिएपछि डेटा ‘एकीकृत’ हुन्छ।

- **MA - Moving Average का लागि**. यस मोडेलको [चल औसत](https://wikipedia.org/wiki/Moving-average_model) पक्षले वर्तमान र अघिल्ला ल्याग मानहरू अवलोकन गरेर निर्धारण गरिने आउटपुट चललाई जनाउँछ।

मुख्य कुरा: समय शृङ्खलाको विशेष स्वरूपको डेटासँग सकेसम्म नजिकबाट मिल्ने मोडेल बनाउन ARIMA प्रयोग गरिन्छ।

## अभ्यास - ARIMA मोडेल बनाउनुहोस्

यस पाठको [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) फोल्डर खोल्नुहोस् र [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) फाइल खोज्नुहोस्।

1. नोटबुक चलाएर `statsmodels` Python लाइब्रेरी लोड गर्नुहोस्; ARIMA मोडेलका लागि तपाईंलाई यो चाहिन्छ।

1. आवश्यक लाइब्रेरीहरू लोड गर्नुहोस्

1. अब, डेटा चित्रणका लागि उपयोगी केही थप लाइब्रेरीहरू लोड गर्नुहोस्:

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

1. डेटा `/data/energy.csv` फाइलबाट लोड गरेर Pandas dataframe मा राख्नुहोस् र हेर्नुहोस्:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. जनवरी २०१२ देखि डिसेम्बर २०१४ सम्मका सबै उपलब्ध ऊर्जा डेटालाई चित्रण गर्नुहोस्। कुनै अचम्मको कुरा देखिनु हुँदैन, किनकि हामीले यो डेटा अघिल्लो पाठमा देखेका थियौँ:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    अब, एउटा मोडेल बनाऔँ!

### प्रशिक्षण र परीक्षण डेटासेटहरू बनाउनुहोस्

प्रतिघण्टा रिडिङहरूलाई समयअनुसार छुट्याउनुहोस्, तर तिनीहरूको क्रम नमिसाउनुहोस्। प्रशिक्षणका लागि पहिलेका रिडिङहरूबाट सुरु गर्नुहोस्, त्यसपछि प्रत्येक पूर्वानुमान गर्दा उपलब्ध नभएका पछिल्ला रिडिङहरूसँग पूर्वानुमान जाँच्नुहोस्।

1. प्रशिक्षणका लागि २०१४ नोभेम्बर १ देखि डिसेम्बर २९ सम्मको डेटा प्रयोग गर्नुहोस्। परीक्षणका लागि अन्तिम ४८ घण्टा, डिसेम्बर ३० र ३१, राख्नुहोस्:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. भिन्नताहरूलाई दृश्यात्मक बनाउनुहोस्:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![प्रशिक्षण र परीक्षण डेटा](../../../../translated_images/ne/train-test.8928d14e5b91fc94.webp)

### प्रशिक्षणका लागि डेटा तयार पार्नुहोस्

अब, फिल्टर र स्केल गरेर प्रशिक्षणका लागि डेटा तयार पार्नुहोस्। तपाईंलाई आवश्यक समयावधि र स्तम्भहरू मात्र समावेश हुने गरी डेटासेट फिल्टर गर्नुहोस्, र डेटा ० देखि १ को अन्तरालमा पर्ने सुनिश्चित गर्न स्केल गर्नुहोस्।

1. मूल डेटासेटलाई माथि उल्लेख गरिएका समयावधिहरू र आवश्यक ‘load’ स्तम्भ तथा मिति मात्र समावेश हुने गरी फिल्टर गर्नुहोस्:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    डेटाको आकार हेर्न सक्नुहुन्छ:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. डेटालाई यो दायरामा रहने गरी स्केल गर्नुहोस् (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. मूल र स्केल गरिएको डेटालाई दृश्यात्मक रूपमा तुलना गर्नुहोस्:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![मूल](../../../../translated_images/ne/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/ne/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. अब स्केल गरिएको डेटालाई क्यालिब्रेट गरिसकेपछि, परीक्षण डेटा पनि स्केल गर्न सक्नुहुन्छ:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA कार्यान्वयन गर्नुहोस्

ARIMA कार्यान्वयन गर्ने समय भयो! अब तपाईंले पहिले स्थापना गर्नुभएको `statsmodels` लाइब्रेरी प्रयोग गर्नुहुनेछ।

अब तपाईंले केही चरणहरू पालना गर्नुपर्नेछ

   1. कल गरेर मोडेल परिभाषित गर्नुहोस् `SARIMAX()` र मोडेलका p, d, र q प्यारामिटरहरू तथा P, D, र Q प्यारामिटरहरू दिनुहोस्।
   2. fit कल गरेर प्रशिक्षण डेटाका लागि मोडेल तयार गर्नुहोस्() फङ्सन।
   3. कल गरेर पूर्वानुमान गर्नुहोस् `forecast()` र चरणहरूको सङ्ख्या निर्दिष्ट गर्नुहोस् (जुन `horizon`) पूर्वानुमान गर्नुपर्ने हो।

> 🎓 यी सबै प्यारामिटरहरू केका लागि हुन्? ARIMA मोडेलमा समय शृङ्खलाका मुख्य पक्षहरू—मौसमीपन, प्रवृत्ति र आवाज—लाई नमुना बनाउन मद्दत गर्ने ३ वटा प्यारामिटर हुन्छन्। ती प्यारामिटरहरू हुन्:

`p`: मोडेलको अटोरेग्रेसिभ पक्षसँग सम्बन्धित प्यारामिटर, जसले समावेश गर्छ *अघिल्ला* मानहरू।
`d`: मोडेलको एकीकृत भागसँग सम्बन्धित प्यारामिटर, जसले *अन्तरकरणको* (🎓 अन्तरकरण सम्झनुहुन्छ 👆?) समय शृङ्खलामा लागू गर्नुपर्ने परिमाणलाई असर गर्छ।
`q`: मोडेलको चल औसत भागसँग सम्बन्धित प्यारामिटर।

> नोट: तपाईंको डेटामा मौसमी पक्ष छ भने—यस डेटामा छ—हामी मौसमी ARIMA मोडेल प्रयोग गर्छौँ (SARIMA)। त्यस अवस्थामा तपाईंले प्यारामिटरहरूको अर्को सेट प्रयोग गर्नुपर्छ: `P`, `D`, र `Q` जसले `p`, `d`, र `q`सँग उस्तै सम्बन्धहरू जनाउँछन्, तर मोडेलका मौसमी घटकसँग सम्बन्धित हुन्छन्।

1. पहिले आफ्नो मनपर्ने पूर्वानुमान अवधि सेट गर्नुहोस्। ३ घण्टा प्रयास गरौँ:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA मोडेलका प्यारामिटरहरूका उत्तम मान छान्नु चुनौतीपूर्ण हुन सक्छ, किनकि यो केही हदसम्म व्यक्तिपरक र समय लाग्ने काम हो। तपाईंले एउटा `auto_arima()` फङ्सन प्रयोग गर्ने विचार गर्न सक्नुहुन्छ, जुन [`pyramid` लाइब्रेरीबाट उपलब्ध छ](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. अहिलेलाई राम्रो मोडेल भेट्टाउन केही मानहरू आफैँ छानेर प्रयास गर्नुहोस्।

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    नतिजाहरूको तालिका देखाइन्छ।

तपाईंले आफ्नो पहिलो मोडेल बनाउनुभयो! अब यसको मूल्याङ्कन गर्ने तरिका खोज्नुपर्छ।

### आफ्नो मोडेलको मूल्याङ्कन गर्नुहोस्

माथिको सारांशले प्रशिक्षण डेटामा गरिएको फिट वर्णन गर्छ। पछिल्ला घण्टाहरूको पूर्वानुमान मोडेलले कति राम्रो गर्छ भनेर हेर्न **क्रमिक अग्रगामी मूल्याङ्कन**. तलको लूपले पछिल्लो ७२० घण्टाका रिडिङहरूमा मोडेल फिट गर्छ र तिनको भार थाहा पाउनुअघि आगामी तीन घण्टाको पूर्वानुमान गर्छ।

प्रत्येक पूर्वानुमानपछि, नयाँ देखिएको पहिलो भार मात्र थप्नुहोस् र सबैभन्दा पुरानो रिडिङ हटाउनुहोस्। अर्को पूर्वानुमान तीन घण्टापछि होइन, एक घण्टापछि सुरु हुन्छ। यसले प्रशिक्षण विन्डोलाई उही आकारमा राख्छ, यद्यपि प्रत्येक चरणमा फेरि फिट गर्न समय लाग्छ।

1. पहिले, प्रत्येक HORIZON चरणका लागि тест डेटा बिन्दु बनाउनुहोस्।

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

1. परीक्षण डेटाको लम्बाइ बराबरको लूपमा यो स्लाइडिङ विन्डो विधि प्रयोग गरेर परीक्षण डेटामा पूर्वानुमान गर्नुहोस्:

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

    प्रशिक्षण भइरहेको हेर्न सक्नुहुन्छ:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. पूर्वानुमानलाई वास्तविक भारसँग तुलना गर्नुहोस्:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    आउटपुट
    |     |            | टाइमस्ट्याम्प | h   | पूर्वानुमान | वास्तविक   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### मोडेलको शुद्धता जाँच्नुहोस्

सबै पूर्वानुमानमा औसत निरपेक्ष प्रतिशत त्रुटि परीक्षण गरेर आफ्नो मोडेलको शुद्धता जाँच्नुहोस् (MAPE) ।

> **🧮 गणित देखाउनुहोस्**
>
> ![MAPE](../../../../translated_images/ne/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) माथिको सूत्रले परिभाषित गरेको अनुपातका रूपमा पूर्वानुमानको शुद्धता देखाउन प्रयोग गरिन्छ। वास्तविक<sub>t</sub> र पूर्वानुमान गरिएको<sub>t</sub> बीचको अन्तरलाई वास्तविक<sub>t</sub>ले भाग गरिन्छ। “यस गणनामा निरपेक्ष मानलाई पूर्वानुमान गरिएको प्रत्येक समयबिन्दुका लागि जोडिन्छ र फिट गरिएका बिन्दुहरूको सङ्ख्या n ले भाग गरिन्छ।” [विकिपिडिया](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. समीकरणलाई कोडमा लेख्नुहोस्:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. एउटा चरणको MAPE गणना गर्नुहोस्:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    एक चरणको पूर्वानुमान MAPE:  0.5570581332313952 %

1. बहु-चरण पूर्वानुमानको MAPE प्रिन्ट गर्नुहोस्:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE जति कम भयो, त्यति राम्रो। आधाररेखाका रूपमा, प्रत्येक पूर्वानुमानका तीनै घण्टाका लागि पछिल्लो अवलोकित भारको पूर्वानुमान गर्नुहोस्। प्रत्येक पूर्वानुमान अवधिमा उही परीक्षण घण्टाका लागि यसको त्रुटिलाई मोडेलको त्रुटिसँग तुलना गर्नुहोस्।

1. तर सधैँझैँ, यस प्रकारको शुद्धता मापनलाई दृश्यात्मक रूपमा हेर्न सजिलो हुन्छ, त्यसैले यसलाई चित्रण गरौँ:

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

    ![समय शृङ्खला मोडेल](../../../../translated_images/ne/accuracy.2c47fe1bf15f44b3.webp)

पूर्वानुमानले भारलाई कहाँ नजिकबाट पछ्याउँछ, र कहाँ उच्च बिन्दु छुटाउँछ?

---

## 🚀 चुनौती

समय शृङ्खला मोडेलको शुद्धता परीक्षण गर्ने तरिकाहरू गहिरिएर अध्ययन गर्नुहोस्। यस पाठमा हामीले MAPE बारे चर्चा गर्‍यौँ, तर अरू कुन विधिहरू प्रयोग गर्न सकिन्छ? तिनको खोजी गरेर टिपोट गर्नुहोस्। उपयोगी कागजात [यहाँ](https://otexts.com/fpp2/accuracy.html)

## [पाठपछिको प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## पुनरावलोकन र स्वाध्ययन

यो पाठले ARIMA प्रयोग गरेर समय शृङ्खला पूर्वानुमानका आधारभूत कुराहरू मात्र समेट्छ। आफ्नो ज्ञान अझ गहिरो बनाउन र समय शृङ्खला मोडेलहरू बनाउने अन्य तरिकाहरू सिक्न केही समय निकालेर हेर्नुहोस् [यो रिपोजिटरी](https://microsoft.github.io/forecasting/) र यसका विभिन्न मोडेल प्रकारहरू।

## असाइनमेन्ट

[नयाँ ARIMA मोडेल](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->