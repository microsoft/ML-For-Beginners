# ARIMAతో కాల శ్రేణి అంచనా

మునుపటి పాఠంలో, మీరు కాల శ్రేణి అంచనా గురించి కొంత తెలుసుకున్నారు మరియు కొంత కాలవ్యవధిలో విద్యుత్ లోడ్‌లోని హెచ్చుతగ్గులను చూపించే డేటాసెట్‌ను లోడ్ చేశారు.

[![ARIMA పరిచయం](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 వీడియోను చూడటానికి పై చిత్రంపై క్లిక్ చేయండి: ARIMA మోడళ్లకు సంక్షిప్త పరిచయం. ఉదాహరణ Rలో చేయబడింది, కానీ భావనలు అన్ని చోట్లా వర్తిస్తాయి.

## [పాఠానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## పరిచయం

ఈ పాఠంలో, మోడళ్లను నిర్మించడానికి ఒక నిర్దిష్ట పద్ధతిని మీరు తెలుసుకుంటారు [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA మోడళ్లు ప్రత్యేకంగా సరిపోతాయి, ముఖ్యంగా ఈ లక్షణం చూపించే డేటాకు అమర్చడానికి [స్థిరత్వం లేనితనం](https://wikipedia.org/wiki/Stationary_process).

## సాధారణ భావనలు

ARIMAతో పనిచేయాలంటే, మీరు తెలుసుకోవాల్సిన కొన్ని భావనలు ఉన్నాయి:

- 🎓 **స్థిరత్వం**. గణాంకాల దృష్టిలో, కాలంలో స్థానాన్ని మార్చినప్పుడు పంపిణీ మారని డేటాను స్థిరత్వం అంటారు. కాబట్టి, స్థిరత్వం లేని డేటాలో ధోరణుల కారణంగా హెచ్చుతగ్గులు కనిపిస్తాయి; వాటిని విశ్లేషించడానికి ముందు రూపాంతరం చేయాలి. ఉదాహరణకు, ఋతుక్రమం డేటాలో హెచ్చుతగ్గులను కలిగించవచ్చు; 'ఋతుక్రమ వ్యత్యాసీకరణ' ప్రక్రియ ద్వారా దాన్ని తొలగించవచ్చు.

- 🎓 **[వ్యత్యాసీకరణ](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. గణాంకాల దృష్టిలో, డేటా వ్యత్యాసీకరణ అంటే స్థిరత్వం లేని డేటాలోని మార్పులేని ధోరణిని తొలగించి, దాన్ని స్థిరంగా మార్చే రూపాంతర ప్రక్రియ. “వ్యత్యాసీకరణ కాల శ్రేణి స్థాయిలోని మార్పులను తొలగిస్తుంది; ధోరణి, ఋతుక్రమాన్ని తొలగించి, తద్వారా కాల శ్రేణి సగటును స్థిరీకరిస్తుంది.” [Shixiong తదితరుల పరిశోధనా పత్రం](https://arxiv.org/abs/1904.07632)

## కాల శ్రేణుల సందర్భంలో ARIMA

కాల శ్రేణులను నమూనా చేయడానికి, వాటిపై అంచనాలు రూపొందించడానికి ARIMA ఎలా సహాయపడుతుందో మరింత బాగా అర్థం చేసుకోవడానికి, దానిలోని భాగాలను విడదీసి చూద్దాం.

- **AR - ఆటోరిగ్రెసివ్‌ కోసం**. పేరు సూచించినట్లుగా, ఆటోరిగ్రెసివ్ మోడళ్లు మీ డేటాలోని గత విలువలను విశ్లేషించి, వాటి గురించి అంచనాలు వేయడానికి కాలంలో 'వెనక్కి' చూస్తాయి. ఈ గత విలువలను 'లాగ్‌లు' అంటారు. పెన్సిళ్ల నెలవారీ అమ్మకాలను చూపించే డేటా దీనికి ఒక ఉదాహరణ. ప్రతి నెల అమ్మకాల మొత్తాన్ని డేటాసెట్‌లో 'పరిణామం చెందే వేరియబుల్'గా పరిగణిస్తారు. ఈ మోడల్ ఇలా నిర్మించబడుతుంది: “ఆసక్తి ఉన్న పరిణామం చెందే వేరియబుల్‌ను దాని స్వంత లాగ్ చేయబడిన (అంటే, మునుపటి) విలువలపై రిగ్రెషన్ చేస్తారు.” [వికీపీడియా](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - ఇంటిగ్రేటెడ్‌ కోసం**. ఇలాంటి 'ARMA' మోడళ్లకు భిన్నంగా, ARIMAలోని 'I' అనేది దాని *[ఇంటిగ్రేటెడ్](https://wikipedia.org/wiki/Order_of_integration)* అంశాన్ని సూచిస్తుంది. స్థిరత్వం లేనితనాన్ని తొలగించేందుకు వ్యత్యాసీకరణ దశలను వర్తింపజేసినప్పుడు డేటా 'ఇంటిగ్రేటెడ్' అవుతుంది.

- **MA - మూవింగ్ యావరేజ్ కోసం**. ఈ మోడల్‌లోని [మూవింగ్ యావరేజ్](https://wikipedia.org/wiki/Moving-average_model) అంశం, ప్రస్తుత మరియు గత లాగ్ విలువలను పరిశీలించడం ద్వారా నిర్ణయించే అవుట్‌పుట్ వేరియబుల్‌ను సూచిస్తుంది.

సారాంశంగా: కాల శ్రేణి డేటా యొక్క ప్రత్యేక రూపానికి సాధ్యమైనంత దగ్గరగా సరిపోయే మోడల్‌ను రూపొందించడానికి ARIMA ఉపయోగపడుతుంది.

## వ్యాయామం - ARIMA మోడల్‌ను రూపొందించండి

ఈ పాఠంలోని [_/పని చేసే_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ఫోల్డర్‌ను తెరిచి, అందులోని [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) ఫైల్‌ను కనుగొనండి.

1. లోడ్ చేయడానికి నోట్‌బుక్‌ను అమలు చేయండి `statsmodels` Python లైబ్రరీ; ARIMA మోడళ్లకు ఇది అవసరం.

1. అవసరమైన లైబ్రరీలను లోడ్ చేయండి

1. ఇప్పుడు, డేటాను చిత్రీకరించడానికి ఉపయోగపడే మరికొన్ని లైబ్రరీలను లోడ్ చేయండి:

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

1. డేటాను ఈ `/data/energy.csv` ఫైల్ నుంచి లోడ్ చేసి Pandas డేటాఫ్రేమ్‌లోకి తీసుకొని పరిశీలించండి:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. 2012 జనవరి నుంచి 2014 డిసెంబర్ వరకు అందుబాటులో ఉన్న మొత్తం శక్తి డేటాను ప్లాట్ చేయండి. గత పాఠంలో ఈ డేటాను చూసినందున ఆశ్చర్యం కలగకూడదు:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ఇప్పుడు, ఒక మోడల్‌ను రూపొందిద్దాం!

### శిక్షణ, పరీక్ష డేటాసెట్‌లను సృష్టించండి

ఇప్పుడు మీ డేటా లోడ్ అయింది, కాబట్టి దాన్ని శిక్షణ, పరీక్ష సెట్‌లుగా విభజించవచ్చు. శిక్షణ సెట్‌తో మీ మోడల్‌కు శిక్షణ ఇస్తారు. సాధారణంగా, మోడల్ శిక్షణ పూర్తయ్యాక, పరీక్ష సెట్‌ను ఉపయోగించి దాని ఖచ్చితత్వాన్ని అంచనా వేస్తారు. భవిష్యత్తు కాలవ్యవధుల నుంచి మోడల్‌కు సమాచారం అందకుండా ఉండేందుకు, శిక్షణ సెట్‌తో పోలిస్తే పరీక్ష సెట్ కాలంలో మరింత తర్వాతి వ్యవధిని కవర్ చేస్తుందని నిర్ధారించాలి.

1. 2014 సెప్టెంబర్ 1 నుంచి అక్టోబర్ 31 వరకు రెండు నెలల వ్యవధిని శిక్షణ సెట్‌కు కేటాయించండి. పరీక్ష సెట్‌లో 2014 నవంబర్ 1 నుంచి డిసెంబర్ 31 వరకు రెండు నెలల వ్యవధి ఉంటుంది:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    ఈ డేటా రోజువారీ శక్తి వినియోగాన్ని ప్రతిబింబిస్తుంది కాబట్టి, ఇందులో బలమైన ఋతుపరమైన నమూనా ఉంది; అయితే వినియోగం ఇటీవలి రోజుల్లోని వినియోగానికి అత్యంత దగ్గరగా ఉంటుంది.

1. తేడాలను దృశ్యరూపంలో చూడండి:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![శిక్షణ, పరీక్ష డేటా](../../../../translated_images/te/train-test.8928d14e5b91fc94.webp)

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### శిక్షణ కోసం డేటాను సిద్ధం చేయండి

ఇప్పుడు, మీ డేటాను ఫిల్టర్ చేసి స్కేల్ చేయడం ద్వారా శిక్షణకు సిద్ధం చేయాలి. అవసరమైన కాలవ్యవధులు, నిలువు వరుసలు మాత్రమే ఉండేలా డేటాసెట్‌ను ఫిల్టర్ చేయండి; డేటా 0,1 విరామంలో ఉండేలా స్కేల్ చేయండి.

1. ప్రతి సెట్‌కు పైన పేర్కొన్న కాలవ్యవధులు మాత్రమే ఉండేలా, అలాగే అవసరమైన 'load' నిలువు వరుసతో పాటు తేదీ మాత్రమే ఉండేలా అసలు డేటాసెట్‌ను ఫిల్టర్ చేయండి:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    డేటా ఆకారాన్ని మీరు చూడవచ్చు:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. డేటాను పరిధి (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. లో ఉండేలా స్కేల్ చేయండి: అసలు డేటా వర్సెస్ స్కేల్ చేసిన డేటాను దృశ్యరూపంలో చూడండి:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![అసలు](../../../../translated_images/te/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/te/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. ఇప్పుడు మీరు డేటాను స్కేల్ చేయడం పూర్తిచేశారు కాబట్టి, పరీక్ష డేటాను కూడా స్కేల్ చేయవచ్చు:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMAను అమలు చేయండి

ARIMAను అమలు చేయాల్సిన సమయం వచ్చింది! ఇప్పుడు మీరు ఇంతకు ముందు ఇన్‌స్టాల్ చేసిన `statsmodels` లైబ్రరీని ఉపయోగిస్తారు.

ఇప్పుడు మీరు అనేక దశలను అనుసరించాలి

   1. దీనిని పిలిచి మోడల్‌ను నిర్వచించండి `SARIMAX()` మరియు మోడల్ పరామితులు: p, d, q అలాగే P, D, Q పరామితులను అందించండి.
   2. fitను పిలిచి, శిక్షణ డేటా కోసం మోడల్‌ను సిద్ధం చేయండి() ఫంక్షన్.
   3. దీనిని పిలిచి అంచనాలు రూపొందించండి `forecast()` ఫంక్షన్‌కు, అంచనా వేయాల్సిన దశల సంఖ్యను పేర్కొనండి (అనే `horizon`) అంచనా వేయాలి.

> 🎓 ఈ పరామితులన్నీ దేనికి? ARIMA మోడల్‌లో, కాల శ్రేణిలోని ప్రధాన అంశాలు—ఋతుక్రమం, ధోరణి, నాయిస్—వాటిని నమూనా చేయడంలో సహాయపడే 3 పరామితులు ఉంటాయి. అవి:

`p`: మోడల్‌లోని ఆటోరిగ్రెసివ్ అంశానికి సంబంధించిన పరామితి; ఇది *గత* విలువలను కలుపుతుంది.
`d`: మోడల్‌లోని ఇంటిగ్రేటెడ్ భాగానికి సంబంధించిన పరామితి; ఇది వ్యత్యాసీకరణ పరిమాణాన్ని ప్రభావితం చేస్తుంది *వ్యత్యాసీకరణ* (🎓 వ్యత్యాసీకరణ గుర్తుందా? 👆) కాల శ్రేణికి వర్తింపజేయాల్సినది.
`q`: మోడల్‌లోని మూవింగ్ యావరేజ్ భాగానికి సంబంధించిన పరామితి.

> గమనిక: మీ డేటాలో ఋతుపరమైన అంశం ఉంటే—ఈ డేటాలో ఉన్నట్లుగా—మేము సీజనల్ ARIMA మోడల్‌ను ఉపయోగిస్తాము (SARIMA). అటువంటప్పుడు, మరో సమూహం పరామితులను ఉపయోగించాలి: `P`, `D`, మరియు `Q` ఇవి `p`, `d`, మరియు `q`,లతో సమానమైన సంబంధాలను వివరిస్తాయి; అయితే మోడల్‌లోని ఋతుపరమైన భాగాలకు వర్తిస్తాయి.

1. ముందుగా, మీకు కావలసిన హరైజన్ విలువను సెట్ చేయండి. 3 గంటలతో ప్రయత్నిద్దాం:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA మోడల్ పరామితులకు ఉత్తమ విలువలను ఎంచుకోవడం సవాలుగా ఉంటుంది, ఎందుకంటే ఇది కొంతవరకు వ్యక్తిగత నిర్ణయంపై ఆధారపడి, సమయం తీసుకుంటుంది. మీరు ఈ `auto_arima()` ఫంక్షన్‌ను [`pyramid` లైబ్రరీ నుంచి ఉపయోగించడాన్ని పరిగణించవచ్చు](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. ప్రస్తుతానికి, మంచి మోడల్‌ను కనుగొనడానికి కొన్ని విలువలను మాన్యువల్‌గా ఎంచుకుని ప్రయత్నించండి.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    ఫలితాల పట్టిక ముద్రించబడుతుంది.

మీరు మీ మొదటి మోడల్‌ను రూపొందించారు! ఇప్పుడు దాన్ని అంచనా వేయడానికి ఒక మార్గాన్ని కనుగొనాలి.

### మీ మోడల్‌ను అంచనా వేయండి

మీ మోడల్‌ను అంచనా వేయడానికి, ఇలా పిలిచే `walk forward` వాలిడేషన్‌ను చేయవచ్చు. వాస్తవంలో, కొత్త డేటా అందుబాటులోకి వచ్చిన ప్రతిసారీ కాల శ్రేణి మోడళ్లకు మళ్లీ శిక్షణ ఇస్తారు. దీని వల్ల ప్రతి కాల దశలో మోడల్ ఉత్తమ అంచనాను రూపొందించగలదు.

ఈ పద్ధతిని ఉపయోగించి కాల శ్రేణి ప్రారంభం నుంచి మొదలుపెట్టి, శిక్షణ డేటాసెట్‌పై మోడల్‌కు శిక్షణ ఇవ్వండి. ఆ తర్వాతి కాల దశకు అంచనా రూపొందించండి. తెలిసిన విలువతో ఆ అంచనాను పోల్చి అంచనా వేస్తారు. తెలిసిన విలువను చేర్చేలా శిక్షణ సెట్‌ను విస్తరించి, ఈ ప్రక్రియను మళ్లీ చేయండి.

> గమనిక: మరింత సమర్థవంతమైన శిక్షణ కోసం, శిక్షణ సెట్ విండోను స్థిరంగా ఉంచాలి. అలా చేస్తే, శిక్షణ సెట్‌కు కొత్త పరిశీలనను చేర్చిన ప్రతిసారీ, సెట్ ప్రారంభంలోని పరిశీలనను తొలగిస్తారు.

ఈ ప్రక్రియ, ఆచరణలో మోడల్ ఎలా పనిచేస్తుందో మరింత నమ్మదగిన అంచనాను అందిస్తుంది. అయితే, ఇన్ని మోడళ్లను సృష్టించడానికి గణన వ్యయం ఉంటుంది. డేటా చిన్నదైతే లేదా మోడల్ సరళమైనదైతే ఇది ఆమోదయోగ్యం; కానీ పెద్ద స్థాయిలో సమస్య కావచ్చు.

కాల శ్రేణి మోడల్ మూల్యాంకనానికి వాక్-ఫార్వర్డ్ వాలిడేషన్ అత్యుత్తమ ప్రమాణం; మీ స్వంత ప్రాజెక్టులకూ దీన్ని సిఫార్సు చేస్తున్నాం.

1. ముందుగా, ప్రతి HORIZON దశకు ఒక పరీక్ష డేటా పాయింట్‌ను సృష్టించండి.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON+1):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='h')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | లోడ్ | లోడ్+1 | లోడ్+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point.

1. పరీక్ష డేటా పొడవుకు సమానమైన లూప్‌లో, ఈ స్లైడింగ్ విండో పద్ధతిని ఉపయోగించి మీ పరీక్ష డేటాపై అంచనాలు రూపొందించండి:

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

    శిక్షణ జరుగుతున్న తీరును మీరు చూడవచ్చు:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. అంచనాలను వాస్తవ లోడ్‌తో పోల్చండి:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    అవుట్‌పుట్
    |     |            | టైమ్‌స్టాంప్ | h   | అంచనా | వాస్తవం   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### మోడల్ ఖచ్చితత్వాన్ని పరిశీలించండి

మీ మోడల్ యొక్క సగటు సంపూర్ణ శాతం లోపాన్ని పరీక్షించి దాని ఖచ్చితత్వాన్ని పరిశీలించండి (MAPE) అన్ని అంచనాలపై.

> **🧮 గణితాన్ని చూపించండి**
>
> ![MAPE](../../../../translated_images/te/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) పై సూత్రం ద్వారా నిర్వచించిన నిష్పత్తిగా అంచనా ఖచ్చితత్వాన్ని చూపించడానికి ఉపయోగిస్తారు. వాస్తవమైన<sub>t</sub> మరియు అంచనా వేసిన<sub>t</sub> ల మధ్య తేడాను వాస్తవమైన<sub>t</sub>తో భాగిస్తారు. “ఈ లెక్కలోని సంపూర్ణ విలువను అంచనా వేసిన ప్రతి కాల బిందువుకూ కలిపి, సరిపోల్చిన బిందువుల సంఖ్య nతో భాగిస్తారు.” [వికీపీడియా](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. సమీకరణాన్ని కోడ్‌లో వ్యక్తీకరించండి:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. ఒక దశకు సంబంధించిన MAPEను లెక్కించండి:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    ఒక దశ అంచనా MAPE: 0.5570581332313952 %

1. బహుళ-దశల అంచనా MAPEను ముద్రించండి:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    తక్కువ విలువ ఉండటం మంచిది: MAPE 10 ఉన్న అంచనా 10% మేర తప్పుగా ఉందని పరిగణించండి.

1. కానీ ఎప్పటిలాగే, ఈ రకమైన ఖచ్చితత్వ కొలతను దృశ్యమానంగా చూడటం సులభం, కాబట్టి దాన్ని గ్రాఫ్‌లో చూపిద్దాం:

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
        ax = plt.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        ax = fig.add_subplot(111)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![టైమ్ సిరీస్ మోడల్](../../../../translated_images/te/accuracy.2c47fe1bf15f44b3.webp)

🏆 మంచి ఖచ్చితత్వం ఉన్న మోడల్‌ను చూపించే చక్కని గ్రాఫ్. బాగా చేశారు!

---

## 🚀సవాలు

టైమ్ సిరీస్ మోడల్ ఖచ్చితత్వాన్ని పరీక్షించే మార్గాలను లోతుగా పరిశీలించండి. ఈ పాఠంలో మేము MAPE గురించి ప్రస్తావించాం, కానీ మీరు ఉపయోగించగల ఇతర పద్ధతులు ఏమైనా ఉన్నాయా? వాటి గురించి పరిశోధించి, వాటిని వివరించండి. ఉపయోగకరమైన పత్రం [ఇక్కడ](https://otexts.com/fpp2/accuracy.html)

## [పాఠం తర్వాతి క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## పునశ్చరణ మరియు స్వీయ అధ్యయనం

ARIMAతో టైమ్ సిరీస్ ఫోర్‌కాస్టింగ్‌కు సంబంధించిన ప్రాథమిక అంశాలను మాత్రమే ఈ పాఠం ప్రస్తావిస్తుంది. మీ జ్ఞానాన్ని మరింతగా పెంచుకోవడానికి, లోతుగా పరిశీలించడానికి కొంత సమయం కేటాయించండి [ఈ రిపోజిటరీని](https://microsoft.github.io/forecasting/) మరియు దానిలోని వివిధ మోడల్ రకాలను పరిశీలించి, టైమ్ సిరీస్ మోడళ్లను రూపొందించే ఇతర మార్గాలను తెలుసుకోండి.

## అసైన్‌మెంట్

[ఒక కొత్త ARIMA మోడల్](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->