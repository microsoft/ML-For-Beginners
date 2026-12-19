# ARIMAతో కాల శ్రేణి అంచనా

మునుపటి పాఠంలో, కాల శ్రేణి అంచనా గురించి కొంత నేర్చుకుని, కొంత కాలవ్యవధిలో విద్యుత్ లోడ్‌లోని హెచ్చుతగ్గులను చూపే డేటాసెట్‌ను లోడ్ చేశారు.

[![ARIMA పరిచయం](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 వీడియోను చూడటానికి పై చిత్రంపై క్లిక్ చేయండి: ARIMA మోడళ్లకు సంక్షిప్త పరిచయం. ఉదాహరణ Rలో చేయబడింది, కానీ భావనలు అన్నిచోట్లా వర్తిస్తాయి.

## [పాఠానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## పరిచయం

ఈ పాఠంలో, మోడళ్లను రూపొందించడానికి ఒక నిర్దిష్ట విధానాన్ని తెలుసుకుంటారు [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). అస్థిరత చూపే డేటాకు సరిపడేలా రూపొందించడానికి ARIMA మోడళ్లు ప్రత్యేకంగా అనుకూలంగా ఉంటాయి [అస్థిరత్వం](https://wikipedia.org/wiki/Stationary_process).

## సాధారణ భావనలు

ARIMAతో పని చేయాలంటే, మీరు తెలుసుకోవాల్సిన కొన్ని భావనలు ఉన్నాయి:

- 🎓 **స్థిరత్వం**. గణాంక సందర్భంలో, కాలంలో స్థానాన్ని మార్చినప్పుడు పంపిణీ మారని డేటాను స్థిరత్వం సూచిస్తుంది. కాబట్టి, స్థిరత్వం లేని డేటాలో విశ్లేషణకు ముందు రూపాంతరం చేయాల్సిన ధోరణుల వల్ల హెచ్చుతగ్గులు కనిపిస్తాయి. ఉదాహరణకు, ఋతుపరమైన ప్రభావం డేటాలో హెచ్చుతగ్గులను కలిగించవచ్చు; వాటిని 'ఋతుపరమైన వ్యత్యాసీకరణ' ప్రక్రియ ద్వారా తొలగించవచ్చు.

- 🎓 **[వ్యత్యాసీకరణ](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. గణాంక సందర్భంలో, డేటా వ్యత్యాసీకరణ అంటే స్థిరత్వం లేని డేటాలోని మార్పులేని ధోరణిని తొలగించి, దాన్ని స్థిరంగా మార్చే ప్రక్రియ. “వ్యత్యాసీకరణ కాల శ్రేణి స్థాయిలోని మార్పులను తొలగించి, ధోరణి మరియు ఋతుపరమైన ప్రభావాలను తీసివేస్తుంది; ఫలితంగా కాల శ్రేణి సగటును స్థిరీకరిస్తుంది.” [Shixiong తదితరుల పత్రం](https://arxiv.org/abs/1904.07632)

## కాల శ్రేణుల సందర్భంలో ARIMA

కాల శ్రేణులను నమూనా చేయడంలో, వాటి ఆధారంగా అంచనాలు రూపొందించడంలో ARIMA ఎలా సహాయపడుతుందో బాగా అర్థం చేసుకోవడానికి, దాని భాగాలను విడదీసి చూద్దాం.

- **AR — స్వీయ ప్రతిగమనానికి**. పేరు సూచించినట్లుగానే, స్వీయ ప్రతిగమన మోడళ్లు మీ డేటాలోని మునుపటి విలువలను విశ్లేషించడానికి, వాటి గురించి అంచనాలు వేయడానికి కాలంలో 'వెనక్కి' చూస్తాయి. ఈ మునుపటి విలువలను 'లాగ్‌లు' అంటారు. పెన్సిళ్ల నెలవారీ అమ్మకాలను చూపే డేటా ఒక ఉదాహరణ. ప్రతి నెల మొత్తం అమ్మకాలను డేటాసెట్‌లోని 'పరిణామశీల చరరాశి'గా పరిగణిస్తారు. ఈ మోడల్, “ఆసక్తి ఉన్న పరిణామశీల చరరాశిని దాని స్వంత లాగ్ చేసిన (అంటే, మునుపటి) విలువలపై ప్రతిగమనం చేస్తారు” అనే విధంగా రూపొందుతుంది. [వికీపీడియా](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — సమాకలనం కోసం**. ఇదే విధమైన 'ARMA' మోడళ్లకు భిన్నంగా, ARIMAలోని 'I' దాని *[సమాకలిత](https://wikipedia.org/wiki/Order_of_integration)* అంశాన్ని సూచిస్తుంది. స్థిరత్వం లేని స్థితిని తొలగించేందుకు వ్యత్యాసీకరణ దశలను వర్తింపజేసినప్పుడు డేటా 'సమాకలితమవుతుంది'.

- **MA — చలన సగటు కోసం**. ఈ మోడల్‌లోని [చలన సగటు](https://wikipedia.org/wiki/Moving-average_model) అంశం, లాగ్‌ల ప్రస్తుత మరియు గత విలువలను పరిశీలించి నిర్ణయించే అవుట్‌పుట్ చరరాశిని సూచిస్తుంది.

సారాంశం: కాల శ్రేణి డేటా యొక్క ప్రత్యేక రూపానికి వీలైనంత దగ్గరగా సరిపోయే మోడల్‌ను రూపొందించడానికి ARIMA ఉపయోగపడుతుంది.

## వ్యాయామం — ARIMA మోడల్‌ను రూపొందించండి

ఈ పాఠంలోని [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ఫోల్డర్‌ను తెరిచి, [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) ఫైల్‌ను కనుగొనండి.

1. లోడ్ చేయడానికి నోట్‌బుక్‌ను అమలు చేయండి `statsmodels` లైబ్రరీ; ARIMA మోడళ్లకు ఇది అవసరం.

1. అవసరమైన లైబ్రరీలను లోడ్ చేయండి

1. ఇప్పుడు, డేటాను ప్లాట్ చేయడానికి ఉపయోగపడే మరికొన్ని లైబ్రరీలను లోడ్ చేయండి:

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

1. డేటాను లోడ్ చేయండి `/data/energy.csv` ఫైల్ నుంచి Pandas డేటాఫ్రేమ్‌లోకి తీసుకుని పరిశీలించండి:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. 2012 జనవరి నుంచి 2014 డిసెంబర్ వరకు అందుబాటులో ఉన్న మొత్తం ఇంధన డేటాను ప్లాట్ చేయండి. గత పాఠంలో ఈ డేటాను చూశాం కాబట్టి ఆశ్చర్యపరిచే విషయాలేమీ ఉండకూడదు:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ఇప్పుడు, ఒక మోడల్‌ను రూపొందిద్దాం!

### శిక్షణ మరియు పరీక్ష డేటాసెట్‌లను సృష్టించండి

గంటవారీ రీడింగ్‌లను షఫుల్ చేయకుండా, సమయం ఆధారంగా విభజించండి. ముందుగా పాత రీడింగ్‌లతో శిక్షణ ఇవ్వండి; ఆపై ప్రతి అంచనా వేసినప్పుడు ఇంకా అందుబాటులో లేని తరువాతి రీడింగ్‌లతో అంచనాలను తనిఖీ చేయండి.

1. 2014 నవంబర్ 1 నుంచి డిసెంబర్ 29 వరకు శిక్షణ కోసం ఉపయోగించండి. చివరి 48 గంటలను—డిసెంబర్ 30, 31 తేదీలను—పరీక్ష కోసం ఉంచండి:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. తేడాలను దృశ్యరూపంలో చూపండి:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![శిక్షణ మరియు పరీక్ష డేటా](../../../../translated_images/te/train-test.8928d14e5b91fc94.webp)

### శిక్షణ కోసం డేటాను సిద్ధం చేయండి

ఇప్పుడు, మీ డేటాను ఫిల్టర్ చేసి స్కేల్ చేయడం ద్వారా శిక్షణకు సిద్ధం చేయాలి. అవసరమైన కాలవ్యవధులు, కాలమ్‌లు మాత్రమే ఉండేలా డేటాసెట్‌ను ఫిల్టర్ చేయండి; డేటా 0,1 విరామంలోకి వచ్చేలా స్కేల్ చేయండి.

1. ప్రతి సెట్‌కు పైన పేర్కొన్న కాలవ్యవధులు మాత్రమే, అలాగే అవసరమైన 'load' కాలమ్ మరియు తేదీ మాత్రమే ఉండేలా అసలు డేటాసెట్‌ను ఫిల్టర్ చేయండి:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    డేటా ఆకారాన్ని చూడవచ్చు:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. డేటాను ఈ పరిధిలో ఉండేలా స్కేల్ చేయండి (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. అసలు డేటాను స్కేల్ చేసిన డేటాతో పోల్చి దృశ్యరూపంలో చూపండి:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![అసలు](../../../../translated_images/te/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/te/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. ఇప్పుడు స్కేల్ చేసిన డేటాను సర్దుబాటు చేశారు కాబట్టి, పరీక్ష డేటాను స్కేల్ చేయవచ్చు:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMAను అమలు చేయండి

ARIMAను అమలు చేసే సమయం వచ్చింది! ఇప్పుడు మీరు ఉపయోగించబోయేది `statsmodels` ఇంతకుముందు ఇన్‌స్టాల్ చేసిన లైబ్రరీ.

ఇప్పుడు కొన్ని దశలను అనుసరించాలి

   1. దీనిని పిలిచి మోడల్‌ను నిర్వచించండి `SARIMAX()` మోడల్ పారామీటర్లు: p, d, q మరియు P, D, Qలను అందించండి.
   2. fit ఫంక్షన్‌ను పిలిచి శిక్షణ డేటా కోసం మోడల్‌ను సిద్ధం చేయండి() ఫంక్షన్.
   3. ఈ ఫంక్షన్‌ను పిలిచి అంచనాలు రూపొందించండి `forecast()` దశల సంఖ్యను పేర్కొనండి (దీనిని `horizon`) అంచనా వేయడానికి.

> 🎓 ఈ పారామీటర్లన్నీ దేనికి? ARIMA మోడల్‌లో, కాల శ్రేణిలోని ప్రధాన అంశాలైన ఋతుపరమైన ప్రభావం, ధోరణి, శబ్దాన్ని నమూనా చేయడంలో సహాయపడే 3 పారామీటర్లు ఉంటాయి. అవి:

`p`: మోడల్‌లోని స్వీయ ప్రతిగమన అంశానికి సంబంధించిన పారామీటర్; ఇది *గత* విలువలను కలుపుతుంది.
`d`: మోడల్‌లోని సమాకలిత భాగానికి సంబంధించిన పారామీటర్; ఇది వర్తింపజేయాల్సిన *వ్యత్యాసీకరణ* (🎓 వ్యత్యాసీకరణ గుర్తుందా 👆?) మొత్తాన్ని ప్రభావితం చేస్తుంది.
`q`: మోడల్‌లోని చలన సగటు భాగానికి సంబంధించిన పారామీటర్.

> గమనిక: మీ డేటాలో ఋతుపరమైన అంశం ఉంటే—ఈ డేటాలో ఉన్నట్లుగా—మేము ఋతుపరమైన ARIMA మోడల్‌ను ఉపయోగిస్తాము (SARIMA). ఆ సందర్భంలో, మరో పారామీటర్ సమూహాన్ని ఉపయోగించాలి: `P`, `D`, మరియు `Q` ఇవి `p`, `d`, మరియు `q`లతో సమానమైన సంబంధాలను వివరిస్తాయి, కానీ మోడల్‌లోని ఋతుపరమైన భాగాలకు వర్తిస్తాయి.

1. ముందుగా మీకు కావలసిన అంచనా వ్యవధిని సెట్ చేయండి. 3 గంటలు ప్రయత్నిద్దాం:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMA మోడల్ పారామీటర్లకు ఉత్తమ విలువలను ఎంచుకోవడం కష్టంగా ఉండవచ్చు, ఎందుకంటే ఇది కొంతవరకు వ్యక్తిగత నిర్ణయంపై ఆధారపడి, ఎక్కువ సమయం తీసుకుంటుంది. మీరు `auto_arima()` ఫంక్షన్‌ను [`pyramid` లైబ్రరీ నుంచి ఉపయోగించవచ్చు](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. ప్రస్తుతానికి, మంచి మోడల్‌ను కనుగొనడానికి కొన్ని విలువలను మాన్యువల్‌గా ఎంచుకుని ప్రయత్నించండి.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    ఫలితాల పట్టిక ముద్రించబడుతుంది.

మీరు మీ మొదటి మోడల్‌ను రూపొందించారు! ఇప్పుడు దాన్ని మూల్యాంకనం చేసే మార్గాన్ని కనుగొనాలి.

### మీ మోడల్‌ను మూల్యాంకనం చేయండి

పై సారాంశం శిక్షణ డేటాకు సరిపోల్చిన ఫలితాన్ని వివరిస్తుంది. తరువాతి గంటలను మోడల్ ఎంత బాగా అంచనా వేస్తుందో తెలుసుకోవడానికి, **కాలక్రమంగా ముందుకు సాగే మూల్యాంకనాన్ని**. ఉపయోగించండి. దిగువ లూప్, ఇటీవలి 720 గంటవారీ రీడింగ్‌లకు మోడల్‌ను సరిపోల్చి, వాటిలో ఏ లోడ్‌నూ చూడకముందే తరువాతి మూడు గంటలను అంచనా వేస్తుంది.

ప్రతి అంచనా తర్వాత, కొత్తగా గమనించిన మొదటి లోడ్‌ను మాత్రమే చేర్చి, అత్యంత పాత రీడింగ్‌ను తొలగించండి. తదుపరి అంచనా మూడు గంటల తర్వాత కాకుండా, ఒక గంట తర్వాత మొదలవుతుంది. దీనివల్ల శిక్షణ విండో పరిమాణం మారదు; అయితే ప్రతి దశలో మళ్లీ సరిపోల్చడానికి సమయం పడుతుంది.

1. ముందుగా, ప్రతి HORIZON దశకు ఒక పరీక్ష డేటా పాయింట్‌ను సృష్టించండి.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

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

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. పరీక్ష డేటా పొడవుకు సమానమైన లూప్‌లో, ఈ స్లైడింగ్ విండో విధానాన్ని ఉపయోగించి పరీక్ష డేటాపై అంచనాలు రూపొందించండి:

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

    శిక్షణ జరుగుతున్న తీరును చూడవచ్చు:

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
    |     |            | సమయముద్ర | గంట   | అంచనా | వాస్తవం   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### మోడల్ ఖచ్చితత్వాన్ని తనిఖీ చేయండి

మీ మోడల్ యొక్క సగటు సంపూర్ణ శాతం దోషాన్ని పరీక్షించి ఖచ్చితత్వాన్ని తనిఖీ చేయండి (MAPE) అన్ని అంచనాలకు కలిపి.

> **🧮 గణితం చూపించండి**
>
> ![MAPE](../../../../translated_images/te/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) పై సూత్రం ద్వారా నిర్వచించిన నిష్పత్తిగా అంచనా ఖచ్చితత్వాన్ని చూపించడానికి ఉపయోగిస్తారు. వాస్తవ<sub>t</sub> మరియు అంచనా వేసిన<sub>t</sub> మధ్య తేడాను వాస్తవ<sub>t</sub>తో భాగిస్తారు. “ఈ గణనలోని సంపూర్ణ విలువను అంచనా వేసిన ప్రతి కాల బిందువుకు కలిపి, సరిపోల్చిన బిందువుల సంఖ్య nతో భాగిస్తారు.” [వికీపీడియా](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. సమీకరణాన్ని కోడ్‌లో వ్యక్తీకరించండి:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. ఒక దశకు MAPEను లెక్కించండి:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    ఒక దశ ముందస్తు అంచనా MAPE: 0.5570581332313952 %

1. బహుళ-దశల అంచనా MAPEను ముద్రించండి:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    తక్కువ MAPE మెరుగైనది. ప్రాథమిక పోలిక కోసం, ప్రతి అంచనాలోని మూడు గంటలకూ చివరిగా గమనించిన లోడ్‌నే అంచనాగా ప్రయత్నించండి. అదే పరీక్ష గంటలకు, ఒక్కో అంచనా వ్యవధి చొప్పున, దాని దోషాన్ని మోడల్ దోషంతో పోల్చండి.

1. ఎప్పటిలాగే, ఈ తరహా ఖచ్చితత్వ కొలతను దృశ్యరూపంలో చూడటం సులభం; కాబట్టి దాన్ని ప్లాట్ చేద్దాం:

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

    ![కాల శ్రేణి మోడల్](../../../../translated_images/te/accuracy.2c47fe1bf15f44b3.webp)

అంచనా ఎక్కడ లోడ్‌ను దగ్గరగా అనుసరిస్తోంది, ఎక్కడ గరిష్ఠ విలువను అందుకోవడంలో విఫలమవుతోంది?

---

## 🚀సవాలు

కాల శ్రేణి మోడల్ ఖచ్చితత్వాన్ని పరీక్షించే మార్గాలను పరిశోధించండి. ఈ పాఠంలో MAPE గురించి ప్రస్తావించాం; అయితే మీరు ఉపయోగించగల ఇతర పద్ధతులు ఉన్నాయా? వాటిని పరిశోధించి, వివరణలు జోడించండి. ఉపయోగకరమైన పత్రం [ఇక్కడ](https://otexts.com/fpp2/accuracy.html)

## [పాఠం తర్వాత క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## పునశ్చరణ మరియు స్వీయ అధ్యయనం

ఈ పాఠం ARIMAతో టైమ్ సిరీస్ అంచనా వేయడంలోని ప్రాథమిక అంశాలను మాత్రమే వివరిస్తుంది. దీనిలో లోతుగా పరిశీలించి మీ జ్ఞానాన్ని పెంపొందించుకోవడానికి కొంత సమయం కేటాయించండి [ఈ రిపోజిటరీ](https://microsoft.github.io/forecasting/) ని, అలాగే దానిలోని వివిధ మోడల్ రకాలను పరిశీలించి టైమ్ సిరీస్ మోడళ్లను రూపొందించే ఇతర మార్గాలను తెలుసుకోండి.

## అసైన్‌మెంట్

[కొత్త ARIMA మోడల్](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->