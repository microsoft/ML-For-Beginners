# Forecastin time series wit ARIMA

For di lesson wey pass, you don learn small about forecastin time series, and load one dataset wey show how electrical load dey change over some time.

[![Introduction to ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Click di image wey dey on top make you watch video: Small introduction to ARIMA models. Dem do di example for R, but di ideas fit everywhere.

## [Quiz before di lecture](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Introduction

For dis lesson, you go learn one particular way to build models wit [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA models dey especially good for fitting data wey show [non-stationarity](https://wikipedia.org/wiki/Stationary_process).

## General ideas

To fit work wit ARIMA, you need know some ideas:

- 🎓 **Stationarity**. For statistics, stationarity mean say di way data dey spread no dey change wen you shift am for time. So, non-stationary data dey show changes because of trends wey you must transform before you fit analyze am. Seasonality, for example, fit make data change, and you fit remove am through one process wey dem dey call 'seasonal-differencing'.

- 🎓 **[Differencing](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. For statistics, differencing data mean di process of changing non-stationary data make e stationary by removing trend wey no stay constant. “Differencing dey remove di changes for di level of one time series, remove trend and seasonality, and so make di mean of di time series stable.” [Paper wey Shixiong and others write](https://arxiv.org/abs/1904.07632)

## ARIMA for time series

Make we break down di parts of ARIMA so we fit understand better how e dey help us model time series and make predictions from am.

- **AR - for AutoRegressive**. As di name show, autoregressive models dey look 'back' for time to analyze old values for your data and make guesses about dem. Dem dey call dis old values 'lags'. For example, data fit show monthly sales of pencils. Dem go count each month's total sales as one 'evolving variable' for di dataset. Dem build dis model as “di evolving variable wey dem dey interested in, dem dey regress against its own lagged (wey mean, previous) values.” [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - for Integrated**. Different from similar 'ARMA' models, di 'I' for ARIMA mean di model's *[integrated](https://wikipedia.org/wiki/Order_of_integration)* part. Data don become 'integrated' wen dem apply differencing steps to remove non-stationarity.

- **MA - for Moving Average**. Di [moving-average](https://wikipedia.org/wiki/Moving-average_model) part of dis model mean di output variable wey dem decide by looking at current and past lag values.

In short: dem dey use ARIMA make model fit di special type of time-series data as close as possible.

## Exercise - build one ARIMA model

Open di [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) folder for dis lesson and find di [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) file.

1. Run di notebook to load di `statsmodels` Python library; you go need am for ARIMA models.

1. Load di libraries wey you need

1. Now load some more libraries wey go help you plot data:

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

1. Load di data from di `/data/energy.csv` file enter one Pandas dataframe, then check am:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Plot all di energy data wey dey available from January 2012 go reach December 2014. No surprise suppose show, because we don see dis data for di last lesson:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Now, make we build one model!

### Create training and testing datasets

Divide di hourly readings according to time, no shuffle dem. Start with di earlier readings for training, then check forecasts against later readings wey never dey available wen dem make each forecast.

1. Use November 1 reach December 29, 2014 for training. Keep di last 48 hours, December 30 and 31, for testing:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Show di differences for picture:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![training and testing data](../../../../translated_images/pcm/train-test.8928d14e5b91fc94.webp)

### Prepare di data for training

Now, you need prepare di data for training by filtering and scaling am. Filter your dataset make e only include di time periods and columns wey you need, and scale am make di data fall between 0 and 1.

1. Filter di original dataset make e only include di time periods wey we mention for each set, and only di column wey we need, 'load', plus di date:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    You fit see di shape of di data:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Scale di data make e dey between (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Show di original data and di scaled data for picture:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![original](../../../../translated_images/pcm/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/pcm/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Now wey you don adjust di scaled data, you fit scale di test data:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Use ARIMA

Na time to use ARIMA! You go now use di `statsmodels` library wey you install earlier.

Now you need follow some steps

   1. Define di model by calling `SARIMAX()` and pass di model parameters inside: p, d, and q parameters, plus P, D, and Q parameters.
   2. Prepare di model for di training data by calling di fit() function.
   3. Make predictions by calling di `forecast()` function and set how many steps (di `horizon`) to forecast.

> 🎓 Wetin all dis parameters dey do? For ARIMA model, dem dey use 3 parameters to help model di main parts of time series: seasonality, trend, and noise. Di parameters na:

`p`: di parameter wey connect to di auto-regressive part of di model, wey include *past* values.
`d`: di parameter wey connect to di integrated part of di model, wey affect how much *differencing* (🎓 remember differencing 👆?) to apply to one time series.
`q`: di parameter wey connect to di moving-average part of di model.

> Note: If your data get seasonal pattern - and dis one get am - we dey use seasonal ARIMA model (SARIMA). For dat case, you need use another set of parameters: `P`, `D`, and `Q` wey get di same connections as `p`, `d`, and `q`, but dem connect to di seasonal parts of di model.

1. Start by setting di horizon value wey you prefer. Make we try 3 hours:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    To choose di best values for ARIMA model parameters fit hard because e depend small on personal judgment, and e dey take time. You fit consider using one `auto_arima()` function from di [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. For now, try some manual choices make you find one good model.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    One table of results go show.

You don build your first model! Now we need find one way to check am.

### Check your model

Di summary wey dey above describe how di model fit di training data. To see how well di model forecast later hours, use **walk-forward evaluation**. Di loop down here go fit one model to di latest 720 hourly readings, then forecast di next three hours before e see any of dia loads.

After each forecast, add only di first load wey just become available, then remove di oldest reading. Di next forecast go start one hour later, no be three hours later. Dis one keep di training window di same size, but e go take time to fit di model again at every step.

1. First, create one test data point for each HORIZON step.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | load | load+1 | load+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Use dis sliding-window method inside one loop wey get di same length as di test data, make predictions on your test data:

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

    You fit watch as di training dey happen:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Compare di predictions wit di real load:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Output
    |     |            | timestamp | h   | prediction | actual   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Check how accurate di model be

Check how accurate your model be by testing its mean absolute percentage error (MAPE) for all di predictions.

> **🧮 Show me di maths**
>
> ![MAPE](../../../../translated_images/pcm/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) dey show prediction accuracy as one ratio wey di formula above define. Di difference between di real<sub>t</sub> and predicted<sub>t</sub> dem divide by di real<sub>t</sub>. “Dem dey add di absolute value for dis calculation for every time point wey dem forecast, then divide am by di number of fitted points n.” [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Write di equation as code:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Calculate MAPE for one step:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE for one-step forecast:  0.5570581332313952 %

1. Print MAPE for di forecast wey get many steps:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Lower MAPE dey better. As one baseline, try predict di last load wey you observe for all three hours of each forecast. Compare its error wit di model error for di same test hours, one forecast horizon at a time.

1. But as always, e dey easier to see dis kind accuracy measurement for picture, so make we plot am:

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

    ![one time series model](../../../../translated_images/pcm/accuracy.2c47fe1bf15f44b3.webp)

For which places di forecast dey follow di load closely, and for which places e miss one peak?

---

## 🚀Challenge

Find out di different ways to test how accurate one Time Series Model be. We talk about MAPE for dis lesson, but na any other methods you fit use? Research dem and add notes. You fit find one useful document [here](https://otexts.com/fpp2/accuracy.html)

## [Quiz after di lecture](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Review and study by yourself

Dis lesson touch only di basics of Time Series Forecasting wit ARIMA. Take small time make you sabi am well by checking [dis repository](https://microsoft.github.io/forecasting/) and im different model types to learn other ways to build Time Series models.

## Task

[One new ARIMA model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->