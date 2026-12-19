# Introduction to time series forecasting

![Summary of time series for one sketchnote](../../../../translated_images/pcm/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote na work by [Tomomi Imura](https://www.twitter.com/girlie_mac)

For dis lesson and di next one, you go learn small about time series forecasting, one interesting and useful part of wetin ML scientist sabi, wey no too popular like some other topics. Time series forecasting be like 'crystal ball': based on how one variable don perform before, like price, you fit predict wetin e fit be for future.

[![Introduction to time series forecasting](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Click di image wey dey top to watch video about time series forecasting

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Na useful and interesting field wey get real value for business, because e dey directly apply to pricing, inventory, and supply chain problems. Even though dem don start to use deep learning techniques to get more insight and make better predictions about future performance, classic ML techniques still dey guide time series forecasting well well.

> You fit find Penn State useful time series curriculum [here](https://online.stat.psu.edu/stat510/Lesson01)

## Introduction

Imagine say you dey manage smart parking meters wey dey give data about how often people use dem and how long dem use dem for some time.

> Wetin if you fit predict, based on how di meter don perform before, wetin e go worth for future according to supply and demand laws?

To predict correctly when you suppose take action so you fit reach your goal na challenge wey time series forecasting fit help solve. People no go happy if dem charge dem more during busy time when dem dey find parking space, but e go sure say you go make money to clean di streets!

Make we explore some types of time series algorithms and start notebook to clean and prepare some data. Di data wey you go analyze come from di GEFCom2014 forecasting competition. E get 3 years of hourly electricity load and temperature values between 2012 and 2014. If you use di historical patterns for electricity load and temperature, you fit predict future electricity load values.

For dis lesson, you go plot historical load instead of making forecast. To forecast one hour ahead, you fit use di load for dis hour as your prediction for di next hour. Dis go give you one **baseline**: simple forecast wey you fit compare model with.

## Some definitions

When you see di term 'time series', you need understand how dem dey use am for different situations.

🎓 **Time series**

For mathematics, “time series na series of data points wey dem index (or list or draw graph) according to time. Most times, time series na sequence of values wey dem collect at equal intervals as time dey pass.” One example of time series na di daily closing value of di [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). People often use time series plots and statistical modeling for signal processing, weather forecasting, earthquake prediction, and other fields wey events dey happen and data points fit show for graph over time.

🎓 **Time series analysis**

Time series analysis na di analysis of di time series data wey we don mention above. Time series data fit get different forms, including 'interrupted time series', wey dey detect patterns for how time series dey change before and after one event wey interrupt am. Di kind analysis wey time series need depend on di nature of di data. Time series data fit be series of numbers or characters.

Di analysis wey dem go do dey use different methods, including frequency-domain and time-domain, linear and nonlinear, and more. [Learn more](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) about di plenty ways to analyze dis kind data.

🎓 **Time series forecasting**

Time series forecasting na when dem use model to predict future values based on patterns wey show for data dem collect before. Even though you fit use regression models to explore time series data, with time indexes as x variables for graph, special kinds of models dey better for analyzing dis kind data.

Time series data na list of observations wey dem arrange in order, unlike data wey dem fit analyze with linear regression. Di one wey people dey use pass na ARIMA, short name for "Autoregressive Integrated Moving Average".

[ARIMA models](https://online.stat.psu.edu/stat510/Lesson01) “dey link di current value of one series to past values and past prediction errors.” Dem suit pass for analyzing time-domain data, where dem arrange data according to time.

> Different kinds of ARIMA models dey, you fit learn about dem [here](https://people.duke.edu/~rnau/411arim.htm) and you go touch on dem for di next lesson.

For di next lesson, you go build ARIMA model using [Univariate Time Series](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), wey focus on one variable wey dey change over time. One example of dis kind data na [dis dataset](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) wey dey record di monthly CO2 concentration for Mauna Loa Observatory:

|  CO2   | YearMonth | Year  | Month |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Identify di variable wey dey change over time for dis dataset

## Things to consider about Time Series data

When you dey look at time series data, you fit notice say e get [some characteristics](https://online.stat.psu.edu/stat510/Lesson01) wey you need consider and handle so you fit understand di patterns better. If you see time series data as something wey fit provide one 'signal' wey you wan analyze, you fit think of dese characteristics as 'noise'. Most times, you go need reduce dis 'noise' by balancing out some of dese characteristics with statistical techniques.

Na some ideas wey you suppose sabi to work with time series:

🎓 **Trends**

Trends na increases and decreases over time wey dem fit measure. [Read more](https://machinelearningmastery.com/time-series-trends-in-python). For time series, e dey talk about how to use trends and, if e necessary, remove dem from your time series.

🎓 **[Seasonality](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Seasonality na changes wey dey happen again and again, like rush during holidays wey fit affect sales, for example. [Take a look](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) how different kinds of plots dey show seasonality for data.

🎓 **Outliers**

Outliers dey far from di normal changes wey dey happen for data.

🎓 **Long-run cycle**

Even without seasonality, data fit show long-run cycle, like economic downturn wey last pass one year.

🎓 **Constant variance**

As time dey pass, some data dey show constant changes, like how people dey use energy for day and night.

🎓 **Abrupt changes**

Data fit show sudden change wey fit need more analysis. For example, di sudden closure of businesses because of COVID cause changes for data.

✅ Na here you go see one [sample time series plot](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) wey show how much in-game currency people spend every day over some years. You fit identify any of di characteristics wey we list above for dis data?

![In-game currency spend](../../../../translated_images/pcm/currency.e7429812bfc8c608.webp)

## Exercise - getting started with power usage data

Make we look for patterns for past power usage wey fit help us predict future usage.

> Di data for dis example come from di GEFCom2014 forecasting competition. E get 3 years of hourly electricity load and temperature values between 2012 and 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli and Rob J. Hyndman, "Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond", International Journal of Forecasting, vol.32, no.3, pp 896-913, July-September, 2016.

1. Inside di `working` folder for dis lesson, open di _notebook.ipynb_ file. First, add libraries wey go help you load and visualize data

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Note, you dey use di files from di `common` folder wey set up your environment and handle downloading di data.

2. Next, check di data as dataframe by calling `load_data()` and `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    You fit see say two columns dey, one for date and one for load:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Now, plot di data by calling `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![energy plot](../../../../translated_images/pcm/energy-plot.5fdac3f397a910bc.webp)

4. Now, plot di first week for July 2014 by giving am as input to di `energy` inside `[from date]: [to date]` pattern:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![july](../../../../translated_images/pcm/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

For di next lesson, you go create ARIMA model to make some forecasts.

---

## 🚀Challenge

Make list of all di industries and areas of study wey you fit think of wey time series forecasting go help. You fit think of one way to use dese techniques for arts? For Econometrics? Ecology? Retail? Industry? Finance? Where else?

## [Quiz after lesson](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Review & Self Study

Even though we no go cover dem here, sometimes people dey use neural networks to improve classic methods for time series forecasting. Read more about dem [for dis article](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Assignment

[Visualize some more time series](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->