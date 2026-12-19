# 時間序列預測簡介

![以速寫筆記呈現的時間序列概要](../../../../translated_images/zh-MO/ml-timeseries.fb98d25f1013fc0c.webp)

> 速寫筆記由 [Tomomi Imura 繪製](https://www.twitter.com/girlie_mac)

在本課及下一課中，你將初步了解時間序列預測。這是機器學習科學家技能組合中一個有趣且實用、但較少人認識的範疇。時間序列預測有點像「水晶球」：根據價格等變數過往的表現，你可以預測其未來可能的數值。

[![時間序列預測簡介](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 點擊上方圖片，觀看有關時間序列預測的影片

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/41)

這是一個實用而有趣的領域，對商業有實際價值，因為它可直接應用於定價、庫存及供應鏈問題。深度學習技術已開始用於深入分析，以便更準確地預測未來表現；不過，時間序列預測仍是一個很大程度上由傳統機器學習技術提供重要參考的領域。

> 賓夕法尼亞州立大學實用的時間序列課程可在 [此處](https://online.stat.psu.edu/stat510/Lesson01)

## 簡介

假設你管理一組智能泊車咪錶，它們會提供有關使用頻率及每次使用時長的數據。

> 如果你可以根據咪錶過往的表現，按照供求規律預測其未來價值，那會怎樣？

準確預測何時採取行動以達成目標，是一項可透過時間序列預測應對的挑戰。在繁忙時段尋找泊車位的人，不會樂見收費提高；但這會是增加收入、清潔街道的穩妥方法!

讓我們探索一些時間序列演算法，並開始使用筆記本清理和準備一些數據。你將分析的數據取自 GEFCom2014 預測競賽，包含 2012 至 2014 年間共 3 年的每小時電力負載及溫度數值。根據電力負載和溫度的歷史模式，你可以預測電力負載的未來數值。

在本課中，你會繪製歷史負載圖，而不是作出預測。若要預測下一小時的數值，一個簡單的方法是將本小時的負載作為下一小時的預測值。這樣便可得到一個 <strong>基準</strong>: 可用來與模型作比較的簡單預測。

## 一些定義

遇到「時間序列」一詞時，你需要了解它在幾種不同語境中的用法。

🎓 <strong>時間序列</strong>

在數學中，「時間序列是按 (或列出或繪製) 時間順序排列的數據點序列。最常見的情況是，時間序列由按相等時間間隔連續取得的數據點組成。」時間序列的一個例子是 [道瓊斯工業平均指數](https://wikipedia.org/wiki/Time_series)每日收市值。時間序列圖表及統計建模常見於訊號處理、天氣預報、地震預測，以及其他事件會發生並可隨時間繪製數據點的領域。

🎓 <strong>時間序列分析</strong>

時間序列分析是對上述時間序列數據所作的分析。時間序列數據可以有不同形式，包括用來偵測某個中斷事件前後時間序列演變模式的「中斷時間序列」。時間序列所需的分析類型取決於數據的性質。時間序列數據本身可以是數字或字元序列。

進行分析時會採用多種方法，包括頻域與時域、線性與非線性方法等。 [了解更多](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) 有關分析這類數據的各種方法。

🎓 <strong>時間序列預測</strong>

時間序列預測是利用模型，根據過往收集的數據所呈現的模式來預測未來數值。雖然可以使用迴歸模型探索時間序列數據，並在圖表中以時間索引作為 x 變數，但這類數據最好使用專門的模型進行分析。

時間序列數據是一組有序觀測值，與可透過線性迴歸分析的數據不同。最常見的模型是 ARIMA，此縮寫代表「自迴歸整合移動平均」。

[ARIMA 模型](https://online.stat.psu.edu/stat510/Lesson01) 「將序列的當前值與過去值及過去的預測誤差聯繫起來。」這些模型最適合分析時域數據，即按時間排序的數據。

> ARIMA 模型有幾種類型，你可以在 [此處](https://people.duke.edu/~rnau/411arim.htm) 了解，並會在下一課中初步接觸。

在下一課中，你將使用 [單變量時間序列](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm)建立 ARIMA 模型，這種序列只涉及一個會隨時間改變數值的變數。這類數據的一個例子是 [這個資料集](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) 它記錄了莫納羅亞天文台每月的二氧化碳濃度：

|  二氧化碳   | 年月 | 年份  | 月份 |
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

✅ 找出這個資料集內隨時間變化的變數

## 需要考慮的時間序列數據特徵

查看時間序列數據時，你可能會注意到它具有 [某些特徵](https://online.stat.psu.edu/stat510/Lesson01) 你需要將這些特徵納入考量並加以處理，才能更深入了解其模式。如果把時間序列數據視為你想分析的「訊號」，這些特徵便可看作「雜訊」。你通常需要運用一些統計技巧，抵消部分特徵以減少這些「雜訊」。

以下是一些你應該了解的概念，以便處理時間序列：

🎓 <strong>趨勢</strong>

趨勢是指隨時間出現的可測量增長或減少。 [閱讀更多](https://machinelearningmastery.com/time-series-trends-in-python)。在時間序列的語境中，這是指如何使用趨勢，並在有需要時將其從時間序列中移除。

🎓 **[季節性](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

季節性是指週期性波動，例如節日期間的購物潮可能會影響銷售。 [看看](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) 不同類型的圖表如何呈現數據中的季節性。

🎓 <strong>離群值</strong>

離群值與一般數據變異範圍相距甚遠。

🎓 <strong>長期週期</strong>

除了季節性以外，數據亦可能呈現長期週期，例如持續超過一年的經濟衰退。

🎓 <strong>固定變異</strong>

有些數據會隨時間呈現固定波動，例如每日和夜間的能源使用量。

🎓 <strong>突然變化</strong>

數據可能會出現需要進一步分析的突然變化。例如，COVID 疫情導致企業突然停業，從而令數據出現變化。

✅ 這裏有一個 [時間序列圖表示例](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) 顯示數年間每日在遊戲內花費的貨幣。你能在這些數據中找出上述任何特徵嗎？

![遊戲內貨幣消費](../../../../translated_images/zh-MO/currency.e7429812bfc8c608.webp)

## 練習 — 開始使用電力用量數據

讓我們找出過往電力用量的模式，看看能否藉此預測未來用量。

> 本例中的數據取自 GEFCom2014 預測競賽，包含 2012 至 2014 年間共 3 年的每小時電力負載及溫度數值。
>
> Tao Hong、Pierre Pinson、Shu Fan、Hamidreza Zareipour、Alberto Troccoli 及 Rob J. Hyndman，〈Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond〉，《International Journal of Forecasting》，第 32 卷第 3 期，第 896–913 頁，2016 年 7 至 9 月。

1. 在本課的 `working` 資料夾中，開啟 _notebook.ipynb_ 檔案。先加入有助於載入和視覺化數據的程式庫

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    請注意，你使用的是隨附的 `common` 資料夾中的檔案；這些檔案會設定環境並負責下載數據。

2. 接下來，檢視數據，將其作為資料框並呼叫 `load_data()` 和 `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    你會看到兩欄，分別代表日期和負載：

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. 現在，呼叫以下內容繪製數據 `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![能源圖表](../../../../translated_images/zh-MO/energy-plot.5fdac3f397a910bc.webp)

4. 現在，將 2014 年 7 月的第一週作為輸入，繪製該週數據；請提供 `energy` 中的 `[from date]: [to date]` 模式：

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![七月圖表](../../../../translated_images/zh-MO/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

在下一課中，你將建立 ARIMA 模型來作出一些預測。

---

## 🚀挑戰

列出你能想到的所有能從時間序列預測中受惠的行業和研究領域。你能否想到這些技術在藝術、計量經濟學、生態學、零售、工業或金融方面的應用？還有哪些領域？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## 複習與自學

雖然本課不會介紹，但有時會使用神經網絡改進傳統的時間序列預測方法。請在以下文章中閱讀更多相關內容 [此文章](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## 作業

[繪製更多時間序列圖](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->