# 時間序列預測簡介

![以速寫筆記呈現的時間序列摘要](../../../../translated_images/zh-HK/ml-timeseries.fb98d25f1013fc0c.webp)

> 速寫筆記由 [Tomomi Imura 繪製](https://www.twitter.com/girlie_mac)

在本課程及下一課中，你會初步認識時間序列預測。這是機器學習科學家知識範疇中一個有趣而實用、但較少人認識的部分。時間序列預測有點像「水晶球」：根據價格等變數過往的表現，你可以預測它未來可能的數值。

[![時間序列預測簡介](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 按一下上方圖片，觀看有關時間序列預測的影片

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/41)

這是一個實用而有趣的領域，對商業有實際價值，因為它可直接應用於定價、庫存及供應鏈問題。雖然深度學習技術已開始用於獲取更多洞見，以便更準確地預測未來表現，但時間序列預測仍然是一個深受傳統機器學習技術影響的領域。

> 賓夕法尼亞州立大學實用的時間序列課程可在 [此處](https://online.stat.psu.edu/stat510/Lesson01)

## 簡介

假設你負責管理一組智能泊車咪錶，它們會提供一段時間內的使用頻率和使用時長數據。

> 如果你能根據咪錶過往的表現，按照供求定律預測它未來的價值，那會怎樣？

準確預測何時採取行動以達成目標，是一項可透過時間序列預測處理的挑戰。在繁忙時段找泊車位的人，若被收取更高費用，想必不會高興；但這會是增加收入、用於清潔街道的穩妥方法!

讓我們探索一些時間序列演算法類型，並開始使用筆記簿清理和準備數據。你將分析的數據取自 GEFCom2014 預測競賽。當中包含 2012 至 2014 年間共 3 年的每小時電力負荷和溫度數值。根據電力負荷和溫度的歷史模式，你可以預測電力負荷的未來數值。

在本課程中，你會繪製歷史負荷圖，而不是進行預測。若要簡單地預測一小時後的數值，你可以用這一小時的負荷作為下一小時的預測值。這就是一個 <strong>基準</strong>: 可用來與模型作比較的簡單預測。

## 一些定義

遇到「時間序列」一詞時，你需要了解它在幾種不同語境中的用法。

🎓 <strong>時間序列</strong>

在數學中，「時間序列是按索引排列的數據點序列， (或按時間排列或繪製) 。最常見的情況是，時間序列是按時間順序，以相等時間間隔連續取得的數據序列。」時間序列的一個例子是 [道瓊斯工業平均指數](https://wikipedia.org/wiki/Time_series)的每日收市值。時間序列圖和統計建模常見於訊號處理、天氣預報、地震預測，以及其他事件會發生、數據點可隨時間繪製的領域。

🎓 <strong>時間序列分析</strong>

時間序列分析是對上述時間序列數據進行分析。時間序列數據可以有不同形式，包括「中斷時間序列」，用來偵測時間序列在受到事件干擾前後的演變模式。時間序列所需的分析類型取決於數據的性質。時間序列數據本身可以是數字或字元序列。

分析會採用多種方法，包括頻域和時域、線性和非線性等。 [了解更多](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) 有關分析這類數據的多種方法。

🎓 <strong>時間序列預測</strong>

時間序列預測是利用模型，根據過往收集數據所呈現的模式來預測未來數值。雖然可以使用迴歸模型探索時間序列數據，並在圖表上以時間索引作為 x 變數，但這類數據最好使用特定類型的模型進行分析。

時間序列數據是按順序排列的觀測值清單，不同於可透過線性迴歸分析的數據。最常見的模型是 ARIMA，這個縮寫代表「自迴歸整合移動平均」。

[ARIMA 模型](https://online.stat.psu.edu/stat510/Lesson01) 「將序列的目前數值與過往數值及過往預測誤差聯繫起來。」這類模型最適合分析時域數據，即按時間順序排列的數據。

> ARIMA 模型有幾種類型，你可以在 [此處](https://people.duke.edu/~rnau/411arim.htm) 進一步了解，並會在下一課接觸這些模型。

在下一課，你會使用 [單變量時間序列](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm)建立 ARIMA 模型，這種序列只包含一個會隨時間改變數值的變數。這類數據的一個例子是 [這個數據集](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) ，當中記錄了 Mauna Loa 天文台的每月 CO2 濃度：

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

✅ 找出這個數據集中隨時間改變的變數

## 需要留意的時間序列數據特徵

查看時間序列數據時，你可能會留意到它具有 [某些特徵](https://online.stat.psu.edu/stat510/Lesson01) ，需要將這些特徵納入考量並加以處理，才能更好地了解其模式。如果你把時間序列數據視為可能包含你想分析的「訊號」，這些特徵便可視為「雜訊」。你通常需要運用一些統計技巧抵消這些特徵，以減少這種「雜訊」。

以下是一些你應該認識的概念，讓你能夠處理時間序列：

🎓 <strong>趨勢</strong>

趨勢是指隨時間出現的可量度增減。 [了解更多](https://machinelearningmastery.com/time-series-trends-in-python)。在時間序列的語境中，這是指如何運用趨勢，以及在有需要時如何從時間序列中移除趨勢。

🎓 **[季節性](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

季節性是指週期性波動，例如節日期間的繁忙時段可能會影響銷售。 [看看](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) 不同類型的圖表如何呈現數據中的季節性。

🎓 <strong>離群值</strong>

離群值與一般數據變異範圍相距甚遠。

🎓 <strong>長期週期</strong>

數據可能會呈現長期週期，與季節性無關，例如持續超過一年的經濟衰退。

🎓 <strong>恆定變異</strong>

有些數據會隨時間呈現恆定波動，例如每天日間和夜間的能源使用量。

🎓 <strong>突變</strong>

數據可能會出現需要進一步分析的突變。例如，COVID 導致商戶突然停業，因而令數據出現變化。

✅ 以下是一幅 [時間序列圖範例](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) ，顯示數年來每日在遊戲內花費的貨幣。你能在這些數據中找出上述任何特徵嗎？

![遊戲內貨幣消費](../../../../translated_images/zh-HK/currency.e7429812bfc8c608.webp)

## 練習——開始使用電力用量數據

讓我們尋找過往電力用量中的模式，看看能否藉此預測未來用量。

> 本例中的數據取自 GEFCom2014 預測競賽。當中包含 2012 至 2014 年間共 3 年的每小時電力負荷和溫度數值。
>
> Tao Hong、Pierre Pinson、Shu Fan、Hamidreza Zareipour、Alberto Troccoli 及 Rob J. Hyndman，〈能源概率預測：全球能源預測競賽 2014 及其後續發展〉，《國際預測期刊》，第 32 卷第 3 期，第 896–913 頁，2016 年 7 至 9 月。

1. 在本課程的 `working` 資料夾中，開啟 _notebook.ipynb_ 檔案。首先加入有助你載入和視覺化數據的程式庫

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    請注意，你正在使用隨附的 `common` 資料夾中的檔案，這些檔案會設定你的環境並處理數據下載。

2. 接着，呼叫以下項目，以資料框形式檢視數據： `load_data()` 和 `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    你可以看到有兩欄分別代表日期和負荷：

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. 現在，呼叫以下項目繪製數據： `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![能源圖表](../../../../translated_images/zh-HK/energy-plot.5fdac3f397a910bc.webp)

4. 現在，將 2014 年 7 月的第一週作為輸入，繪製該週的數據： `energy` 在 `[from date]: [to date]` 模式中：

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![七月](../../../../translated_images/zh-HK/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

在下一課中，你會建立 ARIMA 模型來進行預測。

---

## 🚀挑戰

列出你能想到所有會受惠於時間序列預測的行業和研究領域。你能想到這些技術在藝術、計量經濟學、生態學、零售、工業或金融方面的應用嗎？還有其他領域嗎？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## 複習及自學

雖然我們不會在此講解，但有時會使用神經網絡來改良傳統的時間序列預測方法。你可以在以下文章中 [閱讀更多](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## 作業

[視覺化更多時間序列](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->