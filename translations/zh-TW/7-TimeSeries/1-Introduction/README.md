# 時間序列預測簡介

![手繪筆記中的時間序列摘要](../../../../translated_images/zh-TW/ml-timeseries.fb98d25f1013fc0c.webp)

> 手繪筆記作者： [Tomomi Imura](https://www.twitter.com/girlie_mac)

在這堂課和下一堂課中，你將稍微認識時間序列預測。這是機器學習科學家技能組合中一項有趣且實用、但不如其他主題廣為人知的領域。時間序列預測有點像「水晶球」：根據價格等變數過去的表現，你可以預測它未來可能的值。

[![時間序列預測簡介](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 點選上方圖片，觀看時間序列預測相關影片

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/41)

這是一個實用又有趣的領域，對企業具有實際價值，因為它能直接應用於定價、庫存和供應鏈等問題。雖然深度學習技術已開始用於獲得更多洞見，進而更準確地預測未來表現，但時間序列預測仍是一個深受傳統機器學習技術影響的領域。

> 賓州州立大學實用的時間序列課程可在 [這裡](https://online.stat.psu.edu/stat510/Lesson01)

## 簡介

假設你維護一組智慧停車計時器，這些計時器會提供一段時間內的使用頻率和使用時長資料。

> 如果你能根據計時器過去的表現，按照供需法則預測它未來的價值，會怎麼樣？

準確預測何時採取行動才能達成目標，是時間序列預測可以處理的一項挑戰。在人們正忙著找停車位時，向他們收取較高費用並不討喜，但這是透過清掃街道來創造收入的可靠方法!

讓我們來探索幾種時間序列演算法，並開始使用筆記本清理和準備一些資料。你將分析的資料取自 GEFCom2014 預測競賽，內容包含 2012 至 2014 年間共 3 年的每小時電力負載和溫度數值。根據電力負載和溫度的歷史模式，你可以預測未來的電力負載值。

在這堂課中，你將繪製歷史負載圖，而不是進行預測。若要簡單地預測下一小時的負載，你可以將這一小時的負載當作下一小時的預測值。這會給你一個 <strong>基準</strong>: 也就是可用來與模型比較的簡單預測。

## 一些定義

遇到「時間序列」一詞時，你需要了解它在幾種不同情境中的用法。

🎓 <strong>時間序列</strong>

在數學中，「時間序列是一系列依照索引排列的資料點 (或列出或繪製) 並按時間順序排列。最常見的情況是，時間序列是在連續且間隔相等的時間點所取得的一連串資料。」時間序列的一個例子是 [道瓊工業平均指數](https://wikipedia.org/wiki/Time_series)每日收盤值。時間序列圖和統計模型常見於訊號處理、天氣預報、地震預測，以及其他事件會發生且資料點可依時間繪製的領域。

🎓 <strong>時間序列分析</strong>

時間序列分析是對上述時間序列資料進行分析。時間序列資料有多種形式，包括「中斷時間序列」，用來偵測時間序列在發生中斷事件前後的演變模式。時間序列所需的分析類型取決於資料的性質。時間序列資料本身可以是數字或字元序列。

要進行的分析會採用各種方法，包括頻域和時域、線性和非線性等方法。 [進一步了解](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) 分析這類資料的各種方法。

🎓 <strong>時間序列預測</strong>

時間序列預測是利用模型，根據過去收集的資料所呈現的模式來預測未來的值。雖然可以使用迴歸模型探索時間序列資料，並在圖表中將時間索引作為 x 變數，但這類資料最好使用特定類型的模型進行分析。

時間序列資料是依序排列的觀測值清單，不同於可用線性迴歸分析的資料。最常見的模型是 ARIMA，這個縮寫代表「自迴歸整合移動平均」。

[ARIMA 模型](https://online.stat.psu.edu/stat510/Lesson01) 「將序列目前的值與過去的值及過去的預測誤差連結起來。」它們最適合用來分析時域資料，也就是依時間順序排列的資料。

> ARIMA 模型有好幾種類型，你可以在 [這裡](https://people.duke.edu/~rnau/411arim.htm) 進一步了解，下一堂課也會介紹其中一些。

在下一堂課中，你將使用 [單變量時間序列](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm)建立 ARIMA 模型，這類時間序列只關注一個會隨時間改變數值的變數。這類資料的一個例子是 [這份資料集](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) 記錄了茂納洛亞觀測站每月的 C02 濃度：

|  CO2   | 年月 | 年份  | 月份 |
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

✅ 找出這份資料集中隨時間變化的變數

## 需要留意的時間序列資料特性

檢視時間序列資料時，你可能會注意到它具有 [某些特性](https://online.stat.psu.edu/stat510/Lesson01) 你需要將這些特性納入考量並加以處理，才能更了解資料中的模式。如果你將時間序列資料視為想要分析的「訊號」，那麼這些特性就可以看作「雜訊」。你通常需要運用一些統計技巧抵銷這些特性，以減少這種「雜訊」。

以下是處理時間序列時應該了解的一些概念：

🎓 <strong>趨勢</strong>

趨勢是指隨時間可測量的上升或下降。 [進一步閱讀](https://machinelearningmastery.com/time-series-trends-in-python)在時間序列的情境中，這關乎如何使用趨勢，以及必要時如何從時間序列中移除趨勢。

🎓 **[季節性](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

季節性是指週期性波動，例如可能影響銷售的假期購物潮。 [看看](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) 不同類型的圖表如何呈現資料中的季節性。

🎓 <strong>離群值</strong>

離群值與一般資料變異範圍相距甚遠。

🎓 <strong>長期週期</strong>

資料可能會呈現長期週期，且不受季節性影響，例如持續超過一年的經濟衰退。

🎓 <strong>變異數固定</strong>

有些資料會隨時間呈現固定的波動，例如日夜間的能源使用量。

🎓 <strong>急遽變化</strong>

資料可能會出現需要進一步分析的急遽變化。例如，COVID 疫情導致企業突然停業，進而造成資料變化。

✅ 這裡有一張 [時間序列圖範例](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) 顯示數年來每天花費的遊戲內貨幣。你能在這份資料中找出上述任何特性嗎？

![遊戲內貨幣花費](../../../../translated_images/zh-TW/currency.e7429812bfc8c608.webp)

## 練習－開始使用電力用量資料

讓我們找出過去電力用量中的模式，看看能否協助預測未來的用量。

> 此範例中的資料取自 GEFCom2014 預測競賽，內容包含 2012 至 2014 年間共 3 年的每小時電力負載和溫度數值。
>
> Tao Hong、Pierre Pinson、Shu Fan、Hamidreza Zareipour、Alberto Troccoli 和 Rob J. Hyndman，〈Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond〉，《International Journal of Forecasting》，第 32 卷第 3 期，896–913 頁，2016 年 7 月至 9 月。

1. 在本課程的 `working` 資料夾中，開啟 _notebook.ipynb_ 檔案。首先加入協助載入和視覺化資料的程式庫

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    請注意，你使用的是隨附 `common` 資料夾中的檔案，這些檔案會設定環境並處理資料下載。

2. 接著，將資料作為資料框檢視，並呼叫 `load_data()` 和 `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    你可以看到兩個欄位，分別代表日期和負載：

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. 接著，呼叫 `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![繪製能源圖](../../../../translated_images/zh-TW/energy-plot.5fdac3f397a910bc.webp)

4. 接著，將 2014 年 7 月的第一週資料作為輸入提供給 `energy` 中的 `[from date]: [to date]` 模式：

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![七月](../../../../translated_images/zh-TW/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

下一堂課中，你將建立 ARIMA 模型來進行預測。

---

## 🚀挑戰

列出你能想到的所有可能受益於時間序列預測的產業和研究領域。你能想到這些技術在藝術領域的應用嗎？計量經濟學呢？生態學？零售業？工業？金融業？還有哪些領域？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## 複習與自學

雖然這裡不會介紹，但有時會使用神經網路來強化傳統的時間序列預測方法。你可以在 [這篇文章中](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## 作業

[視覺化更多時間序列](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->