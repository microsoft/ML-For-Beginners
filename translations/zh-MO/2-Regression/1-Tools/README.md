# 使用 Python 和 Scikit-learn 開始建立迴歸模型

![迴歸概念圖摘要](../../../../translated_images/zh-MO/ml-regression.4e4f70e3b3ed446e.webp)

> 概念圖由 [Tomomi Imura 繪製](https://www.twitter.com/girlie_mac)

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [本課程亦提供 R 版本!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## 簡介

在這四節課中，你將會了解如何建立迴歸模型。我們稍後會討論這些模型的用途。不過，在開始之前，請先確保已備妥所需工具!

在本課程中，你將學會如何：

- 設定電腦，以便在本機執行機器學習工作。
- 使用 Jupyter Notebook。
- 使用 Scikit-learn，包括安裝。
- 透過實作練習探索線性迴歸。

## 安裝和設定

[![機器學習初學者－設定工具，準備建立機器學習模型](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 按一下上方圖片，觀看短片了解如何設定電腦以進行機器學習。

1. **安裝 Python**. 請確保 [Python](https://www.python.org/downloads/) 已安裝在你的電腦上。你會在許多資料科學和機器學習工作中使用 Python。大部分電腦系統已預先安裝 Python。如需安裝指引，請參閱 [Visual Studio Code 的 Python 教學課程](https://code.visualstudio.com/docs/python/python-tutorial).

   不過，某些 Python 用法需要使用特定版本的軟件，其他用法則需要不同版本。因此，最好在 [虛擬環境](https://docs.python.org/3/library/venv.html).

2. **安裝 Visual Studio Code**. 請確保已在電腦上安裝 Visual Studio Code。請按照以下指示 [安裝 Visual Studio Code](https://code.visualstudio.com/) 以完成基本安裝。本課程會在 Visual Studio Code 中使用 Python，因此你可能也想了解如何 [在 Visual Studio Code 中使用 Python](https://code.visualstudio.com/docs/python/python-tutorial).

   > 透過這一系列的 [學習模組](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![在 Visual Studio Code 中設定 Python](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 按一下上方圖片，觀看如何在 VS Code 中使用 Python 的影片。

3. **安裝 Scikit-learn**, 請按照 [這些指示](https://scikit-learn.org/stable/install.html)操作。由於你需要確保使用 Python 3，因此建議使用虛擬環境。請注意，如果你在 M1 Mac 上安裝此程式庫，請參閱上方連結頁面中的特別指示。

1. **安裝 Jupyter Notebook**. 你需要 [安裝 Jupyter 套件](https://pypi.org/project/jupyter/).

## 你的機器學習編寫環境

你將會使用 <strong>筆記本</strong> 來編寫 Python 程式碼和建立機器學習模型。這類檔案是資料科學家常用的工具，可透過其後綴或副檔名辨認 `.ipynb`.

筆記本是一種互動式環境，讓開發人員除了編寫程式碼，還可以在程式碼周圍加入備註和文件，對實驗或研究類專案非常有幫助。

[![機器學習初學者－設定 Jupyter Notebook，開始建立迴歸模型](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 按一下上方圖片，觀看短片了解如何完成此練習。

### 練習－使用筆記本

在此資料夾中，你會找到檔案 _notebook.ipynb_.

1. 在 Visual Studio Code 中 _開啟 notebook.ipynb_ 。

   Jupyter 伺服器將會啟動，並使用 Python 3 或更新版本。筆記本中有些區域可以 `run`，即程式碼區塊。選取看起來像播放按鈕的圖示，即可執行程式碼區塊。

1. 選取 `md` 圖示並加入一些 Markdown，然後輸入以下文字 **# 歡迎使用你的筆記本**.

   接下來，加入一些 Python 程式碼。

1. 輸入 **print('hello notebook')** 到程式碼區塊中。
1. 選取箭頭以執行程式碼。

   你應該會看到輸出的陳述式：

    ```output
    hello notebook
    ```

![開啟了筆記本的 VS Code](../../../../translated_images/zh-MO/notebook.4a3ee31f396b8832.webp)

你可以在程式碼之間加入註解，為筆記本撰寫自我說明。

✅ 想一想，網頁開發人員的工作環境與資料科學家的工作環境有甚麼不同。

## 開始使用 Scikit-learn

現在已在本機環境設定好 Python，也熟悉了 Jupyter Notebook，接下來讓我們同樣熟悉 Scikit-learn (讀作 `sci` 如同 `science`)。Scikit-learn 提供了 [豐富的 API](https://scikit-learn.org/stable/modules/classes.html#api-ref) 協助你執行機器學習工作。

根據其 [網站](https://scikit-learn.org/stable/getting_started.html)所述：「Scikit-learn 是一個支援監督式和非監督式學習的開源機器學習程式庫。它亦提供各種工具，用於模型擬合、資料前處理、模型選擇與評估，以及許多其他用途。」

在本課程中，你將使用 Scikit-learn 和其他工具建立機器學習模型，以執行我們所稱的「傳統機器學習」工作。我們刻意不採用神經網絡和深度學習，因為這些內容更適合在我們即將推出的「AI 初學者」課程中深入學習。

Scikit-learn 讓建立模型和評估模型是否適用變得簡單。它主要用於數值資料，並包含多個可供學習使用的現成資料集，也提供預先建置的模型供學生嘗試。讓我們探索如何載入預先封裝的資料，並使用內建的估算器，透過一些基本資料建立你的第一個 Scikit-learn 機器學習模型。

## 練習－你的第一個 Scikit-learn 筆記本

> 本教學參考了 [線性迴歸範例](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) ，該範例刊載於 Scikit-learn 網站。


[![機器學習初學者－使用 Python 建立你的第一個線性迴歸專案](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 按一下上方圖片，觀看短片了解如何完成此練習。

在與本課程相關的 _notebook.ipynb_ 檔案中，按一下「垃圾桶」圖示，清除所有儲存格。

在本節中，你將使用 Scikit-learn 內建、供學習用途的小型糖尿病資料集。假設你想測試一種糖尿病患者治療方法。機器學習模型或許能根據不同變數的組合，協助你判斷哪些患者對治療的反應較好。即使是非常基本的迴歸模型，將它視覺化後也可能顯示有助於規劃理論臨床試驗的變數資訊。

✅ 迴歸方法有很多種，選用哪一種取決於你想找出甚麼答案。如果你想預測某個年齡人士可能的身高，就會使用線性迴歸，因為你要預測的是一個 <strong>數值</strong>. 如果你想了解某種菜式應否歸類為純素食品，你要找的是 <strong>類別分類</strong> ，因此會使用邏輯迴歸。稍後你會進一步了解邏輯迴歸。想一想可以從資料中提出甚麼問題，以及哪種方法比較合適。

讓我們開始這項工作。

### 匯入程式庫

在這項工作中，我們會匯入一些程式庫：

- **matplotlib**. 這是一個實用的 [繪圖工具](https://matplotlib.org/) ，我們會用它來建立折線圖。
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) 是用於處理 Python 數值資料的實用程式庫。
- **sklearn**. 這就是 [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) 程式庫。

匯入一些程式庫，以協助你完成工作。

1. 輸入以下程式碼以加入匯入指令：

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   上方的程式碼匯入了 `matplotlib`, `numpy` 並且匯入了 `datasets`, `linear_model` 和 `model_selection` 自 `sklearn`. `model_selection` 用於將資料分割成訓練集和測試集。

### 糖尿病資料集

內建的 [糖尿病資料集](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) 包含 442 個與糖尿病相關的資料樣本，以及 10 個特徵變數，其中包括：

- age：年齡，以年計
- bmi：身體質量指數
- bp：平均血壓
- s1 tc：T 細胞 (一種白血球)

✅ 此資料集將「性別」視為一項特徵變數，這對糖尿病研究很重要。許多醫學資料集都包含這類二元分類。想一想，這類分類方式可能會如何令某些群體無法接受治療。

現在，載入 X 和 y 資料。

> 🎓 請記住，這是監督式學習，因此我們需要一個命名為「y」的目標變數。

在新的程式碼儲存格中，呼叫 `load_diabetes()`來載入糖尿病資料集。輸入 `return_X_y=True` 表示 `X` 會是一個資料矩陣，而 `y` 會是迴歸目標。

1. 加入一些 print 指令，以顯示資料矩陣的形狀及其第一個元素：

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    回傳的結果是一個 tuple。你要將 tuple 的前兩個值分別指定給 `X` 和 `y` 。深入了解 [tuple](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ 想一想資料與迴歸目標之間的關係。線性迴歸會預測特徵 X 與目標變數 y 之間的關係。你能否在文件中找到糖尿病資料集的 [目標變數](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) ？根據該目標變數，此資料集展示了甚麼？

2. 接下來，選取資料集的第 3 欄，取出部分資料來繪圖。你可以使用 `:` 運算子選取所有列，然後使用索引選取第 3 欄 (2)。你亦可以使用 `reshape(n_rows, n_columns)`將資料重新塑造成 2D 陣列，以符合繪圖所需。如果其中一個參數是 -1，系統會自動計算相應的維度。

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ 隨時輸出資料，檢查其形狀。

3. 現在已有可供繪圖的資料，你可以看看機器能否協助找出此資料集數字之間合理的分界。要做到這一點，你需要將資料 (X) 和目標變數 (y) 分成測試集和訓練集。Scikit-learn 提供簡單的方法來完成此操作；你可以在指定位置分割測試資料。

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. 現在可以訓練模型了! 載入線性迴歸模型，並使用 X 和 y 訓練集進行訓練，方法是使用 `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` 是許多機器學習程式庫（例如 TensorFlow）中都會用到的函數

5. 接著，使用測試資料呼叫函數 `predict()`，建立預測結果。這將用來繪製資料群組之間的線

    ```python
    y_pred = model.predict(X_test)
    ```

6. 現在可以在圖表中顯示資料了。Matplotlib 是完成這項工作的實用工具。為所有 X 和 y 測試資料建立散佈圖，並使用預測結果，在模型資料群組之間最合適的位置繪製一條線。

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![顯示糖尿病資料點的散佈圖](../../../../translated_images/zh-MO/scatterplot.ad8b356bcbb33be6.webp)

   ✅ 想一想這裡發生了甚麼事。一條直線穿過許多小型資料點，但它具體代表甚麼？你能否看出如何利用這條線，預測一個新的、未曾見過的資料點在圖表 y 軸上的位置？試着用文字說明此模型的實際用途。

恭喜你，你已建立第一個線性迴歸模型，使用它作出預測，並在圖表中顯示結果!

---
## 🚀挑戰

在此資料集中繪製另一個變數。提示：編輯這一行： `X = X[:,2]`。根據此資料集的目標變數，你可以找出糖尿病這種疾病的發展情況嗎？
## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## 複習及自學

在本教學中，你使用的是簡單線性迴歸，而非單變量或多元線性迴歸。閱讀一下這些方法之間的差異，或觀看 [這段影片](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

進一步了解迴歸的概念，並思考這種技術可以回答哪些類型的問題。閱讀這份 [教學](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) 以加深你的理解。

## 作業

[另一個資料集](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->