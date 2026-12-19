# 使用 Python 和 Scikit-learn 開始建立迴歸模型

![迴歸摘要手繪筆記](../../../../translated_images/zh-TW/ml-regression.4e4f70e3b3ed446e.webp)

> 手繪筆記作者： [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [本課程也提供 R 語言版本!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## 簡介

在這四堂課中，你將學習如何建立迴歸模型。我們稍後會簡短討論這些模型的用途。不過，在開始之前，請先確認已準備好合適的工具!

在本課程中，你將學會如何：

- 設定電腦，以便在本機執行機器學習工作。
- 使用 Jupyter Notebook。
- 使用 Scikit-learn，包括安裝方式。
- 透過實作練習探索線性迴歸。

## 安裝與設定

[![機器學習入門 - 設定好工具，準備建立機器學習模型](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 點選上方圖片，觀看簡短影片，了解如何設定電腦以進行機器學習。

1. **安裝 Python**. 請確認 [Python](https://www.python.org/downloads/) 已安裝在你的電腦上。你將在許多資料科學和機器學習工作中使用 Python。大多數電腦系統都已安裝 Python。如需設定指南，請參閱 [Visual Studio Code 的 Python 教學課程](https://code.visualstudio.com/docs/python/python-tutorial).

   不過，有些 Python 用法需要特定版本的軟體，另一些則需要不同版本。因此，最好在 [虛擬環境](https://docs.python.org/3/library/venv.html).

2. **安裝 Visual Studio Code**. 請確認電腦上已安裝 Visual Studio Code。請依照以下說明 [安裝 Visual Studio Code](https://code.visualstudio.com/) 以完成基本安裝。本課程會在 Visual Studio Code 中使用 Python，因此你可能也會想學習如何 [在 Visual Studio Code 中使用 Python](https://code.visualstudio.com/docs/python/python-tutorial).

   > 透過這系列內容熟悉 Python： [學習模組](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![使用 Visual Studio Code 設定 Python](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 點選上方圖片，觀看如何在 VS Code 中使用 Python 的影片。

3. **安裝 Scikit-learn**, 方法是依照 [這些指示](https://scikit-learn.org/stable/install.html)操作。由於你必須確保使用 Python 3，因此建議使用虛擬環境。請注意，如果你要在 M1 Mac 上安裝此程式庫，請參閱上方連結頁面中的特別指示。

1. **安裝 Jupyter Notebook**. 你需要 [安裝 Jupyter 套件](https://pypi.org/project/jupyter/).

## 你的機器學習開發環境

你將使用 <strong>筆記本</strong> 來開發 Python 程式碼並建立機器學習模型。這種檔案是資料科學家常用的工具，可以根據其副檔名或延伸檔名來辨識 `.ipynb`.

筆記本是一種互動式環境，讓開發者除了撰寫程式碼，還能在程式碼周圍新增筆記和文件，對實驗或研究導向的專案相當有幫助。

[![機器學習入門 - 設定 Jupyter Notebook，開始建立迴歸模型](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 點選上方圖片，觀看簡短影片，了解如何完成這項練習。

### 練習 - 使用筆記本

在此資料夾中，你會找到檔案 _notebook.ipynb_.

1. 開啟 _notebook.ipynb_ 在 Visual Studio Code 中。

   Jupyter 伺服器會啟動，並使用 Python 3 以上版本。你會在筆記本中看到一些區域，可以將它們 `run`轉成程式碼片段。選取看起來像播放按鈕的圖示，即可執行程式碼區塊。

1. 選取 `md` 圖示並新增一些 Markdown，然後輸入以下文字 **# 歡迎使用您的筆記本**.

   接著，新增一些 Python 程式碼。

1. 輸入 **print('hello notebook')** 到程式碼區塊中。
1. 選取箭頭來執行程式碼。

   你應該會看到輸出文字：

    ```output
    hello notebook
    ```

![開啟筆記本的 VS Code](../../../../translated_images/zh-TW/notebook.4a3ee31f396b8832.webp)

你可以在程式碼中穿插註解，為筆記本加上說明。

✅ 花點時間想想網頁開發人員的工作環境與資料科學家的有何不同。

## 開始使用 Scikit-learn

現在，你已在本機環境中設定好 Python，也熟悉了 Jupyter Notebook，接下來讓我們同樣熟悉 Scikit-learn (唸作 `sci` 類似 `science`)。Scikit-learn 提供 [豐富的 API](https://scikit-learn.org/stable/modules/classes.html#api-ref) 協助你執行機器學習工作。

根據其 [網站](https://scikit-learn.org/stable/getting_started.html)的說明：「Scikit-learn 是一個開放原始碼的機器學習程式庫，支援監督式和非監督式學習。它也提供各種工具，用於模型擬合、資料前處理、模型選擇與評估，以及許多其他用途。」

在本課程中，你將使用 Scikit-learn 和其他工具建立機器學習模型，執行我們所稱的「傳統機器學習」工作。我們刻意不介紹神經網路和深度學習，因為這些內容更適合在即將推出的「AI 入門」課程中學習。

Scikit-learn 讓建立模型並評估其用途變得簡單。它主要著重於使用數值資料，並包含多個可作為學習工具的現成資料集，也提供預先建置的模型供學生嘗試。讓我們探索如何載入預先封裝的資料，並使用內建估計器搭配一些基本資料，以 Scikit-learn 建立你的第一個機器學習模型。

## 練習 - 建立你的第一個 Scikit-learn 筆記本

> 本教學的靈感來自 [線性迴歸範例](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) Scikit-learn 網站上的內容。


[![機器學習入門 - 使用 Python 建立你的第一個線性迴歸專案](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 點選上方圖片，觀看簡短影片，了解如何完成這項練習。

與本課程相關的 _notebook.ipynb_ 檔案中，按一下「垃圾桶」圖示，清除所有儲存格。

在本節中，你將使用 Scikit-learn 內建的一個小型糖尿病資料集進行學習。想像一下，你想要測試一種糖尿病患者的治療方法。機器學習模型或許能根據多個變數的組合，協助你判斷哪些患者對治療的反應較好。即使是非常基本的迴歸模型，將它視覺化後也可能呈現有助於規劃理論性臨床試驗的變數資訊。

✅ 迴歸方法有很多種，該選用哪一種取決於你想找的答案。如果你想預測特定年齡人士可能的身高，就會使用線性迴歸，因為你要尋找的是 <strong>數值</strong>. 如果你想判斷某種料理是否應歸類為素食，你要尋找的是 <strong>類別判定</strong> 因此你會使用邏輯迴歸。稍後你會進一步學習邏輯迴歸。想想你可以向資料提出哪些問題，以及哪些方法比較適合。

讓我們開始這項工作。

### 匯入程式庫

這項工作會用到一些程式庫：

- **matplotlib**. 它是實用的 [繪圖工具](https://matplotlib.org/) 我們會用它來建立折線圖。
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) 是處理 Python 數值資料的實用程式庫。
- **sklearn**. 這是 [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) 程式庫。

匯入一些程式庫，協助你完成工作。

1. 輸入以下程式碼來新增匯入指令：

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   上方匯入了 `matplotlib`, `numpy` 並且匯入了 `datasets`, `linear_model` 以及 `model_selection` 來自 `sklearn`. `model_selection` 用於將資料分割成訓練集和測試集。

### 糖尿病資料集

內建的 [糖尿病資料集](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) 包含 442 筆與糖尿病相關的資料樣本，以及 10 個特徵變數，其中包括：

- age：年齡（歲）
- bmi：身體質量指數
- bp：平均血壓
- s1 tc：T 細胞 (一種白血球)

✅ 此資料集將「性別」納入特徵變數，這項變數對糖尿病研究很重要。許多醫療資料集都包含這類二元分類。想想這類分類可能如何讓部分族群無法獲得治療。

現在，載入 X 和 y 資料。

> 🎓 請記住，這是監督式學習，因此我們需要一個名為「y」的目標變數。

在新的程式碼儲存格中，呼叫 `load_diabetes()`來載入糖尿病資料集。輸入 `return_X_y=True` 表示 `X` 會是資料矩陣，而 `y` 會是迴歸目標。

1. 新增一些列印指令，以顯示資料矩陣的形狀及其第一個元素：

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    回傳的結果是一個 tuple。你要做的是將 tuple 的前兩個值分別指定給 `X` 和 `y` 。進一步了解 [tuple](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ 想想資料與迴歸目標之間的關係。線性迴歸會預測特徵 X 與目標變數 y 之間的關係。你能在文件中找到糖尿病資料集的 [目標變數](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) 嗎？根據這個目標變數，這個資料集呈現了什麼？

2. 接著，選取此資料集的一部分來繪圖，方法是選取資料集的第 3 欄。你可以使用 `:` 運算子選取所有列，再使用索引選取第 3 欄 (2)。你也可以使用 `reshape(n_rows, n_columns)`將資料重塑為繪圖所需的二維陣列。如果其中一個參數是 -1，系統會自動計算對應的維度。

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ 隨時都可以列印資料，確認其形狀。

3. 現在資料已準備好繪圖，你可以看看機器是否能協助找出資料中數字之間的合理分界。你需要將資料 (X) 和目標變數 (y) 分割成測試集和訓練集。Scikit-learn 提供簡單的方法來完成這項工作；你可以在指定的位置分割測試資料。

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. 現在可以訓練模型了! 載入線性迴歸模型，並使用 X 和 y 訓練集進行訓練，方法是使用 `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` 是許多機器學習程式庫（例如 TensorFlow）都會用到的函式

5. 接著，使用測試資料呼叫函式 `predict()`來產生預測。這會用來繪製資料群組之間的線

    ```python
    y_pred = model.predict(X_test)
    ```

6. 現在該將資料呈現在圖表中了。Matplotlib 是非常實用的工具。請使用所有 X 和 y 測試資料建立散佈圖，並根據預測結果，在最適當的位置繪製一條線，穿過模型資料的群組。

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![顯示糖尿病資料點的散佈圖](../../../../translated_images/zh-TW/scatterplot.ad8b356bcbb33be6.webp)

   ✅ 想想這裡發生了什麼事。一條直線穿過許多小資料點，但它實際上代表什麼？你是否看得出來，可以如何利用這條線預測新的、尚未見過的資料點在圖表 y 軸上的位置？試著用文字說明這個模型在實務上的用途。

恭喜你，你已建立第一個線性迴歸模型、使用它進行預測，並將結果顯示在圖表中!

---
## 🚀挑戰

從此資料集中繪製另一個變數。提示：編輯這一行： `X = X[:,2]`。根據此資料集的目標變數，你能發現糖尿病作為一種疾病的發展情況嗎？
## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## 複習與自學

在本教學中，你使用的是簡單線性迴歸，而不是單變量或多元線性迴歸。閱讀一些關於這些方法差異的資料，或觀看 [這部影片](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

進一步了解迴歸的概念，並思考這項技術可以回答哪些類型的問題。閱讀這份 [教學](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) 以加深你的理解。

## 作業

[另一個資料集](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->