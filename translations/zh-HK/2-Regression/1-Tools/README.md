# 使用 Python 和 Scikit-learn 開始建立迴歸模型

![以手繪筆記概述迴歸](../../../../translated_images/zh-HK/ml-regression.4e4f70e3b3ed446e.webp)

> 手繪筆記： [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [本課提供 R 版本!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## 簡介

在這四節課中，你會了解如何建立迴歸模型。我們稍後會討論這些模型的用途。不過，在開始之前，請先確保已準備好所需工具!

在本課中，你將學會如何：

- 設定電腦，以便在本機進行機器學習工作。
- 使用 Jupyter Notebooks。
- 使用 Scikit-learn，包括安裝。
- 透過實作練習探索線性迴歸。

## 安裝及設定

[![機器學習初學者 - 設定工具，準備建立機器學習模型](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 按一下上方圖片，觀看短片了解如何設定電腦以進行機器學習。

1. **安裝 Python**. 請確保 [Python](https://www.python.org/downloads/) 已安裝在你的電腦上。你會在許多資料科學和機器學習工作中使用 Python。大部分電腦系統已預先安裝 Python。如需逐步設定指引，請參閱 [Visual Studio Code 的 Python 教學課程](https://code.visualstudio.com/docs/python/python-tutorial).

   不過，某些 Python 用法需要使用某個版本的軟件，另一些則需要不同版本。因此，最好在 [虛擬環境](https://docs.python.org/3/library/venv.html).

2. **安裝 Visual Studio Code**. 請確保電腦已安裝 Visual Studio Code。請按照以下指示 [安裝 Visual Studio Code](https://code.visualstudio.com/) 以完成基本安裝。本課會使用 Visual Studio Code 中的 Python，因此你可能也想學習如何 [在 Visual Studio Code 中使用 Python](https://code.visualstudio.com/docs/python/python-tutorial).

   > 你可以透過這套教材熟習 Python： [學習模組](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![使用 Visual Studio Code 設定 Python](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 按一下上方圖片觀看影片：在 VS Code 中使用 Python。

3. **安裝 Scikit-learn**, 請按照 [這些指示](https://scikit-learn.org/stable/install.html)操作。由於你需要確保使用 Python 3，因此建議使用虛擬環境。請注意，如果你在 M1 Mac 上安裝此程式庫，請參閱上方連結頁面中的特別指示。

1. **安裝 Jupyter Notebook**. 你需要 [安裝 Jupyter 套件](https://pypi.org/project/jupyter/).

## 你的機器學習編寫環境

你將會使用 **notebooks** 來編寫 Python 程式碼及建立機器學習模型。這種檔案是資料科學家常用的工具，可透過其後綴或副檔名辨認 `.ipynb`.

Notebooks 是互動式環境，讓開發人員除了編寫程式碼，亦可加入筆記，並在程式碼周圍撰寫文件，對實驗或研究用途的項目十分有幫助。

[![機器學習初學者 - 設定 Jupyter Notebooks，開始建立迴歸模型](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 按一下上方圖片，觀看短片了解這項練習的操作步驟。

### 練習 - 使用 notebook

在這個資料夾中，你會找到檔案 _notebook.ipynb_.

1. 開啟 _notebook.ipynb_ 並在 Visual Studio Code 中使用。

   Jupyter 伺服器會啟動，並使用 Python 3+。你會在 notebook 中看到一些可以 `run`的區域，即程式碼片段。選取看起來像播放按鈕的圖示，即可執行程式碼區塊。

1. 選取 `md` 圖示並加入一點 Markdown，然後輸入以下文字 **# 歡迎使用你的 notebook**.

   接着加入一些 Python 程式碼。

1. 輸入 **print('hello notebook')** 到程式碼區塊中。
1. 選取箭嘴以執行程式碼。

   你應該會看到以下輸出：

    ```output
    hello notebook
    ```

![開啟了 notebook 的 VS Code](../../../../translated_images/zh-HK/notebook.4a3ee31f396b8832.webp)

你可以在程式碼之間加入備註，為 notebook 撰寫自我說明。

✅ 花一分鐘想想，網頁開發人員的工作環境與資料科學家的工作環境有何不同。

## 開始使用 Scikit-learn

現在已在本機環境設定好 Python，而且你也熟習 Jupyter Notebooks，接着來熟習一下 Scikit-learn (讀音是 `sci` 類似 `science`)。Scikit-learn 提供 [豐富的 API](https://scikit-learn.org/stable/modules/classes.html#api-ref) 以協助你執行機器學習工作。

根據其 [網站](https://scikit-learn.org/stable/getting_started.html)的說法：「Scikit-learn 是一個支援監督式和非監督式學習的開源機器學習程式庫。它亦提供各種工具，用於模型擬合、資料預處理、模型選擇和評估，以及許多其他用途。」

在本課程中，你會使用 Scikit-learn 和其他工具建立機器學習模型，以執行我們所稱的「傳統機器學習」工作。我們刻意不涵蓋神經網絡和深度學習，因為這些內容會在即將推出的「AI 初學者」課程中更深入探討。

Scikit-learn 讓你輕鬆建立模型並評估其用途。它主要用於數值資料，並包含多個可作學習用途的現成資料集，亦提供預先建立的模型供學生試用。讓我們探索如何載入預先封裝的資料，以及使用內置估算器和一些基本資料，透過 Scikit-learn 建立你的第一個機器學習模型。

## 練習 - 你的第一個 Scikit-learn notebook

> 本教學的靈感來自 [線性迴歸範例](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) （位於 Scikit-learn 網站）。


[![機器學習初學者 - 使用 Python 開展你的第一個線性迴歸項目](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 按一下上方圖片，觀看短片了解這項練習的操作步驟。

在與本課相關的 _notebook.ipynb_ 檔案中，按一下「垃圾桶」圖示以清除所有儲存格。

在本節中，你會使用 Scikit-learn 內置、供學習用途的小型糖尿病資料集。想像一下，你想測試一種糖尿病患者治療方案。機器學習模型或許能根據各種變數的組合，協助你判斷哪些患者對治療的反應較好。即使是非常基本的迴歸模型，將其視覺化後也可能顯示有助於規劃理論臨床試驗的變數資訊。

✅ 迴歸方法有很多種，應選用哪一種取決於你想得到甚麼答案。如果你想預測某個年齡人士可能有多高，就會使用線性迴歸，因為你要尋找的是 <strong>數值</strong>. 如果你想了解某種菜式應否歸類為純素，你要尋找的是 <strong>類別指派</strong> 因此會使用邏輯迴歸。稍後你會進一步了解邏輯迴歸。想想你可以向資料提出哪些問題，以及哪種方法較合適。

現在開始這項工作吧。

### 匯入程式庫

在這項工作中，我們會匯入一些程式庫：

- **matplotlib**. 這是一個實用的 [繪圖工具](https://matplotlib.org/) 我們會用它來繪製折線圖。
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) 是在 Python 中處理數值資料的實用程式庫。
- **sklearn**. 這是 [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) 程式庫。

匯入一些程式庫以協助你完成工作。

1. 輸入以下程式碼以加入匯入項目：

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   以上程式碼匯入了 `matplotlib`, `numpy` 並且匯入了 `datasets`, `linear_model` 以及 `model_selection` 來自 `sklearn`. `model_selection` 用於將資料分割為訓練集和測試集。

### 糖尿病資料集

內置的 [糖尿病資料集](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) 包含 442 個與糖尿病相關的資料樣本，並有 10 個特徵變數，其中包括：

- age：年齡（年）
- bmi：身體質量指數
- bp：平均血壓
- s1 tc：T 細胞 (一種白血球)

✅ 此資料集將「性別」列為特徵變數，這對糖尿病研究十分重要。許多醫療資料集都包含這類二元分類。想想這類分類方式會否令某些群體無法接受治療。

現在載入 X 和 y 資料。

> 🎓 請記住，這是監督式學習，因此我們需要一個名為「y」的目標。

在新的程式碼儲存格中，呼叫 `load_diabetes()`以載入糖尿病資料集。輸入 `return_X_y=True` 表示 `X` 會是資料矩陣，而 `y` 則是迴歸目標。

1. 加入一些 print 指令，以顯示資料矩陣的形狀及其第一個元素：

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    回應結果是一個 tuple。你要做的是將 tuple 的前兩個值分別指派給 `X` 和 `y` 。了解更多 [有關 tuple 的資訊](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ 想想資料與迴歸目標之間的關係。線性迴歸會預測特徵 X 與目標變數 y 之間的關係。你能否在文件中找到糖尿病資料集的 [目標](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) ？根據這個目標，此資料集展示了甚麼？

2. 接着，選取資料集的第 3 欄，以選取部分資料進行繪圖。你可以使用 `:` 運算子選取所有列，然後使用索引選取第 3 欄 (2)。你亦可以使用 `reshape(n_rows, n_columns)`將資料重新塑造成 2D 陣列，以符合繪圖所需。如果其中一個參數是 -1，系統會自動計算相應的維度。

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ 你可以隨時輸出資料，檢查其形狀。

3. 現在資料已準備好用於繪圖，你可以看看機器能否找出資料集中數字的合理分界。要做到這一點，你需要將資料 (X) 及目標 (y) 分割成測試集和訓練集。Scikit-learn 提供簡單的方法來完成這項工作；你可以在指定位置分割測試資料。

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. 現在你已準備好訓練模型! 載入線性迴歸模型，並使用 X 和 y 訓練集進行訓練，方法是使用 `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` 是你會在 TensorFlow 等許多機器學習程式庫中見到的函式

5. 然後使用測試資料和函式 `predict()`建立預測。你會用它在資料群組之間繪製線條

    ```python
    y_pred = model.predict(X_test)
    ```

6. 現在是時候以圖表展示資料了。Matplotlib 是完成這項工作的實用工具。建立散佈圖以顯示所有 X 和 y 測試資料，並使用預測結果在最合適的位置繪製一條線，呈現模型所劃分的資料群組。

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![顯示糖尿病資料點的散佈圖](../../../../translated_images/zh-HK/scatterplot.ad8b356bcbb33be6.webp)

   ✅ 想想這裏發生了甚麼。一條直線穿過許多細小的資料點，但它確切來說在做甚麼？你能否看出如何利用這條線，預測一個新的、未曾看過的資料點在圖表 y 軸上的位置？試着用文字說明這個模型的實際用途。

恭喜你，你已建立第一個線性迴歸模型，並使用它作出預測，再以圖表顯示結果!

---
## 🚀挑戰

繪製此資料集中的另一個變數。提示：編輯這一行： `X = X[:,2]`。根據此資料集的目標，你可以發現糖尿病這種疾病的發展情況嗎？
## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## 複習及自學

在本教學中，你使用的是簡單線性迴歸，而非單變量或多元線性迴歸。閱讀一些資料了解這些方法的差異，或觀看 [這段影片](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

進一步了解迴歸的概念，並思考這項技術可以回答哪些類型的問題。閱讀這份 [教學](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) 以加深你的理解。

## 作業

[另一個資料集](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->