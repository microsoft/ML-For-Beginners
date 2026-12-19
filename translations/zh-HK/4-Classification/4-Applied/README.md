# 建立美食推薦網絡應用程式

在本課中，你會運用之前課堂學過的一些技巧，以及本系列一直使用的美食菜式資料集，建立一個分類模型。此外，你還會建立一個小型網絡應用程式，使用已儲存的模型，並運用 Onnx 的網絡執行階段。

機器學習最實用的用途之一，就是建立推薦系統；你今天便可以踏出這個方向的第一步!

[![網絡應用程式示範](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 按一下上方圖片觀看影片：Jen Looper 使用已分類的菜式資料建立網絡應用程式

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/25)

在本課中，你會學到：

- 如何建立模型並將其儲存為 Onnx 模型
- 如何使用 Netron 檢視模型
- 如何在網絡應用程式中使用模型進行推論

## 建立模型

建立實用的 ML 系統，是善用這些技術為業務系統創造價值的重要一環。你可以在網絡應用程式中使用模型 (因此在有需要時，亦可在離線環境中使用) 方法是使用 Onnx。

在 [上一課](../../3-Web-App/1-Web-App/README.md)中，你建立了一個有關 UFO 目擊事件的迴歸模型，將它「pickle」起來，並在 Flask 應用程式中使用。了解這種架構很有用，不過它是一個全棧 Python 應用程式，而你的需求可能包括使用 JavaScript 應用程式。 

在本課中，你可以建立一個以 JavaScript 為基礎的基本推論系統。不過，你首先需要訓練模型，並將其轉換成可供 Onnx 使用的格式。

## 練習——訓練分類模型

首先，使用我們之前用過、已清理的菜式資料集訓練一個分類模型。 

1. 先匯入所需的程式庫：

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    你需要「[skl2onnx](https://onnx.ai/sklearn-onnx/)」來協助將 Scikit-learn 模型轉換成 Onnx 格式。

1. 接着，像之前課堂一樣，讀取 CSV 檔案並處理資料，使用 `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. 移除最前面的兩個不必要欄位，並將其餘資料儲存為「X」：

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. 將標籤儲存為「y」：

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### 開始訓練程序

我們會使用準確度不錯的「SVC」程式庫。

1. 從 Scikit-learn 匯入合適的程式庫：

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. 分開訓練集和測試集，同時保留各類別的比例，然後只平衡訓練集：

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    在分割資料之前套用 SMOTE，可能會造成資料洩漏並令評估分數虛高。測試集應保持不變：只包含原始食譜，並保留其自然的類別分佈。

1. 像上一課一樣，建立 SVC 分類模型：

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. 現在測試你的模型，呼叫 `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. 列印分類報告，檢查模型的質素：

    ```python
    print(classification_report(y_test,y_pred))
    ```

    以下是原始測試食譜的一份報告範例 (結果可能因程式庫版本而異):

    ```output
                    precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

### 將模型轉換為 Onnx

請確保使用正確的 Tensor 數目進行轉換。這個資料集列出了 380 種食材，因此你需要在 `FloatTensorType`:

1. 使用數目為 380 的 Tensor 進行轉換。

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. 建立 onx 並儲存為檔案 **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > 請注意，你可以在 [options](https://onnx.ai/sklearn-onnx/parameterized.html) 轉換指令碼中傳入這些設定。在這個例子中，我們將「nocl」設為 True，並將「zipmap」設為 False。由於這是分類模型，你可以選擇移除 ZipMap；它會產生一份字典清單 (並非必要). `nocl` 表示模型中包含類別資訊。將 `nocl` 設為「True」以縮小模型大小。 

現在執行整份筆記簿，便會建立 Onnx 模型並將它儲存到此資料夾。

## 檢視模型

在 Visual Studio Code 中不太容易查看 Onnx 模型，不過有一款許多研究人員都會使用的優秀免費軟件，可以將模型視覺化，確保模型已正確建立。下載 [Netron](https://github.com/lutzroeder/Netron) 並開啟你的 model.onnx 檔案。你可以看到模型的視覺化呈現，包括 380 個輸入和分類器：

![Netron 視覺化畫面](../../../../translated_images/zh-HK/netron.a05f39410211915e.webp)

Netron 是檢視模型的實用工具。

現在，你已準備好在網絡應用程式中使用這個方便的模型。讓我們建立一個實用的應用程式，當你打開雪櫃，想知道可以用剩下的食材組合烹調哪種菜式時，就能根據模型的判斷找出答案。

## 建立推薦網絡應用程式

你可以直接在網絡應用程式中使用模型。這種架構亦讓你可以在本機執行，甚至在有需要時離線使用。首先，在 `index.html` 所在的同一個資料夾中建立一個檔案；你將 `model.onnx` 檔案儲存在此處。

1. 在這個檔案中 _index.html_, 加入以下標記：

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. 現在，在 `body` 標籤內加入一些標記，顯示一系列代表不同食材的核取方塊：

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    請留意，每個核取方塊都有一個值，代表該食材在資料集中的索引。例如，在這份按字母排序的清單中，Apple 位於第五欄，因此它的值是「4」，因為我們從 0 開始計算。你可以查閱 [食材試算表](../../../../4-Classification/data/ingredient_indexes.csv) 以找出指定食材的索引。

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. 首先，匯入 [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime 可讓你在各種硬件平台上執行 Onnx 模型，並提供最佳化功能及可供使用的 API。

1. 安裝好 Runtime 後，你便可以呼叫它：

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

這段程式碼會執行以下幾項操作：

1. 你建立了一個包含 380 個可能值的陣列 (1 或 0) 然後根據食材核取方塊有否被選取，設定陣列中的值並傳送給模型進行推論。
2. 你建立了一組核取方塊，並設置了一種方法，讓程式在應用程式啟動時判斷哪些核取方塊已被選取；當核取方塊被選取時， `init` 便會呼叫的函式。當核取方塊被選取時， `ingredients` 陣列會更新，以反映所選的食材。
3. 你建立了一個 `testCheckboxes` 函式，用來檢查是否有任何核取方塊已被選取。
4. 你會在按下按鈕時使用 `startInference` ，如果有任何核取方塊已被選取，便會開始推論。
5. 推論程序包括：
   1. 以非同步方式載入模型
   2. 建立 Tensor 結構並傳送給模型
   3. 建立代表以下內容的「feeds」： `float_input` 你訓練模型時建立的輸入 (你可以使用 Netron 確認該名稱)
   4. 將這些「feeds」傳送給模型，並等待回應

## 測試你的應用程式

在 Visual Studio Code 中開啟終端機，並切換到存放 index.html 檔案的資料夾。確保你已全域安裝 [http-server](https://www.npmjs.com/package/http-server) ，然後在提示字元輸入 `http-server` 。本機伺服器應會啟動，你可以查看網絡應用程式。試試不同食材組合，看看系統會推薦哪種菜式：

![食材網絡應用程式](../../../../translated_images/zh-HK/web-app.4c76450cabe20036.webp)

恭喜你，你已建立一個只有少量欄位的「推薦」網絡應用程式。花點時間擴充這個系統!
## 🚀挑戰

你的網絡應用程式非常簡單，所以可以繼續利用 [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) 資料中的食材及其索引擴充功能。哪些味道組合適合烹調特定國家的菜式？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## 複習及自學

本課只是簡單介紹利用食材建立推薦系統的用途，而這個 ML 應用領域其實有許多豐富的例子。進一步閱讀，了解這些系統的建立方式：

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## 作業 

[建立新的推薦系統](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->