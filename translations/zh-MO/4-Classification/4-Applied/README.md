# 建立美食推薦網頁應用程式

本課堂中，你將運用之前課堂學到的一些技術，以及本系列一直使用的美食資料集，建立一個分類模型。此外，你還會建立一個小型網頁應用程式，使用已儲存的模型，並利用 Onnx 的網頁執行階段。

機器學習最實用的用途之一是建立推薦系統，而你今天便可以踏出這個方向的第一步!

[![展示這個網頁應用程式](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 點擊上方圖片觀看影片：Jen Looper 使用分類後的美食資料建立網頁應用程式

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/25)

本課堂中，你將學到：

- 如何建立模型並將其儲存為 Onnx 模型
- 如何使用 Netron 檢查模型
- 如何在網頁應用程式中使用模型進行推論

## 建立你的模型

建立應用機器學習系統，是善用這些技術於業務系統的重要一環。你可以在網頁應用程式中使用模型 (因此在需要時於離線環境中使用) 透過 Onnx。

在 [上一課](../../3-Web-App/1-Web-App/README.md)中，你建立了一個關於 UFO 目擊事件的迴歸模型，將其「序列化」（pickle），並在 Flask 應用程式中使用。雖然這種架構很值得了解，但它是一個全端 Python 應用程式，而你的需求可能包括使用 JavaScript 應用程式。 

在本課堂中，你可以建立一個以 JavaScript 為基礎的基本推論系統。不過，首先你需要訓練模型，並將其轉換以供 Onnx 使用。

## 練習 - 訓練分類模型

首先，使用我們採用過的清理後美食資料集訓練分類模型。 

1. 首先匯入有用的程式庫：

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    你需要「[skl2onnx](https://onnx.ai/sklearn-onnx/)」以協助將 Scikit-learn 模型轉換為 Onnx 格式。

1. 然後，像之前課堂中一樣處理資料，使用 `read_csv()`:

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

我們會使用準確度良好的「SVC」程式庫。

1. 從 Scikit-learn 匯入適當的程式庫：

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. 分開訓練集和測試集，保留類別比例，然後只平衡訓練集：

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    在分割前套用 SMOTE 可能會造成資料洩漏，並令評估分數虛高。請保持測試集不變：其中應只包含原始食譜，並保留其自然類別分佈。

1. 像上一課一樣建立 SVC 分類模型：

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. 現在測試你的模型，呼叫 `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. 輸出分類報告以檢查模型品質：

    ```python
    print(classification_report(y_test,y_pred))
    ```

    以下是原始測試食譜的一份報告範例 (結果可能會因程式庫版本而異):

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

確保使用正確的 Tensor 數量進行轉換。此資料集列出了 380 種食材，因此你需要在 `FloatTensorType`:

1. 使用 380 個 Tensor 進行轉換。

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. 建立 onx 並將其儲存為檔案 **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > 請注意，你可以在 [options](https://onnx.ai/sklearn-onnx/parameterized.html) 轉換指令碼中使用。在此例中，我們將 'nocl' 設為 True，並將 'zipmap' 設為 False。由於這是分類模型，你可以選擇移除 ZipMap；它會產生字典清單 (並非必要). `nocl` 是指模型中包含類別資訊。將其設為 `nocl` 'True'，以縮小模型大小。 

現在執行整個筆記本，便會建立 Onnx 模型並將其儲存至此資料夾。

## 檢視你的模型

Onnx 模型在 Visual Studio Code 中不太容易檢視，但有一款非常優秀的免費軟件，許多研究人員都會用它將模型視覺化，以確保模型建構正確。下載 [Netron](https://github.com/lutzroeder/Netron) 並開啟你的 model.onnx 檔案。你可以看到簡單模型的視覺化呈現，列出了 380 個輸入及分類器：

![Netron 視覺化](../../../../translated_images/zh-MO/netron.a05f39410211915e.webp)

Netron 是檢視模型的實用工具。

現在你已準備好在網頁應用程式中使用這個精巧的模型。讓我們建立一個應用程式，當你打開雪櫃，想知道可以用剩餘食材的哪些組合烹調某種美食時，它便能派上用場；模型會判斷適合的美食。

## 建立推薦網頁應用程式

你可以直接在網頁應用程式中使用模型。此架構亦讓你可以在本機執行，甚至在需要時離線使用。首先，在儲存 `index.html` 的同一個資料夾中建立 `model.onnx` 檔案。

1. 在此檔案中 _index.html_, 加入以下標記：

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

1. 現在，在 `body` 標籤內加入一些標記，以顯示一系列反映不同食材的核取方塊：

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

    請注意，每個核取方塊都指定了一個值。這反映了該食材在資料集中的索引位置。例如，在這個按字母排列的清單中，Apple 位於第五欄，因此其值為「4」，因為我們從 0 開始計數。你可以查閱 [食材試算表](../../../../4-Classification/data/ingredient_indexes.csv) 以找出特定食材的索引。

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. 首先，匯入 [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime 用於讓你能夠在各種硬件平台上執行 Onnx 模型，並提供最佳化功能及可供使用的 API。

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

這段程式碼中有幾項操作：

1. 你建立了一個包含 380 個可能值的陣列 (1 或 0) 視乎食材核取方塊是否已勾選而設定，並傳送至模型進行推論。
2. 你建立了一組核取方塊，以及一種判斷它們是否已勾選的方法，並在一個 `init` 應用程式啟動時呼叫的函式中執行。勾選某個核取方塊時， `ingredients` 陣列會隨之更新，以反映所選食材。
3. 你建立了一個 `testCheckboxes` 函式，用來檢查是否有任何核取方塊已勾選。
4. 你會使用 `startInference` 函式，並在按下按鈕時，如果有任何核取方塊已勾選，便開始推論。
5. 推論程序包括：
   1. 設定以非同步方式載入模型
   2. 建立要傳送至模型的 Tensor 結構
   3. 建立「feeds」，以反映 `float_input` 你訓練模型時建立的輸入 (你可以使用 Netron 確認該名稱)
   4. 將這些「feeds」傳送至模型並等待回應

## 測試你的應用程式

在 index.html 檔案所在的資料夾中，於 Visual Studio Code 開啟終端機工作階段。確保已 [http-server](https://www.npmjs.com/package/http-server) 全域安裝，並在提示字元輸入 `http-server` 。本機主機應會開啟，你便可以檢視網頁應用程式。根據不同食材，查看系統推薦哪種美食：

![食材網頁應用程式](../../../../translated_images/zh-MO/web-app.4c76450cabe20036.webp)

恭喜你，你已建立一個只有幾個欄位的「推薦」網頁應用程式。花點時間擴展此系統!
## 🚀挑戰

你的網頁應用程式非常簡單，因此請使用 [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) 資料中的食材及其索引繼續擴展應用程式。哪些風味組合適合烹調某種國家的菜式？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## 回顧及自學

本課堂只是簡單介紹了為食材建立推薦系統的用途，但這是機器學習應用中案例非常豐富的領域。閱讀更多有關這些系統如何建構的內容：

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## 作業 

[建立新的推薦系統](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->