# 打造料理推薦網頁應用程式

在本課程中，您將運用先前課程中學到的一些技巧，以及本系列課程一直使用的美味料理資料集，建立一個分類模型。此外，您也會打造一個小型網頁應用程式，使用已儲存的模型，並透過 Onnx 的網頁執行階段來執行。

機器學習最實用的應用之一是建立推薦系統，而您今天就能踏出這個方向的第一步!

[![展示這個網頁應用程式](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 點擊上方圖片觀看影片：Jen Looper 使用分類後的料理資料打造網頁應用程式

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/25)

在本課程中，您將學會：

- 如何建立模型並將其儲存為 Onnx 模型
- 如何使用 Netron 檢視模型
- 如何在網頁應用程式中使用模型進行推論

## 建立模型

建立實際應用的 ML 系統，是善用這些技術來支援商務系統的重要一環。您可以在網頁應用程式中使用模型 (並在需要時於離線環境中使用模型) 方法是使用 Onnx。

在 [前一課](../../3-Web-App/1-Web-App/README.md)中，您建立了一個關於 UFO 目擊事件的迴歸模型，將它「pickle」序列化，並在 Flask 應用程式中使用。了解這種架構非常有用，但它是一個完整的 Python 全端應用程式，而您的需求可能包括使用 JavaScript 應用程式。 

在本課程中，您可以打造一個以 JavaScript 為基礎的基本推論系統。不過，您必須先訓練模型，並將其轉換為可搭配 Onnx 使用的格式。

## 練習－訓練分類模型

首先，使用我們先前採用的清理後料理資料集來訓練分類模型。 

1. 先匯入實用的程式庫：

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    您需要 '[skl2onnx](https://onnx.ai/sklearn-onnx/)' 來協助將 Scikit-learn 模型轉換為 Onnx 格式。

1. 接著，按照先前課程中的做法，使用 CSV 檔案讀取資料： `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. 移除前兩個不必要的欄位，並將其餘資料儲存為 'X'：

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. 將標籤儲存為 'y'：

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### 開始訓練流程

我們將使用準確率良好的 'SVC' 程式庫。

1. 從 Scikit-learn 匯入適當的程式庫：

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. 分割訓練集和測試集並保留類別比例，接著只平衡訓練集：

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    在分割資料前套用 SMOTE 可能會造成資料洩漏，並使評估分數虛高。請保持測試集不變：其中應只包含原始食譜，並保留其自然的類別分布。

1. 如同前一課所做的，建立 SVC 分類模型：

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. 現在，呼叫來測試模型 `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. 輸出分類報告，以檢查模型的品質：

    ```python
    print(classification_report(y_test,y_pred))
    ```

    以下是使用原始測試食譜產生的範例報告 (結果可能會因程式庫版本而異):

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

請使用正確的 Tensor 數量進行轉換。這個資料集中列出了 380 種食材，因此您需要在 `FloatTensorType`:

1. 使用 380 個 Tensor 數量進行轉換。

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

    > 請注意，您可以在轉換指令碼中傳入 [選項](https://onnx.ai/sklearn-onnx/parameterized.html) 。在這個範例中，我們將 'nocl' 設為 True，並將 'zipmap' 設為 False。由於這是分類模型，您可以選擇移除 ZipMap，它會產生一份字典清單 (並非必要). `nocl` 代表模型中會包含類別資訊。若要縮小模型的大小，請將 `nocl` 設為 'True'。 

現在執行整個筆記本，就會建立 Onnx 模型並將它儲存到這個資料夾中。

## 檢視模型

在 Visual Studio Code 中不容易查看 Onnx 模型，不過許多研究人員會使用一款非常好用的免費軟體來視覺化模型，確認模型是否正確建立。請下載 [Netron](https://github.com/lutzroeder/Netron) 並開啟 model.onnx 檔案。您可以看到簡單模型的視覺化呈現，其中列出了 380 個輸入和分類器：

![Netron 視覺化畫面](../../../../translated_images/zh-TW/netron.a05f39410211915e.webp)

Netron 是檢視模型的實用工具。

現在，您已準備好在網頁應用程式中使用這個方便的模型。讓我們打造一個實用的應用程式：當您打開冰箱，想知道可以用剩下的食材組合烹調哪種料理時，就能參考模型的推薦。

## 打造推薦網頁應用程式

您可以直接在網頁應用程式中使用模型。這種架構也能讓您在本機執行，必要時甚至可離線執行。首先，請建立一個 `index.html` 檔案，並放在存有 `model.onnx` 檔案的同一個資料夾中。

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

1. 接著，在 `body` 標籤內加入一些標記，顯示一份包含食材的核取方塊清單：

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

    請注意，每個核取方塊都設定了值。這代表該食材在資料集中的索引位置。舉例來說，在這份依字母順序排列的清單中，Apple 位於第五欄，因此它的值是 '4'，因為我們從 0 開始計數。您可以查閱 [食材試算表](../../../../4-Classification/data/ingredient_indexes.csv) 以找出特定食材的索引。

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. 首先，匯入 [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime 可讓您在各種硬體平台上執行 Onnx 模型，並提供最佳化功能和可供使用的 API。

1. 設定好 Runtime 後，您就可以呼叫它：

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

這段程式碼會執行幾項操作：

1. 您建立了一個包含 380 個可能值的陣列 (1 或 0) ，再依據食材核取方塊是否勾選，設定值並傳送給模型進行推論。
2. 您建立了一組核取方塊，以及一種方法，可判斷它們是否已在 `init` 函式中勾選。該函式會在應用程式啟動時呼叫。勾選核取方塊時， `ingredients` 陣列會隨之變更，以反映所選的食材。
3. 您建立了一個 `testCheckboxes` 函式，用來檢查是否有勾選任何核取方塊。
4. 您使用 `startInference` 函式；按下按鈕時，如果有勾選任何核取方塊，就會開始進行推論。
5. 推論流程包括：
   1. 以非同步方式載入模型
   2. 建立要傳送給模型的 Tensor 結構
   3. 建立「feeds」，以反映 `float_input` 您訓練模型時建立的輸入 (您可以使用 Netron 確認該名稱)
   4. 將這些「feeds」傳送給模型並等待回應

## 測試應用程式

在 Visual Studio Code 中開啟終端機，並切換到 index.html 檔案所在的資料夾。確認您已 [http-server](https://www.npmjs.com/package/http-server) 全域安裝，然後在提示字元輸入 `http-server` 。接著應會開啟 localhost，您便能檢視網頁應用程式。輸入不同食材，看看系統推薦哪種料理：

![食材網頁應用程式](../../../../translated_images/zh-TW/web-app.4c76450cabe20036.webp)

恭喜您，您已建立一個包含幾個欄位的「推薦」網頁應用程式。花點時間擴充這個系統!
## 🚀挑戰

您的網頁應用程式目前非常精簡，因此請利用 [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) 資料中的食材及其索引繼續擴充。哪些風味組合適合用來製作特定的國家料理？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## 複習與自學

本課程僅簡單介紹了為食材建立推薦系統的用途，但這類 ML 應用有許多豐富的範例。請進一步閱讀這些系統的建置方式：

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## 作業 

[打造新的推薦系統](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->