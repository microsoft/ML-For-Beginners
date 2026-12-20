# 建立使用機器學習模型的網頁應用程式

本課程中，你會使用一個超乎想像的資料集訓練機器學習模型： _過去一個世紀的 UFO 目擊事件_, 資料來源為 NUFORC 的資料庫。

你將學會：

- 如何將訓練好的模型「pickle」化
- 如何在 Flask 應用程式中使用該模型

我們會繼續使用 Notebook 清理資料及訓練模型，不過你可以更進一步，嘗試在實際環境中使用模型：例如在網頁應用程式中使用。

要做到這一點，你需要使用 Flask 建立網頁應用程式。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## 建立應用程式

使用機器學習模型的網頁應用程式有多種建立方式。你的網頁架構可能會影響模型的訓練方式。假設你在一間公司工作，而數據科學團隊已訓練好一個模型，並希望你在應用程式中使用它。

### 注意事項

有不少問題需要考慮：

- **是網頁應用程式還是流動應用程式?** 如果你正在建立流動應用程式，或需要在物聯網情境中使用模型，可以使用 [TensorFlow Lite](https://www.tensorflow.org/lite/) 並在 Android 或 iOS 應用程式中使用該模型。
- **模型會放在哪裏?** 在雲端還是本機？
- **離線支援.** 應用程式是否必須支援離線使用？
- **訓練模型時使用了甚麼技術?** 所選的技術可能會影響你需要使用的工具。
    - **使用 TensorFlow.** 例如，如果你使用 TensorFlow 訓練模型，該生態系統便提供將 TensorFlow 模型轉換成可在網頁應用程式中使用的格式的功能，方法是使用 [TensorFlow.js](https://www.tensorflow.org/js/).
    - **使用 PyTorch.** 如果你使用以下程式庫等工具建立模型： [PyTorch](https://pytorch.org/)，你可以選擇將模型匯出為 [ONNX](https://onnx.ai/) (開放神經網絡交換格式) ，以供可使用 [Onnx Runtime](https://www.onnxruntime.ai/)的 JavaScript 網頁應用程式使用。未來課程會探討如何將此選項用於以 Scikit-learn 訓練的模型。
    - **使用 Lobe.ai 或 Azure Custom Vision.** 如果你使用機器學習軟件即服務 (（Software as a Service）) 系統，例如 [Lobe.ai](https://lobe.ai/) 或 [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) 來訓練模型，這類軟件會提供將模型匯出至多種平台的方法，包括建立專用 API，供網上應用程式在雲端呼叫。

你亦可以建立一個完整的 Flask 網頁應用程式，讓模型直接在網頁瀏覽器中訓練。這也可以在 JavaScript 環境中使用 TensorFlow.js 完成。

就本課程而言，由於我們一直使用 Python Notebook，接下來會探討如何將 Notebook 中訓練好的模型匯出為 Python 網頁應用程式可讀取的格式。

## 工具

這項任務需要兩種工具：Flask 和 Pickle，兩者都在 Python 上執行。

✅ 甚麼是 [Flask](https://palletsprojects.com/p/flask/)？Flask 的創作者將其稱為「微型框架」。它以 Python 和範本引擎提供網頁框架的基本功能，讓你建立網頁。請瀏覽 [這個 Learn 模組](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) 練習使用 Flask 建立應用程式。

✅ 甚麼是 [Pickle](https://docs.python.org/3/library/pickle.html)？Pickle 🥒 是一個 Python 模組，用於序列化和反序列化 Python 物件結構。將模型「pickle」化，即是序列化或扁平化其結構，以便在網頁上使用。請小心：pickle 本身並不安全，因此如果系統提示你「un-pickle」檔案，請格外小心。經 pickle 處理的檔案副檔名為 `.pkl`.

## 練習－清理資料

本課程會使用來自 80,000 宗 UFO 目擊事件的資料，資料由以下機構收集： [NUFORC](https://nuforc.org) (國家 UFO 通報中心)。當中有些 UFO 目擊事件的描述相當有趣，例如：

- **較長的描述範例.** 「一名男子從一道照亮夜間草地的光束中走出，然後跑向德州儀器的停車場。」
- **較短的描述範例.** 「那些燈光追着我們。」

這份 [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) 試算表包含以下欄位： `city`, `state` 以及 `country` 目擊事件發生的地點、物體的 `shape` 以及它的 `latitude` 和 `longitude`.

在本課程附帶的空白 [Notebook](notebook.ipynb) 中：

1. 匯入 `pandas`, `matplotlib`，以及 `numpy` 如同之前的課程一樣，並匯入 ufos 試算表。你可以查看一個範例資料集：

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. 將 ufos 資料轉換成一個欄名重新命名的小型 DataFrame。查看以下欄位的唯一值： `Country` 欄位。

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. 現在，你可以透過移除所有空值，並只匯入持續時間介乎 1 至 60 秒的目擊事件，減少需要處理的資料量：

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. 匯入 Scikit-learn 的 `LabelEncoder` 程式庫，將國家的文字值轉換成數字：

    ✅ LabelEncoder 會按字母順序編碼資料

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    你的資料應該會如下所示：

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## 練習－建立模型

現在可以準備訓練模型，方法是將資料分成訓練組和測試組。

1. 選取三個要用來訓練的特徵作為 X 向量，而 y 向量則是 `Country`。你希望能輸入 `Seconds`, `Latitude` 和 `Longitude` 並取得要回傳的國家 ID。

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. 使用邏輯迴歸訓練模型：

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

準確度不俗 **(約 95%)**, 這並不意外，因為 `Country` 和 `Latitude/Longitude` 彼此相關。

你建立的模型並不算突破性成果，因為你應該能夠根據其 `Country` 和 `Latitude` 推斷出 `Longitude`，但這是很好的練習：嘗試使用你清理及匯出的原始資料來訓練模型，然後在網頁應用程式中使用它。

## 練習－將模型「pickle」化

現在，是時候將你的模型 _pickle_ 化了! 只需幾行程式碼便可完成。模型一旦 _經 pickle 處理_, 便載入經 pickle 處理的模型，並使用包含持續時間、緯度和經度值的範例資料陣列進行測試，

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

模型會回傳 **'3'**, ，即英國的國家代碼。真不可思議! 👽

只載入你自行建立或從可信來源取得的 pickle 檔案：載入 pickle 檔案可能會執行 Python 程式碼。請在與 Flask 相同的 Python 環境中訓練及儲存模型，確保程式庫版本一致。

> **請將此程式保留為本機學習示範.** 應用程式會設定 `debug=False`，但 Flask 內置的開發伺服器仍然只適用於本機練習，而非正式環境。請勿將它公開為服務；如要部署，請遵循 [Flask 正式環境指引](https://flask.palletsprojects.com/en/stable/deploying/).

## 練習－建立 Flask 應用程式

現在，你可以建立 Flask 應用程式來呼叫模型並回傳類似結果，同時令呈現方式更美觀。

1. 首先，建立一個名為 **web-app** 的資料夾，與 _notebook.ipynb_ 檔案放在一起，而你的 _ufo-model.pkl_ 檔案就位於該處。

1. 在該資料夾中再建立三個資料夾： **static**, 並在其中建立一個 **css** 資料夾，以及 **templates**. 現在，你應該會有以下檔案和目錄：

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ 請參閱 solution 資料夾，查看完成後的應用程式

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. 在 _web-app_ 資料夾中，首先要建立的檔案是 **requirements.txt** 檔案。就像 JavaScript 應用程式中的 _package.json_ 一樣，此檔案會列出應用程式所需的相依項目。在 **requirements.txt** 中加入以下內容：

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. 現在，前往 _web-app_:

    ```bash
    cd web-app
    ```

1. 並在終端機中輸入 `pip install`，以安裝 _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. 中列出的程式庫。現在，你可以建立另外三個檔案來完成應用程式：

    1. 在根目錄建立 **app.py** 。
    2. 建立 **index.html** 並放在 _templates_ 目錄中。
    3. 建立 **styles.css** 並放在 _static/css_ 目錄中。

1. 為 _styles.css_ 檔案加入一些樣式：

    ```css
    body {
    	width: 100%;
    	height: 100%;
    	font-family: 'Helvetica';
    	background: black;
    	color: #fff;
    	text-align: center;
    	letter-spacing: 1.4px;
    	font-size: 30px;
    }
    
    input {
    	min-width: 150px;
    }
    
    .grid {
    	width: 300px;
    	border: 1px solid #2d2d2d;
    	display: grid;
    	justify-content: center;
    	margin: 20px auto;
    }
    
    .box {
    	color: #fff;
    	background: #2d2d2d;
    	padding: 12px;
    	display: inline-block;
    }
    ```

1. 接着，編寫 _index.html_ 檔案：

    ```html
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>🛸 UFO Appearance Prediction! 👽</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='css/styles.css') }}">
      </head>
    
      <body>
        <div class="grid">
    
          <div class="box">
    
            <p>According to the number of seconds, latitude and longitude, which country is likely to have reported seeing a UFO?</p>
    
            <form action="{{ url_for('predict')}}" method="post">
              <input type="number" name="seconds" placeholder="Seconds" required="required" min="1" max="60" step="any" />
              <input type="number" name="latitude" placeholder="Latitude" required="required" min="-90" max="90" step="any" />
              <input type="number" name="longitude" placeholder="Longitude" required="required" min="-180" max="180" step="any" />
              <button type="submit" class="btn">Predict country where the UFO is seen</button>
            </form>
    
            <p>{{ prediction_text }}</p>
    
          </div>
    
        </div>
    
      </body>
    </html>
    ```

    看看這個檔案中的範本寫法。留意變數周圍的「mustache」語法，例如應用程式會提供的預測文字： `{{}}`。此外還有一個表單，會將預測結果提交至 `/predict` 路由。

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. 在 `app.py` 中加入：

    ```python
    import math
    import pickle
    from pathlib import Path
    
    import pandas as pd
    from flask import Flask, request, render_template

    app = Flask(__name__)
    
    model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run notebook.ipynb in the directory "
            "above web-app to train and save your own model before starting the app."
        )
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    
    
    @app.route("/")
    def home():
        return render_template("index.html")
    
    
    @app.route("/predict", methods=["POST"])
    def predict():
        fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
        error = (
            "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
            "latitude (-90 to 90), and longitude (-180 to 180)."
        )
        if set(request.form) != set(fields) or any(
            len(request.form.getlist(field)) != 1 for field in fields
        ):
            return render_template("index.html", prediction_text=error), 400

        features = []
        for field, (minimum, maximum) in fields.items():
            try:
                value = float(request.form[field])
            except ValueError:
                return render_template("index.html", prediction_text=error), 400
            if not math.isfinite(value) or not minimum <= value <= maximum:
                return render_template("index.html", prediction_text=error), 400
            features.append(value)

        final_features = pd.DataFrame(
            [features], columns=["Seconds", "Latitude", "Longitude"]
        )
        prediction = model.predict(final_features)
    
        output = prediction[0]
    
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
        return render_template(
            "index.html", prediction_text="Likely country: {}".format(countries[output])
        )
    
    
    if __name__ == "__main__":
        app.run(debug=False)
    ```

    > 💡 提示：此範例請關閉除錯模式。Flask 內置伺服器只適用於本機學習，不適用於正式環境託管。

如果你執行 `python app.py` 或 `python3 app.py` ，網頁伺服器便會在本機啟動，你可以填寫簡短表格，解答你最想知道的問題：UFO 曾在哪裏被目擊。!

在執行之前，先看看 `app.py`:

1. 首先，載入相依項目並啟動應用程式。
1. 接着，匯入模型。
1. 然後，在首頁路由呈現 index.html。

在 `/predict` 路由中，提交表單時會發生幾件事：

1. 應用程式會檢查表單是否為每個指定欄位恰好提供一個值。持續時間必須介乎 1 至 60 秒，與訓練資料一致；緯度必須介乎 -90 至 90 度，而經度必須介乎 -180 至 180 度。接受小數值。若值缺失、多出、重複、不是數字、不是有限數值或超出範圍，系統會附上說明並以 HTTP 狀態碼 `400` (錯誤請求).
1. 回傳表單。有效值會放入只有一列的 DataFrame，其欄名及排列次序與訓練資料相同： `Seconds`, `Latitude`, `Longitude`。表單提交欄位的次序不會改變特徵的含義。
2. 系統會將預測所得的國家代碼轉換成易讀文字，然後把該值傳回 index.html，以便在範本中呈現。

以這種方式使用模型，即配合 Flask 和經 pickle 處理的模型，操作相對簡單。最困難的地方，是理解傳送給模型的資料應採用甚麼格式，才能取得預測結果。這完全取決於模型的訓練方式。這個模型需要按次序輸入三個資料點，才能作出預測。

如要檢查完成後的範例，請在本課程目錄中執行 `python -m unittest discover -s solution/web-app -p test_app.py -v` 。測試會在臨時副本中執行 solution Notebook 的 Python 儲存格、自行產生模型，並檢查有效預測、欄位次序、無效輸入、模型位置及除錯設定。測試不會覆寫你的模型或 Notebook。

在專業環境中，你可以看到，訓練模型的人員與在網頁或流動應用程式中使用模型的人員之間，良好溝通是不可或缺的。就本例而言，只有一個人，就是你!

---

## 🚀 挑戰

與其在筆記本中工作，再將模型匯入 Flask 應用程式! 不妨將筆記本中的 Python 程式碼轉換一下，或許可以在清理好資料後，透過應用程式中名為 `train`。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## 複習及自學

建立可使用機器學習模型的網頁應用程式有很多方法。列出你可以如何使用 JavaScript 或 Python 建立網頁應用程式，以運用機器學習。思考一下架構：模型應留在應用程式中，還是放在雲端？如果選擇後者，你會如何存取模型？繪製一個應用機器學習網頁解決方案的架構模型。

## 作業

[嘗試使用另一個模型](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->