# 建立可使用 ML 模型的網頁應用程式

在本課程中，你將使用一組來自外太空的資料集訓練 ML 模型： _過去一世紀的 UFO 目擊事件_, 資料來源為 NUFORC 的資料庫。

你將學到：

- 如何將訓練好的模型「pickle 化」
- 如何在 Flask 應用程式中使用該模型

我們會繼續使用筆記本來清理資料並訓練模型，但你還可以更進一步，探索如何在「實際環境」中使用模型，也就是在網頁應用程式中使用。

要做到這一點，你需要使用 Flask 建立網頁應用程式。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## 建立應用程式

有許多方法可以建立使用機器學習模型的網頁應用程式。你的網頁架構可能會影響模型的訓練方式。想像你在一家公司工作，資料科學團隊已訓練好一個模型，希望你在應用程式中使用它。

### 考量事項

有許多問題需要先詢問：

- **是網頁應用程式還是行動應用程式?** 如果你要建立行動應用程式，或需要在 IoT 情境中使用模型，可以使用 [TensorFlow Lite](https://www.tensorflow.org/lite/) 並在 Android 或 iOS 應用程式中使用該模型。
- **模型會放在哪裡?** 在雲端還是在本機？
- **離線支援.** 應用程式必須能離線運作嗎？
- **訓練模型時使用了什麼技術?** 所選用的技術可能會影響你需要使用的工具。
    - **使用 TensorFlow.** 例如，如果你使用 TensorFlow 訓練模型，該生態系統便提供將 TensorFlow 模型轉換成可供網頁應用程式使用的功能，方法是使用 [TensorFlow.js](https://www.tensorflow.org/js/).
    - **使用 PyTorch.** 如果你使用像是 [PyTorch](https://pytorch.org/)這類程式庫來建立模型，就可以將模型匯出為 [ONNX](https://onnx.ai/) (開放神經網路交換) 格式，供可使用 [Onnx Runtime](https://www.onnxruntime.ai/)的 JavaScript 網頁應用程式使用。未來課程會介紹如何將這個選項用於以 Scikit-learn 訓練的模型。
    - **使用 Lobe.ai 或 Azure Custom Vision.** 如果你使用 ML SaaS (軟體即服務) 系統來訓練模型，例如 [Lobe.ai](https://lobe.ai/) 或 [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) ，這類軟體會提供將模型匯出至多種平台的方法，包括建立專用 API，讓你的線上應用程式能在雲端向其發出查詢。

你也可以建立完整的 Flask 網頁應用程式，讓它能在網頁瀏覽器中自行訓練模型。在 JavaScript 情境中，也可以使用 TensorFlow.js 達成此目的。

就我們的目的而言，既然我們一直使用以 Python 為基礎的筆記本，接下來就來看看如何從這類筆記本匯出訓練好的模型，並轉換成以 Python 建置的網頁應用程式可讀取的格式。

## 工具

這項任務需要兩個工具：Flask 和 Pickle，兩者都可在 Python 上執行。

✅ 什麼是 [Flask](https://palletsprojects.com/p/flask/)？Flask 的創作者將它定義為「微型架構」，它使用 Python 和範本引擎，提供網頁架構的基本功能，以建立網頁。不妨看看 [這個 Learn 模組](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) 練習使用 Flask 建置應用程式。

✅ 什麼是 [Pickle](https://docs.python.org/3/library/pickle.html)？Pickle 🥒 是 Python 模組，可序列化及還原序列化 Python 物件結構。將模型「pickle 化」時，就是把它的結構序列化或扁平化，以便在網頁上使用。請小心：pickle 本身並不安全，因此若系統提示你「取消 pickle 化」檔案，務必謹慎。pickle 化的檔案副檔名為 `.pkl`.

## 練習 - 清理資料

在本課程中，你會使用來自 80,000 筆 UFO 目擊事件的資料，這些資料由 [NUFORC](https://nuforc.org) (國家 UFO 通報中心)蒐集而來。這些資料包含一些有趣的 UFO 目擊事件描述，例如：

- **較長的範例描述.** 「一名男子從一道照亮夜間草地的光束中現身，接著跑向德州儀器的停車場。」
- **較短的範例描述.** 「那些燈光追著我們跑。」

這份 [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) 試算表包含關於 `city`, `state` 的欄位，以及 `country` 目擊事件發生地點、物體的 `shape` 和 `latitude` 等資訊。 `longitude`.

在本課程附帶的空白 [筆記本](notebook.ipynb) 中：

1. 匯入 `pandas`, `matplotlib`以及 `numpy` ，如同先前課程所做的那樣，並匯入 ufos 試算表。你可以查看範例資料集：

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. 將 ufos 資料轉換成標題更新的小型資料框。檢查 `Country` 欄位中的唯一值。

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. 現在，你可以捨棄任何含有空值的資料，並且只匯入目擊持續時間介於 1 到 60 秒的資料，以減少需要處理的資料量：

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. 匯入 Scikit-learn 的 `LabelEncoder` 程式庫，將國家/地區的文字值轉換成數字：

    ✅ LabelEncoder 會依字母順序編碼資料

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

## 練習 - 建立模型

現在，你可以將資料分成訓練組和測試組，準備訓練模型。

1. 選取要用來訓練的三個特徵作為 X 向量，而 y 向量則會是 `Country`。你會希望能輸入 `Seconds`, `Latitude` 和 `Longitude` ，並取得要回傳的國家/地區 ID。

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

準確率還不錯 **(大約 95%)**, 這並不令人意外，因為 `Country` 和 `Latitude/Longitude` 彼此相關。

你建立的模型並沒有多麼突破性，因為你應該可以從 `Country` 的 `Latitude` 和 `Longitude`推斷出它，但這是個很好的練習：從清理後的原始資料開始訓練模型、匯出模型，然後在網頁應用程式中使用。

## 練習 - 將模型「pickle 化」

現在，是時候將模型 _pickle 化_ 了! 只需幾行程式碼就能做到。模型一旦 _完成 pickle 化_, ，就載入 pickle 化的模型，並使用包含秒數、緯度和經度值的範例資料陣列測試它，

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

模型會回傳 **'3'**, ，也就是英國的國家/地區代碼。真不可思議! 👽

只載入由你自行建立或從可信來源取得的 pickle 檔案：載入 pickle 檔案可能會執行 Python 程式碼。請在執行 Flask 的相同 Python 環境中訓練並儲存模型，確保程式庫版本一致。

> **請將此範例維持為本機學習示範.** 應用程式會設定 `debug=False`，但 Flask 內建的開發伺服器仍是供本機練習使用，不適合用於正式環境。請勿將它公開為服務；若要部署，請遵循 [Flask 正式環境指南](https://flask.palletsprojects.com/en/stable/deploying/).

## 練習 - 建立 Flask 應用程式

現在，你可以建立 Flask 應用程式來呼叫模型並傳回類似結果，同時讓畫面更加美觀。

1. 首先，建立一個名為 **web-app** 的資料夾，並放在 _notebook.ipynb_ 檔案所在位置旁邊，你的 _ufo-model.pkl_ 檔案也在該處。

1. 在該資料夾中再建立三個資料夾： **static**, 其中再建立一個名為 **css** 的資料夾，並建立 **templates**. 資料夾。現在，你應該會有下列檔案和目錄：

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ 請參考 solution 資料夾，查看完成的應用程式

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. 要在 _web-app_ 資料夾中建立的第一個檔案是 **requirements.txt** 檔案。就像 JavaScript 應用程式中的 _package.json_ 一樣，這個檔案會列出應用程式所需的相依套件。在 **requirements.txt** 中加入以下幾行：

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. 接著，移至 _web-app_:

    ```bash
    cd web-app
    ```

1. 並執行這個檔案。 `pip install`在終端機中輸入 _，安裝_:

    ```bash
    pip install -r requirements.txt
    ```

1. requirements.txt

    1. 中列出的程式庫。 **現在，你已準備好再建立三個檔案來完成應用程式：** 在根目錄中建立
    2. app.py **。** 建立 _index.html_ 檔案，放在
    3. templates **目錄中。** 建立 _styles.css/檔案，放在_ static

1. css _目錄中。_ 為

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

1. styles.css _檔案加入一些樣式：_ 接著，完成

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

    index.html `{{}}`檔案： `/predict` 請看看這個檔案中的範本寫法。留意變數周圍的「mustache」語法，這些變數會由應用程式提供，例如預測文字：

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. 。此外還有一個表單，會將預測結果 POST 至 `app.py` 路由。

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

    > 在

中加入： `python app.py` 💡 提示：此範例請關閉偵錯模式。Flask 內建伺服器供本機學習使用，不適合用於正式環境託管。 `python3 app.py` 如果你執行!

或 `app.py`:

1. ，網頁伺服器就會在本機啟動，你可以填寫簡短表單，解答你心中關於 UFO 曾在哪裡被目擊的疑問
1. 在開始之前，先看看
1. 的各個部分

首先，會載入相依套件並啟動應用程式。 `/predict` 接著，匯入模型。

1. 然後，在首頁路由上轉譯 index.html。 `400` (在).
1. 路由中，提交表單時會發生幾件事： `Seconds`, `Latitude`, `Longitude`應用程式會檢查表單是否恰好包含每個指定欄位的一個值。秒數必須介於 1 到 60，與訓練資料相符；緯度必須介於 -90 到 90 度，經度則必須介於 -180 到 180 度。可接受小數值。若有值遺漏、多出、重複、非數字、非有限值或超出範圍，系統會附上說明並以 HTTP 狀態碼
2. 錯誤的要求

傳回表單。

有效值會放入單列 DataFrame，並使用與訓練資料相同的欄位名稱和順序： `python -m unittest discover -s solution/web-app -p test_app.py -v` 。提交表單時的欄位順序不會改變特徵的意義。

系統會將預測國家/地區代碼重新轉換為可讀文字，並將該值傳回 index.html，以便在範本中呈現。!

---

## 使用 Flask 和 pickle 化模型來使用模型，相對來說很簡單。最困難的是了解必須傳送給模型的資料形狀，才能取得預測結果。這完全取決於模型的訓練方式。這個模型需要依序輸入三個資料點，才能產生預測結果。完成範例請在本課程目錄中執行

除了在筆記本中操作並將模型匯入 Flask 應用程式之外，你也可以直接在 Flask 應用程式中訓練模型! 試著將筆記本中的 Python 程式碼（例如在清理好資料之後）轉換一下，讓應用程式能在名為 `train`的路由中訓練模型。採用這種方法有什麼優缺點？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## 複習與自學

建置可使用機器學習模型的網頁應用程式有許多方法。列出你可以使用 JavaScript 或 Python 建置網頁應用程式，以運用機器學習的方法。請考量架構：模型應該留在應用程式中，還是放在雲端？如果放在雲端，要如何存取？請繪製一個應用機器學習網頁解決方案的架構圖。

## 作業

[試試不同的模型](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->