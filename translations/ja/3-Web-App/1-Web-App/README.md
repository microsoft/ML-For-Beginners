# MLモデルを使用するWebアプリを作る

このレッスンでは、ひと味違うデータセットを使ってMLモデルをトレーニングします。 _過去1世紀にわたるUFO目撃情報_, NUFORCのデータベースから取得したものです。

学習内容：

- トレーニング済みモデルを「pickle化」する方法
- Flaskアプリでそのモデルを使う方法

これまでと同様にノートブックを使ってデータをクリーンアップし、モデルをトレーニングします。さらに一歩進んで、いわば「実環境」でモデルを使う方法、つまりWebアプリで使う方法を探ってみましょう。

そのためには、Flaskを使ってWebアプリを作る必要があります。

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## アプリを作る

機械学習モデルを利用するWebアプリを作る方法はいくつかあります。Webアプリのアーキテクチャによって、モデルのトレーニング方法が変わることもあります。データサイエンスチームがトレーニングしたモデルを、あなたがアプリで使うことになった状況を想像してみてください。

### 検討事項

考えるべき質問はたくさんあります。

- **Webアプリですか、それともモバイルアプリですか?** モバイルアプリを作る場合や、IoT環境でモデルを使う必要がある場合は、 [TensorFlow Lite](https://www.tensorflow.org/lite/) を使って、AndroidアプリやiOSアプリでモデルを利用できます。
- **モデルはどこに置きますか?** クラウドですか、それともローカルですか？
- **オフライン対応.** アプリはオフラインで動作する必要がありますか？
- **モデルのトレーニングにはどの技術が使われましたか?** 選択した技術によって、必要なツールが変わることがあります。
    - **TensorFlowを使う場合.** たとえばTensorFlowを使ってモデルをトレーニングしている場合、そのエコシステムには、TensorFlowモデルをWebアプリで使えるように変換する機能があり、 [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorchを使う場合.** 次のようなライブラリを使ってモデルを作る場合、 [PyTorch](https://pytorch.org/)、モデルを [ONNX](https://onnx.ai/) (Open Neural Network Exchange) 形式でエクスポートし、 [Onnx Runtime](https://www.onnxruntime.ai/)を使うJavaScriptのWebアプリで利用できます。この方法は、Scikit-learnでトレーニングしたモデルを使う今後のレッスンで取り上げます。
    - **Lobe.aiまたはAzure Custom Visionを使う場合.** ML SaaS（ (Software as a Service) ）システム、たとえば [Lobe.ai](https://lobe.ai/) や [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) を使ってモデルをトレーニングする場合、この種のソフトウェアでは、さまざまなプラットフォーム向けにモデルをエクスポートできます。オンラインアプリケーションからクラウド上で呼び出す専用APIを作ることもできます。

モデル自体をWebブラウザーでトレーニングできる、FlaskのWebアプリ全体を作ることもできます。JavaScript環境でTensorFlow.jsを使って実現することも可能です。

ここではPythonベースのノートブックを使ってきたので、トレーニング済みモデルをノートブックからエクスポートし、Pythonで作ったWebアプリから読み込める形式にする手順を見ていきましょう。

## ツール

この課題では、Pythonで動作するFlaskとPickleの2つのツールを使います。

✅ Flaskとは [Flask](https://palletsprojects.com/p/flask/)でしょうか？開発者が「マイクロフレームワーク」と呼ぶFlaskは、Pythonとテンプレートエンジンを使ってWebページを作るための、Webフレームワークの基本機能を備えています。 [こちらのLearnモジュール](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) で、Flaskを使った開発を練習してみましょう。

✅ Pickleとは [Pickle](https://docs.python.org/3/library/pickle.html)でしょうか？Pickle 🥒は、Pythonオブジェクトの構造をシリアル化・逆シリアル化するPythonモジュールです。モデルを「pickle化」すると、その構造をシリアル化、つまり平坦化してWeb上で使えるようにします。注意してください。pickleは本質的に安全ではないため、ファイルを「un-pickle」するよう求められた場合は慎重に扱いましょう。pickle化されたファイルの拡張子は `.pkl`.

## 演習 - データをクリーンアップする

このレッスンでは、 [NUFORC](https://nuforc.org) (The National UFO Reporting Center)が収集した8万件のUFO目撃情報のデータを使います。このデータには、たとえば次のような興味深い目撃情報の記述が含まれています。

- **長い記述の例.** 「夜、草地を照らす光の中から男性が現れ、Texas Instrumentsの駐車場に向かって走っていく。」
- **短い記述の例.** 「光が私たちを追いかけてきた。」

「 [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) 」スプレッドシートには、目撃情報に関する列が含まれています。 `city`, `state` および `country` 目撃された場所、物体の `shape` 、およびその `latitude` と `longitude`.

空欄の [ノートブック](notebook.ipynb) は、このレッスンに含まれています。

1. インポート `pandas`, `matplotlib`、および `numpy` 前のレッスンで行ったように、ufosスプレッドシートを読み込みます。サンプルデータセットも確認できます。

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufosデータを、新しい列名を付けた小さなデータフレームに変換します。 `Country` フィールドの一意な値を確認します。

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. 次に、null値を削除し、目撃時間が1～60秒のデータだけを読み込むことで、処理するデータ量を減らせます。

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learnの `LabelEncoder` ライブラリをインポートして、国名のテキスト値を数値に変換します。

    ✅ LabelEncoderはデータをアルファベット順にエンコードします

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    データは次のようになります。

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## 演習 - モデルを作る

データをトレーニング用とテスト用に分けて、モデルをトレーニングする準備をしましょう。

1. トレーニングに使う3つの特徴量をXベクトルとして選び、yベクトルには `Country`を設定します。入力できるようにしたいのは `Seconds`, `Latitude` および `Longitude` で、国IDを返すようにします。

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. ロジスティック回帰を使ってモデルをトレーニングします。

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

精度は悪くありません **(約95%)**, 予想どおり、 `Country` と `Latitude/Longitude` には相関があるためです。

作成したモデルは、あまり画期的なものではありません。というのも、 `Country` はその `Latitude` と `Longitude`から推測できるはずだからです。ただし、クリーンアップしてエクスポートした生データからモデルをトレーニングし、Webアプリで使ってみるのはよい練習になります。

## 演習 - モデルを「pickle化」する

では、モデルを _pickle化_ する段階です。! 数行のコードで実行できます。モデルを _pickle化_, したら、pickle化したモデルを読み込み、秒数、緯度、経度の値を含むサンプルデータ配列に対してテストします。

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

モデルは **'3'**, を返します。これは英国の国コードです。驚きですね！👽! 👽

自分で作成したか、信頼できる入手先から取得したpickleファイルだけを読み込んでください。pickleの読み込みによってPythonコードが実行される可能性があります。ライブラリのバージョンを一致させるため、Flaskで使うものと同じPython環境でモデルをトレーニングして保存してください。

> **これはローカルで学ぶためのデモとして使ってください.** アプリでは `debug=False`が設定されていますが、Flask組み込みの開発サーバーはローカルでの練習用であり、本番環境向けではありません。公開サービスとして外部に公開しないでください。デプロイする場合は、 [Flaskの本番環境向けガイダンス](https://flask.palletsprojects.com/en/stable/deploying/).

## 演習 - Flaskアプリを作る

次に、モデルを呼び出して同様の結果を返すFlaskアプリを作ります。見た目も少し整えてみましょう。

1. まず、 **web-app** というフォルダーを、 _notebook.ipynb_ ファイルと _ufo-model.pkl_ ファイルがある場所の隣に作成します。

1. そのフォルダーの中に、さらに3つのフォルダーを作成します。 **static**, というフォルダーの中に **css** フォルダーを作り、さらに **templates**. 次のようなファイルとディレクトリ構成になります。

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ 完成したアプリの構成は、solutionフォルダーを参照してください

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. 最初に作成するファイルは、 _web-app_ フォルダー内の **requirements.txt** ファイルです。JavaScriptアプリの _package.json_ と同様に、このファイルにはアプリが必要とする依存関係を記載します。 **requirements.txt** に次の行を追加します。

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. 次に、 _web-app_:

    ```bash
    cd web-app
    ```

1. に移動して、ターミナルで `pip install`と入力し、 _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. に記載されたライブラリをインストールします。これで、アプリを完成させるためのファイルをあと3つ作る準備ができました。

    1. 作成します **app.py** をルートディレクトリに作成します。
    2. 作成します **index.html** を _templates_ ディレクトリに作成します。
    3. 作成します **styles.css** を _static/css_ ディレクトリに作成します。

1. 次に、 _styles.css_ ファイルにいくつかスタイルを追加します。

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

1. 続いて、 _index.html_ ファイルを作成します。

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

    このファイルのテンプレートを見てください。予測テキストなど、アプリから渡される変数の周りに「mustache」構文が使われていることに注目してください。 `{{}}`。また、予測結果を送信するフォームがあり、送信先は `/predict` ルートです。

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. では、 `app.py` 次の内容を追加します。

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

    > 💡 ヒント：この例ではデバッグモードをオフにしてください。Flask組み込みサーバーはローカルでの学習用であり、本番環境でのホスティングには適していません。

を実行するか、 `python app.py` または `python3 app.py` を実行すると、Webサーバーがローカルで起動します。短いフォームに入力すれば、UFOがどこで目撃されたかという疑問への答えが得られます。!

その前に、 `app.py`:

1. まず、依存関係が読み込まれ、アプリが起動します。
1. 次に、モデルがインポートされます。
1. 続いて、ホームルートでindex.htmlがレンダリングされます。

フォームが送信されると、 `/predict` ルートではいくつかの処理が行われます。

1. アプリは、フォームに名前付きフィールドごとの値が1つだけ含まれていることを確認します。秒数はトレーニングデータに合わせて1～60の範囲、緯度は-90～90度、経度は-180～180度である必要があります。小数値も使用できます。値が欠落している、余分な値がある、同じ値が繰り返されている、数値でない、有限値でない、または範囲外の場合は、説明とHTTPステータス `400` (bad request).
1. を付けてフォームを返します。有効な値は、トレーニングデータと同じ列名・列順を持つ1行のDataFrameに格納されます。 `Seconds`, `Latitude`, `Longitude`。フォームの送信順序によって特徴量の意味が変わることはありません。
2. 表示する国名は、予測された国コードから読みやすいテキストに変換され、テンプレートでレンダリングできるようindex.htmlに返されます。

Flaskとpickle化したモデルを使うこの方法は、比較的簡単です。最も難しいのは、予測を得るためにモデルへ送るデータの形を理解することです。それはモデルのトレーニング方法によって異なります。このモデルの場合、予測を得るには3つのデータポイントを順に入力する必要があります。

完成した例を確認するには、このレッスンのディレクトリから `python -m unittest discover -s solution/web-app -p test_app.py -v` を実行します。テストでは、ソリューションのノートブックにあるPythonセルを一時コピー内で実行し、独自にモデルを生成して、有効な予測、フィールドの順序、無効な入力、モデルの場所、デバッグ設定を確認します。既存のモデルやノートブックが上書きされることはありません。

実務では、モデルをトレーニングする人と、Webアプリやモバイルアプリでモデルを利用する人との間で、適切なコミュニケーションが必要だとわかります。今回は一人、つまりあなたがその両方を担当します!

---

## 🚀 チャレンジ

ノートブックで作業してからモデルをFlaskアプリにインポートする代わりに、Flaskアプリ内でモデルを直接学習させることもできます! データをクリーンアップした後などに、ノートブック内のPythonコードを変換して、アプリ内からモデルを学習させるルート名を「 `train`」としてみてください。この方法の長所と短所は何でしょうか？

## [講義後の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## 復習と自主学習

機械学習モデルを利用するWebアプリを構築する方法はたくさんあります。機械学習を活用するWebアプリを構築するために、JavaScriptやPythonを使ってどのような方法があるか、リストを作成してください。アーキテクチャについて考えてみましょう。モデルはアプリ内に置くべきでしょうか、それともクラウド上で動かすべきでしょうか？後者の場合、どのようにアクセスしますか？実用的な機械学習Webソリューションのアーキテクチャモデルを図に描いてください。

## 課題

[別のモデルを試してみる](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->