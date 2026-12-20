# 料理レコメンダーWebアプリを作成する

このレッスンでは、これまでのレッスンで学んだ手法と、このシリーズで一貫して使用してきたおいしい料理のデータセットを使って、分類モデルを作成します。さらに、保存したモデルを使用する小さなWebアプリを作成し、OnnxのWebランタイムを活用します。

機械学習の最も実用的で役立つ活用方法の1つはレコメンデーションシステムの構築です。今日はその第一歩を踏み出しましょう!

[![このWebアプリをご紹介します](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 上の画像をクリックして動画をご覧ください：Jen Looperが分類済みの料理データを使ってWebアプリを作成します

## [レッスン前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/25)

このレッスンでは、次のことを学びます：

- モデルを作成し、Onnxモデルとして保存する方法
- Netronを使ってモデルを調べる方法
- 推論のためにWebアプリでモデルを使う方法

## モデルを作成する

応用機械学習システムの構築は、ビジネスシステムでこうしたテクノロジーを活用するうえで重要です。Webアプリケーション内でモデルを使用でき、 (必要に応じてオフライン環境でも利用できます。) そのためにはOnnxを使用します。

以前の [レッスン](../../3-Web-App/1-Web-App/README.md)では、UFO目撃情報に関する回帰モデルを作成し、「pickle化」して、Flaskアプリで使用しました。このアーキテクチャを知っておくことは非常に役立ちますが、これはフルスタックのPythonアプリです。要件によっては、JavaScriptアプリケーションを使う必要があるかもしれません。 

このレッスンでは、推論を行う基本的なJavaScriptベースのシステムを作成できます。ただし、その前にモデルをトレーニングし、Onnxで使えるように変換する必要があります。

## 演習 - 分類モデルをトレーニングする

まず、使用したきれいな料理データセットを使って分類モデルをトレーニングします。 

1. 最初に、便利なライブラリをインポートします：

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    変換には「[skl2onnx](https://onnx.ai/sklearn-onnx/)」が必要です。Scikit-learnモデルをOnnx形式に変換するのに役立ちます。

1. 次に、これまでのレッスンと同じように、CSVファイルを読み込んでデータを扱います。使用するのは `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. 最初の不要な2列を削除し、残りのデータを「X」として保存します：

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. ラベルを「y」として保存します：

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### トレーニングを開始する

精度の高い「SVC」ライブラリを使用します。

1. Scikit-learnから適切なライブラリをインポートします：

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. クラスの比率を保ちながらトレーニングセットとテストセットに分割し、その後、トレーニングセットのみを調整します：

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    分割する前にSMOTEを適用すると、情報漏洩が起こり、評価スコアが実際より高くなる可能性があります。テストセットは変更せず、元のレシピのみを自然なクラス分布で含めるようにしてください。

1. 前のレッスンと同じように、SVC分類モデルを作成します：

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. 次に、モデルをテストします。呼び出すのは `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. 分類レポートを出力して、モデルの品質を確認します：

    ```python
    print(classification_report(y_test,y_pred))
    ```

    元のテストレシピでのレポート例を次に示します (結果はライブラリのバージョンによって異なる場合があります):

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

### モデルをOnnxに変換する

適切なTensorの数を指定して変換してください。このデータセットには380個の材料が含まれているため、その数を `FloatTensorType`:

1. Tensorの数を380に指定して変換します。

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onxを作成し、ファイルとして保存します **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > なお、変換スクリプトでは [options](https://onnx.ai/sklearn-onnx/parameterized.html) を指定できます。この例では、「nocl」をTrueに、「zipmap」をFalseに設定しました。これは分類モデルなので、辞書のリストを生成するZipMapを削除することもできます (必要ありません). `nocl` は、クラス情報をモデルに含めることを指します。設定を変更してモデルのサイズを小さくしましょう `nocl` を「True」に設定します。 

ノートブック全体を実行すると、Onnxモデルが作成され、このフォルダーに保存されます。

## モデルを確認する

OnnxモデルはVisual Studio Codeではあまり見やすくありませんが、モデルが正しく構築されているか確認するために多くの研究者が使っている、モデルを可視化する優れた無料ソフトウェアがあります。ダウンロードするのは [Netron](https://github.com/lutzroeder/Netron) です。model.onnxファイルを開くと、380個の入力と分類器を備えたシンプルなモデルを可視化して確認できます：

![Netronの表示](../../../../translated_images/ja/netron.a05f39410211915e.webp)

Netronはモデルの表示に便利なツールです。

これで、この便利なモデルをWebアプリで使う準備ができました。冷蔵庫を開けて、残り物の材料をどのように組み合わせれば、モデルが判定する特定の料理を作れるのか考えるときに役立つアプリを作りましょう。

## レコメンダーWebアプリケーションを作成する

モデルはWebアプリで直接使用できます。このアーキテクチャなら、必要に応じてローカル環境やオフラインでも実行できます。まず、 `index.html` ファイルを、 `model.onnx` を保存したフォルダーに作成します。

1. このファイル _index.html_, に、次のマークアップを追加します：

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

1. 次に、 `body` タグ内で、材料を表すチェックボックスのリストを表示するためのマークアップを少し追加します：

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

    各チェックボックスには値が設定されていることに注目してください。これは、データセット内でその材料が見つかる位置を表します。たとえば、このアルファベット順のリストでAppleは5番目の列にあるため、0から数えると値は「4」です。材料のインデックスを調べるには、 [材料のスプレッドシート](../../../../4-Classification/data/ingredient_indexes.csv) を参照してください。

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. まず、 [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtimeを使うと、最適化機能や利用用APIを備えた幅広いハードウェアプラットフォームで、Onnxモデルを実行できます。

1. Runtimeを準備したら、次のように呼び出せます：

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

このコードでは、いくつかの処理を行っています：

1. 380個の候補値からなる配列を作成しました。 (1または0) を、材料のチェックボックスが選択されているかどうかに応じて設定し、推論のためにモデルへ送信します。
2. チェックボックスの配列を作成し、チェックされているかどうかを判定する方法を用意しました。 `init` アプリケーションの起動時に呼び出される関数内で、チェックボックスが選択されると、 `ingredients` 配列が選択された材料を反映するように変更されます。
3. を作成し、 `testCheckboxes` いずれかのチェックボックスが選択されているかどうかを確認する関数を作りました。
4. ボタンが押されたときに `startInference` 関数を使い、チェックボックスが1つでも選択されていれば推論を開始します。
5. 推論処理には次の内容が含まれます：
   1. モデルを非同期で読み込む設定
   2. モデルに送信するTensor構造の作成
   3. 作成した `float_input` 入力を反映する「feeds」の作成 (名前はNetronで確認できます)
   4. これらの「feeds」をモデルに送信し、応答を待つ

## アプリケーションをテストする

index.htmlファイルがあるフォルダーで、Visual Studio Codeのターミナルを開きます。 [http-server](https://www.npmjs.com/package/http-server) がグローバルにインストールされていることを確認し、プロンプトで `http-server` と入力します。localhostが開き、Webアプリを表示できます。さまざまな材料を使って、おすすめされる料理を確認してください：

![材料を使ったWebアプリ](../../../../translated_images/ja/web-app.4c76450cabe20036.webp)

おめでとうございます。いくつかの入力欄を備えた「レコメンデーション」Webアプリを作成できました。このシステムをさらに発展させてみましょう!
## 🚀チャレンジ

Webアプリはとてもシンプルなので、 [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) データに含まれる材料とそのインデックスを使って、さらに機能を追加しましょう。特定の国の料理を作るには、どのような風味の組み合わせがよいでしょうか？

## [レッスン後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## 復習と自主学習

このレッスンでは、食材のレコメンデーションシステムを作る有用性に少し触れただけですが、この機械学習の応用分野には豊富な事例があります。こうしたシステムの構築方法について、さらに読んでみましょう：

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## 課題 

[新しいレコメンダーを作成する](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->