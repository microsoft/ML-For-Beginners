# PythonとScikit-learnで回帰モデルを始めよう

![スケッチノートで見る回帰の概要](../../../../translated_images/ja/ml-regression.4e4f70e3b3ed446e.webp)

> スケッチノート： [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [講義前の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [このレッスンはRでも受講できます!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## はじめに

この4つのレッスンでは、回帰モデルの構築方法を学びます。回帰モデルが何に使われるのかは、後ほど説明します。まず始める前に、必要なツールが揃っていることを確認してください!

このレッスンでは、次のことを学びます。

- コンピューターをローカルでの機械学習タスク用に設定する。
- Jupyter Notebookを使う。
- インストールを含め、Scikit-learnを使う。
- 実践的な演習を通じて線形回帰を試す。

## インストールと設定

[![ML for beginners - 機械学習モデルの構築に向けてツールを準備しよう](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 上の画像をクリックすると、機械学習用にコンピューターを設定する手順を紹介する短い動画を見られます。

1. **Pythonをインストールする**. 次のことを確認してください： [Python](https://www.python.org/downloads/) がコンピューターにインストールされていること。Pythonは、データサイエンスや機械学習のさまざまなタスクで使います。ほとんどのコンピューターには、すでにPythonがインストールされています。手順に沿って設定するには、次の [Visual Studio Code用Pythonチュートリアル](https://code.visualstudio.com/docs/python/python-tutorial).

   ただし、Pythonの用途によっては、ソフトウェアの特定のバージョンが必要な場合もあれば、別のバージョンが必要な場合もあります。そのため、 [仮想環境](https://docs.python.org/3/library/venv.html).

2. **Visual Studio Codeをインストールする**. Visual Studio Codeがコンピューターにインストールされていることを確認してください。基本的なインストールについては、次の手順に従って [Visual Studio Codeをインストール](https://code.visualstudio.com/) してください。このコースではVisual Studio CodeでPythonを使うので、 [Visual Studio CodeでPythonを使う方法](https://code.visualstudio.com/docs/python/python-tutorial).

   > 次のコレクションに取り組んで、Pythonに慣れましょう： [学習モジュール](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Visual Studio CodeでPythonをセットアップ](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 上の画像をクリックすると、VS CodeでPythonを使う方法を紹介する動画を見られます。

3. **Scikit-learnをインストールする**, 次の手順に従って [この手順](https://scikit-learn.org/stable/install.html)を実行してください。Python 3を使う必要があるため、仮想環境の使用をおすすめします。なお、このライブラリをM1 Macにインストールする場合は、上記のリンク先に特別な手順があります。

1. **Jupyter Notebookをインストールする**. 次のものを [インストールする必要があります：Jupyterパッケージ](https://pypi.org/project/jupyter/).

## 機械学習の開発環境

ここでは <strong>ノートブック</strong> を使ってPythonコードを開発し、機械学習モデルを作成します。この形式のファイルはデータサイエンティストによく使われるツールで、ファイルの末尾、つまり拡張子で識別できます `.ipynb`.

ノートブックは、開発者がコードを書くだけでなく、コードに関するメモやドキュメントも追加できる対話型の環境です。実験や研究を目的としたプロジェクトで非常に役立ちます。

[![ML for beginners - 回帰モデルの構築を始めるためにJupyter Notebookをセットアップしよう](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 上の画像をクリックすると、この演習の手順を紹介する短い動画を見られます。

### 演習 - ノートブックを使う

このフォルダーには、次のファイルがあります： _notebook.ipynb_.

1. 開きます _notebook.ipynb_ をVisual Studio Codeで開きます。

   Python 3以降を使うJupyterサーバーが起動します。ノートブックには、 `run`したり、コードを記述したりできる領域があります。再生ボタンのようなアイコンを選択すると、コードブロックを実行できます。

1. アイコンを選択して `md` 少しMarkdownを追加し、次のテキストを入力します： **# ノートブックへようこそ**.

   次に、Pythonコードを追加します。

1. 次のように入力します： **print('hello notebook')** をコードブロックに入力します。
1. 矢印を選択してコードを実行します。

   次の文が出力されます。

    ```output
    hello notebook
    ```

![ノートブックを開いた状態のVS Code](../../../../translated_images/ja/notebook.4a3ee31f396b8832.webp)

コードにコメントを挟むことで、ノートブックに説明を加えられます。

✅ Web開発者とデータサイエンティストでは、作業環境がどれほど違うか、少し考えてみましょう。

## Scikit-learnを使い始める

Pythonをローカル環境にセットアップし、Jupyter Notebookにも慣れたところで、Scikit-learnにも同じように慣れていきましょう (発音は `sci` と同じ `science`)。Scikit-learnは、機械学習タスクに取り組むための [充実したAPI](https://scikit-learn.org/stable/modules/classes.html#api-ref) を提供しています。

公式 [Webサイト](https://scikit-learn.org/stable/getting_started.html)には、「Scikit-learnは、教師あり学習と教師なし学習に対応したオープンソースの機械学習ライブラリです。モデルの適合、データの前処理、モデルの選択と評価のためのさまざまなツールのほか、多くのユーティリティも提供しています」とあります。

このコースでは、Scikit-learnなどのツールを使って機械学習モデルを構築し、いわゆる「従来型の機械学習」タスクに取り組みます。ニューラルネットワークとディープラーニングは、今後公開予定の「AI for Beginners」カリキュラムで詳しく扱うため、意図的に対象から外しています。

Scikit-learnを使うと、モデルを簡単に構築し、利用に向けて評価できます。主に数値データを扱うことを目的としており、学習用にすぐ使えるデータセットがいくつか含まれています。また、学習者が試せる事前構築済みのモデルも用意されています。Scikit-learnで最初の機械学習モデルを作るために、パッケージ済みのデータを読み込み、組み込みの推定器を使う手順を、基本的なデータを使って試してみましょう。

## 演習 - 初めてのScikit-learnノートブック

> このチュートリアルは、次の [線形回帰の例](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) を参考にしています（Scikit-learnのWebサイト）。


[![ML for beginners - Pythonで初めての線形回帰プロジェクト](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 上の画像をクリックすると、この演習の手順を紹介する短い動画を見られます。

このレッスンに付属する _notebook.ipynb_ ファイルで、「ゴミ箱」アイコンを押してすべてのセルを削除してください。

このセクションでは、学習用にScikit-learnに組み込まれている、糖尿病に関する小さなデータセットを扱います。糖尿病患者に対する治療法を試すとしましょう。機械学習モデルを使えば、複数の変数の組み合わせに基づいて、どの患者が治療によりよく反応するかを判断できるかもしれません。非常に基本的な回帰モデルでも、可視化すると、臨床試験の計画に役立つ変数に関する情報を示せる場合があります。

✅ 回帰にはさまざまな手法があり、どれを選ぶかは、何を知りたいかによって異なります。ある年齢の人の予測身長を知りたい場合は、 <strong>数値</strong>. を求めるため、線形回帰を使います。一方、ある料理の種類をヴィーガン向けとみなすべきかどうかを知りたい場合は、 <strong>カテゴリの分類</strong> を求めるため、ロジスティック回帰を使います。ロジスティック回帰については、後ほど詳しく学びます。データからどのような問いを立てられるか、そしてどの手法がより適切かを少し考えてみましょう。

それでは、このタスクを始めましょう。

### ライブラリをインポートする

このタスクでは、次のライブラリをインポートします。

- **matplotlib**. これは便利な [グラフ作成ツール](https://matplotlib.org/) で、折れ線グラフの作成に使います。
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) は、Pythonで数値データを扱うのに便利なライブラリです。
- **sklearn**. これは [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) ライブラリです。

タスクに役立つライブラリをいくつかインポートします。

1. 次のコードを入力して、インポートを追加します。

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   上のコードでは、次のものをインポートしています： `matplotlib`, `numpy` そして、次のものをインポートしています： `datasets`, `linear_model` および `model_selection` から `sklearn`. `model_selection` は、データを訓練セットとテストセットに分割するために使います。

### 糖尿病データセット

組み込みの [糖尿病データセット](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) には、糖尿病に関する442個のデータサンプルと10個の特徴量変数が含まれており、次のような変数があります。

- age：年齢（年）
- bmi：体格指数
- bp：平均血圧
- s1 tc：T細胞 (白血球の一種)

✅ このデータセットには、糖尿病研究で重要な特徴量変数として「sex」が含まれています。多くの医療データセットには、このような二値分類が含まれています。このような分類によって、特定の集団が治療の対象から除外される可能性があることについて、少し考えてみましょう。

それでは、Xデータとyデータを読み込みます。

> 🎓 忘れないでください。これは教師あり学習なので、名前付きの「y」ターゲットが必要です。

新しいコードセルで、次を呼び出して糖尿病データセットを読み込みます： `load_diabetes()`。入力の `return_X_y=True` は、 `X` がデータ行列であり、 `y` が回帰のターゲットであることを示します。

1. データ行列の形状と最初の要素を表示するprintコマンドを追加します。

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    戻り値はタプルです。このコードでは、タプルの最初の2つの値を `X` と `y` にそれぞれ代入しています。詳しくは [タプルについて](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ データと回帰ターゲットの関係について少し考えてみましょう。線形回帰では、特徴量Xとターゲット変数yの関係を予測します。ドキュメントで糖尿病データセットの [ターゲット](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) を見つけられますか？そのターゲットを踏まえると、このデータセットは何を示しているのでしょうか？

2. 次に、データセットの3列目を選択して、その一部をプロットします。次の `:` 演算子を使ってすべての行を選び、続けてインデックス (2)で3列目を選択できます。また、プロットに必要な2次元配列にするには、 `reshape(n_rows, n_columns)`を使ってデータを整形できます。パラメーターのいずれかに-1を指定すると、対応する次元が自動的に計算されます。

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ 必要に応じて、データを出力して形状を確認しましょう。

3. プロットするデータが用意できたので、このデータセットの数値の間に、機械が論理的な境界を見つけられるか確認できます。そのためには、データの (X) とターゲットの (y) の両方を、テストセットと訓練セットに分割する必要があります。Scikit-learnでは、これを簡単に行えます。指定した位置でテストデータを分割できます。

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. これでモデルを訓練する準備ができました! 線形回帰モデルを読み込み、Xとyの訓練セットを使って、次の関数で訓練します： `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` は、TensorFlowなど多くの機械学習ライブラリで使われている関数です

5. 次に、テストデータを使い、次の関数で予測を作成します： `predict()`。これはデータ群の間に線を描くために使います

    ```python
    y_pred = model.predict(X_test)
    ```

6. それでは、データをプロットしてみましょう。このタスクにはMatplotlibがとても便利です。Xとyのテストデータすべてを散布図にし、予測値を使って、モデルが分けたデータ群の間の最適な位置に線を描きます。

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![糖尿病に関するデータ点を示す散布図](../../../../translated_images/ja/scatterplot.ad8b356bcbb33be6.webp)

   ✅ ここで何が起きているか少し考えてみましょう。たくさんの小さなデータ点を通る直線がありますが、この線は具体的に何をしているのでしょうか。この線を使って、まだ見ていない新しいデータ点が、グラフのy軸上のどこに位置するかを予測できることが分かりますか？このモデルの実用性を言葉で説明してみましょう。

おめでとうございます。初めての線形回帰モデルを構築し、それを使って予測を作成し、グラフに表示できました!

---
## 🚀チャレンジ

このデータセットから別の変数をプロットしましょう。ヒント：次の行を編集します： `X = X[:,2]`このデータセットのターゲットを踏まえると、病気としての糖尿病の進行について、何が分かりますか？
## [講義後の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## 復習と自主学習

このチュートリアルでは、単変量または多重線形回帰ではなく、単純線形回帰を扱いました。これらの手法の違いについて少し読んでみるか、 [こちらの動画](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

回帰の概念についてさらに読み、この手法でどのような問いに答えられるか考えてみましょう。この [チュートリアル](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) で理解を深めましょう。

## 課題

[別のデータセット](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->