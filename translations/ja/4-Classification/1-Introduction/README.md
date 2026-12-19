# 分類の概要

この4つのレッスンでは、古典的な機械学習の基本的なテーマである _分類_. について学びます。アジアやインドの素晴らしい料理をすべて網羅したデータセットを使い、さまざまな分類アルゴリズムの使い方を見ていきましょう。お腹を空かせておいてください!

![ほんのひとつまみ!](../../../../translated_images/ja/pinch.1b035ec9ba7e0d40.webp)

> このレッスンでアジア各地の料理を楽しみましょう! 画像提供： [Jen Looper](https://twitter.com/jenlooper)

分類は、 [教師あり学習](https://wikipedia.org/wiki/Supervised_learning) の一種で、回帰手法と多くの共通点があります。機械学習がデータセットを使って値や名前を予測するものだとすれば、分類は一般に次の2つに分けられます。 _二値分類_ と _多クラス分類_.

[![分類の概要](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 上の画像をクリックして動画をご覧ください。MITのJohn Guttagが分類について解説します

覚えておきましょう。

- <strong>線形回帰は</strong> 変数間の関係を予測し、新しいデータポイントがその直線上のどこに位置するかを正確に予測するのに役立ちました。たとえば、 _カボチャの価格が9月と12月でどうなるか_, を予測できます。
- <strong>ロジスティック回帰は</strong> 「二値カテゴリ」を見つけるのに役立ちました。この価格なら、 _このカボチャはオレンジ色か、それ以外か_?

分類ではさまざまなアルゴリズムを使って、データポイントのラベルやクラスを判定します。この料理データを使って、食材の組み合わせを観察することで、その料理の起源となる地域を特定できるかどうかを見てみましょう。

## [講義前の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [このレッスンはRでも利用できます!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### はじめに

分類は、機械学習の研究者やデータサイエンティストが行う基本的な作業のひとつです。コンピュータービジョンを使った基本的な二値分類、たとえば (「このメールは迷惑メールか、そうでないか？」)から、複雑な画像分類やセグメンテーションまで、データをクラスに分類し、そこから問いを立てられることは常に役立ちます。

より科学的に言えば、分類手法では予測モデルを作成し、入力変数と出力変数の関係を対応づけます。

![二値分類と多クラス分類](../../../../translated_images/ja/binary-multiclass.b56d0c86c81105a6.webp)

> 分類アルゴリズムで扱う二値分類と多クラス分類の問題。インフォグラフィック提供： [Jen Looper](https://twitter.com/jenlooper)

データのクリーニング、可視化、機械学習タスクの準備を始める前に、機械学習をデータの分類に活用するさまざまな方法について少し学びましょう。

分類は [統計学](https://wikipedia.org/wiki/Statistical_classification)に由来し、古典的な機械学習による分類では、たとえば `smoker`, `weight`などの特徴量を使い、 `age` を判定します。 _X病を発症する可能性_. 先ほど取り組んだ回帰の演習と同様、教師あり学習の手法ではデータにラベルが付いており、機械学習アルゴリズムはそのラベルを使って分類し、データセットのクラスを予測します。 (つまり「特徴量」) をグループや結果に割り当てます。

✅ 料理に関するデータセットを想像してみましょう。多クラスモデルではどのような質問に答えられるでしょうか？二値モデルではどうでしょうか？ある料理にフェヌグリークが使われている可能性を判定したい場合はどうでしょう？八角、アーティチョーク、カリフラワー、西洋わさびがいっぱい入った食料品の袋をもらったとして、典型的なインド料理を作れるかどうかを調べたい場合はどうでしょうか？

[![謎の食材バスケット](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 上の画像をクリックして動画をご覧ください。番組「Chopped」の主な趣向は「謎のバスケット」です。シェフたちはランダムに選ばれた食材を使って料理を作らなければなりません。きっと機械学習モデルが役に立ったはずです!

## 「分類器」の登場

この料理データセットについて知りたいのは、実は <strong>多クラスの問題</strong>, です。扱う料理の国・地域が複数あるからです。食材の組み合わせが与えられたとき、データはこれらのクラスのどれに当てはまるでしょうか？

Scikit-learnには、解決したい問題の種類に応じて、データの分類に使えるさまざまなアルゴリズムが用意されています。次の2つのレッスンでは、いくつかのアルゴリズムについて学びます。

## 演習 - データのクリーニングとバランス調整

このプロジェクトを始める前にまず取り組むべきなのは、データをクリーニングし、 <strong>バランスを調整する</strong> 方法を調べることです。このフォルダーのルートにある空の _notebook.ipynb_ ファイルから始めましょう。

最初にインストールするのは [imblearn](https://imbalanced-learn.org/stable/)です。これはデータのバランスをより適切に調整できるScikit-learnのパッケージです。 (この作業については、少しあとで詳しく学びます).

1. インストールするには、 `imblearn`次を実行します。 `pip install`このようにします。

    ```python
    pip install imblearn
    ```

1. データの読み込みと可視化に必要なパッケージをインポートし、さらに `SMOTE` もインポートします `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    これで、次にデータを読み込む準備ができました。

1. 次はデータをインポートします。

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   を使うと `read_csv()` CSVファイルの内容を読み込み、 _cusines.csv_ 変数に格納します。 `df`.

1. データの形状を確認しましょう。

    ```python
    df.head()
    ```

   最初の5行は次のようになります。

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. このデータの情報を取得するには、次を呼び出します。 `info()`:

    ```python
    df.info()
    ```

    出力は次のようになります。

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## 演習 - 料理について学ぶ

ここから作業がさらに面白くなります。料理ごとのデータ分布を調べてみましょう 

1. 次を呼び出して、データを棒グラフでプロットします。 `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![料理ごとのデータ分布](../../../../translated_images/ja/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. 料理ごとに利用可能なデータ数を調べて表示しましょう。

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    出力は次のようになります。

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## 食材を調べる

ここからはデータをさらに掘り下げ、料理ごとの典型的な食材を調べられます。料理間の区別を難しくする繰り返し出現するデータを取り除く必要があるため、この問題について学びましょう。

1. 関数 `create_ingredient()` をPythonで作成し、食材のデータフレームを生成します。この関数では、まず役に立たない列を削除し、食材を出現回数順に並べます。

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   この関数を使って、料理ごとによく使われる食材の上位10件を確認できます。

1. を呼び出し、 `create_ingredient()` を使ってプロットします。 `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![タイ料理](../../../../translated_images/ja/thai.0269dbab2e78bd38.webp)

1. 日本料理のデータについても同じことを行いましょう。

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![日本料理](../../../../translated_images/ja/japanese.30260486f2a05c46.webp)

1. 次は中国料理の食材です。

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![中国料理](../../../../translated_images/ja/chinese.e62cafa5309f111a.webp)

1. インド料理の食材をプロットします。

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![インド料理](../../../../translated_images/ja/indian.2c4292002af1a1f9.webp)

1. 最後に、韓国料理の食材をプロットします。

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![韓国料理](../../../../translated_images/ja/korean.4a4f0274f3d9805a.webp)

1. 料理ごとの違いを見分けにくくする、最も一般的な食材を削除します。次を呼び出してください。 `drop()`: 

   米、ニンニク、ショウガは誰もが大好きです!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## データセットのバランスを調整する

データをクリーニングできたので、 [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) （「Synthetic Minority Over-sampling Technique」）を使ってバランスを調整しましょう。

これはデモンストレーションのみです。保存するのはクリーニング済みの元データであり、これらの合成サンプルではありません。次のレッスンでは、まずデータを分割し、SMOTEは訓練セットにのみ適用します。分割前にリサンプリングすると、訓練サンプルとテストサンプルの間で情報が漏れ、評価スコアが実際より高くなる可能性があります。テストセットには、自然なクラス分布を保った元のサンプルのみを含める必要があります。交差検証では、 `imblearn` パイプラインを使うと、SMOTEは各訓練フォールド内でのみ実行されます。

1. を呼び出します。 `fit_resample()`この方法では補間によって新しいサンプルが生成されます。

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    データのバランスを調整すると、分類の結果が向上します。二値分類を考えてみましょう。データの大半がひとつのクラスに属していると、機械学習モデルはそのクラスのデータが多いというだけの理由で、そのクラスをより頻繁に予測するようになります。データのバランスを調整すると、偏りを補正し、この不均衡を取り除くのに役立ちます。 

1. 次に、食材ごとのラベル数を確認できます。

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    出力は次のようになります。

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    データはきれいに整理され、バランスも取れていて、とてもおいしそうです! 

1. 最後に、元のラベルとクリーニング済みの特徴量を結合し、今後のレッスンで使えるよう、元データの不均衡はそのまま保持します。

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. を使って、もう一度データを確認できます。 `cleaned_df.head()` さらに `cleaned_df.info()`を使います。このデータを今後のレッスンで使えるよう、コピーを保存しましょう。

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    この新しいCSVは、データフォルダーのルートにあります。

---

## 🚀チャレンジ

このカリキュラムには興味深いデータセットがいくつか含まれています。 `data` フォルダーを調べ、二値分類または多クラス分類に適したデータセットがないか探してみましょう。このデータセットについて、どんな質問をしますか？

## [講義後の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## 復習と自主学習

SMOTEのAPIを調べましょう。どのようなユースケースに最適でしょうか？どのような問題を解決しますか？

## 課題 

[分類手法を調べる](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->