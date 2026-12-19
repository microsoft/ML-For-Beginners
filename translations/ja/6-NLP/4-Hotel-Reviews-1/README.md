# ホテルレビューによる感情分析 - データの処理

このセクションでは、これまでのレッスンで学んだ手法を使って、大規模なデータセットの探索的データ分析を行います。さまざまな列がどのように役立つかを十分に理解したら、次のことを学びます。 

- 不要な列を削除する方法
- 既存の列を基に新しいデータを計算する方法
- 最終課題で使えるよう、作成したデータセットを保存する方法

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### はじめに

これまでに、テキストデータは数値型のデータとは大きく異なることを学びました。人間が書いたり話したりしたテキストであれば、パターンや頻度、感情、意味を見つけるために分析できます。このレッスンでは、実際のデータセットを使った実践的な課題に取り組みます。 **[ヨーロッパのホテルレビュー515K件のデータ](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** そして、次のライセンスが付与されています。 [CC0: パブリックドメインライセンス](https://creativecommons.org/publicdomain/zero/1.0/)。Booking.comの公開情報からスクレイピングされたもので、データセットの作成者はJiashen Liuです。

### 準備

必要なもの：

* Python 3で.ipynbノートブックを実行できる環境
* pandas
* NLTK（ [ローカル環境にインストールしてください](https://www.nltk.org/install.html)
* Kaggleで入手できるデータセット [ヨーロッパのホテルレビュー515K件のデータ](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)。解凍すると約230 MBです。次のルート `/data` フォルダーにダウンロードしてください。このフォルダーは、これらのNLPレッスンに関連付けられています。

## 探索的データ分析

この課題では、感情分析と宿泊客のレビュー評価を使ってホテル推薦ボットを作成すると想定します。使用するデータセットには、6都市にある1493軒のホテルのレビューが含まれています。 

Python、ホテルレビューのデータセット、NLTKの感情分析を使うと、次のことが分かります。

* レビューで最も頻繁に使われている単語やフレーズは何でしょうか？
<em> ホテルを説明する公式の </em>タグ<em> は、レビュー評価と相関しているでしょうか (たとえば、特定のホテルでは、「  </em>幼い子ども連れの家族<em> 」よりも「 </em>一人旅<em>, 」のレビューのほうが否定的なものが多いでしょうか。もしかすると、そのホテルは </em>一人旅の旅行者*?)
* 向きなのかもしれません。NLTKの感情スコアは、ホテルレビュアーの数値評価と「一致」するでしょうか？

#### データセット

ダウンロードしてローカルに保存したデータセットを見てみましょう。VS CodeやExcelなどのエディターでファイルを開いてください。

データセットのヘッダーは次のとおりです。

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

確認しやすいようにグループ分けすると、次のようになります。 
##### ホテルの列

* `Hotel_Name`, `Hotel_Address`, `lat` (緯度), `lng` (経度)
  * を使って *lat* と *lng* ホテルの所在地を示す地図をPythonで描画できます (たとえば、否定的なレビューと肯定的なレビューを色分けできます)
  * Hotel_Address は、私たちにとって明らかに役立つ情報ではないため、並べ替えや検索がしやすいように国名に置き換えることになるでしょう

<strong>ホテルのメタレビュー列</strong>

* `Average_Score`
  <em> データセットの作成者によると、この列はホテルの </em>平均スコアで、過去1年間の最新コメントに基づいて算出されています*. このようなスコアの算出方法は珍しいように思えますが、スクレイピングされたデータなので、ひとまずそのまま受け取っておきましょう。 
  
  ✅ このデータのほかの列を使って、平均スコアを別の方法で算出できるか考えてみましょう。

* `Total_Number_of_Reviews`
  * このホテルが受け取ったレビューの総数です。ただし、これが (コードを書いて確認しないと) データセット内のレビューを指しているかどうかは分かりません。
* `Additional_Number_of_Scoring`
  * これは、レビュー評価は付けられているものの、レビュアーが肯定的なレビューも否定的なレビューも書かなかったことを意味します

<strong>レビューの列</strong>

- `Reviewer_Score`
  - 最小値の2.5から最大値の10までの数値で、小数点以下は最大1桁です
  - なぜ最低スコアが2.5なのかは説明されていません
- `Negative_Review`
  - レビュアーが何も書かなかった場合、このフィールドには "<strong>否定的な点はありません</strong>"
  - レビュアーが「否定的なレビュー」列に肯定的なレビューを書く場合もあることに注意してください (たとえば「このホテルに悪いところは何もありません」)
- `Review_Total_Negative_Word_Counts`
  - 否定的な単語数が多いほど、スコアは低くなります (感情を確認しない場合)
- `Positive_Review`
  - レビュアーが何も書かなかった場合、このフィールドには "<strong>肯定的な点はありません</strong>"
  - レビュアーが「肯定的なレビュー」列に否定的なレビューを書く場合もあることに注意してください (たとえば「このホテルには良いところがまったくありません」)
- `Review_Total_Positive_Word_Counts`
  - 肯定的な単語数が多いほど、スコアは高くなります (感情を確認しない場合)
- `Review_Date` と `days_since_review`
  - レビューの新しさや古さを測る指標を適用できるかもしれません (ホテルの経営陣が変わったり、改装が行われたり、プールが新設されたりしているため、古いレビューは新しいレビューほど正確ではない可能性があります。)
- `Tags`
  - これらは、レビュアーが自分の宿泊客タイプを説明するために選択できる短い記述です (たとえば、一人旅や家族旅行)のほか、部屋のタイプ、宿泊日数、レビューの投稿方法などを表します。 
  - 残念ながら、これらのタグを使うのは問題があります。有用性について説明している以下のセクションを確認してください

<strong>レビュアーの列</strong>

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - たとえば、レビューを何百件も投稿しているレビュアーは、肯定的なレビューよりも否定的なレビューを書く傾向が強いと分かれば、推薦モデルで考慮できる要素になるかもしれません。しかし、個々のレビューのレビュアーは固有のコードで識別されていないため、レビュー群と関連付けることはできません。レビューを100件以上投稿したレビュアーは30人いますが、これが推薦モデルにどう役立つのかは分かりにくいでしょう。
- `Reviewer_Nationality`
  - 国民性によって、特定の国籍の人は肯定的または否定的なレビューを書きやすいと考える人もいるかもしれません。そのような逸話的な見方をモデルに組み込む際は注意してください。こうしたものは国籍に関する (場合によっては人種に関する) ステレオタイプであり、各レビュアーは自身の経験に基づいてレビューを書いた個人です。その経験は、それまでのホテル滞在、移動距離、個人の気質など、さまざまな要因を通して形成された可能性があります。レビュー評価の理由がレビュアーの国籍にあると考えるのは、根拠を示すのが難しいでしょう。

##### 例

| 平均スコア | レビュー総数 | レビュアーのスコア | 否定的な <br />レビュー                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 肯定的なレビュー                 | タグ                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | ここは現在ホテルではなく、建設現場です。長旅の後に部屋で休みながら仕事をしていたところ、早朝から一日中、許容できない建設騒音に悩まされました。隣の部屋では削岩機などを使って一日中作業していました。部屋の変更をお願いしましたが、静かな部屋は空いていませんでした。さらにひどいことに、料金を過剰に請求されました。早朝の便に乗る必要があったので夕方にチェックアウトし、正しい請求書を受け取りました。ところが翌日、ホテルは予約料金を超える金額を、私の同意なしに再度請求しました。ひどい場所です。自分を苦しめたくなければ、ここを予約しないでください | 何もありません。ひどい場所です。近寄らないでください | 出張                                カップル スタンダードダブルルーム 2泊 |

ご覧のとおり、この宿泊客はホテルでの滞在に満足しませんでした。ホテルの平均スコアは7.8、レビュー数は1945件と高評価ですが、このレビュアーは2.5を付け、滞在がいかにひどかったかを115語で書いています。もし Positive_Review 列に何も書いていなければ、肯定的な点は何もなかったと推測できるかもしれません。しかし実際には、7語で警告を書いていました。単語の意味や感情ではなく、単語数だけを数えると、レビュアーの意図を歪めて捉える可能性があります。不思議なことに、スコアの2.5は理解しにくいものです。ホテルでの滞在がそれほどひどかったのなら、なぜ少しでも点数を付けたのでしょうか。データセットを詳しく調べると、最低スコアは0ではなく2.5であることが分かります。最高スコアは10です。

##### タグ

前述のとおり、最初はデータを分類するために `Tags` を使うという考えは理にかなっているように思えます。残念ながら、これらのタグは標準化されていません。そのため、あるホテルでは選択肢が <em>シングルルーム</em>, <em>ツインルーム</em>, と <em>ダブルルーム</em>, であっても、別のホテルでは <em>デラックスシングルルーム</em>, <em>クラシッククイーンルーム</em>, と <em>エグゼクティブキングルーム</em>. となっている場合があります。同じものを指している可能性はありますが、種類が非常に多いため、次のような選択肢を検討する必要があります。

1. すべての用語を1つの標準に統一する。これは非常に難しい作業です。個々のケースでどのように変換すればよいかが明らかでないためです (たとえば、 <em>クラシックシングルルーム</em> を <em>シングルルーム</em> に対応付けるのは <em>中庭またはシティビュー付きのスーペリアクイーンルーム</em> よりもずっと簡単です)

1. NLPの手法を使い、次のような特定の用語の出現頻度を測定することもできます。 <em>一人旅</em>, <em>出張者</em>, または <em>幼い子ども連れの家族</em> そして、そのホテルの推薦に反映させます  

タグは通常、 (必ずしもそうとは限りませんが、) 5～6個の値をカンマで区切ったリストが1つのフィールドに格納されており、次の項目に対応しています。 <em>旅行の種類</em>, <em>宿泊客の種類</em>, <em>部屋の種類</em>, <em>宿泊数</em>, と <em>レビューの投稿に使用したデバイスの種類</em>. しかし、一部のレビュアーは各フィールドをすべて入力しないため (どれかを空欄にすることがあり)値の並び順が常に同じとは限りません。

例として、 <em>グループの種類</em>. を見てみましょう。このフィールドには1025種類の異なる値があり、 `Tags` 列のうち、グループを示すものは一部だけです (部屋の種類などを表すものもあります)。家族について言及しているものだけに絞り込んでも、結果には多くの <em>ファミリールーム</em> という種類が含まれます。「 <em>連れ</em>, 」という語を含め、 *「～連れの家族」* という値を数えると、よりよい結果が得られます。515,000件のうち80,000件以上に、「幼い子ども連れの家族」または「年長の子ども連れの家族」というフレーズが含まれています。

つまり、タグ列はまったく役に立たないわけではありませんが、役立てるには多少の作業が必要です。

##### ホテルの平均スコア

データセットには説明できない不自然な点や不整合がいくつかありますが、モデルを作成する際に認識しておけるよう、ここに示しておきます。理由が分かった場合は、ディスカッション欄でぜひ教えてください!

データセットには、平均スコアとレビュー数に関する次の列があります。 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

このデータセットでレビュー数が最も多いホテルは <em>ブリタニア・インターナショナル・ホテル・カナリー・ワーフ</em> で、515,000件中4789件のレビューがあります。しかし、このホテルの `Total_Number_of_Reviews` の値を見ると9086です。レビューを伴わない評価がもっと多いのかもしれないと推測し、 `Additional_Number_of_Scoring` 列の値を加えてみるのがよさそうです。その値は2682で、4789に加えると7471になりますが、それでも `Total_Number_of_Reviews`. 

には1615足りません。 `Average_Score` 列を見れば、データセット内のレビューの平均値だと推測するかもしれません。しかし、Kaggleの説明には次のようにあります。 "*ホテルの平均スコア。過去1年間の最新コメントに基づいて算出*". あまり役に立つようには思えませんが、データセット内のレビュー評価を使って独自の平均を算出できます。同じホテルを例にすると、ホテルの平均スコアは7.1とされていますが、算出したスコア、つまり (レビュアー評価の平均 <em>は</em> データセット内で) 6.8です。近い値ですが同じではありません。 `Additional_Number_of_Scoring` 列に含まれる `Average_Score`, `Additional_Number_of_Scoring` レビューによって平均が7.1に上がった `Total_Number_of_Reviews` のかもしれないと推測することしかできません。その主張を検証したり証明したりする方法がないため、これらを利用したり信頼したりするのは困難です。

さらに、レビュー数が2番目に多いホテルの算出平均スコアは8.12で、データセットの `Average_Score` 値は8.1です。この正しいスコアは偶然一致したのでしょうか。それとも、最初のホテルに不整合があるのでしょうか。 

こうしたホテルが外れ値であり、ほとんどの値は一致するものの、 (何らかの理由で一致しないものもある) という可能性を考慮し、次に短いプログラムを書いてデータセット内の値を調べ、正しい使い方を判断します (または使わない方法を判断します) 。

> 🚨 注意事項
>
> このデータセットを扱う際は、テキストを自分で読んだり分析したりせずに、テキストから何かを計算するコードを書くことになります。これがNLPの本質です。人間が介在しなくても、意味や感情を解釈できます。ただし、否定的なレビューをいくつか読んでしまう可能性はあります。読む必要はないので、読まないことを強くおすすめします。ばかげた内容や、ホテルにはどうすることもできない、あるいは誰にもどうすることもできない「天気がよくなかった」のような、ホテルとは無関係な否定的レビューもあります。しかし、レビューには暗い側面もあります。否定的なレビューには、人種差別的、性差別的、あるいは年齢差別的なものもあります。公開ウェブサイトから収集したデータセットでは、残念ながら予想されることです。不快に感じたり、居心地の悪さや動揺を覚えたりするようなレビューを書く人もいます。自分で読んで嫌な思いをするより、コードに感情を測定させるほうがよいでしょう。とはいえ、そのようなことを書く人は少数ですが、実際に存在します。 

## 演習 — データの探索
### データを読み込む

データを目で確認するのはこれくらいにして、次はコードを書いて答えを見つけましょう! このセクションではpandasライブラリを使います。最初に行うことは、CSVデータを読み込んで参照できることを確認することです。pandasライブラリには高速なCSV読み込み機能があり、これまでのレッスンと同じように、読み込んだデータはデータフレームに格納されます。今回読み込むCSVは50万行を超えますが、列は17個だけです。pandasには、データフレームの各行に対して処理を実行する機能など、データフレームを操作するための強力な方法が数多く用意されています。 

このレッスンのここからは、コードのスニペットとその説明、さらに結果の意味についての解説が続きます。付属の _notebook.ipynb_ をコードに使用してください。

まず、使用するデータファイルを読み込みましょう。

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

データを読み込めたので、いくつかの処理を実行できます。次のパートでは、このコードをプログラムの先頭に置いておきましょう。

## データを探索する

この場合、データはすでに <em>クリーン</em>, です。つまり、すぐに処理できる状態であり、英語の文字だけを想定するアルゴリズムの妨げになりそうな、他言語の文字は含まれていません。 

✅ NLPの手法を適用する前に、データを整形するための初期処理が必要な場合もありますが、今回は必要ありません。必要だったとしたら、英語以外の文字をどのように処理しますか？

少し時間を取って、データを読み込んだ後、コードで内容を調べられることを確認しましょう。つい `Negative_Review` と `Positive_Review` の列に注目したくなるでしょう。これらの列には、NLPアルゴリズムで処理する自然言語のテキストが入っています。ですが、その前に! NLPや感情分析に進む前に、以下のコードを実行して、データセットに記載された値とpandasで計算した値が一致するか確認しましょう。

## データフレームの操作

このレッスンで最初に行う課題は、データフレームを変更せずに調べるコードを書き、次の主張が正しいか確認することです (変更せずに).

> 多くのプログラミング課題と同様、これを解決する方法はいくつもありますが、できるだけシンプルで簡単な方法を選ぶのがおすすめです。特に、将来このコードを見返したときに理解しやすくなります。データフレームには包括的なAPIがあり、やりたいことを効率よく実現する方法が用意されていることがよくあります。

次の質問をコーディング課題として捉え、解答を見ずに答えてみましょう。 

1. 読み込んだデータフレームの <em>形状</em> を出力してください (形状とは行数と列数のことです)
2. レビュー投稿者の国籍の出現頻度を計算してください：
   1. 次の列に含まれる異なる値はいくつありますか： `Reviewer_Nationality` また、それらは何ですか？
   2. データセットで最も多いレビュー投稿者の国籍は何ですか (国名とレビュー数を出力してください)?
   3. 次に多い、出現頻度上位10か国と、それぞれの出現回数は何ですか？
3. レビュー投稿者の国籍の上位10か国について、それぞれ最も多くレビューされたホテルはどこですか？
4. ホテルごとのレビュー数はどれくらいですか (ホテルの出現頻度を) データセット内で確認してください。
5. データセットには `Average_Score` 各ホテルの列がありますが、平均スコアを計算することもできます (各ホテルについて、データセットにあるすべてのレビュー投稿者のスコアの平均を求めます)計算した平均値を含む新しい列を、次の列名でデータフレームに追加してください `Calc_Average_Score` 。 
6. 同じ値になるホテルはありますか？ (小数第1位に丸めた) `Average_Score` と `Calc_Average_Score`?
   1. Seriesを受け取るPython関数を書いてみましょう (行を) 引数として受け取り、値を比較して、一致しない場合にメッセージを出力する関数です。その後、 `.apply()` メソッドを使って、その関数をすべての行に適用してください。
7. 列の値が「No Negative」である行数を計算して出力してください `Negative_Review` 値が「No Negative」である 
8. 列の値が「No Positive」である行数を計算して出力してください `Positive_Review` 値が「No Positive」である
9. 列の値が「No Positive」である行数を計算して出力してください `Positive_Review` 値が「No Positive」である <strong>かつ</strong> `Negative_Review` 値が「No Negative」である
### 解答例

1. 読み込んだデータフレームの <em>形状</em> を出力してください (形状とは行数と列数のことです)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. レビュー投稿者の国籍の出現頻度を計算してください：

   1. 次の列に含まれる異なる値はいくつありますか： `Reviewer_Nationality` また、それらは何ですか？
   2. データセットで最も多いレビュー投稿者の国籍は何ですか (国名とレビュー数を出力してください)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. 次に多い、出現頻度上位10か国と、それぞれの出現回数は何ですか？

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. レビュー投稿者の国籍の上位10か国について、それぞれ最も多くレビューされたホテルはどこですか？

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. ホテルごとのレビュー数はどれくらいですか (ホテルの出現頻度を) データセット内で確認してください。

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   お気づきかもしれませんが、データセットで <em>数えた</em> 結果は、次の値と一致しません `Total_Number_of_Reviews`。データセット内のこの値が、そのホテルのレビュー総数を表しているものの一部が収集されなかったのか、あるいは別の計算によるものなのかは不明です。 `Total_Number_of_Reviews` この不明点があるため、モデルでは使用しません。

5. データセットには `Average_Score` 各ホテルの列がありますが、平均スコアを計算することもできます (各ホテルについて、データセットにあるすべてのレビュー投稿者のスコアの平均を求めます)。計算した平均値を含む新しい列を、次の列名でデータフレームに追加してください `Calc_Average_Score` 。列を出力してください `Hotel_Name`, `Average_Score`と `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   また、次の値について疑問に思うかもしれません `Average_Score` 。なぜ計算した平均スコアと異なる場合があるのでしょうか。値が一致する場合と差がある場合がある理由はわかりません。そのため、今回は手元にあるレビューのスコアを使って自分で平均を計算するのが最も安全です。とはいえ、通常、差はごくわずかです。データセットの平均値と計算した平均値の差が最も大きいホテルを以下に示します。

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   スコアの差が1を超えるホテルは1軒だけなので、この差はおそらく無視して、計算した平均スコアを使ってよいでしょう。

6. 列の値が「No Negative」である行数を計算して出力してください `Negative_Review` 値が「No Negative」である 

7. 列の値が「No Positive」である行数を計算して出力してください `Positive_Review` 値が「No Positive」である

8. 列の値が「No Positive」である行数を計算して出力してください `Positive_Review` 値が「No Positive」である <strong>かつ</strong> `Negative_Review` 値が「No Negative」である

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## 別の方法

ラムダを使わずに項目数を数え、sumを使って行数を数える方法もあります。

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   列の値が「No Negative」と「No Positive」の両方になっている行が127件あることに気づいたかもしれません `Negative_Review` と `Positive_Review` それぞれに該当します。つまり、レビュー投稿者はホテルに数値スコアを付けたものの、肯定的なレビューも否定的なレビューも書かなかったということです。幸い、該当する行は少数です (515738件中127件、つまり0.02%)なので、モデルや結果に特定の方向への偏りを生じさせる可能性は低いでしょう。しかし、レビューのデータセットにレビューがない行が含まれるとは予想していなかったかもしれません。このような行を見つけるためにデータを調べてみる価値があります。

これでデータセットの探索は完了です。次のレッスンでは、データをフィルター処理し、感情分析を追加します。

---
## 🚀チャレンジ

前のレッスンでも見たように、このレッスンでは、データに対する処理を行う前に、そのデータと特性を理解することがいかに重要かを示しています。特にテキストデータは、注意深く精査する必要があります。テキストを多く含むさまざまなデータセットを詳しく調べ、モデルに偏りや感情のゆがみをもたらす可能性のある箇所を見つけられるか試してみましょう。 

## [講義後の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## 復習と自主学習

次の [NLP学習パス](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) に取り組み、音声やテキストを多く含むモデルの構築時に試せるツールを見つけましょう。

## 課題 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->