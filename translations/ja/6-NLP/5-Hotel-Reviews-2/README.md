# ホテルレビューの感情分析

データセットを詳しく調べたので、次は列をフィルタリングし、データセットにNLP技術を適用してホテルについての新たな知見を得ましょう。

## [講義前の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### フィルタリングと感情分析の操作

お気づきかもしれませんが、このデータセットにはいくつか問題があります。役に立たない情報が入力されている列もあれば、正しくないように見える列もあります。正しい場合でも、どのように算出されたのかが不明で、自分で計算して答えを独立して検証することもできません。

## 演習：もう少しデータを処理する

データをもう少しだけクリーンアップしましょう。後で役立つ列を追加し、他の列の値を変更して、特定の列を完全に削除します。

1. 最初の列処理

   1. 削除 `lat` および `lng`

   2. 置換 `Hotel_Address` 次の値に (住所に都市名と国名が同じ形で含まれている場合は、都市名と国名だけに変更する).

      データセットにある都市と国は次のとおりです。

      アムステルダム、オランダ

      バルセロナ、スペイン

      ロンドン、イギリス

      ミラノ、イタリア

      パリ、フランス

      ウィーン、オーストリア 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      これで国レベルのデータをクエリできます。

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | アムステルダム、オランダ |    105     |
      | バルセロナ、スペイン       |    211     |
      | ロンドン、イギリス |    400     |
      | ミラノ、イタリア           |    162     |
      | パリ、フランス          |    458     |
      | ウィーン、オーストリア        |    158     |

2. ホテルのメタレビュー列を処理する

  1. 削除 `Additional_Number_of_Scoring`

  1. 置換 `Total_Number_of_Reviews` そのホテルについて、実際にデータセットに含まれるレビューの総数に 

  1. 置換 `Average_Score` 独自に算出したスコアに

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. レビュー列を処理する

   1. 削除 `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` および `days_since_review`

   2. そのまま残す `Reviewer_Score`, `Negative_Review`、および `Positive_Review` もそのままにする
     
   3. 残す `Tags` ひとまず

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. レビュアー列を処理する

  1. 削除 `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. 残す `Reviewer_Nationality`

### タグ列

この `Tag` 列はリストであるため問題があります (テキスト形式の) 状態で列に保存されています。残念ながら、この列のサブセクションの順序や数は常に同じとは限りません。515,000行、1,427軒のホテルがあり、それぞれについてレビュアーが選べる項目が少しずつ異なるため、興味のあるフレーズを人間が特定するのは困難です。ここでNLPが力を発揮します。テキストをスキャンして最もよく使われるフレーズを見つけ、数えることができます。

残念ながら、関心があるのは単語ではなく、複数の単語からなるフレーズです (たとえば <em>出張</em>)この量のデータに複数単語の頻度分布アルゴリズムを実行すると (6,762,646語) 非常に時間がかかる可能性がありますが、データを見ずに判断するなら、必要なコストに思えるでしょう。ここで探索的データ分析が役立ちます。たとえば `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` のようなタグのサンプルを見たことで、実行する処理を大幅に減らせるかどうかを検討し始められます。幸い、それは可能です。ただし、まず関心のあるタグを特定するために、いくつかの手順を踏む必要があります。

### タグのフィルタリング

このデータセットの目的は、感情情報と、最適なホテルを選ぶのに役立つ列を追加することだと覚えておきましょう (自分自身のため、あるいはホテル推薦ボットの作成を依頼したクライアントのために)。最終的なデータセットでタグが役立つかどうか、自分で判断する必要があります。ここでは一つの解釈を示します (別の目的でデータセットを使うなら、タグの選択に残すものは変わるかもしれません/選択対象から除外するもの):

1. 旅行の種類は関係があるため、残すべきです
2. 宿泊客のグループの種類は重要なので、残すべきです
3. 宿泊客が泊まった部屋、スイート、またはスタジオの種類は関係ありません (どのホテルにも基本的に同じ部屋があるからです)
4. レビューの投稿に使った端末は関係ありません
5. レビュアーの宿泊日数は <em>関係する</em> 可能性があります。滞在期間が長いほどホテルを気に入っていると見なすこともできますが、少し無理があり、おそらく関係ありません

まとめると、 **2種類のタグを残し、他は削除します**.

まず、タグをより扱いやすい形式にするまでは数えたくありません。そのため、角括弧と引用符を取り除きます。方法はいくつかありますが、大量のデータを処理すると時間がかかるため、最も速い方法を選びましょう。幸い、pandasにはこれらの手順を簡単に実行する方法があります。

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

各タグは次のようになります。 `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

次に問題があります。レビュー、つまり行によって、列が5個のものもあれば、3個や6個のものもあります。これはデータセットの作成方法に起因し、修正が困難です。各フレーズの頻度を数えたいところですが、レビューごとに順序が異なるため、カウントがずれる可能性があります。その結果、本来タグが付くべきホテルにタグが割り当てられないこともあります。

そこで、タグの順序が異なることを逆に利用します。各タグは複数の単語からなり、さらにコンマで区切られているためです! 最も簡単な方法は、6つの一時列を作成し、タグの順番に対応する列にそれぞれのタグを入れることです。その後、6つの列を1つの大きな列に結合して、結果の列に `value_counts()` メソッドを適用します。出力すると、タグは2,428種類あることがわかります。以下に一部を示します。

| タグ                            | 件数  |
| ------------------------------ | ------ |
| レジャー旅行                   | 417778 |
| モバイル端末から投稿 | 307640 |
| カップル                         | 252294 |
| 1泊                 | 193645 |
| 2泊                | 133937 |
| 一人旅                  | 108545 |
| 3泊                | 95821  |
| 出張                  | 82939  |
| グループ                          | 65392  |
| 幼い子ども連れの家族     | 61015  |
| 4泊                | 47817  |
| ダブルルーム                    | 35207  |
| スタンダードダブルルーム           | 32248  |
| スーペリアダブルルーム           | 31393  |
| 年長の子ども連れの家族     | 26349  |
| デラックスダブルルーム             | 24823  |
| ダブルまたはツインルーム            | 22393  |
| 5泊                | 20845  |
| スタンダードダブルまたはツインルーム   | 17483  |
| クラシックダブルルーム            | 16989  |
| スーペリアダブルまたはツインルーム   | 13570  |
| 2部屋                        | 12393  |

「 `Submitted from a mobile device` 」のようによく使われるタグの中には役に立たないものもあるため、フレーズの出現頻度を数える前に削除するのが賢明かもしれません。ただし処理は非常に速いので、そのまま残して無視してもかまいません。

### 宿泊日数タグを削除する

これらのタグを削除するのが最初の手順で、対象となるタグの総数を少し減らせます。データセットから削除するのではなく、カウント対象の値から外すだけであることに注意してください。/レビューのデータセットには残しておきます。

| 宿泊日数   | 件数  |
| ---------------- | ------ |
| 1泊   | 193645 |
| 2泊 | 133937 |
| 3泊  | 95821  |
| 4泊 | 47817  |
| 5泊  | 20845  |
| 6泊 | 9776   |
| 7泊  | 7399   |
| 8泊 | 2502   |
| 9泊  | 1293   |
| ...              | ...    |

部屋、スイート、スタジオ、アパートなどには非常に多くの種類があります。どれもおおむね同じ意味で、今回の目的には関係ないため、対象から外しましょう。

| 部屋の種類                  | 件数 |
| ----------------------------- | ----- |
| ダブルルーム                   | 35207 |
| スタンダードダブルルーム         | 32248 |
| スーペリアダブルルーム          | 31393 |
| デラックスダブルルーム           | 24823 |
| ダブルまたはツインルーム           | 22393 |
| スタンダードダブルまたはツインルーム | 17483 |
| クラシックダブルルーム           | 16989 |
| スーペリアダブルまたはツインルーム | 13570 |

最後に、うれしいことに (ほとんど処理が必要なかったため)、次のものが残ります <em>有用な</em> タグです。

| タグ                                           | 件数  |
| --------------------------------------------- | ------ |
| レジャー旅行                                  | 417778 |
| カップル                                        | 252294 |
| 一人旅                                | 108545 |
| 出張                                 | 82939  |
| グループ (「友人との旅行」と統合) | 67535  |
| 幼い子ども連れの家族                    | 61015  |
| 年長の子ども連れの家族                   | 26349  |
| ペット連れ                                   | 1405   |

「 `Travellers with friends` 」は「 `Group` 」とほぼ同じだと考えることもできます。そのため、上記のように2つをまとめてもよいでしょう。適切なタグを特定するコードは [Tagsノートブック](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

最後に、これらのタグごとに新しい列を作成します。次に、レビューの各行について、 `Tag` 列の値が新しい列のいずれかに一致すれば1を、一致しなければ0を追加します。最終的に、レビュアーがそのホテルを選んだ人数を集計できます (全体として) たとえば、出張とレジャーのどちらで利用するか、あるいはペットを連れて行くかといった情報が得られ、ホテルをおすすめする際に役立ちます。

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### ファイルを保存する

最後に、データセットを新しい名前で保存します。

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## 感情分析の操作

最後のセクションでは、レビュー列に感情分析を適用し、結果をデータセットに保存します。

## 演習：フィルタリング済みデータの読み込みと保存

ここでは、前のセクションで保存したフィルタリング済みのデータセットを読み込んでいることに注意してください。 <strong>元の</strong> データセットではありません。

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### ストップワードの削除

否定的レビュー列と肯定的レビュー列に感情分析を実行すると、かなり時間がかかる可能性があります。高速CPUを搭載した高性能なテスト用ノートPCで試したところ、使用する感情分析ライブラリによって12～14分かかりました。これは (比較的) 長い時間なので、短縮できるか調べる価値があります。 

ストップワード、つまり文の感情を変えない一般的な英単語を削除することが最初の手順です。これらを取り除けば、精度を落とさずに感情分析を高速化できるはずです (ストップワードは感情に影響しませんが、分析を遅くするためです). 

最も長い否定的レビューは395語でしたが、ストップワードを削除すると195語になります。

ストップワードの削除自体も高速です。レビュー列2つ、515,000行からストップワードを削除するのに、テスト用端末では3.3秒かかりました。端末のCPU速度、RAM、SSDの有無などによって、多少前後することがあります。この処理は比較的短時間で済むため、感情分析の時間を短縮できるなら、実行する価値があります。

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### 感情分析を実行する

次に、否定的レビュー列と肯定的レビュー列の両方について感情分析を計算し、結果を新しい2つの列に保存します。感情分析の結果は、同じレビューに対するレビュアーのスコアと比較します。たとえば、感情分析で否定的レビューの感情が1だと判定された場合 (非常に肯定的な感情) さらに肯定的レビューの感情も1と判定されたのに、レビュアーがホテルに最低評価を付けていたら、レビューの文章と評価が一致していないか、感情分析器が感情を正しく認識できなかった可能性があります。感情スコアが完全に間違っている場合もあると考えてください。多くの場合、その理由は説明できます。たとえば、「もちろん、暖房のない部屋で寝るのは大好きでした」という非常に皮肉なレビューを、感情分析器が肯定的と判定することがあります。人間が読めば皮肉だとわかる場合でもです。 

NLTKには学習に利用できるさまざまな感情分析器が用意されています。別のものに置き換えて、感情分析の精度が多少変わるか確かめることもできます。ここではVADER感情分析を使用します。

> Hutto, C.J. & Gilbert, E.E. (2014). VADER：ソーシャルメディアテキストの感情分析のための簡潔なルールベースモデル。第8回ウェブログとソーシャルメディア国際会議 (ICWSM-14)。2014年6月、ミシガン州アナーバー。

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

プログラムの後半で感情を算出する準備ができたら、各レビューに次のように適用できます。

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

私のコンピューターでは約120秒かかりますが、所要時間はコンピューターごとに異なります。結果を出力して、感情分析の結果がレビューと一致するか確認したい場合は、次のようにします。

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

チャレンジで使う前に、このファイルに対して最後に行うことは、保存することです! 新しい列をすべて並べ替えて、扱いやすくすることも検討してください (人が見るための見た目上の変更です).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

次のコード全体を実行してください [分析ノートブック](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (を実行した後で [フィルタリングノートブック](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) を使って Hotel_Reviews_Filtered.csvファイル).

手順を振り返ると、次のとおりです。

1. 元のデータセットファイル **Hotel_Reviews.csv** は前のレッスンで、次を使って調査しました [エクスプローラーノートブック](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csvを次のものでフィルタリングし [フィルタリングノートブック](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) その結果、次のファイルが作成されます **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csvを次のもので処理し [感情分析ノートブック](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) その結果、次のファイルが作成されます **Hotel_Reviews_NLP.csv**
4. 以下を使用して Hotel_Reviews_NLP.csvを下記のNLPチャレンジで使います

### まとめ

最初に扱ったデータセットには列とデータが含まれていましたが、そのすべてを検証したり利用したりできるわけではありませんでした。データを調査し、不要なものを取り除き、タグを役立つ形式に変換し、独自の平均値を算出し、感情を示す列を追加しました。自然言語テキストの処理について、興味深いことをいくつか学べたことでしょう。

## [講義後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## チャレンジ

データセットの感情分析が完了したので、このカリキュラムで学んだ手法を活用し、 (（たとえばクラスタリングなどで）) 感情に関するパターンを特定できるか試してみましょう。 

## 復習と自主学習

次の [Learnモジュール](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) を受講して、テキストの感情分析についてさらに学び、さまざまなツールを使って調べてみましょう。
## 課題 

[別のデータセットを試してみましょう](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->