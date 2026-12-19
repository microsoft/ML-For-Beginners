# 使用酒店评论进行情感分析

现在你已经详细探索了数据集，是时候筛选列，然后在数据集上使用 NLP 技术，从中获得有关酒店的新见解了。

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### 筛选与情感分析操作

你可能已经注意到，数据集存在一些问题。有些列填充着无用信息，另一些列看起来不正确。即使它们是正确的，也不清楚这些数据是如何计算出来的，而且无法通过你自己的计算独立验证答案。

## 练习：进一步处理数据

再稍微清理一下数据。添加以后会用到的列，更改其他列中的值，并彻底删除某些列。

1. 初步处理列

   1. 删除 `lat` 和 `lng`

   2. 将 `Hotel_Address` 的值替换为以下值 (如果地址同时包含城市和国家/地区的名称，就将其改为仅包含城市和国家/地区名称).

      数据集中只有以下这些城市和国家/地区：

      荷兰阿姆斯特丹

      西班牙巴塞罗那

      英国伦敦

      意大利米兰

      法国巴黎

      奥地利维也纳 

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

      现在你可以查询国家/地区级别的数据：

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | 荷兰阿姆斯特丹 |    105     |
      | 西班牙巴塞罗那       |    211     |
      | 英国伦敦 |    400     |
      | 意大利米兰           |    162     |
      | 法国巴黎          |    458     |
      | 奥地利维也纳        |    158     |

2. 处理酒店元评论列

  1. 删除 `Additional_Number_of_Scoring`

  1. 将 `Total_Number_of_Reviews` 替换为数据集中该酒店实际包含的评论总数 

  1. 将 `Average_Score` 替换为我们自行计算的评分

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. 处理评论列

   1. 删除 `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` 和 `days_since_review`

   2. 保留 `Reviewer_Score`, `Negative_Review`，以及 `Positive_Review` 原样不动，
     
   3. 保留 `Tags` 暂时

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. 处理评论者列

  1. 删除 `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. 保留 `Reviewer_Nationality`

### 标签列

这个 `Tag` 列有问题，因为它是以文本形式 (表示的列表) 存储在该列中。遗憾的是，此列中子项的顺序和数量并不总是相同。由于共有 515,000 行和 1427 家酒店，而且每位评论者可选的选项都略有不同，因此人很难找出值得关注的正确短语。这正是 NLP 大显身手的地方。你可以扫描文本，找出最常见的短语，并统计它们出现的次数。

遗憾的是，我们关注的不是单个词，而是多词短语 (例如， <em>商务旅行</em>)。对如此大量的数据运行多词频率分布算法 (6,762,646 个词) 可能要花费非常长的时间，但如果不查看数据，似乎这笔开销无法避免。这时探索性数据分析就派上用场了，因为你已经看过一些标签示例，例如 `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` ，你可以开始思考是否有办法大幅减少需要处理的数据。幸运的是，可以做到——但首先需要经过几个步骤，确定哪些标签值得关注。

### 筛选标签

请记住，这个数据集的目标是添加情感信息和相关列，帮助你选择最合适的酒店 (供自己入住，或供委托你制作酒店推荐机器人的客户使用)。你需要问问自己，这些标签对最终数据集是否有用。下面是一种解读方式 (如果你因其他目的而需要这个数据集，也可以保留不同的标签/或不纳入选择):

1. 旅行类型很重要，应该保留
2. 同行客群类型很重要，应该保留
3. 住客入住的房间、套房或单间公寓类型无关紧要 (所有酒店的房间基本相同)
4. 提交评论所用的设备无关紧要
5. 评论者入住的晚数 <em>可能</em> 具有参考价值，因为你可以认为入住时间越长，住客越喜欢这家酒店；但这只是牵强的推断，可能并不重要

总之， **保留两类标签，删除其他标签**.

首先，在标签格式更合适之前，不要统计标签数量；这意味着要去掉方括号和引号。你可以通过几种方式完成这些操作，但应选择最快的方式，因为处理大量数据可能需要很长时间。幸运的是，pandas 提供了简单的方法来完成其中每一步。

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

每个标签会变成类似这样的内容： `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

接下来会遇到一个问题。有些评论（或行）包含 5 列，有些包含 3 列，还有些包含 6 列。这是数据集创建方式造成的，很难修复。你需要统计每个短语的出现频率，但每条评论中的短语顺序各不相同，因此统计结果可能不准确，某家酒店也可能未能获得本应分配给它的标签。

相反，你可以利用顺序不同这一点，因为每个标签都是多词短语，而且标签之间以逗号分隔! 最简单的做法是创建 6 个临时列，将每个标签插入与其在标签中顺序相对应的列中。然后，你可以将这 6 列合并成一个大列，并在生成的列上运行 `value_counts()` 方法。打印结果后，你会看到共有 2428 个不同的标签。下面是一个小样本：

| 标签                            | 计数  |
| ------------------------------ | ------ |
| 休闲旅行                   | 417778 |
| 通过移动设备提交 | 307640 |
| 情侣                         | 252294 |
| 入住 1 晚                 | 193645 |
| 入住 2 晚                | 133937 |
| 独自旅行                  | 108545 |
| 入住 3 晚                | 95821  |
| 商务旅行                  | 82939  |
| 团体                          | 65392  |
| 带年幼孩子的家庭     | 61015  |
| 入住 4 晚                | 47817  |
| 双人间                    | 35207  |
| 标准双人间           | 32248  |
| 高级双人间           | 31393  |
| 带年长孩子的家庭     | 26349  |
| 豪华双人间             | 24823  |
| 双人间或双床间            | 22393  |
| 入住 5 晚                | 20845  |
| 标准双人间或双床间   | 17483  |
| 经典双人间            | 16989  |
| 高级双人间或双床间   | 13570  |
| 2 间房                        | 12393  |

一些常见标签，例如 `Submitted from a mobile device` 对我们毫无用处，因此在统计短语出现次数之前将它们删除或许是明智之举。不过，这项操作非常快，所以也可以保留它们并忽略不计。

### 删除表示入住晚数的标签

删除这些标签是第一步，可以稍微减少需要考虑的标签总数。请注意，你并未将它们从数据集中删除，只是不把它们作为要计数的值/保留在评论数据集中。

| 入住晚数   | 计数  |
| ---------------- | ------ |
| 入住 1 晚   | 193645 |
| 入住 2 晚 | 133937 |
| 入住 3 晚  | 95821  |
| 入住 4 晚 | 47817  |
| 入住 5 晚  | 20845  |
| 入住 6 晚 | 9776   |
| 入住 7 晚  | 7399   |
| 入住 8 晚 | 2502   |
| 入住 9 晚  | 1293   |
| ...              | ...    |

房间、套房、单间公寓、公寓等的种类繁多。它们大致都表示相同的意思，对你来说也无关紧要，因此可以不将它们纳入考虑。

| 房间类型                  | 计数 |
| ----------------------------- | ----- |
| 双人间                   | 35207 |
| 标准双人间         | 32248 |
| 高级双人间          | 31393 |
| 豪华双人间           | 24823 |
| 双人间或双床间           | 22393 |
| 标准双人间或双床间 | 17483 |
| 经典双人间           | 16989 |
| 高级双人间或双床间 | 13570 |

最后，还有一件令人欣喜的事 (因为这几乎没有花费多少处理时间)，你将得到以下 <em>有用的</em> 标签：

| 标签                                           | 计数  |
| --------------------------------------------- | ------ |
| 休闲旅行                                  | 417778 |
| 情侣                                        | 252294 |
| 独自旅行                                | 108545 |
| 商务旅行                                 | 82939  |
| 团体 (与朋友同行者合并) | 67535  |
| 带年幼孩子的家庭                    | 61015  |
| 带年长孩子的家庭                   | 26349  |
| 携带宠物                                   | 1405   |

你可以认为 `Travellers with friends` 与……相同 `Group` 两者基本相同，因此像上面那样合并也很合理。用于识别正确标签的代码位于 [Tags 笔记本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

最后一步是为这些标签分别创建新列。然后，对于每条评论，如果 `Tag` 列与某个新列对应，就填入 1；否则填入 0。最终结果将统计出有多少评论者选择了这家酒店 (汇总后) 例如商务旅行还是休闲旅行，或是否可以携带宠物入住；在推荐酒店时，这些信息很有用。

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

### 保存文件

最后，将当前数据集另存为一个新名称。

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## 情感分析操作

在最后这一部分中，你将对评论列应用情感分析，并将结果保存到一个数据集中。

## 练习：加载并保存筛选后的数据

请注意，现在你加载的是上一部分保存的筛选后数据集， <strong>而不是</strong> 原始数据集。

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

### 删除停用词

如果对负面和正面评论列运行情感分析，可能会花很长时间。在一台 CPU 速度很快的高性能测试笔记本电脑上进行测试时，根据使用的情感分析库不同，耗时约为 12 到 14 分钟。这 (相对来说) 相当久，因此值得研究是否能加快处理速度。 

删除停用词，即不会改变句子情感的常见英语词汇，是第一步。删除这些词后，情感分析应该会运行得更快，同时准确性不会降低 (因为停用词不会影响情感，但会拖慢分析速度). 

最长的负面评论有 395 个词，但删除停用词后只剩 195 个词。

删除停用词的操作也很快：在测试设备上，从 515,000 行中的 2 个评论列删除停用词只用了 3.3 秒。具体耗时可能略有不同，取决于设备的 CPU 速度、RAM、是否使用 SSD 以及其他因素。由于这项操作耗时相对较短，如果它能缩短情感分析的时间，就值得执行。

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

### 执行情感分析

现在，你应该分别计算负面和正面评论列的情感分析结果，并将结果存储在 2 个新列中。检验情感分析结果的方法，是将其与同一条评论的评论者评分进行比较。例如，如果情感分析认为负面评论的情感值为 1 (极度正面的情感) 而正面评论的情感值也为 1，但评论者给酒店打了最低分，那么要么是评论文本与评分不符，要么是情感分析器未能正确识别情感。你应该预料到有些情感评分会完全错误，而且通常可以解释原因。例如，评论可能极度讽刺：“我当然很喜欢睡在没有暖气的房间里”，情感分析器却认为这是正面情感，尽管人类读者都能看出这是讽刺。 

NLTK 提供了不同的情感分析器供你学习，你可以替换分析器并查看情感判断是否更准确。这里使用的是 VADER 情感分析器。

> Hutto, C.J. 和 Gilbert, E.E. (2014). VADER：一种用于社交媒体文本情感分析的简约规则模型。第八届博客与社交媒体国际会议 (ICWSM-14)。2014年6月，密歇根州安娜堡。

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

稍后，在程序中准备好计算情感时，可以按如下方式对每条评论进行处理：

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

这在我的电脑上大约需要120秒，但具体时间因电脑而异。如果你想打印结果，看看情感分析是否与评论内容相符：

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

在挑战中使用该文件之前，最后要做的一件事就是保存它! 你还应考虑重新排列所有新增列，以便更轻松地处理它们 (对人来说，这只是外观上的更改).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

你应该运行 [分析笔记本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (（在你运行完 [筛选笔记本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) 之后），以生成 Hotel_Reviews_Filtered.csv 文件).

回顾一下，步骤如下：

1. 原始数据集文件 **Hotel_Reviews.csv** 在上一课中通过 [探索器笔记本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv 由 [筛选笔记本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) 筛选后生成 **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv 由 [情感分析笔记本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) 处理后生成 **Hotel_Reviews_NLP.csv**
4. 在下面的 NLP 挑战中使用 Hotel_Reviews_NLP.csv

### 总结

开始时，你有一个包含列和数据的数据集，但并非所有内容都能得到验证或使用。你探索了数据，筛除了不需要的内容，将标签转换成有用的信息，计算了自己的平均值，添加了一些情感列，并希望你也从处理自然文本的过程中学到了一些有趣的东西。

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## 挑战

现在，你已经完成了数据集的情感分析，试着运用本课程中学到的策略 (比如聚类？) 来确定情感方面的模式。 

## 复习与自主学习

学习 [这个 Learn 模块](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) 进一步了解相关内容，并使用不同的工具探索文本中的情感。
## 作业 

[尝试使用另一个数据集](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->