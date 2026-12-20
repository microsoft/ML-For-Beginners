# 使用酒店评论进行情感分析——处理数据

在本节中，你将运用前几课学到的技巧，对一个大型数据集进行探索性数据分析。了解各列的用途后，你将学习： 

- 如何删除不必要的列
- 如何根据现有列计算一些新数据
- 如何保存处理后的数据集，以便用于最终挑战

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### 简介

到目前为止，你已经了解到文本数据与数值类型的数据截然不同。如果文本是由人类书写或说出的，就可以通过分析来发现其中的模式和频率、情感倾向及含义。本课将带你了解一个真实的数据集和一个实际挑战： **[欧洲 51.5 万条酒店评论数据](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** ，并采用 [CC0：公共领域许可](https://creativecommons.org/publicdomain/zero/1.0/)。该数据集从 Booking.com 的公开来源抓取而来，创建者是 Jiashen Liu。

### 准备工作

你需要：

* 能够使用 Python 3 运行 .ipynb 笔记本
* pandas
* NLTK， [你应该在本地安装它](https://www.nltk.org/install.html)
* Kaggle 上提供的数据集 [欧洲 51.5 万条酒店评论数据](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)。解压后约为 230 MB。请将其下载到 `/data` 这些 NLP 课程对应的根目录中。

## 探索性数据分析

本挑战假设你正在使用情感分析和住客评论评分来构建酒店推荐机器人。你将使用的数据集包含 6 个城市中 1493 家不同酒店的评论。 

借助 Python、酒店评论数据集和 NLTK 的情感分析，你可以找出：

* 评论中最常使用的词语和短语是什么？
<em> 描述酒店的官方 </em>标签<em> 是否与评论评分相关 (例如，某家酒店的负面评论是否更多来自  </em>带年幼孩子的家庭<em> 而不是 </em>独自旅行者<em>, 这或许表明它更适合 </em>独自旅行者*?)
* NLTK 的情感评分是否与酒店评论者给出的数值评分“吻合”？

#### 数据集

让我们来探索你已下载并保存在本地的数据集。使用 VS Code 或甚至 Excel 之类的编辑器打开文件。

数据集的表头如下：

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

下面按类别整理了这些字段，可能更便于查看： 
##### 酒店相关列

* `Hotel_Name`, `Hotel_Address`, `lat` (纬度), `lng` (经度)
  * 使用 *lat* 和 *lng* 你可以用 Python 绘制地图，显示酒店的位置 (并可根据正面和负面评论进行颜色编码)
  * Hotel_Address 对我们来说显然没什么用，我们可能会将它替换为国家/地区，以便更轻松地排序和搜索

<strong>酒店元评论列</strong>

* `Average_Score`
  <em> 根据数据集创建者的说法，该列是 </em>酒店的平均评分，依据过去一年中的最新评论计算得出*. 这种评分计算方式似乎不太寻常，但这是抓取到的数据，因此暂且按其原样看待。 
  
  ✅ 根据此数据中的其他列，你能想到另一种计算平均评分的方法吗？

* `Total_Number_of_Reviews`
  * 这家酒店收到的评论总数——目前还不清楚 (如果不编写一些代码) 这个数字指的是数据集中的评论数。
* `Additional_Number_of_Scoring`
  * 这表示评论者给出了评分，但没有写下正面或负面评论

<strong>评论相关列</strong>

- `Reviewer_Score`
  - 这是一个数值，最多保留 1 位小数，范围介于最小值 2.5 和最大值 10 之间
  - 没有说明为什么最低分是 2.5
- `Negative_Review`
  - 如果评论者什么也没写，该字段的值为 "<strong>没有负面评论</strong>"
  - 请注意，评论者可能会在“负面评论”列中写下正面评论 (例如：“这家酒店没什么不好的”)
- `Review_Total_Negative_Word_Counts`
  - 负面词数越多，评分越低 (但这并未核查情感倾向)
- `Positive_Review`
  - 如果评论者什么也没写，该字段的值为 "<strong>没有正面评论</strong>"
  - 请注意，评论者可能会在“正面评论”列中写下负面评论 (例如：“这家酒店一点好的地方都没有”)
- `Review_Total_Positive_Word_Counts`
  - 正面词数越多，评分越高 (但这并未核查情感倾向)
- `Review_Date` 以及 `days_since_review`
  - 还可以对评论应用新旧程度指标 (较旧的评论可能不如较新的评论准确，因为酒店管理层可能已经更换、酒店可能经过翻新，或者新增了泳池等设施)
- `Tags`
  - 这些是评论者可以选择的简短描述，用来说明他们属于哪类住客 (例如独自旅行者或家庭)，以及他们入住的房型、住宿时长和提交评论的方式。 
  - 遗憾的是，使用这些标签存在问题；请查看下文讨论其用途的部分

<strong>评论者相关列</strong>

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - 这或许会成为推荐模型中的一个因素。例如，如果你能确定评论数达到数百条的高产评论者更可能给出负面而非正面评论，那么这项信息就可能有用。不过，任何特定评论的评论者都没有用唯一代码标识，因此无法将其与一组评论关联起来。有 30 位评论者发表了 100 条或更多评论，但很难看出这对推荐模型有何帮助。
- `Reviewer_Nationality`
  - 有些人可能会认为，某些国籍的人更倾向于给出正面或负面评论，因为这是其民族倾向。请谨慎对待将这类道听途说的观点纳入模型的做法。这些是关于国籍的 (有时也是种族的) 刻板印象；每位评论者都是根据自己的经历撰写评论的个体。这些经历可能受到许多因素的影响，例如他们以往的酒店住宿经历、旅行距离以及个人性情。很难证明评论评分是由其国籍导致的。

##### 示例

| 平均评分 | 评论总数 | 评论者评分 | 负面 <br />评论                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 正面评论                 | 标签                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | 这目前不是一家酒店，而是一个施工现场。从清晨开始，我在房间休息和工作时，整天都被令人无法接受的施工噪音折磨。我刚结束长途旅行，房间隔壁的人却整天施工，例如使用电锤。我要求换房，但没有安静的房间。更糟的是，我还被多收了钱。由于我要赶很早的航班，所以傍晚就退房了，并收到一张金额正确的账单。一天后，酒店未经我同意又收了一笔费用，超过了预订价格。这里简直糟透了。别惩罚自己来这里预订 | 没什么。糟糕的地方，离远点 | 商务旅行　情侣　标准双人间　入住 2 晚 |

如你所见，这位住客在这家酒店住得并不愉快。酒店的平均评分为 7.8，评论数为 1945 条，整体表现不错，但这位评论者只给了 2.5 分，并写了 115 个词来表达这次住宿有多糟糕。如果他们在 Positive_Review Positive_Review 列中什么也没写，你或许会猜想这次住宿没有任何令人满意之处；但遗憾的是，他们写下了 7 个词来提醒其他人。如果我们只统计词数，而不考虑词语的含义或情感倾向，就可能误解评论者的意图。奇怪的是，他们给出的 2.5 分令人困惑：如果入住体验那么糟，为什么还要给分呢？仔细调查数据集后，你会发现最低分是 2.5，而不是 0。最高分是 10。

##### 标签

如上所述，乍一看，使用 `Tags` 对数据进行分类似乎合情合理。遗憾的是，这些标签并未标准化，这意味着同一家酒店的选项可能是 <em>单人间</em>, <em>双床间</em>, 和 <em>双人间</em>, 但到了下一家酒店，这些选项却变成了 <em>豪华单人间</em>, <em>经典大床房</em>, 和 <em>行政特大床房</em>. 它们可能指的是同一类房间，但名称变化太多，因此我们面临的选择是：

1. 尝试将所有术语转换为统一标准。这非常困难，因为在每种情况下都不清楚应采用什么转换方式 (例如， <em>经典单人间</em> 对应 <em>单人间</em> 但 <em>带庭院花园或城市景观的高级大床房</em> 就很难对应起来)

1. 我们可以采用 NLP 方法，统计某些术语的出现频率，例如 <em>独自旅行者</em>, <em>商务旅客</em>, 或 <em>带年幼孩子的家庭</em> 在各家酒店中的出现情况，并将其纳入推荐因素  

标签通常 (但并非总是) 一个字段，其中包含 5 到 6 个以逗号分隔的值，依次对应 <em>旅行类型</em>, <em>住客类型</em>, <em>房间类型</em>, <em>住宿晚数</em>, 以及 <em>提交评论时所用的设备类型</em>. 不过，由于有些评论者不会填写每个字段 (他们可能会留空某个字段)，所以这些值的顺序并不总是相同。

举例来说，看看 <em>群体类型</em>. 在 `Tags` 列中，这个字段有 1025 种唯一取值；遗憾的是，只有其中一部分指的是群体类型 (有些则指房间类型等。)。如果只筛选提到家庭的值，结果中会包含许多 <em>家庭房</em> 类型的结果。如果再加入术语 <em>带</em>, ，也就是统计 <em>带家庭</em> 的值，结果会好一些：在 51.5 万条结果中，有超过 8 万条包含“带年幼孩子的家庭”或“带年长孩子的家庭”这一短语。

这意味着标签列并非完全没有用，但要让它发挥作用，还需要一些处理。

##### 酒店平均评分

数据集中有一些我无法解释的奇怪之处或不一致之处。这里将它们列出来，是为了让你在构建模型时留意。如果你找到了原因，请在讨论区告诉我们！!

数据集包含以下与平均评分和评论数量相关的列： 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

在此数据集中评论数最多的酒店是 *Britannia International Hotel Canary Wharf* 它有 4789 条评论，占 51.5 万条评论中的一部分。但如果我们查看这家酒店的 `Total_Number_of_Reviews` 值，它是 9086。你可能会猜测还有许多未附评论的评分，因此或许应该加上 `Additional_Number_of_Scoring` 列中的值。该值为 2682，加上 4789 得到 7471，仍比评论总数少 1615 条 `Total_Number_of_Reviews`. 

如果查看 `Average_Score` 列，你可能会猜测这是数据集中评论的平均值，但 Kaggle 给出的说明是 "*酒店的平均评分，依据过去一年中的最新评论计算得出*". 这似乎没什么用，不过我们可以根据数据集中的评论评分自行计算平均值。仍以这家酒店为例，酒店平均评分为 7.1，而计算得出的 (评论者平均评分 <em>在</em> 数据集中) 是 6.8。两者接近，但数值并不相同；我们只能猜测 `Additional_Number_of_Scoring` 评论中的评分将平均值提高到了 7.1。遗憾的是，我们无法检验或证明这一说法，因此很难使用或信任 `Average_Score`, `Additional_Number_of_Scoring` 以及 `Total_Number_of_Reviews` 这些基于我们没有的数据计算得出或引用了我们没有的数据的数值。

更复杂的是，评论数第二多的酒店计算出的平均评分为 8.12，而数据集 `Average_Score` 中给出的评分是 8.1。这个正确的评分只是巧合，还是第一家酒店的数据存在差异？ 

考虑到这些酒店可能是离群值，而大多数数值或许都能对得上 (只是有些数值不知为何对不上) 接下来我们将编写一个简短的程序，探索数据集中的数值，并确定这些数值的正确用法 (或是否应该停用) 这些数值。

> 🚨 注意事项
>
> 处理此数据集时，你将编写代码从文本中计算出某些内容，而无需亲自阅读或分析文本。这正是 NLP 的核心：无需人工参与，即可解读含义或情感。不过，你可能会读到一些负面评论。我建议你不要这样做，因为没有必要。有些评论很荒唐，或者是无关紧要的酒店负面评价，例如“天气不太好”——这并非酒店甚至任何人所能控制的。但有些评论也有阴暗的一面。有时，负面评论带有种族主义、性别歧视或年龄歧视。这种情况令人遗憾，但对于从公共网站抓取的数据集来说，也在意料之中。有些评论者留下的评论可能令你反感、不适或难过。与其亲自阅读后感到不快，不如让代码来衡量情感。话虽如此，写下这类内容的评论者只是少数，但他们确实存在。 

## 练习 - 数据探索
### 加载数据

通过目视检查数据已经足够了，现在你将编写一些代码并得出一些答案! 本节使用 pandas 库。你的首要任务是确保能够加载和读取 CSV 数据。pandas 库提供了快速的 CSV 加载器，加载结果会像前几课一样存入一个 dataframe。我们要加载的 CSV 有超过 50 万行，但只有 17 列。pandas 提供了许多强大的 dataframe 操作方式，包括对每一行执行操作。 

从本课这里开始，我们会提供代码片段、一些代码说明，以及对结果含义的讨论。请使用附带的 _notebook.ipynb_ 编写代码。

先从加载你将要使用的数据文件开始：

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

现在数据已经加载，我们可以对它执行一些操作。请将这段代码保留在程序顶部，以便用于接下来的部分。

## 探索数据

在本例中，数据已经 <em>清理</em>, 这意味着数据已可直接使用，不含可能干扰仅针对英文字符的算法的其他语言字符。 

✅ 你可能需要先对数据进行一些处理和格式调整，然后才能应用 NLP 技术，但这次不需要。如果需要处理非英语字符，你会如何处理？

花点时间确认数据加载后，你可以用代码对其进行探索。很容易会想要关注 `Negative_Review` 和 `Positive_Review` 列。它们包含供 NLP 算法处理的自然语言文本。不过，先等等! 在开始 NLP 和情感分析之前，你应该按照下面的代码进行检查，确认数据集给出的值是否与使用 pandas 计算出的值一致。

## Dataframe 操作

本课的第一个任务是编写代码检查 dataframe，确认以下断言是否正确 (且不对其进行更改).

> 与许多编程任务一样，完成这项任务的方法有很多，但建议尽量采用最简单、最容易的方法，尤其是这样日后重新查看代码时更容易理解。对于 dataframe，有一套全面的 API，通常能让你高效地完成所需操作。

请将以下问题视为编程任务，并尝试在不查看答案的情况下作答。 

1. 打印出 <em>形状</em> 即你刚刚加载的 dataframe 的形状 (形状指行数和列数)
2. 计算评论者国籍的频数：
   1. 该列有多少个不同的值 `Reviewer_Nationality` 它们分别是什么？
   2. 数据集中最常见的评论者国籍是什么 (打印国家和评论数量)?
   3. 接下来最常出现的 10 个国籍是什么，它们的频数分别是多少？
3. 评论数量最多的前 10 个评论者国籍中，每个国籍最常被评论的酒店是什么？
4. 每家酒店有多少条评论 (酒店的频数) 在数据集中是多少？
5. 虽然数据集中每家酒店都有一个 `Average_Score` 列，但你也可以计算平均分 (即对数据集中每家酒店的所有评论者评分取平均值)。在 dataframe 中新增一列，列标题为 `Calc_Average_Score` 并填入计算出的平均值。 
6. 是否有酒店的 (四舍五入到小数点后 1 位) `Average_Score` 相同，且 `Calc_Average_Score`?
   1. 尝试编写一个 Python 函数，将一个 Series (行) 作为参数，比较其中的值，并在值不相等时打印一条消息。然后使用该 `.apply()` 方法，将函数应用于每一行。
7. 计算并打印出列值为 `Negative_Review` “No Negative”的行数 
8. 计算并打印出列值为 `Positive_Review` “No Positive”的行数
9. 计算并打印出列值为 `Positive_Review` “No Positive”的行数 <strong>且</strong> `Negative_Review` 值为“No Negative”的行数
### 代码答案

1. 打印出 <em>形状</em> 即你刚刚加载的 dataframe 的形状 (形状指行数和列数)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. 计算评论者国籍的频数：

   1. 该列有多少个不同的值 `Reviewer_Nationality` 它们分别是什么？
   2. 数据集中最常见的评论者国籍是什么 (打印国家和评论数量)?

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

   3. 接下来最常出现的 10 个国籍是什么，它们的频数分别是多少？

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

3. 评论数量最多的前 10 个评论者国籍中，每个国籍最常被评论的酒店是什么？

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

4. 每家酒店有多少条评论 (酒店的频数) 在数据集中是多少？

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
   
   你可能会注意到，数据集中统计的 <em>数量</em> 结果与 `Total_Number_of_Reviews`中的数值不符。我们无法确定数据集中的这个值代表的是酒店的评论总数（但并非所有评论都被抓取），还是通过其他方式计算得出的。 `Total_Number_of_Reviews` 因此，模型中不会使用

5. 虽然数据集中每家酒店都有一个 `Average_Score` 列，但你也可以计算平均分 (即对数据集中每家酒店的所有评论者评分取平均值)。在 dataframe 中新增一列，列标题为 `Calc_Average_Score` 并填入计算出的平均值。打印出这些列 `Hotel_Name`, `Average_Score`以及 `Calc_Average_Score`.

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

   你可能还会想知道 `Average_Score` 这个值为何有时与计算出的平均分不同。我们无法确定为什么有些值相同，而另一些却有差异，因此在这种情况下，最稳妥的做法是使用已有的评论评分自行计算平均值。话虽如此，差异通常很小。以下是数据集平均值与计算平均值偏差最大的酒店：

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

   只有一家酒店的评分差异大于 1，这意味着我们大概可以忽略这种差异，使用计算出的平均分。

6. 计算并打印出列值为 `Negative_Review` “No Negative”的行数 

7. 计算并打印出列值为 `Positive_Review` “No Positive”的行数

8. 计算并打印出列值为 `Positive_Review` “No Positive”的行数 <strong>且</strong> `Negative_Review` 值为“No Negative”的行数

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

## 另一种方法

另一种无需 Lambda 的计数方法是使用 sum 对行进行计数：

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

   你可能已经注意到，有 127 行的 `Negative_Review` 和 `Positive_Review` 列的值分别同时为“No Negative”和“No Positive”。这意味着评论者给酒店打了数值评分，但没有写正面或负面评论。幸运的是，这类行数量很少 (127 行，占 515738 行的 0.02%)，因此它们很可能不会在任何特定方向上扭曲我们的模型或结果。不过，你可能没想到一个评论数据集里会有完全没有评论的行，所以值得探索数据，找出这类行。

现在你已经探索了数据集，下一课将筛选数据并添加情感分析。

---
## 🚀挑战

正如我们在前几课中看到的，本课展示了在对数据执行操作之前，充分了解数据及其特性有多么重要。尤其是基于文本的数据，更需要仔细审查。深入研究各种文本密集型数据集，看看能否发现可能导致模型偏差或情感倾向失衡的因素。 

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## 复习与自学

学习 [这条关于 NLP 的学习路径](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) 了解构建语音和文本密集型模型时可以尝试的工具。

## 作业 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->