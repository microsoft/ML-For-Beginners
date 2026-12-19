# 常见的自然语言处理任务和技术

对于大多数 <em>自然语言处理</em> 任务而言，需要对要处理的文本进行拆分、检查，并存储结果或将其与规则和数据集交叉引用。这些任务可以让程序员推导出文本中词语的 _含义_ 或 _意图_ 或仅仅是 _频率_ 。

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/33)

让我们来了解文本处理中常用的技术。结合机器学习，这些技术可以帮助你高效地分析大量文本。不过，在将机器学习应用于这些任务之前，我们先来了解自然语言处理专家会遇到的问题。

## 自然语言处理中的常见任务

分析文本有多种方式。你可以执行不同的任务，并借此了解文本、得出结论。通常，你会按一定顺序执行这些任务。

### 分词

大多数自然语言处理算法首先要做的可能就是将文本拆分成词元，也就是单词。听起来很简单，但要考虑标点符号，以及不同语言中的词语和句子分隔符，因此处理起来可能并不容易。你可能需要使用各种方法来确定分界位置。

![分词](../../../../translated_images/zh-CN/tokenization.1641a160c66cd2d9.webp)
> 对《 <strong>傲慢与偏见</strong>. 信息图作者： [Jen Looper](https://twitter.com/jenlooper)

### 词嵌入

[词嵌入](https://wikipedia.org/wiki/Word_embedding) 是一种将文本数据转换为数值的方式。词嵌入会以这样的方式进行：含义相近或经常一起使用的词会聚集在一起。

![词嵌入](../../../../translated_images/zh-CN/embedding.2cf8953c4b3101d1.webp)
> “我非常敬重你的神经，它们是我的老朋友。”——《 <strong>傲慢与偏见</strong>. 信息图作者： [Jen Looper](https://twitter.com/jenlooper)

✅ 试试 [这个有趣的工具](https://projector.tensorflow.org/) 来体验词嵌入。点击某个词会显示相似词组成的簇：“toy”会与“disney”“lego”“playstation”和“console”聚在一起。

### 句法分析与词性标注

每个经过分词的词都可以标注词性——名词、动词或形容词。句子 `the quick red fox jumped over the lazy brown dog` 可以进行词性标注，例如 fox = 名词，jumped = 动词。

![句法分析](../../../../translated_images/zh-CN/parse.d0c5bbe1106eae8f.webp)

> 对《 <strong>傲慢与偏见</strong>. 信息图作者： [Jen Looper](https://twitter.com/jenlooper)

句法分析是识别句子中各个词之间关系的过程——例如， `the quick red fox jumped` 是一个与 `lazy brown dog` 序列不同的“形容词-名词-动词”序列。  

### 词语和短语频率

分析大量文本时，一个有用的做法是建立一个词典，记录每个感兴趣的词或短语及其出现频率。短语 `the quick red fox jumped over the lazy brown dog` 在该文本中的出现频率为 2。

来看一个统计词频的文本示例。Rudyard Kipling 的诗《The Winners》中有这样一节：

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

根据需要，短语频率统计可以区分大小写，也可以不区分大小写；短语 `a friend` 的出现频率为 2，而 `the` 的出现频率为 6，并且 `travels` 的出现频率为 2。

### N 元语法

文本可以拆分为由固定数量词语组成的序列：一个词称为 (一元语法)，两个词称为 (二元语法)，三个词称为 (三元语法) ，由任意数量词语组成的序列称为 (N 元语法).

例如， `the quick red fox jumped over the lazy brown dog` 当 n 元语法的 n 值为 2 时，会生成以下 n 元语法：

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

可以把它想象成一个在句子上滑动的窗口，这样可能更容易理解。下面是由 3 个词组成的 n 元语法示例；每个句子中的 n 元语法都以粗体标出：

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![n 元语法滑动窗口](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> n 元语法值为 3：信息图作者： [Jen Looper](https://twitter.com/jenlooper)

### 名词短语提取

大多数句子中都有一个名词充当句子的主语或宾语。在英语中，名词前面通常会有“a”“an”或“the”，因此往往很容易识别。通过“提取名词短语”来识别句子的主语或宾语，是自然语言处理中尝试理解句意时的一项常见任务。

✅ 在句子“I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.”中，你能找出名词短语吗？

在句子 `the quick red fox jumped over the lazy brown dog` 中，有 2 个名词短语： **quick red fox** 和 **lazy brown dog**.

### 情感分析

可以分析句子或文本的情感，也就是它有多 <em>积极</em> 或 <em>消极</em> 。情感以 <em>极性</em> 和 *客观性/主观性*. 来衡量。极性的取值范围是 -1.0 到 1.0 (（从消极到积极）) ，客观性和主观性的取值范围是 0.0 到 1.0 (（从最客观到最主观）).

✅ 之后你会了解到，使用机器学习判断情感有多种方法。一种方法是准备一份由人类专家标注为积极或消极的词语和短语列表，并将该模型应用于文本以计算极性分数。你能看出这种方法在某些情况下效果如何，又在哪些情况下效果不佳吗？

自然语言处理工具会从用于构建它们的文本中学习模式，因此在不同语言、方言和文化背景下，它们的表现可能不同。情感分数可能无法捕捉讽刺、习语、否定表达或上下文对话。应将分数视为值得进一步探究的线索，而不是对某个人的评判。

### 词形变化

词形变化可以根据一个词得到它的单数或复数形式。

### 词形还原

一个 <em>词元</em> 是一组词的词根或词头，例如 *flew*, *flies*, *flying* 它们的词元都是动词 *fly*.

对于自然语言处理研究人员来说，还有一些实用的数据库，尤其是：

### WordNet

[WordNet](https://wordnet.princeton.edu/) 是一个词语数据库，收录了多种不同语言中的词语、同义词、反义词以及许多其他信息。在尝试构建翻译工具、拼写检查器或任何类型的语言工具时，它非常有用。

## 自然语言处理库

幸运的是，你不必自己构建所有这些技术，因为有许多优秀的 Python 库可供使用，让并非自然语言处理或机器学习专业领域的开发者也能更轻松地使用它们。接下来的课程会提供更多示例；在这里，你将学习一些有用的示例，为下一个任务做好准备。

### 练习——使用 `TextBlob` 库

我们来使用一个名为 TextBlob 的库，它包含了适用于这些任务的实用 API。TextBlob“站在 [NLTK](https://nltk.org) 和 [pattern](https://github.com/clips/pattern)这两位巨人的肩膀上，并且能与二者很好地协同工作。”它的 API 中内置了相当多的机器学习功能。

> 注意：TextBlob 提供了一份实用的 [快速入门](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) 指南，推荐有经验的 Python 开发者阅读 

尝试识别 <em>名词短语</em>, 时，TextBlob 提供了多种提取器选项来查找名词短语。 

1. 看一下 `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > 这里发生了什么？ [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) 是“一个使用基于 ConLL-2000 训练语料库训练的分块解析器的名词短语提取器”。ConLL-2000 指的是 2000 年计算语言学习会议。该会议每年都会举办研讨会，探讨自然语言处理中的棘手问题；2000 年的主题是名词块识别。研究人员使用《华尔街日报》训练了一个模型，其中“第 15 至 18 节作为训练数据 (211727 个词元) 第 20 节作为测试数据 (47377 个词元)”。你可以阅读这篇 [共享任务论文](https://aclanthology.org/W00-0726/) 以及 [结果](https://ifarm.nl/erikt/research/np-chunking.html).

### 挑战——用自然语言处理改进你的机器人

在上一课中，你构建了一个非常简单的问答机器人。现在，你将通过分析用户输入的情感并输出与情感相匹配的回复，让 Marvin 显得更有同理心。你还需要识别一个 `noun_phrase` 并询问相关内容。

构建一个更好的对话机器人的步骤：

1. 打印说明，告知用户如何与机器人交互
2. 开始循环 
   1. 接收用户输入
   2. 如果用户请求退出，则退出
   3. 处理用户输入并确定合适的情感回复
   4. 如果检测到情感相关的名词短语，则将其复数化，并询问用户关于该主题的更多信息
   5. 打印回复
3. 返回步骤 2，继续循环

下面是使用 TextBlob 判断情感的代码片段。请注意，只有四种 <em>程度</em> 的情感回复 (如果愿意，你可以添加更多种):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

下面是一些示例输出，可供参考 (用户输入所在的行以 >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

开头 [这里](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ 知识检查

1. 你觉得这些富有同理心的回复会“骗过”某人，让他以为机器人真的理解了自己吗？
2. 识别名词短语会让机器人显得更“可信”吗？
3. 为什么从句子中提取“名词短语”会是一件有用的事？

---

完成上一项知识检查中的机器人，并找朋友测试一下。它能骗过他们吗？你能让你的机器人显得更“可信吗”？

## 🚀挑战

选择上一项知识检查中的一个任务并尝试实现它。找朋友测试一下机器人。它能骗过他们吗？你能让你的机器人显得更“可信吗”？

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## 复习与自学

接下来的几节课中，你将进一步学习情感分析。可以阅读这些文章，研究这项有趣的技术： [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## 作业 

[让机器人进行应答](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->