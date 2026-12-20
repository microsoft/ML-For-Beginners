# 自然语言处理简介

本课将简要介绍 <em>自然语言处理</em>, 这是 <em>计算语言学</em>.

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## 简介

自然语言处理（简称 NLP）是机器学习应用最广泛、并已用于生产软件的领域之一。

✅ 你能想到日常使用的软件中，哪些可能嵌入了自然语言处理技术吗？你常用的文字处理程序或移动应用呢？

你将学习：

- <strong>语言的概念</strong>. 语言是如何发展的，以及主要的研究领域有哪些。
- <strong>定义与概念</strong>. 你还将学习计算机处理文本的相关定义和概念，包括句法分析、语法，以及识别名词和动词。本课包含一些编程任务，并将介绍若干重要概念，你将在后续课程中学习如何编写代码实现它们。

## 计算语言学

计算语言学是一个经过数十年研究与发展的领域，研究计算机如何处理语言，甚至理解、翻译语言并用语言交流。自然语言处理 (NLP) 是一个相关领域，重点关注计算机如何处理“自然”语言，也就是人类语言。

### 示例——手机听写

如果你曾对着手机口述而不是打字，或向虚拟助手提问，那么你的语音就会被转换成文本，然后经过处理，或从你所说的语言中进行 <em>句法分析</em> 。随后，检测到的关键词会被处理成手机或助手能够理解并据此采取行动的形式。

![理解](../../../../translated_images/zh-CN/comprehension.619708fc5959b0f6.webp)
> 真正理解语言并不容易! 图片作者： [Jen Looper](https://twitter.com/jenlooper)

### 这项技术是如何实现的？

这之所以可行，是因为有人编写了一个计算机程序来完成这件事。几十年前，一些科幻作家曾预测，人们将主要通过讲话与计算机交流，而计算机总能准确理解他们的意思。遗憾的是，事实证明这比许多人想象的要难。如今我们对这个问题的理解已经深入得多，但要实现“完美”的自然语言处理，在理解句子含义方面仍然面临重大挑战。尤其是理解幽默，或检测句子中的讽刺等情绪时，这个问题特别棘手。

此时，你可能会想起在学校上语法课的情景，老师讲解了句子中的各个语法成分。在一些国家，学生会把语法和语言学作为一门独立课程来学习；但在许多国家，这些内容是语言学习的一部分：可能是你在小学学习的母语，学习 (读写) ；也可能是在中学或高中学习的第二语言。如果你不擅长区分名词和动词，或副词和形容词，也不必担心!

如果你觉得难以区分 <em>一般现在时</em> 和 <em>现在进行时</em>, ，你并不孤单。即使是母语使用者，也有很多人觉得这很难。好消息是，计算机非常擅长应用形式化规则，你将学习编写代码，让计算机像人一样对句子进行 <em>句法分析</em> 。之后你将探讨更大的挑战：理解句子的 <em>含义</em>, 和 <em>情感倾向</em>, 。

## 先决条件

学习本课的主要先决条件是能够阅读并理解本课所用的语言。本课没有需要解决的数学题或方程。虽然原作者用英语编写了本课，但本课也被翻译成了其他语言，所以你读到的内容可能是译文。其中会使用多种不同语言的示例 (来比较不同语言的语法规则)。这些示例 <em>不会</em> 翻译，但说明文字会翻译，因此应该不难理解其含义。

编程任务将使用 Python，示例使用的是 Python 3.8。

本节中，你需要使用：

- **Python 3 基础知识**.  Python 3 编程语言基础知识。本课会用到输入、循环、文件读取和数组。
- **Visual Studio Code + 扩展**. 我们将使用 Visual Studio Code 及其 Python 扩展。你也可以使用自己选择的 Python IDE。
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) 是一个简化的 Python 文本处理库。请按照 TextBlob 网站上的说明在系统中安装它 (并按下方所示安装语料库):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 提示：你可以直接在 VS Code 环境中运行 Python。更多信息请查看 [文档](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) 。

## 与机器对话

让计算机理解人类语言的尝试可以追溯到几十年前。最早关注自然语言处理的科学家之一是 *艾伦·图灵*.

### “图灵测试”

图灵在研究 <em>人工智能</em> 时（20 世纪 50 年代），曾思考是否可以让人类与计算机通过对话进行测试 (，并以打字的方式交流) ，而对话中的人类无法确定自己是在与另一个人还是计算机交谈。

如果经过一段时间的对话后，人类仍无法判断回答是否来自计算机，那么是否可以说计算机在 <em>思考</em>?

### 灵感来源——“模仿游戏”

这个想法源自一种名为 <em>模仿游戏</em> 的派对游戏：一名提问者独自待在一个房间里，任务是判断另外两个人中谁是男性、谁是女性；这两人 (在另一个房间里) 。提问者可以发送纸条，并必须设法提出问题，让书面回答揭示神秘人物的性别。当然，另一个房间里的玩家会试图通过回答问题来误导或迷惑提问者，同时又装作诚实作答。

### 开发 Eliza

20 世纪 60 年代，麻省理工学院的一位科学家 *Joseph Weizenbaum* 开发了 [*Eliza*](https://wikipedia.org/wiki/ELIZA)，这是一个计算机“治疗师”，会向人类提问，并表现得仿佛理解他们的回答。然而，虽然 Eliza 能对句子进行句法分析，识别某些语法结构和关键词，从而给出合理的回答，但不能说它真正 <em>理解</em> 句子。如果给 Eliza 一个符合以下格式的句子： "<strong>我很</strong> <u>难过</u>”，它可能会重新排列并替换句子中的词语，生成这样的回答：“你已经 **……有多久了** <u>难过”。</u>". 

这让人觉得 Eliza 理解了这句话，并在追问；但实际上，它只是在改变时态并添加一些词。如果 Eliza 无法识别出自己有对应回答的关键词，就会改为随机给出一个适用于许多不同陈述的回答。例如，用户很容易就能骗过 Eliza；如果用户输入 "<strong>你是</strong> 一辆 <u>自行车</u>”，它可能会回答：“我已经 **……有多久了** 一辆 <u>自行车</u>？”而不是给出更有理有据的回答。

[![与 Eliza 聊天](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 点击上方图片，观看有关原始 ELIZA 程序的视频

> 注意：如果你拥有 ACM 账户，可以阅读 [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) 于 1966 年发表的原始介绍。另外，也可以在 [维基百科](https://wikipedia.org/wiki/ELIZA)

## 练习——编写一个基础对话机器人

像 Eliza 这样的对话机器人，是一种能够引出用户输入，并看似能理解并智能回应的程序。与 Eliza 不同，我们的机器人不会有多条规则来营造智能对话的假象。相反，它只有一种能力：用可能适用于几乎任何简单对话的随机回答，让对话继续下去。

### 计划

构建对话机器人时的步骤：

1. 打印说明，告知用户如何与机器人互动
2. 开始循环
   1. 接收用户输入
   2. 如果用户要求退出，则退出
   3. 处理用户输入并确定回答 (在本例中，回答是从一组通用回答中随机选出的)
   4. 打印回答
3. 返回步骤 2

### 构建机器人

接下来，我们来创建机器人。先定义一些短语。

1. 用 Python 自己创建这个机器人，并使用以下随机回答：

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    以下示例输出可供参考 (用户输入所在的行以 `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    以下是这个任务的一种可能解法 [这里](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀挑战

从上方的“停下来思考”内容中任选一项，尝试用代码实现，或者在纸上用伪代码写出解决方案。

在下一课中，你将学习几种其他的自然语言句法分析和机器学习方法。

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## 复习与自学

请阅读以下参考资料，进一步学习。

### 参考资料

1. Schubert, Lenhart，《计算语言学》， <em>斯坦福哲学百科全书</em> (2020 年春季版)，Edward N. Zalta (编)，网址： <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. 普林斯顿大学《关于 WordNet》。 [WordNet](https://wordnet.princeton.edu/)。普林斯顿大学，2010 年。 

## 作业 

[搜索一个机器人](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->