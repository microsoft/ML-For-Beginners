# 后记：现实世界中的机器学习


![现实世界中的机器学习概览（手绘笔记）](../../../../translated_images/zh-CN/ml-realworld.26ee274671615577.webp)
> 手绘笔记作者： [Tomomi Imura](https://www.twitter.com/girlie_mac)

在本课程中，你学习了许多准备训练数据和创建机器学习模型的方法。你构建了一系列经典的回归、聚类、分类、自然语言处理和时间序列模型。恭喜! 现在，你可能会想知道这一切是为了什么……这些模型在现实世界中有哪些应用？

虽然人工智能通常会利用深度学习，并因此在业界引起了广泛关注，但经典机器学习模型仍有许多有价值的应用。你今天甚至可能已经在使用其中一些应用! 在本课中，你将了解八个不同的行业和专业领域如何使用这类模型，让应用变得性能更好、更可靠、更智能，也能为用户创造更多价值。

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 金融

金融领域为机器学习提供了许多机会。该领域的许多问题都适合使用机器学习建模并解决。

### 信用卡欺诈检测

我们在本课程前面学习过 [k-means 聚类](../../5-Clustering/2-K-Means/README.md) ，但它如何用于解决信用卡欺诈相关的问题呢？

在一种称为 <strong>异常值检测</strong>. 的信用卡欺诈检测技术中，k-means 聚类非常有用。异常值，即一组数据中的观测偏差，可以告诉我们信用卡是否在正常使用，还是发生了异常情况。如下方链接的论文所示，你可以使用 k-means 聚类算法对信用卡数据进行分类，并根据每笔交易看起来有多异常，将其分配到相应的簇中。然后，你可以评估风险最高的簇，判断其中是欺诈交易还是合法交易。
[参考资料](https://ijariie.com/manuscript/4783)

### 财富管理

在财富管理领域，个人或公司代表客户管理投资。他们的工作是长期维持并增加财富，因此选择表现良好的投资至关重要。

评估某项投资表现的一种方法是使用统计回归。 [线性回归](../../2-Regression/1-Tools/README.md) 是了解基金相对于某个基准表现如何的有效工具。我们还可以推断回归结果在统计上是否显著，或者会对客户的投资产生多大影响。你甚至可以使用多元回归进一步扩展分析，将其他风险因素纳入考量。有关如何将此方法用于特定基金的示例，请参阅下方关于使用回归评估基金表现的论文。
[参考资料](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 教育

教育领域也是一个非常有趣的机器学习应用领域。这里有许多值得解决的问题，例如检测考试或论文中的作弊行为，或处理批改过程中的偏见——无论这种偏见是有意还是无意的。

### 预测学生行为

[Coursera](https://www.coursera.org/)是一家在线开放课程提供商，其技术博客介绍了许多工程决策。在这个案例研究中，他们绘制了一条回归线，试图探究较低的 NPS (净推荐值) 评分与课程留存率或辍课率之间是否存在相关性。
[参考资料](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### 减少偏见

[Grammarly](https://grammarly.com)是一款检查拼写和语法错误的写作助手，它在其产品中使用了先进的 [自然语言处理系统](../../6-NLP/README.md) 。他们在技术博客上发布了一篇有趣的案例研究，介绍如何处理机器学习中的性别偏见；我们在 [公平性入门课程](../../1-Introduction/3-fairness/README.md).
[中也学过这个主题。参考资料](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 零售

零售业无疑可以从机器学习的应用中获益，涵盖从打造更好的客户体验到以最佳方式管理库存等方方面面。

### 个性化客户体验

Wayfair 是一家销售家具等家居用品的公司，帮助客户找到符合其品味和需求的商品至关重要。在这篇文章中，该公司的工程师介绍了他们如何使用机器学习和自然语言处理来“为客户呈现合适的结果”。值得注意的是，他们的查询意图引擎使用了实体提取、分类器训练、属性与观点提取，以及客户评论情感标注。这是自然语言处理在在线零售中的一个典型应用案例。
[参考资料](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### 库存管理

像 [StitchFix](https://stitchfix.com)这样创新灵活的公司提供服装寄送服务，严重依赖机器学习来进行推荐和库存管理。事实上，他们的造型团队会与商品团队协作：“我们的一位数据科学家尝试了遗传算法，并将其应用于服装领域，以预测目前尚不存在、但未来可能畅销的服装款式。我们将成果交给商品团队，现在他们可以把它作为工具来使用。”
[参考资料](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 医疗保健

医疗保健领域可以利用机器学习优化研究工作，也能解决患者再入院或阻止疾病传播等物流问题。

### 管理临床试验

临床试验中的毒性是药物制造商非常关注的问题。毒性达到什么程度才可以接受？在这项研究中，通过分析各种临床试验方法，研究人员开发了一种新方法，用于预测临床试验结果的可能性。具体来说，他们能够使用随机森林生成一个 [分类器](../../4-Classification/README.md) ，用来区分不同药物组。
[参考资料](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### 医院再入院管理

医院护理费用高昂，尤其是在患者必须再次入院时。这篇论文介绍了一家公司如何使用机器学习算法预测再入院的可能性，这些算法包括 [聚类](../../5-Clustering/README.md) 。这些簇能帮助分析人员“发现可能存在共同原因的再入院群体”。
[参考资料](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### 疾病管理

在 COVID-19 疫情期间，研究人员比较了 SIR、线性回归、逻辑函数和 ARIMA 模型，以预测病例数。
[参考资料](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 生态与绿色科技

自然和生态系统包含许多敏感系统，动物与自然之间的相互作用是关注重点。准确测量这些系统，并在发生森林火灾或动物数量减少等情况时采取适当行动，非常重要。

### 森林管理

你在之前的课程中学习过 [强化学习](../../8-Reinforcement/README.md) 。在预测自然界的模式时，它非常有用。具体来说，它可用于追踪森林火灾和入侵物种扩散等生态问题。在加拿大，一组研究人员使用强化学习，根据卫星图像构建森林野火动态模型。他们采用了一种创新的“空间扩散过程 (SSP)”，将森林火灾视为“景观中任意一个网格单元里的智能体”。“火灾在任何时刻、从某个位置可以采取的行动包括向北、南、东或西蔓延，或不蔓延。”

这种方法颠倒了常见的强化学习设置，因为相应马尔可夫决策过程 (MDP) 中，野火即时蔓延的动态是一个已知函数。”请通过下方链接进一步了解这组研究人员使用的经典算法。
[参考资料](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### 动物运动感知

虽然深度学习在视觉追踪动物移动方面带来了革命性变化 (你也可以自己构建 [北极熊追踪器](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) ，但经典机器学习在这项任务中仍有用武之地。)。

用于追踪农场动物运动的传感器和物联网设备会用到这类视觉处理技术，但更基础的机器学习技术也可用于预处理数据。例如，在这篇论文中，研究人员使用各种分类算法监测并分析绵羊的姿势。你可能会认出第 335 页上的 ROC 曲线。
[参考资料](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ 能源管理
  
在关于 [时间序列预测](../../7-TimeSeries/README.md)的课程中，我们提到了智能停车计时器的概念，它可以根据供需情况为城镇创造收入。这篇文章详细讨论了聚类、回归和时间序列预测如何结合使用，以帮助预测爱尔兰未来的能源使用量，预测依据是智能电表数据。
[参考资料](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 保险

保险业也是利用机器学习构建并优化可行金融和精算模型的行业之一。 

### 波动性管理

人寿保险提供商 MetLife 公开介绍了他们如何分析并降低金融模型中的波动性。在这篇文章中，你会看到二元分类和有序分类的可视化图表，也会看到预测可视化图表。
[参考资料](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (存档副本)

## 🎨 艺术、文化与文学

以新闻业为例，艺术领域存在许多有趣的问题。假新闻检测是一个重大问题，因为事实证明它会影响人们的观点，甚至可能颠覆民主制度。博物馆也可以在许多方面应用机器学习，从发现文物之间的联系到规划资源。

### 假新闻检测

在当今媒体环境中，检测假新闻已经变成一场猫鼠游戏。在这篇文章中，研究人员建议测试一个结合了我们所学多种机器学习技术的系统，并部署表现最佳的模型：“该系统基于自然语言处理从数据中提取特征，然后使用这些特征训练机器学习分类器，例如朴素贝叶斯、支持向量机 (SVM)、随机森林 (RF)、随机梯度下降 (SGD)和逻辑回归(LR)."
[参考资料](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

这篇文章展示了结合不同机器学习领域如何产生有趣的成果，并有助于阻止假新闻传播并造成实际伤害；在这个案例中，研究的起因是有关 COVID 治疗的谣言传播并引发了暴民暴力。

### 博物馆中的机器学习

随着技术进步，博物馆正处于人工智能革命的前沿，藏品编目和数字化以及发现文物之间的联系都变得更加容易。例如， [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) 等项目正在帮助人们揭开难以查阅的藏品（如梵蒂冈档案馆）中的奥秘。不过，博物馆的运营层面也能从机器学习模型中获益。

例如，芝加哥艺术博物馆构建了模型，用于预测观众感兴趣的内容以及他们何时会参观展览。其目标是让用户每次参观博物馆时，都能获得个性化且经过优化的体验。“在 2017 财年，该模型对参观人数和门票收入的预测准确率达到 99%。”芝加哥艺术博物馆高级副总裁 Andrew Simnick 表示。
[参考资料](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 营销

### 客户细分

最有效的营销策略会根据不同的客户群体采用不同的方式进行定位。聚类分析有助于识别客户群体，从而开展更有针对性的营销。请通过这篇文章进一步了解 [营销中的聚类分析概述](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 挑战

找出另一个能从本课程所学技术中受益的行业，并了解它如何使用机器学习。

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## 复习与自学

Wayfair 的数据科学团队制作了几段有趣的视频，介绍他们如何在公司中使用机器学习。值得 [看看](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## 作业

[机器学习探索挑战](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->