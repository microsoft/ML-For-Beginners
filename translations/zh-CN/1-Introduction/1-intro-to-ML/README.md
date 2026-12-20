# 机器学习简介

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![面向初学者的机器学习——机器学习入门](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 点击上方图片，观看讲解本课的简短视频。

欢迎学习这门面向初学者的经典机器学习课程! 无论你是完全不了解这个主题，还是经验丰富、想要复习某个领域的机器学习从业者，我们都很高兴你能加入! 我们希望为你的机器学习学习之旅打造一个友好的起点，也欢迎你评价、回复并帮助我们改进你的 [反馈](https://github.com/microsoft/ML-For-Beginners/discussions).

[![机器学习简介](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 点击上方图片观看视频：MIT 的 John Guttag 介绍机器学习

---
## 开始学习机器学习

开始学习本课程之前，你需要先设置好电脑，确保能够在本地运行笔记本。

- <strong>通过这些视频配置你的电脑</strong>. 使用以下链接了解 [如何安装 Python](https://youtu.be/CXZYvNRIAKM) 到你的系统中，并 [设置文本编辑器](https://youtu.be/EU8eayHWoZg) 用于开发。
- **学习 Python**. 我们还建议你对以下内容有基本了解： [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott)，这是一种对数据科学家很有用的编程语言，也是本课程中使用的语言。
- **学习 Node.js 和 JavaScript**. 本课程在构建 Web 应用时也会用到几次 JavaScript，因此你需要安装 [node](https://nodejs.org) 和 [npm](https://www.npmjs.com/) ，并安装 [Visual Studio Code](https://code.visualstudio.com/) 以便用于 Python 和 JavaScript 开发。
- **创建 GitHub 帐户**. 既然你是在 [GitHub](https://github.com)上找到我们的，你可能已经有帐户了；如果还没有，请创建一个，然后复刻本课程，供自己使用。 (也欢迎给我们点个星 😊)
- **了解 Scikit-learn**. 熟悉一下 [Scikit-learn](https://scikit-learn.org/stable/user_guide.html)，这是本课程中会提到的一组机器学习库。

---
## 什么是机器学习？

“机器学习”是当今最流行、最常用的术语之一。如果你对技术有所了解，无论从事哪个领域，都很可能至少听说过这个词一次。然而，大多数人并不了解机器学习的运作原理。对于机器学习初学者来说，这个主题有时会让人感到难以招架。因此，了解机器学习究竟是什么，并通过实际示例循序渐进地学习它，非常重要。

---
## 热度曲线

![机器学习热度曲线](../../../../translated_images/zh-CN/hype.07183d711a17aafe.webp)

> Google Trends 显示了“机器学习”一词近期的“热度曲线”

---
## 神秘的宇宙

我们生活在一个充满迷人谜团的宇宙中。Stephen Hawking、Albert Einstein 等伟大的科学家毕生致力于寻找有意义的信息，揭开我们周围世界的奥秘。这就是人类学习的本质：人类的孩子在成长为成年人期间，每年都会学习新事物，并逐渐发现自己所处世界的结构。

---
## 孩子的大脑

孩子的大脑和感官感知周围环境中的事实，并逐渐学会生活中隐藏的模式，这些模式帮助孩子制定逻辑规则，以识别已经学到的模式。人类大脑的学习过程使人类成为这个世界上最复杂的生物。通过不断发现隐藏的模式，并在这些模式的基础上创新，我们能够在一生中不断进步。这种学习能力和不断发展的能力与一个称为 [脑可塑性](https://www.simplypsychology.org/brain-plasticity.html)的概念有关。从表面上看，我们可以从人类大脑的学习过程与机器学习概念之间找到一些鼓舞人心的相似之处。

---
## 人类大脑

人类 [大脑](https://www.livescience.com/29365-human-brain.html) 感知现实世界中的事物，处理感知到的信息，做出合理的决定，并根据具体情况采取某些行动。这就是我们所说的智能行为。当我们为机器编程，让它模拟这种智能行为过程时，就称之为人工智能 (AI).

---
## 一些术语

尽管这些术语容易混淆，但机器学习 (ML) 是人工智能的一个重要子集。 **ML 致力于使用专门的算法，从感知到的数据中提取有意义的信息并发现隐藏的模式，以支持合理的决策过程**.

---
## AI、ML、深度学习

![AI、ML、深度学习、数据科学](../../../../translated_images/zh-CN/ai-ml-ds.537ea441b124ebf6.webp)

> 展示 AI、ML、深度学习和数据科学之间关系的示意图。信息图由 [Jen Looper](https://twitter.com/jenlooper) 根据以下内容创作： [这幅图](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## 涵盖的概念

在本课程中，我们只会介绍初学者必须了解的机器学习核心概念。我们主要使用 Scikit-learn 来讲解所谓的“经典机器学习”。这是一个优秀的库，许多学生都用它来学习基础知识。要理解更广泛的人工智能或深度学习概念，扎实的机器学习基础知识不可或缺，因此我们希望在此提供这些内容。

---
## 在本课程中，你将学习：

- 机器学习的核心概念
- ML 的历史
- ML 与公平性
- 回归类 ML 技术
- 分类类 ML 技术
- 聚类类 ML 技术
- 自然语言处理类 ML 技术
- 时间序列预测类 ML 技术
- 强化学习
- ML 的现实应用

---
## 本课程不会涵盖的内容

- 深度学习
- 神经网络
- AI

为了让学习体验更好，我们会避开神经网络、“深度学习”（即使用神经网络构建多层模型）以及 AI 的复杂内容；这些内容将在另一门课程中讨论。我们还将推出一门数据科学课程，专门关注这个更广阔领域中的相关内容。

---
## 为什么要学习机器学习？

从系统的角度来看，机器学习是指创建能够从数据中学习隐藏模式、从而帮助做出智能决策的自动化系统。

这种思路在一定程度上受到人类大脑学习方式的启发：人类大脑会根据从外部世界感知到的数据学习某些事物。

✅ 花一分钟想想，企业为什么会想要尝试使用机器学习策略，而不是创建一个规则硬编码的引擎。

---
## 数据质量为何重要

高质量的数据能够提升模型性能。即使使用先进的机器学习算法，质量差或含有噪声的数据也可能导致预测不准确。

---
## 机器学习的应用

如今，机器学习的应用几乎无处不在，正如我们社会中流通的数据一样普遍。这些数据由智能手机、联网设备和其他系统生成。鉴于最先进的机器学习算法具有巨大潜力，研究人员一直在探索它们解决多维度、跨学科现实问题的能力，并取得了许多积极成果。

---
## 应用机器学习的示例

<strong>机器学习有许多用途</strong>:

- 根据患者的病史或报告预测其患病的可能性。
- 利用天气数据预测天气事件。
- 理解文本的情感倾向。
- 检测虚假新闻，阻止宣传信息传播。

金融、经济学、地球科学、太空探索、生物医学工程、认知科学，甚至人文学科，都已采用机器学习来解决各自领域中艰巨且需要大量数据处理的问题。

---
## 结论

机器学习通过从现实世界或生成的数据中发现有意义的见解，实现模式发现过程的自动化。它已证明在商业、医疗和金融等领域具有很高的价值。

由于机器学习的广泛应用，在不久的将来，无论身处哪个领域，了解机器学习基础知识都将成为必备技能。

---
# 🚀 挑战

在纸上或使用 [Excalidraw](https://excalidraw.com/)这类在线应用，画出你对 AI、ML、深度学习和数据科学之间差异的理解。再补充一些想法，说明这些技术各自适合解决哪些问题。

# [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# 复习与自主学习

若想进一步了解如何在云端使用 ML 算法，请按照此 [学习路径](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

学习 [学习路径](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) 了解 ML 基础知识。

---
# 作业

[开始上手](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->