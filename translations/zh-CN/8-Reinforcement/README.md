# 强化学习简介

强化学习（RL）被视为基本机器学习范式之一，与监督学习和无监督学习并列。RL 的核心是决策：做出正确的决策，或者至少从决策中学习。

想象你有一个模拟环境，例如股票市场。如果实施某项规定，会发生什么？它会产生积极还是消极的影响？如果出现负面情况，你就需要采取这种 _负强化_, 从中吸取教训并改变方向。如果结果是积极的，你就需要以此为基础 _进行正强化_.

![彼得与狼](../../../translated_images/zh-CN/peter.779730f9ba3a8a8d.webp)

> 彼得和他的朋友们需要逃离饥饿的狼! 图片作者： [Jen Looper](https://twitter.com/jenlooper)

## 地区主题：彼得与狼 (俄罗斯)

[彼得与狼](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) 是一部由俄罗斯作曲家创作的音乐童话 [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev)。故事讲述了年轻的先锋彼得勇敢地走出家门，来到森林空地追赶狼。在本节中，我们将训练机器学习算法来帮助彼得：

- <strong>探索</strong> 周围区域并绘制最优导航地图
- <strong>学习</strong> 如何使用滑板并保持平衡，以便更快地四处移动。

[![彼得与狼](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 点击上方图片，收听 Prokofiev 创作的《彼得与狼》

## 强化学习

在前面的章节中，你已经看过两种机器学习问题的示例：

- <strong>监督学习</strong>, 我们拥有可为要解决的问题提供示例解法的数据集。 [分类](../4-Classification/README.md) 和 [回归](../2-Regression/README.md) 都是监督学习任务。
- <strong>无监督学习</strong>, 我们没有带标签的训练数据。无监督学习的主要示例是 [聚类](../5-Clustering/README.md).

本节将向你介绍一种不需要带标签训练数据的新型学习问题。这类问题有几种类型：

- **[半监督学习](https://wikipedia.org/wiki/Semi-supervised_learning)**, 我们拥有大量未标记数据，可用于对模型进行预训练。
- **[强化学习](https://wikipedia.org/wiki/Reinforcement_learning)**, 智能体通过在某个模拟环境中进行试验来学习如何行动。

### 示例——电脑游戏

假设你想教电脑玩游戏，例如国际象棋，或者 [超级马里奥](https://wikipedia.org/wiki/Super_Mario)。要让电脑玩游戏，我们需要它预测在每种游戏状态下应采取哪一步。虽然这看起来像是一个分类问题，但事实并非如此——因为我们没有包含状态及其对应动作的数据集。虽然我们可能拥有一些数据，例如现有的国际象棋对局或玩家玩 Super Mario 的录像，但这些数据很可能不足以涵盖足够多的可能状态。

我们不去寻找现有的游戏数据，而是 <strong>强化学习</strong> (RL) 基于这样一种理念： <em>让电脑反复进行游戏</em> 并观察结果。因此，要应用强化学习，我们需要两样东西：

- <strong>一个环境</strong> 和 <strong>一个模拟器</strong> 它们能让我们反复进行游戏。这个模拟器会定义所有游戏规则，以及可能的状态和动作。

- <strong>一个奖励函数</strong>, 用于告知我们每一步或每局游戏的表现如何。

其他类型的机器学习与 RL 之间的主要区别在于，RL 通常要到游戏结束时才能知道我们是赢是输。因此，我们无法单独判断某一步是否有益——只有在游戏结束时才能获得奖励。我们的目标是设计出能够在不确定条件下训练模型的算法。我们将学习一种名为 **Q-learning**.

## 课程

1. [强化学习与 Q-learning 简介](1-QLearning/README.md)
2. [使用 Gymnasium 仿真环境](2-Gym/README.md)

## 致谢

《强化学习简介》由 [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->