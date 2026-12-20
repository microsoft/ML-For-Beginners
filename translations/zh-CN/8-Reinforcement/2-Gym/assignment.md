# 训练 Mountain Car

[Gymnasium](https://gymnasium.farama.org/) 的设计使得所有环境都提供相同的 API，也就是相同的方法 `reset`, `step` 和 `render`，以及相同的 <strong>动作空间</strong> 和 <strong>观测空间</strong>. 具体来说， `reset()` 返回 `(observation, info)`, `step(action)` 返回 `(observation, reward, terminated, truncated, info)`，而渲染则通过 `render_mode` 调用时进行配置 `gym.make(...)`。因此，只需进行极少的代码更改，就应该能够将相同的强化学习算法应用于不同的环境。

## Mountain Car 环境

[Mountain Car 环境](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) 包含一辆困在山谷中的汽车：

<img src="../../../../translated_images/zh-CN/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

目标是走出山谷并夺取旗帜，每一步执行以下操作之一：

| 值 | 含义 |
|---|---|
| 0 | 向左加速 |
| 1 | 不加速 |
| 2 | 向右加速 |

然而，这个问题的主要难点在于，汽车的发动机动力不足，无法一次性爬上山。因此，成功的唯一方法是来回行驶以积累动量。

观测空间仅由两个值组成：

| 编号 | 观测值  | 最小值 | 最大值 |
|-----|--------------|-----|-----|
|  0  | 汽车位置 | -1.2| 0.6 |
|  1  | 汽车速度 | -0.07 | 0.07 |

Mountain Car 的奖励机制相当棘手：

 * 智能体会获得 `-1` 的奖励，直到回合结束，以此鼓励它尽可能少用步数到达旗帜 (注册的奖励阈值为 `-110`).

当汽车到达位置 `>= 0.5` (`terminated=True`)的旗帜处，或达到 200 步的时间限制时，回合结束 (`truncated=True`).
## 说明

调整我们的强化学习算法以解决 Mountain Car 问题。请从现有的 [notebook.ipynb](notebook.ipynb) 代码开始，替换新环境，更改状态离散化函数，并尝试以最少的代码修改让现有算法进行训练。通过调整超参数来优化结果。

> <strong>注意</strong>: 可能需要调整超参数才能使算法收敛。 
## 评分标准

| 评估标准 | 优秀 | 合格 | 有待改进 |
| -------- | --------- | -------- | ----------------- |
|          | 成功从 CartPole 示例中调整了 Q-Learning 算法，只进行了极少的代码修改，并能够在 200 步内解决夺取旗帜的问题。 | 采用了从互联网上获取的新 Q-Learning 算法，但文档完善；或者调整了现有算法，但未达到预期结果 | 学生未能成功采用任何算法，但已为解决问题迈出了实质性步伐 (实现了状态离散化、Q 表数据结构等。) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->