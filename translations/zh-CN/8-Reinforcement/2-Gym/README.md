# CartPole 滑冰

上一课中我们解决的问题可能看起来像个玩具问题，不太适用于现实场景。但事实并非如此，因为许多现实问题也有类似情形——包括下国际象棋或围棋。它们之所以相似，是因为我们同样有一个带有既定规则的棋盘，以及一个 <strong>离散状态</strong>.

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## 简介

在本课中，我们将把 Q-Learning 的相同原理应用于一个具有 <strong>连续状态</strong>, 的问题，也就是说，状态由一个或多个实数组成。我们将解决以下问题：

> <strong>问题</strong>: 如果 Peter 想逃离狼群，他需要能够移动得更快。我们将了解 Peter 如何学会滑冰，尤其是如何保持平衡，并使用 Q-Learning。

![大逃亡!](../../../../translated_images/zh-CN/escape.18862db9930337e3.webp)

> Peter 和他的朋友们想出了逃离狼群的办法! 图片作者： [Jen Looper](https://twitter.com/jenlooper)

我们将使用一种简化的平衡问题，称为 **CartPole** 问题。在 CartPole 世界中，我们有一个可以左右移动的水平滑块，目标是在滑块上方平衡一根竖直的杆子。

<img alt="a cartpole" src="../../../../translated_images/zh-CN/cartpole.b5609cc0494a14f7.webp" width="200"/>

## 先决条件

在本课中，我们将使用 **Gymnasium** (它是旧版 OpenAI Gym 的后续维护版本) 来模拟不同的 <strong>环境</strong>. 你可以在本地运行本课代码 (例如，在 Visual Studio Code 或 Jupyter Notebook 中)，此时创建一个环境会 `render_mode="human"` 在新窗口中打开模拟。在没有显示器的无头或云环境中运行时，请省略 `render_mode` 在训练期间，或使用 `render_mode="rgb_array"` 将帧保存为图像。

## Gymnasium

在上一课中，游戏规则和状态由我们自己定义的 `Board` 类提供。在这里，我们将使用一种特殊的 <strong>模拟环境</strong>, 来模拟平衡杆背后的物理过程。用于训练强化学习算法的最流行模拟库之一是 [Gymnasium](https://gymnasium.farama.org/)，它由 [Farama Foundation](https://farama.org/)维护。使用 Gymnasium，我们可以创建不同的 <strong>环境</strong>, 涵盖从经典控制问题（如 CartPole）到 Atari 游戏等内容。

> <strong>注意</strong>: 你可以在以下文档中探索其他经典控制环境： [Gymnasium 文档](https://gymnasium.farama.org/environments/classic_control/).

首先，让我们安装 Gymnasium (包括 `classic-control` 用于 CartPole 渲染的额外组件) 并导入所需的库 (代码块 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## 练习——初始化 CartPole 环境

要处理 CartPole 平衡问题，我们需要初始化相应的环境。每个环境都关联着：

- <strong>观察空间</strong> 它定义了我们从环境中接收到的信息结构。对于 CartPole 问题，我们会收到杆子的位置、速度以及其他一些值。

- <strong>动作空间</strong> 它定义了可能的动作。在我们的例子中，动作空间是离散的，包含两个动作—— <strong>向左</strong> 和 <strong>向右</strong>. (代码块 2)

1. 要使用本地显示窗口初始化环境，请传入 `render_mode="human"` 到 `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

要了解环境如何运行，让我们进行一个持续 100 步的短暂模拟。每一步中，我们都会提供一个待执行的动作——在这次模拟中，我们只会随机选择一个动作，从 `action_space`. 

1. 运行下面的代码并查看结果。由于创建环境时使用了 `render_mode="human"`，Gymnasium 会自动渲染每一步——无需手动调用 `env.render()` 。每个回合结束时都要重置环境 (`terminated or truncated`).

    ✅ 请记住，最好在本地安装的 Python 环境中运行此代码! (代码块 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    你应该会看到类似这样的图像：

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. 模拟期间，我们需要获取观察结果，以便决定如何行动。在 Gymnasium 中， `reset()` 会返回 `(observation, info)`，而 `step()` 会返回五个值：当前观察结果、奖励、一个 `terminated` 标志 (杆子倒下或小车离开边界)、一个 `truncated` 标志 (回合达到最大步数限制)，以及一个 `info` 字典。当 `terminated` 或 `truncated` 时，一个回合就会结束 `True`: (代码块 4)

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"{obs} -> {rew}")

    env.close()
    ```

    你最终会在笔记本输出中看到类似内容：

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    模拟的每一步都会返回一个观察向量，其中包含以下值：
    - 小车位置
    - 小车速度
    - 杆子角度
    - 杆子的旋转速率

1. 获取这些数值的最小值和最大值： (代码块 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    你可能还会注意到，模拟每一步的奖励值始终为 1。这是因为我们的目标是尽可能长时间地存活，也就是让杆子在尽可能长的时间内保持相对竖直。

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## 状态离散化

在 Q-Learning 中，我们需要构建一个 Q-Table，定义每个状态下要采取的操作。为了做到这一点，状态必须是 <strong>离散的</strong>, 更准确地说，它应当包含有限个离散值。因此，我们需要以某种方式 <strong>离散化</strong> 观察结果，将它们映射到有限个状态。

我们可以通过几种方式实现：

- <strong>划分区间</strong>. 如果我们知道某个值的取值区间，就可以将该区间划分成若干个 <strong>箱</strong>, 然后用该值所属箱的编号替换原值。这可以通过 numpy 的 [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) 方法实现。在这种情况下，我们可以准确知道状态大小，因为它取决于我们为离散化选择的箱数。
  
✅ 我们可以使用线性插值，将数值映射到某个有限区间内 (例如，从 -20 到 20)，然后通过四舍五入将数值转换为整数。这样对状态大小的控制会稍弱一些，尤其是在我们不知道输入值确切范围时。例如，在我们的例子中，4 个值中有 2 个没有上界/或下界，这可能导致状态数量无限。

在我们的例子中，我们将采用第二种方法。稍后你会发现，尽管没有定义上界/或下界，但这些值很少超出某些有限区间，因此具有极端值的状态会非常少见。

1. 下面这个函数会接收模型的观察结果，并生成一个由 4 个整数值组成的元组： (代码块 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. 我们也来探索另一种使用箱进行离散化的方法： (代码块 7)

    ```python
    def create_bins(i, num):
        return np.arange(num + 1) * (i[1] - i[0]) / num + i[0]

    print("Sample bins for interval (-5,5) with 10 bins\n", create_bins((-5, 5), 10))

    ints = [(-5, 5), (-2, 2), (-0.5, 0.5), (-2, 2)]  # intervals of values for each parameter
    nbins = [20, 20, 10, 10]  # number of bins for each parameter
    bins = [create_bins(ints[i], nbins[i]) for i in range(4)]

    def discretize_bins(x):
        return tuple(int(np.digitize(x[i], bins[i])) for i in range(4))
    ```

1. 现在让我们进行一次短暂模拟，并观察环境中的离散值。可以尝试使用 `discretize` 和 `discretize_bins` ，看看是否有区别。

    ✅ discretize_bins 会返回箱的编号，编号从 0 开始。因此，对于接近 0 的输入变量值，它会返回区间中间位置对应的编号 (10)。在 discretize 中，我们没有限制输出值的范围，允许它们为负数，因此状态值不会发生偏移，0 仍对应 0。 (代码块 8)

    ```python
    env = gym.make("CartPole-v1")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        # print(discretize_bins(obs))
        print(discretize(obs))

    env.close()
    ```

    ✅ 由于我们省略了 `render_mode`，这次模拟会在后台以无头模式运行，不会打开窗口，因此速度快得多。传入 `render_mode="human"` 到 `gym.make` 即可观察其运行过程。在 Q-Learning 训练循环中，我们将使用这种无头模式。

## Q-Table 结构

在上一课中，状态是一个由 0 到 8 之间的数字组成的简单数对，因此用形状为 8x8x2 的 numpy 张量表示 Q-Table 很方便。如果使用箱进行离散化，状态向量的大小也是已知的，所以我们可以采用同样的方法，用形状为 20x20x10x10x2 的数组表示状态 (这里的 2 是动作空间的维度，前面的维度分别对应于我们为观察空间中每个参数选择使用的箱数).

然而，有时观察空间的确切维度并不确定。对于 `discretize` 函数，我们可能永远无法确定状态是否始终处于某些范围内，因为某些原始值没有界限。因此，我们将采用稍有不同的方法，用字典表示 Q-Table。 

1. 使用这一对 *(状态、动作)* 作为字典键，其值则对应于 Q-Table 条目值。 (代码块 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    这里我们还定义了一个函数 `qvalues()`，它会返回给定状态下所有可能动作对应的 Q-Table 值列表。如果 Q-Table 中不存在该条目，则默认返回 0。

## 开始 Q-Learning

现在我们准备好教 Peter 保持平衡了!

1. 首先，设置一些超参数： (代码块 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    这里， `alpha` 是 <strong>学习率</strong> 它定义了每一步中我们调整 Q-Table 当前值的程度。在上一课中，我们从 1 开始，然后在训练过程中逐渐降低 `alpha` 。在这个例子中，为了简单起见，我们会让它保持不变；你之后可以尝试调整 `alpha` 的值。

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### 改进算法

我们还可以对上一课中的算法进行两项改进：

- <strong>计算累积奖励的平均值</strong>, 在多次模拟中进行平均。我们将每 5000 个回合输出一次进度，并计算每 5000 个回合窗口内累积奖励的平均值。在 Gymnasium 的 `CartPole-v1`中，每个回合最多可运行 500 步，注册的奖励阈值为 **475**.
  
- <strong>计算累积奖励的最高平均值</strong>, `Qmax`，并保存对应于该结果的 Q-Table 副本 (`Qbest`)。运行训练时，你会注意到累积奖励平均值有时会开始下降，因此我们要保留训练期间观察到的最佳模型所对应的 Q-Table 值。

1. 在每次模拟中收集所有累积奖励，并存入 `rewards` 向量，以便后续绘图。 (代码块 11)

    ```python
    def probs(v, eps=1e-4):
        v = v - v.min() + eps
        v = v / v.sum()
        return v

    env = gym.make("CartPole-v1")
    Qmax = 0
    Qbest = {}
    cum_rewards = []
    rewards = []

    for epoch in range(100000):
        obs, info = env.reset()
        terminated = False
        truncated = False
        cum_reward = 0

        # == do the simulation ==
        while not (terminated or truncated):
            s = discretize(obs)
            if random.random() < epsilon:
                # exploitation - choose an action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions, weights=v)[0]
            else:
                # exploration - choose a random action
                a = random.choice(actions)

            obs, rew, terminated, truncated, info = env.step(a)
            cum_reward += rew
            ns = discretize(obs)
            future_q = 0 if terminated else max(qvalues(ns))
            Q[(s, a)] = (1 - alpha) * Q.get((s, a), 0) + alpha * (rew + gamma * future_q)

        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)

        # == Periodically print results and calculate average reward ==
        if (epoch + 1) % 5000 == 0:
            avg_reward = np.mean(cum_rewards)
            print(f"{epoch + 1}: {avg_reward:.2f}, alpha={alpha}, epsilon={epsilon}")
            if avg_reward > Qmax:
                Qmax = avg_reward
                Qbest = Q.copy()
            cum_rewards = []

    env.close()
    ```

从这些结果中，你可能会注意到：

- <strong>将训练平均值与阈值进行比较</strong>. 训练期间，我们仍会随机探索 (`1 - epsilon` 的时间) ，并对 5000 个回合取平均值，因此训练平均值可能低于对学到的策略进行贪心评估时的结果。要检查策略是否达到 `CartPole-v1`的奖励阈值，即 **475** (500 个最大步数中的)，请在 100 个独立回合中进行评估，且不进行探索。 `Qbest` 奖励开始下降
  
- **有时奖励会开始下降，这意味着我们可能会用较差的值覆盖 Q-Table 中已经学到的值，从而“破坏”已有成果。**. 绘制训练进度后，这一现象会更加明显。

绘制训练进度

## 训练期间，我们将每次迭代的累积奖励值收集到了

向量中。下面是将其与迭代次数对应绘制后的结果： `rewards` 原始进度

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![原始进度](../../../../translated_images/zh-CN/train_progress_raw.2adfdf2daea09c59.webp)

为了更好地理解这张图，我们可以计算 <strong>运行平均值</strong> ，以一系列实验（比如 100 次）为样本。可以方便地使用 `np.convolve`: (代码块 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![训练进度](../../../../translated_images/zh-CN/train_progress_runav.c71694a8fa9ab359.webp)

## 调整超参数

为了让学习过程更加稳定，在训练过程中调整一些超参数是有意义的。具体来说：

- <strong>对于学习率</strong>, `alpha`，我们可以从接近 1 的值开始，然后不断减小这个参数。随着时间推移，Q-Table 中会得到不错的概率值，因此我们应该稍微调整这些值，而不是用新值完全覆盖它们。

- **增大 epsilon**. 我们可能需要逐渐增大 `epsilon` ，以便减少探索、增加利用。可能有必要从较低的 `epsilon`值开始，然后逐渐提高到接近 1。

> **任务 1**: 尝试调整超参数的值，看看能否获得更高的累积奖励。你能接近 `CartPole-v1` 475 的奖励阈值 (最高 500)?

> **任务 2**: 评估训练好的策略 (`Qbest`) 在 100 个独立回合中 (关闭探索) 并检查平均奖励是否达到 `CartPole-v1` 475 的阈值!

## 查看实际运行效果

实际看看训练好的模型如何运行会很有意思。让我们运行模拟，并遵循与训练期间相同的动作选择策略，按照 Q-Table 中的概率分布进行抽样： (代码块 13)

```python
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    s = discretize(obs)
    v = probs(np.array(qvalues(s)))
    a = random.choices(actions, weights=v)[0]
    obs, _, terminated, truncated, info = env.step(a)

env.close()
```

你应该会看到类似这样的效果：

![保持平衡的推车倒立摆](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀挑战

> **任务 3**: 这里我们使用的是 Q-Table 的最终副本，它可能不是最好的那个。还记得我们把表现最好的 Q-Table 存入了 `Qbest` 变量! 尝试使用表现最好的 Q-Table 运行同一个示例，将其复制 `Qbest` 到 `Q` 中，看看是否能发现差异。

> **任务 4**: 这里我们没有在每一步都选择最佳动作，而是按照相应的概率分布进行抽样。始终选择 Q-Table 值最高的最佳动作是否更合理？可以使用 `np.argmax` 函数找出对应于最高 Q-Table 值的动作编号。实现这一策略，看看它是否能改善平衡效果。

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## 作业
[训练 Mountain Car](assignment.md)

## 总结

我们现在已经学会了如何训练智能体：只需提供一个用于定义游戏目标状态的奖励函数，并让它们有机会以智能的方式探索搜索空间，就能使其取得良好效果。我们已成功将 Q-Learning 算法应用于离散和连续环境，但动作空间是离散的。

我们还需要研究动作状态也是连续的情况，以及观测空间更加复杂的情况，例如 Atari 游戏画面。在这些问题中，我们通常需要使用更强大的机器学习技术（如神经网络）才能取得良好效果。这些更高级的主题将在我们即将推出的高级 AI 课程中讲解。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->