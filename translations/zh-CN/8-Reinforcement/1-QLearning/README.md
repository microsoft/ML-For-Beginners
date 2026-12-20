# 强化学习与 Q-Learning 简介

![机器学习中的强化学习概要手绘笔记](../../../../translated_images/zh-CN/ml-reinforcement.94024374d63348db.webp)
> 手绘笔记作者： [Tomomi Imura](https://www.twitter.com/girlie_mac)

强化学习涉及三个重要概念：智能体、若干状态，以及每个状态下的一组动作。在指定状态下执行动作后，智能体会获得奖励。再想象一下电脑游戏《超级马里奥》。你就是马里奥，身处某个游戏关卡，站在悬崖边。你上方有一枚金币。你作为马里奥，身处某个关卡的特定位置……这就是你的状态。向右移动一步 (一个动作) 会让你掉下悬崖，从而得到较低的分数。不过，按下跳跃按钮就能让你得一分，并且活下来。这是一个积极的结果，因此应该获得正数奖励。

通过使用强化学习和模拟器 (这款游戏)，你可以学会如何玩这款游戏，以最大化奖励，也就是活下来并尽可能多地得分。

[![强化学习简介](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 点击上方图片，聆听 Dmitry 讲解强化学习

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## 先决条件与设置

在本课中，我们将使用一些 Python 代码进行实验。你应该能够在自己的电脑上或云端运行本课中的 Jupyter Notebook 代码。

你可以打开 [课程笔记本](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) 并跟着本课逐步实践。

> **注意:** 如果你从云端打开这段代码，还需要获取 [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) 文件，该文件会在笔记本代码中使用。请将它放在与笔记本相同的目录中。请确保 `numpy`, `matplotlib`和 `opencv-python` 已安装 (`pip install numpy matplotlib opencv-python`)，因为 `rlboard.py` 使用 OpenCV (`cv2`) 来渲染棋盘。

## 简介

在本课中，我们将探索 **[《彼得与狼》](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, 的世界。这部音乐童话由俄罗斯作曲家 [谢尔盖·普罗科菲耶夫](https://en.wikipedia.org/wiki/Sergei_Prokofiev)创作。我们将使用 <strong>强化学习</strong> 让彼得探索环境、收集美味的苹果，并避免遇到狼。

<strong>强化学习</strong> (RL) 是一种学习技术，可以让我们通过进行大量实验，学习到 <strong>智能体</strong> 在某个 <strong>环境</strong> 中的最优行为。该环境中的智能体应当有一个 <strong>目标</strong>, ，由 <strong>奖励函数</strong>.

## 环境

为简单起见，我们把彼得的世界看作一个边长为 `width` × `height`的方形棋盘，如下所示：

![彼得所处的环境](../../../../translated_images/zh-CN/environment.40ba3cb66256c93f.webp)

棋盘中的每个格子可以是：

* <strong>地面</strong>, 彼得和其他生物可以在上面行走。
* <strong>水面</strong>, 显然，你不能在上面行走。
* 一棵 <strong>树</strong> 或 <strong>草地</strong>, 可以在这里休息。
* 一个 <strong>苹果</strong>, 代表彼得乐于找到、可以用来充饥的东西。
* 一只 <strong>狼</strong>, 很危险，应该避开。

有一个单独的 Python 模块， [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py)，其中包含了用于操作此环境的代码。由于理解我们的概念并不需要了解这段代码，我们会导入该模块，并用它来创建示例棋盘 (代码块 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

这段代码应该会打印出一幅与上图类似的环境图。

## 动作与策略

在我们的示例中，彼得的目标是找到苹果，同时避开狼和其他障碍物。为此，他基本上可以四处走动，直到找到苹果。

因此，在任意位置，他都可以从以下动作中选择一个：上、下、左、右。

我们将把这些动作定义为一个字典，并将它们映射到相应的坐标变化对。例如，向右移动 (`R`) 会对应一对坐标变化 `(1,0)`. (代码块 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

总而言之，这个场景的策略和目标如下：

- <strong>策略</strong>, 由智能体采用 (彼得) 的策略由所谓的 <strong>策略函数</strong>. 定义。策略是一个函数，可在任意给定状态下返回动作。在我们的例子中，问题的状态由棋盘表示，其中包括玩家的当前位置。

- <strong>强化学习的</strong>, 目标是最终学会一个好的策略，让我们能够高效地解决问题。不过，作为基准，我们先考虑最简单的策略，称为 <strong>随机游走</strong>.

## 随机游走

我们先通过实现随机游走策略来解决问题。采用随机游走时，我们会从允许的动作中随机选择下一个动作，直到到达苹果处 (代码块 3).

1. 使用下面的代码实现随机游走：

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    调用 `walk` 应返回相应路径的长度，该长度可能会因运行次数不同而有所变化。 

1. 多次运行游走实验 (例如，100 次)并打印统计结果 (代码块 4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    注意，路径的平均长度约为 30–40 步，这相当长，因为到最近苹果的平均距离约为 5–6 步。

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## 奖励函数

要让策略更智能，我们需要了解哪些移动比其他移动“更好”。为此，我们需要定义目标。

目标可以用 <strong>奖励函数</strong>, 来定义，它会为每个状态返回一个分数值。分数越高，奖励函数越好。 (代码块 5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

奖励函数有一个有趣之处：在大多数情况下， <em>只有在游戏结束时才会得到可观的奖励</em>. 这意味着我们的算法应该设法记住那些最终会带来正奖励的“好”步骤，并提高它们的重要性。同样，所有会导致糟糕结果的移动都应该受到抑制。

## Q-Learning

我们将在这里讨论的一种算法叫作 **Q-Learning**. 在该算法中，策略由一个函数 (或一种数据结构) 来定义，称为 **Q 表**. 它记录了给定状态下每个动作的“好坏程度”。

之所以称为 Q 表，是因为通常用表格或多维数组表示它很方便。由于我们的棋盘尺寸为 `width` × `height`，因此我们可以使用形状为 `width` × `height` × `len(actions)`: (代码块 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

的 numpy 数组来表示 Q 表。注意，我们将 Q 表中的所有值初始化为相同的数值，在本例中是 0.25。这对应于“随机游走”策略，因为在每个状态下，所有移动都同样好。我们可以将 Q 表传递给 `plot` 函数，以便在棋盘上可视化该表： `m.plot(Q)`.

![彼得所处的环境](../../../../translated_images/zh-CN/env_init.04e8f26d2d60089e.webp)

每个格子的中心都有一个“箭头”，表示首选的移动方向。由于所有方向都相同，因此显示的是一个点。

现在，我们需要运行模拟、探索环境，并学习更好的 Q 表数值分布，这将帮助我们更快地找到通往苹果的路径。

## Q-Learning 的核心：贝尔曼方程

开始移动后，每个动作都会有相应的奖励，也就是说，从理论上讲，我们可以根据最高的即时奖励来选择下一个动作。然而，在大多数状态下，这一步并不能实现到达苹果这一目标，因此我们无法立即判断哪个方向更好。

> 请记住，重要的不是即时结果，而是最终结果，也就是我们在模拟结束时得到的结果。

为了考虑这种延迟奖励，我们需要运用 **[动态规划](https://en.wikipedia.org/wiki/Dynamic_programming)**, 的原理，从而能够递归地思考问题。

假设我们当前处于状态 *s*, 并且希望移动到下一个状态 *s'*. 这样做会让我们获得即时奖励 *r(s,a)*, 该奖励由奖励函数定义，此外还会有一些未来奖励。假设我们的 Q 表能够正确反映每个动作的“吸引力”，那么在状态 *s'* 我们会选择一个动作 *a* ，使 *Q(s',a')*. 的值最大。因此，在状态 *s* 能够获得的最佳未来奖励定义为 `max`<sub>a'</sub>*Q(s',a')* (此处的最大值是在所有可能动作中计算得出的 *a'* 在状态 *s'*).

这就得到了用于计算状态 <strong>贝尔曼公式</strong> 下 Q 表数值的公式，其中 *s*, 给定动作 *a*:

<img src="../../../../translated_images/zh-CN/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

这里的 γ 是所谓的 <strong>折扣因子</strong> 它决定了应该在多大程度上优先考虑当前奖励而非未来奖励，反之亦然。

## 学习算法

根据上面的方程，我们现在可以为学习算法编写伪代码：

* 将所有状态和动作对应的 Q 表 Q 初始化为相同的数值
* 设置学习率 α ← 1
* 重复模拟多次
   1. 从随机位置开始
   1. 重复
        1. 选择一个动作 *a* 在状态 *s*
        2. 执行动作，移动到一个新状态 *s'*
        3. 如果遇到游戏结束条件，或总奖励过低，则退出模拟  
        4. 计算新状态下的奖励 *r* 并更新
        5. 根据贝尔曼方程更新 Q 函数： *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. 更新总奖励并降低 α。

## 利用与探索

在上面的算法中，我们没有明确说明在步骤 2.1 中应如何选择动作。如果随机选择动作，我们就会随机地 <strong>探索</strong> 环境，而且很可能经常死亡，并探索一些通常不会去的区域。另一种方法是 <strong>利用</strong> 我们已知的 Q 表数值，从而选择最佳动作 (也就是 Q 表数值较高的动作) 在状态 *s*. 然而，这会阻止我们探索其他状态，而且我们很可能无法找到最优解。

因此，最佳方法是在探索和利用之间取得平衡。可以通过按照 Q 表中数值所代表的概率，在状态 *s* 选择动作来实现这一点。开始时，Q 表中的数值都相同，这相当于随机选择；但随着我们对环境了解得越来越多，就更有可能沿着最优路线行动，同时偶尔也允许智能体选择尚未探索过的路径。

## Python 实现

现在我们可以实现学习算法了。在开始之前，我们还需要一个函数，将 Q 表中的任意数值转换为对应动作的概率向量。

1. 创建一个函数 `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    我们在原始向量中添加几个 `eps` ，以避免在初始情况下向量所有分量都相同时发生除以 0 的情况。

让学习算法运行 5000 次实验，这些实验也称为 <strong>训练轮次</strong>: (代码块 8)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

执行该算法后，Q 表应该会更新为一组数值，用以表示每一步中不同动作的吸引力。我们可以尝试在每个格子中绘制一个指向期望移动方向的向量，从而将 Q 表可视化。为简单起见，我们用一个小圆圈代替箭头尖端。

<img src="../../../../translated_images/zh-CN/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## 检查策略

由于 Q-Table 列出了每个状态下各个动作的“吸引力”，因此很容易利用它来定义我们世界中的高效导航。在最简单的情况下，我们可以选择 Q-Table 值最高的动作： (代码块 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> 如果你多次尝试上面的代码，可能会注意到它有时会“卡住”，这时需要按笔记本中的 STOP 按钮来中断运行。这是因为可能出现两个状态在最优 Q 值上相互“指向”的情况，此时智能体最终会在这两个状态之间无限移动。

## 🚀挑战

> **任务 1:** 修改 `walk` 函数，将路径的最大长度限制为一定的步数 (比如 100)，并观察上面的代码偶尔返回这个值。

> **任务 2:** 修改 `walk` 函数，使其不会返回之前到过的地点。这可以防止 `walk` 陷入循环，不过智能体仍可能被“困”在一个无法脱身的位置。

## 导航

更好的导航策略是我们在训练期间使用的策略，它结合了利用与探索。在此策略中，我们会按照一定的概率选择每个动作，该概率与 Q-Table 中的值成正比。这种策略仍可能导致智能体返回已经探索过的位置，但从下面的代码可以看出，它能使到达目标位置的平均路径非常短 (请记住， `print_statistics` 会运行模拟 100 次): (代码块 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

运行这段代码后，你应该会得到比之前小得多的平均路径长度，范围在 3 到 6 之间。

## 探究学习过程

正如我们所说，学习过程是在探索与利用已获得的问题空间结构知识之间取得平衡。我们已经看到，学习的结果 (帮助智能体找到通往目标的短路径的能力) 有所提升，但观察学习过程中平均路径长度的变化也很有意思：

<img src="../../../../translated_images/zh-CN/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

学习过程可以总结如下：

- <strong>平均路径长度增加</strong>. 我们在这里看到，平均路径长度起初会增加。这可能是因为当我们对环境一无所知时，很容易陷入糟糕的状态，比如水域或狼所在的位置。随着我们了解得越来越多并开始利用这些知识，我们可以在环境中探索更长时间，但我们仍不太清楚苹果在哪里。

- **随着学习深入，路径长度会缩短**. 一旦我们学到足够多的知识，智能体就更容易实现目标，路径长度也开始缩短。不过，我们仍然会进行探索，因此常常偏离最佳路径，尝试新的选择，使路径比最优路径更长。

- <strong>路径长度突然增加</strong>. 从图中还可以看到，路径长度在某个时刻突然增加。这表明该过程具有随机性，也说明我们有时可能会用新值覆盖 Q-Table 系数，从而“破坏”它。理想情况下，应通过降低学习率来尽量减少这种情况 (例如，在训练接近结束时，我们只对 Q-Table 的值进行小幅调整).

总的来说，务必记住，学习过程的成效和质量在很大程度上取决于学习率、学习率衰减和折扣因子等参数。这些参数通常称为 <strong>超参数</strong>, 以区别于 <strong>参数</strong>, 后者是在训练过程中优化的 (例如 Q-Table 系数)。寻找最佳超参数值的过程称为 <strong>超参数优化</strong>, 这是一个值得单独探讨的话题。

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## 作业 
[一个更真实的世界](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->