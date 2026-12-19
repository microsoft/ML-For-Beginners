# 滑板上的 CartPole

我們在上一課中解決的問題可能看起來像是玩具問題，不太適用於真實生活情境。其實並非如此，因為許多真實世界的問題也有相同的情境，包括下棋或玩圍棋。它們之所以類似，是因為我們也有一個具備指定規則的棋盤，以及一個 <strong>離散狀態</strong>.

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## 簡介

在本課中，我們會將相同的 Q-Learning 原則應用於具有 <strong>連續狀態</strong>, 的問題，也就是狀態由一個或多個實數表示。我們要處理的問題如下：

> <strong>問題</strong>: 如果 Peter 想逃離狼群，就必須能夠移動得更快。我們將了解 Peter 如何學會滑冰，尤其是如何運用 Q-Learning 保持平衡。

![大逃亡!](../../../../translated_images/zh-TW/escape.18862db9930337e3.webp)

> Peter 和朋友們發揮創意逃離狼群! 圖片來源： [Jen Looper](https://twitter.com/jenlooper)

我們將使用一種簡化的平衡問題版本，稱為 **CartPole** 問題。在 CartPole 的世界中，我們有一個可以向左或向右移動的水平滑台，目標是在滑台上方平衡一根垂直的桿子。

<img alt="a cartpole" src="../../../../translated_images/zh-TW/cartpole.b5609cc0494a14f7.webp" width="200"/>

## 先備知識

在本課中，我們會使用 **Gymnasium** (這是舊版 OpenAI Gym 的後續維護版本) 來模擬不同的 <strong>環境</strong>. 你可以在本機執行本課程的程式碼 (例如，透過 Visual Studio Code 或 Jupyter Notebook)；在這種情況下，使用 `render_mode="human"` 會在新視窗中開啟模擬。如果在沒有顯示器的無頭或雲端環境中執行訓練，請省略 `render_mode` ，或使用 `render_mode="rgb_array"` 將畫面擷取為圖片。

## Gymnasium

在上一課中，遊戲規則和狀態是由我們自行定義的 `Board` 類別提供的。在這裡，我們會使用一個特殊的 <strong>模擬環境</strong>, 來模擬平衡桿背後的物理現象。用於訓練強化學習演算法的模擬函式庫中，最受歡迎的其中一個是 [Gymnasium](https://gymnasium.farama.org/)，由 [Farama Foundation](https://farama.org/)維護。使用 Gymnasium，我們可以建立不同的 <strong>環境</strong>, ，從 CartPole 等經典控制問題到 Atari 遊戲皆可。

> <strong>注意</strong>: 你可以在 [Gymnasium 文件](https://gymnasium.farama.org/environments/classic_control/).

中探索其他經典控制環境。 (首先，讓我們安裝 Gymnasium `classic-control` 以及 CartPole 畫面呈現所需的額外套件) ，並匯入所需的函式庫 (程式碼區塊 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## 練習：初始化 CartPole 環境

若要處理 CartPole 平衡問題，我們需要初始化對應的環境。每個環境都包含：

- <strong>觀察空間</strong> 用來定義我們從環境接收的資訊結構。對於 CartPole 問題，我們會取得桿子的位置、速度及其他一些數值。

- <strong>動作空間</strong> 用來定義可執行的動作。在我們的案例中，動作空間是離散的，包含兩個動作： <strong>向左</strong> 和 <strong>向右</strong>. (程式碼區塊 2)

1. 若要在本機顯示視窗中初始化環境，請傳入 `render_mode="human"` 。 `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

為了了解環境的運作方式，讓我們執行一段 100 步的短模擬。每一步都會提供一個要執行的動作；在這次模擬中，我們只會隨機選取動作 `action_space`. 

1. 執行以下程式碼，看看會發生什麼事。由於建立環境時使用了 `render_mode="human"`，Gymnasium 會自動呈現每一步，因此不需要手動呼叫 `env.render()` 。每個回合結束時，請重設環境。 (`terminated or truncated`).

    ✅ 請記住，建議在本機安裝的 Python 環境中執行這段程式碼! (程式碼區塊 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    你應該會看到類似這張圖片的畫面：

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. 模擬期間，我們需要取得觀察結果，才能決定如何採取行動。在 Gymnasium 中， `reset()` 會傳回 `(observation, info)`，而 `step()` 會傳回五個值：目前的觀察結果、獎勵、 `terminated` 旗標 (表示桿子倒下或推車超出邊界)、一個 `truncated` 旗標 (表示回合已達到最大步數限制)，以及一個 `info` 字典。當 `terminated` 或 `truncated` 為 `True`: (程式碼區塊 4)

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

    你最終會在筆記本輸出中看到類似這樣的內容：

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

    模擬的每一步都會傳回觀察向量，其中包含以下數值：
    - 推車位置
    - 推車速度
    - 桿子角度
    - 桿子旋轉速率

1. 取得這些數值的最小值和最大值： (程式碼區塊 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    你可能也會注意到，每個模擬步驟的獎勵值永遠是 1。這是因為我們的目標是盡可能長時間存活，也就是讓桿子在最長時間內保持在合理的垂直位置。

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## 狀態離散化

在 Q-Learning 中，我們需要建立 Q 表，定義每個狀態下該採取的動作。為了做到這一點，狀態必須是 <strong>離散的</strong>, 更精確地說，它應該包含有限個離散值。因此，我們需要以某種方式將觀察結果 <strong>離散化</strong> ，並將它們映射到有限個狀態。

我們可以透過幾種方式做到這一點：

- <strong>劃分區間</strong>. 如果我們知道某個值的範圍，就可以將此範圍劃分為多個 <strong>區間</strong>, ，然後以該值所屬的區間編號取代原值。這可以使用 numpy 的 [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) 方法完成。在這種情況下，我們可以明確知道狀態大小，因為它取決於我們選擇的離散化區間數量。
  
✅ 我們可以使用線性插值，將數值轉換到某個有限區間 (例如，從 -20 到 20)，然後將數值四捨五入為整數。這樣一來，我們對狀態大小的掌控會稍微少一些，尤其是在不知道輸入值確切範圍的情況下。例如，在我們的案例中，4 個值中有 2 個沒有上限/或下限，這可能導致狀態數量無限。

在我們的範例中，會採用第二種方法。你稍後會注意到，儘管沒有定義上限/或下限，這些值很少超出某些有限範圍，因此具有極端值的狀態會非常少見。

1. 以下函式會取得模型的觀察結果，並產生由 4 個整數值組成的 tuple： (程式碼區塊 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. 我們也來看看另一種使用區間的離散化方法： (程式碼區塊 7)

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

1. 現在，讓我們執行一段短模擬並觀察這些離散環境值。你可以試試看 `discretize` 和 `discretize_bins` ，看看是否有所不同。

    ✅ discretize_bins 會傳回區間編號，從 0 開始。因此，對於接近 0 的輸入變數值，它會傳回區間中間的編號 (10)。在 discretize 中，我們不在意輸出值的範圍，因此允許它們為負值；如此一來，狀態值不會平移，而 0 仍對應到 0。 (程式碼區塊 8)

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

    ✅ 由於我們省略了 `render_mode`，這段模擬會在背景中以無頭模式執行，不會開啟視窗，因此速度快得多。傳入 `render_mode="human"` 即可 `gym.make` 在執行時觀看畫面。我們會在 Q-Learning 訓練迴圈中使用這種無頭模式。

## Q 表的結構

在上一課中，狀態是由 0 到 8 的一組簡單數值所組成，因此以形狀為 8x8x2 的 numpy 張量表示 Q 表很方便。如果使用區間離散化，狀態向量的大小也已知，因此可以採用相同方法，並以形狀為 20x20x10x10x2 的陣列表示狀態 (其中 2 是動作空間的維度，前面的維度則對應到我們為觀察空間中各參數所選用的區間數量).

然而，有時候觀察空間的確切維度並不明確。對於 `discretize` 函式，我們可能無法確定狀態會維持在特定範圍內，因為部分原始值沒有界限。因此，我們會採用稍微不同的方法，使用字典表示 Q 表。 

1. 使用這一組 *(狀態、動作)* 作為字典鍵，而對應的值就是 Q 表項目的值。 (程式碼區塊 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    在這裡，我們也定義了一個函式 `qvalues()`，它會傳回指定狀態下所有可能動作的 Q 表值清單。如果 Q 表中沒有該項目，我們就會傳回 0 作為預設值。

## 開始進行 Q-Learning

現在，我們已準備好教 Peter 保持平衡!

1. 首先，設定一些超參數： (程式碼區塊 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    這裡的 `alpha` 是 <strong>學習率</strong> ，用來定義每一步調整 Q 表目前值的幅度。在上一課中，我們從 1 開始，接著在訓練期間逐漸降低 `alpha` 。在這個範例中，為了簡化起見，我們會讓它維持固定值；稍後你可以試著調整 `alpha` 的值。

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### 改進演算法

我們還可以對上一課的演算法進行兩項改進：

- <strong>計算累積獎勵平均值</strong>, ，以涵蓋多次模擬。我們每 5000 個回合列印一次進度，並計算每 5000 個回合區間的累積獎勵平均值。在 Gymnasium 的 `CartPole-v1`中，每個回合最多可執行 500 步，註冊的獎勵門檻為 **475**.
  
- <strong>計算最高累積獎勵平均值</strong>, `Qmax`，並儲存對應於該結果的 Q 表副本 (`Qbest`)。執行訓練時，你會注意到累積獎勵平均值有時會開始下降；我們希望保留訓練期間觀察到的最佳模型所對應的 Q 表值。

1. 在每次模擬的 `rewards` 向量中收集所有累積獎勵，以便之後繪圖。 (程式碼區塊 11)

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

從這些結果中，你可能會注意到：

- <strong>將訓練平均值與門檻比較</strong>. 訓練期間仍會進行隨機探索 (`1 - epsilon` 的時間) ，而且會計算 5000 個回合的平均值，因此訓練平均值可能低於以貪婪方式評估學得策略的結果。若要確認策略是否達到 `CartPole-v1`的獎勵門檻，即 **475** (最高 500 步中的)，請在 100 個獨立回合中 `Qbest` 進行評估，且不進行探索。
  
- <strong>獎勵開始下降</strong>. 獎勵有時會開始下降，這表示我們可能會用較差的值「破壞」Q 表中已學會的值，讓情況變得更糟。

如果將訓練進度繪製成圖表，就能更清楚地看到這個現象。

## 繪製訓練進度

訓練期間，我們將每次迭代的累積獎勵值收集到 `rewards` 向量中。以下是將它對照迭代次數繪圖後的結果：

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![原始進度](../../../../translated_images/zh-TW/train_progress_raw.2adfdf2daea09c59.webp)

從這張圖中無法看出任何結論，因為隨機訓練過程的特性使得訓練階段的長度差異很大。若要更清楚地解讀這張圖，我們可以計算 <strong>移動平均值</strong> 在一系列實驗中，例如 100 次。使用 `np.convolve`: (程式碼區塊 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![訓練進度](../../../../translated_images/zh-TW/train_progress_runav.c71694a8fa9ab359.webp)

## 調整超參數

為了讓學習過程更穩定，在訓練期間調整一些超參數是合理的。特別是：

- <strong>學習率</strong>, `alpha`，我們可以從接近 1 的值開始，然後持續降低這個參數。隨著時間過去，我們會在 Q-Table 中得到良好的機率值，因此應該稍微調整這些值，而不是用新值完全覆蓋它們。

- **提高 epsilon**. 我們可能會想要提高 `epsilon` ，以便逐漸減少探索、增加利用。從較低的 `epsilon`值開始，然後逐步提高到接近 1，可能比較合理。

> **任務 1**: 嘗試不同的超參數值，看看能否獲得更高的累積獎勵。你能接近 `CartPole-v1` 475 的獎勵門檻 (最高 500)?

> **任務 2**: 評估你訓練好的策略 (`Qbest`) 在 100 個互相獨立的回合中 (並關閉探索) ，檢查平均獎勵是否達到 `CartPole-v1` 475 的門檻!

## 實際觀察結果

實際看看訓練好的模型如何運作，會很有意思。讓我們執行模擬，並遵循與訓練期間相同的動作選擇策略，依照 Q-Table 中的機率分布進行取樣： (程式碼區塊 13)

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

你應該會看到類似這樣的畫面：

![保持平衡的倒立擺小車](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀挑戰

> **任務 3**: 在這裡，我們使用的是 Q-Table 的最後一個副本，但它可能不是最好的那個。還記得我們把表現最佳的 Q-Table 存進 `Qbest` 變數! 試著將表現最佳的 Q-Table 複製 `Qbest` 到 `Q` ，再執行相同的範例，看看是否能察覺差異。

> **任務 4**: 在這裡，我們並沒有在每一步都選擇最佳動作，而是依照相應的機率分布進行取樣。每次都選擇 Q-Table 值最高的最佳動作，會不會更合理？我們可以使用 `np.argmax` 函式來找出對應於最高 Q-Table 值的動作編號。實作這個策略，看看它是否能改善平衡效果。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## 作業
[訓練 Mountain Car](assignment.md)

## 結論

我們現在已經學會如何訓練代理程式，只要提供一個定義遊戲期望狀態的獎勵函式，並讓代理程式有機會智慧地探索搜尋空間，就能讓它達成良好的結果。我們已成功將 Q-Learning 演算法應用於離散和連續環境，但動作皆為離散的情況。

同樣重要的是，也要研究動作狀態為連續的情況，以及觀察空間複雜得多的情況，例如 Atari 遊戲畫面。在這些問題中，為了取得良好的結果，我們通常需要使用更強大的機器學習技術，例如神經網路。這些更進階的主題，將在我們即將推出的進階 AI 課程中介紹。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->