# CartPole 滑冰

上一課我們一直在解決的問題，可能看起來像是一個玩具問題，並不適用於真實生活情境。其實並非如此，因為許多現實世界問題也有類似情況，包括下棋或玩圍棋。它們之所以相似，是因為我們同樣有一個棋盤，並有既定規則，以及一個 <strong>離散狀態</strong>.

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## 簡介

在本課中，我們會將 Q-Learning 的相同原則應用於一個具有 <strong>連續狀態</strong>, 的問題上，即狀態由一個或多個實數表示。我們要處理以下問題：

> <strong>問題</strong>: 如果 Peter 想逃離狼，他就需要能夠移動得更快。我們會看看 Peter 如何學會溜冰，尤其是如何運用 Q-Learning 保持平衡。

![大逃亡!](../../../../translated_images/zh-MO/escape.18862db9930337e3.webp)

> Peter 和他的朋友們發揮創意，逃離狼的追捕! 圖片由 [Jen Looper 提供](https://twitter.com/jenlooper)

我們會使用一個簡化版本的平衡問題，稱為 **CartPole** 問題。在 cartpole 世界中，我們有一個可向左或向右移動的水平滑塊，目標是在滑塊上平衡一根垂直桿。

<img alt="a cartpole" src="../../../../translated_images/zh-MO/cartpole.b5609cc0494a14f7.webp" width="200"/>

## 先決條件

在本課中，我們會使用 **Gymnasium** (這是舊版 OpenAI Gym 的持續維護後繼版本) 模擬不同的 <strong>環境</strong>. 你可以在本機執行本課的程式碼 (例如，使用 Visual Studio Code 或 Jupyter Notebook)，在這種情況下，使用 `render_mode="human"` 便會在新視窗中開啟模擬。如果在沒有顯示器的無頭或雲端環境中執行，請省略 `render_mode` 在訓練期間，或使用 `render_mode="rgb_array"` 將畫面擷取為圖片。

## Gymnasium

在上一課中，遊戲規則和狀態由 `Board` 類別提供，這個類別是我們自行定義的。在這裡，我們會使用一個特別的 <strong>模擬環境</strong>, 來模擬平衡桿背後的物理原理。用於訓練強化學習演算法的模擬程式庫中，最受歡迎的其中一個是 [Gymnasium](https://gymnasium.farama.org/)，由 [Farama Foundation](https://farama.org/)維護。使用 Gymnasium，我們可以建立不同的 <strong>環境</strong>, ，涵蓋從 CartPole 等經典控制問題到 Atari 遊戲。

> <strong>注意</strong>: 你可以在 [Gymnasium 說明文件](https://gymnasium.farama.org/environments/classic_control/).

首先，讓我們安裝 Gymnasium (包括 `classic-control` CartPole 繪圖所需的額外套件) 並匯入所需的程式庫 (程式碼區塊 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## 練習 — 初始化 cartpole 環境

要處理 cartpole 平衡問題，我們需要初始化相應的環境。每個環境都包含：

- <strong>觀察空間</strong> 它定義我們從環境接收到的資訊結構。對於 cartpole 問題，我們會取得桿的位置、速度及其他一些數值。

- <strong>動作空間</strong> 它定義可執行的動作。在我們的例子中，動作空間是離散的，包含兩個動作—— <strong>向左</strong> 和 <strong>向右</strong>. (程式碼區塊 2)

1. 若要在本機顯示視窗中初始化環境，請傳入 `render_mode="human"` 至 `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

要了解環境的運作方式，讓我們執行一個 100 步的短暫模擬。每一步都會提供一個要執行的動作——在這個模擬中，我們只會隨機選擇一個動作，從 `action_space`. 

1. 執行以下程式碼，看看會有甚麼結果。由於建立環境時使用了 `render_mode="human"`，Gymnasium 會自動繪製每一步，因此無需手動呼叫 `env.render()` 。每當一個回合結束時，請重設環境 (`terminated or truncated`).

    ✅ 請記住，最好在本機安裝的 Python 環境中執行這段程式碼! (程式碼區塊 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    你應該會看到類似以下圖片的畫面：

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. 在模擬期間，我們需要取得觀察值，以決定如何行動。在 Gymnasium 中， `reset()` 會傳回 `(observation, info)`，而 `step()` 會傳回五個值：目前的觀察值、獎勵、一個 `terminated` 旗標 (表示桿已倒下或手推車已離開邊界)、一個 `truncated` 旗標 (表示回合已達到步數上限)，以及一個 `info` 字典。當 `terminated` 或 `truncated` 為真時，一個回合便會結束 `True`: (程式碼區塊 4)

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

    你會在 Notebook 輸出中看到類似以下的內容：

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

    模擬的每一步所傳回的觀察向量包含以下值：
    - 手推車位置
    - 手推車速度
    - 桿的角度
    - 桿的旋轉速率

1. 取得這些數值的最小值和最大值： (程式碼區塊 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    你也可能留意到，每個模擬步驟的獎勵值總是 1。這是因為我們的目標是盡可能長時間存活，也就是讓桿在最長時間內保持在合理的垂直位置。

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## 狀態離散化

在 Q-Learning 中，我們需要建立 Q-Table，定義每個狀態下應採取的行動。要做到這一點，我們需要讓狀態變得 <strong>離散</strong>, 更準確地說，狀態應包含有限數量的離散值。因此，我們需要以某種方式將觀察值 <strong>離散化</strong> 並將它們映射至有限的狀態集合。

我們可以透過幾種方式做到：

- <strong>劃分成區間</strong>. 如果我們知道某個值的範圍，就可以將該範圍劃分成若干個 <strong>區間</strong>, ，然後用該值所屬的區間編號取代原值。這可以使用 numpy 的 [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) 方法完成。在這種情況下，我們可以準確知道狀態大小，因為它取決於我們為離散化選取的區間數量。
  
✅ 我們可以使用線性插值，將數值轉換至某個有限範圍內 (例如，從 -20 到 20)，然後將數值四捨五入為整數。這樣我們對狀態大小的控制會稍差一些，尤其是在不知道輸入值確切範圍的情況下。例如，在我們的例子中，4 個值之中有 2 個沒有上限或/下限，這可能導致狀態數量無限。

在我們的例子中，會採用第二種方法。稍後你會留意到，儘管沒有定義上限或/下限，這些數值很少會超出某些有限範圍，因此具有極端值的狀態會非常罕見。

1. 以下函數會取得模型的觀察值，並產生一個包含 4 個整數值的元組： (程式碼區塊 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. 讓我們也探索另一種使用區間的離散化方法： (程式碼區塊 7)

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

1. 現在讓我們執行一個短暫的模擬，並觀察這些離散化的環境值。你可以試試 `discretize` 和 `discretize_bins` ，看看兩者有沒有分別。

    ✅ discretize_bins 會傳回以 0 為起始值的區間編號。因此，對於接近 0 的輸入變數值，它會傳回區間中間的編號 (10)。在 discretize 中，我們沒有設定輸出值的範圍，允許它們為負數，因此狀態值不會平移，0 仍然對應 0。 (程式碼區塊 8)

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

    ✅ 由於省略了 `render_mode`，這個模擬會在背景以無頭模式執行，不會開啟視窗，因此速度快得多。傳入 `render_mode="human"` 至 `gym.make` 即可觀看其執行過程。我們會在 Q-Learning 訓練迴圈中使用這種無頭模式。

## Q-Table 結構

在上一課中，狀態是由 0 至 8 的一對簡單數字組成，因此使用形狀為 8x8x2 的 numpy 張量來表示 Q-Table 十分方便。如果使用區間離散化，狀態向量的大小同樣已知，因此可以採用相同方法，使用形狀為 20x20x10x10x2 的陣列表示狀態 (這裡的 2 是動作空間的維度，而前面的維度則對應觀察空間中每個參數所選用的區間數量).

然而，有時觀察空間的確切維度並不明確。對於 `discretize` 函數，我們可能永遠無法確定狀態會否保持在某些限制範圍內，因為部分原始值沒有界限。因此，我們會採用稍有不同的方法，使用字典來表示 Q-Table。 

1. 使用 *(狀態、動作)* 這一對值作為字典鍵，而值則對應 Q-Table 項目值。 (程式碼區塊 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    在這裡，我們也定義了一個函數 `qvalues()`，它會傳回指定狀態下所有可能動作所對應的 Q-Table 值清單。如果 Q-Table 中沒有該項目，就會以 0 作為預設值傳回。

## 開始 Q-Learning

現在我們準備好教 Peter 保持平衡了!

1. 首先，設定一些超參數： (程式碼區塊 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    這裡， `alpha` 是 <strong>學習率</strong> ，它定義每一步要在多大程度上調整目前的 Q-Table 值。在上一課中，我們從 1 開始，然後在訓練期間逐漸降低 `alpha` 至較低的值。為求簡單，在這個例子中我們會保持其值不變，你之後可以試著調整 `alpha` 的值。

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### 改良演算法

我們還可以對上一課的演算法作出兩項改良：

- <strong>計算累積獎勵的平均值</strong>, 並跨多次模擬計算。我們每 5000 個回合列印一次進度，並計算每 5000 個回合期間的累積獎勵平均值。在 Gymnasium 的 `CartPole-v1`中，每個回合最多可達 500 步，而登記的獎勵門檻為 **475**.
  
- <strong>計算累積結果的最高平均值</strong>, `Qmax`，並儲存與該結果相對應的 Q-Table 副本 (`Qbest`)。執行訓練時，你會留意到累積結果的平均值有時會開始下降，而我們希望保留訓練期間觀察到的最佳模型所對應的 Q-Table 值。

1. 在每次模擬中，將所有累積獎勵收集至 `rewards` 向量，以便之後繪圖。 (程式碼區塊 11)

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

你可能會從這些結果中留意到以下情況：

- <strong>將訓練平均值與門檻比較</strong>. 在訓練期間，我們仍會隨機探索，佔 (`1 - epsilon` 的時間) ，而且會計算 5000 個回合的平均值，因此訓練平均值可能低於以貪婪方式評估已學得策略的結果。要檢查該策略是否達到 `CartPole-v1`的獎勵門檻 **475** (（500 步上限中的)），請在 100 個互相獨立的回合中進行評估，不進行探索。 `Qbest` 。
  
- <strong>獎勵開始下降</strong>. 獎勵有時會開始下降，這表示我們可能會用導致情況惡化的值，破壞 Q-Table 中已經學到的值。

如果將訓練進度繪製成圖表，這個現象會更加明顯。

## 繪製訓練進度

在訓練期間，我們已將每次迭代的累積獎勵值收集至 `rewards` 向量。以下是將它對照迭代次數繪圖後的結果：

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![原始進度](../../../../translated_images/zh-MO/train_progress_raw.2adfdf2daea09c59.webp)

要更清楚地理解這張圖，我們可以計算 <strong>滾動平均值</strong> ，例如在一系列實驗中進行 100 次。這可以方便地透過 `np.convolve`: (程式碼區塊 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![訓練進度](../../../../translated_images/zh-MO/train_progress_runav.c71694a8fa9ab359.webp)

## 調整超參數

為了令學習過程更穩定，我們可以在訓練期間調整部分超參數，尤其是：

- <strong>對於學習率</strong>, `alpha`，我們可以先從接近 1 的數值開始，然後逐步降低參數。隨着時間過去，我們會在 Q-Table 中得到良好的機率值，因此應該稍微調整它們，而不是用新值完全覆寫。

- **提高 epsilon**. 我們可能想逐步提高 `epsilon` ，以減少探索並增加利用。從較低的 `epsilon`開始，然後逐步提高至接近 1，可能會比較合理。

> **任務 1**: 試着調整超參數的值，看看能否取得更高的累積回報。你能接近 `CartPole-v1` 475 的回報門檻 (（最高 500）)?

> **任務 2**: 評估你訓練好的策略 (`Qbest`) 在 100 個互相獨立的回合中 (並關閉探索) ，然後檢查平均回報是否達到 `CartPole-v1` 475 的門檻!

## 實際觀察結果

實際看看訓練好的模型如何運作，應該會很有趣。讓我們執行模擬，並按照訓練期間相同的動作選擇策略，根據 Q-Table 中的機率分佈進行抽樣： (程式碼區塊 13)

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

你應該會看到類似以下的結果：

![保持平衡的 cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀挑戰

> **任務 3**: 在這裏，我們使用的是 Q-Table 的最後一個副本，它未必是表現最佳的那個。請記住，我們已將表現最佳的 Q-Table 儲存在 `Qbest` 變數! 試着使用表現最佳的 Q-Table 執行相同範例，將 `Qbest` 複製到 `Q` ，看看你能否察覺兩者的差異。

> **任務 4**: 在這裏，我們沒有在每個步驟都選擇最佳動作，而是按照相應的機率分佈進行抽樣。每次都選擇 Q-Table 值最高的最佳動作，會不會更合理？我們可以使用 `np.argmax` 函數找出對應最高 Q-Table 值的動作編號。請實作這個策略，看看能否改善平衡效果。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## 作業
[訓練 Mountain Car](assignment.md)

## 總結

我們現在已學會如何訓練代理，只要提供一個用來定義遊戲理想狀態的回報函數，並讓代理有機會以智慧方式探索搜尋空間，就能令它們取得良好成果。我們已成功將 Q-Learning 演算法應用於離散及連續環境，但動作仍然是離散的。

我們亦必須研究動作狀態同樣連續的情況，以及觀察空間複雜得多的情況，例如 Atari 遊戲畫面。在這些問題中，我們往往需要使用更強大的機器學習技術，例如神經網絡，才能取得良好成果。這些更進階的主題，將會在我們即將推出的進階 AI 課程中講解。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->