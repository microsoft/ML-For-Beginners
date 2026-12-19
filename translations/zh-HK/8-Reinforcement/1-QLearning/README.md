# 強化學習與 Q-Learning 簡介

![以速寫筆記形式總結機器學習中的強化學習](../../../../translated_images/zh-HK/ml-reinforcement.94024374d63348db.webp)
> 速寫筆記由 [Tomomi Imura 繪製](https://www.twitter.com/girlie_mac)

強化學習涉及三個重要概念：代理程式、一些狀態，以及每個狀態的一組動作。代理程式在指定狀態執行動作後，便會獲得獎勵。再想像一下電腦遊戲 Super Mario。你是 Mario，身處遊戲關卡，站在懸崖邊。你上方有一枚金幣。作為 Mario，身處遊戲關卡中的某個特定位置……這就是你的狀態。向右移動一步 (一個動作) 會令你跌落懸崖，並得到較低的數值分數。不過，按下跳躍按鈕就可以讓你得分，而且仍然存活。這是正面的結果，應該獲得正數分數。

透過使用強化學習和模擬器 (遊戲)，你可以學習如何玩這個遊戲，以盡量提高獎勵，也就是存活下來並取得盡可能多的分數。

[![強化學習簡介](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 按一下上方圖片，聽 Dmitry 討論強化學習

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## 先決條件及設定

在本課中，我們會試用一些 Python 程式碼。你應該能夠在自己的電腦或雲端執行本課的 Jupyter Notebook 程式碼。

你可以開啟 [本課的 Notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) 並跟着本課逐步實作。

> **注意:** 如果你從雲端開啟這段程式碼，亦需要取得 [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) 檔案，Notebook 程式碼會用到它。請將它放在與 Notebook 相同的目錄。確保已安裝 `numpy`, `matplotlib`和 `opencv-python` 。 (`pip install numpy matplotlib opencv-python`)，因為 `rlboard.py` 會使用 OpenCV (`cv2`) 來繪製棋盤。

## 簡介

在本課中，我們會探索 **[《彼得與狼》](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, 這個世界。它的靈感來自俄羅斯作曲家創作的音樂童話， [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev)。我們會使用 <strong>強化學習</strong> 讓 Peter 探索周遭環境、收集美味的蘋果，並避開狼。

<strong>強化學習</strong> (RL) 是一種學習技術，讓我們能透過大量實驗，學習代理程式在某個 <strong>代理程式</strong> 和 <strong>環境</strong> 中的最佳行為。這個環境中的代理程式應該有一個 <strong>目標</strong>, ，並由 <strong>獎勵函數</strong>.

## 環境

為求簡單，假設 Peter 的世界是一個大小為 `width` 乘 `height`的正方形棋盤，如下所示：

![Peter 的環境](../../../../translated_images/zh-HK/environment.40ba3cb66256c93f.webp)

棋盤上的每個格子可以是：

* <strong>地面</strong>, Peter 和其他生物可以在上面行走。
* <strong>水</strong>, 顯然不能在上面行走。
* 一棵 <strong>樹</strong> 或 <strong>草地</strong>, 可以在這裏休息。
* 一個 <strong>蘋果</strong>, 代表 Peter 會樂於找到、用來充飢的東西。
* 一隻 <strong>狼</strong>, 牠很危險，應該避開。

另有一個獨立的 Python 模組， [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py)，內含與這個環境互動的程式碼。由於理解我們的概念並不需要了解這段程式碼，我們會匯入這個模組，並用它建立示範棋盤 (程式碼區塊 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

這段程式碼應該會列印出一幅與上圖相似的環境圖片。

## 動作與策略

在我們的例子中，Peter 的目標是找到蘋果，同時避開狼和其他障礙物。為此，他基本上可以四處行走，直到找到蘋果為止。

因此，在任何位置，他都可以從以下動作中選擇一個：上、下、左和右。

我們會將這些動作定義為字典，並將它們對應至相應的座標變化組合。例如，向右移動 (`R`) 會對應至一組數值 `(1,0)`. (程式碼區塊 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

總括而言，這個情境的策略和目標如下：

- <strong>策略</strong>, 是我們的代理程式 (Peter) 所採用的，稱為 <strong>策略函數</strong>. 策略函數是一個會在任何指定狀態下傳回動作的函數。在我們的例子中，問題的狀態由棋盤表示，其中包括玩家目前的位置。

- <strong>強化學習的</strong>, 目標 **是最終學會一個良好的策略函數，讓我們能有效率地解決問題。不過，作為基準，我們先考慮最簡單的策略，稱為**.

## 隨機漫步

首先，讓我們透過實作隨機漫步策略來解決問題。使用隨機漫步時，我們會從允許的動作中隨機選擇下一個動作，直到到達蘋果為止 (程式碼區塊 3).

1. 使用以下程式碼實作隨機漫步：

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

    呼叫 `walk` 應該會傳回相應路徑的長度，而這個長度每次執行都可能不同。 

1. 多次執行漫步實驗 (例如 100 次)，並列印所得的統計資料 (程式碼區塊 4):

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

    請注意，路徑的平均長度約為 30 至 40 步，這相當長，因為最近蘋果的平均距離約為 5 至 6 步。

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## 獎勵函數

要令策略變得更智能，我們需要了解哪些移動比其他移動「更好」。為此，我們需要定義目標。

目標可以用 <strong>獎勵函數</strong>, 來定義；它會為每個狀態傳回某個分數值。數值愈高，獎勵就愈高。 (程式碼區塊 5)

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

關於獎勵函數，一個有趣的地方是，在大多數情況下， <em>我們只會在遊戲結束時獲得可觀的獎勵</em>. 這表示我們的演算法應該設法記住帶來最終正面獎勵的「好」步驟，並提高它們的重要性。同樣地，所有導致不良結果的移動都應受到抑制。

## Q-Learning

我們在此會討論一種名為 **Q-Learning**. 的演算法。在這個演算法中，策略由一個函數 (或資料結構) 定義，稱為 **Q-Table**. 它會記錄指定狀態下每個動作的「好壞程度」。

之所以稱為 Q-Table，是因為通常以表格或多維陣列來表示會較方便。由於棋盤的尺寸為 `width` 乘 `height`，我們可以使用形狀為 `width` 乘 `height` 乘 `len(actions)`: (程式碼區塊 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

請注意，我們將 Q-Table 的所有值初始化為相同數值，在這個例子中是 0.25。這對應於「隨機漫步」策略，因為每個狀態下的所有移動都同樣理想。我們可以將 Q-Table 傳給 `plot` 函數，以便在棋盤上顯示此表： `m.plot(Q)`.

![Peter 的環境](../../../../translated_images/zh-HK/env_init.04e8f26d2d60089e.webp)

每個格子的中央都有一個「箭嘴」，表示優先移動的方向。由於所有方向都一樣，因此會顯示一個點。

現在我們需要執行模擬、探索環境，並學習更理想的 Q-Table 值分佈，讓我們可以更快找到通往蘋果的路徑。

## Q-Learning 的核心：Bellman 方程式

開始移動後，每個動作都會有相應的獎勵；換言之，理論上我們可以根據最高的即時獎勵來選擇下一個動作。然而，在大多數狀態下，移動都不能達成找到蘋果的目標，因此我們無法立即判斷哪個方向較好。

> 請記住，重要的不是即時結果，而是最終結果，也就是我們在模擬結束時會得到的結果。

為了處理這種延遲獎勵，我們需要運用 **[動態規劃](https://en.wikipedia.org/wiki/Dynamic_programming)**, 的原則，讓我們能以遞迴方式思考問題。

假設我們現在處於狀態 *s*, ，並想移動至下一個狀態 *s'*. 這樣做會令我們獲得即時獎勵 *r(s,a)*, ，由獎勵函數定義，另外還有一些未來獎勵。假設 Q-Table 能正確反映每個動作的「吸引力」，那麼在狀態 *s'* 我們會選擇一個動作 *a* ，令 *Q(s',a')*. 取得最大值。這樣，在狀態 *s* 我們能得到的最佳未來獎勵， `max`<sub>a'</sub>*Q(s',a')* (此處的最大值是對所有可能動作計算得出 *a'* 在狀態 *s'*).

由此可得出 **Bellman 公式** ，用來計算狀態 *s*, 採取動作 *a*:

<img src="../../../../translated_images/zh-HK/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

時 Q-Table 的值。這裏的 γ 稱為 <strong>折扣因子</strong> ，用來決定你應在多大程度上偏好目前的獎勵而非未來的獎勵，反之亦然。

## 學習演算法

根據上面的方程式，我們現在可以為學習演算法編寫偽程式碼：

* 將所有狀態和動作的 Q-Table Q 初始化為相同數值
* 設定學習率 α ← 1
* 重複執行多次模擬
   1. 從隨機位置開始
   1. 重複
        1. 選擇一個動作 *a* 在狀態 *s*
        2. 執行動作，移動至新狀態 *s'*
        3. 如果遇到遊戲結束條件，或總獎勵太低，便結束模擬  
        4. 計算獎勵 *r* 在新狀態下
        5. 根據 Bellman 方程式更新 Q 函數： *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. 更新總獎勵並降低 α。

## 利用與探索

在上述演算法中，我們沒有說明在步驟 2.1 應如何選擇動作。如果隨機選擇動作，我們便會隨機 <strong>探索</strong> 環境，而且很可能經常死亡，也會探索一些平常不會前往的區域。另一種做法是 <strong>利用</strong> 我們已知的 Q-Table 值，因而選擇最佳動作 (也就是 Q-Table 值較高的動作) 在狀態 *s*. 然而，這樣會阻止我們探索其他狀態，而且我們很可能找不到最佳解決方案。

因此，最佳做法是在探索與利用之間取得平衡。方法是在狀態 *s* 根據 Q-Table 中的值按比例選擇動作。在開始時，Q-Table 的值都相同，因此會相當於隨機選擇；但隨着我們更加了解環境，就更有可能沿着最佳路線行動，同時偶爾讓代理程式選擇尚未探索的路徑。

## Python 實作

現在我們已準備好實作學習演算法。在此之前，我們還需要一個函數，將 Q-Table 中任意的數值轉換為相應動作的機率向量。

1. 建立函數 `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    我們會在原始向量中加入幾個 `eps` ，以便在初始情況下避免除以 0；此時向量的所有元素都相同。

讓學習演算法執行 5000 次實驗，這些實驗亦稱為 **epochs**: (程式碼區塊 8)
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

執行這個演算法後，Q-Table 應會更新為一組數值，用來表示每個步驟中不同動作的吸引力。我們可以在每個格子繪製一個向量，指向理想的移動方向，藉此將 Q-Table 視覺化。為求簡單，我們會畫一個小圓圈來代替箭嘴的尖端。

<img src="../../../../translated_images/zh-HK/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## 檢查策略

由於 Q-Table 列出每個狀態下各個動作的「吸引力」，因此很容易利用它來定義在我們世界中的有效導航方式。在最簡單的情況下，我們可以選擇 Q-Table 數值最高的動作： (程式碼區塊 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> 如果你多次執行上面的程式碼，可能會留意到它有時會「卡住」，而你需要按筆記本中的 STOP 按鈕來中斷執行。這是因為可能出現兩個狀態就最佳 Q 值而言彼此「指向」對方的情況，令代理程式不斷在這些狀態之間移動。

## 🚀挑戰

> **任務 1:** 修改 `walk` 函式，將路徑的最長長度限制在指定步數內 (例如 100)，並留意上面的程式碼有時會傳回這個數值。

> **任務 2:** 修改 `walk` 函式，令它不會返回之前已到過的地方。這樣便能防止 `walk` 陷入無限循環，但代理程式仍有可能被「困」在一個無法脫身的位置。

## 導航

更好的導航策略，是採用我們在訓練期間使用的策略，結合利用與探索。在這個策略中，我們會按照 Q-Table 中的數值比例，以特定機率選擇每個動作。這種策略仍可能令代理程式返回已探索過的位置，但正如你從以下程式碼所見，它能令前往目標位置的平均路徑非常短 (請記住， `print_statistics` 會執行模擬 100 次): (程式碼區塊 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

執行這段程式碼後，你應該會得到遠低於之前的平均路徑長度，介乎 3 至 6 之間。

## 探究學習過程

正如我們所提及，學習過程是在探索與利用已獲得的問題空間結構知識之間取得平衡。我們已看到，學習結果 (幫助代理程式找出前往目標的短路徑的能力) 有所改善，但觀察學習過程中平均路徑長度的變化也很有意思：

<img src="../../../../translated_images/zh-HK/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

學習過程可總結如下：

- <strong>平均路徑長度增加</strong>. 我們在這裏看到，平均路徑長度最初會增加。這可能是因為當我們對環境一無所知時，很容易被困在不利的狀態，例如水域或狼所在的位置。隨着我們學到更多並開始運用這些知識，我們可以探索環境更長時間，但仍未很清楚蘋果在哪裏。

- **隨着學習增加，路徑長度下降**. 學到足夠知識後，代理程式會更容易達成目標，路徑長度亦開始下降。不過，我們仍會進行探索，所以經常偏離最佳路徑，並探索新的選擇，令路徑比最佳路徑更長。

- <strong>長度突然增加</strong>. 我們亦從圖表中觀察到，路徑長度在某個時候突然增加。這反映了過程的隨機性，也說明我們有時會以新數值覆寫 Q-Table 係數，從而「破壞」它們。理想情況下，我們應透過降低學習率，盡量減少這種情況 (例如，在訓練接近結束時，我們只會以較小的數值調整 Q-Table 的值).

總括而言，重要的是要記住，學習過程的成效和質素很大程度取決於一些參數，例如學習率、學習率衰減和折扣因子。這些通常稱為 <strong>超參數</strong>, 以便與 <strong>參數</strong>, 區分，後者會在訓練期間進行最佳化 (例如 Q-Table 係數)。尋找最佳超參數值的過程稱為 <strong>超參數最佳化</strong>, 值得另闢專題探討。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## 作業 
[更逼真的世界](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->