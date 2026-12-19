# 強化學習與 Q-Learning 簡介

![以手繪筆記形式概述機器學習中的強化學習](../../../../translated_images/zh-MO/ml-reinforcement.94024374d63348db.webp)
> 手繪筆記由 [Tomomi Imura 繪製](https://www.twitter.com/girlie_mac)

強化學習涉及三個重要概念：代理、一些狀態，以及每個狀態的一組行動。代理在指定狀態執行行動後，便會獲得獎勵。再想像一下電腦遊戲《超級瑪利歐》。你就是瑪利歐，身處遊戲關卡中，站在懸崖邊。你上方有一枚金幣。你作為瑪利歐，身處遊戲關卡中的某個特定位置……這就是你的狀態。向右移動一步 (這是一個行動) 會令你跌落懸崖，並得到較低的數值分數。不過，按下跳躍按鈕便能讓你得分並存活下來。這是正面的結果，應該給予你正數值的分數。

透過使用強化學習和模擬器 (遊戲)，你可以學會如何玩這個遊戲，從而盡量提高獎勵，也就是存活下來並取得盡可能多的分數。

[![強化學習簡介](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 點擊上方圖片，聽 Dmitry 討論強化學習

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## 先決條件與設定

在本課中，我們會使用 Python 編寫一些程式碼進行實驗。你應該能夠在自己的電腦或雲端執行本課的 Jupyter Notebook 程式碼。

你可以開啟 [本課的 notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) 並跟着本課內容逐步實作。

> **注意:** 如果你從雲端開啟這段程式碼，也需要取得 [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) 檔案，因為 notebook 程式碼會使用它。請將它加入與 notebook 相同的目錄。請確保已安裝 `numpy`, `matplotlib`和 `opencv-python` 。 (`pip install numpy matplotlib opencv-python`)，因為 `rlboard.py` 會使用 OpenCV (`cv2`) 來顯示棋盤。

## 簡介

在本課中，我們會探索 **[《彼得與狼》](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, 的世界；這是一個由俄羅斯作曲家創作的音樂童話，靈感來自 [謝爾蓋·普羅科菲耶夫](https://en.wikipedia.org/wiki/Sergei_Prokofiev)。我們會使用 <strong>強化學習</strong> 讓彼得探索周遭環境、收集美味的蘋果，並避開狼。

<strong>強化學習</strong> (RL) 是一種學習技巧，讓我們能學會代理在某個 <strong>代理</strong> 及其所處的 <strong>環境</strong> 中，透過進行多次實驗來找出最佳行為。這個環境中的代理應該有一個 <strong>目標</strong>, ，並由 <strong>獎勵函數</strong>.

## 環境

為求簡單，我們假設彼得的世界是一個大小為 `width` 乘 `height`的正方形棋盤，如下所示：

![彼得的環境](../../../../translated_images/zh-MO/environment.40ba3cb66256c93f.webp)

棋盤上的每個格子可以是：

* <strong>地面</strong>, 彼得和其他生物可以在上面行走。
* <strong>水</strong>, 顯然不能在上面行走。
* 一棵 <strong>樹</strong> 或 <strong>草地</strong>, 可以在這裏休息。
* 一個 <strong>蘋果</strong>, 代表彼得樂於找到的食物，可以用來充飢。
* 一隻 <strong>狼</strong>, 牠很危險，應該避開。

有一個獨立的 Python 模組 [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py)，當中包含用來操作此環境的程式碼。由於這些程式碼對理解概念並不重要，我們會匯入該模組，並用它建立示範棋盤 (程式碼區塊 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

這段程式碼應該會輸出一張與上圖相似的環境圖片。

## 行動與策略

在這個例子中，彼得的目標是找到蘋果，同時避開狼和其他障礙物。為此，他基本上可以四處行走，直到找到蘋果。

因此，在任何位置，他都可以從以下行動中選擇一項：上、下、左、右。

我們會將這些行動定義為字典，並將它們對應至相應的座標變化組合。例如，向右移動 (`R`) 會對應至一組 `(1,0)`. (程式碼區塊 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

總括而言，這個情境中的策略和目標如下：

- <strong>代理的</strong>, 策略 (彼得) 由一種稱為 <strong>策略</strong>. 的函數定義。策略會在任何給定狀態下傳回一項行動。在我們的例子中，問題的狀態由棋盤表示，包括玩家目前所在的位置。

- <strong>強化學習的</strong>, 目標 **是最終學會一個良好的策略，讓我們能有效地解決問題。不過，作為基準，我們先考慮最簡單的策略，稱為**.

## 隨機漫步

隨機漫步 (讓我們先實作隨機漫步策略來解決問題。採用隨機漫步時，我們會從允許的行動中隨機選擇下一步，直到到達蘋果).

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

    呼叫 `walk` 應該會傳回相應路徑的長度，而每次執行的結果可能不同。 

1. 多次執行漫步實驗 (例如 100 次)，並輸出統計結果 (程式碼區塊 4):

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

    請注意，路徑的平均長度約為 30 至 40 步，這相當多，因為到最近蘋果的平均距離約為 5 至 6 步。

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## 獎勵函數

為了令策略更智能，我們需要了解哪些行動比其他行動「更好」。為此，我們需要定義目標。

目標可以用 <strong>獎勵函數</strong>, 來定義，它會為每個狀態傳回一個分數值。數值越高，代表獎勵越好。 (程式碼區塊 5)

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

獎勵函數有一個有趣之處：在大多數情況下， <em>我們只會在遊戲結束時獲得可觀的獎勵</em>. 這表示我們的演算法應該以某種方式記住最終帶來正面獎勵的「好」步驟，並提高它們的重要性。同樣地，所有導致不良結果的行動都應受到抑制。

## Q-Learning

我們在此討論的演算法稱為 **Q-Learning**. 在這個演算法中，策略由一個函數定義 (或一種資料結構) ，稱為 **Q 表**. 它會記錄給定狀態下每項行動的「好壞程度」。

之所以稱為 Q 表，是因為通常以表格或多維陣列表示會比較方便。由於棋盤的尺寸為 `width` 乘 `height`，我們可以使用形狀為 `width` 乘 `height` 乘 `len(actions)`: (程式碼區塊 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

的 numpy 陣列來表示 Q 表。請注意，我們將 Q 表中的所有值初始化為相同數值，在這個例子中是 0.25。這相當於「隨機漫步」策略，因為每個狀態中的所有行動都同樣好。我們可以將 Q 表傳入 `plot` 函數，以便在棋盤上顯示此表： `m.plot(Q)`.

![彼得的環境](../../../../translated_images/zh-MO/env_init.04e8f26d2d60089e.webp)

每個格子的中央都有一個「箭頭」，表示偏好的移動方向。由於所有方向都一樣，畫面會顯示一個點。

現在我們需要執行模擬、探索環境，並學習出更好的 Q 表數值分佈，讓我們能更快找到通往蘋果的路徑。

## Q-Learning 的核心：貝爾曼方程

開始移動後，每項行動都會有相應的獎勵；換言之，理論上我們可以根據最高的即時獎勵來選擇下一項行動。然而，在大多數狀態下，這一步並不能達成找到蘋果的目標，因此我們無法立即判斷哪個方向較好。

> 請記住，重要的不是即時結果，而是我們在模擬結束時取得的最終結果。

為了考慮這種延遲獎勵，我們需要運用 **[動態規劃](https://en.wikipedia.org/wiki/Dynamic_programming)**, 的原則，以遞迴方式思考問題。

假設我們目前處於狀態 *s*, ，並希望移動至下一個狀態 *s'*. 如此一來，我們會得到即時獎勵 *r(s,a)*, ，該獎勵由獎勵函數定義，此外還會有一些未來獎勵。假設我們的 Q 表能正確反映每項行動的「吸引力」，那麼在狀態 *s'* 我們會選擇一項行動 *a* ，其對應的 *Q(s',a')*. 值最高。因此，在狀態 *s* 能取得的最佳未來獎勵 `max`<sub>a'</sub>*Q(s',a')* (，是在所有可能行動中計算最大值 *a'* ，這些行動處於狀態 *s'*).

這便得出 <strong>貝爾曼公式</strong> ，用來計算狀態 *s*, 在給定行動 *a*:

<img src="../../../../translated_images/zh-MO/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

時的 Q 表值。這裏的 γ 稱為 <strong>折扣因子</strong> ，用來決定應該在多大程度上偏好目前的獎勵，而非未來的獎勵，反之亦然。

## 學習演算法

根據上述方程，我們現在可以為學習演算法編寫偽程式碼：

* 將所有狀態和行動的 Q 表 Q 初始化為相同數值
* 設定學習率 α ← 1
* 重複執行模擬多次
   1. 從隨機位置開始
   1. 重複
        1. 選擇一項行動 *a* ，處於狀態 *s*
        2. 執行行動，移動至新狀態 *s'*
        3. 如果遇到遊戲結束條件，或總獎勵過低，便退出模擬  
        4. 計算獎勵 *r* ，即新狀態下的獎勵
        5. 根據貝爾曼方程更新 Q 函數： *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. 更新總獎勵並降低 α。

## 利用與探索

在上述演算法中，我們沒有說明在第 2.1 步應如何選擇行動。如果隨機選擇行動，我們便會隨機 <strong>探索</strong> 環境，而且很可能會經常死亡，也會探索一些平常不會前往的區域。另一種做法是 <strong>利用</strong> 我們已知的 Q 表數值，從而選擇最佳行動 (即在狀態下選擇 Q 表值較高的行動) ，該狀態為 *s*. 然而，這會阻止我們探索其他狀態，而且我們可能因此找不到最佳解決方案。

因此，最佳做法是在探索與利用之間取得平衡。可以在狀態 *s* 根據 Q 表中的數值比例來選擇行動。起初，Q 表中的數值都一樣，這相當於隨機選擇；但隨着我們更了解環境，代理會更有可能沿着最佳路線前進，同時偶爾也會選擇尚未探索的路徑。

## Python 實作

現在我們可以實作學習演算法了。在此之前，我們還需要一個函數，將 Q 表中的任意數值轉換為相應行動的機率向量。

1. 建立一個函數 `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    我們會在原始向量中加入一些 `eps` ，以避免在初始情況下向量所有分量都相同時出現除以零的情況。

讓學習演算法執行 5000 次實驗，這些實驗也稱為 <strong>訓練週期</strong>: (程式碼區塊 8)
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

執行此演算法後，Q 表應會更新為一組數值，用來表示每個步驟中不同行動的吸引力。我們可以在每個格子繪製一個指向理想移動方向的向量，藉此將 Q 表視覺化。為求簡單，我們以小圓圈代替箭頭尖端。

<img src="../../../../translated_images/zh-MO/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## 檢視策略

由於 Q-Table 列出了每個狀態下各個動作的「吸引力」，因此很容易利用它來定義我們在這個世界中的有效導航方式。最簡單的情況下，我們可以選擇 Q-Table 數值最高所對應的動作： (程式碼區塊 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> 如果你多次執行上面的程式碼，可能會注意到有時它會「卡住」，這時你需要按下筆記本中的 STOP 按鈕來中斷執行。這是因為可能會出現兩個狀態在最佳 Q-Value 方面互相「指向」對方的情況，結果智能體便會無限期地在這兩個狀態之間移動。

## 🚀挑戰

> **任務 1:** 修改 `walk` 函數，將路徑的最大長度限制在指定步數內 (例如 100)，並留意上面的程式碼有時會返回這個數值。

> **任務 2:** 修改 `walk` 函數，使其不會返回之前已到過的地方。這樣可避免 `walk` 陷入循環，但智能體仍可能被「困」在無法逃離的位置。

## 導航

更好的導航策略是我們在訓練期間使用的策略，它結合了利用與探索。在這種策略中，我們會按照一定的機率選擇每個動作，而該機率與 Q-Table 中的數值成正比。這種策略仍可能令智能體返回已探索過的位置，但正如你從以下程式碼所見，它會使前往目標位置的平均路徑非常短 (請記住， `print_statistics` 會執行模擬 100 次): (程式碼區塊 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

執行這段程式碼後，你應該會得到比之前小得多的平均路徑長度，介乎 3 至 6 之間。

## 探究學習過程

正如我們所提到，學習過程是在探索與利用已獲得的問題空間結構知識之間取得平衡。我們已看到，學習結果 (幫助智能體找到通往目標的較短路徑的能力) 有所提升，但觀察學習過程中平均路徑長度的變化也很有意思：

<img src="../../../../translated_images/zh-MO/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

學習過程可以概括如下：

- <strong>平均路徑長度增加</strong>. 我們在這裡看到，平均路徑長度起初會增加。這可能是因為當我們對環境一無所知時，很可能會被困在不利的狀態中，例如水域或有狼的地方。隨着我們學到更多，並開始運用這些知識，我們可以在環境中探索更長時間，但仍不太清楚蘋果在哪裡。

- **隨着學到更多，路徑長度減少**. 學到足夠的知識後，智能體便更容易達成目標，路徑長度也開始縮短。不過，我們仍會進行探索，因此常常偏離最佳路徑並探索新的選項，令路徑比最短路徑更長。

- <strong>路徑長度突然增加</strong>. 我們還可以從這張圖中觀察到，在某個時刻，路徑長度突然增加。這表明這個過程具有隨機性，而且我們有時可能會用新數值覆寫 Q-Table 的係數，從而「破壞」它。理想情況下，應透過降低學習率來盡量減少這種情況 (例如，在訓練後期，我們只會以很小的幅度調整 Q-Table 的數值).

總括而言，重要的是要記住，學習過程的成效與品質在很大程度上取決於多項參數，例如學習率、學習率衰減和折扣因子。這些通常稱為 <strong>超參數</strong>, 以便與 <strong>參數</strong>, 區分，後者會在訓練期間進行最佳化 (例如 Q-Table 係數)。尋找最佳超參數值的過程稱為 <strong>超參數最佳化</strong>, 這值得另作專題探討。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## 作業 
[更真實的世界](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->