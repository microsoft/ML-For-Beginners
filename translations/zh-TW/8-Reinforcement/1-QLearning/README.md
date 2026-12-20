# 強化學習與 Q-learning 簡介

![以手繪筆記呈現的機器學習強化學習摘要](../../../../translated_images/zh-TW/ml-reinforcement.94024374d63348db.webp)
> 手繪筆記由 [Tomomi Imura 繪製](https://www.twitter.com/girlie_mac)

強化學習包含三個重要概念：代理程式、一些狀態，以及每個狀態的一組動作。代理程式在指定狀態執行動作後，便會獲得獎勵。再想像一下電腦遊戲《超級瑪利歐》。你就是瑪利歐，身處某個關卡，站在懸崖邊。你上方有一枚金幣。你作為瑪利歐，在關卡中的特定位置……這就是你的狀態。向右移動一步 (這個動作) 會讓你掉下懸崖，並得到較低的分數。然而，按下跳躍按鈕就能讓你得分並存活下來。這是正面的結果，因此應該給予正數分數。

透過強化學習和模擬器 (這款遊戲)，你可以學會如何玩這款遊戲，藉此最大化獎勵：存活下來並盡可能取得更多分數。

[![強化學習簡介](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 點選上方圖片，聆聽 Dmitry 討論強化學習

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## 先備知識與設定

在本課程中，我們會使用 Python 撰寫一些程式碼並進行實驗。你應該能夠在自己的電腦上或雲端執行本課程的 Jupyter Notebook 程式碼。

你可以開啟 [課程筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) 並跟著本課程逐步操作。

> **注意:** 如果你是從雲端開啟這份程式碼，也需要取得 [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) 檔案，筆記本程式碼會用到它。請將它放在與筆記本相同的目錄中。請確認 `numpy`, `matplotlib`和 `opencv-python` 都已安裝 (`pip install numpy matplotlib opencv-python`)，因為 `rlboard.py` 會使用 OpenCV (`cv2`) 來繪製棋盤。

## 簡介

在本課程中，我們將探索 **[《彼得與狼》](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, 的世界；這部作品的靈感來自俄羅斯作曲家 [謝爾蓋・普羅高菲夫](https://en.wikipedia.org/wiki/Sergei_Prokofiev)創作的音樂童話。我們將運用 <strong>強化學習</strong> 讓彼得探索環境、收集美味的蘋果，並避免遇見大野狼。

<strong>強化學習</strong> (RL) 是一種學習技巧，能讓我們透過進行多次實驗，學得某個 <strong>代理程式</strong> 在某個 <strong>環境</strong> 中的最佳行為。在此環境中，代理程式應該有一個由 <strong>目標</strong>, 所定義的 <strong>獎勵函數</strong>.

## 環境

為了簡化問題，我們將彼得的世界設想為一個大小為 `width` x `height`的正方形棋盤，如下所示：

![彼得的環境](../../../../translated_images/zh-TW/environment.40ba3cb66256c93f.webp)

棋盤中的每個格子可能是：

* <strong>地面</strong>, 彼得和其他生物可以在上面行走。
* <strong>水域</strong>, 顯然，你不能在上面行走。
* 一棵 <strong>樹</strong> 或 <strong>草地</strong>, 可以在此休息。
* 一顆 <strong>蘋果</strong>, 代表彼得會樂於找到的食物。
* 一隻 <strong>狼</strong>, 牠很危險，應該避開。

另有一個獨立的 Python 模組， [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py)，其中包含操作此環境的程式碼。由於理解概念並不需要了解這些程式碼，我們會匯入該模組，並用它建立範例棋盤 (程式碼區塊 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

執行這段程式碼應該會列印出一張與上方圖片相似的環境圖。

## 動作與策略

在我們的範例中，彼得的目標是找到蘋果，同時避開狼和其他障礙。為此，他基本上可以四處走動，直到找到蘋果為止。

因此，在任何位置，他都可以選擇以下其中一個動作：上、下、左、右。

我們會將這些動作定義為字典，並將它們對應到相應的座標變化量組合。例如，向右移動 (`R`) 會對應到一組數值 `(1,0)`. (程式碼區塊 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

總而言之，這個情境的策略與目標如下：

- <strong>代理程式的</strong>, 策略 (彼得) 由一種稱為 <strong>策略</strong>. 的函式定義。策略會在任何指定狀態下傳回動作。在我們的例子中，問題的狀態以棋盤表示，其中包含玩家目前的位置。

- <strong>強化學習的</strong>, 目標是最終學得良好的策略，讓我們能有效率地解決問題。不過，作為基準，我們先來看看最簡單的策略，稱為 <strong>隨機漫步</strong>.

## 隨機漫步

首先，讓我們透過實作隨機漫步策略來解決問題。採用隨機漫步時，我們會從允許的動作中隨機選擇下一個動作，直到抵達蘋果為止 (程式碼區塊 3).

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

    呼叫 `walk` 應會傳回相應路徑的長度，而這個長度可能因執行次數而異。 

1. 多次執行漫步實驗 (例如，執行 100 次)，並列印結果統計資料 (程式碼區塊 4):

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

    請注意，路徑的平均長度約為 30 到 40 步；考量到距離最近蘋果的平均距離約為 5 到 6 步，這算是相當多。

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## 獎勵函數

若要讓策略更聰明，我們需要了解哪些移動比其他移動「更好」。為此，我們需要定義目標。

目標可以透過 <strong>獎勵函數</strong>, 來定義；函數會為每個狀態傳回一個分數值。數值越高，獎勵函數越好。 (程式碼區塊 5)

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

獎勵函數有個有趣之處：在大多數情況下， <em>只有在遊戲結束時才會得到大量獎勵</em>. 這表示我們的演算法應該以某種方式記住那些能在最後帶來正向獎勵的「好」步驟，並提高它們的重要性。同樣地，所有導致不良結果的移動都應該受到抑制。

## Q-learning

我們將在此討論的一種演算法稱為 **Q-learning**. 在此演算法中，策略由一個函式 (或資料結構) 定義，稱為 **Q 表**. 它會記錄在特定狀態下，各個動作的「好壞程度」。

之所以稱為 Q 表，是因為通常以表格或多維陣列表示會比較方便。由於棋盤的維度為 `width` x `height`，我們可以用形狀為 `width` x `height` x `len(actions)`: (程式碼區塊 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

的 numpy 陣列來表示 Q 表。請注意，我們將 Q 表中的所有值初始化為相同數值，在這個例子中是 0.25。這對應到「隨機漫步」策略，因為在每個狀態下，所有移動都同樣理想。我們可以將 Q 表傳遞給 `plot` 函式，以便在棋盤上將表格視覺化： `m.plot(Q)`.

![彼得的環境](../../../../translated_images/zh-TW/env_init.04e8f26d2d60089e.webp)

每個格子的中央都有一個「箭頭」，表示偏好的移動方向。由於所有方向都一樣，因此會顯示一個點。

現在我們需要執行模擬、探索環境，並學習更好的 Q 表值分布，這將使我們能更快找到通往蘋果的路徑。

## Q-learning 的核心：貝爾曼方程式

開始移動後，每個動作都會有相應的獎勵；也就是說，理論上我們可以根據最高的即時獎勵來選擇下一個動作。然而，在大多數狀態下，移動並不能達成找到蘋果的目標，因此我們無法立即判斷哪個方向比較好。

> 請記住，重要的不是眼前的結果，而是模擬結束時我們會得到的最終結果。

為了將延遲獎勵納入考量，我們需要運用 **[動態規劃](https://en.wikipedia.org/wiki/Dynamic_programming)**, 的原則，讓我們能遞迴地思考問題。

假設我們目前處於狀態 *s*, ，並且想要移動到下一個狀態 *s'*. 這麼做會讓我們獲得即時獎勵 *r(s,a)*, ，此獎勵由獎勵函數定義，此外還會得到一些未來獎勵。假設 Q 表正確反映了每個動作的「吸引力」，那麼在狀態 *s'* 我們會選擇動作 *a* ，使 *Q(s',a')*. 的值最大。因此，在狀態 *s* 能得到的最佳未來獎勵，將由 `max`<sub>a'</sub>*Q(s',a')* (在此處取最大值時，會遍歷所有可能的動作 *a'* 和狀態 *s'*).

這便得到用來計算狀態 <strong>貝爾曼公式</strong> 中 Q 表值的公式；此處的狀態為 *s*, ，給定的動作為 *a*:

<img src="../../../../translated_images/zh-TW/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

其中 γ 是所謂的 <strong>折扣因子</strong> 它決定了你應在多大程度上偏重當前獎勵而非未來獎勵，反之亦然。

## 學習演算法

根據上述方程式，我們現在可以為學習演算法撰寫偽程式碼：

* 將所有狀態與動作的 Q 表 Q 初始化為相同數值
* 設定學習率 α ← 1
* 重複模擬多次
   1. 從隨機位置開始
   1. 重複
        1. 選擇一個動作 *a* 在狀態 *s*
        2. 執行動作，移動到新的狀態 *s'*
        3. 如果遇到遊戲結束條件，或總獎勵太低，就結束模擬  
        4. 計算新狀態的獎勵 *r* 在新狀態下
        5. 根據貝爾曼方程式更新 Q 函數： *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. 更新總獎勵並降低 α。

## 利用與探索

在上述演算法中，我們沒有說明在步驟 2.1 中應如何選擇動作。如果隨機選擇動作，我們就會隨機 <strong>探索</strong> 環境，而且很可能經常死亡，也會探索一些平常不會前往的區域。另一種做法是 <strong>利用</strong> 已知的 Q 表值，並據此選擇最佳動作；也就是在狀態 (選擇 Q 表值較高的動作) ，此狀態為 *s*. 然而，這會阻止我們探索其他狀態，而且我們很可能找不到最佳解。

因此，最佳做法是在探索與利用之間取得平衡。可以透過以下方式達成：在狀態 *s* 中，依照 Q 表中的值所代表的機率來選擇動作。剛開始時，Q 表中的值都相同，因此會相當於隨機選擇；但隨著我們對環境了解得更多，就會更傾向走最佳路線，同時偶爾仍讓代理程式選擇尚未探索過的路徑。

## Python 實作

現在可以開始實作學習演算法了。在此之前，我們還需要一個函式，將 Q 表中的任意數值轉換為相應動作的機率向量。

1. 建立一個函式 `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    我們會在原始向量中加入一些 `eps` ，以避免在初始情況下發生除以 0 的問題；此時向量中的所有分量都相同。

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

執行此演算法後，Q 表應該會更新為一組數值，用以表示每個步驟中不同動作的吸引力。我們可以在每個格子繪製一個指向理想移動方向的向量，藉此將 Q 表視覺化。為了簡化呈現，我們以小圓圈代替箭頭尖端。

<img src="../../../../translated_images/zh-TW/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## 檢查策略

由於 Q-Table 列出了每個狀態下各個動作的「吸引力」，因此我們很容易利用它來定義在這個世界中的有效導航方式。在最簡單的情況下，我們可以選擇 Q-Table 數值最高的動作： (程式碼區塊 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> 如果你多次執行上方的程式碼，可能會注意到它有時會「卡住」，而你必須按下筆記本中的 STOP 按鈕來中斷執行。這是因為可能會出現兩個狀態在最佳 Q 值上「指向」彼此的情況，此時代理程式就會無限期地在這兩個狀態之間移動。

## 🚀挑戰

> **任務 1:** 修改 `walk` 函式，將路徑的最大長度限制在特定步數內 (例如 100)，並觀察上方的程式碼不時回傳這個值。

> **任務 2:** 修改 `walk` 函式，使其不會回到先前已經到過的地方。這可以避免 `walk` 陷入無限迴圈，不過代理程式仍可能被「困」在無法脫身的位置。

## 導航

更好的導航策略，是使用我們在訓練期間採用的策略，結合利用與探索。在這個策略中，我們會以一定的機率選擇每個動作，而機率與 Q-Table 中的數值成正比。這種策略仍可能讓代理程式返回已探索過的位置，但如你從下方的程式碼所見，它能讓前往目標位置的平均路徑非常短 (請記得， `print_statistics` 會執行模擬 100 次): (程式碼區塊 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

執行這段程式碼後，你應該會得到比之前小得多的平均路徑長度，約落在 3 到 6 之間。

## 探究學習過程

如我們所提過的，學習過程是在探索與利用對問題空間結構的既有認識之間取得平衡。我們已經看到，學習的成果 (協助代理程式找到通往目標的短路徑的能力) 有所提升，但觀察學習過程中平均路徑長度的變化也很有意思：

<img src="../../../../translated_images/zh-TW/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

學習過程可以歸納如下：

- <strong>平均路徑長度增加</strong>. 我們在這裡看到，平均路徑長度起初會增加。這可能是因為當我們對環境一無所知時，很容易被困在不利的狀態中，例如水域或狼所在的位置。隨著我們學到更多，並開始運用這些知識，我們可以在環境中探索更久，但我們仍不太清楚蘋果的位置。

- **隨著學習增加，路徑長度減少**. 一旦學到足夠的知識，代理程式就更容易達成目標，路徑長度也開始縮短。不過，我們仍會進行探索，因此經常偏離最佳路徑並探索新的選項，導致路徑比最佳路徑更長。

- <strong>路徑長度突然增加</strong>. 我們從這張圖還可以觀察到，路徑長度在某個時間點突然增加。這顯示了這個過程的隨機性，也說明我們有時可能會以新數值覆寫 Q-Table 係數，反而使其「變差」。理想上，應透過降低學習率來盡量減少這種情況 (例如，在訓練接近尾聲時，我們只以小幅度調整 Q-Table 的數值).

總體而言，請記得學習過程的成效與品質，很大程度取決於學習率、學習率衰減和折扣因子等參數。這些通常稱為 <strong>超參數</strong>, 用來與 <strong>參數</strong>, 區分，後者是我們在訓練期間進行最佳化的項目 (例如 Q-Table 係數)。尋找最佳超參數值的過程稱為 <strong>超參數最佳化</strong>, 這值得另闢一個主題來討論。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## 作業 
[更真實的世界](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->