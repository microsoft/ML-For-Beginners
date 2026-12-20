# 訓練 Mountain Car

[Gymnasium](https://gymnasium.farama.org/) 的設計方式是讓所有環境都提供相同的 API，也就是相同的方法 `reset`, `step` 以及 `render`，以及相同的抽象概念，包括 <strong>動作空間</strong> 以及 <strong>觀測空間</strong>. 具體而言， `reset()` 會傳回 `(observation, info)`, `step(action)` 會傳回 `(observation, reward, terminated, truncated, info)`，而渲染則透過 `render_mode` 在呼叫 `gym.make(...)`時進行設定。因此，只需對程式碼做最少的修改，就應該能將相同的強化學習演算法套用至不同環境。

## Mountain Car 環境

[Mountain Car 環境](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) 中有一輛受困在山谷中的車：

<img src="../../../../translated_images/zh-TW/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

目標是駛出山谷並抵達旗幟處；每一步都要執行下列其中一個動作：

| 值 | 意義 |
|---|---|
| 0 | 向左加速 |
| 1 | 不加速 |
| 2 | 向右加速 |

然而，這個問題的主要難點在於，汽車的引擎動力不足，無法一次就爬上山。因此，唯一的成功方法是來回行駛以累積動量。

觀測空間只包含兩個值：

| 編號 | 觀測值  | 最小值 | 最大值 |
|-----|--------------|-----|-----|
|  0  | 車輛位置 | -1.2| 0.6 |
|  1  | 車輛速度 | -0.07 | 0.07 |

Mountain Car 的獎勵機制相當棘手：

 * 代理程式在每個時間步都會獲得 `-1` 的獎勵，直到回合結束為止，以鼓勵它盡可能在最少步數內抵達旗幟處 (登錄的獎勵門檻為 `-110`).

當車輛抵達位置 `>= 0.5` (`terminated=True`)處的旗幟，或達到 200 步的時間限制時，回合便會結束 (`truncated=True`).
## 說明

調整我們的強化學習演算法，以解決 Mountain Car 問題。請從現有的 [notebook.ipynb](notebook.ipynb) 程式碼開始，替換成新的環境、修改狀態離散化函式，並嘗試在盡量少修改程式碼的情況下，讓現有演算法進行訓練。調整超參數以最佳化結果。

> <strong>注意</strong>: 可能需要調整超參數，才能讓演算法收斂。 
## 評分標準

| 評量項目 | 優秀 | 尚可 | 仍需改進 |
| -------- | --------- | -------- | ----------------- |
|          | 成功將 CartPole 範例中的 Q-Learning 演算法以最少的程式碼修改套用至此問題，並能在 200 步內成功抵達旗幟處。 | 採用了網路上的新 Q-Learning 演算法，且文件記錄完整；或採用了現有演算法，但未達到預期結果 | 學生未能成功採用任何演算法，但已為解決問題邁出重要步伐 (（已實作狀態離散化、Q-Table 資料結構等）) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->