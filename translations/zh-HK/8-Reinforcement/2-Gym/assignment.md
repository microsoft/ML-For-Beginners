# 訓練山地車

[Gymnasium](https://gymnasium.farama.org/) 的設計方式是讓所有環境都提供相同的 API，即相同的方法 `reset`, `step` 及 `render`，以及相同的 <strong>動作空間</strong> 和 <strong>觀察空間</strong>. 具體而言， `reset()` 會傳回 `(observation, info)`, `step(action)` 會傳回 `(observation, reward, terminated, truncated, info)`，而渲染則透過 `render_mode` 在呼叫 `gym.make(...)`時設定。因此，只需作出極少的程式碼修改，便應可將相同的強化學習演算法套用至不同環境。

## 山地車環境

[山地車環境](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) 有一輛車困在山谷中：

<img src="../../../../translated_images/zh-HK/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

目標是駛出山谷並取得旗幟，每一步都要執行以下其中一個動作：

| 值 | 意思 |
|---|---|
| 0 | 向左加速 |
| 1 | 不加速 |
| 2 | 向右加速 |

不過，這個問題的主要難點在於，汽車引擎的動力不足以讓它一次便爬上山。因此，唯一的成功方法是來回行駛以累積動量。

觀察空間只包含兩個值：

| 編號 | 觀察值  | 最小值 | 最大值 |
|-----|--------------|-----|-----|
|  0  | 車輛位置 | -1.2| 0.6 |
|  1  | 車輛速度 | -0.07 | 0.07 |

山地車的獎勵機制相當棘手：

 * 智能體每個時間步都會獲得 `-1` 的獎勵，直至回合結束，以鼓勵它盡可能用最少步數抵達旗幟 (已登記的獎勵門檻為 `-110`).

當車輛抵達位置 `>= 0.5` (`terminated=True`)的旗幟，或達到 200 步的時間限制時，回合便會結束 (`truncated=True`).
## 指示

調整我們的強化學習演算法，以解決山地車問題。從現有的 [notebook.ipynb](notebook.ipynb) 程式碼開始，替換環境、更改狀態離散化函數，並嘗試只作出極少的程式碼修改，讓現有演算法進行訓練。透過調整超參數來優化結果。

> <strong>注意</strong>: 可能需要調整超參數，才能令演算法收斂。 
## 評分準則

| 準則 | 表現優異 | 符合要求 | 有待改進 |
| -------- | --------- | -------- | ----------------- |
|          | 成功從 CartPole 範例調整 Q-Learning 演算法，只作出極少的程式碼修改，並能在 200 步內解決取得旗幟的問題。 | 採用了從互聯網取得的新 Q-Learning 演算法，並有完善文件說明；或採用了現有演算法，但未能達到預期結果 | 學生未能成功採用任何演算法，但已在解決問題方面邁出重要步伐 (已實作狀態離散化、Q-Table 資料結構等。) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->