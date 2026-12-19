# 訓練 Mountain Car

[Gymnasium](https://gymnasium.farama.org/) 的設計方式是讓所有環境都提供相同的 API，即相同的方法 `reset`, `step` 以及 `render`，以及相同的抽象概念，包括 <strong>動作空間</strong> 和 <strong>觀察空間</strong>. 具體而言， `reset()` 會傳回 `(observation, info)`, `step(action)` 會傳回 `(observation, reward, terminated, truncated, info)`，而渲染則透過 `render_mode` 呼叫時設定 `gym.make(...)`。因此，只需作出少量程式碼修改，便應能將相同的強化學習演算法應用於不同環境。

## Mountain Car 環境

[Mountain Car 環境](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) 內有一輛被困在山谷中的車：

<img src="../../../../translated_images/zh-MO/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

目標是駛出山谷並取得旗幟，每一步執行以下其中一項動作：

| 值 | 含義 |
|---|---|
| 0 | 向左加速 |
| 1 | 不加速 |
| 2 | 向右加速 |

不過，這個問題的主要難點在於，汽車的引擎動力不足，無法一次駛上山坡。因此，唯一的成功方法是來回行駛以累積動量。

觀察空間只包含兩個值：

| 編號 | 觀察值  | 最小值 | 最大值 |
|-----|--------------|-----|-----|
|  0  | 車輛位置 | -1.2| 0.6 |
|  1  | 車輛速度 | -0.07 | 0.07 |

Mountain Car 的獎勵機制相當棘手：

 * 代理每個時間步都會獲得 `-1` 的獎勵，直至回合結束；這會鼓勵代理盡可能在最少步數內到達旗幟 (已登記的獎勵門檻為 `-110`).

當車輛到達位置 `>= 0.5` (`terminated=True`)的旗幟，或達到 200 步的時間限制時，回合便會結束 (`truncated=True`).
## 指示

調整我們的強化學習演算法，以解決 Mountain Car 問題。先使用現有的 [notebook.ipynb](notebook.ipynb) 程式碼，替換新的環境、修改狀態離散化函數，並嘗試以最少的程式碼修改，讓現有演算法完成訓練。透過調整超參數來最佳化結果。

> <strong>注意</strong>: 可能需要調整超參數，才能令演算法收斂。 
## 評分準則

| 評核準則 | 優秀 | 合格 | 有待改進 |
| -------- | --------- | -------- | ----------------- |
|          | 成功從 CartPole 範例調整 Q-Learning 演算法，只作出最少的程式碼修改，並能在 200 步內成功解決取得旗幟的問題。 | 從網上採用新的 Q-Learning 演算法，並附有完善的文件說明；或採用現有演算法，但未能達到預期結果 | 學生未能成功採用任何演算法，但已為解決問題踏出重要步伐 (已實作狀態離散化、Q-Table 資料結構等) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->