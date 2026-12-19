# 強化學習簡介

強化學習（RL）被視為基本的機械學習範式之一，與監督式學習和非監督式學習並列。RL 的核心在於作出決策：作出正確的決策，或至少從中學習。

想像你有一個模擬環境，例如股票市場。如果施加某項規管，會有甚麼結果？它會帶來正面還是負面影響？如果出現負面情況，你就需要採取這種 _負強化_, ，從中學習並調整方向。如果結果是正面的，就要以此為基礎加強 _正強化_.

![彼得與狼](../../../translated_images/zh-HK/peter.779730f9ba3a8a8d.webp)

> 彼得和他的朋友需要逃離飢餓的狼！! 圖片來源： [Jen Looper](https://twitter.com/jenlooper)

## 地區主題：彼得與狼 (俄羅斯)

[彼得與狼](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) 是一部由俄羅斯作曲家創作的音樂童話 [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev)。故事講述年輕的先鋒彼得勇敢地走出家門，前往森林空地追逐狼。在本節中，我們會訓練機械學習演算法，協助彼得：

- <strong>探索</strong> 周邊地區，並建立最佳導航地圖
- <strong>學習</strong> 如何使用滑板並在滑板上保持平衡，以便更快地四處移動。

[![彼得與狼](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 點擊上方圖片，收聽 Prokofiev 創作的《彼得與狼》

## 強化學習

在之前的章節中，你看過兩個機械學習問題的例子：

- <strong>監督式學習</strong>, 我們有資料集提供解決目標問題的範例答案。 [分類](../4-Classification/README.md) 和 [迴歸](../2-Regression/README.md) 都是監督式學習任務。
- <strong>非監督式學習</strong>, 當中沒有附有標籤的訓練資料。非監督式學習的主要例子是 [分群](../5-Clustering/README.md).

在本節中，我們會向你介紹一種不需要附有標籤的訓練資料的新型學習問題。這類問題有幾種：

- **[半監督式學習](https://wikipedia.org/wiki/Semi-supervised_learning)**, 我們有大量沒有標籤的資料，可用於預先訓練模型。
- **[強化學習](https://wikipedia.org/wiki/Reinforcement_learning)**, 智能體透過在某個模擬環境中進行實驗，學習如何作出反應。

### 例子－電腦遊戲

假設你想教電腦玩遊戲，例如國際象棋或 [Super Mario](https://wikipedia.org/wiki/Super_Mario)。要讓電腦玩遊戲，我們需要它預測在每個遊戲狀態下應該採取哪個動作。這看起來可能像是分類問題，但其實不是，因為我們沒有一個包含遊戲狀態及相應動作的資料集。雖然我們可能有一些資料，例如現有的棋局或玩家玩 Super Mario 的錄影，但這些資料很可能不足以涵蓋足夠多的可能狀態。

我們不會尋找現有的遊戲資料， <strong>而是透過強化學習</strong> (（RL）) ，根據以下概念： <em>讓電腦反覆遊玩</em> ，並觀察結果。因此，要應用強化學習，我們需要兩樣東西：

- <strong>一個環境</strong> 和 <strong>一個模擬器</strong> 讓我們可以反覆遊玩。這個模擬器會定義所有遊戲規則，以及可能的狀態和動作。

- <strong>一個獎勵函數</strong>, 用來告訴我們每個動作或每場遊戲的表現如何。

強化學習與其他機械學習類型的主要分別是，在強化學習中，我們通常要到遊戲結束才知道自己是贏是輸。因此，我們無法單憑某個動作判斷它好不好；只有在遊戲結束時才會收到獎勵。我們的目標是設計演算法，讓我們可以在不確定的條件下訓練模型。我們會學習一種名為 **Q-learning**.

## 課程

1. [強化學習與 Q-Learning 簡介](1-QLearning/README.md)
2. [使用 Gymnasium 模擬環境](2-Gym/README.md)

## 鳴謝

《強化學習簡介》由 [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->