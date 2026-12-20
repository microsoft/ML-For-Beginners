# 強化學習簡介

強化學習（RL）被視為機器學習的基本典範之一，與監督式學習和非監督式學習並列。RL 著重於決策：做出正確的決策，或至少從決策中學習。

想像你有一個模擬環境，例如股市。如果你施加某項監管，會發生什麼事？它會產生正面還是負面的影響？如果發生了負面情況，你就需要把這 _負增強_, 從中學習並改變方向。如果結果是正面的，你就需要在這種 _正增強_.

![彼得與狼](../../../translated_images/zh-TW/peter.779730f9ba3a8a8d.webp)

> 彼得和他的朋友們必須逃離飢餓的狼! 圖片來源： [Jen Looper](https://twitter.com/jenlooper)

## 區域主題：彼得與狼 (俄羅斯)

[彼得與狼](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) 是俄羅斯作曲家 [謝爾蓋·普羅高菲夫](https://en.wikipedia.org/wiki/Sergei_Prokofiev)創作的音樂童話。故事描述年輕的先鋒彼得勇敢地走出家門，前往森林空地追捕狼。在本節中，我們將訓練機器學習演算法，幫助彼得：

- <strong>探索</strong> 周遭區域並建立最佳導航地圖
- <strong>學會</strong> 如何使用滑板並保持平衡，以便更快地四處移動。

[![彼得與狼](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 點選上方圖片，聆聽普羅高菲夫的《彼得與狼》

## 強化學習

在前面的章節中，你看過兩種機器學習問題的範例：

- <strong>監督式學習</strong>, 我們有資料集，其中提供了我們想解決之問題的範例解答。 [分類](../4-Classification/README.md) 和 [迴歸](../2-Regression/README.md) 都是監督式學習任務。
- <strong>非監督式學習</strong>, 我們沒有標記過的訓練資料。非監督式學習的主要範例是 [分群](../5-Clustering/README.md).

在本節中，我們將介紹一種不需要標記訓練資料的新型學習問題。這類問題有幾種類型：

- **[半監督式學習](https://wikipedia.org/wiki/Semi-supervised_learning)**, 我們有大量未標記資料，可用來預先訓練模型。
- **[強化學習](https://wikipedia.org/wiki/Reinforcement_learning)**, 代理程式在某個模擬環境中進行實驗，藉此學習如何行動。

### 範例－電腦遊戲

假設你想教電腦玩遊戲，例如西洋棋或 [超級瑪利歐](https://wikipedia.org/wiki/Super_Mario)。要讓電腦玩遊戲，我們需要它預測在每個遊戲狀態下應該採取哪個動作。這看起來或許像是分類問題，但其實不是，因為我們沒有包含狀態及其對應動作的資料集。雖然我們可能有一些資料，例如既有的西洋棋對局，或玩家遊玩超級瑪利歐的錄影，但這些資料很可能不足以涵蓋足夠多的可能狀態。

我們不去尋找既有的遊戲資料，而是 <strong>強化學習</strong> (（RL）) 以這個想法為基礎： <em>讓電腦反覆遊玩</em> 許多次並觀察結果。因此，要應用強化學習，我們需要兩樣東西：

- <strong>一個環境</strong> 以及 <strong>一個模擬器</strong> 讓我們能反覆遊玩遊戲。這個模擬器會定義所有遊戲規則，以及可能的狀態和動作。

- <strong>一個獎勵函式</strong>, 用來告訴我們每一步或每場遊戲的表現如何。

其他類型的機器學習與 RL 的主要差異在於，RL 通常要到遊戲結束時，我們才知道是贏還是輸。因此，我們無法單獨判斷某個動作好不好，只能在遊戲結束時收到獎勵。我們的目標是設計演算法，讓我們能在不確定的情況下訓練模型。我們將介紹一種稱為 **Q-learning**.

## 課程

1. [強化學習與 Q-Learning 簡介](1-QLearning/README.md)
2. [使用 Gymnasium 模擬環境](2-Gym/README.md)

## 致謝

〈強化學習簡介〉由以下作者懷著 ♥️ 撰寫： [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->