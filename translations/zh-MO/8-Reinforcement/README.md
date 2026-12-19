# 強化學習簡介

強化學習（RL）被視為機器學習的基本範式之一，與監督式學習及非監督式學習並列。RL 關乎如何作出決策：作出正確的決策，或至少從中學習。

試想像你有一個模擬環境，例如股票市場。如果施加某項規定，會發生甚麼事？它會帶來正面還是負面的影響？如果出現負面情況，你便需要接受這種 _負向強化_, ，從中學習並改變方向。如果結果是正面的，你便需要繼續利用這種 _正向強化_.

![彼得與狼](../../../translated_images/zh-MO/peter.779730f9ba3a8a8d.webp)

> 彼得和他的朋友需要逃離飢餓的狼！! 圖片由 [Jen Looper](https://twitter.com/jenlooper)

## 地區主題：彼得與狼 (俄羅斯)

[彼得與狼](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) 是俄羅斯作曲家 [謝爾蓋·普羅科菲耶夫](https://en.wikipedia.org/wiki/Sergei_Prokofiev)創作的音樂童話。故事講述年輕的少先隊員彼得勇敢地走出家門，前往森林空地追趕狼。在本節中，我們會訓練機器學習演算法，協助彼得：

- <strong>探索</strong> 周邊地區並建立最佳導航地圖
- <strong>學習</strong> 如何使用滑板並保持平衡，以便更快地四處移動。

[![彼得與狼](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 點擊上方圖片，聆聽普羅科菲耶夫的《彼得與狼》

## 強化學習

在前面的章節中，你已看過兩種機器學習問題的例子：

- <strong>監督式學習</strong>, 我們有提供問題示例解法的資料集，作為解決目標問題的參考。 [分類](../4-Classification/README.md) 和 [迴歸](../2-Regression/README.md) 都是監督式學習任務。
- <strong>非監督式學習</strong>, 我們沒有已標記的訓練資料。非監督式學習的主要例子是 [分群](../5-Clustering/README.md).

本節將介紹一種不需要已標記訓練資料的新型學習問題。這類問題有幾種：

- **[半監督式學習](https://wikipedia.org/wiki/Semi-supervised_learning)**, 我們有大量未標記資料，可用來預先訓練模型。
- **[強化學習](https://wikipedia.org/wiki/Reinforcement_learning)**, 智能體在某個模擬環境中進行實驗，藉此學習如何行動。

### 例子：電腦遊戲

假設你想教電腦玩一款遊戲，例如西洋棋或 [超級瑪利歐](https://wikipedia.org/wiki/Super_Mario)。要讓電腦玩遊戲，我們需要它預測在每個遊戲狀態下應該採取哪個行動。這看似是分類問題，但其實不是，因為我們沒有包含狀態及相應行動的資料集。雖然我們可能有一些資料，例如現有的西洋棋對局，或玩家玩《超級瑪利歐》的錄影，但這些資料很可能不足以涵蓋足夠多的可能狀態。

強化學習並非尋找現有的遊戲資料，而是 <strong>強化學習</strong> (（RL）) 以一個概念為基礎： <em>讓電腦反覆遊玩</em> 並觀察結果。因此，要應用強化學習，我們需要兩項要素：

- <strong>一個環境</strong> 以及 <strong>一個模擬器</strong> 讓我們可以反覆遊玩。這個模擬器會定義所有遊戲規則，以及可能出現的狀態和行動。

- <strong>一個獎勵函數</strong>, 用來告訴我們每一步或每局遊戲的表現如何。

強化學習與其他類型機器學習的主要分別是，在 RL 中，我們通常要到遊戲結束時才知道自己是贏還是輸。因此，我們無法單憑某個行動判斷它好不好；只有在遊戲結束時才會收到獎勵。我們的目標是設計演算法，讓模型能在不確定的情況下接受訓練。我們將會學習一種名為 **Q-learning**.

## 課程

1. [強化學習與 Q-Learning 簡介](1-QLearning/README.md)
2. [使用 Gymnasium 模擬環境](2-Gym/README.md)

## 鳴謝

《強化學習簡介》由 [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->