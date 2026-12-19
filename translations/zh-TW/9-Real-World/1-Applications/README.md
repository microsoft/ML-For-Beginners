# 後記：真實世界中的機器學習


![以速寫筆記呈現真實世界中的機器學習摘要](../../../../translated_images/zh-TW/ml-realworld.26ee274671615577.webp)
> 速寫筆記作者： [Tomomi Imura](https://www.twitter.com/girlie_mac)

在這套課程中，你學會了許多準備訓練資料及建立機器學習模型的方法。你建立了一系列經典的迴歸、分群、分類、自然語言處理和時間序列模型。恭喜! 現在，你可能會想知道這一切有什麼用……這些模型在真實世界中有哪些應用？

雖然業界對 AI 的關注大多集中在通常會運用深度學習的技術，但傳統機器學習模型仍有許多很有價值的應用。你現在甚至可能就在使用其中一些應用! 在本課程中，你將探索八個不同產業與專業領域如何運用這類模型，讓應用程式的效能更好、更可靠、更智慧，並為使用者帶來更高價值。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 金融

金融業為機器學習提供許多機會。這個領域中的許多問題都適合透過機器學習建模並解決。

### 信用卡詐欺偵測

我們學過 [k-means 分群](../../5-Clustering/2-K-Means/README.md) ，但它如何應用於解決信用卡詐欺相關問題呢？

k-means 分群在一種稱為 <strong>離群值偵測</strong>. 的信用卡詐欺偵測技術中非常實用。離群值，也就是一組資料中觀測值的偏差，可以告訴我們信用卡是否正被正常使用，或是發生了異常情況。如以下連結的論文所示，你可以使用 k-means 分群演算法整理信用卡資料，並根據每筆交易看起來有多異常，將其分配到一個群集。接著，你可以評估風險最高的群集，判斷其中的交易是詐欺還是合法交易。
[參考資料](https://ijariie.com/manuscript/4783)

### 財富管理

在財富管理領域，個人或公司會代表客戶處理投資事務。他們的工作是長期維持並增加財富，因此選擇表現良好的投資標的至關重要。

評估特定投資表現的一種方法是使用統計迴歸。 [線性迴歸](../../2-Regression/1-Tools/README.md) 是了解基金相較於某項基準表現如何的實用工具。我們也可以推斷迴歸結果在統計上是否顯著，或會對客戶的投資造成多大影響。你甚至可以使用多元迴歸進一步擴展分析，將其他風險因素納入考量。若想了解如何將這種方法用於特定基金，請參閱以下使用迴歸評估基金績效的論文。
[參考資料](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 教育

教育領域也是機器學習非常有趣的應用範圍。這裡有許多值得解決的問題，例如偵測考試或論文作弊，以及管理批改過程中有意或無意的偏見。

### 預測學生行為

[Coursera](https://www.coursera.org/)這家線上開放課程平台設有精彩的技術部落格，分享許多工程決策。在這個案例研究中，他們繪製了一條迴歸線，試圖探究 NPS 偏低 (淨推薦值) 的評分與課程留存率或流失率之間是否存在關聯。
[參考資料](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### 降低偏見

[Grammarly](https://grammarly.com)這款能檢查拼字和文法錯誤的寫作助理，在其產品中運用了先進的 [自然語言處理系統](../../6-NLP/README.md) 。他們在技術部落格發表了一篇有趣的案例研究，介紹如何處理機器學習中的性別偏見；我們在 [公平性入門課程](../../1-Introduction/3-fairness/README.md).
[中也學過這個主題。參考資料](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 零售

零售業絕對能從機器學習中受益，應用範圍從打造更完善的顧客旅程，到以最佳方式管理庫存，不一而足。

### 個人化顧客旅程

Wayfair 是一家販售家具等居家用品的公司，協助顧客找到符合其品味與需求的產品至關重要。在這篇文章中，該公司的工程師說明他們如何運用機器學習和 NLP「為顧客呈現合適的搜尋結果」。值得一提的是，他們的 Query Intent Engine 採用實體擷取、分類器訓練、屬性與意見擷取，以及顧客評論情緒標記。這是 NLP 在線上零售領域中的典型應用案例。
[參考資料](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### 庫存管理

像 [StitchFix](https://stitchfix.com)這樣創新靈活的公司，透過盒裝服務將服飾寄送給消費者，因此高度仰賴機器學習來提供推薦並管理庫存。事實上，他們的造型團隊會與商品企劃團隊合作：「我們有位資料科學家試用了遺傳演算法，並將它應用在服飾上，預測哪些目前尚不存在的服裝款式會受到歡迎。我們把成果交給商品團隊，現在他們可以將它作為工具使用。」
[參考資料](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 醫療保健

醫療保健領域可以運用機器學習來最佳化研究工作，以及解決病患再入院或阻止疾病傳播等物流問題。

### 管理臨床試驗

臨床試驗中的毒性是藥廠非常關注的問題。可容忍的毒性程度是多少？在這項研究中，研究人員分析各種臨床試驗方法，進而提出一種預測臨床試驗結果機率的新方法。具體而言，他們運用隨機森林建立了一個 [分類器](../../4-Classification/README.md) ，能夠區分不同藥物群組。
[參考資料](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### 醫院再入院管理

醫療照護費用高昂，尤其是病患必須再次住院時。這篇論文介紹了一家公司，該公司運用機器學習，透過 [分群](../../5-Clustering/README.md) 演算法預測病患再入院的可能性。這些群集有助於分析人員「找出可能有共同原因的再入院群組」。
[參考資料](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### 疾病管理

COVID-19 疫情期間，研究人員比較了 SIR、線性迴歸、邏輯函數和 ARIMA 模型，用來預測病例數。
[參考資料](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 生態與綠色科技

自然與生態由許多敏感系統構成，動物與自然之間的相互作用是關注的核心。我們必須準確衡量這些系統，並在發生森林火災或動物族群數量下降等狀況時採取適當行動。

### 森林管理

你學過 [強化學習](../../8-Reinforcement/README.md) 。在預測自然界的模式時，這種方法非常實用。尤其是，它可以用來追蹤森林火災和入侵物種擴散等生態問題。在加拿大，一群研究人員運用強化學習，根據衛星影像建立森林野火動態模型。他們採用創新的「空間擴散過程 (SSP)」，將森林火災想像成「位於景觀中任一格的代理者」。「火災在任何時間點、任何位置所能採取的動作，包括向北、南、東或西蔓延，或是不蔓延。」

這種方法顛倒了一般強化學習的設定，因為相應的馬可夫決策過程 (MDP) 是已知的即時野火蔓延函數。」請參閱以下連結，深入了解這個研究團隊使用的經典演算法。
[參考資料](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### 動物動作感測

雖然深度學習已徹底改變動物動作的視覺追蹤方式， (你也可以自行打造 [北極熊追蹤器](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) ，)但傳統機器學習在這項任務中仍有用武之地。

用來追蹤農場動物動作的感測器和 IoT 會運用這類視覺處理技術，但更基本的機器學習技術也有助於預先處理資料。例如，在這篇論文中，研究人員使用各種分類器演算法監測並分析綿羊的姿勢。你可能會認出第 335 頁上的 ROC 曲線。
[參考資料](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ 能源管理
  
在我們介紹 [時間序列預測](../../7-TimeSeries/README.md)的課程中，我們曾以智慧停車收費表為例，說明如何根據供需狀況為城鎮創造收入。這篇文章詳細介紹如何結合分群、迴歸和時間序列預測，協助預測愛爾蘭未來的能源使用量，並以智慧電表資料為依據。
[參考資料](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 保險

保險業也是運用機器學習建立並最佳化可行金融與精算模型的產業。 

### 波動性管理

人壽保險公司 MetLife 公開說明了他們如何分析並降低金融模型中的波動性。在這篇文章中，你會看到二元和序位分類的視覺化圖表，也會看到預測圖表。
[參考資料](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (封存版本)

## 🎨 藝術、文化與文學

以新聞業為例，藝術領域有許多值得探討的問題。假新聞偵測是一大難題，因為假新聞已被證明會影響民眾觀點，甚至顛覆民主政體。博物館也能從機器學習中受益，應用範圍從找出文物之間的關聯，到規劃資源。

### 假新聞偵測

在當今媒體環境中，偵測假新聞已成為一場貓捉老鼠的遊戲。在這篇文章中，研究人員建議測試一個結合多種我們學過的機器學習技術的系統，並部署表現最佳的模型：「此系統以自然語言處理從資料中擷取特徵，接著使用這些特徵訓練機器學習分類器，例如 Naive Bayes、Support Vector Machine (SVM)、Random Forest (RF)、Stochastic Gradient Descent (SGD)和 Logistic Regression(LR)."
[參考資料](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

這篇文章顯示，結合不同機器學習領域的方法可以產生有趣的結果，有助於阻止假新聞擴散並造成實際傷害；在這個案例中，促使研究展開的原因是有關 COVID 治療的謠言擴散，並引發了暴民暴力。

### 博物館中的機器學習

博物館正邁入 AI 革命的浪潮。隨著科技進步，藏品的編目與數位化，以及找出文物之間的關聯，都變得更加容易。像是 [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) 這類專案，正協助揭開梵蒂岡檔案館等難以接觸的典藏之謎。不過，博物館的營運層面也同樣受益於機器學習模型。

例如，芝加哥藝術博物館建立模型，預測觀眾感興趣的展覽，以及他們何時會參觀。目標是讓使用者每次造訪博物館時，都能獲得個人化且最佳化的參觀體驗。「在 2017 會計年度，模型預測的參觀人次和門票收入，準確度達到 99%，」芝加哥藝術博物館資深副總裁 Andrew Simnick 表示。
[參考資料](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 行銷

### 顧客分群

最有效的行銷策略會根據不同分組，以不同方式鎖定顧客。分群分析有助於識別顧客群組，進而進行更精準的行銷。請參閱這篇文章，進一步了解 [行銷中的分群分析概覽](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 挑戰

找出另一個能從本課程所學技術中受益的產業，並了解它如何運用機器學習。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## 複習與自學

Wayfair 的資料科學團隊製作了幾部有趣的影片，介紹他們如何在公司中運用機器學習。值得 [看看](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## 作業

[機器學習尋寶](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->