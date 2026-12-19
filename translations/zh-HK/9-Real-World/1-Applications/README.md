# 後記：現實世界中的機器學習


![以速寫筆記概述現實世界中的機器學習](../../../../translated_images/zh-HK/ml-realworld.26ee274671615577.webp)
> 速寫筆記由 [Tomomi Imura 繪製](https://www.twitter.com/girlie_mac)

在本課程中，你學習了多種準備訓練資料及建立機器學習模型的方法。你建立了一系列經典的迴歸、聚類、分類、自然語言處理及時間序列模型。恭喜! 現在，你可能會想知道這一切有甚麼用……這些模型在現實世界中有哪些應用？

雖然業界對通常會運用深度學習的 AI 越來越感興趣，但傳統機器學習模型仍有不少實用之處。你今天甚至可能已經在使用其中一些應用! 在本課中，你會了解八個不同的行業和專業領域如何運用這類模型，令其應用更高效、更可靠、更智能，並為用戶帶來更大價值。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 金融

金融業為機器學習提供了許多發展機會。這個領域的許多問題都適合透過 ML 建模及解決。

### 信用卡詐騙偵測

我們在課程較早時學過 [k-means 聚類](../../5-Clustering/2-K-Means/README.md) ，但它可以如何用來解決信用卡詐騙相關問題？

k-means 聚類在一種稱為 <strong>離群值偵測</strong>. 的信用卡詐騙偵測技術中非常有用。離群值，亦即一組資料中觀察結果的偏差，可以告訴我們信用卡是否在正常情況下使用，抑或出現了異常狀況。如以下連結的論文所示，你可以使用 k-means 聚類演算法整理信用卡資料，並根據每宗交易看起來有多異常，將其分配至不同群集。然後，你可以評估風險最高的群集，找出當中的欺詐交易和正當交易。
[參考資料](https://ijariie.com/manuscript/4783)

### 財富管理

在財富管理領域，個人或公司會代表客戶處理投資。他們的工作是長遠維持及增加財富，因此選擇表現良好的投資至關重要。

評估某項投資表現的一種方法，是使用統計迴歸。 [線性迴歸](../../2-Regression/1-Tools/README.md) 是了解基金相對於某項基準表現的實用工具。我們亦可以推斷迴歸結果在統計上是否顯著，或會對客戶的投資造成多大影響。你甚至可以使用多元迴歸進一步擴展分析，將其他風險因素納入考慮。以下論文以迴歸評估基金表現，示範了這種方法如何應用於特定基金。
[參考資料](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 教育

教育領域也是一個非常有趣的 ML 應用範疇。當中有不少值得解決的問題，例如偵測測驗或論文中的作弊行為，或處理批改過程中有意或無意造成的偏見。

### 預測學生行為

[Coursera](https://www.coursera.org/)是一個網上公開課程平台，其技術網誌詳談了許多工程決策。在這個案例研究中，他們繪製了一條迴歸線，嘗試探討較低的 NPS（ (淨推薦值) 評分與課程留存率或流失率之間是否存在關聯。
[參考資料](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### 減少偏見

[Grammarly](https://grammarly.com)是一款檢查拼字和文法錯誤的寫作助理，其產品廣泛採用先進的 [自然語言處理系統](../../6-NLP/README.md) 。他們在技術網誌上發表了一篇有趣的案例研究，講述如何處理機器學習中的性別偏見；你在我們的 [公平性入門課](../../1-Introduction/3-fairness/README.md).
[參考資料](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 零售

零售業絕對可以從 ML 中受益，應用範圍涵蓋改善顧客旅程，以至以最佳方式管理庫存。

### 個人化顧客旅程

Wayfair 是一家家居用品公司，銷售家具等商品；協助顧客找到符合其品味和需要的產品，對公司至關重要。在這篇文章中，該公司的工程師介紹了他們如何運用 ML 和 NLP「為顧客呈現合適的搜尋結果」。值得一提的是，他們的 Query Intent Engine 採用了實體抽取、分類器訓練、屬性與意見抽取，以及顧客評論情緒標記。這是 NLP 在網上零售中的典型應用案例。
[參考資料](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### 庫存管理

像 [StitchFix](https://stitchfix.com)這類創新靈活的公司，透過盒裝服務向消費者寄送服裝，並高度依賴 ML 提供推薦和管理庫存。其造型團隊與商品採購團隊緊密合作。事實上：「我們有一位數據科學家試驗了一種遺傳演算法，並將它應用於服裝，預測目前尚不存在、但可能大受歡迎的服裝款式。我們把成果交給商品團隊，現在他們可以將其用作工具。」
[參考資料](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 醫療保健

醫療保健業可以運用 ML 優化研究工作，也可以處理病人再次入院或阻止疾病傳播等物流問題。

### 管理臨床試驗

臨床試驗中的毒性是藥物製造商非常關注的問題。毒性達到甚麼程度才算可以接受？在這項研究中，研究人員分析了各種臨床試驗方法，並據此提出一種預測臨床試驗結果機率的新方法。具體而言，他們能夠使用隨機森林建立一個 [分類器](../../4-Classification/README.md) ，用以區分不同藥物群組。
[參考資料](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### 管理病人再次入院

住院護理費用高昂，尤其是病人必須再次入院時。這篇論文介紹了一家公司如何運用 ML，透過 [聚類](../../5-Clustering/README.md) 演算法預測病人再次入院的可能性。這些群集有助分析人員「找出可能有共同成因的再次入院群組」。
[參考資料](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### 疾病管理

在 COVID-19 疫情期間，研究人員比較了 SIR、線性迴歸、邏輯函數及 ARIMA 模型，以預測個案數字。
[參考資料](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 生態與綠色科技

自然與生態由許多敏感的系統組成，動物與自然之間的相互作用是關注焦點。準確量度這些系統，並在發生森林火災或動物數量下降等情況時採取適當行動，十分重要。

### 森林管理

你在之前的課程中學過 [強化學習](../../8-Reinforcement/README.md) 。在預測自然界的模式時，它非常有用。具體而言，它可用於追蹤森林火災及入侵物種擴散等生態問題。在加拿大，一群研究人員利用強化學習，根據衛星圖像建立森林野火動態模型。他們採用創新的「空間擴散過程（ (SSP)）」，把森林火災視為「景觀中任何格點上的代理」。火災在任何時間點可以採取的行動，包括向北、南、東或西蔓延，或停止蔓延。」

這種方法將一般強化學習的設定反轉，因為相應馬可夫決策過程（ (MDP) ）的動態，是一個已知的即時野火蔓延函數。」請透過以下連結進一步了解這群研究人員使用的經典演算法。
[參考資料](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### 動物動作感測

雖然深度學習令追蹤動物動作的視覺技術大幅革新， (你仍可以自行建立 [北極熊追蹤器](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) ，)而傳統 ML 在這項工作中仍然有用。

追蹤農場動物動作的感測器和 IoT 會使用這類視覺處理技術，但更基本的 ML 技術也適合用來預先處理資料。例如，在這篇論文中，研究人員使用不同的分類器演算法監察和分析綿羊的姿勢。你可能會認出第 335 頁上的 ROC 曲線。
[參考資料](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ 能源管理
  
在有關 [時間序列預測](../../7-TimeSeries/README.md)的課程中，我們提到智能泊車收費錶這個概念，透過了解供求情況為城鎮增加收入。這篇文章詳細說明了如何結合聚類、迴歸和時間序列預測，根據智能電錶的數據，協助預測愛爾蘭未來的能源用量。
[參考資料](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 保險

保險業也是運用 ML 建構及優化可行金融和精算模型的行業之一。 

### 波動性管理

人壽保險公司 MetLife 坦誠介紹了他們分析及降低金融模型波動性的方法。在這篇文章中，你會看到二元和序數分類的視覺化圖表，也會看到預測圖表。
[參考資料](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (存檔版本)

## 🎨 藝術、文化與文學

以新聞業為例，藝術領域存在許多有趣的問題。偵測假新聞是一個重大難題，因為事實證明，假新聞會影響民眾的看法，甚至推翻民主政體。博物館也可以在各方面運用 ML，從找出文物之間的關聯，到規劃資源。

### 假新聞偵測

在今日的媒體環境中，偵測假新聞已演變成一場貓捉老鼠的遊戲。在這篇文章中，研究人員建議測試一個結合多種我們學過的 ML 技術的系統，並部署表現最佳的模型：「這個系統以自然語言處理從資料中抽取特徵，然後利用這些特徵訓練機器學習分類器，例如樸素貝葉斯、支援向量機（ (SVM)）、隨機森林（ (RF)）、隨機梯度下降（ (SGD)）和邏輯迴歸（(LR)."
[參考資料](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

這篇文章展示了結合不同 ML 領域如何帶來有趣的成果，協助阻止假新聞散播並造成實際傷害。在這個案例中，研究的起因是有關 COVID 治療方法的謠言四處流傳，並引發暴民暴力事件。

### 博物館中的 ML

隨着科技進步，博物館正站在 AI 革命的浪潮尖端，館藏的編目和數碼化，以及找出文物之間的關聯，都變得越來越容易。像 [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) 這類項目，正協助揭開梵蒂岡檔案館等難以查閱的館藏之謎。不過，ML 模型也能為博物館帶來商業方面的好處。

例如，芝加哥藝術博物館建立了模型，預測觀眾感興趣的展覽，以及他們會在甚麼時候到場。目標是每次用戶到訪博物館時，都能為他們帶來個人化且完善的參觀體驗。「2017 財政年度，模型預測的參觀人次和入場人次準確度達 99%，」芝加哥藝術博物館高級副總裁 Andrew Simnick 表示。
[參考資料](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 市場營銷

### 客戶分群

最有效的市場營銷策略會根據不同分組，以不同方式鎖定客戶。群集分析有助識別客戶群，從而進行更具針對性的市場營銷。請在這篇文章中進一步了解 [市場營銷中的群集分析概覽](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 挑戰

找出另一個能從本課程所學的某些技術中受益的行業，並了解它如何運用 ML。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## 複習與自學

Wayfair 的數據科學團隊製作了幾段有趣的影片，介紹他們如何在公司運用 ML。值得 [看看](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## 作業

[ML 尋寶活動](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->