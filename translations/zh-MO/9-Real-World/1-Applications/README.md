# 後記：現實世界中的機器學習


![以速寫筆記概述現實世界中的機器學習](../../../../translated_images/zh-MO/ml-realworld.26ee274671615577.webp)
> 速寫筆記由 [Tomomi Imura 繪製](https://www.twitter.com/girlie_mac)

在本課程中，你已學會多種準備訓練數據及建立機器學習模型的方法。你建立了一系列經典的迴歸、分群、分類、自然語言處理及時間序列模型。恭喜! 現在，你可能會想知道這一切有甚麼用途……這些模型在現實世界中有哪些應用？

雖然業界對人工智能的興趣甚濃，而人工智能通常會運用深度學習，但傳統機器學習模型仍有不少具價值的應用。你今天甚至可能已在使用其中一些應用! 在本課中，你會探索八個不同產業及專業領域如何運用這類模型，讓其應用程式為使用者帶來更高效、更可靠、更智能且更有價值的體驗。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 金融

金融業為機器學習提供了許多機會。這個領域中的不少問題都適合透過機器學習建模及解決。

### 信用卡詐騙偵測

我們在本課程較早前學過 [k-means 分群](../../5-Clustering/2-K-Means/README.md) ，但它如何應用於解決信用卡詐騙相關問題？

k-means 分群在一種稱為 <strong>離群值偵測</strong>. 的信用卡詐騙偵測技術中十分有用。離群值，即一組數據中觀察結果的偏差，可以告訴我們信用卡是否在正常情況下使用，抑或正在發生異常情況。如下方連結的論文所示，你可以使用 k-means 分群演算法整理信用卡數據，並根據每筆交易的離群程度將其分配至不同群組。然後，你可以評估風險最高的群組，判斷其中交易屬於詐騙還是合法交易。
[參考資料](https://ijariie.com/manuscript/4783)

### 財富管理

在財富管理領域，個人或公司會代表客戶管理投資。他們的工作是長期維持並增加財富，因此選擇表現良好的投資至關重要。

評估某項投資表現的一種方法，是透過統計迴歸。 [線性迴歸](../../2-Regression/1-Tools/README.md) 是了解基金相對於某項基準表現如何的實用工具。我們亦可以推斷迴歸結果是否具統計顯著性，或會對客戶的投資造成多大影響。你甚至可以使用多元迴歸進一步擴展分析，將額外的風險因素納入考慮。下方的論文以迴歸評估基金表現，說明了如何將這種方法應用於特定基金。
[參考資料](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 教育

教育領域同樣是機器學習很有趣的應用範疇。當中有不少值得處理的問題，例如偵測考試或論文中的作弊行為，以及管理批改過程中有意或無意造成的偏見。

### 預測學生行為

[Coursera](https://www.coursera.org/)是一家網上開放課程供應商，其技術網誌探討了許多工程決策。在這個個案研究中，他們繪製了一條迴歸線，嘗試探討較低的 NPS (淨推薦值) 評分與課程留存率或退課率之間是否存在關聯。
[參考資料](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### 減輕偏見

[Grammarly](https://grammarly.com)是一款檢查拼寫及文法錯誤的寫作助手，並在其產品中運用先進的 [自然語言處理系統](../../6-NLP/README.md) 。他們在技術網誌上發表了一篇有趣的個案研究，介紹如何處理機器學習中的性別偏見；你在我們的 [公平性入門課](../../1-Introduction/3-fairness/README.md).
[中也學過相關內容。](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 零售

零售業絕對能從機器學習中受益，應用範圍涵蓋改善顧客購物旅程，以至以最佳方式管理庫存。

### 個人化顧客購物旅程

Wayfair 是一家銷售家具等家居用品的公司，協助顧客找到符合其品味和需求的產品至關重要。在這篇文章中，該公司的工程師介紹了他們如何運用機器學習和 NLP「為顧客呈現合適的搜尋結果」。值得一提的是，他們的 Query Intent Engine 採用了實體擷取、分類器訓練、屬性及意見擷取，以及顧客評論情感標記。這是 NLP 在網上零售中的典型應用案例。
[參考資料](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### 庫存管理

像 [StitchFix](https://stitchfix.com)這類創新靈活的公司，透過寄送服裝盒給消費者提供服務，非常依賴機器學習來提供推薦及管理庫存。其造型團隊與商品企劃團隊攜手合作；事實上：「我們其中一位數據科學家嘗試使用遺傳演算法，並將其應用於服裝，預測哪種目前尚不存在的服裝會大受歡迎。我們把這個成果交給商品團隊，現在他們可以把它當作工具使用。」
[參考資料](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 醫療保健

醫療保健業可以運用機器學習來優化研究工作，以及解決病人再次入院或阻止疾病傳播等物流問題。

### 管理臨床試驗

臨床試驗中的毒性是製藥商十分關注的問題。毒性達到甚麼程度才算可以接受？這項研究分析了不同的臨床試驗方法，從而發展出一種預測臨床試驗結果機率的新方法。具體而言，他們運用隨機森林建立了一個 [分類器](../../4-Classification/README.md) ，能夠分辨不同藥物群組。
[參考資料](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### 管理病人再次入院

住院護理費用高昂，尤其是病人必須再次入院時。這篇論文探討一家公司如何運用機器學習，透過 [分群](../../5-Clustering/README.md) 演算法預測病人再次入院的可能性。這些群組有助分析人員「找出可能有共同原因的再次入院群組」。
[參考資料](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### 疾病管理

在 COVID-19 疫情期間，研究人員比較了 SIR、線性迴歸、邏輯函數及 ARIMA 模型，以預測病例數目。
[參考資料](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 生態與綠色科技

自然與生態由許多敏感系統構成，動物與自然之間的相互作用在其中尤為重要。我們必須準確地量度這些系統，並在發生森林火災或動物數量下降等情況時採取適當行動。

### 森林管理

你在之前的課堂學過 [強化學習](../../8-Reinforcement/README.md) 。在嘗試預測自然界的模式時，它十分有用。尤其是，它可用來追蹤森林火災及入侵物種擴散等生態問題。在加拿大，一群研究人員運用強化學習，根據衛星圖像建立森林野火動態模型。他們採用創新的「空間擴散過程 (SSP)」，將森林火災視為「景觀中任何一個格點上的代理者」。「火災在任何時間、任何地點可採取的行動，包括向北、南、東或西蔓延，或停止蔓延。」

這種方法與一般強化學習設定相反，因為相應的馬可夫決策過程 (MDP) 的動態是已知的函數，用來表示野火即時蔓延情況。」請參閱下方連結，進一步了解該研究團隊使用的經典演算法。
[參考資料](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### 動物動作感測

雖然深度學習為視覺追蹤動物動作帶來了革命性改變 (你可以自行建立 [北極熊追蹤器](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) ，但)傳統機器學習在這項工作中仍有用武之地。

用來追蹤農場動物動作的感測器及物聯網會運用這類視覺處理技術，但較基本的機器學習技術也有助於預先處理數據。例如，這篇論文使用不同的分類器演算法監察及分析綿羊的姿勢。你或許會認得第 335 頁上的 ROC 曲線。
[參考資料](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ 能源管理
  
在有關 [時間序列預測](../../7-TimeSeries/README.md)的課堂中，我們提到智能泊車咪錶的概念，透過了解供求情況為城鎮創造收入。這篇文章詳細介紹如何結合分群、迴歸及時間序列預測，並根據智能電錶的數據協助預測愛爾蘭未來的能源使用量。
[參考資料](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 保險

保險業是另一個運用機器學習建立及優化可行金融模型和精算模型的行業。 

### 波動性管理

人壽保險公司 MetLife 公開介紹了分析及減低其金融模型波動性的方法。在這篇文章中，你會看到二元及序數分類的可視化圖表，也會看到預測圖表。
[參考資料](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (封存版本)

## 🎨 藝術、文化與文學

以新聞業為例，藝術領域有許多值得探討的問題。偵測假新聞是一大難題，因為已證實假新聞會影響人們的觀點，甚至顛覆民主政體。博物館亦可透過機器學習受益，應用範圍涵蓋找出文物之間的關聯，以至資源規劃。

### 假新聞偵測

在今日的媒體環境中，偵測假新聞已演變成一場貓捉老鼠的遊戲。在這篇文章中，研究人員建議測試一個結合了我們所學多種機器學習技術的系統，並部署表現最佳的模型：「此系統以自然語言處理從數據中擷取特徵，然後使用這些特徵訓練機器學習分類器，例如樸素貝葉斯、支援向量機 (SVM)、隨機森林 (RF)、隨機梯度下降 (SGD)及邏輯迴歸(LR)."
[參考資料](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

這篇文章說明，結合不同機器學習領域可以帶來有趣的成果，並有助阻止假新聞擴散及造成實際傷害；在這個案例中，起因是有關 COVID 治療方法的謠言散播，並引發群眾暴力。

### 博物館中的機器學習

博物館正處於人工智能革命的前沿。隨着科技進步，藏品編目、數碼化及找出文物之間的關聯都變得越來越容易。像 [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) 這類計劃，正協助揭開梵蒂岡檔案館等難以查閱的藏品之謎。不過，博物館的營運方面也能從機器學習模型中受益。

例如，芝加哥藝術博物館建立模型，預測觀眾感興趣的內容及參觀展覽的時間。目標是每次使用者到訪博物館時，都能為其創造個人化且經過優化的參觀體驗。「在 2017 財政年度，模型預測的到訪人數及入場人數，準確度達 99%，」芝加哥藝術博物館高級副總裁 Andrew Simnick 表示。
[參考資料](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 市場推廣

### 顧客分群

最有效的市場推廣策略會根據不同分組，以不同方式鎖定顧客。分群分析有助識別顧客群組，從而進行更精準的市場推廣。請參閱這篇文章，進一步了解 [市場推廣中的分群分析概覽](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 挑戰

找出另一個能從本課程所學某些技術中受益的行業，並了解它如何運用機器學習。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## 複習與自學

Wayfair 的數據科學團隊製作了幾段有趣的影片，介紹他們如何在公司中運用機器學習。值得 [看看](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## 作業

[機器學習探索任務](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->