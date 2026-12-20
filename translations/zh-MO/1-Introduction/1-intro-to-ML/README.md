# 機器學習入門

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![初學者的機器學習——初學者機器學習入門](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 點擊上方圖片，觀看一段講解本課內容的短片。

歡迎參加這個為初學者而設的傳統機器學習課程! 無論你是初次接觸這個主題，還是希望重溫某個領域的資深機器學習從業者，我們都很高興你加入我們! 我們希望為你的機器學習學習之旅打造一個友善的起點，並樂意評估、回應及採納你的 [意見](https://github.com/microsoft/ML-For-Beginners/discussions).

[![機器學習入門](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 點擊上方圖片觀看短片：MIT 的 John Guttag 介紹機器學習

---
## 開始學習機器學習

開始本課程前，你需要先設定好電腦，確保可以在本機執行筆記本。

- <strong>透過以下影片設定你的電腦</strong>. 使用以下連結了解 [如何安裝 Python](https://youtu.be/CXZYvNRIAKM) 到你的系統上，並 [設定文字編輯器](https://youtu.be/EU8eayHWoZg) 以進行開發。
- **學習 Python**. 另外，建議你具備 [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott)的基本認識。Python 是一種對數據科學家很有用的程式語言，本課程也會使用它。
- **學習 Node.js 和 JavaScript**. 本課程亦會在建構網絡應用程式時使用幾次 JavaScript，因此你需要安裝 [node](https://nodejs.org) 和 [npm](https://www.npmjs.com/) ，並備有 [Visual Studio Code](https://code.visualstudio.com/) 以進行 Python 和 JavaScript 開發。
- **建立 GitHub 帳戶**. 既然你已經在 [GitHub](https://github.com)找到我們，你可能已經有帳戶；如果沒有，請建立一個，然後複製本課程的分支，以便自行使用。 (也歡迎為我們點個星星 😊)
- **探索 Scikit-learn**. 熟悉一下 [Scikit-learn](https://scikit-learn.org/stable/user_guide.html)，這是一套本課程會提及的機器學習程式庫。

---
## 甚麼是機器學習？

「機器學習」是當今最流行、最常用的詞語之一。如果你對科技有一定認識，無論從事哪個領域，都很有可能至少聽過這個詞一次。然而，對大多數人來說，機器學習的運作原理仍然十分神秘。對機器學習初學者而言，這個主題有時會令人感到難以掌握。因此，了解機器學習究竟是甚麼，並透過實際例子循序漸進地學習，十分重要。

---
## 炒作熱度曲線

![機器學習炒作熱度曲線](../../../../translated_images/zh-MO/hype.07183d711a17aafe.webp)

> Google Trends 顯示了「機器學習」一詞近期的「炒作熱度曲線」

---
## 神秘的宇宙

我們生活在一個充滿迷人謎團的宇宙中。Stephen Hawking、Albert Einstein 等偉大科學家，畢生致力於尋找有意義的資訊，揭開周遭世界的奧秘。這就是人類學習的本質：人類幼兒在成長為成年人期間，年復一年地學習新事物，並逐漸發現自己所處世界的結構。

---
## 孩子的大腦

孩子的大腦和感官會感知周遭環境中的事物，逐漸學會生命中隱藏的模式，並以此建立邏輯規則，辨認已學會的模式。人類大腦的學習過程，使人類成為世上最複雜的生物。透過不斷發現隱藏模式並以此創新，我們能在人生中持續進步。這種學習能力和不斷演進的能力，與一個名為 [腦可塑性](https://www.simplypsychology.org/brain-plasticity.html)的概念有關。從表面上看，我們可以在人類大腦的學習過程與機器學習概念之間，找到一些鼓舞人心的相似之處。

---
## 人類大腦

人類 [大腦](https://www.livescience.com/29365-human-brain.html) 會感知現實世界中的事物，處理感知到的資訊，作出理性決定，並根據情況採取某些行動。這就是我們所說的智能行為。當我們將這種智能行為過程模擬並編寫程式，應用於機器時，便稱為人工智能 (AI).

---
## 一些術語

雖然這些術語容易混淆，但機器學習 (ML) 是人工智能的重要子領域。 **ML 著重運用專門的演算法，從感知到的數據中找出有意義的資訊和隱藏模式，以支持理性決策過程**.

---
## AI、ML、深度學習

![AI、ML、深度學習、數據科學](../../../../translated_images/zh-MO/ai-ml-ds.537ea441b124ebf6.webp)

> 顯示 AI、ML、深度學習和數據科學之間關係的示意圖。資訊圖表由 [Jen Looper](https://twitter.com/jenlooper) 參考 [這張圖片](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## 涵蓋的概念

在本課程中，我們只會涵蓋初學者必須掌握的機器學習核心概念。我們主要會使用 Scikit-learn 來介紹所謂的「傳統機器學習」；這是一個優秀的程式庫，許多學生都會用它學習基礎知識。要理解更廣泛的人工智能或深度學習概念，扎實掌握機器學習的基本知識不可或缺，因此我們希望在此為你介紹這些內容。

---
## 在本課程中，你將學習：

- 機器學習的核心概念
- ML 的歷史
- ML 與公平性
- 回歸式 ML 技術
- 分類式 ML 技術
- 分群式 ML 技術
- 自然語言處理 ML 技術
- 時間序列預測 ML 技術
- 強化學習
- ML 在現實世界中的應用

---
## 我們不會涵蓋的內容

- 深度學習
- 神經網絡
- AI

為了讓學習體驗更好，我們會避開神經網絡的複雜內容、「深度學習」（使用神經網絡建立多層模型），以及 AI；這些內容會在另一個課程中討論。我們亦會推出數據科學課程，專門探討這個更大領域中的相關範疇。

---
## 為甚麼要學習機器學習？

從系統的角度來看，機器學習是指建立自動化系統，讓系統從數據中學習隱藏模式，協助作出智能決策。

這個理念多少受到人類大腦如何根據從外界感知到的數據學習事物所啟發。

✅ 花一分鐘思考一下，為甚麼企業會想嘗試採用機器學習策略，而不是建立以硬編碼規則為基礎的引擎。

---
## 數據質素為何重要

高質素的數據能提升模型效能。即使使用先進的機器學習演算法，劣質或含雜訊的數據也可能導致預測不準確。

---
## 機器學習的應用

機器學習的應用如今幾乎無處不在，就像流經社會各處的數據一樣普遍；這些數據由智能手機、互聯裝置及其他系統產生。鑑於最先進的機器學習演算法具有巨大潛力，研究人員一直探索它們解決多維度、跨學科現實問題的能力，並取得了許多正面成果。

---
## ML 的應用案例

<strong>機器學習有許多用途</strong>:

- 根據病人的病歷或報告，預測其患病的可能性。
- 利用天氣數據預測天氣現象。
- 理解文本的情感傾向。
- 偵測假新聞，阻止宣傳資訊散播。

金融、經濟、地球科學、太空探索、生物醫學工程、認知科學，甚至人文學科等領域，都已採用機器學習來解決各自領域中繁重且以數據處理為主的難題。

---
## 總結

機器學習透過從現實世界或生成的數據中找出有意義的見解，自動化模式探索的過程。它已證明在商業、醫療和金融等應用領域極具價值。

由於機器學習已廣泛普及，不論身處哪個領域，掌握其基礎知識在不久的將來都會成為必備能力。

---
# 🚀 挑戰

在紙上或使用網上應用程式，例如 [Excalidraw](https://excalidraw.com/)，畫出你對 AI、ML、深度學習和數據科學之間差異的理解。並為每種技術補充一些適合用它們解決的問題。

# [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# 複習及自學

如想進一步了解如何在雲端使用 ML 演算法，請參閱這個 [學習路徑](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

參加一個 [學習路徑](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) 了解 ML 基礎知識。

---
# 作業

[開始使用](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->