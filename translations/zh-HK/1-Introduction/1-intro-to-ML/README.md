# 機器學習簡介

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![初學者的機器學習——機器學習入門](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 點擊上方圖片，觀看逐步講解本課內容的短片。

歡迎參加這個為初學者而設的傳統機器學習課程! 無論你是初次接觸這個主題，還是有經驗的機器學習從業者，想重溫某個範疇，我們都很高興你加入我們! 我們希望為你的機器學習學習之旅創造一個友善的起點，並樂意評估、回覆及採納你的 [意見](https://github.com/microsoft/ML-For-Beginners/discussions).

[![機器學習簡介](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 點擊上方圖片觀看影片：MIT 的 John Guttag 介紹機器學習

---
## 開始學習機器學習

開始學習本課程前，你需要設定好電腦，確保可以在本機執行筆記本。

- <strong>觀看以下影片設定你的電腦</strong>. 使用以下連結了解如何 [安裝 Python](https://youtu.be/CXZYvNRIAKM) 到你的系統上，並 [設定文字編輯器](https://youtu.be/EU8eayHWoZg) 以便進行開發。
- **學習 Python**. 此外，建議你具備 [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott)的基本認識。這是一種對數據科學家很有用的程式語言，本課程亦會使用。
- **學習 Node.js 和 JavaScript**. 本課程亦會在製作網頁應用程式時使用 JavaScript，因此你需要安裝 [node](https://nodejs.org) 和 [npm](https://www.npmjs.com/) ，並安裝 [Visual Studio Code](https://code.visualstudio.com/) 以便開發 Python 和 JavaScript。
- **建立 GitHub 帳戶**. 既然你在這裏找到我們， [GitHub](https://github.com)你可能已經有帳戶；如果還沒有，請建立帳戶，然後複製這個課程的分支，供自己使用。 (也歡迎給我們一顆星 😊)
- **探索 Scikit-learn**. 熟悉一下 [Scikit-learn](https://scikit-learn.org/stable/user_guide.html)這是一套我們在課堂中會提及的機器學習程式庫。

---
## 甚麼是機器學習？

「機器學習」是當今最受歡迎、最常用的詞語之一。如果你對科技有一定認識，無論從事哪個領域，很可能至少聽過這個詞一次。然而，對大多數人來說，機器學習的運作方式仍然是個謎。對初學者而言，這個主題有時會令人覺得難以應付。因此，了解機器學習實際上是甚麼，並透過實際例子逐步學習，十分重要。

---
## 炒作曲線

![機器學習炒作曲線](../../../../translated_images/zh-HK/hype.07183d711a17aafe.webp)

> Google Trends 顯示「機器學習」一詞近期的「炒作曲線」

---
## 神秘的宇宙

我們身處一個充滿奇妙謎團的宇宙。Stephen Hawking、Albert Einstein 等偉大科學家，一生都致力尋找有意義的資訊，揭開周遭世界的謎團。這就是人類學習的本質：人類孩子在成長至成年人的過程中，年復一年地學習新事物，逐步了解自己所處世界的結構。

---
## 孩子的大腦

孩子的大腦和感官會感知周遭環境，並逐漸學會生活中隱藏的模式，從而建立邏輯規則，辨認已學會的模式。人類大腦的學習過程，令人成為世上最複雜的生物。透過不斷發現隱藏模式並在此基礎上創新，我們能在一生中持續進步。這種學習能力和演化能力，與一個稱為 [腦部可塑性](https://www.simplypsychology.org/brain-plasticity.html)的概念有關。表面上，我們可以在人類大腦的學習過程和機器學習概念之間，找到一些鼓舞人心的相似之處。

---
## 人類大腦

這個 [人類大腦](https://www.livescience.com/29365-human-brain.html) 會感知現實世界中的事物，處理所感知的資訊，作出理性決定，並根據情況採取特定行動。這就是我們所說的智能行為。當我們把這種智能行為過程仿製並編入機器時，便稱為人工智能 (AI).

---
## 一些術語

雖然這些術語容易混淆，但機器學習 (ML) 是人工智能的一個重要子集。 **機器學習旨在運用專門的演算法，從感知到的數據中找出有意義的資訊和隱藏模式，以支持理性決策過程**.

---
## 人工智能、機器學習、深度學習

![人工智能、機器學習、深度學習、數據科學](../../../../translated_images/zh-HK/ai-ml-ds.537ea441b124ebf6.webp)

> 圖表展示人工智能、機器學習、深度學習和數據科學之間的關係。資訊圖表由 [Jen Looper](https://twitter.com/jenlooper) 參考自 [這張圖](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## 要學習的概念

在本課程中，我們只會涵蓋初學者必須掌握的機器學習核心概念。我們會主要使用 Scikit-learn，介紹所謂的「傳統機器學習」。這是一個優秀的程式庫，許多學生都會用它來學習基礎知識。要理解人工智能或深度學習的更廣泛概念，扎實的機器學習基礎知識不可或缺，因此我們希望在這裏提供這些內容。

---
## 在本課程中，你會學到：

- 機器學習的核心概念
- 機器學習的歷史
- 機器學習與公平性
- 回歸機器學習技術
- 分類機器學習技術
- 分群機器學習技術
- 自然語言處理機器學習技術
- 時間序列預測機器學習技術
- 強化學習
- 機器學習的實際應用

---
## 本課程不會涵蓋的內容

- 深度學習
- 神經網絡
- 人工智能

為了提供更好的學習體驗，我們會避開神經網絡的複雜內容、以神經網絡建立多層模型的「深度學習」，以及人工智能；這些內容會在另一個課程中討論。我們亦會在日後推出數據科學課程，專門探討這個更大領域中的相關範疇。

---
## 為甚麼要學習機器學習？

從系統角度來看，機器學習是指建立能從數據中學習隱藏模式的自動化系統，以協助作出智能決策。

這個想法大致受到人類大腦學習某些事物的方式啟發：大腦會根據從外部世界感知到的數據進行學習。

✅ 花一分鐘想想，為甚麼企業會想嘗試使用機器學習策略，而不是建立一個以硬編碼規則為本的引擎。

---
## 數據質素為何重要

高質素的數據能提升模型表現。即使使用先進的機器學習演算法，質素差或帶有雜訊的數據也可能導致預測不準確。

---
## 機器學習的應用

機器學習的應用現時幾乎無處不在，正如流經社會各處的數據一樣普及；這些數據由智能手機、連接裝置及其他系統產生。鑑於最先進的機器學習演算法潛力巨大，研究人員一直探索這些演算法解決多維度、跨學科現實問題的能力，並取得了許多正面成果。

---
## 機器學習的應用例子

<strong>機器學習有很多用途</strong>:

- 根據病人的病歷或報告，預測其患病的可能性。
- 利用天氣數據預測天氣狀況。
- 了解文本的情感傾向。
- 偵測假新聞，阻止宣傳訊息散播。

金融、經濟、地球科學、太空探索、生物醫學工程、認知科學，甚至人文學科，都已採用機器學習來解決各自領域中繁重且涉及大量數據處理的問題。

---
## 總結

機器學習透過從現實世界或生成的數據中找出有意義的見解，將發現模式的過程自動化。它已證明在商業、醫療和金融等領域的應用中極具價值。

由於機器學習已廣泛應用，對於來自任何領域的人來說，在不久的將來掌握機器學習基礎都會是必需的。

---
# 🚀 挑戰

在紙上或使用網上應用程式（例如） [Excalidraw](https://excalidraw.com/)繪畫或整理你對人工智能、機器學習、深度學習和數據科學之間差異的理解。再列出一些適合由這些技術解決的問題。

# [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# 複習及自學

如想進一步了解如何在雲端使用機器學習演算法，請按照這個 [學習路徑](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

參加一個 [學習路徑](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) 了解機器學習基礎。

---
# 作業

[開始使用](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->