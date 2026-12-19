# 機器學習導論

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![初學者的機器學習－機器學習入門](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 點擊上方圖片，觀看逐步講解本課程的短片。

歡迎參加這門為初學者開設的傳統機器學習課程! 無論你是完全的新手，還是想複習某個領域的資深 ML 實務工作者，我們都很高興你加入! 我們希望為你的 ML 學習打造一個友善的起點，也很樂意評估、回覆並採納你的 [意見回饋](https://github.com/microsoft/ML-For-Beginners/discussions).

[![機器學習導論](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 點擊上方圖片觀看影片：MIT 的 John Guttag 介紹機器學習

---
## 開始學習機器學習

開始學習這份課程教材之前，你需要先設定好電腦，讓它可以在本機執行筆記本。

- <strong>透過這些影片設定你的電腦</strong>. 使用以下連結了解 [如何安裝 Python](https://youtu.be/CXZYvNRIAKM) 在你的系統上，並 [設定文字編輯器](https://youtu.be/EU8eayHWoZg) 以便進行開發。
- **學習 Python**. 另外也建議先具備 [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott)的基本概念。Python 是資料科學家常用的程式語言，本課程也會使用。
- **學習 Node.js 和 JavaScript**. 本課程有幾次會使用 JavaScript 建置網頁應用程式，因此你需要安裝 [node](https://nodejs.org) 和 [npm](https://www.npmjs.com/) ，並備妥 [Visual Studio Code](https://code.visualstudio.com/) 以便進行 Python 和 JavaScript 開發。
- **建立 GitHub 帳戶**. 既然你是從這裡找到我們的 [GitHub](https://github.com)，你可能已經有帳戶；如果沒有，請建立一個帳戶，然後複製這份課程教材到自己的帳戶中使用。 (也歡迎給我們一顆星星 😊)
- **探索 Scikit-learn**. 熟悉 [Scikit-learn](https://scikit-learn.org/stable/user_guide.html)這套我們在課程中會提到的 ML 程式庫。

---
## 什麼是機器學習？

「機器學習」是當今最熱門、最常使用的詞彙之一。如果你對科技有一定程度的熟悉，無論從事哪個領域，很有可能至少聽過這個詞一次。然而，對大多數人來說，機器學習的運作方式仍然是個謎。對機器學習初學者而言，這個主題有時會讓人感到不知所措。因此，了解機器學習究竟是什麼，並透過實際範例循序漸進地學習，非常重要。

---
## 熱門趨勢曲線

![機器學習熱門趨勢曲線](../../../../translated_images/zh-TW/hype.07183d711a17aafe.webp)

> Google Trends 顯示「機器學習」一詞近期的「熱門趨勢曲線」

---
## 神祕的宇宙

我們生活在一個充滿迷人謎團的宇宙中。史蒂芬・霍金、阿爾伯特・愛因斯坦等偉大的科學家，都奉獻一生尋找有意義的資訊，揭開周遭世界的奧祕。學習是人類的天性：人類幼兒在成長為成人的過程中，年復一年地學習新事物，並逐漸揭開自身世界的結構。

---
## 孩子的大腦

孩子的大腦和感官會感知周遭環境中的事物，並逐漸學會生活中隱藏的模式，進而形成邏輯規則來辨識已學會的模式。人類大腦的學習過程，使人成為世上最複雜的生物。透過不斷發現隱藏模式並在此基礎上創新，我們能在一生中持續讓自己變得更好。這種學習能力和演化能力，與一個稱為 [大腦可塑性](https://www.simplypsychology.org/brain-plasticity.html)的概念有關。表面上看來，我們可以在人類大腦的學習過程與機器學習概念之間，找到一些激勵人心的相似之處。

---
## 人類大腦

人類 [大腦](https://www.livescience.com/29365-human-brain.html) 會感知真實世界中的事物、處理感知到的資訊、做出理性決策，並根據情況採取特定行動。這就是我們所說的智慧行為。當我們將這種智慧行為過程模擬並程式化到機器中，就稱為人工智慧 (AI).

---
## 一些術語

雖然這些術語容易混淆，但機器學習 (ML) 是人工智慧的重要子領域。 **ML 著重運用專門的演算法，從感知到的資料中找出有意義的資訊和隱藏模式，以佐證理性決策過程**.

---
## AI、ML、深度學習

![AI、ML、深度學習、資料科學](../../../../translated_images/zh-TW/ai-ml-ds.537ea441b124ebf6.webp)

> 圖表呈現 AI、ML、深度學習與資料科學之間的關係。資訊圖由 [Jen Looper](https://twitter.com/jenlooper) 參考改編自 [這張圖](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## 涵蓋的概念

在這份課程教材中，我們只會介紹初學者必須了解的機器學習核心概念。我們主要會使用 Scikit-learn 來介紹所謂的「傳統機器學習」；這是一個優秀的程式庫，許多學生都用它來學習基礎知識。若要理解更廣泛的人工智慧或深度學習概念，紮實掌握機器學習的基礎知識不可或缺，因此我們希望在此提供這些內容。

---
## 在本課程中，你將學到：

- 機器學習的核心概念
- ML 的歷史
- ML 與公平性
- ML 迴歸技術
- ML 分類技術
- ML 分群技術
- ML 自然語言處理技術
- ML 時間序列預測技術
- 強化學習
- ML 在真實世界中的應用

---
## 不會涵蓋的內容

- 深度學習
- 神經網路
- AI

為了提供更好的學習體驗，我們會避開神經網路、「深度學習」（使用神經網路建立多層模型）以及 AI 的複雜內容；這些主題會在另一份課程教材中討論。我們也將在未來推出資料科學課程，專門探討這個更大領域中的相關面向。

---
## 為什麼要學習機器學習？

從系統的角度來看，機器學習是指建立自動化系統，讓系統能從資料中學習隱藏模式，協助做出智慧決策。

這個想法多少受到人類大腦學習方式的啟發：大腦會根據從外部世界感知到的資料學習某些事物。

✅ 花點時間想想，企業為什麼會想採用機器學習策略，而不是建立一套將規則寫死的引擎。

---
## 資料品質為何重要

高品質資料能提升模型效能。品質不佳或含有雜訊的資料可能導致預測不準，即使使用先進的機器學習演算法也一樣。

---
## 機器學習的應用

機器學習如今幾乎無所不在，就像流動於社會中的資料一樣普遍；這些資料由智慧型手機、連網裝置及其他系統所產生。研究人員看好最先進機器學習演算法的巨大潛力，持續探索其解決多面向、跨領域真實問題的能力，並已取得許多正面成果。

---
## ML 的應用範例

<strong>機器學習可以應用在許多方面</strong>:

- 根據病患的病史或檢查報告，預測罹患疾病的可能性。
- 利用天氣資料預測天氣事件。
- 了解文字所表達的情緒。
- 偵測假新聞，阻止宣傳內容擴散。

金融、經濟、地球科學、太空探索、生物醫學工程、認知科學，甚至人文領域，都已採用機器學習來解決各自領域中艱鉅且資料處理量大的問題。

---
## 結論

機器學習會從真實世界或生成的資料中找出有意義的洞見，將模式探索的過程自動化。事實證明，它在商業、醫療和金融等領域的應用極具價值。

由於機器學習已廣泛普及，在不久的將來，無論身處哪個領域，了解機器學習的基礎知識都將成為必備能力。

---
# 🚀 挑戰

在紙上或使用線上應用程式（例如 [Excalidraw](https://excalidraw.com/)）繪製草圖，說明你對 AI、ML、深度學習和資料科學之間差異的理解。加入一些想法，指出這些技術各自適合解決哪些問題。

# [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# 複習與自學

若想進一步了解如何在雲端使用 ML 演算法，請按照這個 [學習路徑](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

參加一個 [學習路徑](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) ，了解 ML 基礎知識。

---
# 作業

[開始使用](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->