# 自然語言處理簡介

本課會介紹 <em>自然語言處理</em>, （這是 *計算語言學的一個子領域）*.

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## 簡介

自然語言處理（NLP）是機器學習應用最廣為人知的領域之一，亦已用於正式推出的軟件產品中。

✅ 想想你每天使用的軟件，當中可能有哪些已嵌入自然語言處理技術？你常用的文書處理程式或手機應用程式又如何？

你將會學到：

- <strong>語言的概念</strong>. 語言如何發展，以及主要的研究範疇有哪些。
- <strong>定義和概念</strong>. 你亦會學習電腦如何處理文字的定義和概念，包括剖析、文法，以及識別名詞和動詞。本課有一些編碼練習，亦會介紹幾個重要概念，讓你在之後的課堂學習編寫相關程式碼。

## 計算語言學

計算語言學是一個經歷數十年研究和發展的領域，探討電腦如何處理語言，甚至理解、翻譯和使用語言。自然語言處理 (NLP) 是相關領域，專門研究電腦如何處理「自然」語言，亦即人類語言。

### 例子——手機語音聽寫

如果你曾經用語音輸入代替打字，或向虛擬助理提問，你的語音便會轉換成文字，然後經過處理或 <em>剖析</em> 你所說的語言。偵測到的關鍵字之後會轉換成手機或助理能夠理解並採取行動的格式。

![理解能力](../../../../translated_images/zh-HK/comprehension.619708fc5959b0f6.webp)
> 真正理解語言並不容易! 圖片由 [Jen Looper 提供](https://twitter.com/jenlooper)

### 這項技術如何實現？

這是因為有人編寫了電腦程式來做到這一點。幾十年前，一些科幻作家預測人們將會主要透過說話與電腦溝通，而電腦總能準確理解他們的意思。可惜，這個問題比許多人想像中困難得多。雖然現今我們對這個問題的理解已大有進步，但要實現「完美」的自然語言處理，尤其是理解句子的意思，仍然面對重大挑戰。理解幽默或偵測句子中的反諷等情緒，尤其困難。

此時，你可能會想起在學校上課時，老師講解句子中的各種文法成分。在一些國家，學生會把文法和語言學當作獨立科目學習；但在許多地方，這些內容會納入語言學習之中：例如在小學學習母語時 (學習讀寫) 而在中學或高中階段，或許還會學習第二語言。如果你不太懂得分辨名詞和動詞，或副詞和形容詞，也不用擔心!

如果你難以分辨 <em>一般現在式</em> 和 <em>現在進行式</em>, ，你並不孤單。很多人，包括以該語言為母語的人，都覺得這很難。好消息是，電腦很擅長套用形式規則，而你將會學習編寫程式碼，讓電腦能夠像人一樣 <em>剖析</em> 句子。你稍後會探討更大的挑戰：理解句子的 <em>意思</em>, 和 <em>情感傾向</em>, 。

## 先備知識

本課的主要先備要求，是能夠閱讀並理解本課所使用的語言。你不需要解數學題或方程式。原作者以英文撰寫本課，但本課亦已翻譯成其他語言，所以你可能正在閱讀譯本。課程中有一些例子會使用多種不同語言 (來比較不同語言的文法規則)。這些例子 <em>不會</em> 翻譯，但說明文字會翻譯，因此意思應該清楚。

編碼練習會使用 Python，例子採用 Python 3.8。

在本節中，你需要並會使用：

- **Python 3 基礎知識**.  具備 Python 3 程式語言的基本知識。本課會用到輸入、迴圈、讀取檔案和陣列。
- **Visual Studio Code + 擴充功能**. 我們會使用 Visual Studio Code 及其 Python 擴充功能。你亦可以使用自己選擇的 Python IDE。
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) 是 Python 的簡化文字處理程式庫。請按照 TextBlob 網站上的指示，在你的系統上安裝 (亦要安裝語料庫，如下所示):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 提示：你可以直接在 VS Code 環境中執行 Python。請參閱 [文件](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) 以了解更多資訊。

## 與機器對話

嘗試讓電腦理解人類語言的歷史可追溯至數十年前，而最早研究自然語言處理的科學家之一是 *Alan Turing*.

### 「圖靈測試」

圖靈研究 <em>人工智能</em> 時，他在 1950 年代思考可否讓人類與電腦進行對話測試，並透過 (打字通訊) 交流，而對話中的人類無法確定自己是在與另一個人還是電腦交談。

如果經過一段時間的對話後，人類仍無法判斷答案是否來自電腦，那麼電腦是否可以說是在 <em>思考</em>?

### 靈感來源——「模仿遊戲」

這個想法源自一種派對遊戲，名為 <em>模仿遊戲</em> 。遊戲中，提問者獨自留在一個房間，任務是判斷另外兩個人當中，哪一個人 (在另一個房間) 是男性，哪一個是女性。提問者可以傳送紙條，並要想出一些問題，從對方的書面答案中辨別神秘人物的性別。當然，另一個房間的玩家會試圖誤導或混淆提問者，透過回答問題來欺騙對方，同時又要裝作誠實作答。

### 開發 Eliza

在 1960 年代，MIT 一位名叫 *Joseph Weizenbaum* 開發了 [*Eliza*](https://wikipedia.org/wiki/ELIZA)這個會向人類提問，並營造出理解對方答案這種假象的電腦「治療師」。然而，Eliza 雖然能剖析句子、識別某些文法結構和關鍵字，從而給出合理的答案，但不能說它真正 <em>理解</em> 句子。如果 Eliza 收到一個符合以下格式的句子 "<strong>我</strong> <u>很傷心</u>」，它可能會重新排列並替換句子中的字詞，組成「你傷心多久了？」，當中 <strong>你一直</strong> <u>很傷心</u>". 

這讓人覺得 Eliza 理解了這句話，並提出了後續問題；但實際上，它只是在改變時態並加入一些字詞。如果 Eliza 無法識別可用來回應的關鍵字，就會隨機給出一個可能適用於許多不同陳述的答案。例如，使用者很容易就能騙倒 Eliza：如果使用者輸入 "<strong>你是</strong> 一輛 <u>單車</u>」，它可能會回答「我當了多久 <strong>一輛</strong> 單車 <u>？」，而不是給出較有理據的回應。</u>？」，而不是給出較有理據的回應。

[![與 Eliza 對話](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 按一下上方圖片，觀看介紹原版 ELIZA 程式的影片

> 註：如果你有 ACM 帳戶，可以閱讀原本對 [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) 於 1966 年發表的介紹。你亦可以閱讀 [維基百科](https://wikipedia.org/wiki/ELIZA)

## 練習——編寫基本對話機械人

對話機械人（例如 Eliza）是一種會引導使用者輸入內容，並看似能理解及智能地回應的程式。有別於 Eliza，我們的機械人不會設有多項規則，來營造出能智能對話的假象。相反，它只有一種能力：以隨機回應延續對話，而這些回應幾乎適用於任何簡單對話。

### 計劃

建立對話機械人時要採取的步驟：

1. 列印指示，告訴使用者如何與機械人互動
2. 開始迴圈
   1. 接收使用者輸入
   2. 如果使用者要求離開，就結束迴圈
   3. 處理使用者輸入並決定回應內容 (在這個例子中，回應會從一系列通用回應中隨機選出)
   4. 列印回應
3. 返回步驟 2，繼續迴圈

### 建立機械人

現在就來建立機械人吧。我們會先定義一些語句。

1. 使用以下隨機回應，以 Python 親自建立這個機械人：

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    以下是一些範例輸出，可供參考 (使用者輸入會顯示在以 `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    其中一個可行的解答是 [這裏](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀挑戰

從上方的「停下來思考」項目中選一項，嘗試用程式碼實作，或在紙上使用偽代碼寫出解決方案。

在下一課中，你會學習其他幾種自然語言剖析和機器學習方法。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## 複習及自學

你可以把以下參考資料作為延伸閱讀。

### 參考資料

1. Schubert, Lenhart，〈計算語言學〉， *《史丹福哲學百科全書》* (2020 年春季版)，Edward N. Zalta (編者)，網址 = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. 普林斯頓大學〈關於 WordNet〉 [WordNet](https://wordnet.princeton.edu/)。普林斯頓大學，2010 年。 

## 功課 

[搜尋一個機械人](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->