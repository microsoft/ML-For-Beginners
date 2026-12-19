# 自然語言處理簡介

本課程將簡要介紹 <em>自然語言處理</em>, 這個 <em>計算語言學</em>.

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## 簡介

NLP（自然語言處理）是機器學習最知名的應用領域之一，已應用於正式推出的軟體中。

✅ 想想看，你每天使用的軟體中，哪些可能內建了 NLP？你使用的文書處理程式或行動應用程式呢？

你將學習：

- <strong>語言的概念</strong>. 語言如何發展，以及主要的研究領域有哪些。
- <strong>定義與概念</strong>. 你也會學到電腦如何處理文字的相關定義與概念，包括剖析、文法，以及辨識名詞和動詞。本課程中有一些程式設計任務，也會介紹幾個重要概念，讓你在後續課程中學習如何撰寫程式來實作。

## 計算語言學

計算語言學是經過數十年研究與發展的一個領域，探討電腦如何處理語言，甚至理解、翻譯及使用語言進行溝通。自然語言處理 (NLP) 則是相關領域，專注於電腦如何處理「自然」語言，也就是人類語言。

### 範例：手機聽寫

如果你曾經對著手機口述，而不是打字，或是向虛擬助理提問，你的語音會先轉換成文字，再經過處理或 <em>剖析</em> 你所說的語言。接著，系統會將辨識出的關鍵字轉換成手機或助理能理解並據以執行的格式。

![理解](../../../../translated_images/zh-TW/comprehension.619708fc5959b0f6.webp)
> 真正的語言理解並不容易! 圖片作者： [Jen Looper](https://twitter.com/jenlooper)

### 這項技術是如何實現的？

這是因為有人撰寫了電腦程式來完成這件事。幾十年前，有些科幻作家預言，人們將主要透過說話與電腦互動，而電腦總能完全理解人們的意思。可惜，這個問題比許多人想像的困難得多。如今我們對它的理解已大幅進步，但要實現「完美」的自然語言處理，在理解句子含義方面仍有許多挑戰。尤其是理解幽默，或辨識句子中諷刺等情緒時，問題特別棘手。

此時，你可能會想起在學校上課時，老師曾講解句子中的各種文法成分。有些國家的學生會把文法和語言學當作一門專門科目來學習；但在許多國家，這些內容會納入語言學習的一部分：無論是小學時學習母語， (學習閱讀和寫作) 或是在中學或高中學習第二語言。即使你不擅長區分名詞和動詞，或副詞和形容詞，也不用擔心!

如果你難以分辨 <em>簡單現在式</em> 和 <em>現在進行式</em>, ，你並不孤單。對許多人來說，即使是母語人士，這也是一件不容易的事。好消息是，電腦很擅長套用形式化規則，而你將學會撰寫程式碼，讓電腦能像人類一樣 <em>剖析</em> 句子。之後你將探討更大的挑戰：理解句子的 <em>含義</em>, 和 <em>情感傾向</em>, 。

## 先備知識

本課程的主要先備條件是能閱讀並理解課程所使用的語言。本課程沒有需要解答的數學題或方程式。雖然原作者以英文撰寫本課程，但也有其他語言的譯本，因此你讀到的可能是譯文。有些範例會使用多種不同語言， (以比較不同語言的文法規則)。這些範例 <em>不會</em> 翻譯，但說明文字會翻譯，因此應該不難理解其含義。

程式設計任務會使用 Python，範例使用的是 Python 3.8。

本單元中你需要並會使用：

- **Python 3 基礎知識**.  Python 3 程式語言基礎知識；本課程會使用輸入、迴圈、讀取檔案和陣列。
- **Visual Studio Code + 擴充功能**. 我們會使用 Visual Studio Code 和其 Python 擴充功能。你也可以使用自己選擇的 Python IDE。
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) 是 Python 的簡易文字處理程式庫。請依照 TextBlob 網站上的指示，在你的系統上安裝 (並依照下方說明安裝語料庫):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 提示：你可以直接在 VS Code 環境中執行 Python。詳情請參閱 [文件](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) 。

## 與機器對話

讓電腦理解人類語言的嘗試已有數十年歷史，而最早思考自然語言處理的科學家之一是 *Alan Turing*.

### 「圖靈測試」

Turing 在研究 <em>人工智慧</em> 時（1950 年代），曾思考是否能讓人類與電腦進行對話測試，並透過 (打字通信) 互動，而參與對話的人類不知道自己是在和另一個人，還是和電腦交談。

如果經過一段時間的對話後，人類仍無法判斷回答者是否為電腦，那麼我們能否說這台電腦正在 <em>思考</em>?

### 靈感來源：「模仿遊戲」

這個想法源自一種派對遊戲，名為 <em>模仿遊戲</em> 。遊戲中，提問者獨自待在一個房間，任務是判斷另外兩個人當中， (誰在另一個房間) 分別是男性或女性。提問者可以傳送紙條，並設法想出問題，讓書面回答揭露其中一位神祕人物的性別。當然，另一個房間裡的玩家會試圖透過誤導或混淆提問者的回答來騙過提問者，同時又要讓回答看起來誠實。

### Eliza 的發展

1960 年代，MIT 的一位科學家 *Joseph Weizenbaum* 開發了 [*Eliza*](https://wikipedia.org/wiki/ELIZA)，這是一個電腦「治療師」，會向人類提問，並讓人感覺它理解對方的回答。然而，雖然 Eliza 能剖析句子、辨識某些文法結構和關鍵字，並給出合理的回答，但不能說它真的 <em>理解</em> 句子。如果輸入符合以下格式的句子： "<strong>我很</strong> <u>難過</u>」，它可能會重新排列並替換句子中的詞語，形成「你難過多久了」這樣的回答。 <strong>你一直</strong> <u>難過</u>". 

這讓人覺得 Eliza 理解了這段話，並提出了後續問題，但實際上，它只是改變時態並加上幾個詞。如果 Eliza 無法辨識自己能回應的關鍵字，就會改以隨機回答，而這些回答可能適用於許多不同的陳述。例如，使用者若輸入 "<strong>你是</strong> 一輛 <u>腳踏車</u>」，它可能會回答「我當了多久的 <strong>我一直是</strong> 一輛 <u>腳踏車</u>？」而不是給出更有道理的回應。

[![與 Eliza 對話](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 點選上方圖片，觀看介紹原始 ELIZA 程式的影片

> 注意：如果你有 ACM 帳戶，可以閱讀 [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) 於 1966 年發表的原始說明。或者，也可以閱讀維基百科上的 [維基百科](https://wikipedia.org/wiki/ELIZA)

## 練習：撰寫基本的對話機器人

像 Eliza 這樣的對話機器人，會讓使用者輸入內容，並看似能理解使用者並做出聰明的回應。與 Eliza 不同的是，我們的機器人不會使用多條規則，讓對話看起來很聰明。相反地，它只有一種能力：用可能適用於幾乎任何簡單對話的隨機回應，讓對話繼續下去。

### 計畫

建立對話機器人的步驟：

1. 顯示說明，告訴使用者如何與機器人互動
2. 開始迴圈
   1. 接收使用者輸入
   2. 如果使用者要求離開，就結束迴圈
   3. 處理使用者輸入並決定回應內容 (在這個例子中，回應是從一系列通用回應中隨機選出)
   4. 顯示回應
3. 回到步驟 2 繼續執行

### 建立機器人

接下來，讓我們建立機器人。我們先定義一些句子。

1. 請使用以下隨機回應，親自在 Python 中建立這個機器人：

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    以下是一些範例輸出，可供你參考 (使用者輸入位於以 `>`):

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

    其中一種可能的解法是 [此處](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀挑戰

從上方任選一個「停下來思考」項目，試著用程式碼實作，或是在紙上使用虛擬碼寫出解法。

在下一課中，你將學習其他幾種自然語言剖析和機器學習的方法。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## 複習與自學

請參考以下資料，進一步閱讀。

### 參考資料

1. Schubert, Lenhart，〈計算語言學〉， *《史丹佛哲學百科全書》* (2020 年春季版)，Edward N. Zalta (編)，網址： <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. 普林斯頓大學〈關於 WordNet〉。 [WordNet](https://wordnet.princeton.edu/)。普林斯頓大學，2010 年。 

## 作業 

[搜尋聊天機器人](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->