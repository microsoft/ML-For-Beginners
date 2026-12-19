# 自然語言處理簡介

本課程簡介 <em>自然語言處理</em>, 計算語言學的一個子領域 <em>計算語言學</em>.

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## 簡介

自然語言處理（NLP）是機器學習其中一個最廣為人知的應用領域，並已應用於正式推出的軟件中。

✅ 你能想到一些自己每天使用、可能內置了自然語言處理功能的軟件嗎？例如文字處理程式，或你經常使用的手機應用程式？

你將會學到：

- <strong>語言的概念</strong>. 語言如何發展，以及主要的研究領域有哪些。
- <strong>定義與概念</strong>. 你亦會學習有關電腦如何處理文字的定義與概念，包括剖析、文法，以及識別名詞和動詞。本課程有一些編碼任務，亦會介紹幾個重要概念，你將於之後的課程中學習如何編寫程式實現這些概念。

## 計算語言學

計算語言學是一個經過數十年研究和發展的領域，研究電腦如何處理語言，甚至如何理解、翻譯及使用語言進行溝通。自然語言處理 (NLP) 是相關的領域，專注於電腦如何處理「自然」語言，亦即人類語言。

### 例子－手機聽寫

如果你曾經對着手機說話，而不是打字，或曾向虛擬助手提問，你說的話便會轉換成文字形式，然後經過處理或 <em>剖析</em> 你所說的語言。接着，系統會處理偵測到的關鍵詞，並將其轉換成手機或助手可以理解和執行的格式。

![理解](../../../../translated_images/zh-MO/comprehension.619708fc5959b0f6.webp)
> 真正理解語言並不容易! 圖片由 [Jen Looper 提供](https://twitter.com/jenlooper)

### 這項技術如何實現？

這之所以可行，是因為有人編寫了電腦程式來完成這件事。幾十年前，一些科幻作家預測，人們大多會透過說話與電腦溝通，而電腦總能準確理解他們的意思。可惜，事實證明這比許多人想像的更難。雖然如今我們對這個問題的理解已大大加深，但要實現「完美」的自然語言處理，仍然面對重大挑戰，尤其是理解句子的意思。要理解幽默，或偵測句子中諷刺等情緒，更是特別困難。

此時，你或許會想起在學校上課時，老師教過句子中的文法成分。在一些國家，學生會把文法和語言學作為專門科目學習；但在許多國家，這些內容會納入語言學習之中：在小學學習母語時，會學習 (閱讀和寫作) ；在中學或高中階段，或許還會學習第二語言。如果你不太懂得區分名詞和動詞，或副詞和形容詞，毋須擔心!

如果你難以分辨 <em>一般現在式</em> 和 <em>現在進行式</em>, ，你並不孤單。對許多人來說，即使是以該語言為母語的人，這也是一件頗具挑戰的事。好消息是，電腦非常擅長套用正式規則，而你將會學習編寫程式，讓電腦能像人類一樣 <em>剖析</em> 句子。你稍後會探討更大的挑戰：理解句子的 <em>意思</em>, 和 <em>情感傾向</em>, 。

## 先備知識

本課程的主要先備條件，是能夠閱讀和理解本課程所使用的語言。你不需要解答數學問題或方程式。雖然原作者以英文編寫本課程，但本課程亦已翻譯成其他語言，因此你閱讀的可能是譯本。課程中會以多種不同語言作例子 (，比較不同語言的文法規則)。這些例子 <em>不會</em> 翻譯，但說明文字會翻譯，因此應該不難理解其意思。

編碼任務會使用 Python，例子則使用 Python 3.8。

在本部分，你會需要並使用：

- **Python 3 基礎知識**.  Python 3 程式語言基礎知識；本課程會使用輸入、迴圈、讀取檔案及陣列。
- **Visual Studio Code + 擴充功能**. 我們會使用 Visual Studio Code 及其 Python 擴充功能。你亦可以使用自己選擇的 Python IDE。
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) 是 Python 的簡化文字處理程式庫。請按照 TextBlob 網站上的指示，在你的系統上安裝 (並安裝語料庫，如下所示):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 提示：你可以直接在 VS Code 環境中執行 Python。詳情請參閱 [文件](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) 。

## 與機器對話

讓電腦理解人類語言的嘗試已有數十年歷史，而最早考慮自然語言處理的科學家之一是 *Alan Turing*.

### 「圖靈測試」

Turing 在研究 <em>人工智能</em> 時（1950 年代），曾思考能否讓人類與電腦進行對話測試 (，並以打字方式往來交流) ，而對話中的人類無法確定自己是在與另一個人類，還是與電腦交談。

如果經過一段時間的對話後，人類仍無法判斷對方的回答是否來自電腦，那麼我們能否說這部電腦正在 <em>思考</em>?

### 靈感來源——「模仿遊戲」

這個想法源自一種派對遊戲，名為 <em>模仿遊戲</em> 。在遊戲中，盤問者獨自待在一個房間，任務是判斷另外兩個人之中，哪一個是男性、哪一個是女性；這兩人分別在 (另一個房間) 。盤問者可以傳送字條，並須設法提出問題，讓書面答案顯示神秘人物的性別。當然，另一個房間裡的玩家會試圖透過回答來誤導或迷惑盤問者，同時裝作誠實作答。

### 開發 Eliza

在 1960 年代，一位名叫 *Joseph Weizenbaum* 的 MIT 科學家開發了 [*Eliza*](https://wikipedia.org/wiki/ELIZA)，這是一個電腦「治療師」，會向人類提問，營造出理解對方回答的感覺。然而，雖然 Eliza 能夠剖析句子，識別某些文法結構和關鍵詞，並給出看似合理的回答，但不能說它真正 <em>理解</em> 句子的意思。如果 Eliza 收到一個符合以下格式的句子： "<strong>我</strong> <u>很傷心</u>」，它可能會重新排列並替換句子中的詞語，組成回應：「你 <strong>已經</strong> <u>傷心多久了」。</u>". 

這令人覺得 Eliza 理解了這句話，並提出後續問題，但實際上，它只是在改變時態並加入一些詞語。如果 Eliza 無法識別自己已有對應回答的關鍵詞，就會改為隨機給出一個適用於許多不同陳述的回答。例如，使用者若輸入 "<strong>你是</strong> 一輛 <u>單車</u>」，它可能會回答：「我 <strong>是</strong> 一輛 <u>單車</u>多久了？」，而不是給出更有理據的回答。

[![與 Eliza 聊天](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 點擊上方圖片觀看介紹原版 ELIZA 程式的影片

> 注意：如果你有 ACM 帳戶，可以閱讀 [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) 於 1966 年發表的原始介紹。你亦可以在 [維基百科](https://wikipedia.org/wiki/ELIZA)

## 練習——編寫基本對話機械人

對話機械人（例如 Eliza）是一種會引導使用者輸入，並看似能夠理解及智能地回應的程式。與 Eliza 不同，我們的機械人不會有多套規則來營造智能對話的假象。相反，它只有一項能力：透過隨機給出一些可能適用於幾乎任何簡單對話的回應，讓對話繼續下去。

### 計劃

建立對話機械人時的步驟：

1. 顯示指示，告知使用者如何與機械人互動
2. 開始迴圈
   1. 接收使用者輸入
   2. 如果使用者要求退出，便退出
   3. 處理使用者輸入並決定回應 (在這個例子中，回應會從一系列通用回應中隨機選取)
   4. 顯示回應
3. 返回步驟 2

### 建立機械人

接下來讓我們建立這個機械人。我們會先定義一些短語。

1. 使用以下隨機回應，親自以 Python 建立這個機械人：

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    以下是一些範例輸出，可供參考 (使用者輸入位於以 `>`):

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

    這項任務的一個可行解答是 [此處](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀挑戰

從上方其中一項「停下來想一想」中選擇一項，然後嘗試以程式實現，或在紙上用偽程式碼寫出解決方案。

下一課中，你將會學習幾種其他的自然語言剖析和機器學習方法。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## 複習與自學

請參閱以下參考資料，作進一步閱讀。

### 參考資料

1. Schubert, Lenhart，《計算語言學》， *《斯坦福哲學百科全書》* (2020 年春季版)，Edward N. Zalta (編)，網址 = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. 普林斯頓大學「關於 WordNet。」 [WordNet](https://wordnet.princeton.edu/)。普林斯頓大學。2010 年。 

## 作業 

[搜尋一個機械人](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->