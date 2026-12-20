# 常見的自然語言處理任務與技術

對大多數 <em>自然語言處理</em> 任務而言，必須將要處理的文字拆解、檢視，並儲存結果，或將結果與規則和資料集交叉比對。這些任務讓程式設計師能夠推導出 _意義_ 或 _意圖_ 或僅僅是 _頻率_ （也就是文字中詞語出現的頻率）。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/33)

讓我們來看看處理文字時常用的技術。結合機器學習，這些技術能協助你有效率地分析大量文字。不過，在將機器學習應用於這些任務之前，先來了解 NLP 專家會遇到的問題。

## NLP 常見任務

分析文字的方式有很多種。你可以執行各種任務，並透過這些任務了解文字、得出結論。通常你會依序執行這些任務。

### 斷詞

大多數 NLP 演算法可能首先要做的，就是將文字拆分成詞元或單字。這聽起來很簡單，但要考量標點符號，以及不同語言的詞語和句子分隔符號，事情就可能變得棘手。你可能需要使用各種方法來判定分界。

![斷詞](../../../../translated_images/zh-TW/tokenization.1641a160c66cd2d9.webp)
> 將《 <strong>傲慢與偏見</strong>. 句子斷詞。資訊圖表由 [Jen Looper 製作](https://twitter.com/jenlooper)

### 詞嵌入

[詞嵌入](https://wikipedia.org/wiki/Word_embedding) 是一種將文字資料轉換成數值的方式。詞嵌入會以特定方式呈現，讓意思相近或經常一起使用的詞語彼此聚集。

![詞嵌入](../../../../translated_images/zh-TW/embedding.2cf8953c4b3101d1.webp)
> 「我最敬重你的神經，它們是我的老朋友。」——《 <strong>傲慢與偏見</strong>. 》句子的詞嵌入。資訊圖表由 [Jen Looper 製作](https://twitter.com/jenlooper)

✅ 試試 [這個有趣的工具](https://projector.tensorflow.org/) 來體驗詞嵌入。點選某個詞，就會顯示相似詞群：「toy」會和「disney」、「lego」、「playstation」及「console」聚集在一起。

### 句法剖析與詞性標註

每個完成斷詞的詞語都可以標註詞性，例如名詞、動詞或形容詞。句子 `the quick red fox jumped over the lazy brown dog` 可能會被標註詞性為 fox = 名詞、jumped = 動詞。

![句法剖析](../../../../translated_images/zh-TW/parse.d0c5bbe1106eae8f.webp)

> 剖析《 <strong>傲慢與偏見</strong>. 中的句子。資訊圖表由 [Jen Looper 製作](https://twitter.com/jenlooper)

句法剖析是辨識句子中詞語彼此之間關係的過程——例如 `the quick red fox jumped` 就是一個形容詞－名詞－動詞序列，與 `lazy brown dog` 序列不同。  

### 詞語與片語頻率

分析大量文字時，一種實用的方法是建立字典，列出所有感興趣的詞語或片語，以及它們出現的頻率。片語 `the quick red fox jumped over the lazy brown dog` 在「the」一詞中的頻率為 2。

來看一段範例文字，並計算詞語出現的頻率。Rudyard Kipling 的詩作《The Winners》包含以下詩句：

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

片語頻率可依需求區分大小寫或不區分大小寫，因此片語 `a friend` 的頻率為 2，而 `the` 的頻率為 6，且 `travels` 為 2。

### N 元組

文字可以拆分成由固定數量詞語組成的序列，單一詞語稱為 (一元組)，兩個詞語稱為 (二元組)，三個詞語稱為 (三元組) ，或由任意數量詞語組成的 (N 元組).

例如 `the quick red fox jumped over the lazy brown dog` 使用分數為 2 的 N 元組會產生以下 N 元組：

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

可以把它想像成一個在句子上滑動的方框，這樣可能更容易理解。以下是由 3 個詞語組成的 N 元組；每個句子中的 N 元組以粗體標示：

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![N 元組滑動視窗](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N 元組值為 3。資訊圖表由 [Jen Looper 製作](https://twitter.com/jenlooper)

### 名詞片語擷取

大多數句子中都有一個名詞，作為句子的主詞或受詞。在英文中，名詞前面通常會有「a」、「an」或「the」，因此往往能辨識出來。透過「擷取名詞片語」來辨識句子的主詞或受詞，是 NLP 中嘗試理解句意時常見的任務。

✅ 在句子「I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.」中，你能找出名詞片語嗎？

在句子 `the quick red fox jumped over the lazy brown dog` 中有 2 個名詞片語： **quick red fox** 和 **lazy brown dog**.

### 情緒分析

可以分析句子或文字的情緒，也就是判斷它有多麼 <em>正面</em> 或 <em>負面</em> 。情緒以 <em>極性</em> 和 *客觀性/主觀性*. 來衡量。極性的範圍是 -1.0 到 1.0 (從負面到正面) 而 0.0 到 1.0 則表示 (從最客觀到最主觀).

✅ 稍後你會學到如何使用機器學習判定情緒的不同方法。其中一種方法是建立由人類專家將詞語和片語分類為正面或負面的清單，並將該模型套用到文字上，計算極性分數。你看得出這種方法在哪些情況下有效、又在哪些情況下效果較差嗎？

NLP 工具會從用來建立它們的文字中學習模式，因此在不同語言、方言和文化情境中，可能會有不同表現。情緒分數可能無法辨識反諷、慣用語、否定詞或前後對話內容。請將分數視為值得進一步探究的線索，而非對某個人的評斷。

### 屈折變化

屈折變化可讓你取得某個詞語的單數或複數形式。

### 詞形還原

一個 <em>詞元</em> 是某組詞語的詞根或基本詞形，例如 *flew*, *flies*, *flying* 都以動詞 *fly*.

為詞元。NLP 研究人員也能使用一些實用的資料庫，尤其是：

### WordNet

[WordNet](https://wordnet.princeton.edu/) 是一個詞語資料庫，包含許多不同語言中每個詞語的同義詞、反義詞及其他資訊。在嘗試建立翻譯工具、拼字檢查工具或任何類型的語言工具時，它非常實用。

## NLP 程式庫

幸好，你不必自行建立所有這些技術，因為有許多優秀的 Python 程式庫可供使用，讓不專精於自然語言處理或機器學習的開發人員也能更輕鬆地運用。後續課程會提供更多範例；在這裡，你會先學到一些實用範例，協助你完成下一個任務。

### 練習——使用 `TextBlob` 程式庫

讓我們使用名為 TextBlob 的程式庫，因為它提供了有助於處理這類任務的 API。TextBlob「站在以下巨人的肩膀上： [NLTK](https://nltk.org) 和 [pattern](https://github.com/clips/pattern)，而且兩者都能與它良好搭配。」它的 API 中內建了相當多的機器學習功能。

> 注意：TextBlob 提供實用的 [快速入門](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) 指南，建議有經驗的 Python 開發人員參閱 

嘗試識別 <em>名詞片語</em>, 時，TextBlob 提供數種擷取器選項來找出名詞片語。 

1. 請看看 `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > 這裡發生了什麼事？ [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) 是「使用以 ConLL-2000 訓練語料庫訓練的組塊剖析，來擷取名詞片語的工具。」ConLL-2000 指的是 2000 年計算自然語言學習會議。每年大會都會舉辦工作坊，探討棘手的 NLP 問題；2000 年的主題是名詞組塊分析。研究人員以《華爾街日報》訓練模型，並「將第 15 至 18 節作為訓練資料， (共 211727 個詞元) 第 20 節作為測試資料， (共 47377 個詞元)」。你可以閱讀 [共享任務論文](https://aclanthology.org/W00-0726/) 以及 [結果](https://ifarm.nl/erikt/research/np-chunking.html).

### 挑戰——使用 NLP 改進你的聊天機器人

在上一課中，你建立了一個非常簡單的問答聊天機器人。現在，你要透過分析使用者輸入的情緒並輸出相應回應，讓 Marvin 更有同理心。你還需要辨識一個 `noun_phrase` 並詢問相關內容。

建立更好的對話式聊天機器人時，請依照以下步驟：

1. 列印操作說明，告訴使用者如何與聊天機器人互動
2. 開始迴圈 
   1. 接受使用者輸入
   2. 如果使用者要求退出，就結束
   3. 處理使用者輸入並判斷適當的情緒回應
   4. 如果情緒中偵測到名詞片語，將它改成複數形式，並請使用者提供更多相關內容
   5. 列印回應
3. 回到步驟 2

以下是使用 TextBlob 判定情緒的程式碼片段。請注意，情緒回應只有四種 <em>級別</em> 你也可以使用更多種 (如果你想的話):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

以下提供一些範例輸出，供你參考 (使用者輸入會出現在以 >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

開頭的行 [這裡](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ 知識測驗

1. 你認為這些表示同理心的回應會「騙過」某人，讓他以為聊天機器人真的理解了他嗎？
2. 辨識名詞片語會讓聊天機器人更「可信」嗎？
3. 為什麼從句子中擷取「名詞片語」會是實用的做法？

---

在前一個知識測驗中實作聊天機器人，並找朋友測試。它能騙過他們嗎？你能讓聊天機器人更「可信」嗎？

## 🚀 挑戰

從前一個知識測驗中的任務挑選一項並試著實作。找朋友測試聊天機器人。它能騙過他們嗎？你能讓聊天機器人更「可信」嗎？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## 複習與自學

接下來幾課，你會進一步了解情緒分析。請閱讀以下文章，研究這項有趣的技術： [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## 作業 

[讓聊天機器人回話](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->