# 常見的自然語言處理任務與技術

對大部分 <em>自然語言處理</em> 任務而言，必須將要處理的文字拆解、檢視，並儲存結果或與規則和資料集交叉參照。這些任務讓程式設計者能夠推斷文字中詞語和字詞的 _含義_ 或 _意圖_ 或僅僅是 _頻率_ 。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/33)

讓我們看看處理文字時常用的技術。結合機器學習後，這些技術有助你有效率地分析大量文字。不過，在將機器學習應用於這些任務之前，先來了解自然語言處理專家會遇到的問題。

## 自然語言處理的常見任務

分析文字有不同的方法。你可以執行各種任務，並藉此掌握文字內容及得出結論。通常你會按一定次序執行這些任務。

### 分詞

大多數自然語言處理演算法首先要做的，很可能是把文字拆分成詞元或字詞。這聽起來很簡單，但要兼顧標點符號，以及不同語言的字詞和句子分隔符號，處理起來可能相當棘手。你可能需要使用不同方法來判定分界。

![分詞](../../../../translated_images/zh-MO/tokenization.1641a160c66cd2d9.webp)
> 將《 <strong>傲慢與偏見</strong>. 》中的句子分詞。資訊圖由 [Jen Looper 製作](https://twitter.com/jenlooper)

### 詞嵌入

[詞嵌入](https://wikipedia.org/wiki/Word_embedding) 是一種將文字資料轉換成數值的方法。詞嵌入會以一種方式呈現，使含義相近或經常一起使用的字詞聚集在一起。

![詞嵌入](../../../../translated_images/zh-MO/embedding.2cf8953c4b3101d1.webp)
> 「我最敬重你的神經，它們是我的老朋友。」——《 <strong>傲慢與偏見</strong>. 》中一句話的詞嵌入。資訊圖由 [Jen Looper 製作](https://twitter.com/jenlooper)

✅ 試試 [這個有趣的工具](https://projector.tensorflow.org/) 來體驗詞嵌入。按一下其中一個字詞，就會顯示相似字詞的群組：「toy」會與「disney」、「lego」、「playstation」和「console」聚在一起。

### 剖析與詞性標註

每個已分詞的字詞都可以標註詞性，例如名詞、動詞或形容詞。句子 `the quick red fox jumped over the lazy brown dog` 可能會被標註為 POS：fox = 名詞，jumped = 動詞。

![剖析](../../../../translated_images/zh-MO/parse.d0c5bbe1106eae8f.webp)

> 剖析《 <strong>傲慢與偏見</strong>. 》中的句子。資訊圖由 [Jen Looper 製作](https://twitter.com/jenlooper)

剖析是辨認句子中哪些字詞彼此相關，例如 `the quick red fox jumped` is an adjective-noun-verb `lazy brown dog` 序列。  

### 字詞與詞組頻率

分析大量文字時，一個實用的做法是建立一份字典，列出每個感興趣的字詞或詞組，以及它們出現的頻率。詞組 `the quick red fox jumped over the lazy brown dog` 在「the」中出現的字詞頻率為 2。

讓我們看看一段計算字詞頻率的文字範例。Rudyard Kipling 的詩作 The Winners 包含以下詩句：

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

詞組頻率可以按需要區分大小寫或不區分大小寫，因此詞組 `a friend` 出現頻率為 2，而 `the` 出現頻率為 6，並且 `travels` 為 2。

### N 元語法

文字可以拆分成固定長度的字詞序列：一個字詞稱為 (一元語法)，兩個字詞稱為 (二元語法)，三個字詞稱為 (三元語法) ，也可以包含任意數量的字詞，稱為 (N 元語法).

例如， `the quick red fox jumped over the lazy brown dog` 當 N 元語法分數為 2 時，會產生以下 N 元語法：

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

把它想像成一個在句子上滑動的方框，可能會比較容易理解。以下是由 3 個字詞組成的 N 元語法，每個句子中的 N 元語法以粗體顯示：

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![N 元語法滑動視窗](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N 元語法值為 3。資訊圖由 [Jen Looper 製作](https://twitter.com/jenlooper)

### 名詞詞組擷取

大部分句子都有作為主語或賓語的名詞。在英文中，名詞前面通常會有「a」、「an」或「the」，因此往往能辨認出來。在自然語言處理中，嘗試理解句子含義時，透過「擷取名詞詞組」來辨認句子的主語或賓語，是一項常見任務。

✅ 在句子「我無法確定時間、地點、樣貌或言語，是甚麼奠定了基礎。那已是很久以前的事了。我還未察覺自己已經開始時，便已身在其中。」中，你能找出名詞詞組嗎？

在句子 `the quick red fox jumped over the lazy brown dog` 中有兩個名詞詞組： **quick red fox** 以及 **lazy brown dog**.

### 情感分析

可以分析句子或文字的情感，看看它有多 <em>正面</em> 或 <em>負面</em> 。情感以 <em>極性</em> 和 *客觀性/主觀性*. 來衡量。極性的測量範圍為 -1.0 至 1.0， (由負面至正面) ；客觀性和主觀性的測量範圍則為 0.0 至 1.0， (由最客觀至最主觀).

✅ 你稍後會學到，利用機器學習判定情感有不同方法。其中一種做法是建立一份由人類專家分類為正面或負面的字詞和詞組清單，再將這個模型應用於文字，計算極性分數。你能看出這種方法在某些情況下為何有效，而在其他情況下效果較差嗎？

自然語言處理工具會從用來建立它們的文字中學習模式，因此在不同語言、方言和文化背景下，可能會有不同表現。情感分數可能無法辨認諷刺、慣用語、否定語句或前後對話。請把分數視為值得進一步探究的線索，而不是對某個人的評判。

### 詞形變化

詞形變化讓你能取得某個字詞的單數或複數形式。

### 詞形還原

詞條 *是某組字詞的詞根或基本詞形，例如* flew *flies*, *flying*, <em>的詞條都是動詞</em> fly *。*.

自然語言處理研究人員也可以使用一些實用的資料庫，尤其是：

### WordNet

[WordNet](https://wordnet.princeton.edu/) 是一個詞彙資料庫，收錄多種語言中每個字詞的同義詞、反義詞及許多其他資料。無論是建立翻譯、拼字檢查工具，還是任何類型的語言工具，它都非常有用。

## 自然語言處理程式庫

幸好，你不必自行建立所有這些技術，因為有不少優秀的 Python 程式庫可供使用，讓沒有自然語言處理或機器學習專業背景的開發人員也能更輕鬆地運用這些技術。接下來的課堂會提供更多範例；在這裡，你會學到一些實用範例，幫助你完成下一項任務。

### 練習——使用 `TextBlob` 程式庫

我們來使用名為 TextBlob 的程式庫，因為它包含了有助處理這類任務的 API。TextBlob「站在以下項目的巨人肩上： [NLTK](https://nltk.org) 和 [pattern](https://github.com/clips/pattern)，而且兩者都能與它完美配合。」它的 API 內建了大量機器學習功能。

> 注意：TextBlob 提供實用的 [快速入門](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) 指南，建議具備經驗的 Python 開發人員參閱。 

嘗試辨認 <em>名詞詞組</em>, 時，TextBlob 提供多種擷取器選項來尋找名詞詞組。 

1. 看看 `ConllExtractor`.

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

    > 這裡發生甚麼事？ [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) 是「一種使用以 CoNLL-2000 訓練語料庫訓練的組塊剖析來擷取名詞詞組的工具。」CoNLL-2000 指的是 2000 年計算自然語言學習會議。該會議每年都會舉辦工作坊，探討棘手的自然語言處理問題；2000 年的主題是名詞組塊分析。研究人員使用《華爾街日報》的資料訓練模型，其中「第 15 至 18 節作為訓練資料 (211727 個詞元) ，第 20 節作為測試資料 (47377 個詞元)」。你可以閱讀 [共享任務論文](https://aclanthology.org/W00-0726/) 及其 [結果](https://ifarm.nl/erikt/research/np-chunking.html).

### 挑戰——使用自然語言處理改良你的聊天機械人

上一課中，你建立了一個非常簡單的問答聊天機械人。現在，你會透過分析輸入文字的情感並輸出相應回應，讓 Marvin 更善解人意。你還需要找出一個 `noun_phrase` 並就此提問。

建立更完善的對話聊天機械人時，要執行以下步驟：

1. 列印指示，告訴使用者如何與聊天機械人互動
2. 開始迴圈 
   1. 接收使用者輸入
   2. 如果使用者要求退出，就退出
   3. 處理使用者輸入，並判定適當的情感回應
   4. 如果情感中偵測到名詞詞組，就將它改為複數形式，並就該主題進一步提問
   5. 列印回應
3. 返回步驟 2

以下程式碼片段示範如何使用 TextBlob 判定情感。請注意，情感回應只有四種 <em>層級</em> ，你也可以按需要增加 (更多層級):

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

以下提供一些範例輸出作參考 (以「開頭的各行是使用者輸入 >):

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

這是其中一個可能的解決方案： [此處](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ 知識檢查

1. 你認為這些善解人意的回應，會否「騙到」某人，令他以為聊天機械人真的明白自己？
2. 辨認名詞詞組會否令聊天機械人更「可信」？
3. 為甚麼從句子中擷取「名詞詞組」會是有用的做法？

---

在上一項知識檢查中實作聊天機械人，並找朋友測試。它能騙到對方嗎？你能讓聊天機械人更「可信」嗎？

## 🚀挑戰

挑選上一項知識檢查中的一項任務並嘗試實作。找朋友測試聊天機械人。它能騙到對方嗎？你能讓聊天機械人更「可信」嗎？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## 複習與自學

接下來幾課，你會進一步了解情感分析。可以閱讀以下文章，研究這項有趣的技術： [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## 作業 

[讓聊天機械人回話](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->