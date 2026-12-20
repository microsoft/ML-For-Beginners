# 常見自然語言處理任務和技術

對大多數 <em>自然語言處理</em> 任務而言，必須拆解、檢查要處理的文字，並儲存結果，或將結果與規則和資料集交叉參照。這些任務讓程式設計師能夠推斷文字中的 _意思_ 或 _意圖_ 或僅僅是 _頻率_ 。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/33)

讓我們看看處理文字時常用的技術。結合機器學習，這些技術能協助你有效率地分析大量文字。不過，在將機器學習應用於這些任務之前，讓我們先了解自然語言處理專家會遇到的問題。

## 自然語言處理的常見任務

分析文字有不同的方法。你可以執行各種任務，透過這些任務了解文字並得出結論。通常你會按順序執行這些任務。

### 詞元化

大多數自然語言處理演算法首先要做的，很可能就是把文字拆分成詞元或單字。這聽起來很簡單，但要兼顧標點符號，以及不同語言的詞語和句子分隔符號，就可能變得棘手。你或許要使用不同方法來判定分界。

![詞元化](../../../../translated_images/zh-HK/tokenization.1641a160c66cd2d9.webp)
> 從《 <strong>傲慢與偏見</strong>. 資訊圖由 [Jen Looper 製作](https://twitter.com/jenlooper)

### 詞嵌入

[詞嵌入](https://wikipedia.org/wiki/Word_embedding) 是一種將文字資料轉換成數值的方法。詞嵌入會以一種方式呈現，讓意思相近或經常一起使用的詞語聚集在一起。

![詞嵌入](../../../../translated_images/zh-HK/embedding.2cf8953c4b3101d1.webp)
> 「我最關心你的神經，它們是我的老朋友。」——《 <strong>傲慢與偏見</strong>. 資訊圖由 [Jen Looper 製作](https://twitter.com/jenlooper)

✅ 試試 [這個有趣的工具](https://projector.tensorflow.org/) 來試驗詞嵌入。按一下某個詞語，就會顯示相似詞語的群組：「toy」會與「disney」、「lego」、「playstation」和「console」聚在一起。

### 句法分析和詞性標註

每個已完成詞元化的詞語都可以標註詞性，例如名詞、動詞或形容詞。句子 `the quick red fox jumped over the lazy brown dog` 可以標註詞性為 fox = 名詞、jumped = 動詞。

![句法分析](../../../../translated_images/zh-HK/parse.d0c5bbe1106eae8f.webp)

> 分析從《 <strong>傲慢與偏見</strong>. 資訊圖由 [Jen Looper 製作](https://twitter.com/jenlooper)

句法分析是辨認句子中哪些詞語彼此相關——例如 `the quick red fox jumped` 是形容詞－名詞－動詞序列，與 `lazy brown dog` 序列各自分開。  

### 詞語和詞組頻率

分析大量文字時，一個實用的做法是建立詞語或詞組清單，記錄每項出現的次數。詞組 `the quick red fox jumped over the lazy brown dog` 的詞頻為 2。

讓我們看看一段計算詞頻的示例文字。Rudyard Kipling 的詩《The Winners》包含以下詩句：

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

詞組頻率可按需要設定為不區分大小寫或區分大小寫，詞組 `a friend` 的頻率為 2，而 `the` 的頻率為 6，並且 `travels` 為 2。

### N 元語法

文字可以拆分成指定長度的詞語序列：一個詞語稱為 (一元語法)，兩個詞語稱為 (二元語法)，三個詞語稱為 (三元語法) ，也可以是任意數目的詞語，稱為 (N 元語法).

例如， `the quick red fox jumped over the lazy brown dog` 以 n 元語法分數 2 處理後，會產生以下 n 元語法：

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

把它想像成一個在句子上滑動的方框，可能會比較容易理解。以下是由 3 個詞語組成的 n 元語法；每個句子中的 n 元語法都以粗體標示：

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![n 元語法滑動視窗](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> n 元語法值為 3：資訊圖由 [Jen Looper 製作](https://twitter.com/jenlooper)

### 名詞詞組擷取

大部分句子都有作為主語或賓語的名詞。在英文中，名詞前面通常會有「a」、「an」或「the」，因此往往容易辨認。嘗試理解句子意思時，透過「擷取名詞詞組」來辨認句子的主語或賓語，是自然語言處理中的常見任務。

✅ 在句子「我無法確定時間、地點、神情或言詞，那些奠定了一切的根基。那已是很久以前的事了。我還未察覺自己已開始時，早已身在其中。」中，你能找出名詞詞組嗎？

在句子 `the quick red fox jumped over the lazy brown dog` 中，有 2 個名詞詞組： **quick red fox** 和 **lazy brown dog**.

### 情感分析

可以分析句子或文字的情感，判斷它有多 <em>正面</em> 或 <em>負面</em> 。情感以 <em>極性</em> 和 *客觀性/主觀性*. 來衡量。極性分數介乎 -1.0 至 1.0 (（由負面至正面）) 而 0.0 至 1.0 (則由最客觀至最主觀。).

✅ 之後你會學到如何利用機器學習以不同方式判斷情感；其中一種方法是由人類專家把詞語和詞組分類為正面或負面，再將該模型套用到文字上計算極性分數。你看得出這種方法在某些情況下為何有效，在其他情況下又為何不太理想嗎？

自然語言處理工具會從用來建構它們的文字中學習模式，因此在不同語言、方言和文化背景下，表現可能有所不同。情感分數可能無法辨識反諷、慣用語、否定詞或上下文。請把分數視為值得進一步探究的線索，而非對某個人的判斷。

### 詞形變化

詞形變化讓你可以取得詞語的單數或複數形式。

### 詞形還原

詞元 *是某組詞語的詞根或基本詞形，例如* flew *flies*, *flying*, <em>的詞元都是動詞</em> fly *。*.

自然語言處理研究人員也可以使用一些實用資料庫，當中尤其值得一提的是：

### WordNet

[WordNet](https://wordnet.princeton.edu/) 是一個詞語資料庫，收錄多種語言中每個詞語的同義詞、反義詞及許多其他資料。在建構翻譯工具、拼字檢查程式或任何類型的語言工具時，它非常有用。

## 自然語言處理程式庫

幸好，你不必自行建構所有這些技術，因為有不少優秀的 Python 程式庫可供使用，讓未有專門研究自然語言處理或機器學習的開發人員也能更容易應用這些技術。接下來的課程會提供更多相關例子；在這裏，你會學到一些實用例子，協助你完成下一項任務。

### 練習——使用 `TextBlob` 程式庫

讓我們使用名為 TextBlob 的程式庫，因為它包含有助處理這類任務的 API。TextBlob「站在巨人的肩膀上，採用了 [NLTK](https://nltk.org) 和 [pattern](https://github.com/clips/pattern)，而且兩者都能與它順利配合。」它的 API 內建了大量機器學習功能。

> 注意：TextBlob 提供實用的 [快速入門](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) 指南，建議有經驗的 Python 開發人員參閱。 

嘗試辨認 <em>名詞詞組</em>, 時，TextBlob 提供多種擷取器選項來找出名詞詞組。 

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

    > 這裏發生了甚麼事？ [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) 是「一種名詞詞組擷取器，使用以 ConLL-2000 訓練語料庫訓練的區塊解析。」ConLL-2000 指的是 2000 年計算自然語言學習會議。該會議每年都會舉辦工作坊，處理一項棘手的自然語言處理問題；2000 年的主題是名詞區塊。研究人員以《華爾街日報》訓練模型，並使用「第 15 至 18 節作為訓練資料 (211727 個詞元) 以及第 20 節作為測試資料 (47377 個詞元)」。你可以閱讀 [共享任務論文](https://aclanthology.org/W00-0726/) 和 [結果](https://ifarm.nl/erikt/research/np-chunking.html).

### 挑戰——利用自然語言處理改良你的聊天機械人

上一課中，你建立了一個非常簡單的問答聊天機械人。現在，你會透過分析輸入文字的情感，並輸出相應的回應，讓 Marvin 更體貼。你還需要找出一個 `noun_phrase` 並就此提問。

建立更好的對話式聊天機械人時，請按以下步驟進行：

1. 列印指示，告訴使用者如何與聊天機械人互動
2. 開始迴圈 
   1. 接收使用者輸入
   2. 如果使用者要求退出，就結束
   3. 處理使用者輸入，並判斷適當的情感回應
   4. 如果在情感內容中偵測到名詞詞組，就將它改為複數形式，並就該主題要求更多輸入
   5. 列印回應
3. 返回步驟 2

以下是使用 TextBlob 判斷情感的程式碼片段。請注意，情感回應只有四個 <em>程度</em> 可選 (；你也可以自行增加。):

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

以下是一些示例輸出，供你參考 (使用者輸入位於以 >):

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

開頭的各行 [這裏](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ 知識檢查

1. 你認為這些體貼的回應會否「欺騙」別人，令他們以為聊天機械人真的明白自己？
2. 找出名詞詞組會否令聊天機械人更「可信」？
3. 從句子中擷取「名詞詞組」有甚麼用？

---

在上一個知識檢查中實作聊天機械人，並找朋友試用。它能騙過他們嗎？你能否令聊天機械人更「可信」？

## 🚀 挑戰

從上一個知識檢查中選擇一項任務，嘗試實作。找朋友試用聊天機械人。它能騙過他們嗎？你能否令聊天機械人更「可信」？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## 複習和自學

接下來幾課，你會進一步了解情感分析。請閱讀以下文章，研究這項有趣的技術： [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## 作業 

[讓聊天機械人作出回應](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->