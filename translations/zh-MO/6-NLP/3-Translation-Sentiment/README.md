# 使用機器學習進行翻譯和情緒分析

在之前的課堂中，你學會了如何使用 `TextBlob`，這是一個在幕後運用機器學習執行基本自然語言處理（NLP）工作的程式庫，例如抽取名詞詞組。計算語言學的另一項重要挑戰，是準確地 _翻譯_ 將句子從一種口語或書面語言轉換成另一種語言。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/35)

翻譯是一項非常困難的工作，難處在於有數以千計的語言，而且每種語言的文法規則都可能截然不同。一種方法是把某種語言（例如英文）的形式文法規則轉換成不依賴特定語言的結構，然後再透過轉換回另一種語言來進行翻譯。這種方法需要採取以下步驟：

1. <strong>識別</strong>. 識別或標記輸入語言中的詞語，例如名詞、動詞等。
2. <strong>建立翻譯</strong>. 按照目標語言的格式，逐詞直接翻譯。

### 例句：從英文翻譯成愛爾蘭語

在「英文」中，句子 _我感到快樂_ 由三個詞組成，次序如下：

- <strong>主語</strong> (我)
- <strong>動詞</strong> (感到)
- <strong>形容詞</strong> (快樂)

然而，在「愛爾蘭語」中，同一句子的文法結構截然不同——像 "<em>快樂</em>" 或 "<em>悲傷</em>" 這類情緒會表達成 <em>在</em> 你身上。

英文片語 `I feel happy` 用愛爾蘭語表達時會是 `Tá athas orm`。 <em>直譯</em> 則會是 `Happy is upon me`.

愛爾蘭語使用者翻譯成英文時會說 `I feel happy`，而不是 `Happy is upon me`，因為他們明白句子的意思，即使詞語和句子結構都不同。

愛爾蘭語句子的正式語序如下：

- <strong>動詞</strong> (Tá，即「是」)
- <strong>形容詞</strong> (athas，即「快樂」)
- <strong>主語</strong> (orm，即「在我身上」)

## 翻譯

簡單的翻譯程式可能只會翻譯詞語，而忽略句子結構。

✅ 如果你成年後學過第二種 (或第三種甚至更多語言，) 你可能一開始會先用母語思考，在腦海中逐詞把概念翻譯成第二語言，然後再把翻譯結果說出來。簡單的電腦翻譯程式所做的事情也差不多。要達到流利程度，就必須克服這個階段!

簡單的翻譯會導致錯誤 (有時甚至令人捧腹的) 誤譯： `I feel happy` 直譯成 `Mise bhraitheann athas` 愛爾蘭語時會變成。這表示 (按字面意思) `me feel happy` 而且不是有效的愛爾蘭語句子。雖然英文和愛爾蘭語是在相鄰的兩個島嶼上使用的語言，但兩者截然不同，文法結構也各異。

> 你可以觀看一些介紹愛爾蘭語言傳統的影片，例如 [這一段](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### 機器學習方法

到目前為止，你已學過自然語言處理的形式規則方法。另一種方法是忽略詞語的意思， _改用機器學習來偵測模式_. 如果你有大量文字，這種方法也能用於翻譯 (一個 <em>語料庫</em>) 或文本 (<em>語料庫</em>) 這些文本必須同時以來源語言和目標語言寫成。

例如，考慮 *《傲慢與偏見》*, 這部由珍·奧斯汀於 1813 年創作、廣為人知的英文小說。如果你參考英文原著，以及這本書的人工翻譯版本，翻譯成 <em>法文</em>, 你就能找出其中一些片語如何 _按慣用說法_ 翻譯成另一種語言。你稍後就會試試。

例如，當英文片語 `I have no money` 直譯成法文時，可能會變成 `Je n'ai pas de monnaie`。「Monnaie」是個容易令人混淆的法文「假朋友詞」，因為「money」和「monnaie」並不同義。人工翻譯時，更好的譯法可能是 `Je n'ai pas d'argent`，因為這更能傳達你身上一分錢也沒有的意思 (而不是「零錢」；「零錢」才是「monnaie」的意思).

![monnaie](../../../../translated_images/zh-MO/monnaie.606c5fa8369d5c3b.webp)

> 圖片來源： [Jen Looper](https://twitter.com/jenlooper)

如果機器學習模型有足夠的人工作為訓練資料，就能透過辨識兩種語言的專家譯者先前翻譯過的文本中常見的模式，提高翻譯準確度。

### 選做練習——機器翻譯

`TextBlob.translate()` 已在 TextBlob 0.18.0 中移除。以下本機情緒練習會使用 `TextBlob` 而且不需要翻譯服務。如果你想探索機器翻譯，也可以選擇使用 `GoogleTranslator` 來自 `deep-translator` 程式庫的功能。

即時翻譯屬於選做內容。如果你能上網，而且可以使用 Google 翻譯，請在目前啟用的 Python 環境中安裝相關程式庫：

```bash
python -m pip install deep-translator textblob
```

試試《 <strong>傲慢與偏見</strong>. 》著名的第一句。執行這個範例會把句子傳送至 Google 的外部翻譯服務，因此只可使用這段已公開的珍·奧斯汀文本，切勿使用個人、私密或敏感文本：

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google 翻譯可能會得出以下譯文：「C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!」。這只是示例，並非你目前執行程式所得的輸出；服務更新後，實際輸出可能會有所不同。

把它與 V. Leconte 和 Ch. Pressoir 於 1932 年出版的法文譯本作比較：

「C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.」

1932 年的版本加入了原句以外的細節。請利用這些例子思考翻譯選擇如何影響意思和語境；機器翻譯和人工翻譯並非總有一方較好。

> 這是怎麼回事？在幕後， `GoogleTranslator` 會使用 Google 翻譯這種精密的人工智能，能分析數以百萬計的片語，並為當前任務預測最合適的字串。這個範例需要連接互聯網，但不需要 API 金鑰。它會把文本傳送至外部服務，所以不要使用敏感或私密文本。服務是否可用及速率限制都可能影響練習。

如果你無法使用 Google 翻譯，或服務無法使用或受到速率限制，請跳過即時範例，改用以上兩個例子。你不必懂法文或安裝程式庫：英文句子的意思是，一位富有的單身男子理應想要一位妻子。1932 年的段落接着描述鄰居如何把他視為女兒可能的夫婿。這個語境有助你討論意思，但篇幅長短本身並不能反映準確度或語氣。然後思考以下問題：

- 英文句子中的哪些意思出現在每個例子中？1932 年的段落多加入了甚麼意思？
- 這些額外語境如何影響意思和準確度？
- 你對篇幅和措辭有甚麼觀察？哪些關於確切意思或語氣的判斷必須懂法文才做得到？
- 加入細節就一定能令翻譯更好嗎？為甚麼？

✅ 如果可以使用即時翻譯，再試譯一些句子。把結果與提供的例子作比較，並討論不同翻譯選擇在甚麼情況下可能有用。

## 情緒分析

機器學習另一個能有效發揮作用的領域是情緒分析。非機器學習的情緒分析方法，是找出「正面」和「負面」的詞語及片語。然後，對一段新文本計算正面、負面和中性詞語的總值，以判斷整體情緒。 

你可能在 Marvin 練習中見過，這種方法很容易受騙——句子 `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` 是一句帶有諷刺意味、情緒負面的句子，但簡單的演算法會把「great」、「wonderful」和「glad」判為正面，把「waste」、「lost」和「dark」判為負面。這些互相矛盾的詞語會左右整體情緒判斷。

✅ 停一停，想想身為人類，我們如何表達諷刺。語調起伏在其中扮演重要角色。試着用不同方式說「嗯，那部電影真棒」，體會聲音如何傳達意思。

### 機器學習方法

機器學習方法會先手動收集正面和負面的文本，例如推文、影評，或任何人類曾給予評分的內容， <em>以及</em> 書面意見。然後可以把自然語言處理技術應用於意見和評分，從中找出模式 (例如，正面的電影評論比負面評論更常出現「值得奧斯卡獎」這個片語；正面的餐廳評論則比負面評論更常寫「美食」而非「難吃」).

> ⚖️ <strong>例子</strong>: 假如你在一位政客的辦公室工作，當一項新法案正在審議時，市民可能會寄電郵到辦公室，表示支持或反對這項法案。假設你的工作是閱讀這些電郵，並把它們分成兩堆： <em>支持</em> 和 <em>反對</em>. 如果電郵數量很多，你可能會不勝負荷，無法逐一閱讀。要是有個機械人能替你讀完、理解內容，並告訴你每封電郵應放在哪一堆，不是很好嗎？ 
> 
> 一種實現方法是使用機器學習。你可以用一部分 <em>反對</em> 電郵，以及一部分 <em>支持</em> 電郵來訓練模型。模型會傾向把某些片語和詞語與反對或支持聯繫起來， *但它不會理解任何內容，*, 只會知道某些詞語和模式較常出現在 <em>反對</em> 或 <em>支持</em> 的電郵中。你可以用一些未曾用來訓練模型的電郵進行測試，看看它得出的結論是否跟你一樣。當你對模型的準確度感到滿意後，就可以處理日後收到的電郵，而不必逐封閱讀。

✅ 這個過程聽起來像不像你在之前的課堂中用過的方法？

## 練習——情緒句子

情緒會以 <em>極性</em> 評分，範圍由 -1 至 1；-1 代表情緒最負面，1 代表情緒最正面。情緒也會以 0 至 1 的分數衡量客觀性 (0) 和主觀性。 (1).

再看看珍·奧斯汀的 *《傲慢與偏見》*. 文本可在此取得： [古騰堡計劃](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm)。以下範例程式會分析書中第一句和最後一句的情緒，並顯示其情緒極性和主觀性/客觀性分數。

這項練習會在本機使用 TextBlob，它已包含在 [課程所需套件](../../../../requirements.txt)中。如果你只做這項練習，可在目前啟用的環境中使用 `python -m pip install textblob` 安裝。你不需要下載書籍，也不需要 `deep-translator` 為這兩個句子評分。

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

閱讀 `polarity` 和 `subjectivity` 每個句子旁邊列印出的數值。TextBlob 把哪個句子評為較正面？把它的判斷與你對「good fortune」和 *「好運」* 以及 *「最衷心的感激」*.

## 挑戰——檢查情緒極性

你的任務是利用情緒極性，判斷 *《傲慢與偏見》* 中極度正面的句子是否比極度負面的句子多。進行這項任務時，你可以假設極性分數為 1 或 -1 的句子，分別屬於極度正面或極度負面。

**步驟:**

1. 選擇 **純文字 UTF-8** 格式，並在 [古騰堡計劃的書籍頁面](https://www.gutenberg.org/ebooks/1342)下載檔案。把檔案儲存在你將執行程式的筆記本旁邊。移除開頭和結尾的中繼資料，只保留書籍文本。進行這項全書練習時，TextBlob 也需要 NLTK 的英文句子分詞器：在目前啟用的環境中執行 `pride.txt` 一次。 `python -m nltk.downloader punkt_tab` 。
2. 在 Python 中開啟檔案，並把內容擷取為字串
3. 使用書籍字串建立 TextBlob
4. 以迴圈分析書中的每個句子
   1. 如果極性為 1 或 -1，就把該句子儲存到正面或負面訊息的陣列或清單中
5. 最後，列印所有正面和負面句子， (並分開列出) 以及各自的數量。

以下是範例 [解答](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ 知識檢查

1. 情緒判斷是根據句子中使用的詞語，但程式碼是否 <em>理解</em> 這些詞語？
2. 你認為情緒極性準確嗎？換句話說，你是否 <em>認同</em> 這些分數？
   1. 特別是，你是否認同以下句子屬於極度 <strong>正面</strong> 情緒？
      * 「姑娘們，你們有一位多麼出色的父親啊！」!她說道，門關上後。
      * 「我想，你已經對達西先生作出判斷了吧？」賓利小姐說，「請問結果如何？」 「我完全相信達西先生毫無缺點。」
      * 這類事情發生得多麼奇妙。!
      * 我平生最討厭這類事情。
      * 夏綠蒂肯定是一位出色的管家。」
      * 「這實在令人愉快。」!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. 接下來這 3 句被評為絕對正面情緒，但仔細閱讀後會發現，它們並不是正面句子。為甚麼情緒分析會認為它們是正面句子？
      * 等他離開尼日斐花園後，我就會很高興!」 「我真希望能說些甚麼安慰你，」伊利沙伯答道；「但我實在無能為力。
      * 要是我能看到你也這麼快樂就好了!
      * 親愛的莉茲，我們的苦惱實在太大了。
   3. 你是否同意以下句子的絕對 <strong>負面</strong> 極性？
      - 人人都討厭他的傲慢。
      - 「我很想知道他在陌生人面前是甚麼樣子。」 「那你就聽着吧——不過，先做好心理準備，接下來的事會非常可怕。」
      - 這段停頓令伊利沙伯感到可怕。
      - 那會很可怕!

✅ 珍·奧斯汀的愛好者都會明白，她經常透過作品批判英國攝政時期社會中較荒謬的一面。伊利沙伯·班納特是小說 *《傲慢與偏見》*, 中的主角，也是一位敏銳的社會觀察者 (和作者一樣) 而她的用語往往含義豐富、細膩。就連達西先生 (故事中的戀愛對象) 也注意到伊利沙伯那俏皮又愛捉弄人的用語：「我認識你這麼久，早已知道你很享受偶爾表達一些其實並非你本意的看法。」

---

## 🚀挑戰

你能透過從使用者輸入中擷取其他特徵，讓 Marvin 變得更出色嗎？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## 複習與自學

估算文字情緒的方法有很多。想想哪些商業應用可能會用到這種技術，以及它們可能在哪些情況下出錯。重看 *《傲慢與偏見》* 以上的例子：以詞語為基礎的分數會遺漏哪些語境或細微含義？

## 作業 

[詩歌創作自由](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->