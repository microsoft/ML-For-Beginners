# 自然言語処理の一般的なタスクと手法

ほとんどの <em>自然言語処理</em> タスクでは、処理対象のテキストを分割して調べ、その結果を保存したり、ルールやデータセットと照合したりする必要があります。こうしたタスクによって、プログラマーはテキスト内の用語や単語の _意味_ や _意図_ あるいは単に _頻度_ を導き出せます。

## [講義前の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/33)

テキスト処理で使われる一般的な手法を見ていきましょう。機械学習と組み合わせると、これらの手法を使って大量のテキストを効率よく分析できます。ただし、これらのタスクにMLを適用する前に、NLPの専門家が直面する問題について理解しましょう。

## NLPでよく使われるタスク

扱っているテキストを分析する方法はいくつかあります。実行可能なタスクを通じてテキストへの理解を深め、結論を導き出せます。通常、これらのタスクは順番に実行します。

### トークン化

多くのNLPアルゴリズムでまず行うのは、テキストをトークン、つまり単語に分割することです。単純に聞こえますが、句読点や言語ごとに異なる単語・文の区切りを考慮する必要があるため、難しい場合があります。区切りを判断するために、さまざまな方法を使わなければならないこともあります。

![トークン化](../../../../translated_images/ja/tokenization.1641a160c66cd2d9.webp)
> 『高慢と偏見』の一文をトークン化 <strong>高慢と偏見</strong>. インフォグラフィック作成： [Jen Looper](https://twitter.com/jenlooper)

### 埋め込み表現

[単語埋め込み](https://wikipedia.org/wiki/Word_embedding) は、テキストデータを数値に変換する方法です。単語埋め込みでは、意味が似ている単語や一緒に使われる単語が、互いに近くに集まるように変換します。

![単語埋め込み](../../../../translated_images/ja/embedding.2cf8953c4b3101d1.webp)
> 「あなたの神経には深い敬意を抱いています。昔からの友人ですから。」―『高慢と偏見』の一文に対する単語埋め込み <strong>高慢と偏見</strong>. インフォグラフィック作成： [Jen Looper](https://twitter.com/jenlooper)

✅ 試してみましょう： [この興味深いツール](https://projector.tensorflow.org/) を使って単語埋め込みを試してみましょう。単語をクリックすると、似た単語のまとまりが表示されます。「toy」は「disney」「lego」「playstation」「console」と同じまとまりになります。

### 構文解析と品詞タグ付け

トークン化した単語には、名詞、動詞、形容詞などの品詞タグを付けられます。文 `the quick red fox jumped over the lazy brown dog` は、fox = 名詞、jumped = 動詞のように品詞タグ付けできるでしょう。

![構文解析](../../../../translated_images/ja/parse.d0c5bbe1106eae8f.webp)

> 『高慢と偏見』の一文を構文解析 <strong>高慢と偏見</strong>. インフォグラフィック作成： [Jen Looper](https://twitter.com/jenlooper)

構文解析とは、文中でどの単語が互いに関連しているかを認識することです。たとえば、 `the quick red fox jumped` は形容詞・名詞・動詞の並びで、これとは別の `lazy brown dog` 並びです。  

### 単語と句の出現頻度

大量のテキストを分析する際に役立つ方法の一つは、調べたい単語や句をすべて辞書にまとめ、それぞれの出現頻度を記録することです。句 `the quick red fox jumped over the lazy brown dog` は「the」に対する出現頻度が2です。

単語の出現頻度を数える例を見てみましょう。ラドヤード・キップリングの詩『The Winners』には、次の一節があります。

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

句の出現頻度では、必要に応じて大文字と小文字を区別することも、区別しないこともできます。句 `a friend` の出現頻度は2、 `the` の出現頻度は6、そして `travels` は2です。

### N-gram

テキストは、一定の長さの単語列に分割できます。単語1つなら (unigram)、単語2つなら (bigram)、単語3つなら (trigram) 、または任意の数の単語からなる (n-gram).

たとえば、 `the quick red fox jumped over the lazy brown dog` を使ってn-gramスコアを2にすると、次のn-gramが生成されます。

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

文の上をスライドする枠として考えると、視覚化しやすいかもしれません。3単語のn-gramの場合を見てみましょう。各文ではn-gramを太字で示しています。

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![n-gramのスライディングウィンドウ](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> 値が3のn-gram：インフォグラフィック作成： [Jen Looper](https://twitter.com/jenlooper)

### 名詞句の抽出

ほとんどの文には、文の主語または目的語となる名詞があります。英語では、名詞の前に「a」「an」「the」が付くことが多く、それで見分けられます。「名詞句を抽出」して文の主語や目的語を特定することは、文の意味を理解しようとする際にNLPでよく使われるタスクです。

✅ 次の文で名詞句を特定できますか？「いつ、どこで、どんな様子で、どんな言葉がきっかけになったのか、私には思い出せない。あまりにも昔のことだから。自分が始めたと気づく前に、私はすでにその渦中にいた。」

次の文には `the quick red fox jumped over the lazy brown dog` 名詞句が2つあります。 <strong>すばやい赤いキツネ</strong> と <strong>のろまな茶色い犬</strong>.

### 感情分析

文やテキストを分析して、どれほど <em>肯定的</em> か <em>否定的</em> かを調べることができます。感情は、 <em>極性</em> と *客観性/主観性*. で測定されます。極性は-1.0から1.0の範囲で測定され、 (否定的から肯定的) 客観性・主観性は0.0から1.0の範囲で、 (最も客観的な状態から最も主観的な状態).

✅ 後のレッスンでは、機械学習を使って感情を判定するさまざまな方法を学びます。その一つは、人間の専門家が肯定的または否定的に分類した単語や句のリストを用意し、そのモデルをテキストに適用して極性スコアを計算する方法です。状況によってうまく機能する場合と、そうでない場合があることが分かるでしょうか？

NLPツールは、構築に使われたテキストからパターンを学習するため、言語、方言、文化的な背景によって異なる動作をすることがあります。感情スコアでは、皮肉、慣用句、否定表現、会話の文脈を捉え損ねることがあります。スコアは人を判断するものではなく、さらに調べるための手がかりとして扱いましょう。

### 語形変化

語形変化を使うと、ある単語からその単数形や複数形を得られます。

### レンマ化

「 <em>レンマ</em> は単語群の語根または見出し語です。たとえば、 *flew*, *flies*, *flying* は動詞 *fly*.

のレンマを持ちます。NLPの研究者が利用できる便利なデータベースもあります。特に有用なのは次のものです。

### WordNet

[WordNet](https://wordnet.princeton.edu/) は、さまざまな言語の単語について、単語、同義語、反意語、その他多くの情報を収録したデータベースです。翻訳、スペルチェッカー、各種言語ツールを構築する際に非常に役立ちます。

## NLPライブラリ

幸い、こうした手法をすべて自分で構築する必要はありません。自然言語処理や機械学習を専門としない開発者でも利用しやすい、優れたPythonライブラリがそろっています。次のレッスンではさらに多くの例を扱いますが、ここでは次の課題に役立つ例をいくつか学びます。

### 演習： `TextBlob` ライブラリの使用

この種のタスクに役立つAPIを備えたTextBlobというライブラリを使ってみましょう。TextBlobは、 [NLTK](https://nltk.org) と [pattern](https://github.com/clips/pattern)という優れた基盤の上に構築されており、両者ともうまく連携します。APIにはかなりの量のML機能が組み込まれています。

> 注：TextBlobには、便利な [クイックスタート](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) ガイドがあります。経験豊富なPython開発者におすすめです。 

名詞句を特定する *際に、*, TextBlobには名詞句を見つけるための抽出器がいくつか用意されています。 

1. こちらを見てみましょう。 `ConllExtractor`.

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

    > ここでは何が起きているのでしょうか？ [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) は「ConLL-2000の学習コーパスで訓練されたチャンク解析を使う名詞句抽出器」です。ConLL-2000は、計算言語学習に関する2000年の会議を指します。この会議では毎年、難しいNLPの問題に取り組むワークショップが開催され、2000年のテーマは名詞句チャンク化でした。Wall Street Journalを使ってモデルが訓練され、「セクション15～18を訓練データとし、 (211727トークン) 、セクション20をテストデータとしました。 (47377トークン)」。 [共有タスクの論文](https://aclanthology.org/W00-0726/) と [結果](https://ifarm.nl/erikt/research/np-chunking.html).

### 課題：NLPでボットを改善する

前のレッスンでは、とてもシンプルなQ&Aボットを作りました。今度は入力の感情を分析し、その感情に合った返答を出力して、Marvinをもう少し共感的にしましょう。また、ある `noun_phrase` を特定して、それについて質問する必要があります。

より優れた会話型ボットを作る手順：

1. ボットとのやり取り方法をユーザーに説明する指示を表示する
2. ループを開始する 
   1. ユーザー入力を受け取る
   2. ユーザーが終了を求めた場合は、終了する
   3. ユーザー入力を処理し、適切な感情に応じた返答を決める
   4. 感情表現の中に名詞句が見つかった場合は、それを複数形にして、その話題についてさらに入力を促す
   5. 返答を表示する
3. 手順2に戻る

以下はTextBlobを使って感情を判定するコード例です。感情の <em>段階</em> は4つだけです。 (必要なら、もっと増やしてもかまいません。):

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

参考となる出力例を示します。 (ユーザー入力は、先頭に >):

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

が付いた行です。 [課題の解決方法の一例は](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

こちら

1. ✅ 理解度チェック
2. 共感的な返答をすると、ボットが本当に理解していると相手に「思い込ませる」ことができると思いますか？
3. 名詞句を特定すると、ボットはより「本物らしく」なりますか？

---

文から「名詞句」を抽出すると、なぜ役に立つのでしょうか？

## 前の理解度チェックのボットを実装し、友人に試してみましょう。相手をだませますか？ボットをもっと「本物らしく」できますか？

🚀 チャレンジ

## [前の理解度チェックにある課題に取り組み、実装してみましょう。友人にボットを試してもらいましょう。相手をだませますか？ボットをもっと「本物らしく」できますか？](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## 講義後の小テスト

復習と自主学習 [これからの数回のレッスンでは、感情分析についてさらに学びます。たとえば、次のような記事を読んで、この興味深い手法について調べてみましょう。](https://www.kdnuggets.com/tag/nlp)

## KDNuggets 

[課題](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->