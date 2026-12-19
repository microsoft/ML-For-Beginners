# 自然言語処理の概要

このレッスンでは、次の分野の簡単な歴史と重要な概念を学びます： <em>自然言語処理</em>, の下位分野である <em>計算言語学</em>.

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## はじめに

一般にNLPとして知られる自然言語処理は、機械学習が応用され、実際のソフトウェアで利用されている分野の中でも、特によく知られたものの一つです。

✅ NLPが組み込まれていそうな、毎日使っているソフトウェアを思い浮かべられますか？ワープロソフトや、普段使っているモバイルアプリはどうでしょう？

次のことを学びます：

- <strong>言語という考え方</strong>. 言語がどのように発達してきたか、また主な研究分野が何であったか。
- <strong>定義と概念</strong>. また、構文解析、文法、名詞や動詞の識別など、コンピューターがテキストを処理する方法に関する定義や概念も学びます。このレッスンにはいくつかのコーディング課題があり、後続のレッスンでコードにする重要な概念もいくつか紹介します。

## 計算言語学

計算言語学は、コンピューターが言語を扱い、さらには理解し、翻訳し、言語でコミュニケーションできる方法を何十年にもわたって研究してきた研究開発分野です。自然言語処理 (NLP) は関連分野で、コンピューターが「自然な」、つまり人間の言語をどのように処理できるかに焦点を当てています。

### 例：スマートフォンへの音声入力

文字を入力する代わりにスマートフォンに話しかけたり、音声アシスタントに質問したりしたことがあれば、あなたの発話はテキスト形式に変換され、その後、あなたが話した言語から処理・ <em>構文解析</em> されます。検出されたキーワードは、スマートフォンやアシスタントが理解して動作できる形式に処理されます。

![理解](../../../../translated_images/ja/comprehension.619708fc5959b0f6.webp)
> 本当の言語理解は難しい! 画像提供： [Jen Looper](https://twitter.com/jenlooper)

### この技術はどのように実現されているのでしょうか？

これは、誰かがそれを行うコンピュータープログラムを書いたからこそ可能になっています。数十年前、一部のSF作家は、人々が主にコンピューターに話しかけ、コンピューターは人々の意図を常に正確に理解するようになると予測していました。残念ながら、これは多くの人が想像したよりも難しい問題だとわかりました。今日ではかなり理解が進んでいますが、文の意味を理解するという点で「完璧な」自然言語処理を実現するには、依然として大きな課題があります。これは、ユーモアを理解したり、文中の皮肉のような感情を検出したりする場合に、特に難しい問題です。

このあたりで、学校の授業で文の文法要素について先生が説明していたことを思い出すかもしれません。国によっては、文法や言語学を独立した科目として学びますが、多くの国では、これらの内容は言語学習の一部として扱われます。小学校で学ぶ母語がその例です。 (読み書きを習う) ほかに、中等教育や高校で第二言語を学ぶこともあるでしょう。名詞と動詞、あるいは副詞と形容詞の区別に詳しくなくても心配はいりません。!

次の違いがよくわからなくても、 <em>単純現在</em> と <em>現在進行形</em>, の違いが難しいのは、あなただけではありません。これは、その言語のネイティブスピーカーにとっても難しいことです。朗報は、コンピューターが形式的な規則を適用するのがとても得意だということです。人間と同じように文を <em>構文解析</em> するコードの書き方を学びます。後ほど取り組むさらに大きな課題は、文の <em>意味</em>, と <em>感情</em>, を理解することです。

## 前提知識

このレッスンの主な前提条件は、レッスンで使われている言語を読んで理解できることです。解く必要のある数学の問題や方程式はありません。原著者はこのレッスンを英語で書きましたが、ほかの言語にも翻訳されているため、翻訳版を読んでいる場合もあるでしょう。異なる言語の文法規則を (比較するために)、複数の異なる言語を使った例があります。これらは <em>翻訳されて</em> いませんが、説明文は翻訳されているので、意味はわかるはずです。

コーディング課題ではPythonを使います。例ではPython 3.8を使用しています。

このセクションでは、次のものが必要です。実際に使用します。

- **Python 3の基礎知識**.  Python 3でのプログラミング言語の基礎知識。このレッスンでは、入力、ループ、ファイル読み込み、配列を使います。
- **Visual Studio Code + 拡張機能**. Visual Studio CodeとそのPython拡張機能を使用します。好みのPython IDEを使ってもかまいません。
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) は、Python用のシンプルなテキスト処理ライブラリです。TextBlobのサイトにある手順に従って、システムにインストールしてください。 (以下に示すように、コーパスもインストールしてください):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 ヒント：VS Codeの環境ではPythonを直接実行できます。詳しくは [ドキュメント](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) をご覧ください。

## 機械との対話

コンピューターに人間の言語を理解させようとする試みの歴史は何十年も前にさかのぼります。自然言語処理を最初に検討した科学者の一人が *Alan Turing*.

### 「チューリングテスト」

Turingが <em>人工知能</em> を研究していた1950年代に、人間とコンピューターに、会話によるテストを行えるかどうかを考えました。 (文字でやり取りすることで) 会話中の人間が、相手が人間なのかコンピューターなのかわからないようにするのです。

一定時間会話した後、人間が回答者はコンピューターだと判断できなかった場合、そのコンピューターは <em>考えている</em>?

### といえるでしょうか。

着想のもと：「模倣ゲーム」 *このアイデアは、* 尋問者が一人で部屋にいて、別の二人の人物がそれぞれ (別の部屋にいる) パーティーゲームから生まれました。尋問者は、その二人の性別がどちらかを判定する役目です。尋問者はメモを送ることができ、正体不明の人物の性別が書かれた回答からわかるような質問を考えなければなりません。もちろん、別の部屋にいるプレイヤーは、尋問者を誤解させたり混乱させたりするような答えを返しつつ、誠実に答えているように見せかけて、尋問者をだまそうとします。

### Elizaの開発

1960年代、MITの科学者である *Joseph Weizenbaum* は、 [*Eliza*](https://wikipedia.org/wiki/ELIZA)を開発しました。これは、人間に質問し、その回答を理解しているように見せるコンピューター「セラピスト」でした。しかし、Elizaは文を構文解析し、特定の文法構造やキーワードを識別して、それらしい回答を返すことはできましたが、文を <em>理解していた</em> とはいえません。Elizaに次の形式の文を入力すると、 "<strong>私は</strong> <u>悲しい</u>」その文の単語を並べ替えたり置き換えたりして、「どのくらいの間、あなたは <strong>悲しい状態だった</strong> <u>のですか？」という返答を作ることがありました。</u>". 

このようにしてElizaは、発言を理解して次の質問をしているような印象を与えましたが、実際には時制を変えて単語をいくつか加えていただけでした。Elizaが回答できるキーワードを見つけられない場合は、さまざまな発言に当てはまりそうなランダムな返答を返していました。たとえば、ユーザーが次のように入力すると、Elizaは簡単にだまされてしまいます。 "<strong>あなたは</strong> 一台の <u>自転車</u>」すると、「どのくらいの間、私は <strong>そうだった</strong> 一台の <u>自転車</u>なのですか？」のように、もっと筋の通った返答ではない応答をすることがあります。

[![Elizaとの会話](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 元祖ELIZAプログラムについての動画を見るには、上の画像をクリックしてください

> 注：ACMアカウントをお持ちの場合は、1966年に公開された [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) の原著者による説明を読めます。または、 [ウィキペディア](https://wikipedia.org/wiki/ELIZA)

## をご覧ください。

演習：基本的な会話ボットをコーディングする

### Elizaのような会話ボットは、ユーザーの入力を引き出し、理解して賢く応答しているように見えるプログラムです。Elizaとは異なり、今回作るボットには、知的な会話をしているように見せるための複数のルールはありません。代わりに、ほとんどどんな簡単な会話にも使えそうなランダムな返答で、会話を続けるという一つの機能だけを持たせます。

計画

1. 会話ボットを作るときの手順：
2. ボットとのやり取り方をユーザーに説明する
   1. ループを開始する
   2. ユーザーの入力を受け付ける
   3. ユーザーが終了を求めた場合は、終了する (ユーザーの入力を処理し、返答を決める)
   4. この場合、返答は、汎用的な返答候補のリストからランダムに選びます
3. 返答を表示する

### 手順2に戻る

ボットを作ってみましょう。まず、いくつかのフレーズを定義します。

1. 次のランダムな返答を使って、Pythonでこのボットを自分で作ってみましょう：

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    参考として、出力例を示します (ユーザーの入力は、次の文字列で始まる行にあります `>`):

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

    課題の解答例の一つは次のとおりです [こちら](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀チャレンジ

上にある「立ち止まって考える」の項目から一つ選び、コードで実装するか、擬似コードを使って紙に解答を書いてみましょう。

次のレッスンでは、自然言語を構文解析するための、ほかのさまざまな手法や機械学習について学びます。

## [講義後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## 復習と自主学習

さらに読み進めるために、以下の参考資料を見てみましょう。

### 参考資料

1. Schubert, Lenhart、「計算言語学」、 <em>スタンフォード哲学百科事典</em> (2020年春版)、Edward N. Zalta編 (編集)、URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. プリンストン大学「WordNetについて」 [WordNet](https://wordnet.princeton.edu/)。プリンストン大学、2010年。 

## 課題 

[ボットを検索する](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->