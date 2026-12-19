# 強化学習とQ学習の概要

![スケッチノートで見る機械学習における強化学習の概要](../../../../translated_images/ja/ml-reinforcement.94024374d63348db.webp)
> スケッチノート： [Tomomi Imura](https://www.twitter.com/girlie_mac)

強化学習には、エージェント、いくつかの状態、各状態で可能な一連の行動という3つの重要な概念が関わります。指定された状態で行動を実行すると、エージェントは報酬を受け取ります。コンピューターゲームのスーパーマリオを思い浮かべてみましょう。あなたはマリオで、ゲームのステージ上の崖の縁に立っています。頭上にはコインがあります。ゲームのステージ上の特定の位置にいるマリオ、というのがあなたの状態です。右に一歩進むことが (行動であり) 崖から落ちることになり、数値スコアは低くなります。しかし、ジャンプボタンを押せばポイントを獲得でき、生き残ることができます。これは望ましい結果なので、正の数値スコアが与えられるはずです。

強化学習とシミュレーターを使えば (ゲーム)を通じて、生き残り、できるだけ多くのポイントを獲得するという報酬を最大化するプレイ方法を学習できます。

[![強化学習入門](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 上の画像をクリックして、Dmitryによる強化学習の解説を聞いてみましょう

## [事前学習クイズ](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## 前提条件とセットアップ

このレッスンでは、Pythonのコードを使って実験します。このレッスンのJupyter Notebookのコードを、お使いのコンピューター上またはクラウド上で実行できる必要があります。

開いて [レッスンのノートブック](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) このレッスンに沿って作成を進めてください。

> **注意:** このコードをクラウドから開く場合は、さらに次のファイルを取得する必要があります。これはノートブックのコードで使用されます。ノートブックと同じディレクトリに追加してください。 [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) 、および `numpy`, `matplotlib`と `opencv-python` がインストールされていることを確認してください (`pip install numpy matplotlib opencv-python`)。 `rlboard.py` はOpenCVを使用して (`cv2`) ボードを描画します。

## はじめに

このレッスンでは、ロシアの作曲家による音楽童話に着想を得た **[ピーターと狼](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, の世界を探っていきます。 [セルゲイ・プロコフィエフ](https://en.wikipedia.org/wiki/Sergei_Prokofiev)。私たちは <strong>強化学習</strong> を使って、ピーターが環境を探索し、おいしいリンゴを集め、狼との遭遇を避けられるようにします。

<strong>強化学習</strong> (RL) とは、 <strong>エージェント</strong> がある <strong>環境</strong> で多くの実験を行い、最適な振る舞いを学習できるようにする手法です。この環境におけるエージェントには、次のように定義される <strong>目標</strong>, が必要です。目標は <strong>報酬関数</strong>.

## 環境

単純化のため、ピーターの世界を、一辺のサイズが `width` × `height`の正方形のボードと考えましょう。以下のようになります。

![ピーターの環境](../../../../translated_images/ja/environment.40ba3cb66256c93f.webp)

このボードの各マスは、次のいずれかです。

* <strong>地面</strong>, ピーターや他の生き物が歩ける場所です。
* <strong>水</strong>, もちろん、歩いて渡ることはできません。
* 木 <strong>木</strong> または <strong>草地</strong>, 休むことができる場所です。
* リンゴ <strong>リンゴ</strong>, ピーターが食べ物として見つけるとうれしいものを表します。
* 狼 <strong>狼</strong>, 危険なので避ける必要があります。

専用のPythonモジュール [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py)があります。このモジュールには、この環境を操作するコードが含まれています。このコードは概念を理解するうえで重要ではないため、モジュールをインポートしてサンプルボードを作成します。 (コードブロック1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

このコードを実行すると、上の画像と似た環境の画像が表示されます。

## 行動と方策

この例では、ピーターの目標は狼やその他の障害物を避けながらリンゴを見つけることです。そのためには、リンゴを見つけるまで歩き回ればよいでしょう。

したがって、どの位置でも、上、下、左、右のいずれかの行動を選べます。

これらの行動を辞書として定義し、それぞれを対応する座標の変化量の組に割り当てます。たとえば、右に移動する場合は (`R`) 次の組に対応します `(1,0)`. (コードブロック2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

まとめると、このシナリオの方策と目標は次のとおりです。

- <strong>エージェントの</strong>, 方策 (ピーター) は、いわゆる <strong>方策</strong>. によって定義されます。方策とは、任意の状態で行動を返す関数です。この問題では、現在のプレイヤーの位置を含むボードが状態を表します。

- <strong>強化学習の</strong>, 目標 **は、問題を効率よく解決できる優れた方策を最終的に学習することです。ただし、基準として、**.

## ランダムウォーク

まずはランダムウォーク戦略を実装して、問題を解いてみましょう。ランダムウォークでは、リンゴにたどり着くまで、許可された行動の中から次の行動をランダムに選びます。 (コードブロック3).

1. 以下のコードでランダムウォークを実装します。

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    の呼び出しは `walk` 対応する経路の長さを返します。長さは実行ごとに異なる場合があります。 

1. ウォーク実験を複数回実行します (たとえば100回)して、結果の統計を出力します (コードブロック4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    経路の平均の長さは約30～40ステップです。最寄りのリンゴまでの平均距離が約5～6ステップであることを考えると、かなり長いことがわかります。

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## 報酬関数

方策をより賢くするには、どの行動が他の行動より「優れている」のかを理解する必要があります。そのために、目標を定義します。

目標は、 <strong>報酬関数</strong>, によって定義できます。報酬関数は各状態に対してスコアを返します。数値が大きいほど、報酬は高くなります。 (コードブロック5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

報酬関数について興味深い点は、多くの場合、 <em>ゲームの最後にしか大きな報酬が得られない</em>. ことです。そのため、アルゴリズムは最後に正の報酬につながる「良い」行動を何らかの方法で記憶し、その重要度を高める必要があります。同様に、悪い結果につながる行動はすべて避けるようにします。

## Q学習

ここで説明するアルゴリズムは **Q学習**. と呼ばれます。このアルゴリズムでは、方策は (またはデータ構造として) 次の関数によって定義されます。 **Qテーブル**. これは、ある状態における各行動の「良さ」を記録します。

Qテーブルと呼ばれるのは、表または多次元配列として表すと便利なことが多いためです。ボードの寸法は `width` × `height`なので、形状が `width` × `height` × `len(actions)`: (コードブロック6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Qテーブルのすべての値を同じ値、この例では0.25に初期化していることに注意してください。各状態でどの行動も同じくらい良いとみなされるため、これは「ランダムウォーク」方策に相当します。Qテーブルを `plot` 関数に渡すと、ボード上にテーブルを可視化できます。 `m.plot(Q)`.

![ピーターの環境](../../../../translated_images/ja/env_init.04e8f26d2d60089e.webp)

各マスの中央には、推奨される移動方向を示す「矢印」があります。すべての方向が同じ評価なので、点が表示されています。

次に、シミュレーションを実行して環境を探索し、Qテーブルの値の分布をより適切に学習する必要があります。これにより、リンゴへの経路をはるかに速く見つけられるようになります。

## Q学習の本質：ベルマン方程式

移動を始めると、各行動には対応する報酬があります。つまり、理論上は、直ちに得られる報酬が最も大きい行動を次に選べます。しかし、ほとんどの状態では、その行動によってリンゴにたどり着くという目標は達成できないため、どちらの方向がより良いかをすぐに判断することはできません。

> 重要なのは直ちに得られる結果ではなく、シミュレーションの最後に得られる最終的な結果であることを忘れないでください。

この遅れて得られる報酬を考慮するには、 **[動的計画法](https://en.wikipedia.org/wiki/Dynamic_programming)**, の原則を使って、問題を再帰的に考える必要があります。

現在の状態が *s*, で、次の状態 *s'*. に移動したとします。このとき、即時報酬 *r(s,a)*, を報酬関数から受け取り、さらに将来の報酬も得られます。Qテーブルが各行動の「魅力」を正しく反映しているとすると、状態 *s'* では、次の行動を選ぶことになります。 *a* これは、 *Q(s',a')*. の値が最大になるものです。したがって、状態 *s* で得られる将来報酬の最大値は、次のように定義されます。 `max`<sub>a'</sub>*Q(s',a')* (ここでは、可能なすべての行動について最大値を計算します。 *a'* 状態 *s'*).

これにより、状態 <strong>ベルマンの式</strong> を使ってQテーブルの値を計算できます。状態 *s*, で行動 *a*:

<img src="../../../../translated_images/ja/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

ここでγは、いわゆる <strong>割引率</strong> です。これは、将来の報酬に対して現在の報酬をどの程度重視するか、またはその逆をどの程度重視するかを決定します。

## 学習アルゴリズム

上記の式に基づいて、学習アルゴリズムの擬似コードを次のように記述できます。

* すべての状態と行動について、QテーブルQを同じ数値で初期化する
* 学習率α ← 1に設定する
* シミュレーションを何度も繰り返す
   1. ランダムな位置から開始する
   1. 次を繰り返す
        1. 行動を選択する *a* 状態 *s*
        2. 新しい状態に移動して行動を実行する *s'*
        3. ゲーム終了の条件に遭遇した場合、または合計報酬が小さすぎる場合は、シミュレーションを終了する  
        4. 報酬 *r* を新しい状態で計算する
        5. ベルマン方程式に従ってQ関数を更新する： *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. 合計報酬を更新し、αを減少させる。

## 活用と探索

上記のアルゴリズムでは、ステップ2.1で具体的にどのように行動を選択するかを指定していません。行動をランダムに選ぶ場合、環境をランダムに <strong>探索</strong> することになり、よく死ぬだけでなく、通常なら行かない場所まで探索してしまう可能性が高くなります。別の方法として、すでにわかっているQテーブルの値を <strong>活用</strong> し、最善の行動を選ぶことができます。つまり、 (Qテーブルの値がより高い) 状態 *s*. でその行動を選びます。ただし、これでは他の状態を探索できず、最適な解決策を見つけられない可能性があります。

したがって、探索と活用のバランスを取るのが最善の方法です。これは、状態 *s* での行動を、Qテーブルの値に比例する確率で選ぶことで実現できます。初めはQテーブルの値がすべて同じなので、ランダムな選択に相当します。しかし、環境について学習が進むにつれて、エージェントがときどき未探索の経路を選べるようにしながら、最適な経路をたどる可能性を高めていけます。

## Pythonでの実装

これで学習アルゴリズムを実装する準備ができました。その前に、Qテーブルの任意の数値を、対応する行動の確率ベクトルに変換する関数も必要です。

1. 関数を作成する `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    元のベクトルにいくつかの値を `eps` 加えます。これは、すべての要素が同じである初期状態で0による除算を避けるためです。

学習アルゴリズムを5000回の実験にわたって実行します。これは <strong>エポック</strong>: (コードブロック8)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

このアルゴリズムを実行すると、Qテーブルが更新され、各ステップでのさまざまな行動の魅力を示す値が設定されます。各マスに、望ましい移動方向を示すベクトルを描画すれば、Qテーブルを可視化できます。単純化のため、矢印の先端の代わりに小さな円を描きます。

<img src="../../../../translated_images/ja/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## 方策を確認する

Qテーブルには各状態における各行動の「魅力度」が示されているため、これを使って世界内で効率的な移動経路を定義するのは非常に簡単です。最も単純な場合は、Qテーブルの値が最も高い行動を選択できます。 (コードブロック9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> 上記のコードを何度か実行すると、ときどき「停止」してしまい、実行を中断するためにノートブックのSTOPボタンを押す必要があることに気づくかもしれません。これは、最適なQ値に関して2つの状態が互いを「指し示す」状況が起こり得るためです。その場合、エージェントはその2つの状態の間を延々と移動することになります。

## 🚀チャレンジ

> **タスク1:** 次の `walk` 関数を変更して、経路の最大長を一定のステップ数（たとえば100）に制限し、上記のコードがときどきその値を返すことを確認してください。 (たとえば100)、上記のコードがときどきこの値を返すことを確認してください。

> **タスク2:** 次の `walk` 関数を変更して、すでに訪れた場所には戻らないようにしてください。これにより `walk` がループするのを防げますが、それでもエージェントは、そこから抜け出せない場所に「閉じ込められる」ことがあります。

## 移動

より優れた移動方針は、学習中に使用したもの、つまり活用と探索を組み合わせた方針です。この方針では、Qテーブルの値に比例した確率で各行動を選択します。この戦略では、エージェントがすでに探索した位置に戻ることもありますが、以下のコードからわかるように、目的地までの平均経路長は非常に短くなります (なお、 `print_statistics` シミュレーションを100回実行します): (コードブロック10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

このコードを実行すると、以前よりもかなり短い平均経路長が得られるはずです。およそ3～6の範囲になります。

## 学習過程を調べる

これまで述べてきたように、学習過程とは、探索と、問題空間の構造について獲得した知識の活用とのバランスです。学習の結果、 (エージェントが目標までの短い経路を見つけられる能力) が向上したことを確認しましたが、学習過程における平均経路長の変化を観察するのも興味深いことです。

<img src="../../../../translated_images/ja/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

学習の内容は次のようにまとめられます。

- <strong>平均経路長が増加する</strong>. ここでは、まず平均経路長が増加していることがわかります。これはおそらく、環境について何も知らないうちは、水場やオオカミなどの悪い状態に陥りやすいためです。さらに学習が進み、この知識を使い始めると、より長く環境を探索できるようになりますが、リンゴの場所についてはまだ十分にわかっていません。

- <strong>学習が進むにつれて経路長が減少する</strong>. 十分に学習すると、エージェントは目標を達成しやすくなり、経路長が短くなり始めます。しかし、まだ探索を続けるため、最適な経路から外れて新しい選択肢を試すことが多く、経路は最適な長さよりも長くなります。

- <strong>経路長が急増する</strong>. このグラフからは、ある時点で経路長が急増したこともわかります。これはプロセスが確率的であること、また新しい値で上書きすることでQテーブルの係数が「損なわれる」ことがあることを示しています。理想的には、学習率を下げることで、これを最小限に抑えるべきです (たとえば、学習の終盤では、Qテーブルの値をわずかにしか調整しません).

全体として、学習過程の成功と質は、学習率、学習率の減衰率、割引率などのパラメーターに大きく左右されることを覚えておくことが重要です。これらはしばしば <strong>ハイパーパラメーター</strong>, と呼ばれ、 <strong>パラメーター</strong>, と区別されます。パラメーターは学習中に最適化するもので、 (たとえばQテーブルの係数が該当します)。最適なハイパーパラメーターの値を見つけるプロセスは、 <strong>ハイパーパラメーター最適化</strong>, と呼ばれ、これだけで独立したトピックとなるほど重要です。

## [講義後の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## 課題 
[より現実的な世界](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->