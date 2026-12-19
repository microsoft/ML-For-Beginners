# カートポール・スケーティング

前のレッスンで解いてきた問題は、おもちゃのような問題で、現実のシナリオにはあまり応用できないように思えるかもしれません。しかし、そうではありません。チェスや囲碁など、現実世界の多くの問題にも同じシナリオが当てはまります。これらが似ているのは、盤面と定められたルール、そして <strong>離散状態</strong>.

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## はじめに

このレッスンでは、同じQ-Learningの原則を、次のような問題に適用します。 <strong>連続状態</strong>, つまり、1つ以上の実数で表される状態です。ここでは、次の問題に取り組みます。

> <strong>問題</strong>: Peterがオオカミから逃げるには、より速く移動できる必要があります。Q-Learningを使って、特にバランスを保つためのスケートの方法をPeterが学習する様子を見ていきます。

![大脱走!](../../../../translated_images/ja/escape.18862db9930337e3.webp)

> Peterと仲間たちは、オオカミから逃れるために工夫します! 画像提供： [Jen Looper](https://twitter.com/jenlooper)

ここでは、バランスを取る問題を簡略化したものとして、 <strong>カートポール</strong> 問題を扱います。カートポールの世界では、左右に動く水平な台車があり、その上に垂直な棒を立ててバランスを保つことが目標です。

<img alt="a cartpole" src="../../../../translated_images/ja/cartpole.b5609cc0494a14f7.webp" width="200"/>

## 前提条件

このレッスンでは、 **Gymnasium** (以前のOpenAI Gymを引き継いで保守されているライブラリ) さまざまな <strong>環境</strong>. このレッスンのコードはローカルで実行できます (たとえば、Visual Studio CodeやJupyter Notebookから)その場合、 `render_mode="human"` を使うとシミュレーションが新しいウィンドウで開きます。ディスプレイのないヘッドレス環境やクラウド環境で実行する場合は、学習中に `render_mode` を省略するか、 `render_mode="rgb_array"` を使ってフレームを画像として保存してください。

## Gymnasium

前のレッスンでは、ゲームのルールと状態は、 `Board` クラスで定義しました。ここでは専用の <strong>シミュレーション環境</strong>, を使って、バランス棒の物理現象をシミュレートします。強化学習アルゴリズムの学習に広く使われているシミュレーションライブラリの1つが、 [Gymnasium](https://gymnasium.farama.org/)です。これは [Farama Foundation](https://farama.org/)によって保守されています。Gymnasiumを使うと、次のようなさまざまな <strong>環境</strong>, を作成できます。CartPoleなどの古典的制御問題から、Atariゲームまで対応しています。

> <strong>注</strong>: ほかの古典的制御環境については、 [Gymnasiumのドキュメント](https://gymnasium.farama.org/environments/classic_control/).

まず、Gymnasiumをインストールしましょう (これには `classic-control` CartPoleの描画用追加パッケージも含まれます) 続いて、必要なライブラリをインポートします (コードブロック1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## 演習 — カートポール環境を初期化する

カートポールのバランス問題を扱うには、対応する環境を初期化する必要があります。各環境には、次のものが設定されています。

- <strong>観測空間</strong> これは環境から受け取る情報の構造を定義します。カートポール問題では、棒の位置や速度などの値を受け取ります。

- <strong>行動空間</strong> これは可能な行動を定義します。この場合、行動空間は離散的で、2つの行動、つまり <strong>左</strong> と <strong>右</strong>. (コードブロック2)

1. ローカルの表示ウィンドウを使って環境を初期化するには、 `render_mode="human"` を渡します `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

環境の動作を確認するため、100ステップの短いシミュレーションを実行してみましょう。各ステップでは、実行する行動を1つ指定します。このシミュレーションでは、 `action_space`. 

1. 以下のコードを実行して、どのような結果になるか確認してください。環境は `render_mode="human"`を指定して作成されているため、Gymnasiumが各ステップを自動的に描画します。そのため、 `env.render()` を手動で呼び出す必要はありません。エピソードが終了したら、環境をリセットしてください (`terminated or truncated`).

    ✅ このコードは、ローカルにインストールしたPythonで実行することをおすすめします! (コードブロック3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    次の画像のような結果が表示されるはずです。

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. シミュレーション中は、行動を決定するために観測値を取得する必要があります。Gymnasiumでは、 `reset()` が返し、 `(observation, info)`は `step()` 現在の観測値、報酬、 `terminated` フラグ (棒が倒れた場合、または台車が範囲外に出た場合)、もう1つの `truncated` フラグ (エピソードが最大ステップ数に達した場合)、そして `info` 辞書を返します。次のいずれかが `terminated` または `truncated` であれば、エピソードは終了します。 `True`: (コードブロック4)

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"{obs} -> {rew}")

    env.close()
    ```

    ノートブックの出力には、次のようなものが表示されます。

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    シミュレーションの各ステップで返される観測ベクトルには、次の値が含まれています。
    - 台車の位置
    - 台車の速度
    - 棒の角度
    - 棒の回転速度

1. これらの値の最小値と最大値を取得します。 (コードブロック5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    また、シミュレーションの各ステップで報酬値が常に1であることにも気づくでしょう。これは、できるだけ長く生き残る、つまり棒をできるだけ長い時間、ほぼ垂直な状態に保つことが目標だからです。

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## 状態の離散化

Q-Learningでは、各状態で何をすべきかを定義するQテーブルを作成する必要があります。そのためには、状態を <strong>離散的</strong>, にする必要があります。より正確には、有限個の離散値を含む必要があります。そのため、観測値を何らかの方法で **離散化し、** 有限個の状態の集合に対応付ける必要があります。

これを行う方法はいくつかあります。

- <strong>ビンに分割する</strong>. ある値の区間がわかっている場合、その区間を複数の <strong>ビン</strong>, に分割し、値をその値が属するビンの番号に置き換えられます。これはnumpyの [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) メソッドで実行できます。この場合、状態のサイズは離散化に選んだビンの数によって決まるため、正確に把握できます。
  
✅ 線形補間を使って値を有限の区間に収めることもできます (たとえば、-20から20までの範囲に)してから、数値を丸めて整数に変換できます。この方法では、特に入力値の正確な範囲がわからない場合、状態のサイズをあまり制御できません。たとえば、この場合は4つの値のうち2つに上限も/下限もないため、状態の数が無限になる可能性があります。

この例では、2つ目の方法を使います。後でわかるように、上限と/下限が定義されていない値も、実際には特定の有限範囲を超えることはまれです。そのため、極端な値を持つ状態はほとんど発生しません。

1. モデルの観測値を受け取り、4つの整数値からなるタプルを生成する関数を定義します。 (コードブロック6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. ビンを使った別の離散化方法も見てみましょう。 (コードブロック7)

    ```python
    def create_bins(i, num):
        return np.arange(num + 1) * (i[1] - i[0]) / num + i[0]

    print("Sample bins for interval (-5,5) with 10 bins\n", create_bins((-5, 5), 10))

    ints = [(-5, 5), (-2, 2), (-0.5, 0.5), (-2, 2)]  # intervals of values for each parameter
    nbins = [20, 20, 10, 10]  # number of bins for each parameter
    bins = [create_bins(ints[i], nbins[i]) for i in range(4)]

    def discretize_bins(x):
        return tuple(int(np.digitize(x[i], bins[i])) for i in range(4))
    ```

1. それでは、短いシミュレーションを実行して、環境の離散化された値を確認しましょう。 `discretize` と `discretize_bins` の両方を試して、違いがあるか確かめてください。

    ✅ discretize_bins はビン番号を返します。番号は0から始まるため、入力変数が0付近の値の場合、区間の中央にあたる番号が返されます (10)。discretizeでは出力値の範囲を気にせず、負の値も許容しました。そのため、状態の値はシフトされず、0は0に対応します。 (コードブロック8)

    ```python
    env = gym.make("CartPole-v1")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        # print(discretize_bins(obs))
        print(discretize(obs))

    env.close()
    ```

    ✅ `render_mode`を省略しているため、このシミュレーションはウィンドウを開かずにバックグラウンドでヘッドレス実行され、かなり高速になります。 `render_mode="human"` を渡すと、 `gym.make` 実行の様子を確認できます。Q-Learningの学習ループでは、このヘッドレスモードを使います。

## Qテーブルの構造

前のレッスンでは、状態は0から8までの単純な数値のペアだったため、Qテーブルを形状8x8x2のnumpyテンソルで表すのが便利でした。ビンによる離散化を使う場合も状態ベクトルのサイズがわかっているため、同じ方法で状態を形状20x20x10x10x2の配列として表せます (ここで、2は行動空間の次元数であり、最初の次元は観測空間の各パラメーターに対して選択したビンの数に対応します).

ただし、観測空間の正確な次元がわからないこともあります。 `discretize` 関数の場合、元の値の一部に範囲制限がないため、状態が特定の範囲内に収まるとは限りません。そのため、少し異なる方法を使い、Qテーブルを辞書で表します。 

1. ペアを *(状態、行動)* 辞書のキーとして使い、その値をQテーブルのエントリー値にします。 (コードブロック9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    ここでは関数も定義しています `qvalues()`。この関数は、指定した状態について、すべての可能な行動に対応するQテーブル値のリストを返します。エントリーがQテーブルに存在しない場合は、デフォルト値として0を返します。

## Q-Learningを始めましょう

これでPeterにバランスの取り方を教える準備ができました!

1. まず、いくつかのハイパーパラメーターを設定します。 (コードブロック10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    ここで、 `alpha` は <strong>学習率</strong> です。これは、各ステップでQテーブルの現在の値をどの程度更新するかを定義します。前のレッスンでは1から始めて、その後、学習中に `alpha` を小さくしました。この例では簡単にするため、一定に保ちます。あとで `alpha` の値を調整して試すこともできます。

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### アルゴリズムの改善

前のレッスンのアルゴリズムには、次の2つの改善を加えることができます。

- <strong>累積報酬の平均を計算する</strong>, 複数回のシミュレーションにわたって計算します。5000エピソードごとに進捗を表示し、各5000エピソードの区間で累積報酬の平均を求めます。Gymnasiumの `CartPole-v1`では、エピソードは最大500ステップまで実行でき、登録済みの報酬しきい値は **475**.
  
- <strong>累積報酬の平均の最大値を計算する</strong>, `Qmax`とともに、その結果に対応するQテーブルのコピーを保存します (`Qbest`)。学習を実行すると、累積報酬の平均が下がり始めることがあります。学習中に確認した最良のモデルに対応するQテーブルの値を保持したいので、その値を保存します。

1. 各シミュレーションの累積報酬をすべて、 `rewards` ベクトルに収集して、後でプロットします。 (コードブロック11)

    ```python
    def probs(v, eps=1e-4):
        v = v - v.min() + eps
        v = v / v.sum()
        return v

    env = gym.make("CartPole-v1")
    Qmax = 0
    Qbest = {}
    cum_rewards = []
    rewards = []

    for epoch in range(100000):
        obs, info = env.reset()
        terminated = False
        truncated = False
        cum_reward = 0

        # == do the simulation ==
        while not (terminated or truncated):
            s = discretize(obs)
            if random.random() < epsilon:
                # exploitation - choose an action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions, weights=v)[0]
            else:
                # exploration - choose a random action
                a = random.choice(actions)

            obs, rew, terminated, truncated, info = env.step(a)
            cum_reward += rew
            ns = discretize(obs)
            future_q = 0 if terminated else max(qvalues(ns))
            Q[(s, a)] = (1 - alpha) * Q.get((s, a), 0) + alpha * (rew + gamma * future_q)

        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)

        # == Periodically print results and calculate average reward ==
        if (epoch + 1) % 5000 == 0:
            avg_reward = np.mean(cum_rewards)
            print(f"{epoch + 1}: {avg_reward:.2f}, alpha={alpha}, epsilon={epsilon}")
            if avg_reward > Qmax:
                Qmax = avg_reward
                Qbest = Q.copy()
            cum_rewards = []

    env.close()
    ```

これらの結果からわかることは次のとおりです。

- <strong>学習時の平均値としきい値を比較する</strong>. 学習中も、 (`1 - epsilon` の割合でランダムな探索を行います) また、5000エピソードの平均を取るため、学習時の平均報酬は、学習済みポリシーを貪欲に評価した場合より低くなることがあります。ポリシーが `CartPole-v1`の報酬しきい値 **475** (（最大500ステップ中）に達するかどうかを確認するには、)探索を行わずに、 `Qbest` 100回の独立したエピソードで評価します。
  
- <strong>報酬が下がり始める</strong>. 報酬が下がり始めることがあります。これは、Qテーブルにすでに学習済みの値を、状況を悪化させる値で「壊して」しまう可能性があることを意味します。

学習の進捗をプロットすると、この傾向がよりはっきりと見えます。

## 学習の進捗をプロットする

学習中、各イテレーションの累積報酬値を `rewards` ベクトルに収集しました。これをイテレーション番号に対してプロットすると、次のようになります。

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![生の進捗](../../../../translated_images/ja/train_progress_raw.2adfdf2daea09c59.webp)

このグラフをより理解しやすくするために、たとえば100回の実験にわたる値を <strong>移動平均</strong> として計算できます。これは `np.convolve`: (コードブロック12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![学習の進捗](../../../../translated_images/ja/train_progress_runav.c71694a8fa9ab359.webp)

## ハイパーパラメーターの調整

学習をより安定させるため、学習中にいくつかのハイパーパラメーターを調整するのが適切です。特に、次のようにします。

- <strong>学習率については</strong>, `alpha`、1に近い値から始め、その後パラメーターを徐々に小さくしていくとよいでしょう。時間が経つにつれてQテーブル内の確率値が適切になっていくため、新しい値で完全に上書きするのではなく、少しずつ調整していくべきです。

- <strong>イプシロンを増やす</strong>. を `epsilon` 徐々に増やして、探索を減らし、活用を増やしていくとよいでしょう。おそらく、 `epsilon`低い値から始めて、ほぼ1まで上げていくのが適切です。

> **課題1**: ハイパーパラメーターの値をいろいろ試して、累積報酬をより高くできるか確認しましょう。最大で `CartPole-v1` 報酬しきい値475 (最大500)?

> **課題2**: 学習済みポリシーを (`Qbest`) 独立した100エピソードにわたって (探索を無効にして) 評価し、平均報酬が `CartPole-v1` しきい値475!

## 結果を実際に確認する

学習済みモデルが実際にどのように動作するかを見ると興味深いでしょう。シミュレーションを実行し、学習中と同じ行動選択戦略を使って、Qテーブルの確率分布に従ってサンプリングしてみましょう。 (コードブロック13)

```python
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    s = discretize(obs)
    v = probs(np.array(qvalues(s)))
    a = random.choices(actions, weights=v)[0]
    obs, _, terminated, truncated, info = env.step(a)

env.close()
```

次のような結果が表示されるはずです。

![バランスを取るカートポール](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀チャレンジ

> **課題3**: ここではQテーブルの最終コピーを使用しましたが、それが最良とは限りません。最も高い性能を示したQテーブルを `Qbest` 変数! に保存したことを思い出してください。最も高い性能を示したQテーブルを `Qbest` にコピーして `Q` 同じ例を試し、違いに気づくか確認しましょう。

> **課題4**: ここでは各ステップで最良の行動を選ぶのではなく、対応する確率分布に従ってサンプリングしていました。Qテーブルの値が最も高い行動を常に選択したほうがよいでしょうか。これは、 `np.argmax` 関数を使って、Qテーブルの値が最も高い行動に対応する番号を調べることで実現できます。この戦略を実装し、バランスの改善につながるか確認しましょう。

## [講義後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## 課題
[Mountain Carを学習させる](assignment.md)

## まとめ

ゲームの望ましい状態を定義する報酬関数を与え、探索空間を賢く探索できる機会を与えるだけで、エージェントに良い結果を達成させる方法を学びました。離散環境と連続環境の両方で、行動が離散的な場合にQ学習アルゴリズムをうまく適用できました。

行動の状態も連続的で、Atariゲーム画面の画像のように観測空間がはるかに複雑な状況についても学ぶことが重要です。こうした問題で良い結果を得るには、ニューラルネットワークなど、より強力な機械学習手法を使う必要があることがよくあります。こうしたさらに高度なトピックは、今後開講する上級AIコースで扱います。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->