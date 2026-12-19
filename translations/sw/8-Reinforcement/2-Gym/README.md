# Kuteleza kwa CartPole

Tatizo ambalo tumekuwa tukitatua katika somo lililopita linaweza kuonekana kama tatizo la kuchezea tu, lisilofaa sana kwa hali halisi. Sivyo ilivyo, kwa sababu matatizo mengi ya ulimwengu halisi pia yana hali hii—ikiwemo kucheza Chess au Go. Yanafanana kwa sababu pia tuna ubao wenye sheria zilizowekwa na hali ya **thamani bainifu**.

## [Maswali ya kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Utangulizi

Katika somo hili tutatumia kanuni zilezile za Q-Learning kwenye tatizo lenye **hali endelevu**, yaani, hali inayowakilishwa na namba halisi moja au zaidi. Tutashughulikia tatizo lifuatalo:

> **Tatizo**: Ikiwa Peter anataka kumkimbia mbwa mwitu, anahitaji kuweza kusonga kwa kasi zaidi. Tutaona jinsi Peter anavyoweza kujifunza kuteleza kwenye barafu, hasa kudumisha usawa, kwa kutumia Q-Learning.

![Kutoroka kwa kishujaa!](../../../../translated_images/sw/escape.18862db9930337e3.webp)

> Peter na marafiki zake wabuni njia ya kumkimbia mbwa mwitu! Picha na [Jen Looper](https://twitter.com/jenlooper)

Tutatumia toleo lililorahisishwa la kudumisha usawa linalojulikana kama tatizo la **CartPole** . Katika ulimwengu wa cartpole, tuna kitelezeshi cha mlalo kinachoweza kusogea kushoto au kulia, na lengo ni kusawazisha nguzo wima juu ya kitelezeshi hicho.

<img alt="a cartpole" src="../../../../translated_images/sw/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Mahitaji ya awali

Katika somo hili, tutatumia **Gymnasium** (mrithi anayedumishwa wa OpenAI Gym ya zamani) kuiga **mazingira**. Unaweza kuendesha msimbo wa somo hili kwenye kompyuta yako (kwa mfano, kutoka Visual Studio Code au Jupyter Notebook), ambapo kuunda mazingira kwa kutumia `render_mode="human"` hufungua uigaji katika dirisha jipya. Unapoendesha bila kiolesura cha picha au katika mazingira ya wingu yasiyo na skrini, usitumie `render_mode` wakati wa mafunzo au tumia `render_mode="rgb_array"` kunasa fremu kama picha.

## Gymnasium

Katika somo lililopita, sheria za mchezo na hali zilifafanuliwa na `Board` darasa tulilolifafanua sisi wenyewe. Hapa tutatumia **mazingira ya uigaji**, yatakayoiga fizikia inayohusika na kusawazisha nguzo. Mojawapo ya maktaba maarufu zaidi za uigaji kwa ajili ya kufunza algoriti za uimarishaji wa ujifunzaji ni [Gymnasium](https://gymnasium.farama.org/), ambayo inadumishwa na [Farama Foundation](https://farama.org/). Kwa kutumia Gymnasium, tunaweza kuunda **mazingira**, mbalimbali kutoka kwa matatizo ya kawaida ya udhibiti kama CartPole hadi michezo ya Atari.

> **Dokezo**: Unaweza kuchunguza mazingira mengine ya kawaida ya udhibiti katika [nyaraka za Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Kwanza, tusakinishe Gymnasium (pamoja na `classic-control` kifurushi cha ziada cha uonyeshaji wa CartPole) na kuagiza maktaba zinazohitajika (kizuizi cha msimbo cha 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Zoezi - anzisha mazingira ya cartpole

Ili kushughulikia tatizo la kusawazisha cartpole, tunahitaji kuanzisha mazingira yanayolingana. Kila mazingira huhusishwa na:

- **Nafasi ya uchunguzi** inayofafanua muundo wa taarifa tunazopokea kutoka kwenye mazingira. Kwa tatizo la cartpole, tunapokea nafasi ya nguzo, kasi na thamani nyingine.

- **Nafasi ya vitendo** inayofafanua vitendo vinavyowezekana. Katika hali yetu, nafasi ya vitendo ni bainifu na ina vitendo viwili— **kushoto** na **kulia**. (kizuizi cha msimbo cha 2)

1. Ili kuanzisha mazingira katika dirisha la ndani la kuonyesha, pitisha `render_mode="human"` kwa `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Ili kuona jinsi mazingira yanavyofanya kazi, tuendeshe uigaji mfupi wa hatua 100. Katika kila hatua, tunatoa kimoja kati ya vitendo vinavyopaswa kufanywa—katika uigaji huu tunachagua tu kitendo bila mpangilio kutoka kwa `action_space`. 

1. Endesha msimbo ulio hapa chini uone matokeo yake. Kwa kuwa mazingira yaliundwa kwa kutumia `render_mode="human"`, Gymnasium huonyesha kila hatua kiotomatiki—hakuna haja ya kuita `env.render()` kwa mkono. Weka upya mazingira kila kipindi kinapoisha (`terminated or truncated`).

    ✅ Kumbuka kwamba ni vyema kuendesha msimbo huu kwenye usakinishaji wa Python wa ndani! (kizuizi cha msimbo cha 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Unapaswa kuona kitu kinachofanana na picha hii:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Wakati wa uigaji, tunahitaji kupata uchunguzi ili kuamua jinsi ya kutenda. Katika Gymnasium, `reset()` hurejesha `(observation, info)`, na `step()` hurejesha thamani tano: uchunguzi wa sasa, zawadi, `terminated` kiashirio (nguzo ilianguka au kigari kilitoka nje ya mipaka), `truncated` kiashirio (kipindi kilifikia kikomo cha juu cha idadi ya hatua), na `info` kamusi. Kipindi huisha ikiwa `terminated` au `truncated` ni `True`: (kizuizi cha msimbo cha 4)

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

    Utaona kitu kama hiki kwenye matokeo ya daftari:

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

    Vekta ya uchunguzi inayorejeshwa katika kila hatua ya uigaji ina thamani zifuatazo:
    - Nafasi ya kigari
    - Kasi ya kigari
    - Pembe ya nguzo
    - Kasi ya mzunguko wa nguzo

1. Pata thamani za chini na za juu za namba hizo: (kizuizi cha msimbo cha 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Unaweza pia kugundua kwamba thamani ya zawadi katika kila hatua ya uigaji huwa 1 kila mara. Hii ni kwa sababu lengo letu ni kudumu kwa muda mrefu iwezekanavyo, yaani, kuweka nguzo katika nafasi iliyo wima kiasi kwa muda mrefu zaidi.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Ubadilishaji wa hali kuwa thamani bainifu

Katika Q-Learning, tunahitaji kuunda Q-Table inayofafanua cha kufanya katika kila hali. Ili tuweze kufanya hivyo, hali inahitaji kuwa **bainifu**, kwa usahihi zaidi, inapaswa kuwa na idadi finiti ya thamani bainifu. Kwa hiyo, tunahitaji kwa namna fulani **kubainisha** uchunguzi wetu, kwa kuupangia seti finiti ya hali.

Kuna njia kadhaa za kufanya hivi:

- **Gawa katika vipande**. Ikiwa tunajua masafa ya thamani fulani, tunaweza kugawa masafa hayo katika idadi fulani ya **vipande**, kisha kubadilisha thamani hiyo kwa namba ya kipande ilimokuwa. Hili linaweza kufanywa kwa kutumia mbinu ya numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . Katika hali hii, tutajua kwa usahihi ukubwa wa hali, kwa sababu utategemea idadi ya vipande tutakavyochagua kwa ubainishaji wa thamani.
  
✅ Tunaweza kutumia uingiliaji wa mstari kuleta thamani ndani ya masafa fulani finiti (kwa mfano, kutoka -20 hadi 20), kisha kubadilisha namba kuwa namba kamili kwa kuzikaribisha. Hii hutupa udhibiti mdogo zaidi juu ya ukubwa wa hali, hasa ikiwa hatujui masafa halisi ya thamani za ingizo. Kwa mfano, katika hali yetu thamani 2 kati ya 4 hazina mipaka ya juu/au ya chini, jambo linaloweza kusababisha idadi isiyo na kikomo ya hali.

Katika mfano wetu, tutatumia njia ya pili. Kama utakavyoona baadaye, licha ya kutokuwa na mipaka ya juu/na ya chini iliyobainishwa, thamani hizo mara chache huwa nje ya masafa fulani finiti, kwa hiyo hali zenye thamani kali zitakuwa nadra sana.

1. Hii hapa kazi itakayochukua uchunguzi kutoka kwenye modeli yetu na kutoa tuple ya thamani 4 kamili: (kizuizi cha msimbo cha 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Tuchunguze pia mbinu nyingine ya ubainishaji kwa kutumia vipande: (kizuizi cha msimbo cha 7)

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

1. Sasa tuendeshe uigaji mfupi na kuchunguza thamani bainifu za mazingira. Jisikie huru kujaribu zote mbili: `discretize` na `discretize_bins` uone kama kuna tofauti.

    ✅ discretize_bins hurejesha namba ya kipande, ambayo huhesabiwa kuanzia 0. Kwa hiyo, kwa thamani za kigeu cha ingizo zilizo karibu na 0, hurejesha namba iliyo katikati ya masafa (10). Katika discretize, hatukujali masafa ya thamani za matokeo, tukiruhusu ziwe hasi, kwa hiyo thamani za hali hazihamishwi na 0 hulingana na 0. (kizuizi cha msimbo cha 8)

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

    ✅ Kwa kuwa hatutumii `render_mode`, uigaji huu huendeshwa chinichini bila kufungua dirisha, jambo linaloufanya uwe wa haraka zaidi. Pitisha `render_mode="human"` kwa `gym.make` ikiwa unataka kuutazama ukiendeshwa. Tutatumia hali hii ya chinichini wakati wa mzunguko wetu wa mafunzo ya Q-Learning.

## Muundo wa Q-Table

Katika somo letu lililopita, hali ilikuwa jozi rahisi ya namba kutoka 0 hadi 8, kwa hiyo ilikuwa rahisi kuwakilisha Q-Table kwa kutumia tensor ya numpy yenye umbo la 8x8x2. Tukitumia ubainishaji kwa vipande, ukubwa wa vekta ya hali yetu pia unajulikana, kwa hiyo tunaweza kutumia mbinu hiyo hiyo na kuwakilisha hali kwa safu yenye umbo la 20x20x10x10x2 (ambapo 2 ni ukubwa wa nafasi ya vitendo, na vipimo vya kwanza vinaonyesha idadi ya vipande tulivyochagua kutumia kwa kila kigezo katika nafasi ya uchunguzi).

Hata hivyo, wakati mwingine vipimo sahihi vya nafasi ya uchunguzi havijulikani. Kwa kutumia `discretize` , huenda tusijue kamwe kama hali yetu itabaki ndani ya mipaka fulani, kwa sababu baadhi ya thamani asilia hazina mipaka. Kwa hiyo, tutatumia mbinu tofauti kidogo na kuwakilisha Q-Table kwa kamusi. 

1. Tumia jozi ya *(hali,kitendo)* kama ufunguo wa kamusi, na thamani yake italingana na thamani ya ingizo la Q-Table. (kizuizi cha msimbo cha 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Hapa pia tunafafanua kazi `qvalues()`, inayorejesha orodha ya thamani za Q-Table za hali fulani, zinazolingana na vitendo vyote vinavyowezekana. Ikiwa ingizo halipo kwenye Q-Table, tutarejesha 0 kama thamani chaguomsingi.

## Tuanze Q-Learning

Sasa tuko tayari kumfundisha Peter kusawazisha!

1. Kwanza, tuweke baadhi ya vigezo vya juu: (kizuizi cha msimbo cha 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Hapa, `alpha` ni **kiwango cha ujifunzaji** kinachofafanua kiwango cha kurekebisha thamani za sasa za Q-Table katika kila hatua. Katika somo lililopita tulianza na 1, kisha tukapunguza `alpha` hadi thamani za chini wakati wa mafunzo. Katika mfano huu tutakiweka bila kubadilika kwa ajili ya urahisi tu, na unaweza kujaribu kurekebisha thamani za `alpha` baadaye.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Boresha algoriti

Pia tunaweza kuboresha algoriti yetu ya somo lililopita kwa njia mbili:

- **Kokotoa wastani wa jumla ya zawadi**, katika idadi fulani ya miigo. Tutachapisha maendeleo kila vipindi 5000 na kukokotoa wastani wa jumla ya zawadi katika kila kundi la vipindi 5000. Katika `CartPole-v1`ya Gymnasium, vipindi vinaweza kuwa na hadi hatua 500, na kizingiti cha zawadi kilichosajiliwa ni **475**.
  
- **Kokotoa matokeo ya juu zaidi ya wastani wa jumla**, `Qmax`, na tutahifadhi nakala ya Q-Table inayolingana na matokeo hayo (`Qbest`). Unapoendesha mafunzo utaona kwamba wakati mwingine wastani wa jumla huanza kushuka, nasi tunataka kuhifadhi thamani za Q-Table zinazolingana na modeli bora zaidi iliyopatikana wakati wa mafunzo.

1. Kusanya jumla ya zawadi zote za kila uigaji katika `rewards` vekta kwa ajili ya kuchora grafu baadaye. (kizuizi cha msimbo cha 11)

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

Mambo unayoweza kugundua kutokana na matokeo hayo:

- **Kulinganisha wastani wa mafunzo na kizingiti**. Wakati wa mafunzo bado tunachunguza kwa nasibu (`1 - epsilon` ya muda) na kukokotoa wastani katika vipindi 5000, kwa hiyo wastani wa mafunzo unaweza kuwa chini kuliko tathmini ya sera iliyojifunza kwa kuchagua kitendo chenye thamani kubwa zaidi. Ili kuthibitisha kama sera inafikia `CartPole-v1`kizingiti cha zawadi cha Gymnasium cha **475** (kati ya hatua 500 za juu kabisa), tathmini `Qbest` katika vipindi 100 huru bila uchunguzi.
  
- **Zawadi huanza kushuka**. Wakati mwingine zawadi huanza kushuka, ambayo ina maana kwamba tunaweza “kuharibu” thamani ambazo tayari zimejifunzwa kwenye Q-Table kwa kuweka zile zinazofanya hali kuwa mbaya zaidi.

Jambo hili huonekana wazi zaidi tukichora grafu ya maendeleo ya mafunzo.

## Kuchora Grafu ya Maendeleo ya Mafunzo

Wakati wa mafunzo, tulikusanya thamani ya jumla ya zawadi katika kila marudio na kuiweka kwenye `rewards` vekta. Hivi ndivyo inavyoonekana tunapoichora dhidi ya namba ya marudio:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![maendeleo ghafi](../../../../translated_images/sw/train_progress_raw.2adfdf2daea09c59.webp)

Kutokana na grafu hii, haiwezekani kubaini chochote, kwa sababu kutokana na asili ya mchakato wa mafunzo wa kistokastiki, urefu wa vipindi vya mafunzo hutofautiana sana. Ili kuelewa zaidi grafu hii, tunaweza kukokotoa **wastani unaoendelea** katika mfululizo wa majaribio, tuseme 100. Hili linaweza kufanywa kwa urahisi kwa kutumia `np.convolve`: (kizuizi cha msimbo 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![maendeleo ya mafunzo](../../../../translated_images/sw/train_progress_runav.c71694a8fa9ab359.webp)

## Kubadilisha vigezo vya hyperparameter

Ili kufanya ujifunzaji uwe thabiti zaidi, ni jambo la busara kurekebisha baadhi ya hyperparameter zetu wakati wa mafunzo. Hasa:

- **Kwa kiwango cha kujifunza**, `alpha`, tunaweza kuanza na thamani zilizo karibu na 1, kisha tuendelee kupunguza kigezo hicho. Kadiri muda unavyopita, tutapata thamani nzuri za uwezekano katika Q-Table, kwa hivyo tunapaswa kuzirekebisha kidogo, badala ya kuzifuta kabisa na kuzibadilisha kwa thamani mpya.

- **Ongeza epsilon**. Huenda tukataka kuongeza `epsilon` polepole, ili kuchunguza kidogo na kutumia zaidi. Pengine ni jambo la busara kuanza na thamani ndogo ya `epsilon`, kisha kuipandisha hadi karibu na 1.

> **Jukumu la 1**: Jaribu thamani mbalimbali za hyperparameter na uone kama unaweza kupata tuzo limbikizi kubwa zaidi. Unaweza kufikia umbali gani kutoka kwa `CartPole-v1` kizingiti cha tuzo cha 475 (kiwango cha juu ni 500)?

> **Jukumu la 2**: Tathmini sera yako iliyofunzwa (`Qbest`) katika vipindi 100 huru (uchunguzi ukiwa umezimwa) na uangalie kama wastani wa tuzo unafikia `CartPole-v1` kizingiti cha 475!

## Kuona matokeo yakifanya kazi

Ingekuwa jambo la kuvutia kuona jinsi modeli iliyofunzwa inavyotenda. Tuendeshe uigaji na tufuate mkakati uleule wa kuchagua kitendo tuliotumia wakati wa mafunzo, kwa kuchagua kulingana na usambazaji wa uwezekano katika Q-Table: (kizuizi cha msimbo 13)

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

Unapaswa kuona kitu kama hiki:

![gari la cartpole linalosawazika](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Changamoto

> **Jukumu la 3**: Hapa, tulikuwa tunatumia nakala ya mwisho ya Q-Table, ambayo huenda isiwe bora zaidi. Kumbuka kwamba tulihifadhi Q-Table iliyofanya vizuri zaidi katika `Qbest` kigezo! Jaribu mfano huohuo kwa kutumia Q-Table iliyofanya vizuri zaidi, kwa kunakili `Qbest` kwenda kwenye `Q` kisha uone kama unatambua tofauti.

> **Jukumu la 4**: Hapa hatukuchagua kitendo bora zaidi katika kila hatua, bali tulichagua kwa kufuata usambazaji wa uwezekano husika. Je, ingekuwa bora zaidi kuchagua kila mara kitendo bora zaidi, chenye thamani ya juu zaidi katika Q-Table? Hili linaweza kufanywa kwa kutumia `np.argmax` kitendaji cha kubaini nambari ya kitendo inayolingana na thamani ya juu zaidi katika Q-Table. Tekeleza mkakati huu na uone kama unaboresha usawazishaji.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Kazi ya nyumbani
[Fundisha Mountain Car](assignment.md)

## Hitimisho

Sasa tumejifunza jinsi ya kufundisha mawakala ili wafikie matokeo mazuri kwa kuwapa tu kitendakazi cha tuzo kinachofafanua hali inayotakiwa ya mchezo, na kwa kuwapa fursa ya kuchunguza kwa akili nafasi ya utafutaji. Tumefaulu kutumia algoriti ya Q-Learning katika mazingira ya hali bainifu na endelevu, lakini yenye vitendo bainifu.

Ni muhimu pia kujifunza hali ambapo hali ya kitendo nayo ni endelevu, na wakati nafasi ya uchunguzi ni changamano zaidi, kama vile picha ya skrini ya mchezo wa Atari. Katika matatizo hayo mara nyingi tunahitaji kutumia mbinu za ujifunzaji wa mashine zenye nguvu zaidi, kama vile mitandao ya neva, ili kupata matokeo mazuri. Mada hizo za kina zaidi zitashughulikiwa katika kozi yetu ijayo ya AI ya kiwango cha juu zaidi.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->