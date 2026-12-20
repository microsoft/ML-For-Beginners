# Pag-skate ng CartPole

Maaaring magmukhang larong-laruan at hindi talaga naaangkop sa mga totoong sitwasyon ang problemang nilulutas natin sa nakaraang aralin. Hindi ito totoo, dahil marami ring problema sa totoong mundo ang may ganitong sitwasyon—kabilang ang paglalaro ng Chess o Go. Magkakatulad ang mga ito dahil mayroon din tayong board na may mga itinakdang tuntunin at **diskretong estado**.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Panimula

Sa araling ito, ilalapat natin ang parehong mga prinsipyo ng Q-Learning sa isang problemang may **tuloy-tuloy na estado**, ibig sabihin, estadong inilalarawan ng isa o higit pang tunay na numero. Tatalakayin natin ang sumusunod na problema:

> **Problema**: Kung nais makatakas ni Peter mula sa lobo, kailangan niyang makakilos nang mas mabilis. Aalamin natin kung paano matututong mag-skate si Peter, lalo na kung paano mapanatili ang balanse, gamit ang Q-Learning.

![Ang Dakilang Pagtakas!](../../../../translated_images/tl/escape.18862db9930337e3.webp)

> Nag-isip ng malikhaing paraan si Peter at ang kanyang mga kaibigan para makatakas sa lobo! Larawan ni [Jen Looper](https://twitter.com/jenlooper)

Gagamit tayo ng pinasimpleng bersyon ng pagpapanatili ng balanse na kilala bilang **CartPole** na problema. Sa mundo ng cartpole, mayroon tayong pahalang na slider na maaaring gumalaw pakaliwa o pakanan, at ang layunin ay panatilihing nakabalanse ang patayong poste sa ibabaw ng slider.

<img alt="a cartpole" src="../../../../translated_images/tl/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Mga Kailangan

Sa araling ito, gagamitin natin ang **Gymnasium** (na pinananatili at pumalit sa lumang OpenAI Gym) para gayahin ang iba't ibang **environment**. Maaari mong patakbuhin nang lokal ang code ng araling ito (halimbawa, mula sa Visual Studio Code o Jupyter Notebook), kung saan bubuksan ng paggawa ng environment gamit ang `render_mode="human"` ang simulation sa bagong window. Kapag tumatakbo ito sa headless o cloud environment na walang display, huwag isama ang `render_mode` habang nagsasanay, o gamitin ang `render_mode="rgb_array"` para makuha ang mga frame bilang mga larawan.

## Gymnasium

Sa nakaraang aralin, ang mga tuntunin ng laro at ang estado ay tinukoy ng `Board` klaseng tayo mismo ang nagtakda. Dito, gagamit tayo ng espesyal na **environment ng simulation**, na gagaya sa pisika sa likod ng poste na binabalanse. Isa sa mga pinakasikat na library ng simulation para magsanay ng mga algorithm ng reinforcement learning ay ang [Gymnasium](https://gymnasium.farama.org/), na pinananatili ng [Farama Foundation](https://farama.org/). Gamit ang Gymnasium, makakagawa tayo ng iba't ibang **environment**, mula sa mga klasikong problema sa control gaya ng CartPole hanggang sa mga laro sa Atari.

> **Paalala**: Maaari mong tuklasin ang iba pang klasikong environment ng control sa [dokumentasyon ng Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Una, i-install natin ang Gymnasium (kasama ang `classic-control` dagdag para sa pag-render ng CartPole) at i-import ang mga kinakailangang library (code block 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Ehersisyo - pagsisimula ng cartpole environment

Para gumawa ng problema sa pagbabalanse ng cartpole, kailangan nating simulan ang katumbas nitong environment. May kaugnay na:

- **Espasyo ng obserbasyon** na tumutukoy sa estruktura ng impormasyong natatanggap natin mula sa environment. Para sa problema ng cartpole, natatanggap natin ang posisyon ng poste, bilis nito, at ilang iba pang halaga.

- **Espasyo ng aksyon** na tumutukoy sa mga posibleng aksyon. Sa kaso natin, diskreto ang espasyo ng aksyon at binubuo ito ng dalawang aksyon— **pakaliwa** at **pakanan**. (code block 2)

1. Para simulan ang environment gamit ang lokal na display window, ipasa ang `render_mode="human"` sa `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Para makita kung paano gumagana ang environment, magpatakbo tayo ng maikling simulation na may 100 hakbang. Sa bawat hakbang, nagbibigay tayo ng isa sa mga aksyong gagawin—sa simulation na ito, basta na lang tayo random na pumipili ng aksyon mula sa `action_space`. 

1. Patakbuhin ang code sa ibaba at tingnan ang kalalabasan. Dahil ginawa ang environment gamit ang `render_mode="human"`, awtomatikong niro-render ng Gymnasium ang bawat hakbang—hindi na kailangang tawagin ang `env.render()` nang mano-mano. I-reset ang environment tuwing matatapos ang isang episode (`terminated or truncated`).

    ✅ Tandaan na mas mainam patakbuhin ang code na ito sa lokal na instalasyon ng Python! (code block 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Dapat ay may makita kang katulad ng larawang ito:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Sa panahon ng simulation, kailangan nating kumuha ng mga obserbasyon para makapagpasya kung paano kikilos. Sa Gymnasium, `reset()` ibinabalik `(observation, info)`at `step()` ibinabalik ang limang halaga: mga kasalukuyang obserbasyon, reward, isang `terminated` bandila (nahulog ang poste o lumabas ang cart sa mga hangganan), isang `truncated` bandila (umabot ang episode sa pinakamataas na limitasyon ng hakbang), at isang `info` diksyunaryo. Natatapos ang episode kapag alinman sa `terminated` o `truncated` ay `True`: (code block 4)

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

    May makikita kang ganito sa output ng notebook:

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

    Naglalaman ang vector ng obserbasyon na ibinabalik sa bawat hakbang ng simulation ng mga sumusunod na halaga:
    - Posisyon ng cart
    - Bilis ng cart
    - Anggulo ng poste
    - Bilis ng pag-ikot ng poste

1. Kunin ang pinakamababa at pinakamataas na halaga ng mga numerong iyon: (code block 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Mapapansin mo rin na laging 1 ang reward sa bawat hakbang ng simulation. Ito ay dahil layunin nating manatiling buhay hangga't maaari, ibig sabihin, panatilihing halos patayo ang poste sa pinakamahabang panahong posible.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Pagdidiskreto ng estado

Sa Q-Learning, kailangan nating gumawa ng Q-Table na tumutukoy kung ano ang gagawin sa bawat estado. Para magawa ito, kailangang maging **diskreto**, ang estado; mas tiyak, dapat itong maglaman ng may hangganang bilang ng mga diskretong halaga. Kaya kailangan nating kahit paano ay **diskretuhin** ang ating mga obserbasyon, at imapa ang mga ito sa may hangganang hanay ng mga estado.

May ilang paraan para gawin ito:

- **Hatiin sa mga bin**. Kung alam natin ang pagitan ng isang halaga, maaari nating hatiin ang pagitan na ito sa ilang **bin**, at palitan ang halaga ng numero ng bin na kinabibilangan nito. Magagawa ito gamit ang paraang numpy na [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . Sa ganitong paraan, malalaman natin nang eksakto ang laki ng estado dahil nakadepende ito sa bilang ng mga bin na pipiliin natin para sa pagdidiskreto.
  
✅ Maaari tayong gumamit ng linear interpolation para dalhin ang mga halaga sa isang may hangganang pagitan (halimbawa, mula -20 hanggang 20), at pagkatapos ay gawing integer ang mga numero sa pamamagitan ng pag-round. Mas kaunti ang kontrol natin sa laki ng estado sa ganitong paraan, lalo na kung hindi natin alam ang eksaktong saklaw ng mga input value. Halimbawa, sa kaso natin, walang itaas na/o ibabang hangganan ang mga halaga ng 2 sa 4 na value, kaya maaaring magkaroon ng walang-hanggang bilang ng mga estado.

Sa halimbawa natin, gagamitin natin ang ikalawang paraan. Gaya ng mapapansin mo mamaya, bagama't walang tinukoy na itaas na/o ibabang hangganan, bihirang lumabas sa ilang may hangganang pagitan ang mga halagang ito, kaya napakabihira ng mga estado na may sukdulang halaga.

1. Narito ang function na kukuha ng obserbasyon mula sa ating modelo at gagawa ng tuple na may 4 na integer value: (code block 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Tuklasin din natin ang isa pang paraan ng pagdidiskreto gamit ang mga bin: (code block 7)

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

1. Magpatakbo tayo ngayon ng maikling simulation at obserbahan ang mga diskretong halaga ng environment. Subukan ang parehong `discretize` at `discretize_bins` at tingnan kung may pagkakaiba.

    ✅ discretize_bins ibinabalik ang numero ng bin, na nagsisimula sa 0. Kaya para sa mga input value na malapit sa 0, ibinabalik nito ang numerong nasa gitna ng pagitan (10). Sa discretize, hindi natin nilimitahan ang saklaw ng mga output value at pinayagan natin silang maging negatibo, kaya hindi inilipat ang mga halaga ng estado, at tumutugma ang 0 sa 0. (code block 8)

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

    ✅ Dahil hindi natin isinama ang `render_mode`, tumatakbo ang simulation na ito sa background nang walang graphical interface at hindi nagbubukas ng window, kaya mas mabilis ito. Ipasa ang `render_mode="human"` sa `gym.make` kung gusto mong panoorin itong tumakbo. Gagamitin natin ang headless mode na ito sa loop ng pagsasanay ng Q-Learning.

## Istruktura ng Q-Table

Sa nakaraang aralin, simpleng pares ng mga numero mula 0 hanggang 8 ang estado, kaya madaling katawanin ang Q-Table bilang numpy tensor na may hugis na 8x8x2. Kung gagamit tayo ng pagdidiskreto gamit ang mga bin, alam din ang laki ng vector ng estado natin, kaya magagamit natin ang parehong paraan at kakatawanin ang estado bilang array na may hugis na 20x20x10x10x2 (dito, ang 2 ang dimensyon ng espasyo ng aksyon, at tumutugma ang mga unang dimensyon sa bilang ng mga bin na pinili nating gamitin para sa bawat parameter sa espasyo ng obserbasyon).

Gayunman, kung minsan ay hindi alam ang mga eksaktong dimensyon ng espasyo ng obserbasyon. Sa kaso ng `discretize` function, maaaring hindi natin matiyak kung mananatili sa loob ng ilang limitasyon ang ating estado, dahil walang hangganan ang ilan sa mga orihinal na halaga. Kaya gagamit tayo ng bahagyang naiibang paraan at kakatawanin ang Q-Table bilang diksyunaryo. 

1. Gamitin ang pares na *(estado,aksyon)* bilang susi ng diksyunaryo, at ang halaga naman ang magiging katumbas ng entry sa Q-Table. (code block 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Dito rin tayo magtatakda ng function na `qvalues()`, na nagbabalik ng listahan ng mga halaga sa Q-Table para sa isang partikular na estado, na tumutugma sa lahat ng posibleng aksyon. Kung wala ang entry sa Q-Table, 0 ang ibabalik natin bilang default.

## Simulan natin ang Q-Learning

Handa na tayong turuang magbalanse si Peter!!

1. Una, magtakda muna tayo ng ilang hyperparameter: (code block 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Dito, `alpha` ang **learning rate** na tumutukoy kung gaano kalaki ang iaangkop natin sa kasalukuyang mga halaga ng Q-Table sa bawat hakbang. Sa nakaraang aralin, nagsimula tayo sa 1, at pagkatapos ay binawasan ang `alpha` hanggang sa mas mabababang halaga habang nagsasanay. Sa halimbawang ito, pananatilihin natin itong pare-pareho para mas simple, at maaari mong subukang baguhin ang mga halaga ng `alpha` sa susunod.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Pagpapahusay sa algorithm

Maaari rin tayong gumawa ng dalawang pagpapahusay sa algorithm natin mula sa nakaraang aralin:

- **Kalkulahin ang karaniwang pinagsama-samang reward**, sa ilang simulation. Ipi-print natin ang progreso kada 5000 episode at kukunin ang karaniwang pinagsama-samang reward sa bawat saklaw na 5000 episode. Sa `CartPole-v1`ng Gymnasium, maaaring umabot sa 500 hakbang ang mga episode, at **475**.
  
- **Kalkulahin ang pinakamataas na karaniwang pinagsama-samang resulta**, `Qmax`, at magtatabi tayo ng kopya ng Q-Table na tumutugma sa resultang iyon (`Qbest`). Kapag pinatakbo mo ang pagsasanay, mapapansin mong minsan ay nagsisimulang bumaba ang karaniwang pinagsama-samang resulta, kaya gusto nating panatilihin ang mga halaga ng Q-Table na tumutugma sa pinakamahusay na modelong nakita habang nagsasanay.

1. Kolektahin ang lahat ng pinagsama-samang reward sa bawat simulation sa `rewards` vector para magamit sa pag-plot sa susunod. (code block 11)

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

Narito ang maaari mong mapansin sa mga resultang iyon:

- **Paghahambing ng mga karaniwang resulta ng pagsasanay sa hangganan**. Habang nagsasanay, patuloy tayong nagsasagawa ng random na paggalugad (`1 - epsilon` ng mga pagkakataon) at kinukuha ang karaniwan sa 5000 episode, kaya maaaring mas mababa ang mga karaniwang resulta ng pagsasanay kaysa sa pagtatasa sa natutuhang policy nang sakim. Para tingnan kung naaabot ng policy ang `CartPole-v1`na hangganan ng reward na **475** (mula sa pinakamataas na 500 hakbang), tasahin ang `Qbest` sa 100 magkakahiwalay na episode nang walang paggalugad.
  
- **Nagsisimulang bumaba ang reward**. Minsan ay nagsisimulang bumaba ang reward, na nangangahulugang maaari nating “sirain” ang mga natutuhan nang halaga sa Q-Table at palitan ang mga ito ng mga halagang nagpapalala sa sitwasyon.

Mas malinaw na makikita ang obserbasyong ito kapag iginuhit natin ang progreso ng pagsasanay.

## Pag-plot sa Progreso ng Pagsasanay

Habang nagsasanay, kinolekta natin sa `rewards` vector ang pinagsama-samang halaga ng reward sa bawat pag-ulit. Ganito ang hitsura nito kapag iginuhit natin ito laban sa bilang ng pag-ulit:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![hilaw na progreso](../../../../translated_images/tl/train_progress_raw.2adfdf2daea09c59.webp)

Mula sa graph na ito, wala tayong mahihinuha, dahil sa katangian ng stochastic na proseso ng pagsasanay, malaki ang pagkakaiba-iba ng haba ng mga sesyon ng pagsasanay. Upang mas maunawaan ang graph na ito, makakalkula natin ang **running average** sa sunod-sunod na mga eksperimento, halimbawa, 100. Madali itong magagawa gamit ang `np.convolve`: (code block 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![pag-usad ng pagsasanay](../../../../translated_images/tl/train_progress_runav.c71694a8fa9ab359.webp)

## Pagbabago ng mga hyperparameter

Upang maging mas matatag ang pagkatuto, makabubuting isaayos ang ilan sa ating mga hyperparameter habang nagsasanay. Partikular na:

- **Para sa learning rate**, `alpha`, maaari tayong magsimula sa mga halagang malapit sa 1, at pagkatapos ay patuloy na bawasan ang parameter. Sa paglipas ng panahon, makakakuha tayo ng magagandang halaga ng probability sa Q-Table, kaya dapat natin itong isaayos nang bahagya sa halip na lubusang palitan ng mga bagong halaga.

- **Dagdagan ang epsilon**. Maaaring gusto nating dahan-dahang dagdagan ang `epsilon` upang hindi gaanong mag-explore at mas mag-exploit. Malamang na makabubuting magsimula sa mas mababang halaga ng `epsilon`, at itaas ito hanggang halos 1.

> **Gawain 1**: Subukan ang iba't ibang halaga ng mga hyperparameter at tingnan kung makakamit mo ang mas mataas na pinagsama-samang reward. Gaano ka kalapit sa `CartPole-v1` hangganan ng reward na 475 (maximum na 500)?

> **Gawain 2**: Suriin ang sinanay mong policy (`Qbest`) sa 100 magkakahiwalay na episode (nang naka-off ang exploration) at tingnan kung umaabot sa `CartPole-v1` hangganan na 475!

## Pagtingin sa resulta

Makabubuting makita kung paano talaga kumikilos ang sinanay na modelo. Patakbuhin natin ang simulation at sundin ang parehong estratehiya sa pagpili ng aksyon gaya noong nagsasanay, sa pamamagitan ng pagkuha ng mga sample ayon sa probability distribution sa Q-Table: (code block 13)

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

Dapat ay may makita kang ganito:

![cartpole na nagbabalanse](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Hamon

> **Gawain 3**: Dito, ginamit natin ang huling kopya ng Q-Table, na maaaring hindi ang pinakamahusay. Tandaan na inimbak natin ang Q-Table na may pinakamagandang performance sa `Qbest` variable! Subukan ang parehong halimbawa gamit ang Q-Table na may pinakamagandang performance sa pamamagitan ng pagkopya sa `Qbest` at paglilipat nito sa `Q` at tingnan kung may mapapansin kang pagkakaiba.

> **Gawain 4**: Dito, hindi natin pinili ang pinakamahusay na aksyon sa bawat hakbang; sa halip, kumuha tayo ng sample ayon sa katumbas na probability distribution. Mas makabubuti kaya kung palaging pipiliin ang pinakamahusay na aksyon, na may pinakamataas na halaga sa Q-Table? Magagawa ito sa pamamagitan ng paggamit ng `np.argmax` function upang malaman ang numero ng aksyong tumutugma sa pinakamataas na halaga sa Q-Table. Ipatupad ang estratehiyang ito at tingnan kung mas mapapahusay nito ang pagbabalanse.

## [Pagsusulit pagkatapos ng lektura](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Takdang-aralin
[Sanayin ang Mountain Car](assignment.md)

## Konklusyon

Natutuhan na natin kung paano sanayin ang mga agent upang makamit ang magagandang resulta sa pamamagitan lamang ng pagbibigay sa mga ito ng reward function na tumutukoy sa ninanais na estado ng laro, at ng pagkakataong matalinong galugarin ang search space. Matagumpay nating nailapat ang Q-Learning algorithm sa mga discrete at continuous na environment, ngunit sa mga discrete na aksyon.

Mahalaga ring pag-aralan ang mga sitwasyong continuous din ang estado ng aksyon, at mas masalimuot ang observation space, gaya ng larawang mula sa screen ng larong Atari. Sa mga problemang iyon, madalas nating kailangang gumamit ng mas makapangyarihang mga teknik sa machine learning, gaya ng mga neural network, upang makamit ang magagandang resulta. Tatalakayin ang mga mas advanced na paksang ito sa susunod nating mas advanced na kurso sa AI.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->