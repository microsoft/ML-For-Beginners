# CartPole’i uisutamine

Eelmises õppetunnis lahendatud probleem võib tunduda mängulise ülesandena, mis pole päriselus eriti rakendatav. See pole nii, sest paljud päriselu probleemid järgivad sama põhimõtet, sealhulgas male või Go mängimine. Need on sarnased, sest meil on ka mängulaud kindlate reeglitega ja **diskreetne olek**.

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Sissejuhatus

Selles õppetunnis rakendame samu Q-õppe põhimõtteid probleemile, millel on **pidev olek**, st olek, mida kirjeldab üks või mitu reaalarvu. Tegeleme järgmise probleemiga:

> **Probleem**: Kui Peter tahab hundi eest põgeneda, peab ta suutma kiiremini liikuda. Näeme, kuidas Peter saab õppida uisutama ja eelkõige tasakaalu hoidma, kasutades Q-õpet.

![Suur põgenemine!](../../../../translated_images/et/escape.18862db9930337e3.webp)

> Peter ja tema sõbrad mõtlevad välja nutika viisi hundi eest põgenemiseks! Pildi autor [Jen Looper](https://twitter.com/jenlooper)

Kasutame tasakaalustamise lihtsustatud versiooni, mida tuntakse kui **CartPole** probleemi. CartPole’i keskkonnas on horisontaalne alus, mis saab liikuda vasakule või paremale, ja eesmärk on hoida selle peal tasakaalus vertikaalset varrast.

<img alt="a cartpole" src="../../../../translated_images/et/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Eeldused

Selles õppetunnis kasutame **Gymnasiumi** (pärandina kasutatud OpenAI Gymi hooldatud järglast) erinevate **keskkondade**. Selle õppetunni koodi saab käivitada lokaalselt ((nt Visual Studio Code’is või Jupyter Notebookis))mille korral käivitab keskkonna loomine käsuga `render_mode="human"` simulatsiooni uues aknas. Kui käivitate koodi kuvata või pilvekeskkonnas, jätke treeningu ajal ära `render_mode` või kasutage `render_mode="rgb_array"` kaadrite piltidena salvestamiseks.

## Gymnasium

Eelmises õppetunnis määrasid mängureeglid ja oleku meie enda loodud `Board` klass. Siin kasutame spetsiaalset **simulatsioonikeskkonda**, mis simuleerib tasakaalustava varda füüsikat. Üks populaarsemaid simulatsiooniteeke tugevdusõppe algoritmide treenimiseks on [Gymnasium](https://gymnasium.farama.org/), mida haldab [Farama Foundation](https://farama.org/)keskkondi **keskkondi**, alates klassikalistest juhtimisülesannetest, nagu CartPole, kuni Atari mängudeni.

> **Märkus**: Teiste klassikaliste juhtimiskeskkondadega saad tutvuda [Gymnasiumi dokumentatsioonis](https://gymnasium.farama.org/environments/classic_control/).

Alustame Gymnasiumi installimisega (sealhulgas `classic-control` CartPole’i renderdamiseks vajaliku lisapaketiga) ning impordime vajalikud teegid (koodiplokk 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Harjutus – CartPole’i keskkonna lähtestamine

CartPole’i tasakaalustamise probleemiga tegelemiseks peame lähtestama vastava keskkonna. Igal keskkonnal on:

- **Vaatlusruum** mis määrab keskkonnast saadava teabe struktuuri. CartPole’i probleemi puhul saame teada varda asukoha, kiiruse ja veel mõned väärtused.

- **Tegevusruum** mis määrab võimalikud tegevused. Meie puhul on tegevusruum diskreetne ja koosneb kahest tegevusest: **vasakule** ja **paremale**. (koodiplokk 2)

1. Keskkonna lähtestamiseks kohalikus kuvaaknas edastage `render_mode="human"` käsule `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Keskkonna toimimise nägemiseks käivitame lühikese, 100 sammust koosneva simulatsiooni. Igal sammul anname ette ühe tegevuse – selles simulatsioonis valime tegevuse juhuslikult järgmisest `action_space`. 

1. Käivitage allolev kood ja vaadake, milline on tulemus. Kuna keskkond loodi valikuga `render_mode="human"`, renderdab Gymnasium automaatselt iga sammu – eraldi väljakutset pole vaja teha `env.render()` käsitsi. Lähtestage keskkond alati, kui episood lõpeb (`terminated or truncated`).

    ✅ Seda koodi on soovitatav käivitada kohalikus Pythoni installatsioonis! (koodiplokk 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Väljundis peaks olema midagi sellist nagu järgmisel pildil:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Simulatsiooni ajal peame tegevuse valimiseks saama vaatlusi. Gymnasiumis `reset()` tagastab `(observation, info)`ja `step()` tagastab viis väärtust: praegused vaatlused, preemia, `terminated` lipp (varras kukkus või käru väljus piiridest), `truncated` lipp (episood jõudis maksimaalse sammude arvuni)ning `info` sõnastiku. Episood lõpeb siis, kui kumbki järgmistest tingimustest `terminated` või `truncated` on täidetud `True`: (koodiplokk 4)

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

    Märkmiku väljundis näete midagi sellist:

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

    Igal simulatsioonisammul tagastatav vaatlusvektor sisaldab järgmisi väärtusi:
    - Käru asukoht
    - Käru kiirus
    - Varda nurk
    - Varda pöörlemiskiirus

1. Leiame nende arvude miinimum- ja maksimumväärtused: (koodiplokk 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Samuti võite märgata, et preemia väärtus on igal simulatsioonisammul alati 1. Seda seetõttu, et meie eesmärk on võimalikult kaua ellu jääda ehk hoida varrast võimalikult kaua enam-vähem püstises asendis.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Olekute diskretiseerimine

Q-õppes peame koostama Q-tabeli, mis määrab, mida igas olekus teha. Selleks peab olek olema **diskreetne**, täpsemalt, see peab sisaldama lõplikku arvu diskreetseid väärtusi. Seega peame oma vaatlused kuidagi **diskretiseerima** ja teisendama need lõplikuks olekute hulgaks.

Selleks on mitu võimalust:

- **Jaotamine vahemikeks**. Kui teame mingi väärtuse vahemikku, saame selle jaotada mitmeks **vahemikuks**, ja asendada väärtuse selle vahemiku numbriga, kuhu see kuulub. Seda saab teha numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) meetodi abil. Sel juhul teame oleku suurust täpselt, sest see sõltub digiteerimiseks valitud vahemike arvust.
  
✅ Väärtused saab lineaarse interpolatsiooni abil teisendada lõplikku vahemikku, (näiteks vahemikku -20 kuni 20)ja seejärel ümardamisega täisarvudeks teisendada. Nii on oleku suurust veidi keerulisem kontrollida, eriti juhul, kui sisendväärtuste täpsed vahemikud pole teada. Näiteks meie puhul pole kahel väärtusel neljast ülemist/ega alumist piiri, mistõttu võib olekuid olla lõpmatu arv.

Meie näites kasutame teist lähenemist. Nagu hiljem näete, võtavad need väärtused hoolimata määratlemata ülemistest/ja alumistest piiridest harva väärtusi väljaspool teatud lõplikke vahemikke. Seega esineb äärmuslike väärtustega olekuid väga harva.

1. Siin on funktsioon, mis võtab meie mudeli vaatluse ja tagastab neljast täisarvust koosneva enniku: (koodiplokk 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Uurime ka teist diskretiseerimismeetodit, mis kasutab vahemikke: (koodiplokk 7)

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

1. Käivitame nüüd lühikese simulatsiooni ja vaatame neid keskkonna diskreetseid väärtusi. Proovige soovi korral mõlemat varianti: `discretize` ja `discretize_bins` ning vaadake, kas neil on erinevusi.

    ✅ discretize_bins tagastab vahemiku numbri, mille loendus algab nullist. Seega tagastab sisendmuutuja nullilähedaste väärtuste korral vahemiku keskosa numbri (10). Funktsioonis discretize ei piiranud me väljundväärtuste vahemikku, lubades neil olla negatiivsed. Seetõttu ei nihutata olekuväärtusi ja 0 vastab nullile. (koodiplokk 8)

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

    ✅ Kuna jätame välja `render_mode`, töötab simulatsioon taustal akent avamata, mis on palju kiirem. Edastage `render_mode="human"` käsule `gym.make` kui soovite jälgida selle käivitamist. Kasutame seda aknata režiimi Q-õppe treeningutsüklis.

## Q-tabeli struktuur

Eelmises õppetunnis oli olek lihtne arvupaar vahemikus 0–8, mistõttu oli mugav esitada Q-tabelit kujuga 8x8x2 numpy tensori abil. Kui kasutame vahemikeks jaotamist, on teada ka olekuvektori suurus. Seega saame kasutada sama lähenemist ja esitada oleku massiivina kujuga 20x20x10x10x2 (kus 2 on tegevusruumi mõõde ja esimesed mõõtmed vastavad vaatluste ruumis iga parameetri jaoks valitud vahemike arvule).

Mõnikord pole aga vaatluste ruumi täpsed mõõtmed teada. Funktsiooni `discretize` korral ei saa me kunagi kindlad olla, et olek jääb teatud piiridesse, sest osa algväärtusi pole piiratud. Seetõttu kasutame veidi teistsugust lähenemist ja esitame Q-tabeli sõnastikuna. 

1. Kasutage paari *(olek, tegevus)* sõnastiku võtmena ning väärtuseks määrake vastav Q-tabeli kirje väärtus. (koodiplokk 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Siin määratleme ka funktsiooni `qvalues()`, mis tagastab antud oleku kõigile võimalikele tegevustele vastavate Q-tabeli väärtuste loendi. Kui kirjet Q-tabelis pole, tagastame vaikeväärtusena 0.

## Alustame Q-õppega

Nüüd oleme valmis õpetama Peterit tasakaalu hoidma!

1. Kõigepealt määrame mõned hüperparameetrid: (koodiplokk 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Siin `alpha` on **õppimiskiirus** mis määrab, kui palju peaksime igal sammul Q-tabeli praeguseid väärtusi kohandama. Eelmises õppetunnis alustasime väärtusega 1 ja vähendasime seejärel `alpha` seda treeningu käigus. Selles näites hoiame selle lihtsuse huvides konstantsena; hiljem võite katsetada `alpha` väärtuste muutmisega.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Algoritmi täiustamine

Saame eelmise õppetunni algoritmi kahel viisil täiustada:

- **Arvutage kumulatiivse preemia keskmine**, mitme simulatsiooni põhjal. Kuvame edusamme iga 5000 episoodi järel ning arvutame kumulatiivse preemia keskmise iga 5000 episoodi kaupa. Gymnasiumi `CartPole-v1`keskkonnas võib episood kesta kuni 500 sammu ning registreeritud preemia lävi on **475**.
  
- **Arvutage kumulatiivse tulemuse maksimaalne keskmine**, `Qmax`ja salvestame sellele tulemusele vastava Q-tabeli koopia (`Qbest`). Treeningu käigus märkate, et mõnikord hakkab kumulatiivse tulemuse keskmine langema. Soovime säilitada Q-tabeli väärtused, mis vastavad treeningu ajal leitud parimale mudelile.

1. Koguge iga simulatsiooni kõik kumulatiivsed preemiad `rewards` vektorisse, et neid hiljem graafikule kanda. (koodiplokk 11)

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

Tulemustest võite märgata järgmist:

- **Treeningu keskmiste võrdlemine lävega**. Treeningu ajal uurime endiselt juhuslikult (`1 - epsilon` osa ajast) ja arvutame keskmise 5000 episoodi põhjal, mistõttu võivad treeningu keskmised olla väiksemad kui õpitud poliitika ahnel hindamisel. Kontrollimaks, kas poliitika saavutab `CartPole-v1`Gymnasiumi preemialäve **475** (500 maksimaalsest sammust), hinnake poliitikat `Qbest` 100 sõltumatu episoodi jooksul ilma uurimiseta.
  
- **Preemia hakkab langema**. Mõnikord hakkab preemia langema, mis tähendab, et võime Q-tabelis juba õpitud väärtused halvemate vastu välja vahetada.

See nähtus tuleb selgemalt esile, kui joonistame treeningu edenemise graafikule.

## Treeningu edenemise graafikule kandmine

Treeningu jooksul salvestasime igal iteratsioonil kumulatiivse preemia väärtuse `rewards` vektorisse. Järgmiselt graafikult näete, kuidas see iteratsiooninumbri suhtes välja näeb:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![algne edenemine](../../../../translated_images/et/train_progress_raw.2adfdf2daea09c59.webp)

Selle graafiku põhjal ei saa midagi järeldada, sest stohhastilise treeninguprotsessi tõttu varieerub treeninguseansside pikkus suuresti. Graafikust parema ülevaate saamiseks saame arvutada **jooksvat keskmist** katsete seeria põhjal, näiteks 100 katse põhjal. Seda saab mugavalt teha, kasutades `np.convolve`: (koodiplokki 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![treeningu edenemine](../../../../translated_images/et/train_progress_runav.c71694a8fa9ab359.webp)

## Hüperparameetrite muutmine

Õppimise stabiilsemaks muutmiseks on mõistlik mõnda hüperparameetrit treeningu ajal kohandada. Eelkõige:

- **Õppimiskiiruse puhul**, `alpha`, võime alustada väärtustega, mis on 1 lähedal, ja seejärel parameetrit pidevalt vähendada. Aja jooksul saame Q-tabelisse head tõenäosusväärtused ning seetõttu peaksime neid veidi kohandama, mitte neid uute väärtustega täielikult asendama.

- **Suurenda epsiloni**. Võime soovida suurendada `epsilon` aeglaselt, et vähem uurida ja rohkem ära kasutada. Tõenäoliselt on mõistlik alustada epsiloni väiksema väärtusega `epsilon`ja tõsta see peaaegu 1-ni.

> **Ülesanne 1**: Katseta hüperparameetrite väärtustega ja vaata, kas suudad saavutada suurema kumulatiivse tasu. Kui lähedale jõuad `CartPole-v1` tasulävendile 475 (maksimaalselt 500)?

> **Ülesanne 2**: Hinda treenitud poliitikat (`Qbest`) 100 sõltumatu episoodi jooksul (nii, et uurimine on välja lülitatud) ja kontrolli, kas keskmine tasu jõuab `CartPole-v1` lävendini 475!

## Tulemuse nägemine tegevuses

Oleks huvitav näha, kuidas treenitud mudel tegelikult käitub. Käivitame simulatsiooni ja järgime sama tegevuste valimise strateegiat nagu treeningu ajal, valides tegevuse Q-tabelis oleva tõenäosusjaotuse alusel: (koodiplokk 13)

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

Näed midagi sellist:

![tasakaalus CartPole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Väljakutse

> **Ülesanne 3**: Siin kasutasime Q-tabeli viimast koopiat, mis ei pruugi olla parim. Tuleta meelde, et salvestasime parima tulemusega Q-tabeli muutujasse `Qbest` muutuja! Proovi sama näidet parima tulemusega Q-tabeliga, kopeerides selle `Qbest` sellesse `Q` ja vaata, kas märkad erinevust.

> **Ülesanne 4**: Siin ei valinud me igal sammul parimat tegevust, vaid valisime tegevuse vastava tõenäosusjaotuse alusel. Kas oleks mõttekam valida alati parim tegevus, mille Q-tabeli väärtus on suurim? Selleks saab kasutada `np.argmax` funktsiooni, et leida suurimale Q-tabeli väärtusele vastava tegevuse number. Rakenda seda strateegiat ja vaata, kas see parandab tasakaalu hoidmist.

## [Loengujärgne test](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Ülesanne
[Treeni Mountain Car](assignment.md)

## Kokkuvõte

Oleme nüüd õppinud treenima agente häid tulemusi saavutama, andes neile mängu soovitud olekut määratleva tasufunktsiooni ja võimaluse otsinguruumi arukalt uurida. Oleme Q-õppe algoritmi edukalt rakendanud diskreetsetes ja pidevates keskkondades, kuid diskreetsete tegevustega.

Oluline on uurida ka olukordi, kus tegevusruum on pidev ja vaatlusruum palju keerukam, näiteks Atari mängu ekraanipilt. Selliste probleemide lahendamiseks peame sageli heade tulemuste saavutamiseks kasutama võimsamaid masinõppe tehnikaid, näiteks närvivõrke. Neid keerukamaid teemasid käsitletakse meie peatselt ilmuval edasijõudnutele mõeldud tehisintellekti kursusel.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->