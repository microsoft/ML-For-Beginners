# Čiuožimas su CartPole

Ankstesnėje pamokoje spręsta problema gali atrodyti kaip žaislinė ir nelabai pritaikoma realioms situacijoms. Tačiau taip nėra, nes daugelis realaus pasaulio problemų yra panašios, įskaitant šachmatų ar Go žaidimą. Jos panašios, nes jose taip pat turime lentą su nustatytomis taisyklėmis ir **diskrečią būseną**.

## [Testas prieš pamoką](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Įvadas

Šioje pamokoje tuos pačius Q mokymosi principus pritaikysime problemai su **tolydžiąja būsena**, t. y. būsena, apibrėžiama vienu ar keliais realiaisiais skaičiais. Spręsime šią problemą:

> **Problema**: Jei Peteris nori pabėgti nuo vilko, jis turi gebėti judėti greičiau. Pamatysime, kaip Peteris gali išmokti čiuožti, o konkrečiai – išlaikyti pusiausvyrą, naudodamas Q mokymąsi.

![Didysis pabėgimas!](../../../../translated_images/lt/escape.18862db9930337e3.webp)

> Peteris ir jo draugai sugalvoja, kaip pabėgti nuo vilko! Paveikslėlio autorius: [Jen Looper](https://twitter.com/jenlooper)

Naudosime supaprastintą pusiausvyros išlaikymo uždavinio versiją, vadinamą **CartPole** uždaviniu. CartPole aplinkoje turime horizontalų slankiklį, kuris gali judėti į kairę arba į dešinę, o tikslas – išlaikyti vertikalų strypą ant slankiklio.

<img alt="a cartpole" src="../../../../translated_images/lt/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Būtinosios žinios

Šioje pamokoje naudosime **Gymnasium** (prižiūrimą senosios OpenAI Gym bibliotekos įpėdinę) įvairioms **aplinkoms**. Šios pamokos kodą galite paleisti savo kompiuteryje (pavyzdžiui, naudodami Visual Studio Code arba Jupyter Notebook); tokiu atveju sukūrus aplinką su `render_mode="human"` simuliacija atidaroma naujame lange. Jei kodą vykdote aplinkoje be ekrano, pavyzdžiui, debesijoje, praleiskite `render_mode` mokymo metu arba naudokite `render_mode="rgb_array"` kadrams kaip paveikslėliams išsaugoti.

## Gymnasium

Ankstesnėje pamokoje žaidimo taisykles ir būseną apibrėžėme naudodami `Board` klasę, kurią sukūrėme patys. Čia naudosime specialią **simuliavimo aplinką**, kuri imituos pusiausvyrą išlaikančio strypo fiziką. Viena populiariausių simuliavimo bibliotekų, naudojamų sustiprinamojo mokymosi algoritmams mokyti, yra [Gymnasium](https://gymnasium.farama.org/), kurią prižiūri [Farama Foundation](https://farama.org/). Naudodami Gymnasium galime kurti įvairias **aplinkas**, – nuo klasikinių valdymo uždavinių, tokių kaip CartPole, iki Atari žaidimų.

> **Pastaba**: Kitų klasikinių valdymo aplinkų galite rasti [Gymnasium dokumentacijoje](https://gymnasium.farama.org/environments/classic_control/).

Pirmiausia įdiekime Gymnasium (įskaitant `classic-control` CartPole atvaizdavimo papildinį) ir importuokime reikiamas bibliotekas (1 kodo blokas):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Praktinė užduotis – inicijuoti CartPole aplinką

Norėdami spręsti CartPole pusiausvyros išlaikymo uždavinį, turime inicijuoti atitinkamą aplinką. Kiekviena aplinka turi:

- **Stebėjimų erdvę** kuri apibrėžia iš aplinkos gaunamos informacijos struktūrą. CartPole uždavinyje gauname strypo padėtį, greitį ir kai kurias kitas reikšmes.

- **Veiksmų erdvę** kuri apibrėžia galimus veiksmus. Mūsų atveju veiksmų erdvė yra diskrečioji ir ją sudaro du veiksmai – **kairėn** ir **dešinėn**. (2 kodo blokas)

1. Norėdami inicijuoti aplinką su vietiniu ekrano langu, perduokite `render_mode="human"` parametrui `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Norėdami pamatyti, kaip veikia aplinka, paleiskime trumpą 100 žingsnių simuliaciją. Kiekviename žingsnyje nurodome, kurį veiksmą atlikti; šioje simuliacijoje veiksmą pasirenkame atsitiktinai iš `action_space`. 

1. Paleiskite toliau pateiktą kodą ir pažiūrėkite, kas nutiks. Kadangi aplinka buvo sukurta naudojant `render_mode="human"`, Gymnasium automatiškai atvaizduoja kiekvieną žingsnį, todėl nereikia kviesti `env.render()` rankiniu būdu. Kai epizodas baigiasi, aplinką nustatykite iš naujo (`terminated or truncated`).

    ✅ Šį kodą geriausia vykdyti vietinėje Python aplinkoje! (3 kodo blokas)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Turėtumėte matyti kažką panašaus į šį paveikslėlį:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Simuliacijos metu turime gauti stebėjimus, kad nuspręstume, kaip veikti. Gymnasium aplinkoje `reset()` grąžina `(observation, info)`o `step()` grąžina penkias reikšmes: dabartinius stebėjimus, atlygį, `terminated` žymę (kad strypas nukrito arba vežimėlis išvažiavo už ribų), `truncated` žymę (kad epizodas pasiekė maksimalų žingsnių skaičių)ir `info` žodyną. Epizodas baigiasi, kai kuri nors iš reikšmių `terminated` arba `truncated` yra `True`: (4 kodo blokas)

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

    Užrašų knygelės išvestyje turėtumėte matyti kažką panašaus į tai:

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

    Kiekviename simuliacijos žingsnyje grąžinamame stebėjimų vektoriuje yra šios reikšmės:
    - Vežimėlio padėtis
    - Vežimėlio greitis
    - Strypo kampas
    - Strypo sukimosi greitis

1. Gaukime šių skaičių mažiausią ir didžiausią reikšmes: (5 kodo blokas)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Taip pat galite pastebėti, kad atlygio reikšmė kiekviename simuliacijos žingsnyje visada yra 1. Taip yra todėl, kad mūsų tikslas – išgyventi kuo ilgiau, t. y. kuo ilgiau išlaikyti strypą pakankamai vertikalioje padėtyje.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Būsenos diskretizavimas

Vykdydami Q mokymąsi turime sudaryti Q lentelę, kurioje apibrėžiama, ką daryti kiekvienoje būsenoje. Kad galėtume tai padaryti, būsena turi būti **diskrečioji**, tiksliau, joje turi būti baigtinis skaičius diskrečiųjų reikšmių. Todėl turime kaip nors **diskretizuoti** stebėjimus, susiejant juos su baigtiniu būsenų rinkiniu.

Tai galime padaryti keliais būdais:

- **Suskirstyti į intervalus**. Jei žinome tam tikros reikšmės intervalą, galime jį padalyti į kelis **intervalus**, ir tuomet reikšmę pakeisti intervalo, kuriam ji priklauso, numeriu. Tai galima padaryti naudojant numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) metodą. Tokiu atveju tiksliai žinosime būsenos dydį, nes jis priklausys nuo skaitmeninimui pasirinktų intervalų skaičiaus.
  
✅ Reikšmes galime tiesiškai interpoliuoti ir perkelti į tam tikrą baigtinį intervalą (pavyzdžiui, nuo -20 iki 20), o tada suapvalindami paversti sveikaisiais skaičiais. Taip turėsime kiek mažiau galimybių valdyti būsenos dydį, ypač jei nežinome tikslių įvesties reikšmių intervalų. Pavyzdžiui, mūsų atveju 2 iš 4 reikšmių neturi viršutinės/arba apatinės ribos, todėl būsenų skaičius gali būti begalinis.

Mūsų pavyzdyje pasirinksime antrąjį būdą. Kaip vėliau pastebėsite, nors nėra apibrėžtų viršutinių/ir apatinių ribų, šios reikšmės retai išeina už tam tikrų baigtinių intervalų, todėl būsenos su kraštutinėmis reikšmėmis pasitaikys labai retai.

1. Štai funkcija, kuri paims modelio stebėjimą ir grąžins 4 sveikųjų skaičių reikšmių kortežą: (6 kodo blokas)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Taip pat panagrinėkime kitą diskretizavimo metodą, naudojant intervalus: (7 kodo blokas)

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

1. Dabar paleiskime trumpą simuliaciją ir stebėkime šias diskrečiąsias aplinkos reikšmes. Išbandykite abu būdus: `discretize` ir `discretize_bins` ir pažiūrėkite, ar yra skirtumas.

    ✅ discretize_bins grąžina intervalo numerį, pradedant nuo 0. Todėl įvesties kintamojo reikšmėms, esančioms maždaug ties 0, grąžinamas intervalo vidurio numeris (10). Funkcijoje discretize nesirūpinome išvesties reikšmių intervalu, todėl jos gali būti neigiamos ir būsenų reikšmės nepastumiamos: 0 atitinka 0. (8 kodo blokas)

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

    ✅ Kadangi praleidžiame `render_mode`, ši simuliacija vyksta fone, neatidarant lango, todėl yra daug greitesnė. Perduokite `render_mode="human"` parametrui `gym.make` jei norite stebėti jos vykdymą. Šį vykdymo be grafinės sąsajos režimą naudosime Q mokymosi cikle.

## Q lentelės struktūra

Ankstesnėje pamokoje būsena buvo paprasta skaičių pora nuo 0 iki 8, todėl Q lentelę buvo patogu atvaizduoti numpy tensoriumi, kurio forma yra 8x8x2. Jei diskretizuosime naudodami intervalus, mūsų būsenos vektoriaus dydis taip pat bus žinomas, todėl galėsime taikyti tą patį metodą ir būseną atvaizduoti 20x20x10x10x2 formos masyvu (čia 2 yra veiksmų erdvės matmuo, o pirmieji matmenys atitinka pasirinktų intervalų skaičių kiekvienam stebėjimų erdvės parametrui).

Tačiau kartais tikslūs stebėjimų erdvės matmenys nėra žinomi. Naudodami `discretize` funkciją niekada negalime būti tikri, kad būsena neperžengs tam tikrų ribų, nes kai kurios pradinės reikšmės nėra apribotos. Todėl taikysime šiek tiek kitokį metodą ir Q lentelę atvaizduosime žodynu. 

1. Naudokite porą *(būsena, veiksmas)* kaip žodyno raktą, o reikšmė atitiks Q lentelės įrašo reikšmę. (9 kodo blokas)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Čia taip pat apibrėžiame funkciją `qvalues()`, kuri grąžina konkrečios būsenos Q lentelės reikšmių, atitinkančių visus galimus veiksmus, sąrašą. Jei įrašo Q lentelėje nėra, pagal numatytuosius nustatymus grąžinsime 0.

## Pradėkime Q mokymąsi

Dabar galime išmokyti Peterį išlaikyti pusiausvyrą!

1. Pirmiausia nustatykime kelis hiperparametrus: (10 kodo blokas)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Čia `alpha` yra **mokymosi greitis** kuris apibrėžia, kiek turėtume pakoreguoti dabartines Q lentelės reikšmes kiekviename žingsnyje. Ankstesnėje pamokoje pradėjome nuo 1, o vėliau mokymo metu mažinome `alpha` iki mažesnių reikšmių. Šiame pavyzdyje paprastumo dėlei paliksime jį pastovų, bet vėliau galite paeksperimentuoti koreguodami `alpha` reikšmes.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Algoritmo tobulinimas

Taip pat galime patobulinti ankstesnės pamokos algoritmą dviem būdais:

- **Apskaičiuoti vidutinį sukauptą atlygį**, per kelias simuliacijas. Pažangą spausdinsime kas 5000 epizodų ir apskaičiuosime vidutinį sukauptą atlygį kiekviename 5000 epizodų intervale. Gymnasium aplinkoje `CartPole-v1`epizodai gali trukti iki 500 žingsnių, o užregistruota atlygio riba yra **475**.
  
- **Apskaičiuoti didžiausią vidutinį sukauptą atlygį**, `Qmax`ir išsaugoti šį atlygį atitinkančios Q lentelės kopiją (`Qbest`). Vykdydami mokymą pastebėsite, kad kartais vidutinis sukauptas atlygis pradeda mažėti, todėl norime išsaugoti Q lentelės reikšmes, atitinkančias geriausią mokymo metu rastą modelį.

1. Surinkti kiekvienos simuliacijos sukauptus atlygius į `rewards` vektorių, kad vėliau galėtume juos pavaizduoti grafike. (11 kodo blokas)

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

Iš šių rezultatų galite pastebėti štai ką:

- **Mokymo vidurkių palyginimas su riba**. Mokymo metu vis dar atsitiktinai tyrinėjame aplinką (`1 - epsilon` laiko dalį) ir skaičiuojame vidurkį per 5000 epizodų, todėl mokymo vidurkiai gali būti mažesni, nei vertinant išmoktą strategiją godžiai. Norėdami patikrinti, ar strategija pasiekia `CartPole-v1`atlygio ribą, kuri yra **475** (iš 500 maksimalių žingsnių), įvertinkite `Qbest` per 100 nepriklausomų epizodų, netaikydami tyrinėjimo.
  
- **Atlygis pradeda mažėti**. Kartais atlygis pradeda mažėti, o tai reiškia, kad Q lentelėje jau išmoktas reikšmes galime „sugadinti“ reikšmėmis, dėl kurių padėtis pablogėja.

Šį reiškinį aiškiau pamatysime grafike pavaizdavę mokymo eigą.

## Mokymo eigos vaizdavimas grafike

Mokymo metu kiekvienos iteracijos sukaupto atlygio reikšmę surinkome į `rewards` vektorių. Štai kaip jis atrodo, kai atvaizduojame jį pagal iteracijos numerį:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![neapdorota eiga](../../../../translated_images/lt/train_progress_raw.2adfdf2daea09c59.webp)

Iš šio grafiko nieko neįmanoma pasakyti, nes dėl stochastinio mokymo proceso pobūdžio mokymo sesijų trukmė labai skiriasi. Kad šis grafikas būtų prasmingesnis, galime apskaičiuoti **slenkamąjį vidurkį** per eksperimentų seką, tarkime, 100. Tai patogu atlikti naudojant `np.convolve`: (12 kodo bloką)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![mokymo eigą](../../../../translated_images/lt/train_progress_runav.c71694a8fa9ab359.webp)

## Hiperparametrų keitimas

Kad mokymasis būtų stabilesnis, prasminga mokymo metu koreguoti kai kuriuos hiperparametrus. Visų pirma:

- **Mokymosi spartą**, `alpha`, galime pradėti nuo reikšmių, artimų 1, o vėliau parametrą nuolat mažinti. Laikui bėgant Q-Table gausime geras tikimybių reikšmes, todėl jas reikėtų koreguoti nežymiai, o ne visiškai pakeisti naujomis reikšmėmis.

- **Padidinkite epsilon**. Galbūt norėsime lėtai didinti `epsilon` pamažu, kad mažiau tyrinėtume ir daugiau išnaudotume. Tikriausiai prasminga pradėti nuo mažesnės reikšmės `epsilon`ir didinti beveik iki 1.

> **1 užduotis**: Paeksperimentuokite su hiperparametrų reikšmėmis ir pažiūrėkite, ar galite pasiekti didesnį suminį atlygį. Kaip arti galite priartėti prie `CartPole-v1` 475 atlygio slenksčio (ne daugiau kaip 500)?

> **2 užduotis**: Įvertinkite išmokytą politiką (`Qbest`) (per 100 nepriklausomų epizodų) (išjungę tyrinėjimą) ir patikrinkite, ar vidutinis atlygis pasiekia `CartPole-v1` 475 slenkstį!

## Rezultato stebėjimas veikiant

Būtų įdomu pamatyti, kaip elgiasi išmokytas modelis. Paleiskime simuliaciją ir vadovaukimės ta pačia veiksmų pasirinkimo strategija kaip mokymo metu – imkime veiksmus pagal tikimybių pasiskirstymą Q-Table: (13 kodo blokas)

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

Turėtumėte pamatyti maždaug štai ką:

![balansuojantis vežimėlis su švytuokle](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Iššūkis

> **3 užduotis**: Čia naudojome paskutinę Q-Table kopiją, kuri gali būti ne pati geriausia. Atminkite, kad geriausiai veikusią Q-Table išsaugojome į `Qbest` kintamąjį! Išbandykite tą patį pavyzdį su geriausiai veikusia Q-Table, nukopijuodami `Qbest` į `Q` ir pažiūrėkite, ar pastebite skirtumą.

> **4 užduotis**: Čia kiekviename žingsnyje nepasirinkome geriausio veiksmo, o ėmėme veiksmus pagal atitinkamą tikimybių pasiskirstymą. Ar nebūtų prasmingiau visada pasirinkti geriausią veiksmą, kurio Q-Table reikšmė didžiausia? Tai galima padaryti naudojant `np.argmax` funkciją, kuri nustato veiksmo numerį pagal didžiausią Q-Table reikšmę. Įgyvendinkite šią strategiją ir pažiūrėkite, ar ji pagerina balansavimą.

## [Paskaitos testas](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Užduotis
[Išmokykite Mountain Car](assignment.md)

## Išvada

Sužinojome, kaip išmokyti agentus pasiekti gerų rezultatų vien pateikiant jiems atlygio funkciją, apibrėžiančią pageidaujamą žaidimo būseną, ir suteikiant galimybę sumaniai tyrinėti paieškos erdvę. Sėkmingai pritaikėme Q-Learning algoritmą diskrečioje ir tolydžioje aplinkoje, kai veiksmų aibė yra diskreti.

Taip pat svarbu nagrinėti situacijas, kai veiksmų būsena yra tolydi, o stebėjimų erdvė kur kas sudėtingesnė, pavyzdžiui, kai naudojamas „Atari“ žaidimo ekrano vaizdas. Tokiose problemose, norint pasiekti gerų rezultatų, dažnai reikia taikyti galingesnius mašininio mokymosi metodus, pavyzdžiui, neuroninius tinklus. Šios pažangesnės temos nagrinėjamos būsimame pažangesniame dirbtinio intelekto kurse.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->