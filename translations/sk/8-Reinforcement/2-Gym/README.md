# Korčuľovanie s CartPole

Problém, ktorý sme riešili v predchádzajúcej lekcii, sa môže zdať ako hračkársky problém, ktorý sa v skutočnosti nedá uplatniť v reálnych situáciách. Nie je to tak, pretože mnohé problémy z reálneho sveta majú podobné črty – napríklad šach alebo Go. Sú podobné, pretože aj my máme hraciu dosku s danými pravidlami a **diskrétny stav**.

## [Kvíz pred prednáškou](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Úvod

V tejto lekcii uplatníme rovnaké princípy Q-Learningu na problém so **spojitým stavom**, t. j. stavom určeným jedným alebo viacerými reálnymi číslami. Budeme riešiť nasledujúci problém:

> **Problém**: Ak chce Peter uniknúť vlkovi, musí sa vedieť pohybovať rýchlejšie. Ukážeme si, ako sa Peter môže naučiť korčuľovať, a najmä udržiavať rovnováhu, pomocou Q-Learningu.

![Veľký útek!](../../../../translated_images/sk/escape.18862db9930337e3.webp)

> Peter a jeho priatelia vymyslia, ako uniknúť vlkovi! Obrázok od [Jen Looper](https://twitter.com/jenlooper)

Použijeme zjednodušenú verziu udržiavania rovnováhy známu ako **CartPole** problém. Vo svete CartPole máme vodorovnú plošinu, ktorá sa môže pohybovať doľava alebo doprava, a cieľom je udržať zvislú tyč v rovnováhe na plošine.

<img alt="a cartpole" src="../../../../translated_images/sk/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Predpoklady

V tejto lekcii použijeme **Gymnasium** (udržiavaného nástupcu pôvodného OpenAI Gym) na simuláciu rôznych **prostredí**. Kód z tejto lekcie môžete spustiť lokálne (napríklad vo Visual Studio Code alebo Jupyter Notebooku), v takom prípade vytvorenie prostredia pomocou `render_mode="human"` otvorí simuláciu v novom okne. Ak pracujete v prostredí bez obrazovky, napríklad v cloude, vynechajte `render_mode` počas trénovania alebo použite `render_mode="rgb_array"` na zachytávanie snímok ako obrázkov.

## Gymnasium

V predchádzajúcej lekcii boli pravidlá hry a stav definované v triede `Board` ktorú sme vytvorili sami. Tu použijeme špeciálne **simulačné prostredie**, ktoré bude simulovať fyziku stojacej tyče. Jednou z najpopulárnejších simulačných knižníc na trénovanie algoritmov posilňovaného učenia je [Gymnasium](https://gymnasium.farama.org/), ktoré spravuje [Nadácia Farama](https://farama.org/). Pomocou Gymnasium môžeme vytvárať rôzne **prostredia**, od úloh z klasického riadenia, ako je CartPole, až po hry Atari.

> **Poznámka**: Ďalšie prostredia klasického riadenia si môžete prezrieť v [dokumentácii Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Najprv nainštalujme Gymnasium (vrátane `classic-control` doplnku na vykresľovanie CartPole) a naimportujme potrebné knižnice (blok kódu 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Cvičenie – inicializácia prostredia CartPole

Ak chceme pracovať s problémom udržiavania rovnováhy v CartPole, musíme inicializovať príslušné prostredie. Každé prostredie má:

- **Priestor pozorovaní** ktorý určuje štruktúru informácií získavaných z prostredia. V prípade CartPole získavame polohu tyče, rýchlosť a niekoľko ďalších hodnôt.

- **Priestor akcií** ktorý určuje možné akcie. V našom prípade je priestor akcií diskrétny a obsahuje dve akcie – **doľava** a **doprava**. (blok kódu 2)

1. Ak chcete prostredie inicializovať s lokálnym zobrazovacím oknom, zadajte `render_mode="human"` do `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Aby sme zistili, ako prostredie funguje, spustime krátku simuláciu na 100 krokov. V každom kroku zadáme jednu z akcií, ktoré sa majú vykonať – v tejto simulácii vyberáme akciu náhodne z `action_space`. 

1. Spustite nasledujúci kód a pozrite sa, čo sa stane. Keďže prostredie bolo vytvorené pomocou `render_mode="human"`, Gymnasium vykresľuje každý krok automaticky – nie je potrebné volať `env.render()` ručne. Po skončení epizódy prostredie resetujte (`terminated or truncated`).

    ✅ Odporúčame spúšťať tento kód v lokálnej inštalácii Pythonu! (blok kódu 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Mali by ste vidieť niečo podobné ako na tomto obrázku:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Počas simulácie potrebujeme získavať pozorovania, aby sme sa mohli rozhodnúť, ako konať. V Gymnasium `reset()` vracia `(observation, info)`a `step()` vracia päť hodnôt: aktuálne pozorovania, odmenu, `terminated` príznak (že tyč spadla alebo vozík opustil hranice), `truncated` príznak (že epizóda dosiahla maximálny počet krokov)a `info` slovník. Epizóda sa skončí, keď je splnené buď `terminated` alebo `truncated` je `True`: (blok kódu 4)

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

    Vo výstupe poznámkového bloku by ste mali vidieť niečo podobné:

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

    Vektor pozorovaní, ktorý sa vracia v každom kroku simulácie, obsahuje tieto hodnoty:
    - Poloha vozíka
    - Rýchlosť vozíka
    - Uhol tyče
    - Rýchlosť otáčania tyče

1. Získajme minimálne a maximálne hodnoty týchto čísel: (blok kódu 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Môžete si tiež všimnúť, že hodnota odmeny je v každom kroku simulácie vždy 1. Je to preto, že naším cieľom je vydržať čo najdlhšie, teda udržať tyč čo najdlhšie v približne zvislej polohe.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Diskretizácia stavov

V Q-Learningu potrebujeme vytvoriť tabuľku Q, ktorá určuje, čo robiť v každom stave. Aby sme to mohli urobiť, stav musí byť **diskrétny**, presnejšie, musí obsahovať konečný počet diskrétnych hodnôt. Preto musíme nejako **diskretizovať** naše pozorovania a previesť ich na konečnú množinu stavov.

Môžeme to urobiť niekoľkými spôsobmi:

- **Rozdelenie na intervaly**. Ak poznáme rozsah určitej hodnoty, môžeme ho rozdeliť na niekoľko **intervalov**, a potom hodnotu nahradiť číslom intervalu, do ktorého patrí. Môžeme na to použiť metódu numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . V takom prípade budeme presne poznať veľkosť stavu, pretože bude závisieť od počtu intervalov, ktoré zvolíme na diskretizáciu.
  
✅ Pomocou lineárnej interpolácie môžeme hodnoty previesť na určitý konečný interval (napríklad od -20 do 20), a potom čísla zaokrúhliť na celé čísla. Vďaka tomu máme o veľkosti stavu o niečo menšiu kontrolu, najmä ak nepoznáme presné rozsahy vstupných hodnôt. Napríklad v našom prípade 2 zo 4 hodnôt nemajú horné/ani dolné hranice, čo môže viesť k nekonečnému počtu stavov.

V našom príklade použijeme druhý prístup. Ako si možno neskôr všimnete, napriek neurčeným horným/ani dolným hraniciam tieto hodnoty len zriedka prekračujú určité konečné intervaly, takže stavy s extrémnymi hodnotami budú veľmi zriedkavé.

1. Tu je funkcia, ktorá prijme pozorovanie z nášho modelu a vytvorí n-ticu štyroch celočíselných hodnôt: (blok kódu 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Pozrime sa aj na ďalšiu metódu diskretizácie pomocou intervalov: (blok kódu 7)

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

1. Spustime krátku simuláciu a pozorujme diskrétne hodnoty prostredia. Môžete vyskúšať obe možnosti `discretize` a `discretize_bins` a zistiť, či je medzi nimi rozdiel.

    ✅ discretize_bins vracia číslo intervalu, ktoré sa začína od 0. Preto pri vstupných hodnotách blízkych 0 vracia číslo z prostrednej časti intervalu (10). Pri diskretizácii sme sa nestarali o rozsah výstupných hodnôt a dovolili sme, aby boli záporné. Hodnoty stavu sa preto neposúvajú a 0 zodpovedá 0. (blok kódu 8)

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

    ✅ Keďže vynecháme `render_mode`, táto simulácia sa spúšťa na pozadí bez zobrazovacieho okna, a preto je oveľa rýchlejšia. Ak chcete sledovať jej priebeh, zadajte `render_mode="human"` do `gym.make` . Tento režim bez zobrazovacieho okna použijeme počas trénovacej slučky Q-Learningu.

## Štruktúra tabuľky Q

V predchádzajúcej lekcii bol stav jednoduchou dvojicou čísel od 0 do 8, a preto bolo vhodné reprezentovať tabuľku Q ako tenzor numpy s rozmermi 8 × 8 × 2. Pri diskretizácii pomocou intervalov poznáme aj veľkosť stavového vektora, takže môžeme použiť rovnaký prístup a reprezentovať stav ako pole s rozmermi 20 × 20 × 10 × 10 × 2 (kde 2 je rozmer priestoru akcií a prvé rozmery zodpovedajú počtu intervalov zvolených pre jednotlivé parametre v priestore pozorovaní).

Niekedy však presné rozmery priestoru pozorovaní nie sú známe. V prípade funkcie `discretize` si nemusíme byť istí, či náš stav zostane v určitých hraniciach, pretože niektoré pôvodné hodnoty nemajú obmedzený rozsah. Použijeme preto trochu odlišný prístup a budeme reprezentovať tabuľku Q pomocou slovníka. 

1. Použite dvojicu *(stav,akcia)* ako kľúč slovníka a hodnotu ako príslušnú položku tabuľky Q. (blok kódu 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Tu tiež definujeme funkciu `qvalues()`, ktorá vráti zoznam hodnôt tabuľky Q pre daný stav zodpovedajúci všetkým možným akciám. Ak položka v tabuľke Q neexistuje, predvolenou hodnotou bude 0.

## Začnime s Q-Learningom

Teraz sme pripravení naučiť Petra udržiavať rovnováhu!

1. Najprv nastavme niekoľko hyperparametrov: (blok kódu 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Tu `alpha` je **miera učenia** ktorá určuje, do akej miery máme v každom kroku upraviť aktuálne hodnoty tabuľky Q. V predchádzajúcej lekcii sme začali s hodnotou 1 a potom sme ju počas trénovania znižovali `alpha` na nižšie hodnoty. V tomto príklade ju pre jednoduchosť ponecháme konštantnú. Neskôr môžete experimentovať s úpravou hodnôt `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Vylepšenie algoritmu

Algoritmus z predchádzajúcej lekcie môžeme vylepšiť aj dvoma spôsobmi:

- **Výpočet priemernej kumulatívnej odmeny**, za určitý počet simulácií. Priebeh vypíšeme každých 5 000 epizód a vypočítame priemernú kumulatívnu odmenu za každé okno 5 000 epizód. V Gymnasium môžu `CartPole-v1`epizódy trvať až 500 krokov a registrovaný prah odmeny je **475**.
  
- **Výpočet maximálnej priemernej kumulatívnej odmeny**, `Qmax`, pričom uložíme kópiu tabuľky Q zodpovedajúcu tomuto výsledku (`Qbest`). Počas trénovania si všimnete, že priemerná kumulatívna odmena niekedy začne klesať. Chceme preto zachovať hodnoty tabuľky Q zodpovedajúce najlepšiemu modelu zaznamenanému počas trénovania.

1. Zhromaždite všetky kumulatívne odmeny z každej simulácie do `rewards` vektora na ďalšie vykreslenie. (blok kódu 11)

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

Z výsledkov si môžete všimnúť:

- **Porovnanie priemerov počas trénovania s prahovou hodnotou**. Počas trénovania stále náhodne skúmame (`1 - epsilon` prípadov) a počítame priemer z 5 000 epizód, takže priemerné odmeny počas trénovania môžu byť nižšie než pri vyhodnocovaní naučenej politiky výberom najlepšej akcie. Ak chcete overiť, či politika dosahuje `CartPole-v1`prahovú hodnotu odmeny v Gymnasium, ktorá je **475** (z maximálneho počtu 500 krokov), vyhodnoťte ju `Qbest` počas 100 nezávislých epizód bez skúmania.
  
- **Odmena začne klesať**. Odmena niekedy začne klesať, čo znamená, že už naučené hodnoty v tabuľke Q môžeme „pokaziť“ hodnotami, ktoré situáciu zhoršujú.

Tento jav je zreteľnejší, keď vykreslíme priebeh trénovania.

## Vykreslenie priebehu trénovania

Počas trénovania sme kumulatívnu odmenu z každého kroku uložili do `rewards` vektora. Takto vyzerá jej vykreslenie v závislosti od čísla iterácie:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![surový priebeh](../../../../translated_images/sk/train_progress_raw.2adfdf2daea09c59.webp)

Z tohto grafu sa nedá nič vyčítať, pretože vzhľadom na povahu stochastického tréningového procesu sa dĺžka tréningových relácií výrazne líši. Aby nám tento graf povedal viac, môžeme vypočítať **priebežný priemer** z viacerých experimentov, povedzme 100. Dá sa to jednoducho urobiť pomocou `np.convolve`: (bloku kódu 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![priebeh tréningu](../../../../translated_images/sk/train_progress_runav.c71694a8fa9ab359.webp)

## Zmena hyperparametrov

Aby bolo učenie stabilnejšie, má zmysel počas tréningu upravovať niektoré hyperparametre. Konkrétne:

- **Pri miere učenia**, `alpha`, môžeme začať s hodnotami blízkymi 1 a potom tento parameter postupne znižovať. Časom budeme mať v Q-Table dobré hodnoty pravdepodobností, preto by sme ich mali upravovať len mierne, nie ich úplne prepisovať novými hodnotami.

- **Zvýšte epsilon**. Možno budeme chcieť pomaly zvyšovať `epsilon` , aby sme menej skúmali a viac využívali naučené poznatky. Pravdepodobne má zmysel začať s nižšou hodnotou `epsilon`a postupne ju zvýšiť takmer na 1.

> **Úloha 1**: Vyskúšajte rôzne hodnoty hyperparametrov a zistite, či dokážete dosiahnuť vyššiu kumulatívnu odmenu. Ako blízko sa dokážete dostať k `CartPole-v1` prahu odmeny 475 (max. 500)?

> **Úloha 2**: Vyhodnoťte natrénovanú politiku (`Qbest`) počas 100 nezávislých epizód (s vypnutým skúmaním) a skontrolujte, či priemerná odmena dosahuje `CartPole-v1` prah 475!

## Zobrazenie výsledku v akcii

Bolo by zaujímavé pozrieť sa, ako sa natrénovaný model v skutočnosti správa. Spustime simuláciu a riaďme sa rovnakou stratégiou výberu akcií ako počas tréningu, pričom budeme vzorkovať podľa rozdelenia pravdepodobnosti v Q-Table: (bloku kódu 13)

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

Mali by ste vidieť niečo takéto:

![balansujúci cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Výzva

> **Úloha 3**: Použili sme tu poslednú kópiu Q-Table, ktorá nemusí byť najlepšia. Nezabudnite, že najlepšie fungujúcu Q-Table sme uložili do `Qbest` premennej! Vyskúšajte rovnaký príklad s najlepšie fungujúcou Q-Table tak, že ju skopírujete `Qbest` do `Q` a zistite, či spozorujete rozdiel.

> **Úloha 4**: V tomto prípade sme v každom kroku nevyberali najlepšiu akciu, ale vzorkovali sme podľa príslušného rozdelenia pravdepodobnosti. Bolo by lepšie vždy vybrať najlepšiu akciu s najvyššou hodnotou v Q-Table? Dá sa to urobiť pomocou `np.argmax` funkcie, ktorá zistí číslo akcie zodpovedajúce najvyššej hodnote v Q-Table. Implementujte túto stratégiu a zistite, či zlepší udržiavanie rovnováhy.

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Zadanie
[Natrénujte Mountain Car](assignment.md)

## Záver

Naučili sme sa trénovať agentov tak, aby dosahovali dobré výsledky, keď im poskytneme funkciu odmeny, ktorá definuje požadovaný stav hry, a umožníme im inteligentne skúmať priestor možností. Algoritmus Q-Learning sme úspešne použili v diskrétnych aj spojitých prostrediach, avšak s diskrétnymi akciami.

Dôležité je tiež preskúmať situácie, v ktorých je spojitý aj stav akcie a priestor pozorovaní je oveľa zložitejší, napríklad obraz obrazovky hry Atari. Pri takýchto problémoch často potrebujeme na dosiahnutie dobrých výsledkov používať výkonnejšie techniky strojového učenia, napríklad neurónové siete. Týmto pokročilejším témam sa venuje náš pripravovaný pokročilejší kurz umelej inteligencie.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->