# Korčuľovanie v CartPole

Problém, ktorý sme riešili v predchádzajúcej lekcii, sa môže zdať ako hračka, ktorá sa v skutočných situáciách veľmi nehodí. Nie je to tak, pretože podobný scenár majú aj mnohé problémy z reálneho sveta – napríklad hranie šachu alebo hry Go. Sú podobné, pretože aj tu máme hraciu plochu s danými pravidlami a **diskrétny stav**.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Úvod

V tejto lekcii použijeme rovnaké princípy Q-Learningu na problém so **spojitým stavom**, teda stavom určeným jedným alebo viacerými reálnymi číslami. Budeme sa zaoberať nasledujúcim problémom:

> **Problém**: Ak chce Peter uniknúť vlkovi, musí sa vedieť pohybovať rýchlejšie. Ukážeme si, ako sa Peter môže naučiť korčuľovať, a najmä udržať rovnováhu pomocou Q-Learningu.

![Veľký útek!](../../../../translated_images/sk/escape.18862db9930337e3.webp)

> Peter a jeho priatelia vymyslia kreatívny spôsob, ako uniknúť vlkovi! Obrázok od [Jen Looper](https://twitter.com/jenlooper)

Použijeme zjednodušenú verziu udržiavania rovnováhy známu ako problém **CartPole** . Vo svete cartpole máme vodorovnú plošinu, ktorá sa môže pohybovať doľava alebo doprava, a cieľom je udržať zvislú tyč v rovnováhe na plošine.

<img alt="a cartpole" src="../../../../translated_images/sk/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Predpoklady

V tejto lekcii budeme používať knižnicu s názvom **OpenAI Gym** na simuláciu rôznych **prostredí**. Kód tejto lekcie môžete spustiť lokálne (napríklad vo Visual Studio Code), pričom sa simulácia otvorí v novom okne. Ak kód spúšťate online, možno budete musieť vykonať niekoľko úprav, ako je opísané [tu](https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7).

## OpenAI Gym

V predchádzajúcej lekcii boli pravidlá hry a stav určené `Board` triedou, ktorú sme definovali sami. Tu použijeme špeciálne **simulačné prostredie**, na simuláciu fyziky tyče udržiavanej v rovnováhe. Jedno z najpopulárnejších simulačných prostredí na trénovanie algoritmov posilňovaného učenia sa nazýva [Gym](https://gym.openai.com/), ktoré spravuje [OpenAI](https://openai.com/). Pomocou tohto Gymu môžeme vytvárať rôzne **prostredia** od simulácie cartpole až po hry Atari.

> **Poznámka**: Ďalšie prostredia dostupné v OpenAI Gym nájdete [tu](https://gym.openai.com/envs/#classic_control). 

Najprv nainštalujme Gym a importujme potrebné knižnice (blok kódu 1):

```python
import sys
!{sys.executable} -m pip install gym 

import gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Cvičenie – inicializácia prostredia cartpole

Aby sme mohli pracovať s problémom udržiavania rovnováhy cartpole, musíme inicializovať príslušné prostredie. Každé prostredie má:

- **Pozorovací priestor** ktorý určuje štruktúru informácií, ktoré získavame z prostredia. V prípade problému cartpole získavame polohu tyče, rýchlosť a ďalšie hodnoty.

- **Priestor akcií** ktorý určuje možné akcie. V našom prípade je priestor akcií diskrétny a pozostáva z dvoch akcií – **doľava** a **doprava**. (blok kódu 2)

1. Inicializáciu vykonáte zadaním nasledujúceho kódu:

    ```python
    env = gym.make("CartPole-v1")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Pozrime sa, ako prostredie funguje, spustením krátkej simulácie so 100 krokmi. V každom kroku zadáme jednu z akcií, ktoré sa majú vykonať – v tejto simulácii len náhodne vyberieme akciu z `action_space`. 

1. Spustite nižšie uvedený kód a pozrite sa, k čomu povedie.

    ✅ Tento kód sa odporúča spúšťať v lokálnej inštalácii Pythonu! (blok kódu 3)

    ```python
    env.reset()
    
    for i in range(100):
       env.render()
       env.step(env.action_space.sample())
    env.close()
    ```

    Mali by ste vidieť niečo podobné ako na tomto obrázku:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Počas simulácie potrebujeme získavať pozorovania, aby sme sa mohli rozhodnúť, ako konať. Funkcia step v skutočnosti vracia aktuálne pozorovania, odmenu a príznak done, ktorý určuje, či má zmysel pokračovať v simulácii: (blok kódu 4)

    ```python
    env.reset()
    
    done = False
    while not done:
       env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       print(f"{obs} -> {rew}")
    env.close()
    ```

    Vo výstupe notebooku by ste mali vidieť niečo takéto:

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

1. Získajme minimálnu a maximálnu hodnotu týchto čísel: (blok kódu 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Možno si tiež všimnete, že hodnota odmeny je v každom kroku simulácie vždy 1. Je to preto, že naším cieľom je prežiť čo najdlhšie, teda udržať tyč čo najdlhšie v približne zvislej polohe.

    ✅ In fact, the CartPole simulation is considered solved if we manage to get the average reward of 195 over 100 consecutive trials.

## Diskretizácia stavov

V Q-Learningu musíme vytvoriť Q-tabuľku, ktorá určuje, čo robiť v každom stave. Aby sme to mohli urobiť, stav musí byť **diskrétny**, presnejšie povedané, musí obsahovať konečný počet diskrétnych hodnôt. Preto musíme nejakým spôsobom **diskretizovať** naše pozorovania a zmapovať ich na konečnú množinu stavov.

Môžeme to urobiť niekoľkými spôsobmi:

- **Rozdelenie na intervaly**. Ak poznáme interval určitej hodnoty, môžeme ho rozdeliť na niekoľko **intervalov**, a potom nahradiť hodnotu číslom intervalu, do ktorého patrí. Dá sa to urobiť pomocou metódy numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . V takom prípade budeme presne poznať veľkosť stavového priestoru, pretože bude závisieť od počtu intervalov, ktoré zvolíme na digitalizáciu.
  
✅ Pomocou lineárnej interpolácie môžeme hodnoty previesť do nejakého konečného intervalu (napríklad od -20 do 20), a potom čísla zaokrúhliť na celé čísla. Takto máme o niečo menšiu kontrolu nad veľkosťou stavového priestoru, najmä ak nepoznáme presné rozsahy vstupných hodnôt. Napríklad v našom prípade 2 zo 4 hodnôt nemajú hornú/ani dolnú hranicu, čo môže viesť k nekonečnému počtu stavov.

V našom príklade použijeme druhý prístup. Ako si možno neskôr všimnete, napriek neurčeným horným/a dolným hraniciam tieto hodnoty len zriedka prekračujú určité konečné intervaly, takže stavy s extrémnymi hodnotami budú veľmi zriedkavé.

1. Tu je funkcia, ktorá zoberie pozorovanie nášho modelu a vytvorí n-ticu 4 celočíselných hodnôt: (blok kódu 6)

    ```python
    def discretize(x):
        return tuple((x/np.array([0.25, 0.25, 0.01, 0.1])).astype(np.int))
    ```

1. Preskúmajme aj ďalšiu metódu diskretizácie pomocou intervalov: (blok kódu 7)

    ```python
    def create_bins(i,num):
        return np.arange(num+1)*(i[1]-i[0])/num+i[0]
    
    print("Sample bins for interval (-5,5) with 10 bins\n",create_bins((-5,5),10))
    
    ints = [(-5,5),(-2,2),(-0.5,0.5),(-2,2)] # intervals of values for each parameter
    nbins = [20,20,10,10] # number of bins for each parameter
    bins = [create_bins(ints[i],nbins[i]) for i in range(4)]
    
    def discretize_bins(x):
        return tuple(np.digitize(x[i],bins[i]) for i in range(4))
    ```

1. Teraz spustíme krátku simuláciu a pozorujeme tieto diskrétne hodnoty prostredia. Vyskúšajte obe možnosti `discretize` aj `discretize_bins` a zistite, či je medzi nimi rozdiel.

    ✅ discretize_bins vracia číslo intervalu, ktoré začína od 0. Preto pri vstupných hodnotách okolo 0 vracia číslo zo stredu intervalu (10). Pri diskretizácii sme sa nezaoberali rozsahom výstupných hodnôt a dovolili sme im byť zápornými, takže hodnoty stavov nie sú posunuté a 0 zodpovedá 0. (blok kódu 8)

    ```python
    env.reset()
    
    done = False
    while not done:
       #env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       #print(discretize_bins(obs))
       print(discretize(obs))
    env.close()
    ```

    ✅ Ak chcete vidieť, ako sa prostredie vykonáva, odkomentujte riadok začínajúci na env.render. V opačnom prípade ho môžete spustiť na pozadí, čo je rýchlejšie. Tento „neviditeľný“ spôsob vykonávania použijeme počas procesu Q-Learningu.

## Štruktúra Q-tabuľky

V predchádzajúcej lekcii bol stav jednoduchou dvojicou čísel od 0 do 8, takže bolo vhodné reprezentovať Q-tabuľku ako tenzor numpy s rozmermi 8x8x2. Ak použijeme diskretizáciu na intervaly, poznáme aj veľkosť stavového vektora, a môžeme preto použiť rovnaký prístup a reprezentovať stav poľom s rozmermi 20x20x10x10x2 (kde 2 je rozmer priestoru akcií a prvé rozmery zodpovedajú počtu intervalov, ktoré sme zvolili pre každý z parametrov v priestore pozorovaní).

Niekedy však nie sú presné rozmery priestoru pozorovaní známe. V prípade funkcie `discretize` si nikdy nemôžeme byť istí, že náš stav zostane v určitých hraniciach, pretože niektoré pôvodné hodnoty nie sú ohraničené. Preto použijeme trochu odlišný prístup a Q-tabuľku budeme reprezentovať slovníkom. 

1. Použite dvojicu *(stav,akcia)* ako kľúč slovníka a hodnotu priradenú tomuto kľúču ako hodnotu položky v Q-tabuľke. (blok kódu 9)

    ```python
    Q = {}
    actions = (0,1)
    
    def qvalues(state):
        return [Q.get((state,a),0) for a in actions]
    ```

    Tu tiež definujeme funkciu `qvalues()`, ktorá vracia zoznam hodnôt Q-tabuľky pre daný stav zodpovedajúcich všetkým možným akciám. Ak položka v Q-tabuľke neexistuje, predvolene vrátime hodnotu 0.

## Začnime s Q-Learningom

Teraz sme pripravení naučiť Petra udržiavať rovnováhu!

1. Najprv nastavme niekoľko hyperparametrov: (blok kódu 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Tu, `alpha` je **miera učenia** ktorá určuje, do akej miery máme v každom kroku upravovať aktuálne hodnoty Q-tabuľky. V predchádzajúcej lekcii sme začali s hodnotou 1 a potom sme ju počas trénovania znižovali `alpha` na nižšie hodnoty. V tomto príklade ju pre zjednodušenie ponecháme konštantnú, no neskôr môžete experimentovať s úpravou hodnôt `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Vylepšenie algoritmu

V algoritme z predchádzajúcej lekcie môžeme vykonať aj dve vylepšenia:

- **Výpočet priemernej kumulatívnej odmeny**, za určitý počet simulácií. Priebeh vypíšeme každých 5000 iterácií a za dané obdobie vypočítame priemer kumulatívnej odmeny. Ak teda získame viac ako 195 bodov, môžeme problém považovať za vyriešený, a to dokonca kvalitnejšie, než sa požaduje.
  
- **Výpočet maximálneho priemerného kumulatívneho výsledku**, `Qmax`, pričom uložíme Q-tabuľku zodpovedajúcu tomuto výsledku. Počas trénovania si všimnete, že niekedy začne priemerný kumulatívny výsledok klesať. Chceme si preto ponechať hodnoty Q-tabuľky zodpovedajúce najlepšiemu modelu pozorovanému počas trénovania.

1. Zhromaždite všetky kumulatívne odmeny z každej simulácie do `rewards` vektora na ďalšie vykreslenie. (blok kódu 11)

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    
    Qmax = 0
    cum_rewards = []
    rewards = []
    for epoch in range(100000):
        obs = env.reset()
        done = False
        cum_reward=0
        # == do the simulation ==
        while not done:
            s = discretize(obs)
            if random.random()<epsilon:
                # exploitation - chose the action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions,weights=v)[0]
            else:
                # exploration - randomly chose the action
                a = np.random.randint(env.action_space.n)
    
            obs, rew, done, info = env.step(a)
            cum_reward+=rew
            ns = discretize(obs)
            Q[(s,a)] = (1 - alpha) * Q.get((s,a),0) + alpha * (rew + gamma * max(qvalues(ns)))
        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)
        # == Periodically print results and calculate average reward ==
        if epoch%5000==0:
            print(f"{epoch}: {np.average(cum_rewards)}, alpha={alpha}, epsilon={epsilon}")
            if np.average(cum_rewards) > Qmax:
                Qmax = np.average(cum_rewards)
                Qbest = Q
            cum_rewards=[]
    ```

Z týchto výsledkov si môžete všimnúť:

- **Blížime sa k cieľu**. Sme veľmi blízko k dosiahnutiu cieľa, ktorým je získať 195 kumulatívnych odmien počas viac než 100 po sebe nasledujúcich spustení simulácie, alebo sme ho možno už dosiahli! Aj keď získame menšie čísla, stále to nevieme, pretože priemerujeme výsledky z 5000 spustení, zatiaľ čo formálne kritériá vyžadujú iba 100 spustení.
  
- **Odmena začína klesať**. Niekedy začne odmena klesať, čo znamená, že už naučené hodnoty v Q-tabuľke môžeme „pokaziť“ hodnotami, ktoré situáciu zhoršujú.

Tento jav je zreteľnejší, keď vykreslíme priebeh trénovania.

## Vykreslenie priebehu trénovania

Počas trénovania sme do vektora zhromaždili hodnotu kumulatívnej odmeny v každej iterácii `rewards` . Takto vyzerá, keď ju vykreslíme v závislosti od čísla iterácie:

```python
plt.plot(rewards)
```

![surový priebeh](../../../../translated_images/sk/train_progress_raw.2adfdf2daea09c59.webp)

Z tohto grafu sa nedá nič vyčítať, pretože dĺžka trénovania sa v dôsledku stochastickej povahy procesu výrazne líši. Aby bol graf výpovednejší, môžeme vypočítať **kĺzavý priemer** zo série experimentov, napríklad zo 100. Dá sa to jednoducho urobiť pomocou `np.convolve`: (blok kódu 12)

```python
def running_average(x,window):
    return np.convolve(x,np.ones(window)/window,mode='valid')

plt.plot(running_average(rewards,100))
```

![priebeh trénovania](../../../../translated_images/sk/train_progress_runav.c71694a8fa9ab359.webp)

## Zmena hyperparametrov

Aby bolo učenie stabilnejšie, má zmysel počas trénovania upravovať niektoré hyperparametre. Konkrétne:

- **Pri miere učenia**, `alpha`môžeme začať hodnotami blízkymi 1 a potom parameter postupne znižovať. Postupne budeme v Q-tabuľke získavať dobré hodnoty pravdepodobností, preto by sme ich mali upravovať len mierne a nie úplne prepisovať novými hodnotami.

- **Zvyšovanie hodnoty epsilon**. Možno budeme chcieť hodnotu `epsilon` postupne zvyšovať, aby sme menej skúmali a viac využívali. Pravdepodobne má zmysel začať s nižšou hodnotou `epsilon`a postupne sa dostať takmer k 1.

> **Úloha 1**: Experimentujte s hodnotami hyperparametrov a zistite, či dokážete dosiahnuť vyššiu kumulatívnu odmenu. Dostanete sa nad 195?

> **Úloha 2**: Na formálne vyriešenie problému musíte dosiahnuť priemernú odmenu 195 počas 100 po sebe idúcich behov. Merajte to počas tréningu a uistite sa, že ste problém formálne vyriešili!

## Pozrite si výsledok v praxi

Bolo by zaujímavé naozaj vidieť, ako sa natrénovaný model správa. Spustime simuláciu a riaďme sa rovnakou stratégiou výberu akcie ako počas tréningu, pričom budeme vzorkovať podľa rozdelenia pravdepodobnosti v Q-Table: (blok kódu 13)

```python
obs = env.reset()
done = False
while not done:
   s = discretize(obs)
   env.render()
   v = probs(np.array(qvalues(s)))
   a = random.choices(actions,weights=v)[0]
   obs,_,done,_ = env.step(a)
env.close()
```

Mali by ste vidieť niečo takéto:

![vozík s vyvažujúcou sa tyčou](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Výzva

> **Úloha 3**: Tu sme použili poslednú kópiu Q-Table, ktorá nemusí byť najlepšia. Pamätajte, že najvýkonnejšiu Q-Table sme uložili do `Qbest` premennej! Skúste rovnaký príklad s najvýkonnejšou Q-Table tak, že skopírujete `Qbest` do `Q` a zistite, či si všimnete rozdiel.

> **Úloha 4**: Tu sme pri každom kroku nevyberali najlepšiu akciu, ale vzorkovali sme podľa príslušného rozdelenia pravdepodobnosti. Dávalo by väčší zmysel vždy vybrať najlepšiu akciu s najvyššou hodnotou v Q-Table? Dá sa to urobiť pomocou `np.argmax` funkcie na zistenie čísla akcie zodpovedajúceho najvyššej hodnote v Q-Table. Implementujte túto stratégiu a zistite, či zlepšuje udržiavanie rovnováhy.

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Zadanie
[Natrénujte Mountain Car](assignment.md)

## Záver

Naučili sme sa, ako trénovať agentov na dosahovanie dobrých výsledkov tak, že im poskytneme funkciu odmeny, ktorá určuje požadovaný stav hry, a umožníme im inteligentne preskúmavať priestor možností. Úspešne sme použili algoritmus Q-Learning v diskrétnych aj spojitých prostrediach, v ktorých sú však akcie diskrétne.

Dôležité je skúmať aj situácie, v ktorých sú akcie spojité a priestor pozorovaní je oveľa zložitejší, napríklad keď ide o obrazovku hry Atari. Pri takýchto problémoch často potrebujeme na dosiahnutie dobrých výsledkov používať výkonnejšie techniky strojového učenia, napríklad neurónové siete. Týmto pokročilejším témam sa budeme venovať v našom pripravovanom pokročilejšom kurze umelej inteligencie.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->