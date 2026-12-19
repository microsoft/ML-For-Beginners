# Bruslení s CartPole

Problém, který jsme řešili v předchozí lekci, se může zdát jako čistě teoretický a pro situace z reálného života nepříliš použitelný. Není tomu tak, protože stejný scénář se týká i mnoha problémů z reálného světa – například hraní šachů nebo Go. Jsou podobné, protože máme také desku s danými pravidly a **diskrétní stav**.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Úvod

V této lekci použijeme stejné principy Q-Learningu na problém s **spojitým stavem**, tedy stavem určeným jedním nebo více reálnými čísly. Budeme řešit následující problém:

> **Problém**: Pokud chce Peter uniknout vlkovi, musí se umět pohybovat rychleji. Uvidíme, jak se Peter může naučit bruslit, konkrétně udržovat rovnováhu, pomocí Q-Learningu.

![Velký útěk!](../../../../translated_images/cs/escape.18862db9930337e3.webp)

> Peter a jeho přátelé vymýšlejí, jak uniknout vlkovi! Obrázek od [Jen Looper](https://twitter.com/jenlooper)

Použijeme zjednodušenou verzi udržování rovnováhy známou jako problém **CartPole** . Ve světě cartpole máme vodorovnou plošinu, která se může pohybovat doleva nebo doprava, a cílem je udržet svislou tyč na plošině v rovnováze.

<img alt="a cartpole" src="../../../../translated_images/cs/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Předpoklady

V této lekci použijeme **Gymnasium** (udržovaného nástupce původního OpenAI Gym) k simulaci různých **prostředí**. Kód této lekce můžete spustit lokálně (například ve Visual Studio Code nebo Jupyter Notebooku), v takovém případě vytvoření prostředí pomocí `render_mode="human"` otevře simulaci v novém okně. Při spuštění v bezobrazovkovém nebo cloudovém prostředí bez displeje vynechte `render_mode` během trénování nebo použijte `render_mode="rgb_array"` k zachycení snímků jako obrázků.

## Gymnasium

V předchozí lekci byla pravidla hry a stav určeny `Board` třídou, kterou jsme definovali sami. Zde použijeme speciální **simulační prostředí**, , které bude simulovat fyziku tyče udržované v rovnováze. Jednou z nejpopulárnějších simulačních knihoven pro trénování algoritmů posilovaného učení je [Gymnasium](https://gymnasium.farama.org/), které spravuje [Farama Foundation](https://farama.org/). Pomocí Gymnasium můžeme vytvářet různá **prostředí**, pro úlohy od klasických problémů řízení, jako je CartPole, až po hry Atari.

> **Poznámka**: Další klasická prostředí pro řízení můžete prozkoumat v [dokumentaci Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Nejprve nainstalujeme Gymnasium (včetně doplňku `classic-control` pro vykreslování CartPole) a importujeme potřebné knihovny (blok kódu 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Cvičení – inicializace prostředí cartpole

Abychom mohli pracovat s problémem udržování rovnováhy cartpole, musíme inicializovat příslušné prostředí. Každé prostředí má:

- **prostor pozorování** který určuje strukturu informací, jež z prostředí získáváme. V případě problému cartpole získáváme polohu tyče, rychlost a několik dalších hodnot.

- **prostor akcí** který určuje možné akce. V našem případě je prostor akcí diskrétní a tvoří ho dvě akce – **doleva** a **doprava**. (blok kódu 2)

1. Chcete-li prostředí inicializovat s místním zobrazovacím oknem, předejte `render_mode="human"` do `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Abychom zjistili, jak prostředí funguje, spusťme krátkou simulaci na 100 kroků. V každém kroku zadáme jednu z akcí, která se má provést – v této simulaci jen náhodně vybereme akci z `action_space`. 

1. Spusťte následující kód a podívejte se, k čemu povede. Protože prostředí bylo vytvořeno pomocí `render_mode="human"`, Gymnasium vykresluje každý krok automaticky – není třeba volat `env.render()` ručně. Po skončení epizody prostředí resetujte (`terminated or truncated`).

    ✅ Doporučujeme spouštět tento kód v místní instalaci Pythonu! (blok kódu 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Měli byste vidět něco podobného jako na tomto obrázku:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Během simulace potřebujeme získávat pozorování, abychom se mohli rozhodnout, jak jednat. V Gymnasium funkce `reset()` vrací `(observation, info)`a `step()` vrací pět hodnot: aktuální pozorování, odměnu, `terminated` příznak (informující o tom, že tyč spadla nebo vozík vyjel mimo hranice), příznak `truncated` informující o tom, že (epizoda dosáhla maximálního počtu kroků)a `info` slovník. Epizoda končí, když nastane buď `terminated` nebo `truncated` je `True`: (blok kódu 4)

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

    Ve výstupu notebooku byste měli vidět něco takového:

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

    Vektor pozorování vracený při každém kroku simulace obsahuje následující hodnoty:
    - Poloha vozíku
    - Rychlost vozíku
    - Úhel tyče
    - Rychlost otáčení tyče

1. Získejte minimální a maximální hodnoty těchto čísel: (blok kódu 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Také si můžete všimnout, že hodnota odměny je při každém kroku simulace vždy 1. Je to proto, že naším cílem je přežít co nejdéle, tedy udržet tyč co nejdéle v přibližně svislé poloze.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Diskretizace stavů

V Q-Learningu potřebujeme vytvořit Q-tabulku, která určuje, co dělat v každém stavu. Abychom to mohli udělat, stav musí být **diskrétní**, přesněji řečeno, musí obsahovat konečný počet diskrétních hodnot. Proto musíme nějak **diskretizovat** naše pozorování a převést je na konečnou množinu stavů.

Můžeme to provést několika způsoby:

- **Rozdělení do intervalů**. Pokud známe interval určité hodnoty, můžeme ho rozdělit na několik **intervalů**, a poté hodnotu nahradit číslem intervalu, do kterého patří. To lze provést pomocí metody numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . V tomto případě budeme přesně znát velikost stavového prostoru, protože bude záviset na počtu intervalů, které pro diskretizaci zvolíme.
  
✅ Pomocí lineární interpolace můžeme hodnoty převést na určitý konečný interval (například od −20 do 20), a poté čísla zaokrouhlením převést na celá čísla. Tím máme o něco menší kontrolu nad velikostí stavového prostoru, zvlášť pokud neznáme přesné rozsahy vstupních hodnot. Například v našem případě 2 ze 4 hodnot nemají horní/dolní meze, což může vést k nekonečnému počtu stavů.

V našem příkladu zvolíme druhý přístup. Jak si můžete později všimnout, navzdory nedefinovaným horním/dolním mezím tyto hodnoty jen zřídka překračují určité konečné intervaly, takže stavy s extrémními hodnotami budou velmi vzácné.

1. Zde je funkce, která převezme pozorování z našeho modelu a vytvoří n-tici 4 celočíselných hodnot: (blok kódu 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Pojďme také prozkoumat další metodu diskretizace pomocí intervalů: (blok kódu 7)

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

1. Nyní spusťme krátkou simulaci a sledujme diskrétní hodnoty prostředí. Vyzkoušejte obě možnosti `discretize` a `discretize_bins` a podívejte se, zda mezi nimi najdete rozdíl.

    ✅ discretize_bins vrací číslo intervalu, které začíná od 0. Pro vstupní hodnoty proměnné blízké 0 tedy vrací číslo ze středu intervalu (10). Při diskretizaci jsme neomezovali rozsah výstupních hodnot, takže mohou být záporné. Hodnoty stavů proto nejsou posunuté a 0 odpovídá 0. (blok kódu 8)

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

    ✅ Protože vynecháme `render_mode`, simulace běží bez zobrazovacího okna na pozadí, což je mnohem rychlejší. Předejte `render_mode="human"` do `gym.make` pokud chcete sledovat její průběh. Tento bezobrazovkový režim použijeme během trénovací smyčky Q-Learningu.

## Struktura Q-tabulky

V předchozí lekci byl stav jednoduchou dvojicí čísel od 0 do 8, a proto bylo vhodné reprezentovat Q-tabulku jako tenzor numpy o tvaru 8×8×2. Pokud použijeme diskretizaci pomocí intervalů, známe také velikost stavového vektoru, takže můžeme použít stejný přístup a reprezentovat stav polem o tvaru 20×20×10×10×2 (Zde 2 označuje dimenzi prostoru akcí a první dimenze odpovídají počtu intervalů zvolených pro jednotlivé parametry v prostoru pozorování).

Někdy však přesné rozměry prostoru pozorování nejsou známy. V případě funkce `discretize` nemůžeme mít jistotu, že náš stav zůstane v určitých mezích, protože některé původní hodnoty nejsou omezené. Použijeme proto trochu jiný přístup a Q-tabulku budeme reprezentovat slovníkem. 

1. Použijte dvojici *(stav, akce)* jako klíč slovníku a hodnota bude odpovídat položce Q-tabulky. (blok kódu 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Zde také definujeme funkci `qvalues()`, která vrací seznam hodnot Q-tabulky pro daný stav odpovídající všem možným akcím. Pokud položka v Q-tabulce není, vrátíme jako výchozí hodnotu 0.

## Začněme s Q-Learningem

Nyní jsme připraveni naučit Petera udržovat rovnováhu!

1. Nejprve nastavme několik hyperparametrů: (blok kódu 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Zde `alpha` je **rychlost učení** , která určuje, do jaké míry máme při každém kroku upravit aktuální hodnoty Q-tabulky. V předchozí lekci jsme začali na hodnotě 1 a poté jsme ji během trénování snižovali `alpha` na nižší hodnoty. V tomto příkladu ji pro jednoduchost ponecháme konstantní; později můžete experimentovat s úpravou hodnoty `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Vylepšení algoritmu

Algoritmus z předchozí lekce můžeme také dvěma způsoby vylepšit:

- **Výpočet průměrné kumulativní odměny**, za určitý počet simulací. Pokrok vypíšeme každých 5000 epizod a zprůměrujeme kumulativní odměnu v každém úseku 5000 epizod. V Gymnasium mohou `CartPole-v1`epizody trvat až 500 kroků a registrovaný práh odměny je **475**.
  
- **Výpočet maximálního průměrného kumulativního výsledku**, `Qmax`a uložení kopie Q-tabulky odpovídající tomuto výsledku (`Qbest`). Při spuštění trénování si všimnete, že někdy průměrný kumulativní výsledek začne klesat. Chceme proto zachovat hodnoty Q-tabulky odpovídající nejlepšímu modelu zaznamenanému během trénování.

1. Shromážděte všechny kumulativní odměny z každé simulace do `rewards` vektoru pro následné vykreslení. (blok kódu 11)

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

Z těchto výsledků si můžete všimnout následujícího:

- **Porovnání trénovacích průměrů s prahem**. Během trénování stále náhodně prozkoumáváme (`1 - epsilon` po danou část času) a počítáme průměr z 5000 epizod, takže trénovací průměry mohou být nižší než při vyhodnocení naučené politiky chamtivým způsobem. Chcete-li ověřit, zda politika dosahuje prahu odměny prostředí `CartPole-v1`ve výši **475** (z maximálních 500 kroků), vyhodnoťte ji `Qbest` během 100 nezávislých epizod bez průzkumu.
  
- **Odměna začne klesat**. Někdy začne odměna klesat, což znamená, že již naučené hodnoty v Q-tabulce můžeme „zničit“ hodnotami, které situaci zhorší.

Tento jev je názornější, když vykreslíme průběh trénování.

## Vykreslení průběhu trénování

Během trénování jsme do vektoru `rewards` shromáždili hodnoty kumulativní odměny při každé iteraci. Takto vypadá jejich vykreslení v závislosti na čísle iterace:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![surový průběh](../../../../translated_images/cs/train_progress_raw.2adfdf2daea09c59.webp)

Z tohoto grafu nelze nic vyčíst, protože kvůli povaze stochastického procesu trénování se délka trénovacích relací značně liší. Aby nám tento graf dával větší smysl, můžeme vypočítat **klouzavý průměr** z řady experimentů, řekněme 100. To lze snadno provést pomocí `np.convolve`: (bloku kódu 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![průběh trénování](../../../../translated_images/cs/train_progress_runav.c71694a8fa9ab359.webp)

## Proměnlivé hyperparametry

Aby bylo učení stabilnější, dává smysl během trénování upravovat některé hyperparametry. Konkrétně:

- **U rychlosti učení**, `alpha`, můžeme začít s hodnotami blízkými 1 a pak parametr postupně snižovat. Postupem času získáme v Q-tabulce dobré hodnoty pravděpodobností, a proto bychom je měli upravovat jen mírně, nikoli je úplně přepisovat novými hodnotami.

- **Zvyšujte epsilon**. Možná budeme chtít hodnotu `epsilon` pomalu zvyšovat, abychom méně prozkoumávali a více využívali. Pravděpodobně má smysl začít s nižší hodnotou `epsilon`a postupně ji zvýšit téměř na 1.

> **Úkol 1**: Experimentujte s hodnotami hyperparametrů a zjistěte, zda dokážete dosáhnout vyšší kumulativní odměny. Jak blízko se dokážete dostat k `CartPole-v1` prahové hodnotě odměny 475 (maximum je 500)?

> **Úkol 2**: Vyhodnoťte svou natrénovanou strategii (`Qbest`) během 100 nezávislých epizod (s vypnutým prozkoumáváním) a ověřte, zda průměrná odměna dosahuje `CartPole-v1` prahové hodnoty 475!

## Ukázka výsledku v akci

Bylo by zajímavé podívat se, jak se natrénovaný model skutečně chová. Spusťme simulaci a použijme stejnou strategii výběru akcí jako při trénování, tedy vzorkování podle rozdělení pravděpodobnosti v Q-tabulce: (bloku kódu 13)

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

Měli byste vidět něco takového:

![balancující vozík s tyčí](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Výzva

> **Úkol 3**: Používali jsme zde konečnou kopii Q-tabulky, která nemusí být nejlepší. Nezapomeňte, že jsme nejvýkonnější Q-tabulku uložili do `Qbest` proměnné! Vyzkoušejte stejný příklad s nejvýkonnější Q-tabulkou tak, že ji zkopírujete `Qbest` do `Q` a zjistěte, zda zaznamenáte rozdíl.

> **Úkol 4**: Zde jsme v každém kroku nevybírali nejlepší akci, ale vzorkovali jsme podle odpovídajícího rozdělení pravděpodobnosti. Nedávalo by větší smysl vždy vybrat nejlepší akci s nejvyšší hodnotou v Q-tabulce? To lze provést pomocí `np.argmax` funkce, která zjistí číslo akce odpovídající nejvyšší hodnotě v Q-tabulce. Implementujte tuto strategii a ověřte, zda zlepší udržování rovnováhy.

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Zadání
[Natrénujte Mountain Car](assignment.md)

## Závěr

Naučili jsme se trénovat agenty tak, aby dosahovali dobrých výsledků, když jim poskytneme pouze funkci odměny definující požadovaný stav hry a umožníme jim inteligentně prozkoumávat prostor možností. Úspěšně jsme použili algoritmus Q-Learning v diskrétních i spojitých prostředích, ovšem s diskrétními akcemi.

Důležité je také zkoumat situace, kdy je spojitý i stav akcí a pozorovací prostor je mnohem složitější, například obrazovka hry Atari. V takových úlohách často potřebujeme k dosažení dobrých výsledků používat výkonnější techniky strojového učení, například neuronové sítě. Těmto pokročilejším tématům se věnuje náš připravovaný pokročilejší kurz AI.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->