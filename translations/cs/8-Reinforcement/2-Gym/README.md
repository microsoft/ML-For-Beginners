# Bruslení na CartPole

Problém, který jsme řešili v předchozí lekci, se může zdát jako hračka, která se v reálných situacích příliš neuplatní. Není tomu tak, protože tento scénář sdílí i mnoho problémů z reálného světa – například hraní šachu nebo Go. Jsou si podobné, protože máme také desku s danými pravidly a **diskrétním stavem**.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Úvod

V této lekci uplatníme stejné principy Q-Learningu na problém se **spojitým stavem**, tj. se stavem, který je určen jedním nebo více reálnými čísly. Budeme se zabývat následujícím problémem:

> **Problém**: Pokud chce Peter uniknout vlkovi, musí se umět pohybovat rychleji. Ukážeme si, jak se Peter může naučit bruslit, zejména udržovat rovnováhu, pomocí Q-Learningu.

![Velký útěk!](../../../../translated_images/cs/escape.18862db9930337e3.webp)

> Peter a jeho přátelé vymýšlejí, jak uniknout vlkovi! Obrázek od [Jen Looper](https://twitter.com/jenlooper)

Použijeme zjednodušenou verzi udržování rovnováhy, známou jako problém **CartPole** . Ve světě cartpole máme vodorovnou plošinu, která se může pohybovat doleva nebo doprava, a cílem je udržet svislou tyč na plošině v rovnováze.

<img alt="a cartpole" src="../../../../translated_images/cs/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Předpoklady

V této lekci budeme používat knihovnu s názvem **OpenAI Gym** k simulaci různých **prostředí**. Kód této lekce můžete spustit lokálně (například ve Visual Studio Code), v takovém případě se simulace otevře v novém okně. Při spouštění kódu online možná budete muset provést několik úprav, jak je popsáno [zde](https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7).

## OpenAI Gym

V předchozí lekci byla pravidla hry a stav určeny `Board` třídou, kterou jsme definovali sami. Zde použijeme speciální **simulační prostředí**, které bude simulovat fyziku udržování tyče v rovnováze. Jedno z nejpopulárnějších simulačních prostředí pro trénování algoritmů posilovaného učení se nazývá [Gym](https://gym.openai.com/), které spravuje [OpenAI](https://openai.com/). Pomocí tohoto Gymu můžeme vytvářet různá **prostředí** od simulace cartpole až po hry Atari.

> **Poznámka**: Další prostředí dostupná v OpenAI Gym najdete [zde](https://gym.openai.com/envs/#classic_control). 

Nejprve nainstalujme Gym a naimportujme potřebné knihovny (blok kódu 1):

```python
import sys
!{sys.executable} -m pip install gym 

import gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Cvičení – inicializace prostředí cartpole

Abychom mohli pracovat s problémem udržování rovnováhy cartpole, musíme inicializovat příslušné prostředí. Každé prostředí je spojeno s:

- **prostorem pozorování** který určuje strukturu informací, jež z prostředí získáváme. U problému cartpole získáváme polohu tyče, rychlost a některé další hodnoty.

- **prostorem akcí** který určuje možné akce. V našem případě je prostor akcí diskrétní a skládá se ze dvou akcí – **doleva** a **doprava**. (blok kódu 2)

1. Pro inicializaci zadejte následující kód:

    ```python
    env = gym.make("CartPole-v1")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Abychom zjistili, jak prostředí funguje, spusťme krátkou simulaci na 100 kroků. V každém kroku zadáme jednu z akcí, které se mají provést – v této simulaci jednoduše náhodně vybereme akci z `action_space`. 

1. Spusťte níže uvedený kód a podívejte se, k čemu to povede.

    ✅ Nezapomeňte, že je vhodnější spustit tento kód v místní instalaci Pythonu! (blok kódu 3)

    ```python
    env.reset()
    
    for i in range(100):
       env.render()
       env.step(env.action_space.sample())
    env.close()
    ```

    Měli byste vidět něco podobného jako na tomto obrázku:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Během simulace musíme získávat pozorování, abychom se mohli rozhodnout, jak jednat. Funkce step ve skutečnosti vrací aktuální pozorování, odměnu a příznak done, který udává, zda má smysl v simulaci pokračovat: (blok kódu 4)

    ```python
    env.reset()
    
    done = False
    while not done:
       env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       print(f"{obs} -> {rew}")
    env.close()
    ```

    Ve výstupu notebooku byste měli vidět něco podobného:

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

    Vektor pozorování vracený v každém kroku simulace obsahuje následující hodnoty:
    - Poloha vozíku
    - Rychlost vozíku
    - Úhel tyče
    - Rychlost otáčení tyče

1. Získejte minimální a maximální hodnotu těchto čísel: (blok kódu 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Možná si také všimnete, že hodnota odměny je při každém kroku simulace vždy 1. Je to proto, že naším cílem je přežít co nejdéle, tedy udržet tyč v přiměřeně svislé poloze co nejdelší dobu.

    ✅ In fact, the CartPole simulation is considered solved if we manage to get the average reward of 195 over 100 consecutive trials.

## Diskretizace stavů

V Q-Learningu potřebujeme sestavit Q-Tabulku, která určuje, co dělat v každém stavu. Abychom to mohli udělat, musí být stav **diskrétní**, přesněji řečeno, musí obsahovat konečný počet diskrétních hodnot. Proto potřebujeme nějakým způsobem **diskretizovat** naše pozorování a převést je na konečnou množinu stavů.

Můžeme to udělat několika způsoby:

- **Rozdělení na intervaly**. Pokud známe interval určité hodnoty, můžeme jej rozdělit na několik **intervalů**, a poté hodnotu nahradit číslem intervalu, do kterého spadá. Lze to provést pomocí metody numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . V takovém případě budeme přesně znát velikost stavu, protože bude záviset na počtu intervalů, které zvolíme pro diskretizaci.
  
✅ Pomocí lineární interpolace můžeme převést hodnoty do určitého konečného intervalu (například od -20 do 20), a poté čísla zaokrouhlením převést na celá čísla. Díky tomu máme nad velikostí stavu o něco menší kontrolu, zvlášť pokud neznáme přesné rozsahy vstupních hodnot. Například v našem případě nemají 2 ze 4 hodnot horní/ani dolní meze, což může vést k nekonečnému počtu stavů.

V našem příkladu použijeme druhý přístup. Jak si možná později všimnete, navzdory neurčeným horním/a dolním mezím nabývají tyto hodnoty jen zřídka hodnot mimo určité konečné intervaly, takže stavy s extrémními hodnotami budou velmi vzácné.

1. Zde je funkce, která převezme pozorování z našeho modelu a vytvoří n-tici 4 celočíselných hodnot: (blok kódu 6)

    ```python
    def discretize(x):
        return tuple((x/np.array([0.25, 0.25, 0.01, 0.1])).astype(np.int))
    ```

1. Prozkoumejme také další metodu diskretizace pomocí intervalů: (blok kódu 7)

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

1. Nyní spusťme krátkou simulaci a sledujme diskrétní hodnoty prostředí. Vyzkoušejte obě možnosti `discretize` a `discretize_bins` a zjistěte, zda je mezi nimi rozdíl.

    ✅ discretize_bins vrací číslo intervalu, které začíná od 0. Pro hodnoty vstupní proměnné kolem 0 tedy vrací číslo ze středu intervalu (10). Ve funkci discretize jsme se nezajímali o rozsah výstupních hodnot a povolili jsme, aby byly záporné. Hodnoty stavů se proto neposouvají a 0 odpovídá hodnotě 0. (blok kódu 8)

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

    ✅ Odkomentujte řádek začínající env.render, pokud chcete vidět, jak se prostředí spouští. Jinak ho můžete spustit na pozadí, což je rychlejší. Toto „neviditelné“ spouštění použijeme během procesu Q-Learningu.

## Struktura Q-Tabulky

V předchozí lekci byl stav jednoduchou dvojicí čísel od 0 do 8, a proto bylo vhodné reprezentovat Q-Tabulku pomocí tenzoru numpy o tvaru 8x8x2. Pokud použijeme diskretizaci pomocí intervalů, známe také velikost vektoru stavu, a můžeme tedy použít stejný přístup a reprezentovat stav polem o tvaru 20x20x10x10x2 (kde 2 je rozměr prostoru akcí a první rozměry odpovídají počtu intervalů, které jsme zvolili pro jednotlivé parametry v prostoru pozorování).

Někdy však přesné rozměry prostoru pozorování neznáme. V případě funkce `discretize` může být obtížné zajistit, aby náš stav zůstal v určitých mezích, protože některé původní hodnoty nejsou omezené. Použijeme proto trochu jiný přístup a Q-Tabulku budeme reprezentovat slovníkem. 

1. Použijte dvojici *(stav, akce)* jako klíč slovníku a hodnota bude odpovídat hodnotě položky v Q-Tabulce. (blok kódu 9)

    ```python
    Q = {}
    actions = (0,1)
    
    def qvalues(state):
        return [Q.get((state,a),0) for a in actions]
    ```

    Zde také definujeme funkci `qvalues()`, která pro daný stav vrací seznam hodnot Q-Tabulky odpovídajících všem možným akcím. Pokud položka v Q-Tabulce neexistuje, vrátíme jako výchozí hodnotu 0.

## Začněme s Q-Learningem

Nyní jsme připraveni naučit Petera udržovat rovnováhu!

1. Nejprve nastavme několik hyperparametrů: (blok kódu 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Zde `alpha` je **rychlost učení** , která určuje, do jaké míry máme v každém kroku upravit aktuální hodnoty Q-Tabulky. V předchozí lekci jsme začínali hodnotou 1 a poté ji během trénování snižovali `alpha` na nižší hodnoty. V tomto příkladu ji pro zjednodušení ponecháme konstantní; později můžete experimentovat s úpravou `alpha` hodnot.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Vylepšení algoritmu

V algoritmu z předchozí lekce můžeme provést také dvě vylepšení:

- **Výpočet průměrné kumulativní odměny**, za určitý počet simulací. Průběh vypíšeme každých 5000 iterací a za toto období vypočítáme průměr kumulativních odměn. Pokud tedy získáme více než 195 bodů, můžeme problém považovat za vyřešený, a to dokonce lépe, než je požadováno.
  
- **Výpočet maximálního průměrného kumulativního výsledku**, `Qmax`a uložení Q-Tabulky odpovídající tomuto výsledku. Při trénování si všimnete, že někdy začne průměrný kumulativní výsledek klesat. Chceme proto uchovat hodnoty Q-Tabulky odpovídající nejlepšímu modelu, který jsme během trénování zaznamenali.

1. Shromážděte všechny kumulativní odměny z jednotlivých simulací do vektoru `rewards` pro následné vykreslení. (blok kódu 11)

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

Z těchto výsledků si můžete všimnout následujících skutečností:

- **Blížíme se k cíli**. Jsme velmi blízko cíli, kterým je dosažení 195 kumulativních odměn ve více než 100 po sobě jdoucích bězích simulace, nebo jsme ho možná již skutečně dosáhli! I když získáme nižší hodnoty, stále to nic neznamená, protože počítáme průměr z 5000 běhů a podle formálních kritérií je potřeba pouze 100 běhů.
  
- **Odměna začíná klesat**. Někdy začne odměna klesat, což znamená, že již naučené hodnoty v Q-Tabulce můžeme „zničit“ hodnotami, které situaci zhoršují.

Tento jev je zřetelnější, když vykreslíme průběh trénování.

## Vykreslení průběhu trénování

Během trénování jsme do vektoru ukládali kumulativní odměnu v každé iteraci `rewards` . Zde je znázorněna v grafu v závislosti na čísle iterace:

```python
plt.plot(rewards)
```

![surový průběh](../../../../translated_images/cs/train_progress_raw.2adfdf2daea09c59.webp)

Z tohoto grafu nelze nic vyčíst, protože délka trénovacích relací se kvůli povaze stochastického trénovacího procesu velmi liší. Aby graf dával větší smysl, můžeme vypočítat **klouzavý průměr** za řadu experimentů, například 100. To lze snadno provést pomocí `np.convolve`: (blok kódu 12)

```python
def running_average(x,window):
    return np.convolve(x,np.ones(window)/window,mode='valid')

plt.plot(running_average(rewards,100))
```

![průběh trénování](../../../../translated_images/cs/train_progress_runav.c71694a8fa9ab359.webp)

## Změna hyperparametrů

Aby bylo učení stabilnější, má smysl během trénování upravovat některé hyperparametry. Konkrétně:

- **U rychlosti učení**, `alpha`můžeme začít s hodnotami blízkými 1 a poté tento parametr postupně snižovat. Postupem času získáme v Q-Tabulce dobré pravděpodobnostní hodnoty, a proto bychom je měli upravovat jen mírně, nikoli je zcela přepisovat novými hodnotami.

- **Zvýšení epsilon**. Můžeme chtít pomalu zvyšovat `epsilon` , abychom méně prozkoumávali a více využívali naučené poznatky. Pravděpodobně má smysl začít s nižší hodnotou `epsilon`a postupně ji zvýšit téměř na 1.

> **Úkol 1**: Vyzkoušejte různé hodnoty hyperparametrů a zjistěte, zda můžete dosáhnout vyšší kumulativní odměny. Dostáváte se nad 195?

> **Úloha 2**: Abyste problém formálně vyřešili, musíte dosáhnout průměrné odměny 195 během 100 po sobě jdoucích běhů. Měřte ji během trénování a ujistěte se, že jste problém formálně vyřešili!

## Podívejte se na výsledek v praxi

Bylo by zajímavé vidět, jak se natrénovaný model skutečně chová. Spusťme simulaci a postupujme podle stejné strategie výběru akcí jako při trénování: vzorkujme podle rozdělení pravděpodobnosti v Q-Table: (blok kódu 13)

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

Měli byste vidět něco takového:

![vozík s tyčí udržovanou v rovnováze](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Výzva

> **Úloha 3**: Zde jsme použili poslední kopii Q-Table, která nemusí být ta nejlepší. Nezapomeňte, že nejvýkonnější Q-Table jsme uložili do `Qbest` proměnné! Zkuste stejný příklad s nejvýkonnější Q-Table tak, že ji zkopírujete `Qbest` do `Q` a zjistěte, jestli si všimnete rozdílu.

> **Úloha 4**: Zde jsme v každém kroku nevybírali nejlepší akci, ale místo toho jsme vzorkovali podle odpovídajícího rozdělení pravděpodobnosti. Dávalo by větší smysl vždy vybrat nejlepší akci s nejvyšší hodnotou v Q-Table? To lze provést pomocí `np.argmax` funkce, která zjistí číslo akce odpovídající nejvyšší hodnotě v Q-Table. Implementujte tuto strategii a zjistěte, zda zlepší udržování rovnováhy.

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Zadání
[Natrénujte Mountain Car](assignment.md)

## Závěr

Nyní jsme se naučili trénovat agenty tak, aby dosahovali dobrých výsledků, když jim poskytneme funkci odměny, která definuje požadovaný stav hry, a dáme jim příležitost inteligentně prozkoumávat prostor hledání. Úspěšně jsme použili algoritmus Q-Learning v diskrétních i spojitých prostředích, avšak s diskrétními akcemi.

Je také důležité studovat situace, kdy je spojitý i stav akcí a prostor pozorování je mnohem složitější, například když jde o obrazovku hry Atari. V takových úlohách často potřebujeme k dosažení dobrých výsledků používat výkonnější techniky strojového učení, například neuronové sítě. Těmto pokročilejším tématům se věnuje náš připravovaný pokročilejší kurz umělé inteligence.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->