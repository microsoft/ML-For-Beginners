# CartPole korcsolyázás

Az előző leckében megoldott probléma játékszerűnek tűnhet, és talán nem igazán alkalmazható valós helyzetekben. Ez azonban nem így van, mert számos valós probléma is hasonló helyzetet jelent – például a sakk vagy a Go. Ezek azért hasonlóak, mert itt is van egy adott szabályokkal rendelkező táblánk és egy **diszkrét állapot**.

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Bevezetés

Ebben a leckében a Q-Learning alapelveit alkalmazzuk egy olyan problémára, amelynek **folytonos állapota van**, vagyis az állapotot egy vagy több valós szám határozza meg. A következő problémával foglalkozunk:

> **Probléma**: Ha Peter el akar menekülni a farkas elől, gyorsabban kell tudnia mozogni. Megnézzük, hogyan tanulhat meg Peter korcsolyázni, különösen az egyensúlyozást, a Q-Learning segítségével.

![A nagy szökés!](../../../../translated_images/hu/escape.18862db9930337e3.webp)

> Peter és barátai kreatív megoldást találnak a farkas elől való menekülésre! A kép forrása: [Jen Looper](https://twitter.com/jenlooper)

Az egyensúlyozás egy egyszerűsített változatát fogjuk használni, amelyet **CartPole-nak** neveznek. A cartpole-világban egy vízszintes csúszkánk van, amely balra vagy jobbra mozoghat, a cél pedig egy függőleges rúd egyensúlyban tartása a csúszka tetején.

<img alt="a cartpole" src="../../../../translated_images/hu/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Előfeltételek

Ebben a leckében egy **OpenAI Gym** nevű könyvtárat fogunk használni különböző **környezetek**. szimulálására. A lecke kódját helyben is futtathatod, (például Visual Studio Code-ban), ilyenkor a szimuláció egy új ablakban nyílik meg. Ha online futtatod a kódot, előfordulhat, hogy módosítanod kell rajta a leírtak szerint [itt](https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7).

## OpenAI Gym

Az előző leckében a játék szabályait és az állapotot az általunk meghatározott `Board` osztály adta meg. Itt egy speciális **szimulációs környezetet**, fogunk használni, amely az egyensúlyozó rúd mögötti fizikát szimulálja. A megerősítéses tanulási algoritmusok betanítására szolgáló egyik legnépszerűbb szimulációs környezet neve [Gym](https://gym.openai.com/), amelyet az [OpenAI](https://openai.com/)tart karban. Ezzel a Gymmel különféle **környezeteket** hozhatunk létre, a cartpole-szimulációtól kezdve az Atari-játékokig.

> **Megjegyzés**: Az OpenAI Gymben elérhető további környezeteket [itt](https://gym.openai.com/envs/#classic_control). 

Elsőként telepítsük a gymet, és importáljuk a szükséges könyvtárakat (1. kódblokk):

```python
import sys
!{sys.executable} -m pip install gym 

import gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Gyakorlat – cartpole-környezet inicializálása

A cartpole-egyensúlyozási probléma megoldásához inicializálnunk kell a megfelelő környezetet. Minden környezethez tartozik egy:

- **Megfigyelési tér** amely meghatározza a környezettől kapott információ szerkezetét. A cartpole-problémánál megkapjuk a rúd helyzetét és sebességét, valamint néhány további értéket.

- **Művelettér** amely meghatározza a lehetséges műveleteket. Esetünkben a művelettér diszkrét, és két műveletből áll: **balra** és **jobbra**. (2. kódblokk)

1. Az inicializáláshoz írd be a következő kódot:

    ```python
    env = gym.make("CartPole-v1")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

A környezet működésének megismeréséhez futtassunk egy rövid, 100 lépéses szimulációt. Minden lépésben megadjuk az egyik végrehajtandó műveletet – ebben a szimulációban egyszerűen véletlenszerűen választunk egyet a következők közül: `action_space`. 

1. Futtasd az alábbi kódot, és nézd meg, mi történik.

    ✅ Ezt a kódot lehetőleg helyi Python-telepítésen futtasd! (3. kódblokk)

    ```python
    env.reset()
    
    for i in range(100):
       env.render()
       env.step(env.action_space.sample())
    env.close()
    ```

    Ehhez a képhez hasonlót kell látnod:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. A szimuláció során megfigyeléseket kell szereznünk ahhoz, hogy eldönthessük, hogyan cselekedjünk. A step függvény valójában visszaadja az aktuális megfigyeléseket, a jutalmat és a done jelzőt, amely megadja, hogy érdemes-e folytatni a szimulációt: (4. kódblokk)

    ```python
    env.reset()
    
    done = False
    while not done:
       env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       print(f"{obs} -> {rew}")
    env.close()
    ```

    A jegyzetfüzet kimenetében ehhez hasonlót fogsz látni:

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

    A szimuláció minden lépésében visszaadott megfigyelési vektor a következő értékeket tartalmazza:
    - A kocsi pozíciója
    - A kocsi sebessége
    - A rúd szöge
    - A rúd forgási sebessége

1. Kérjük le ezeknek a számoknak a minimális és maximális értékét: (5. kódblokk)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Azt is észreveheted, hogy a jutalom értéke a szimuláció minden lépésében mindig 1. Ennek az az oka, hogy a célunk a lehető leghosszabb ideig túlélni, vagyis a rudat a lehető legtovább nagyjából függőleges helyzetben tartani.

    ✅ In fact, the CartPole simulation is considered solved if we manage to get the average reward of 195 over 100 consecutive trials.

## Az állapot diszkretizálása

A Q-Learning során olyan Q-táblát kell létrehoznunk, amely meghatározza, mit kell tenni az egyes állapotokban. Ehhez az állapotnak **diszkrétnek**, kell lennie, pontosabban véges számú diszkrét értéket kell tartalmaznia. Ezért valahogyan **diszkretizálnunk** kell a megfigyeléseinket, és véges számú állapothoz kell rendelnünk őket.

Ezt többféleképpen is megtehetjük:

- **Osszuk fel intervallumokra**. Ha ismerjük egy adott érték intervallumát, ezt az intervallumot több **rekeszre**, oszthatjuk, majd az értéket lecserélhetjük arra a rekeszszámra, amelybe tartozik. Ehhez a numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) metódusát használhatjuk. Ebben az esetben pontosan ismerjük az állapot méretét, mivel az a digitalizáláshoz választott rekeszek számától függ.
  
✅ Lineáris interpolációval az értékeket egy véges intervallumba képezhetjük le, (például -20 és 20 közé,)majd kerekítéssel egész számokká alakíthatjuk őket. Így kevésbé tudjuk szabályozni az állapot méretét, különösen akkor, ha nem ismerjük a bemeneti értékek pontos tartományát. Esetünkben például a 4 értékből 2-nek nincs felső/vagy alsó korlátja, ami végtelen számú állapotot eredményezhet.

A példánkban a második megközelítést választjuk. Ahogy később észreveheted, a meghatározatlan felső/és alsó korlátok ellenére ezek az értékek ritkán esnek bizonyos véges intervallumokon kívülre, ezért a szélsőséges értékekhez tartozó állapotok nagyon ritkák lesznek.

1. Íme egy függvény, amely a modell megfigyelését 4 egész értékből álló rendezett n-esbe alakítja: (6. kódblokk)

    ```python
    def discretize(x):
        return tuple((x/np.array([0.25, 0.25, 0.01, 0.1])).astype(np.int))
    ```

1. Vizsgáljunk meg egy másik, rekeszeket használó diszkretizálási módszert is: (7. kódblokk)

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

1. Futtassunk most egy rövid szimulációt, és figyeljük meg a környezet diszkrét értékeit. Próbáld ki mindkettőt: `discretize` és `discretize_bins` nézd meg, van-e különbség.

    ✅ discretize_bins a rekesz sorszámát adja vissza, amely 0-tól kezdődik. Ezért a 0 körüli bemeneti értékek esetén az intervallum közepéhez tartozó számot adja vissza (10). A discretize esetében nem foglalkoztunk a kimeneti értékek tartományával, így azok negatívak is lehetnek; ezért az állapotértékek nem tolódnak el, és a 0 továbbra is 0-nak felel meg. (8. kódblokk)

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

    ✅ Ha látni szeretnéd a környezet működését, vedd ki a megjegyzésből az env.render kezdetű sort. Ellenkező esetben a háttérben is futtathatod, ami gyorsabb. A Q-Learning során ezt a „láthatatlan” futtatást fogjuk használni.

## A Q-tábla felépítése

Az előző leckében az állapot két, 0 és 8 közötti egyszerű számból állt, ezért kényelmes volt a Q-táblát egy 8x8x2 alakú numpy tenzorként ábrázolni. Ha a rekeszek szerinti diszkretizálást használjuk, az állapotvektor mérete szintén ismert, így ugyanezt a megközelítést alkalmazhatjuk, és az állapotot egy 20x20x10x10x2 alakú tömbként ábrázolhatjuk. (Itt a 2 a művelettér dimenziója, az első dimenziók pedig a megfigyelési tér egyes paramétereihez választott rekeszek számának felelnek meg).

Néha azonban a megfigyelési tér pontos dimenziói nem ismertek. A `discretize` függvény esetében sosem lehetünk biztosak abban, hogy az állapotunk bizonyos határokon belül marad, mivel az eredeti értékek közül néhánynak nincs korlátja. Ezért kissé eltérő megközelítést alkalmazunk, és a Q-táblát szótárral ábrázoljuk. 

1. Használjuk az *(állapot,művelet)* párt szótárkulcsként, az érték pedig a Q-tábla megfelelő bejegyzésének értéke lesz. (9. kódblokk)

    ```python
    Q = {}
    actions = (0,1)
    
    def qvalues(state):
        return [Q.get((state,a),0) for a in actions]
    ```

    Itt egy függvényt is definiálunk, `qvalues()`amely visszaadja az adott állapothoz tartozó Q-táblaértékek listáját, az összes lehetséges műveletre vonatkozóan. Ha a bejegyzés nem szerepel a Q-táblában, alapértelmezés szerint 0-t adunk vissza.

## Kezdjük el a Q-Learninget

Most már készen állunk arra, hogy megtanítsuk Petert egyensúlyozni!

1. Először állítsunk be néhány hiperparamétert: (10. kódblokk)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Itt a `alpha` az **tanulási ráta,** amely meghatározza, hogy az egyes lépésekben milyen mértékben módosítsuk a Q-tábla aktuális értékeit. Az előző leckében 1-es értékkel kezdtünk, majd a betanítás során csökkentettük `alpha` kisebb értékekre. Ebben a példában az egyszerűség kedvéért állandóan hagyjuk, de kísérletezhetsz az értékek módosításával `alpha` később.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Az algoritmus továbbfejlesztése

Az előző leckéből származó algoritmusunkon két módosítást is végezhetünk:

- **Az átlagos kumulatív jutalom kiszámítása**, több szimuláció alapján. 5000 iterációnként kiírjuk az előrehaladást, és kiszámítjuk az adott időszak kumulatív jutalmainak átlagát. Ez azt jelenti, hogy ha 195 pontnál többet érünk el, akkor a problémát megoldottnak tekinthetjük, mégpedig az előírtnál jobb eredménnyel.
  
- **A maximális átlagos kumulatív eredmény kiszámítása**, `Qmax`, és az ehhez tartozó Q-táblát elmentjük. A betanítás futtatásakor észre fogod venni, hogy az átlagos kumulatív eredmény néha csökkenni kezd; ilyenkor szeretnénk megőrizni a betanítás során megfigyelt legjobb modellhez tartozó Q-tábla értékeit.

1. Gyűjtsük össze az egyes szimulációk összes kumulatív jutalmát egy `rewards` vektorba, hogy később ábrázolhassuk. (11. kódblokk)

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

Az eredményekből a következőket veheted észre:

- **Közel a célunkhoz**. Nagyon közel vagyunk ahhoz, hogy elérjük a célt, vagyis 195 kumulatív jutalmat szerezzünk a szimuláció több mint 100 egymást követő futása során; sőt lehet, hogy már el is értük.! Még ha kisebb számokat kapunk is, nem tudjuk biztosan, mivel 5000 futás átlagát számítjuk, miközben a hivatalos feltétel szerint csak 100 futás szükséges.
  
- **A jutalom csökkenni kezd**. Néha a jutalom csökkenni kezd, ami azt jelenti, hogy a Q-táblában már megtanult értékeket olyanokkal „ronthatjuk el”, amelyek kedvezőtlenebbé teszik a helyzetet.

Ez a jelenség még világosabban látható, ha ábrázoljuk a betanítás előrehaladását.

## A betanítás előrehaladásának ábrázolása

A betanítás során minden iteráció kumulatív jutalmát összegyűjtöttük egy `rewards` vektorba. Így néz ki, ha az iterációk számához viszonyítva ábrázoljuk:

```python
plt.plot(rewards)
```

![nyers előrehaladás](../../../../translated_images/hu/train_progress_raw.2adfdf2daea09c59.webp)

Ebből a grafikonból nem lehet semmit megállapítani, mivel a sztochasztikus betanítási folyamat természetéből adódóan a betanítási szakaszok hossza nagyon eltérő lehet. Hogy a grafikon értelmezhetőbb legyen, kiszámíthatjuk a **mozgóátlagot** egy kísérletsorozatra, például 100-ra. Ezt kényelmesen megtehetjük a `np.convolve`: (12. kódblokk)

```python
def running_average(x,window):
    return np.convolve(x,np.ones(window)/window,mode='valid')

plt.plot(running_average(rewards,100))
```

![betanítás előrehaladása](../../../../translated_images/hu/train_progress_runav.c71694a8fa9ab359.webp)

## A hiperparaméterek változtatása

A tanulás stabilabbá tétele érdekében érdemes a betanítás során módosítani néhány hiperparaméterünket. Különösen az alábbiakat:

- **A tanulási ráta**, `alpha`esetén kezdhetünk 1-hez közeli értékekkel, majd fokozatosan csökkenthetjük a paramétert. Idővel jó valószínűségi értékeket kapunk a Q-táblában, ezért csak kis mértékben kell módosítanunk őket, nem pedig teljesen felülírni új értékekkel.

- **Az epszilon növelése**. Érdemes lehet az `epsilon` értékét lassan növelni, hogy kevesebbet fedezzünk fel, és többet használjuk ki a már megtanultakat. Valószínűleg érdemes alacsonyabb `epsilon`értékkel kezdeni, majd majdnem 1-ig növelni.

> **1. feladat**: Kísérletezz a hiperparaméterek értékeivel, és nézd meg, el tudsz-e érni magasabb kumulatív jutalmat. Sikerül 195 fölé jutnod?

> **2. feladat**: A probléma formális megoldásához 100 egymást követő futás során átlagosan 195 jutalmat kell elérned. Ezt a tanítás során mérd, és győződj meg arról, hogy formálisan megoldottad a problémát!

## Az eredmény működés közbeni megtekintése

Érdekes lenne ténylegesen látni, hogyan viselkedik a betanított modell. Futtassuk le a szimulációt, és kövessük ugyanazt a cselekvésválasztási stratégiát, mint a tanítás során: a Q-Table valószínűségi eloszlása alapján mintavételezünk: (13. kódblokk)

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

Valami ilyesmit kell látnod:

![egy egyensúlyozó CartPole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Kihívás

> **3. feladat**: Itt a Q-Table utolsó másolatát használtuk, amely nem feltétlenül a legjobb. Ne feledd, hogy a legjobban teljesítő Q-Table-t ebbe mentettük: `Qbest` változóba! Próbáld ki ugyanezt a példát a legjobban teljesítő Q-Table-lel úgy, hogy átmásolod `Qbest` a `Q` változóba, és nézd meg, észreveszed-e a különbséget.

> **4. feladat**: Itt nem minden lépésnél a legjobb cselekvést választottuk, hanem a hozzá tartozó valószínűségi eloszlás alapján mintavételeztünk. Ésszerűbb lenne mindig a legjobb cselekvést választani, vagyis azt, amelyiknek a legmagasabb a Q-Table-értéke? Ezt úgy tehetjük meg, hogy a `np.argmax` függvényt használjuk annak megállapítására, melyik cselekvés sorszáma felel meg a legmagasabb Q-Table-értéknek. Valósítsd meg ezt a stratégiát, és nézd meg, javít-e az egyensúlyozáson.

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Feladat
[Egy Mountain Car betanítása](assignment.md)

## Összefoglalás

Mostanra megtanultuk, hogyan taníthatunk be ügynököket jó eredmények elérésére pusztán egy olyan jutalmazási függvény megadásával, amely meghatározza a játék kívánt állapotát, valamint azzal, hogy lehetőséget adunk nekik a keresési tér intelligens feltárására. Sikeresen alkalmaztuk a Q-Learning algoritmust diszkrét és folytonos környezetekben is, diszkrét cselekvésekkel.

Fontos azokat a helyzeteket is tanulmányozni, amelyekben a cselekvési tér is folytonos, a megfigyelési tér pedig sokkal összetettebb, például egy Atari-játék képernyőképéből áll. Ezekben a feladatokban gyakran hatékonyabb gépi tanulási módszerekre, például neurális hálózatokra van szükség a jó eredmények eléréséhez. Ezeket a haladóbb témákat a hamarosan induló, haladóbb MI-tanfolyamunk tárgyalja.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->