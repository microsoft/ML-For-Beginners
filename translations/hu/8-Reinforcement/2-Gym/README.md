# CartPole-korcsolyázás

Az előző leckében megoldott probléma játékszerűnek tűnhet, és nem igazán alkalmazhatónak a valós életben előforduló helyzetekre. Ez azonban nem így van, mert sok valós probléma is hasonló – például a sakk vagy a Go. Ezek azért hasonlók, mert itt is van egy adott szabályokkal rendelkező táblánk és egy **diszkrét állapotunk**.

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Bevezetés

Ebben a leckében a Q-tanulás alapelveit alkalmazzuk egy olyan problémára, amelynek **folytonos állapota van**, vagyis az állapotát egy vagy több valós szám adja meg. A következő problémával foglalkozunk:

> **Probléma**: Ha Peter el akar menekülni a farkas elől, gyorsabban kell tudnia mozogni. Megnézzük, hogyan tanulhat meg Peter korcsolyázni, különösen az egyensúlyozást, Q-tanulással.

![A nagy szökés!](../../../../translated_images/hu/escape.18862db9930337e3.webp)

> Peter és barátai kreatív módon próbálnak elmenekülni a farkas elől! A kép forrása: [Jen Looper](https://twitter.com/jenlooper)

Az egyensúlyozás egyszerűsített változatát fogjuk használni, amelyet **CartPole** problémának neveznek. A cartpole világában van egy vízszintes csúszka, amely balra vagy jobbra mozoghat, a cél pedig az, hogy a csúszka tetején egy függőleges rudat egyensúlyban tartsunk.

<img alt="a cartpole" src="../../../../translated_images/hu/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Előfeltételek

Ebben a leckében a **Gymnasiumot** (a régi OpenAI Gym karbantartott utódját) különböző **környezetek**. A lecke kódját helyben is futtathatod (például Visual Studio Code-ban vagy Jupyter Notebookban), ilyenkor a környezet létrehozásával `render_mode="human"` új ablakban nyílik meg a szimuláció. Kijelző nélküli vagy felhőalapú környezetben való futtatáskor hagyd el a `render_mode` részt a tanítás során, vagy használd a `render_mode="rgb_array"` képkockák képekként való rögzítéséhez.

## Gymnasium

Az előző leckében a játék szabályait és az állapotot az általunk definiált `Board` osztály adta meg. Itt egy speciális **szimulációs környezetet**, használunk, amely az egyensúlyozó rúd fizikáját szimulálja. A megerősítéses tanulási algoritmusok betanításához használt egyik legnépszerűbb szimulációs könyvtár a [Gymnasium](https://gymnasium.farama.org/), amelyet a [Farama Foundation](https://farama.org/)tart karban. A Gymnasium használatával különböző **környezeteket**, hozhatunk létre, a klasszikus vezérlési problémáktól, például a CartPole-tól kezdve az Atari-játékokig.

> **Megjegyzés**: A többi klasszikus vezérlési környezetet a [Gymnasium dokumentációjában](https://gymnasium.farama.org/environments/classic_control/).

Először telepítsük a Gymnasiumot, (beleértve a `classic-control` CartPole-megjelenítéshez szükséges kiegészítőt) majd importáljuk a szükséges könyvtárakat (1. kódblokk):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Feladat – cartpole-környezet inicializálása

A cartpole-egyensúlyozási feladathoz inicializálnunk kell a megfelelő környezetet. Minden környezethez tartozik egy:

- **Megfigyelési tér** amely meghatározza a környezettől kapott információ szerkezetét. A cartpole-problémában megkapjuk a rúd helyzetét, sebességét és néhány egyéb értéket.

- **Műveleti tér** amely meghatározza a lehetséges műveleteket. Esetünkben a műveleti tér diszkrét, és két műveletből áll: **balra** és **jobbra**. (2. kódblokk)

1. A környezet helyi megjelenítőablakkal történő inicializálásához add át a `render_mode="human"` paramétert a `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

A környezet működésének megismeréséhez futtassunk egy rövid, 100 lépéses szimulációt. Minden lépésben megadjuk a végrehajtandó műveletek egyikét – ebben a szimulációban véletlenszerűen választunk egyet a `action_space`. 

1. Futtasd az alábbi kódot, és nézd meg az eredményt. Mivel a környezetet a `render_mode="human"`paraméterrel hoztuk létre, a Gymnasium automatikusan megjeleníti az egyes lépéseket – nem kell kézzel meghívni a `env.render()` függvényt. Amikor egy epizód véget ér, állítsd vissza a környezetet (`terminated or truncated`).

    ✅ Ne feledd, ezt a kódot lehetőleg helyi Python-telepítésen futtasd! (3. kódblokk)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Valami ehhez hasonlót kell látnod:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. A szimuláció során megfigyeléseket kell kapnunk ahhoz, hogy eldöntsük, hogyan cselekedjünk. A Gymnasiumban a `reset()` visszaadja `(observation, info)`pedig `step()` öt értéket ad vissza: az aktuális megfigyeléseket, egy jutalmat, egy `terminated` jelzőt, amely azt mutatja, hogy (leesett-e a rúd, vagy a kocsi túllépte-e a határokat), egy `truncated` jelzőt, amely azt mutatja, hogy (elérte-e az epizód a maximális lépésszámot)valamint egy `info` szótárat. Az epizód akkor ér véget, ha valamelyik `terminated` vagy `truncated` értéke `True`: (4. kódblokk)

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

    Valami ilyesmit kell látnod a notebook kimenetében:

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

    A szimuláció minden lépésénél visszaadott megfigyelési vektor a következő értékeket tartalmazza:
    - A kocsi helyzete
    - A kocsi sebessége
    - A rúd szöge
    - A rúd forgási sebessége

1. Kérd le ezeknek a számoknak a minimum- és maximumértékét: (5. kódblokk)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Azt is észreveheted, hogy a szimuláció minden lépésénél a jutalom értéke mindig 1. Ennek az az oka, hogy a célunk a lehető leghosszabb ideig túlélni, vagyis a rudat a lehető legtovább nagyjából függőleges helyzetben tartani.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Az állapot diszkretizálása

A Q-tanuláshoz létre kell hoznunk egy Q-táblázatot, amely megadja, mit kell tenni az egyes állapotokban. Ehhez az állapotnak **diszkrétnek**, kell lennie, pontosabban véges számú diszkrét értéket kell tartalmaznia. Ezért valahogyan **diszkretizálnunk** kell a megfigyeléseinket, véges számú állapotra képezve le őket.

Ezt többféleképpen is megtehetjük:

- **Osszuk intervallumokra**. Ha ismerjük egy adott érték intervallumát, ezt az intervallumot több **részre**, oszthatjuk, majd az értéket lecserélhetjük annak a résznek a számára, amelybe esik. Ezt a numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) metódusával tehetjük meg. Ebben az esetben pontosan tudni fogjuk az állapot méretét, mivel az a digitalizáláshoz kiválasztott részek számától függ.
  
✅ Lineáris interpolációval az értékeket egy véges intervallumba képezhetjük le, (például -20 és 20 közé), majd kerekítéssel egész számokká alakíthatjuk őket. Ez kevésbé teszi szabályozhatóvá az állapot méretét, különösen akkor, ha nem ismerjük a bemeneti értékek pontos tartományát. Esetünkben például a 4 értékből 2-nek nincs felső/vagy alsó korlátja, ami végtelen számú állapotot eredményezhet.

A példánkban a második megközelítést választjuk. Amint később látni fogod, a meghatározatlan felső/és alsó korlátok ellenére ezek az értékek ritkán esnek egy bizonyos véges intervallumon kívülre, így a szélsőséges értékekkel rendelkező állapotok nagyon ritkák lesznek.

1. Íme egy függvény, amely a modell megfigyelését négy egész értékből álló tuple-lé alakítja: (6. kódblokk)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Próbáljunk ki egy másik, intervallumokra osztáson alapuló diszkretizálási módszert is: (7. kódblokk)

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

1. Futtassunk most egy rövid szimulációt, és figyeljük meg a környezet diszkrét értékeit. Próbáld ki mindkettőt: a `discretize` és a `discretize_bins` megoldást is, és nézd meg, van-e különbség.

    ✅ discretize_bins a rész sorszámát adja vissza, amely 0-tól indul. Így a 0 körüli bemeneti értékekre az intervallum közepének megfelelő számot adja vissza (10). A discretize esetében nem foglalkoztunk a kimeneti értékek tartományával, így azok negatívak is lehetnek; az állapotértékek ezért nem tolódnak el, és a 0 továbbra is 0-nak felel meg. (8. kódblokk)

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

    ✅ Mivel elhagyjuk a `render_mode`paramétert, a szimuláció a háttérben, ablak megnyitása nélkül fut, ezért sokkal gyorsabb. Add át a `render_mode="human"` paramétert a `gym.make` függvénynek, ha látni szeretnéd a futást. A Q-tanulás tanítási ciklusa során ezt a megjelenítés nélküli módot használjuk.

## A Q-táblázat felépítése

Az előző leckében az állapot egy egyszerű, 0 és 8 közötti számpár volt, ezért a Q-táblázatot kényelmesen ábrázolhattuk egy 8x8x2 alakú numpy tenzorként. Ha intervallumokra osztással diszkretizálunk, az állapotvektor mérete szintén ismert, így ugyanígy járhatunk el, és az állapotot egy 20x20x10x10x2 alakú tömbként ábrázolhatjuk (ahol a 2 a műveleti tér dimenziója, az első dimenziók pedig a megfigyelési tér egyes paramétereihez kiválasztott intervallumok számának felelnek meg).

Néha azonban a megfigyelési tér pontos dimenziói nem ismertek. A `discretize` függvény esetében sosem lehetünk biztosak abban, hogy az állapotunk bizonyos határok között marad, mivel az eredeti értékek közül néhánynak nincs korlátja. Ezért egy kissé eltérő megközelítést alkalmazunk, és a Q-táblázatot egy szótárral ábrázoljuk. 

1. Használjuk az *(állapot,művelet)* párt a szótár kulcsaként, az érték pedig a Q-táblázat megfelelő elemének értéke lesz. (9. kódblokk)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Itt definiálunk egy `qvalues()`függvényt is, amely visszaadja az adott állapothoz tartozó Q-táblázatértékek listáját az összes lehetséges műveletre. Ha az elem nem szerepel a Q-táblázatban, alapértelmezett értékként 0-t adunk vissza.

## Kezdjük el a Q-tanulást

Most már készen állunk arra, hogy megtanítsuk Petert egyensúlyozni!

1. Először állítsunk be néhány hiperparamétert: (10. kódblokk)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Itt a `alpha` az **tanulási ráta,** amely meghatározza, hogy az egyes lépésekben milyen mértékben módosítsuk a Q-táblázat aktuális értékeit. Az előző leckében 1-ről indultunk, majd a tanítás során csökkentettük a `alpha` értékét. Ebben a példában az egyszerűség kedvéért állandóan hagyjuk, de később kísérletezhetsz a `alpha` értékek módosításával.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Az algoritmus továbbfejlesztése

Az előző leckéből származó algoritmusunkon két dolgot is továbbfejleszthetünk:

- **Az átlagos kumulatív jutalom kiszámítása**, több szimuláció során. 5000 epizódonként kiírjuk az előrehaladást, és kiszámítjuk a kumulatív jutalom átlagát minden 5000 epizódból álló ablakban. A Gymnasiumban az `CartPole-v1`epizódok legfeljebb 500 lépésig tarthatnak, a regisztrált jutalomküszöb pedig **475**.
  
- **A maximális átlagos kumulatív eredmény kiszámítása**, `Qmax`, és az ehhez az eredményhez tartozó Q-táblázat egy példányának elmentése (`Qbest`). A tanítás futtatásakor észre fogod venni, hogy az átlagos kumulatív eredmény néha csökkenni kezd. Szeretnénk megőrizni a tanítás során megfigyelt legjobb modellhez tartozó Q-táblázat értékeit.

1. Gyűjtsük össze minden szimuláció kumulatív jutalmait a `rewards` vektorba, hogy később ábrázolhassuk őket. (11. kódblokk)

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

Az eredményekből a következőket veheted észre:

- **A tanítási átlagok összehasonlítása a küszöbértékkel**. A tanítás során továbbra is véletlenszerűen fedezünk fel (`1 - epsilon` az esetek egy részében) és 5000 epizód átlagát számítjuk, így a tanítási átlag alacsonyabb lehet, mint a betanult házirend mohó kiértékelése. Annak ellenőrzéséhez, hogy a házirend eléri-e a Gymnasium `CartPole-v1`jutalomküszöbét, amely **475** (az 500 maximális lépésből)áll, értékeld ki a házirendet `Qbest` 100 független epizódon, felfedezés nélkül.
  
- **A jutalom csökkenni kezd**. Néha a jutalom csökkenni kezd, ami azt jelenti, hogy a Q-táblázatban már megtanult értékeket „tönkretehetjük” olyan értékekkel, amelyek rontják a helyzetet.

Ez a jelenség világosabban látható, ha ábrázoljuk a tanítás előrehaladását.

## A tanítás előrehaladásának ábrázolása

A tanítás során minden iteráció kumulatív jutalmát összegyűjtöttük a `rewards` vektorba. Így néz ki, ha az iteráció sorszámának függvényében ábrázoljuk:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![nyers előrehaladás](../../../../translated_images/hu/train_progress_raw.2adfdf2daea09c59.webp)

Ebből a grafikonból semmit sem lehet megállapítani, mert a sztochasztikus tanítási folyamat jellegéből adódóan a tanítási munkamenetek hossza jelentősen változik. Ahhoz, hogy többet megtudjunk a grafikonból, kiszámíthatjuk a **futóátlagot** kísérlet során, mondjuk 100 kísérletből. Ezt kényelmesen megtehetjük a `np.convolve`: (12. kódblokk)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![tanítási folyamat](../../../../translated_images/hu/train_progress_runav.c71694a8fa9ab359.webp)

## Hiperparaméterek változtatása

A tanulás stabilabbá tételéhez érdemes a tanítás során módosítani néhány hiperparaméterünket. Különösen az alábbiakat:

- **Tanulási ráta**, `alpha`, amelyhez kezdhetünk 1-hez közeli értékekkel, majd folyamatosan csökkenthetjük a paramétert. Idővel jó valószínűségi értékeket kapunk a Q-táblában, ezért csak kis mértékben módosítsuk ezeket, ne írjuk felül teljesen új értékekkel.

- **Az epsilon növelése**. Érdemes lehet fokozatosan növelni az `epsilon` értéket, hogy kevesebbet fedezzünk fel, és többet használjuk ki a már megtanultakat. Valószínűleg érdemes alacsonyabb `epsilon`értékkel kezdeni, majd majdnem 1-ig növelni.

> **1. feladat**: Kísérletezz a hiperparaméterek értékeivel, és nézd meg, el tudsz-e érni magasabb összesített jutalmat. Mennyire tudsz közel kerülni a `CartPole-v1` 475-ös jutalomküszöbhöz (legfeljebb 500)?

> **2. feladat**: Értékeld a betanított stratégiádat (`Qbest`) 100 egymástól független epizódon keresztül (kikapcsolt felfedezés mellett) és ellenőrizd, hogy az átlagos jutalom eléri-e a `CartPole-v1` 475-ös küszöböt!

## Az eredmény megtekintése működés közben

Érdekes lenne ténylegesen megnézni, hogyan viselkedik a betanított modell. Futtassuk le a szimulációt, és kövessük ugyanazt a cselekvésválasztási stratégiát, mint a tanítás során: mintavételezzünk a Q-táblában szereplő valószínűségi eloszlás szerint: (13. kódblokk)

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

Valami ilyesmit kell látnod:

![egy egyensúlyozó cart-pole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Kihívás

> **3. feladat**: Itt a Q-tábla utolsó másolatát használtuk, amely talán nem a legjobb. Ne feledd, hogy a legjobban teljesítő Q-táblát a `Qbest` változóba! Próbáld ki ugyanezt a példát a legjobban teljesítő Q-táblával: másold át `Qbest` a `Q` változóba, és nézd meg, észreveszed-e a különbséget.

> **4. feladat**: Itt nem minden lépésben a legjobb cselekvést választottuk, hanem a hozzá tartozó valószínűségi eloszlás szerint mintavételeztünk. Érdemesebb lenne mindig a legjobb cselekvést választani, vagyis azt, amelyiknek a Q-táblában a legmagasabb az értéke? Ezt a `np.argmax` függvénnyel teheted meg, amely megkeresi a legmagasabb Q-táblaértékhez tartozó cselekvés sorszámát. Valósítsd meg ezt a stratégiát, és nézd meg, javítja-e az egyensúlyozást.

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Feladat
[Hegymászó autó betanítása](assignment.md)

## Összefoglalás

Most már megtanultuk, hogyan taníthatunk be ügynököket jó eredmények elérésére pusztán azzal, hogy olyan jutalmazási függvényt adunk nekik, amely meghatározza a játék kívánt állapotát, és lehetőséget biztosítunk számukra a keresési tér intelligens feltárására. Sikeresen alkalmaztuk a Q-tanulási algoritmust diszkrét és folytonos környezetekben is, diszkrét cselekvések mellett.

Fontos azokat a helyzeteket is tanulmányozni, amelyekben a cselekvési állapot is folytonos, a megfigyelési tér pedig sokkal összetettebb, például az Atari-játék képernyőjének képe. Ezekben a feladatokban gyakran erőteljesebb gépi tanulási technikákat, például neurális hálózatokat kell alkalmaznunk a jó eredmények eléréséhez. Ezeket a haladóbb témákat a hamarosan induló, fejlettebb mesterséges intelligenciáról szóló kurzusunk tárgyalja.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->