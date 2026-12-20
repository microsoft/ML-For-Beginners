# Bevezetés a megerősítéses tanulásba és a Q-tanulásba

![A megerősítéses tanulás összefoglalása egy vázlatrajzon](../../../../translated_images/hu/ml-reinforcement.94024374d63348db.webp)
> A vázlatrajzot készítette: [Tomomi Imura](https://www.twitter.com/girlie_mac)

A megerősítéses tanulás három fontos fogalmat foglal magában: az ágenst, az állapotokat és az állapotonkénti lehetséges műveletek halmazát. Egy adott állapotban végrehajtott műveletért az ágens jutalmat kap. Képzeljük el ismét a Super Mario számítógépes játékot. Te vagy Mario, egy pályán állsz egy szakadék szélén. Fölötted egy érme lebeg. Az, hogy Mario vagy, egy pályán, egy adott pozícióban... ez az állapotod. Ha egy lépést teszel jobbra, az (művelet) átjuttat a szakadék fölött, ami alacsony pontszámot eredményezne. Ha viszont megnyomod az ugrás gombot, pontot szerezhetsz, és életben maradhatsz. Ez pozitív kimenetel, ezért pozitív pontszámot kellene kapnod érte.

A megerősítéses tanulás és egy szimulátor, vagyis (a játék)segítségével megtanulhatod úgy játszani a játékot, hogy maximalizáld a jutalmat: életben maradj, és a lehető legtöbb pontot szerezd meg.

[![Bevezetés a megerősítéses tanulásba](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kattints a fenti képre, ha meg szeretnéd hallgatni Dmitryt, amint a megerősítéses tanulásról beszél

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Előfeltételek és beállítás

Ebben a leckében Python-kóddal fogunk kísérletezni. Le kell tudnod futtatni a leckéhez tartozó Jupyter Notebook-kódot a számítógépeden vagy a felhőben.

Megnyithatod [a lecke jegyzetfüzetét](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) és végigkövetheted a leckét az elkészítéséhez.

> **Megjegyzés:** Ha a kódot a felhőből nyitod meg, le kell töltened a [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) fájlt is, amelyet a jegyzetfüzet kódja használ. Helyezd a jegyzetfüzettel azonos könyvtárba. Győződj meg róla, hogy `numpy`, `matplotlib`és `opencv-python` telepítve van (`pip install numpy matplotlib opencv-python`)mivel a `rlboard.py` OpenCV-t használja (`cv2`) a tábla megjelenítéséhez.

## Bevezetés

Ebben a leckében felfedezzük **[Péter és a farkas](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, világát, amelyet egy orosz zeneszerző zenés meséje ihletett: [Szergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). A **megerősítéses tanulás segítségével** engedjük, hogy Péter felfedezze a környezetét, ízletes almákat gyűjtsön, és elkerülje a farkassal való találkozást.

**A megerősítéses tanulás** ((RL)) olyan tanulási módszer, amely lehetővé teszi, hogy megtanuljuk egy **ágens** optimális viselkedését egy adott **környezetben** számos kísérlet végrehajtásával. Az ágensnek ebben a környezetben rendelkeznie kell valamilyen **céllal**, , amelyet egy **jutalmazási függvény**.

## A környezet

Az egyszerűség kedvéért tekintsük Péter világát egy négyzet alakú, ekkora méretű táblának: `width` × `height`, ahogy itt látható:

![Péter környezete](../../../../translated_images/hu/environment.40ba3cb66256c93f.webp)

A tábla minden mezője lehet:

* **föld**, , amelyen Péter és a többi lény járhat.
* **víz**, , amelyen nyilvánvalóan nem lehet járni.
* egy **fa** vagy **fű**, , ahol meg lehet pihenni.
* egy **alma**, , amely olyasvalamit jelképez, amit Péter szívesen találna, hogy táplálkozhasson.
* egy **farkas**, , amely veszélyes, ezért el kell kerülni.

Van egy különálló Python-modul, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), amely a környezettel való munkához szükséges kódot tartalmazza. Mivel a kód nem fontos az alapelveink megértéséhez, importáljuk a modult, és használjuk egy mintatábla létrehozásához (1. kódblokk):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Ennek a kódnak a fentihez hasonló képet kell kiírnia a környezetről.

## Műveletek és szabályzat

A példánkban Péter célja az alma megtalálása, miközben elkerüli a farkast és az egyéb akadályokat. Ehhez lényegében addig járkálhat, amíg meg nem talál egy almát.

Ezért bármely pozícióban a következő műveletek közül választhat: fel, le, balra és jobbra.

Ezeket a műveleteket egy szótárban határozzuk meg, és a megfelelő koordinátaváltozás-párokhoz rendeljük őket. Például a jobbra lépés (`R`) egy párnak felel meg `(1,0)`. (2. kódblokk):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Összefoglalva, a forgatókönyv stratégiája és célja a következő:

- **Az ágensünk**, stratégiáját (Péter) az úgynevezett **szabályzat**. A szabályzat egy olyan függvény, amely bármely adott állapotban visszaadja a végrehajtandó műveletet. Esetünkben a probléma állapotát a tábla jelképezi, beleértve a játékos aktuális pozícióját is.

- **A megerősítéses tanulás**, célja végső soron egy olyan jó szabályzat megtanulása, amely lehetővé teszi a probléma hatékony megoldását. Kiindulási alapként azonban tekintsük a legegyszerűbb szabályzatot, amelyet **véletlenszerű bolyongásnak**.

## Véletlenszerű bolyongás

Először oldjuk meg a problémát egy véletlenszerű bolyongási stratégia megvalósításával. E módszerrel véletlenszerűen választjuk ki a következő műveletet a megengedett műveletek közül, amíg el nem érjük az almát (3. kódblokk).

1. Valósítsd meg a véletlenszerű bolyongást az alábbi kóddal:

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    A `walk` hívásnak a megfelelő útvonal hosszát kell visszaadnia, amely futtatásonként változhat. 

1. Futtasd le többször a bolyongási kísérletet (például 100-szor), és írd ki az eredményül kapott statisztikákat (4. kódblokk):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    Figyeld meg, hogy egy útvonal átlagos hossza körülbelül 30–40 lépés, ami meglehetősen sok, tekintve, hogy a legközelebbi almáig vezető átlagos távolság körülbelül 5–6 lépés.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Jutalmazási függvény

Ahhoz, hogy a szabályzatunk intelligensebb legyen, meg kell értenünk, mely lépések „jobbak” a többinél. Ehhez meg kell határoznunk a célunkat.

A cél meghatározható egy **jutalmazási függvény**, segítségével, amely minden állapothoz pontszámot rendel. Minél nagyobb ez a szám, annál jobb a jutalmazási függvény értéke. (5. kódblokk)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

A jutalmazási függvények érdekessége, hogy a legtöbb esetben *csak a játék végén kapunk jelentős jutalmat*. Ez azt jelenti, hogy az algoritmusunknak valahogyan meg kell jegyeznie azokat a „jó” lépéseket, amelyek a végén pozitív jutalomhoz vezetnek, és növelnie kell a jelentőségüket. Hasonlóképpen, el kell venni a kedvét az olyan lépéseknek, amelyek rossz eredményhez vezetnek.

## Q-tanulás

Az itt bemutatott algoritmus neve **Q-tanulás**. Ebben az algoritmusban a szabályzatot egy (vagy egy adatstruktúra) nevű **Q-táblázat**. határozza meg. Ez rögzíti, hogy egy adott állapotban melyik művelet mennyire „jó”.

Q-táblázatnak azért nevezzük, mert gyakran kényelmes táblázatként vagy többdimenziós tömbként ábrázolni. Mivel a táblánk mérete `width` × `height`, a Q-táblázatot egy ilyen alakú numpy tömbbel ábrázolhatjuk: `width` × `height` × `len(actions)`: (6. kódblokk)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Figyeld meg, hogy a Q-táblázat minden értékét azonos értékre, esetünkben 0,25-re állítjuk. Ez a „véletlenszerű bolyongás” szabályzatnak felel meg, mert minden állapotban minden lépés egyformán jónak számít. A Q-táblázatot átadhatjuk a `plot` függvénynek, hogy megjelenítsük a táblán: `m.plot(Q)`.

![Péter környezete](../../../../translated_images/hu/env_init.04e8f26d2d60089e.webp)

Minden mező közepén egy „nyíl” jelzi a preferált haladási irányt. Mivel minden irány egyformán jó, egy pont jelenik meg.

Most le kell futtatnunk a szimulációt, fel kell fedeznünk a környezetünket, és meg kell tanulnunk a Q-táblázat értékeinek jobb eloszlását, amely lehetővé teszi, hogy sokkal gyorsabban megtaláljuk az almához vezető utat.

## A Q-tanulás lényege: a Bellman-egyenlet

Amint elindulunk, minden művelethez jutalom tartozik, vagyis elméletileg a legnagyobb közvetlen jutalom alapján választhatjuk ki a következő műveletet. A legtöbb állapotban azonban a lépés nem visz közelebb az alma eléréséhez, ezért nem tudjuk azonnal eldönteni, melyik irány a jobb.

> Ne feledd, nem a közvetlen eredmény számít, hanem a végső eredmény, amelyet a szimuláció végén kapunk.

A késleltetett jutalom figyelembevételéhez a **[dinamikus programozás](https://en.wikipedia.org/wiki/Dynamic_programming)**, elveit kell használnunk, amelyek segítségével rekurzívan gondolkodhatunk a problémáról.

Tegyük fel, hogy most a következő állapotban vagyunk: *s*, , és a következő állapotba szeretnénk lépni: *s'*. Ekkor megkapjuk a közvetlen jutalmat, azaz *r(s,a)*, értéket, amelyet a jutalmazási függvény határoz meg, valamint valamennyi jövőbeli jutalmat. Ha feltesszük, hogy a Q-táblázat helyesen tükrözi az egyes műveletek „vonzerejét”, akkor az *s'* állapotban olyan műveletet választunk, *a* amely a legnagyobb *Q(s',a')*. értéknek felel meg. Így az *s* állapotban elérhető lehető legnagyobb jövőbeli jutalom értéke a következőképpen adható meg: `max`<sub>a'</sub>*Q(s',a')* (itt a maximumot az összes lehetséges műveletre számítjuk ki *a'* az *s'*).

Ebből kapjuk a **Bellman-képletet** a Q-táblázat értékének kiszámítására az *s*, állapotban, az adott *a*:

<img src="../../../../translated_images/hu/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

művelet mellett. A γ az úgynevezett **diszkonttényező** , amely meghatározza, milyen mértékben részesítsük előnyben a jelenlegi jutalmat a jövőbeli jutalommal szemben, illetve fordítva.

## Tanulási algoritmus

A fenti egyenlet alapján most már megírhatjuk a tanulási algoritmus pszeudokódját:

* Inicializáld a Q Q-táblázatot azonos számokkal minden állapotra és műveletre
* Állítsd be a tanulási rátát: α ← 1
* Ismételd meg sokszor a szimulációt
   1. Indulj véletlenszerű pozícióból
   1. Ismételd
        1. Válassz egy műveletet *a* az *s*
        2. Hajtsd végre a műveletet egy új állapotba lépéssel *s'*
        3. Ha a játék véget ér, vagy az összesített jutalom túl alacsony, lépj ki a szimulációból  
        4. Számítsd ki a jutalmat: *r* az új állapotban
        5. Frissítsd a Q-függvényt a Bellman-egyenlet szerint: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Frissítsd az összesített jutalmat, és csökkentsd α értékét.

## Kiaknázás vagy felfedezés

A fenti algoritmusban nem határoztuk meg pontosan, hogyan válasszunk műveletet a 2.1. lépésben. Ha véletlenszerűen választunk műveletet, véletlenszerűen **felfedezzük** a környezetet, és valószínűleg gyakran meg is halunk, miközben olyan területeket is bejárunk, ahová egyébként nem mennénk. Egy másik megközelítés az lenne, ha **kiaknáznánk** a már ismert Q-táblázat értékeit, és így a legjobb műveletet választanánk (a nagyobb Q-táblázatbeli érték alapján) az *s*. állapotban. Ez azonban megakadályozná, hogy más állapotokat is felfedezzünk, így valószínűleg nem találnánk meg az optimális megoldást.

Ezért a legjobb megközelítés az, ha egyensúlyt teremtünk a felfedezés és a kiaknázás között. Ezt úgy érhetjük el, hogy az *s* állapotban olyan valószínűségekkel választjuk ki a műveletet, amelyek arányosak a Q-táblázat értékeivel. Kezdetben, amikor a Q-táblázat értékei azonosak, ez véletlenszerű választásnak felel meg, de ahogy egyre többet tanulunk a környezetünkről, nagyobb eséllyel követjük az optimális útvonalat, miközben időnként lehetővé tesszük az ágensnek, hogy egy még fel nem fedezett utat válasszon.

## Python-megvalósítás

Most már készen állunk a tanulási algoritmus megvalósítására. Előtte azonban szükségünk van egy függvényre is, amely a Q-táblázat tetszőleges számait a megfelelő műveletek valószínűségeinek vektorává alakítja.

1. Hozz létre egy függvényt `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Néhány `eps` értéket adunk az eredeti vektorhoz, hogy elkerüljük a nullával való osztást a kezdeti esetben, amikor a vektor minden eleme azonos.

Futtassuk le a tanulási algoritmust 5000 kísérleten keresztül, amelyeket **korszaknak**: (nevezünk: 8. kódblokk)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

Az algoritmus végrehajtása után a Q-táblázatot olyan értékekkel kell frissíteni, amelyek meghatározzák az egyes lépésekben végrehajtható műveletek vonzerejét. Megpróbálhatjuk megjeleníteni a Q-táblázatot úgy, hogy minden mezőbe egy, a kívánt haladási irányba mutató vektort rajzolunk. Az egyszerűség kedvéért nyílhegy helyett egy kis kört rajzolunk.

<img src="../../../../translated_images/hu/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## A szabályzat ellenőrzése

Mivel a Q-Table az egyes állapotokban elérhető műveletek „vonzerejét” sorolja fel, könnyen felhasználhatjuk a világunkban való hatékony navigáció meghatározására. A legegyszerűbb esetben kiválaszthatjuk a Q-Table legnagyobb értékének megfelelő műveletet: (9. kódblokk)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Ha többször is kipróbálod a fenti kódot, észreveheted, hogy néha „lefagy”, és a megszakításához meg kell nyomnod a STOP gombot a notebookban. Ez azért történik, mert előfordulhat, hogy a két állapot az optimális Q-Value szempontjából „egymásra mutat”; ilyenkor az ágens határozatlan ideig mozog a két állapot között.

## 🚀Kihívás

> **1. feladat:** Módosítsd a `walk` függvényt úgy, hogy egy adott lépésszámmal korlátozza az út maximális hosszát (mondjuk 100), és figyeld meg, ahogy a fenti kód időnként ezt az értéket adja vissza.

> **2. feladat:** Módosítsd a `walk` függvényt úgy, hogy ne térjen vissza olyan helyekre, ahol már járt. Ezzel megakadályozható, hogy `walk` ciklusba kerüljön, az ágens azonban így is „csapdába eshet” egy olyan helyen, ahonnan nem tud kijutni.

## Navigáció

Jobb navigációs stratégia lenne az, amelyet a tanítás során használtunk, vagyis amely az kiaknázást és a felfedezést ötvözi. E stratégia szerint minden műveletet a Q-Table értékeivel arányos valószínűséggel választunk ki. Ez a stratégia továbbra is oda vezethet, hogy az ágens visszatér egy már felfedezett helyre, de amint az alábbi kódból láthatod, az átlagos úthossz nagyon rövid lesz a kívánt helyig (ne feledd, hogy a `print_statistics` 100 alkalommal futtatja a szimulációt): (10. kódblokk)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

A kód futtatása után a korábbinál jóval kisebb, 3–6 közötti átlagos úthosszt kell kapnod.

## A tanulási folyamat vizsgálata

Mint említettük, a tanulási folyamat egyensúlyt teremt a felfedezés és a problématér szerkezetéről szerzett ismeretek kiaknázása között. Láttuk, hogy a tanulás eredményei (az a képesség, hogy segítsen az ágensnek rövid utat találni a célhoz) javultak, de azt is érdekes megfigyelni, hogyan változik az átlagos úthossz a tanulási folyamat során:

<img src="../../../../translated_images/hu/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

A tanulás eredményei a következőkben foglalhatók össze:

- **Az átlagos úthossz növekszik**. Itt azt látjuk, hogy az átlagos úthossz kezdetben növekszik. Ez valószínűleg annak köszönhető, hogy amikor még semmit sem tudunk a környezetről, könnyen rossz állapotokba kerülünk, például vízbe vagy farkassal teli mezőre. Ahogy egyre többet tanulunk és elkezdjük felhasználni ezt a tudást, hosszabb ideig tudjuk felfedezni a környezetet, de még nem tudjuk igazán, hol vannak az almák.

- **Az úthossz csökken, ahogy egyre többet tanulunk**. Ha már eleget tanultunk, az ágens könnyebben eléri a célt, és az úthossz csökkenni kezd. Mivel azonban továbbra is felfedezünk, gyakran letérünk a legjobb útról, és új lehetőségeket próbálunk ki, így az út hosszabb lesz az optimálisnál.

- **Az úthossz hirtelen megnő**. A grafikonon azt is megfigyelhetjük, hogy egy ponton az úthossz hirtelen megnőtt. Ez a folyamat sztochasztikus jellegét mutatja: időnként „elronthatjuk” a Q-Table együtthatóit azzal, hogy új értékekkel írjuk felül őket. Ezt ideális esetben a tanulási ráta csökkentésével kell mérsékelni (például a tanítás vége felé már csak kis mértékben módosítjuk a Q-Table értékeit).

Összességében fontos észben tartani, hogy a tanulási folyamat sikere és minősége jelentősen függ olyan paraméterektől, mint a tanulási ráta, a tanulási ráta csökkenése és a diszkonttényező. Ezeket gyakran **hiperparamétereknek**, nevezzük, hogy megkülönböztessük őket a **paraméterektől**, amelyeket a tanítás során optimalizálunk (például a Q-Table együtthatóitól). A legjobb hiperparaméter-értékek megtalálásának folyamatát **hiperparaméter-optimalizálásnak**, nevezzük; ez külön témát érdemel.

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Feladat 
[Egy életszerűbb világ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->