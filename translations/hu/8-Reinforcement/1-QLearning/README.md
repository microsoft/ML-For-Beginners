# Bevezetés a megerősítéses tanulásba és a Q-tanulásba

![A megerősítéses tanulás összefoglalása egy vázlatrajzon](../../../../translated_images/hu/ml-reinforcement.94024374d63348db.webp)
> A vázlatrajzot készítette: [Tomomi Imura](https://www.twitter.com/girlie_mac)

A megerősítéses tanulás három fontos fogalmat foglal magában: az ügynököt, az állapotokat és az egyes állapotokhoz tartozó műveletek halmazát. Amikor az ügynök egy megadott állapotban végrehajt egy műveletet, jutalmat kap. Képzeljük el ismét a Super Mario számítógépes játékot. Te vagy Mario, egy pályán állsz, közvetlenül egy sziklaszirt szélén. Fölötted egy érme van. Te, Mario szerepében, egy pályán, egy adott pozícióban... ez az állapotod. Ha egy lépést jobbra mozdulsz (egy művelet) a szakadékba zuhansz, ami alacsony pontszámot eredményez. Ha viszont megnyomod az ugrás gombot, pontot szerezhetsz, és életben maradsz. Ez pozitív kimenetel, ezért pozitív pontszámot kell kapnod.

A megerősítéses tanulás és egy szimulátor (játék)segítségével megtanulhatod úgy játszani, hogy a lehető legnagyobb jutalmat érd el: maradj életben, és szerezz minél több pontot.

[![Bevezetés a megerősítéses tanulásba](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kattints a fenti képre, hogy meghallgasd Dmitryt a megerősítéses tanulásról beszélni

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Előfeltételek és beállítás

Ebben a leckében Python-kóddal fogunk kísérletezni. Le kell tudnod futtatni a leckében szereplő Jupyter Notebook kódját, akár a számítógépeden, akár a felhőben.

Megnyithatod [a lecke notebookját](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) és végigkövetheted ezt a leckét az elkészítéséhez.

> **Megjegyzés:** Ha ezt a kódot a felhőből nyitod meg, le kell töltened a [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) fájlt is, amelyet a notebook kódja használ. Tedd a notebookkal azonos könyvtárba.

## Bevezetés

Ebben a leckében felfedezzük **[Péter és a farkas](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, világát, amelyet egy orosz zeneszerző zenés meséje ihletett: [Szergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). A **megerősítéses tanulást** arra használjuk, hogy Péter felfedezze a környezetét, ízletes almákat gyűjtsön, és elkerülje a farkassal való találkozást.

**A megerősítéses tanulás** (RL) olyan tanulási technika, amely lehetővé teszi, hogy megtanuljuk egy **ügynök** optimális viselkedését egy adott **környezetben** számos kísérlet lefuttatásával. Az adott környezetben az ügynöknek kell legyen egy **célja**, , amelyet egy **jutalomfüggvény**.

## A környezet

Az egyszerűség kedvéért tekintsük Péter világát egy négyzet alakú, ilyen méretű táblának: `width` szer `height`:

![Péter környezete](../../../../translated_images/hu/environment.40ba3cb66256c93f.webp)

A tábla minden mezője lehet:

* **föld**, , amelyen Péter és más lények járhatnak.
* **víz**, , amelyen nyilvánvalóan nem lehet járni.
* egy **fa** vagy **fű**, , ahol meg lehet pihenni.
* egy **alma**, , amely olyasmit jelképez, amit Péter szívesen megtalálna, hogy táplálkozhasson.
* egy **farkas**, , amely veszélyes, ezért el kell kerülni.

Van egy külön Python-modul, a [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), amely az ehhez a környezethez tartozó kódot tartalmazza. Mivel ennek a kódnak az ismerete nem szükséges a fogalmaink megértéséhez, importáljuk a modult, és hozzuk létre vele a mintatáblát (1. kódblokk):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Ennek a kódnak a fentihez hasonló képet kell megjelenítenie a környezetről.

## Műveletek és stratégia

A példánkban Péter célja az alma megtalálása, miközben elkerüli a farkast és az egyéb akadályokat. Ehhez lényegében addig járkálhat, amíg rá nem talál egy almára.

Ezért bármely pozícióban a következő műveletek egyikét választhatja: fel, le, balra vagy jobbra.

Ezeket a műveleteket egy szótárban definiáljuk, és a megfelelő koordinátaváltozás-párokhoz rendeljük. Például a jobbra lépés (`R`) egy párnak felelne meg `(1,0)`. (2. kódblokk):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Összefoglalva, a forgatókönyv stratégiája és célja a következő:

- **Az ügynökünk**, stratégiáját (Péterét) az úgynevezett **stratégia**. A stratégia egy olyan függvény, amely bármely adott állapotban visszaadja a végrehajtandó műveletet. Esetünkben a probléma állapotát a tábla, ezen belül a játékos aktuális pozíciója határozza meg.

- **A megerősítéses tanulás**, célja, hogy végül olyan jó stratégiát tanuljunk meg, amely lehetővé teszi a probléma hatékony megoldását. Kiindulási alapként azonban tekintsük a legegyszerűbb stratégiát, az úgynevezett **véletlenszerű bolyongást**.

## Véletlenszerű bolyongás

Először oldjuk meg a problémánkat egy véletlenszerű bolyongási stratégia megvalósításával. Véletlenszerű bolyongás esetén véletlenszerűen választjuk ki a következő megengedett műveletet, amíg el nem érjük az almát (3. kódblokk).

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

    A `walk` hívásának vissza kell adnia a megfelelő útvonal hosszát, amely futtatásonként eltérő lehet. 

1. Futtasd le többször a bolyongási kísérletet (például 100-szor), és írasd ki a kapott statisztikákat (4. kódblokk):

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

    Figyeld meg, hogy az útvonal átlagos hossza körülbelül 30–40 lépés, ami elég sok, tekintve, hogy a legközelebbi almáig vezető átlagos távolság körülbelül 5–6 lépés.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Jutalomfüggvény

Ahhoz, hogy a stratégiánk intelligensebb legyen, meg kell értenünk, mely lépések „jobbak” másoknál. Ehhez meg kell határoznunk a célunkat.

A cél egy **jutalomfüggvény**, segítségével határozható meg, amely minden állapothoz egy pontszámot rendel. Minél nagyobb a szám, annál jobb a jutalomfüggvény. (5. kódblokk)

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

A jutalomfüggvények egyik érdekessége, hogy a legtöbb esetben *csak a játék végén kapunk jelentős jutalmat*. Ez azt jelenti, hogy az algoritmusunknak valahogyan meg kell jegyeznie azokat a „jó” lépéseket, amelyek a végén pozitív jutalomhoz vezetnek, és növelnie kell a fontosságukat. Hasonlóképpen, minden olyan lépést büntetni kell, amely rossz eredményhez vezet.

## Q-tanulás

Az itt tárgyalt algoritmus neve **Q-tanulás**. Ebben az algoritmusban a stratégiát egy függvény határozza meg, (vagy egy adatszerkezet,) amelynek neve **Q-tábla**. Ez rögzíti, hogy egy adott állapotban mennyire „jók” az egyes műveletek.

Azért hívják Q-táblának, mert gyakran célszerű táblázatként vagy többdimenziós tömbként ábrázolni. Mivel a táblánk mérete `width` szer `height`, a Q-táblát egy ilyen alakú numpy-tömbként ábrázolhatjuk: `width` szer `height` szer `len(actions)`: (6. kódblokk)

```python
Q = np.ones((width,height,len(actions)),dtype=np.float)*1.0/len(actions)
```

Figyeld meg, hogy a Q-tábla minden értékét azonos értékre, esetünkben 0,25-re állítjuk. Ez a „véletlenszerű bolyongás” stratégiának felel meg, mivel minden állapotban minden lépés egyformán jó. A Q-táblát átadhatjuk a `plot` függvénynek, hogy megjelenítsük a táblán: `m.plot(Q)`.

![Péter környezete](../../../../translated_images/hu/env_init.04e8f26d2d60089e.webp)

Minden mező közepén egy „nyíl” jelzi az előnyben részesített mozgásirányt. Mivel minden irány egyformán jó, pont jelenik meg.

Most le kell futtatnunk a szimulációt, fel kell fedeznünk a környezetünket, és meg kell tanulnunk a Q-tábla értékeinek jobb eloszlását, amely lehetővé teszi, hogy sokkal gyorsabban megtaláljuk az almához vezető utat.

## A Q-tanulás lényege: Bellman-egyenlet

Amint elindulunk, minden művelethez tartozik egy jutalom, vagyis elméletileg a legnagyobb azonnali jutalom alapján választhatjuk ki a következő műveletet. A legtöbb állapotban azonban a lépés nem vezet el az almához, ezért nem tudjuk azonnal eldönteni, melyik irány a jobb.

> Ne feledd, nem az azonnali eredmény számít, hanem a végső eredmény, amelyet a szimuláció végén kapunk.

A késleltetett jutalom figyelembevételéhez a **[dinamikus programozás](https://en.wikipedia.org/wiki/Dynamic_programming)**, elveit kell használnunk, amelyek segítségével rekurzívan gondolkodhatunk a problémánkról.

Tegyük fel, hogy most az *s*, állapotban vagyunk, és a következő *s'*. állapotba szeretnénk lépni. Ezzel megkapjuk az azonnali jutalmat: *r(s,a)*, amelyet a jutalomfüggvény határoz meg, valamint valamennyi jövőbeli jutalmat. Tegyük fel, hogy a Q-táblánk helyesen tükrözi az egyes műveletek „vonzerejét”. Ekkor az *s'* állapotban azt a műveletet választjuk, *a* amely a *Q(s',a')*. maximális értékének felel meg. Így az *s* állapotban elérhető legjobb jövőbeli jutalom értéke a következőképpen adható meg: `max`<sub>a'</sub>*Q(s',a')* (a maximumot az összes lehetséges műveletre számítjuk ki *a'* az *s'*).

állapotban. Ebből következik a **Bellman-képlet** a Q-tábla értékének kiszámítására az *s*, állapotban, a *a*:

<img src="../../../../translated_images/hu/bellman-equation.7c0c4c722e5a6b7c.webp"/>

művelet mellett. A γ az úgynevezett **diszkonttényező** , amely meghatározza, milyen mértékben részesítsük előnyben a jelenlegi jutalmat a jövőbelivel szemben, illetve fordítva.

## Tanulási algoritmus

A fenti egyenlet alapján most már megírhatjuk a tanulási algoritmusunk pszeudokódját:

* Inicializáld a Q Q-táblát azonos számokkal minden állapot és művelet esetén
* Állítsd a tanulási rátát α ← 1 értékre
* Ismételd meg sokszor a szimulációt
   1. Indulj véletlenszerű pozícióból
   1. Ismételd
        1. Válassz ki egy műveletet *a* az *s*
        2. Hajtsd végre a műveletet egy új állapotba lépéssel *s'*
        3. Ha elérjük a játék végét, vagy az összjutalom túl alacsony, lépj ki a szimulációból  
        4. Számítsd ki az új állapotban kapott *r* jutalmat
        5. Frissítsd a Q-függvényt a Bellman-egyenlet alapján: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Frissítsd az összjutalmat, és csökkentsd α értékét.

## Kiaknázás vagy felfedezés

A fenti algoritmusban nem részleteztük, pontosan hogyan kell kiválasztanunk egy műveletet a 2.1. lépésben. Ha véletlenszerűen választunk műveletet, véletlenszerűen **felfedezzük** a környezetet, és valószínűleg gyakran meghalunk, miközben olyan területeket is felfedezünk, ahová egyébként nem mennénk. Egy másik megközelítés az lehet, hogy **kiaknázzuk** a már ismert Q-tábla értékeit, és így a legjobb műveletet választjuk ki (a magasabb Q-tábla-érték alapján) az *s*. állapotban. Ez azonban megakadályozná más állapotok felfedezését, és valószínűleg nem találnánk meg az optimális megoldást.

Ezért a legjobb megközelítés az, ha egyensúlyt teremtünk a felfedezés és a kiaknázás között. Ezt úgy érhetjük el, ha az *s* állapotban a Q-tábla értékeivel arányos valószínűséggel választjuk ki a műveletet. Kezdetben, amikor a Q-tábla értékei mind egyformák, ez véletlenszerű választásnak felel meg. Ahogy azonban egyre többet tanulunk a környezetünkről, egyre valószínűbb, hogy az optimális útvonalat követjük, miközben időnként lehetővé tesszük az ügynök számára egy még fel nem fedezett útvonal kiválasztását is.

## Python-megvalósítás

Most már készen állunk a tanulási algoritmus megvalósítására. Előtte szükségünk van egy függvényre is, amely a Q-tábla tetszőleges számait a megfelelő műveletek valószínűségvektorává alakítja.

1. Hozz létre egy függvényt `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Hozzáadunk néhány `eps` értéket az eredeti vektorhoz, hogy elkerüljük a nullával való osztást a kezdeti esetben, amikor a vektor minden eleme azonos.

Futtassuk le a tanulási algoritmust 5000 kísérleten keresztül, amelyeket **epocháknak**: (nevezünk: (8. kódblokk))
```python
    for epoch in range(5000):
    
        # Pick initial point
        m.random_start()
        
        # Start travelling
        n=0
        cum_reward = 0
        while True:
            x,y = m.human
            v = probs(Q[x,y])
            a = random.choices(list(actions),weights=v)[0]
            dpos = actions[a]
            m.move(dpos,check_correctness=False) # we allow player to move outside the board, which terminates episode
            r = reward(m)
            cum_reward += r
            if r==end_reward or cum_reward < -1000:
                lpath.append(n)
                break
            alpha = np.exp(-n / 10e5)
            gamma = 0.5
            ai = action_idx[a]
            Q[x,y,ai] = (1 - alpha) * Q[x,y,ai] + alpha * (r + gamma * Q[x+dpos[0], y+dpos[1]].max())
            n+=1
```

Az algoritmus végrehajtása után a Q-tábla értékei frissülnek, és meghatározzák, hogy az egyes lépésekben mennyire vonzóak a különböző műveletek. Megpróbálhatjuk megjeleníteni a Q-táblát úgy, hogy minden mezőben egy, a kívánt mozgásirányba mutató vektort rajzolunk ki. Az egyszerűség kedvéért nyílhegy helyett egy kis kört rajzolunk.

<img src="../../../../translated_images/hu/learned.ed28bcd8484b5287.webp"/>

## A stratégia ellenőrzése

Mivel a Q-tábla minden állapotban felsorolja az egyes műveletek „vonzerejét”, könnyen felhasználhatjuk arra, hogy meghatározzuk a hatékony útvonalat a világunkban. A legegyszerűbb esetben kiválaszthatjuk a legnagyobb Q-tábla-értékhez tartozó műveletet: (9. kódblokk)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Ha többször is kipróbálod a fenti kódot, észreveheted, hogy néha „beragad”, és a megszakításához meg kell nyomnod a notebook STOP gombját. Ez azért történik, mert előfordulhat, hogy két állapot az optimális Q-értékek szerint egymásra „mutat”. Ilyenkor az ügynök végtelen ideig mozog a két állapot között.

## 🚀Kihívás

> **1. feladat:** Módosítsd a `walk` függvényt úgy, hogy az útvonal maximális hosszát bizonyos számú lépésre korlátozza (mondjuk 100-ra), és figyeld meg, ahogy a fenti kód időnként ezt az értéket adja vissza.

> **2. feladat:** Módosítsd a `walk` függvényt úgy, hogy ne térjen vissza azokra a helyekre, ahol korábban már járt. Ezzel megakadályozható, hogy a `walk` végtelen ciklusba kerüljön, azonban az ágens még így is egy olyan helyen ragadhat, ahonnan nem tud kijutni.

## Navigáció

Jobb navigációs stratégia lenne az, amelyet a tanítás során használtunk, és amely ötvözi a kiaknázást és a feltárást. E stratégia szerint minden műveletet bizonyos valószínűséggel választunk ki, amely arányos a Q-táblázat értékeivel. Ez a stratégia továbbra is oda vezethet, hogy az ágens visszatér egy már felfedezett pozícióba, de ahogy az alábbi kódból látható, így a cél eléréséhez szükséges átlagos útvonal nagyon rövid lesz (ne feledd, hogy `print_statistics` 100 alkalommal futtatja a szimulációt): (10. kódblokk)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

A kód futtatása után a korábbinál jóval kisebb, 3–6 közötti átlagos útvonalhosszt kell kapnod.

## A tanulási folyamat vizsgálata

Mint említettük, a tanulási folyamat egyensúlyozás a feltárás és a problématér szerkezetéről szerzett ismeretek kiaknázása között. Azt láttuk, hogy a tanulás eredményei (— vagyis az a képesség, hogy segítsen az ágensnek rövid utat találni a célhoz —) javultak, de az is érdekes megfigyelni, hogyan alakul az átlagos útvonalhossz a tanulási folyamat során:

<img src="../../../../translated_images/hu/lpathlen1.0534784add58d4eb.webp"/>

A tanulságok a következőképpen foglalhatók össze:

- **Az átlagos útvonalhossz nő**. Itt azt látjuk, hogy először nő az átlagos útvonalhossz. Ennek valószínűleg az az oka, hogy amikor még semmit sem tudunk a környezetről, könnyen csapdába eshetünk kedvezőtlen állapotokban, például vízben vagy egy farkas közelében. Ahogy egyre többet tanulunk, és elkezdjük felhasználni ezt a tudást, hosszabb ideig fedezhetjük fel a környezetet, de még nem tudjuk pontosan, hol vannak az almák.

- **Az útvonal hossza csökken, ahogy egyre többet tanulunk**. Ha már eleget tanultunk, az ágens könnyebben eléri a célt, és az útvonal hossza csökkenni kezd. Továbbra is nyitottak vagyunk azonban a felfedezésre, ezért gyakran letérünk a legjobb útról, és új lehetőségeket próbálunk ki, így az útvonal az optimálisnál hosszabb lesz.

- **A hossz hirtelen megnő**. A grafikonon azt is megfigyelhetjük, hogy egy adott ponton a hossz hirtelen megnőtt. Ez a folyamat sztochasztikus természetét jelzi, valamint azt, hogy időnként „elronthatjuk” a Q-táblázat együtthatóit azzal, hogy új értékekkel írjuk felül őket. Ezt ideális esetben a tanulási ráta csökkentésével mérsékelhetjük (például a tanítás vége felé csak kis mértékben módosítjuk a Q-táblázat értékeit).

Összességében fontos megjegyezni, hogy a tanulási folyamat sikere és minősége jelentősen függ olyan paraméterektől, mint a tanulási ráta, a tanulási ráta csökkenése és a diszkonttényező. Ezeket gyakran úgy nevezik, hogy **hiperparamétereknek**, hogy megkülönböztessük őket a **paraméterektől**, amelyeket a tanítás során optimalizálunk (például a Q-táblázat együtthatóit). A legjobb hiperparaméter-értékek megtalálásának folyamatát **hiperparaméter-optimalizálásnak**, nevezzük, és ez külön témát érdemel.

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Feladat 
[Egy valósághűbb világ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->