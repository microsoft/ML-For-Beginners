# Bevezetés a természetesnyelv-feldolgozásba

Ez a lecke rövid történeti áttekintést és fontos fogalmakat mutat be a *természetesnyelv-feldolgozásról*, a *számítógépes nyelvészet egyik részterületéről*.

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Bevezetés

Az NLP, ahogy általában nevezik, a gépi tanulás egyik legismertebb területe, amelyet éles szoftverekben is alkalmaznak.

✅ Eszedbe jut olyan szoftver, amelyet mindennap használsz, és valószínűleg tartalmaz NLP-t? Mi a helyzet a szövegszerkesztő programjaiddal vagy a rendszeresen használt mobilalkalmazásaiddal?

A következőkről fogsz tanulni:

- **A nyelvek fogalma**. Hogyan fejlődtek a nyelvek, és melyek voltak a főbb kutatási területek.
- **Meghatározások és fogalmak**. Azt is megtanulod, hogyan dolgozzák fel a számítógépek a szöveget; megismerkedsz többek között az elemzéssel, a nyelvtannal, valamint a főnevek és igék felismerésével. Ebben a leckében néhány programozási feladat is szerepel, és több fontos fogalmat is bevezetünk, amelyek kódolását a következő leckékben fogod megtanulni.

## Számítógépes nyelvészet

A számítógépes nyelvészet évtizedek óta kutatott és fejlesztett terület. Azt vizsgálja, hogyan képesek a számítógépek a nyelvekkel dolgozni, sőt azokat megérteni, lefordítani és használni a kommunikációban. A természetesnyelv-feldolgozás (NLP) ehhez kapcsolódó terület, amely arra összpontosít, hogyan dolgozzák fel a számítógépek a „természetes”, vagyis emberi nyelveket.

### Példa – diktálás a telefonnak

Ha valaha diktáltál a telefonodnak ahelyett, hogy gépeltél volna, vagy kérdést tettél fel egy virtuális asszisztensnek, a beszédedet szöveggé alakították, majd feldolgozták vagy *elemezték* az általad használt nyelv alapján. A felismert kulcsszavakat ezután olyan formátumba alakították, amelyet a telefon vagy az asszisztens megérthetett, és amely alapján műveletet hajthatott végre.

![megértés](../../../../translated_images/hu/comprehension.619708fc5959b0f6.webp)
> A valódi nyelvi megértés nehéz! A kép készítője: [Jen Looper](https://twitter.com/jenlooper)

### Hogyan lehetséges ez a technológia?

Ez azért lehetséges, mert valaki írt egy számítógépes programot erre a célra. Néhány évtizeddel ezelőtt egyes sci-fi-írók azt jósolták, hogy az emberek többnyire beszélni fognak a számítógépeikhez, a számítógépek pedig mindig pontosan megértik majd, mire gondolnak. Sajnos kiderült, hogy a probléma sokkal nehezebb, mint azt sokan gondolták, és bár ma már sokkal jobban értjük, a „tökéletes” természetesnyelv-feldolgozás megvalósítása továbbra is jelentős kihívást jelent, különösen a mondatok jelentésének megértésekor. Ez különösen nehéz feladat a humor megértésekor vagy az olyan érzelmek felismerésekor, mint a szarkazmus.

Ezen a ponton talán az iskolai órák jutnak eszedbe, ahol a tanár a mondat nyelvtani részeit tanította. Egyes országokban a diákok külön tantárgyként tanulják a nyelvtant és a nyelvészetet, sok helyen azonban ezek a témák a nyelvtanulás részét képezik: az általános iskolában az anyanyelv tanulásának részeként (az olvasás és írás elsajátítását) és talán egy második nyelvét a felső tagozatban vagy a középiskolában. Ne aggódj, ha nem tudod szakértőként megkülönböztetni a főneveket az igéktől, vagy a határozószókat a melléknevektől!

Ha nehézséget okoz a különbség a *egyszerű jelen* és a *folyamatos jelen*, között, nem vagy egyedül. Ez sok embernek kihívást jelent, még az adott nyelvet anyanyelvként beszélőknek is. A jó hír az, hogy a számítógépek nagyon jól alkalmazzák a formális szabályokat, te pedig megtanulsz olyan kódot írni, amely képes *elemezni* egy mondatot, akárcsak egy ember. A később vizsgált nagyobb kihívás a mondat *jelentésének*, és *hangulatának*, megértése.

## Előfeltételek

Ennek a leckének a legfontosabb előfeltétele, hogy el tudd olvasni és meg tudd érteni a lecke nyelvét. Nincsenek megoldandó matematikai feladatok vagy egyenletek. Bár a lecke eredeti szerzője angolul írta, más nyelvekre is lefordították, így előfordulhat, hogy fordítást olvasol. A példák között több különböző nyelv is szerepel, hogy összehasonlítsuk az eltérő nyelvek nyelvtani szabályait (a különböző nyelvek nyelvtani szabályainak összehasonlításához). Ezek *nincsenek* lefordítva, a magyarázó szöveg viszont igen, így a jelentésük érthető kell legyen.

A programozási feladatokhoz Pythont fogsz használni, a példák pedig Python 3.8-ban készültek.

Ebben a részben a következőkre lesz szükséged, illetve ezeket fogod használni:

- **Python 3 ismerete**.  A Python 3 programozási nyelv ismerete; ebben a leckében bemenetet, ciklusokat, fájlolvasást és tömböket használunk.
- **Visual Studio Code + bővítmény**. A Visual Studio Code-ot és a Python-bővítményét fogjuk használni. Használhatsz egy általad választott Python IDE-t is.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) egy egyszerűsített szövegfeldolgozó könyvtár Pythonhoz. A telepítéséhez kövesd a TextBlob webhelyén található útmutatót (az alábbiak szerint a korpuszokat is telepítsd):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tipp: A Python közvetlenül is futtatható a VS Code-környezetekben. További információért nézd meg a [dokumentációt](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Beszélgetés a gépekkel

Az emberi nyelv megértésére irányuló számítógépes kísérletek története évtizedekre nyúlik vissza, és az egyik legkorábbi tudós, aki a természetesnyelv-feldolgozással foglalkozott, *Alan Turing*.

### A „Turing-teszt”

Amikor Turing az *mesterséges intelligenciát* kutatta az 1950-es években, felvetette, hogy egy beszélgetéses tesztet lehetne végezni egy emberrel és egy számítógéppel (írásbeli levelezés útján) úgy, hogy az ember ne tudja, egy másik emberrel vagy egy számítógéppel beszélget-e.

Ha egy bizonyos hosszúságú beszélgetés után az ember nem tudná megállapítani, hogy a válaszokat számítógép adta-e, akkor mondhatnánk-e, hogy a számítógép *gondolkodik*?

### Az ihletforrás – „az utánzójáték”

Az ötletet egy társasjáték adta, amelynek neve *Az utánzójáték* ; a játékban egy kérdező egyedül van egy szobában, és azt kell kiderítenie, hogy két ember közül melyik (egy másik szobában) lévő személy férfi, illetve nő. A kérdező üzeneteket küldhet, és olyan kérdéseket kell megpróbálnia kitalálni, amelyekre adott írásbeli válaszok felfedik az ismeretlen személy nemét. Természetesen a másik szobában lévő játékosok megpróbálják megtéveszteni a kérdezőt azzal, hogy félrevezető vagy zavarba ejtő módon válaszolnak, miközben úgy tesznek, mintha őszintén felelnének.

### Az Eliza megalkotása

Az 1960-as években egy *Joseph Weizenbaum* nevű MIT-kutató megalkotta [*az Elizát*](https://wikipedia.org/wiki/ELIZA), egy számítógépes „terapeutát”, amely kérdéseket tett fel az embernek, és azt a benyomást keltette, hogy megérti a válaszait. Bár az Eliza elemezni tudott egy mondatot, és felismert bizonyos nyelvtani szerkezeteket és kulcsszavakat, így ésszerűnek tűnő választ tudott adni, nem lehetett azt mondani róla, hogy *megérti* a mondatot. Ha az Elizának egy ilyen szerkezetű mondatot adtak meg: "**Én vagyok** <u>szomorú</u>”, akkor átrendezhette és kicserélhette a mondat szavait, hogy ezt a választ alkossa: „Mióta **érzi magát** <u>szomorúnak</u>". 

”. Ez azt a benyomást keltette, hogy Eliza megértette a kijelentést, és egy kapcsolódó kérdést tett fel, valójában azonban csak megváltoztatta az igeidőt, és néhány szót hozzáadott. Ha Eliza nem ismert fel olyan kulcsszót, amelyhez tartozott válasza, helyette egy véletlenszerű választ adott, amely sokféle kijelentésre illett. Elizát könnyű volt megtéveszteni: ha például egy felhasználó ezt írta: "**Ön** egy <u>bicikli</u>”, Eliza talán ezt válaszolta volna: „Mióta **vagyok** egy <u>bicikli</u>?”, ahelyett, hogy átgondoltabb választ adott volna.

[![Beszélgetés Elizával](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Az eredeti ELIZA programról szóló videó megtekintéséhez kattints a fenti képre

> Megjegyzés: Az eredeti leírást itt olvashatod: [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) ; 1966-ban jelent meg, és ACM-fiók szükséges hozzá. Vagy olvass Elizáról a [Wikipédián](https://wikipedia.org/wiki/ELIZA)

## Feladat – egyszerű beszélgetőrobot programozása

Az Elizához hasonló beszélgetőrobot olyan program, amely felhasználói bemenetet kér, és úgy tűnik, mintha intelligensen megértené és megválaszolná azt. Elizával ellentétben a mi robotunknak nem lesz több szabálya, amelyek intelligens beszélgetés látszatát keltik. Ehelyett mindössze egyetlen képessége lesz: a beszélgetés folytatása olyan véletlenszerű válaszokkal, amelyek szinte bármilyen egyszerű beszélgetésben megfelelőek lehetnek.

### A terv

A beszélgetőrobot létrehozásának lépései:

1. Írj ki útmutatást arról, hogyan léphet kapcsolatba a felhasználó a robottal
2. Indíts el egy ciklust
   1. Kérj be felhasználói adatot
   2. Ha a felhasználó a kilépést kéri, lépj ki
   3. Dolgozd fel a felhasználói adatot, és határozd meg a választ (ebben az esetben a válasz egy véletlenszerűen kiválasztott elem a lehetséges általános válaszok listájából)
   4. Írd ki a választ
3. térj vissza a 2. lépéshez

### A robot megépítése

Most készítsük el a robotot. Kezdjük néhány kifejezés meghatározásával.

1. Készítsd el te magad ezt a robotot Pythonban, a következő véletlenszerű válaszokkal:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Íme néhány példakimenet segítségül (a felhasználói bemenet az ezekkel kezdődő sorokban található: `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    A feladat egyik lehetséges megoldása [itt található](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Kihívás

Válassz ki a fenti „állj meg és gondold át” részek közül egyet, és próbáld meg kódban megvalósítani, vagy írj megoldást papíron, pszeudokód használatával.

A következő leckében a természetes nyelv elemzésének és a gépi tanulásnak számos további megközelítéséről fogsz tanulni.

## [Óra utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Ismétlés és önálló tanulás

Olvasd el az alábbi hivatkozásokat további tanulmányozási lehetőségként.

### Hivatkozások

1. Schubert, Lenhart: „Számítógépes nyelvészet”, *A Stanfordi Filozófiai Enciklopédia* (2020. tavaszi kiadás), Edward N. Zalta (szerk.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University: „A WordNetről.” [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Feladat 

[Keress egy robotot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->