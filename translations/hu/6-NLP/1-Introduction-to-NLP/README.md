# Bevezetés a természetesnyelv-feldolgozásba

Ez a lecke rövid történeti áttekintést nyújt, és bemutatja a *természetesnyelv-feldolgozás*, egyik *számítógépes nyelvészeti*.

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Bevezetés

Az NLP – ahogy általában nevezik – a gépi tanulás egyik legismertebb területe, amelyet éles szoftverekben is alkalmaznak.

✅ Eszedbe jut olyan szoftver, amelyet mindennap használsz, és valószínűleg tartalmaz valamilyen NLP-funkciót? Mi a helyzet a szövegszerkesztő programjaiddal vagy azokkal a mobilalkalmazásokkal, amelyeket rendszeresen használsz?

A következőkről fogsz tanulni:

- **A nyelvek fogalma**. Hogyan fejlődtek a nyelvek, és melyek voltak a kutatás fő területei.
- **Meghatározások és fogalmak**. Megismerkedsz a szövegek számítógépes feldolgozásával kapcsolatos meghatározásokkal és fogalmakkal is, többek között a szintaktikai elemzéssel, a nyelvtannal, valamint a főnevek és igék azonosításával. Ebben a leckében kódolási feladatok is vannak, és számos fontos fogalmat is bevezetünk, amelyekhez a következő leckékben fogsz kódot írni.

## Számítógépes nyelvészet

A számítógépes nyelvészet több évtizedes kutatási és fejlesztési terület, amely azt vizsgálja, hogyan tudnak a számítógépek nyelvekkel dolgozni, sőt azokat megérteni, lefordítani és kommunikálni velük. A természetesnyelv-feldolgozás (NLP) egy kapcsolódó terület, amely azt vizsgálja, hogyan képesek a számítógépek a „természetes”, vagyis emberi nyelveket feldolgozni.

### Példa – diktálás telefonnal

Ha valaha diktáltál a telefonodnak gépelés helyett, vagy kérdést tettél fel egy virtuális asszisztensnek, a beszéded szöveggé alakult, majd feldolgozták vagy *szintaktikailag elemezték* az általad használt nyelven. A felismert kulcsszavakat ezután olyan formátumra alakították, amelyet a telefon vagy az asszisztens megérthetett és végrehajthatott.

![megértés](../../../../translated_images/hu/comprehension.619708fc5959b0f6.webp)
> A valódi nyelvi megértés nehéz! A kép forrása: [Jen Looper](https://twitter.com/jenlooper)

### Hogyan válik lehetővé ez a technológia?

Mindez azért lehetséges, mert valaki írt egy számítógépes programot erre a célra. Néhány évtizeddel ezelőtt egyes sci-fi-írók azt jósolták, hogy az emberek többnyire beszélni fognak a számítógépeikhez, a számítógépek pedig mindig pontosan megértik majd, mire gondolnak. Sajnos kiderült, hogy ez sokkal nehezebb probléma, mint azt sokan gondolták. Bár ma már jóval többet tudunk róla, továbbra is jelentős kihívást jelent a „tökéletes” természetesnyelv-feldolgozás megvalósítása, amikor egy mondat jelentésének megértéséről van szó. Különösen nehéz a humor megértése vagy az olyan érzelmek felismerése, mint például a mondatban megjelenő szarkazmus.

Talán eszedbe jutnak azok az iskolai órák, amikor a tanár a mondat nyelvtani részeit tanította. Egyes országokban a diákok külön tantárgyként tanulják a nyelvtant és a nyelvészetet, sok helyen azonban ezek a témák a nyelvtanulás részeként szerepelnek: az általános iskolában az anyanyelv ((az olvasás és írás elsajátítása)) tanulása során, vagy talán egy második nyelv tanulásakor a felső tagozatban vagy a középiskolában. Ne aggódj, ha nem tudod biztosan megkülönböztetni a főneveket az igéktől, vagy a határozószókat a melléknevektől!

Ha nehézséget okoz megkülönböztetned az *egyszerű jelent* az *folyamatos jelentől*, nem vagy egyedül. Sokaknak, még az anyanyelvi beszélőknek is nehézséget okoz ez. A jó hír az, hogy a számítógépek nagyon jól alkalmazzák a formális szabályokat, és megtanulsz majd olyan kódot írni, amely képes egy mondatot *szintaktikailag elemezni* éppúgy, mint egy ember. A nagyobb kihívás, amelyet később vizsgálsz meg, a mondat *jelentésének*, és *hangulatának*, megértése.

## Előfeltételek

Ennek a leckének a legfontosabb előfeltétele, hogy el tudd olvasni és meg tudd érteni a lecke nyelvét. Nincsenek megoldandó matematikai feladatok vagy egyenletek. Bár a lecke eredeti szerzője angolul írta, más nyelvekre is lefordították, így lehet, hogy fordítást olvasol. Több példa különböző nyelveket használ, hogy összehasonlítsa az eltérő nyelvek nyelvtani szabályait (az egyes nyelvek eltérő nyelvtani szabályainak összehasonlításához). Ezek a példák *nincsenek* lefordítva, de a magyarázó szöveg igen, így a jelentésnek érthetőnek kell lennie.

A kódolási feladatokhoz Pythont fogsz használni, a példák pedig Python 3.8-cal készültek.

Ebben a részben a következőkre lesz szükséged, és ezeket fogod használni:

- **A Python 3 alapjainak ismerete**.  A Python 3 programozási nyelv ismerete; ebben a leckében bemenetet, ciklusokat, fájlbeolvasást és tömböket használunk.
- **Visual Studio Code + bővítmény**. A Visual Studio Code-ot és annak Python-bővítményét fogjuk használni. Választhatsz egy általad kedvelt Python IDE-t is.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) egy egyszerűsített szövegfeldolgozó könyvtár Pythonhoz. A rendszeredre való telepítéshez kövesd a TextBlob webhelyén található utasításokat (az alábbiak szerint a korpuszokat is telepítsd):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tipp: A VS Code-környezetekben közvetlenül is futtathatsz Pythont. További információért tekintsd meg a [dokumentációt](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Beszélgetés a gépekkel

Az a próbálkozás, hogy megtanítsuk a számítógépeket az emberi nyelv megértésére, évtizedekre nyúlik vissza. A természetesnyelv-feldolgozással foglalkozó legelső tudósok egyike volt *Alan Turing*.

### A „Turing-teszt”

Amikor Turing az *mesterséges intelligenciát* kutatta az 1950-es években, felvetette, hogy egy beszélgetésen alapuló tesztet lehetne végezni egy emberrel és egy számítógéppel (írásos üzenetváltás útján) , amelyben a beszélgető ember nem tudja, hogy egy másik emberrel vagy egy számítógéppel beszélget-e.

Ha egy bizonyos hosszúságú beszélgetés után az ember nem tudná megállapítani, hogy a válaszok számítógéptől származnak-e, akkor mondhatnánk-e, hogy a számítógép *gondolkodik*?

### Az ihletadó játék – „az utánzási játék”

Az ötlet egy „ *Utánzási játék* ” nevű társasjátékból származott, amelyben a kérdező egyedül ül egy szobában, és azt a feladatot kapja, hogy állapítsa meg két ember közül, melyik (egy másik szobában) lévő személy férfi, illetve nő. A kérdező üzeneteket küldhet, és olyan kérdéseket kell kitalálnia, amelyekre adott írásos válaszokból kiderül a titokzatos személy neme. Természetesen a másik szobában lévő játékosok megpróbálják félrevezetni a kérdezőt: úgy válaszolnak a kérdésekre, hogy megtévesszék vagy összezavarják, miközben úgy tesznek, mintha őszintén válaszolnának.

### Az Eliza megalkotása

Az 1960-as években egy MIT-n dolgozó tudós, akit úgy hívtak, hogy *Joseph Weizenbaum* megalkotta az [*Elizát*](https://wikipedia.org/wiki/ELIZA), egy számítógépes „terapeutát”, amely kérdéseket tett fel az embernek, és azt a benyomást keltette, mintha megértené a válaszait. Bár Eliza képes volt mondatokat elemezni, bizonyos nyelvtani szerkezeteket és kulcsszavakat felismerni, majd ezek alapján megfelelő választ adni, nem mondhatjuk, hogy *megértette* a mondatot. Ha Elizának egy ilyen formájú mondatot adtak meg: "**Én vagyok** <u>szomorú</u>”, átrendezhette és kicserélhette a mondat szavait, hogy a következő választ adja: „Mióta vagy **te** <u>szomorú?”.</u>". 

Ez azt a benyomást keltette, mintha Eliza megértette volna a kijelentést, és egy kapcsolódó kérdést tenne fel, valójában azonban csak megváltoztatta az igeidőt, és néhány szót hozzáadott. Ha Eliza nem ismert fel olyan kulcsszót, amelyhez válasza volt, véletlenszerű választ adott, amely sokféle kijelentésre illett. Elizát könnyen meg lehetett téveszteni: például ha egy felhasználó azt írta, hogy "**Te vagy** egy <u>kerékpár</u>”, Eliza erre azt válaszolhatta: „Mióta vagyok **én** egy <u>kerékpár</u>?”, ahelyett, hogy átgondoltabb választ adott volna.

[![Beszélgetés Elizával](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Az eredeti ELIZA-programról szóló videó megtekintéséhez kattints a fenti képre

> Megjegyzés: Az eredeti leírását az [Elizának](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) az ACM-fiókkal rendelkezők 1966-os kiadásában olvashatod. Vagy olvass Elizáról a [Wikipédián](https://wikipedia.org/wiki/ELIZA)

## Gyakorlat – egy egyszerű beszélgetőbot programozása

Az Elizához hasonló beszélgetőbot olyan program, amely felhasználói bemenetet kér, és úgy tűnik, mintha értené azt, majd értelmesen válaszolna rá. Az Elizával ellentétben a mi botunknak nem lesznek olyan szabályai, amelyek intelligens beszélgetés látszatát keltik. Ehelyett a botunknak mindössze egyetlen képessége lesz: véletlenszerű válaszokkal fenntartani a beszélgetést, amelyek szinte bármilyen egyszerű társalgásban megállják a helyüket.

### A terv

A beszélgetőbot megépítésének lépései:

1. Írj ki útmutatást, amely elmagyarázza a felhasználónak, hogyan léphet kapcsolatba a bottal
2. Indíts el egy ciklust
   1. Kérj be felhasználói bemenetet
   2. Ha a felhasználó ki akar lépni, lépj ki
   3. Dolgozd fel a felhasználói bemenetet, és határozd meg a választ (ebben az esetben a válasz a lehetséges általános válaszok listájából véletlenszerűen kiválasztott elem)
   4. Írd ki a választ
3. térj vissza a 2. lépéshez

### A bot megépítése

Most hozzuk létre a botot. Kezdjük néhány kifejezés meghatározásával.

1. Készítsd el ezt a botot Pythonban a következő véletlenszerű válaszokkal:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Íme néhány mintakimenet segítségül (a felhasználói bemenet a következővel kezdődő sorokon szerepel `>`):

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

Válassz ki egyet a fenti „gondolkodj el rajta” elemek közül, és próbáld meg kódban megvalósítani, vagy írj rá papíron megoldást pszeudokód segítségével.

A következő leckében a természetes nyelv elemzésének és a gépi tanulásnak számos más megközelítéséről fogsz tanulni.

## [Óra utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Áttekintés és önálló tanulás

További olvasnivalóként tekintsd meg az alábbi hivatkozásokat.

### Hivatkozások

1. Schubert, Lenhart: „Computational Linguistics”, *A Stanfordi Filozófiai Enciklopédia* (2020. tavaszi kiadás), Edward N. Zalta (szerk.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University: „A WordNetről.” [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Feladat 

[Keress egy botot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->