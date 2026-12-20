# A természetesnyelv-feldolgozás gyakori feladatai és technikái

A legtöbb *természetesnyelv-feldolgozási* feladatnál a feldolgozandó szöveget részekre kell bontani, meg kell vizsgálni, az eredményeket pedig szabályokkal és adatkészletekkel összevetve kell tárolni. Ezek a feladatok lehetővé teszik a programozó számára, hogy megállapítsa a szöveg _jelentését_ vagy _szándékát_ vagy csupán a kifejezések és szavak _gyakoriságát_ a szövegben.

## [Előadás előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Ismerkedjünk meg a szövegfeldolgozásban használt gyakori technikákkal. A gépi tanulással kombinálva ezek a technikák segítenek nagy mennyiségű szöveg hatékony elemzésében. Mielőtt azonban gépi tanulást alkalmaznánk ezekre a feladatokra, értsük meg, milyen problémákkal találkozik egy természetesnyelv-feldolgozási szakember.

## A természetesnyelv-feldolgozás gyakori feladatai

A vizsgált szöveg elemzésének különböző módjai vannak. Számos feladatot végezhetsz el, amelyek segítségével megértheted a szöveget, és következtetéseket vonhatsz le belőle. Ezeket a feladatokat általában meghatározott sorrendben hajtod végre.

### Tokenizálás

Valószínűleg a legtöbb természetesnyelv-feldolgozó algoritmus első lépése, hogy a szöveget tokenekre, vagyis szavakra bontja. Ez egyszerűnek tűnhet, de az írásjelek, valamint a különböző nyelvek szó- és mondatelválasztó jeleinek kezelése megnehezítheti a feladatot. Előfordulhat, hogy különféle módszereket kell alkalmaznod a határok meghatározásához.

![tokenizálás](../../../../translated_images/hu/tokenization.1641a160c66cd2d9.webp)
> Egy mondat tokenizálása a **Büszkeség és balítélet**. Infografika készítője: [Jen Looper](https://twitter.com/jenlooper)

### Beágyazások

[A szóbeágyazások](https://wikipedia.org/wiki/Word_embedding) lehetővé teszik a szöveges adatok számszerű reprezentációvá alakítását. A beágyazás során a hasonló jelentésű vagy gyakran együtt használt szavak egymáshoz közel kerülnek.

![szóbeágyazások](../../../../translated_images/hu/embedding.2cf8953c4b3101d1.webp)
> „Nagy tiszteletben tartom az idegeit, régi barátaim.” – Egy mondat szóbeágyazásai a **Büszkeség és balítélet**. Infografika készítője: [Jen Looper](https://twitter.com/jenlooper)

✅ Próbáld ki [ezt az érdekes eszközt](https://projector.tensorflow.org/) a szóbeágyazások felfedezéséhez. Egy szóra kattintva megjelennek a hasonló szavak csoportjai: a „toy” például a „disney”, „lego”, „playstation” és „console” szavakkal alkot csoportot.

### Elemzés és szófaji címkézés

Minden tokenizált szó szófaji címkét kaphat: lehet főnév, ige vagy melléknév. A mondat `the quick red fox jumped over the lazy brown dog` szavai például így kaphatnak szófaji címkét: fox = főnév, jumped = ige.

![elemzés](../../../../translated_images/hu/parse.d0c5bbe1106eae8f.webp)

> Egy mondat elemzése a **Büszkeség és balítélet**. Infografika készítője: [Jen Looper](https://twitter.com/jenlooper)

Az elemzés során azt ismerjük fel, hogy a mondatban mely szavak kapcsolódnak egymáshoz – például a `the quick red fox jumped` egy melléknév-főnév-ige sorozat, amely elkülönül a `lazy brown dog` sorozattól.  

### Szavak és kifejezések gyakorisága

Nagyobb szövegek elemzésekor hasznos eljárás összeállítani az érdekes szavak vagy kifejezések jegyzékét, és rögzíteni, milyen gyakran fordulnak elő. A kifejezés `the quick red fox jumped over the lazy brown dog` gyakorisága 2, ha a „the” szót vizsgáljuk.

Nézzünk egy példaszöveget, amelyben megszámoljuk a szavak előfordulását. Rudyard Kipling The Winners című verse a következő versszakot tartalmazza:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Mivel a kifejezések gyakoriságának vizsgálata igény szerint lehet kis- és nagybetűkre érzékeny vagy azoktól független, a kifejezés `a friend` gyakorisága 2, míg a `the` gyakorisága 6, a `travels` értéke pedig 2.

### N-gramok

A szöveg felbontható adott hosszúságú szósorozatokra: az egyetlen szóból álló (unigramokra), a két szóból álló (bigramokra), a három szóból álló (trigramokra) vagy tetszőleges számú szóból álló (n-gramokra).

Például a `the quick red fox jumped over the lazy brown dog` 2-es n-gramhossz a következő n-gramokat eredményezi:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Könnyebb lehet úgy elképzelni, mintha egy csúszó ablak haladna végig a mondaton. Az alábbi példa háromszavas n-gramokat mutat; minden mondatban félkövérrel jelöltük az n-gramot:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![n-gramok csúszó ablaka](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> 3-as n-gramhossz: infografika készítője: [Jen Looper](https://twitter.com/jenlooper)

### Főnévi csoportok kinyerése

A legtöbb mondatban van egy főnév, amely a mondat alanya vagy tárgya. Az angolban gyakran felismerhető arról, hogy „a”, „an” vagy „the” előzi meg. A mondat alanyának vagy tárgyának „főnévi csoport kinyerésével” történő azonosítása gyakori természetesnyelv-feldolgozási feladat, amikor a mondat jelentését próbáljuk megérteni.

✅ Az „I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.” mondatban fel tudod ismerni a főnévi csoportokat?

A mondatban `the quick red fox jumped over the lazy brown dog` 2 főnévi csoport található: **quick red fox** és **lazy brown dog**.

### Szentimentelemzés

Egy mondat vagy szöveg elemezhető annak alapján, hogy mennyire *pozitív* vagy *negatív* . A szentimentet a *polaritás* és az *objektivitás/szubjektivitás*. jellemzi. A polaritás értéke -1,0 és 1,0 között mozog (a negatívtól a pozitívig) , az objektivitásé pedig 0,0 és 1,0 között (a legobjektívebbtől a legszubjektívebbig).

✅ Később megtanulod, hogy a szentiment gépi tanulással történő meghatározásának többféle módja van. Az egyik lehetőség, hogy egy emberi szakértő által pozitívnak vagy negatívnak minősített szavak és kifejezések listáját használjuk, majd ezt a modellt alkalmazzuk a szövegre a polaritásérték kiszámításához. Látod, hogy ez bizonyos esetekben miért működhet, más esetekben pedig miért kevésbé?

A természetesnyelv-feldolgozó eszközök a létrehozásukhoz használt szövegből tanulnak mintázatokat, ezért a különböző nyelvek, nyelvjárások és kulturális kontextusok esetén eltérően működhetnek. A szentimentérték nem feltétlenül érzékeli a szarkazmust, az idiomatikus kifejezéseket, a tagadást vagy a beszélgetés előzményeit. Az értéket inkább további vizsgálatra ösztönző jelzésnek tekintsd, ne valakiről alkotott ítéletnek.

### Ragozás

A ragozás segítségével egy szó egyes vagy többes számú alakját kaphatod meg.

### Lematizálás

A *lemma* egy szóalakcsalád töve vagy címszava, például a *flew*, *flies*, *flying* a *fly*.

ige lemmája. A természetesnyelv-feldolgozással foglalkozó kutatók számára hasznos adatbázisok is rendelkezésre állnak, különösen az alábbi:

### WordNet

[A WordNet](https://wordnet.princeton.edu/) olyan adatbázis, amely sok különböző nyelv szavait, szinonimáit, antonimáit és számos más adatot tartalmaz. Rendkívül hasznos fordítások, helyesírás-ellenőrzők vagy bármilyen nyelvi eszköz készítésekor.

## Természetesnyelv-feldolgozó könyvtárak

Szerencsére nem kell mindezeket a technikákat saját magadnak megvalósítanod, hiszen kiváló Python-könyvtárak állnak rendelkezésre, amelyek sokkal könnyebbé teszik a feladatot azoknak a fejlesztőknek is, akik nem specializálódtak természetesnyelv-feldolgozásra vagy gépi tanulásra. A következő leckékben további példákat látsz majd ezekre, itt pedig néhány hasznos példán keresztül felkészülhetsz a következő feladatra.

### Gyakorlat – a `TextBlob` könyvtár használata

Használjuk a TextBlob nevű könyvtárat, amely hasznos API-kat kínál az ilyen feladatokhoz. A TextBlob „óriások vállán áll: a [NLTK](https://nltk.org) és a [pattern](https://github.com/clips/pattern)könyvtárakén, és mindkettővel jól együttműködik”. Az API-ja jelentős mennyiségű gépi tanulási funkciót tartalmaz.

> Megjegyzés: a TextBlobhoz hasznos [gyors üzembe helyezési](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) útmutató is elérhető, amelyet tapasztalt Python-fejlesztőknek ajánlunk. 

A *főnévi csoportok*, azonosításához a TextBlob többféle kinyerőt is kínál. 

1. Nézd meg a `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Mi történik itt? [A ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) „olyan főnévicsoport-kinyerő, amely a ConLL-2000 tanító korpuszon tanított elemzést használ”. A ConLL-2000 a Computational Natural Language Learning 2000-es konferenciájára utal. A konferencián minden évben műhelymunkát rendeztek egy nehéz természetesnyelv-feldolgozási probléma megoldására; 2000-ben ez a főnévi csoportok felismerése volt. A modellt a Wall Street Journal adataival tanították, a „15–18. szakaszokat használva tanítóadatként (211727 tokennel) és a 20. szakaszt tesztadatként (47377 tokennel)”. Elolvashatod a [közös feladatról szóló tanulmányt](https://aclanthology.org/W00-0726/) és az [eredményeket](https://ifarm.nl/erikt/research/np-chunking.html).

### Kihívás – a bot fejlesztése természetesnyelv-feldolgozással

Az előző leckében egy nagyon egyszerű kérdés-válasz botot készítettél. Most egy kicsit együttérzőbbé teszed Marvint: elemezd a felhasználó szövegének szentimentjét, és jeleníts meg annak megfelelő választ. Egy `noun_phrase` azonosítására is szükséged lesz, és kérdezz rá.

A jobb társalgási bot elkészítésének lépései:

1. Jeleníts meg útmutatót arról, hogyan kommunikálhat a felhasználó a bottal
2. Indíts ciklust 
   1. Kérd be a felhasználó szövegét
   2. Ha a felhasználó a kilépést kéri, lépj ki
   3. Dolgozd fel a felhasználó szövegét, és határozd meg a megfelelő szentimentválaszt
   4. Ha a szentimentet kifejező szövegben főnévi csoportot találsz, tedd többes számba, és kérj további információt a témáról
   5. Jelenítsd meg a választ
3. Térj vissza a 2. lépéshez

Íme egy kódrészlet a szentiment TextBlob használatával történő meghatározásához. Vedd észre, hogy mindössze négy *fokozat* van a szentimentválaszhoz (de ha szeretnéd, többet is hozzáadhatsz):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Íme néhány példakimenet segítségül (a felhasználói bevitel a sor elején a >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

jellel kezdődő sorokban szerepel [Itt látható a feladat egyik lehetséges megoldása:](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Tudásellenőrzés

1. Gondolod, hogy az együttérző válaszok „elhitették” volna valakivel, hogy a bot valóban megértette őt?
2. Hihetőbbé teszi a botot, ha azonosítja a főnévi csoportot?
3. Miért lehet hasznos egy mondatból „főnévi csoportot” kinyerni?

---

Valósítsd meg a botot az előző tudásellenőrzésben, és próbáld ki egy barátodon. Be tudja csapni? Hihetőbbé tudod tenni a botodat?

## 🚀 Kihívás

Válassz ki egy feladatot az előző tudásellenőrzésből, és próbáld megvalósítani. Teszteld a botot egy barátodon. Be tudja csapni? Hihetőbbé tudod tenni a botodat?

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Ismétlés és önálló tanulás

A következő néhány leckében többet tanulsz majd a szentimentelemzésről. Nézz utána ennek az érdekes technikának például az alábbi cikkekben: [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Feladat 

[Készíts egy visszabeszélő botot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->