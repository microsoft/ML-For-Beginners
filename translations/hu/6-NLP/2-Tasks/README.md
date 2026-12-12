# Gyakori természetesnyelv-feldolgozási feladatok és technikák

A legtöbb *természetesnyelv-feldolgozási* feladat esetében a feldolgozandó szöveget részekre kell bontani, meg kell vizsgálni, az eredményeket pedig szabályokkal és adatkészletekkel együtt kell tárolni vagy összevetni. Ezek a feladatok lehetővé teszik, hogy a programozó meghatározza a szöveg _jelentését_ vagy _szándékát_ vagy csupán a kifejezések és szavak _gyakoriságát_ a szövegben.

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Fedezzük fel a szövegfeldolgozásban használt gyakori technikákat. Gépi tanulással kombinálva ezek a technikák segítenek nagy mennyiségű szöveg hatékony elemzésében. Mielőtt azonban ML-t alkalmaznánk ezekre a feladatokra, értsük meg, milyen problémákkal találkozik egy NLP-szakember.

## Az NLP gyakori feladatai

Többféleképpen elemezhetjük a feldolgozás alatt álló szöveget. Vannak elvégezhető feladatok, amelyek segítségével megérthetjük a szöveget és következtetéseket vonhatunk le belőle. Ezeket a feladatokat általában egymás után hajtjuk végre.

### Tokenizálás

Valószínűleg a legtöbb NLP-algoritmus első teendője, hogy tokenekre, vagyis szavakra bontsa a szöveget. Ez egyszerűnek tűnhet, de az írásjelek, valamint a különböző nyelvek szó- és mondatelválasztóinak figyelembevétele megnehezítheti a feladatot. Előfordulhat, hogy különböző módszereket kell alkalmazni a határok meghatározásához.

![tokenizálás](../../../../translated_images/hu/tokenization.1641a160c66cd2d9.webp)
> Egy mondat tokenizálása a **Büszkeség és balítélet**. Infografika készítője: [Jen Looper](https://twitter.com/jenlooper)

### Beágyazások

[A szóbeágyazások](https://wikipedia.org/wiki/Word_embedding) a szöveges adatok numerikus formára alakításának egyik módját jelentik. A beágyazások úgy készülnek, hogy a hasonló jelentésű vagy együtt használt szavak egymáshoz közel kerüljenek.

![szóbeágyazások](../../../../translated_images/hu/embedding.2cf8953c4b3101d1.webp)
> „A legnagyobb tisztelettel vagyok az idegei iránt, régi barátaim.” – Egy mondat szóbeágyazásai a **Büszkeség és balítélet**. Infografika készítője: [Jen Looper](https://twitter.com/jenlooper)

✅ Próbáld ki [ezt az érdekes eszközt](https://projector.tensorflow.org/) a szóbeágyazások kipróbálásához. Ha egy szóra kattintasz, megjelennek a hasonló szavak csoportjai: a „játék” például a „Disney”, a „Lego”, a „PlayStation” és a „konzol” szóval alkot egy csoportot.

### Elemzés és szófaji címkézés

Minden tokenizált szó megjelölhető szófajként – főnévként, igeként vagy melléknévként. A mondat `the quick red fox jumped over the lazy brown dog` szófaji címkéi például fox = főnév, jumped = ige lehetnek.

![elemzés](../../../../translated_images/hu/parse.d0c5bbe1106eae8f.webp)

> Egy mondat elemzése a **Büszkeség és balítélet**. Infografika készítője: [Jen Looper](https://twitter.com/jenlooper)

Az elemzés során felismerjük, hogy a mondatban mely szavak kapcsolódnak egymáshoz – például az `the quick red fox jumped` melléknév–főnév–ige sorrend, amely különbözik a `lazy brown dog` sorrendtől.  

### Szavak és kifejezések gyakorisága

Nagyobb szövegrész elemzésekor hasznos eljárás szótárat készíteni minden érdekes szóról vagy kifejezésről, és rögzíteni, milyen gyakran fordulnak elő. A kifejezés `the quick red fox jumped over the lazy brown dog` gyakorisága 2 a „the” esetében.

Nézzünk egy példaszöveget, amelyben megszámoljuk a szavak előfordulásait. Rudyard Kipling The Winners című verse a következő versszakot tartalmazza:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Mivel a kifejezések gyakoriságának vizsgálata szükség szerint lehet kis- és nagybetűérzékeny vagy attól független, a kifejezés `a friend` gyakorisága 2, a `the` gyakorisága pedig 6, a `travels` pedig 2.

### N-gramok

A szöveg adott hosszúságú szósorozatokra bontható: egyetlen szó (unigram), két szó (bigram), három szó (trigram) vagy tetszőleges számú szó (n-gram).

Például a `the quick red fox jumped over the lazy brown dog` 2-es n-gram pontszám a következő n-gramokat eredményezi:

1. a gyors 
2. gyors vörös 
3. vörös róka
4. róka átugrott 
5. átugrott fölött 
6. fölött a 
7. a lusta 
8. lusta barna 
9. barna kutya

Talán könnyebb úgy elképzelni, mintha egy csúszó ablak haladna végig a mondaton. Íme, így néz ki háromszavas n-gramok esetén; minden mondatban félkövér az n-gram:

1.   <u>**a gyors vörös**</u> róka átugrott a lusta barna kutya fölött
2.   a **<u>gyors vörös róka</u>** átugrott a lusta barna kutya fölött
3.   a gyors **<u>vörös róka átugrott</u>** a lusta barna kutya fölött
4.   a gyors vörös **<u>róka átugrott a fölött</u>** lusta barna kutya fölött
5.   a gyors vörös róka **<u>átugrott a fölött</u>** lusta barna kutya
6.   a gyors vörös róka átugrott **<u>a lusta barna</u>** kutya
7.   a gyors vörös róka átugrott a fölött <u>**lusta barna kutya**</u> fölött
8.   a gyors vörös róka átugrott a fölött **<u>lusta barna kutya</u>**

![n-gramok csúszó ablaka](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> 3-as n-gram érték: Infografika készítője: [Jen Looper](https://twitter.com/jenlooper)

### Főnévi szerkezetek kinyerése

A legtöbb mondatban van egy főnév, amely a mondat alanya vagy tárgya. Az angolban gyakran felismerhető, hogy az „a”, az „an” vagy a „the” áll előtte. A mondat alanyának vagy tárgyának „főnévi szerkezet kinyerésével” történő azonosítása gyakori NLP-feladat a mondat jelentésének megértésekor.

✅ Az „I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.” mondatban meg tudod találni a főnévi szerkezeteket?

A mondatban `the quick red fox jumped over the lazy brown dog` 2 főnévi szerkezet található: **gyors vörös róka** és **lusta barna kutya**.

### Szemantikai elemzés

Egy mondat vagy szöveg érzelmi töltése is elemezhető: hogy mennyire *pozitív* vagy *negatív* . Az érzelmi töltést a *polaritás* és a *objektivitás/szubjektivitás*. jellemzi. A polaritás értéke -1,0 és 1,0 között van (a negatívtól a pozitívig) , az objektivitásé pedig 0,0 és 1,0 között (a legobjektívebbtől a legszubjektívebbig).

✅ Később megtanulod, hogy a gépi tanulás többféle módot kínál az érzelmi töltés meghatározására. Az egyik módszer egy szakértő által pozitívként vagy negatívként besorolt szavak és kifejezések listája, amelyet a szövegre alkalmazva kiszámítható a polaritás értéke. Látod, hogy ez bizonyos esetekben miért működhet jól, máskor pedig kevésbé?

### Ragozás

A ragozás segítségével egy szó egyes vagy többes számú alakját kaphatod meg.

### Lematizálás

A *lemma* egy szóalakok csoportjának szótári alakja vagy címszava, például a *flew*, *flies*, *flying* a *fly*.

NLP-kutatók számára hasznos adatbázisok is rendelkezésre állnak, ezek közül kiemelkedik a következő:

### WordNet

[A WordNet](https://wordnet.princeton.edu/) szavak, szinonimák, antonimák és számos egyéb adat adatbázisa, amely sok különböző nyelv minden szavát tartalmazza. Rendkívül hasznos fordítóprogramok, helyesírás-ellenőrzők vagy bármilyen nyelvi eszköz készítésekor.

## NLP-könyvtárak

Szerencsére nem kell mindezeket a technikákat magadnak megvalósítanod, hiszen kiváló Python-könyvtárak állnak rendelkezésre. Ezek sokkal könnyebbé teszik a munkát azoknak a fejlesztőknek, akik nem a természetesnyelv-feldolgozásra vagy a gépi tanulásra szakosodtak. A következő leckékben további példákat találsz, itt pedig néhány hasznos példát tanulsz meg, amelyek segítenek a következő feladatban.

### Gyakorlat – a(z) `TextBlob` könyvtár használata

Használjuk a TextBlob nevű könyvtárat, amely hasznos API-kat kínál az ilyen típusú feladatok megoldásához. A TextBlob „óriások vállán áll: a [NLTK](https://nltk.org) és a [pattern](https://github.com/clips/pattern)vállán, és mindkettővel jól együttműködik”. Az API-ja jelentős mennyiségű ML-funkciót tartalmaz.

> Megjegyzés: A TextBlobhoz hasznos [Gyors kezdési](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) útmutató is elérhető; ezt tapasztalt Python-fejlesztőknek ajánljuk. 

A *főnévi szerkezetek*, azonosításához a TextBlob többféle kinyerőt kínál. 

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

    > Mi történik itt? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) „Olyan főnéviszerkezet-kinyerő, amely a ConLL-2000 tanító korpuszon tanított chunk-elemzést használ.” A ConLL-2000 a Computational Natural Language Learning 2000-es konferenciájára utal. A konferencia minden évben egy-egy nehéz NLP-probléma megoldására szervezett workshopot; 2000-ben ez a főnévi csoportok felismerése volt. A modellt a Wall Street Journal szövegein tanították, a „15–18. szakasz szolgált tanítóadatként (211727 token) a 20. szakasz pedig tesztadatként (47377 token)”. Az alkalmazott eljárásokról [itt](https://www.clips.uantwerpen.be/conll2000/chunking/) olvashatsz, az [eredményeket pedig](https://ifarm.nl/erikt/research/np-chunking.html).

### Kihívás – NLP-vel fejleszd tovább a botodat

Az előző leckében egy nagyon egyszerű kérdés-válasz botot készítettél. Most az érzelmi töltés elemzésével és az ahhoz illő válasz kiírásával teheted Marvint egy kicsit empatikusabbá. Egy `noun_phrase` főnévi szerkezetet is fel kell ismerned, és kérdezned kell róla.

A jobb társalgási bot elkészítésének lépései:

1. Írj ki útmutatót arról, hogyan kommunikáljon a felhasználó a bottal
2. Indíts egy ciklust 
   1. Fogadd a felhasználói bemenetet
   2. Ha a felhasználó kilépést kért, lépj ki
   3. Dolgozd fel a felhasználói bemenetet, és határozd meg a megfelelő, érzelmi töltéshez illő választ
   4. Ha érzelmi töltéssel rendelkező főnévi szerkezetet találsz, tedd többes számba, majd kérj további bemenetet a témáról
   5. Írd ki a választ
3. Térj vissza a 2. lépéshez

Íme egy kódrészlet az érzelmi töltés TextBlob segítségével történő meghatározásához. Figyeld meg, hogy mindössze négy *fokozata* van a válasznak érzelmi töltés szerint (de ha szeretnéd, több is lehet):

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

Íme néhány példa kimenet, amely segítségül szolgálhat (A felhasználói bemenet az olyan sorokon szerepel, amelyek ezzel kezdődnek: >):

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

A feladat egyik lehetséges megoldása [itt](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Tudásellenőrzés

1. Szerinted az empatikus válaszok „elhitették” volna valakivel, hogy a bot valóban megértette őt?
2. Hihetőbbé teszi a botot a főnévi szerkezet felismerése?
3. Miért lehet hasznos egy mondatból „főnévi szerkezetet” kinyerni?

---

Valósítsd meg a botot az előző tudásellenőrzés feladata alapján, majd próbáld ki egy barátodon. Be tudja csapni? Hihetőbbé tudod tenni a botodat?

## 🚀 Kihívás

Válassz egy feladatot az előző tudásellenőrzésből, és próbáld megvalósítani. Próbáld ki a botot egy barátodon. Be tudja csapni? Hihetőbbé tudod tenni a botodat?

## [Óra utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Ismétlés és önálló tanulás

A következő leckékben többet tanulsz majd az érzelmi töltés elemzéséről. Tájékozódj erről az érdekes technikáról például az alábbi cikkekből: [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Feladat 

[Készíts egy beszélgetős botot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->