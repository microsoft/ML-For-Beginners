# Fordítás és hangulatelemzés ML-lel

Az előző leckékben megtanultad, hogyan építs alapvető botot a következő használatával: `TextBlob`, egy olyan könyvtár, amely a háttérben ML-t használ alapvető NLP-feladatok, például főnévi szerkezetek kinyerésének végrehajtására. A számítógépes nyelvészet másik fontos kihívása a pontos _fordítás_ egy mondat egyik beszélt vagy írott nyelvről egy másikra.

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/35)

A fordítás nagyon nehéz feladat, amit tovább bonyolít, hogy több ezer nyelv létezik, és mindegyiknek nagyon eltérő nyelvtani szabályai lehetnek. Az egyik megközelítés az, hogy az egyik nyelv, például az angol formális nyelvtani szabályait egy nyelvfüggetlen szerkezetté alakítjuk, majd egy másik nyelvre való visszaalakítással fordítjuk le. Ez a megközelítés azt jelenti, hogy a következő lépéseket kell elvégezned:

1. **Azonosítás**. Azonosítsd vagy címkézd a bemeneti nyelv szavait főnévként, igeként stb.
2. **Fordítás létrehozása**. Készíts közvetlen fordítást minden szóról a célnyelv formátumában.

### Példamondat angolról írre fordítva

Angolul a mondat: _Boldognak érzem magam_ három szóból áll, sorrendjük:

- **alany** (én)
- **ige** (érzek)
- **melléknév** (boldog)

Az „ír” nyelvben azonban ugyanez a mondat egészen eltérő nyelvtani szerkezetű – az olyan érzelmeket, mint a "*boldog*" vagy "*szomorú*" úgy fejezik ki, hogy azok *rajtad* vannak.

Az angol kifejezés `I feel happy` írül így hangzik: `Tá athas orm`. Egy *szó szerinti* fordítás így szólna: `Happy is upon me`.

Egy ír anyanyelvű angolra fordítva ezt mondaná: `I feel happy`, nem pedig azt, hogy `Happy is upon me`, mert érti a mondat jelentését akkor is, ha a szavak és a mondatszerkezet eltérnek.

A mondat formális szórendje írül:

- **ige** (Tá, azaz van)
- **melléknév** (athas, azaz boldog)
- **alany** (orm, azaz rajtam)

## Fordítás

Egy naiv fordítóprogram talán csak a szavakat fordítja le, a mondatszerkezetet figyelmen kívül hagyva.

✅ Ha felnőttként tanultál egy második (vagy harmadik, esetleg további) nyelvet, talán úgy kezdted, hogy az anyanyelveden gondolkodtál, fejben szóról szóra lefordítottál egy gondolatot a második nyelvre, majd kimondtad a fordítást. A naiv fordítóprogramok hasonlóan működnek. A folyékonyság eléréséhez fontos túljutni ezen a szakaszon!

A naiv fordítás rossz (és néha mulatságos) félrefordításokhoz vezet: `I feel happy` szó szerint ezt jelenti: `Mise bhraitheann athas` írül. Ez azt jelenti, hogy (szó szerint) `me feel happy` , és nem érvényes ír mondat. Bár az angolt és az írt két szomszédos szigeten beszélik, nagyon különböző nyelvek, eltérő nyelvtani szerkezetekkel.

> Videókat nézhetsz az ír nyelvi hagyományokról, például [ezt](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Gépi tanulási megközelítések

Eddig a természetesnyelv-feldolgozás formális szabályokon alapuló megközelítéséről tanultál. Egy másik megközelítés figyelmen kívül hagyja a szavak jelentését, és _ehelyett gépi tanulással ismeri fel a mintákat_. Ez fordítás esetén működhet, ha sok szöveg áll rendelkezésedre (egy *korpuszból*) vagy szövegből (*korpuszokból*) mind a forrás-, mind a célnyelven.

Például vegyük *a Büszkeség és balítélet*, esetét, amely Jane Austen 1813-ban írt, jól ismert angol regénye. Ha elolvasod angolul a könyvet, majd elolvasod a könyv emberi fordítását *franciául*, , felismerheted az egyik nyelv olyan kifejezéseit, amelyeket a másikban _idiomatikusan_ fordítottak le. Mindjárt te is ezt fogod tenni.

Például ha egy angol kifejezést, például a `I have no money` kifejezést szó szerint franciára fordítják, így hangozhat: `Je n'ai pas de monnaie`. A „monnaie” egy megtévesztő francia „hamis barát”, mivel a „money” és a „monnaie” nem szinonimák. Egy ember által készített jobb fordítás így hangozhatna: `Je n'ai pas d'argent`, mert ez jobban kifejezi azt, hogy nincs pénzed, (nem pedig azt, hogy aprópénzed van – a „monnaie” jelentése ugyanis aprópénz).

![monnaie](../../../../translated_images/hu/monnaie.606c5fa8369d5c3b.webp)

> A kép forrása: [Jen Looper](https://twitter.com/jenlooper)

Ha egy ML-modell elegendő emberi fordítással rendelkezik a betanításához, javíthatja a fordítások pontosságát azáltal, hogy felismeri a mindkét nyelv szakértő anyanyelvi beszélői által korábban lefordított szövegekben előforduló gyakori mintákat.

### Gyakorlat – fordítás

`TextBlob.translate()` kikerült a TextBlob 0.18.0 verziójából. Használd a `GoogleTranslator` könyvtárat a `deep-translator` könyvtárból a mondatok fordításához. Az alábbi hangulatelemzési gyakorlathoz hagyd meg a `TextBlob` részt.

Telepítsd a könyvtárakat az aktív Python-környezetedbe:

```bash
python -m pip install deep-translator textblob
```

Próbáld ki a **Büszkeség és balítélet**:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

híres első mondatát. A Google Fordító például így fordíthatja: „Egyetemes igazság, hogy egy jelentős vagyonnal rendelkező nőtlen férfinak feleségre van szüksége!”. A pontos eredmény a szolgáltatás frissítésével változhat.

Vitatható, hogy ez a gépi fordítás valójában sokkal pontosabb, mint a könyv V. Leconte és Ch. Pressoir által készített 1932-es francia fordítása:

„Egyetemes igazság, hogy egy szép vagyonnal rendelkező agglegény vágyik a házasságra, és bár érzéseiről keveset tudunk, amikor új lakhelyre érkezik, szomszédai fejében olyannyira rögzült ez a gondolat, hogy nyomban valamelyik lányuk törvényes tulajdonának tekintik.”

Ebben az esetben az ML által segített fordítás jobb munkát végez, mint az emberi fordító, aki „az érthetőség kedvéért” szükségtelenül olyan szavakat ad a szerző szájába, amelyeket az eredetiben nem használt.

> Mi történik itt? A háttérben a `GoogleTranslator` a Google Fordítót használja, egy kifinomult MI-t, amely több millió kifejezést képes elemezni, hogy megjósolja az adott feladathoz legmegfelelőbb szövegrészeket. Ehhez a példához internetkapcsolat szükséges, API-kulcs viszont nem. A szöveget egy külső szolgáltatásnak küldi el, ezért ne használj bizalmas vagy személyes szöveget. A szolgáltatás elérhetősége és a lekérdezési korlátok befolyásolhatják a gyakorlatot.

✅ Próbálj ki még néhány mondatot. Melyik a jobb: az ML-alapú vagy az emberi fordítás? Milyen esetekben?

## Hangulatelemzés

A gépi tanulás egy másik területen is nagyon jól működhet: ez a hangulatelemzés. A hangulat ML nélküli elemzésének egyik módja a „pozitív” és „negatív” szavak, illetve kifejezések azonosítása. Ezután egy új szövegben összeadjuk a pozitív, negatív és semleges szavak értékeit, így azonosítjuk az általános hangulatot. 

Ez a megközelítés könnyen megtéveszthető, ahogy azt a Marvin-feladatban láthattad: a mondat `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` szarkasztikus, negatív hangulatú, de az egyszerű algoritmus a „great”, „wonderful” és „glad” szavakat pozitívnak, a „waste”, „lost” és „dark” szavakat pedig negatívnak érzékeli. Az általános hangulatot ezek az egymásnak ellentmondó szavak befolyásolják.

✅ Állj meg egy pillanatra, és gondold végig, hogyan fejezzük ki emberként a szarkazmust. A hanglejtésnek nagy szerepe van. Próbáld különböző módokon kimondani ezt: „Hát, ez a film aztán fantasztikus volt”, és figyeld meg, hogyan közvetíti a hangod a jelentést.

### ML-alapú megközelítések

Az ML-alapú megközelítés során kézzel gyűjtünk negatív és pozitív szövegeket – tweeteket, filmkritikákat vagy bármi mást, amihez az emberek pontszámot adtak, *és* írásos véleményt is mellékeltek. Ezután NLP-technikákat alkalmazhatunk a véleményekre és pontszámokra, hogy minták rajzolódjanak ki (például a pozitív filmkritikákban gyakrabban szerepel az „Oscar-díjra érdemes” kifejezés, mint a negatívakban, vagy a pozitív étteremkritikákban sokkal többször olvasható az „ínyenc”, mint az „undorító”).

> ⚖️ **Példa**: Tegyük fel, hogy egy politikus irodájában dolgozol, és éppen egy új törvényjavaslatról vitáznak. Az emberek olyan e-maileket írhatnak az irodának, amelyekben támogatják vagy ellenzik az adott törvényjavaslatot. Tegyük fel, hogy az a feladatod, hogy elolvasd az e-maileket, és két csoportba rendezd őket: *támogató* és *ellenző*. Ha sok e-mail érkezik, túl nagy feladat lehet mindet elolvasni. Nem lenne jó, ha egy bot mindet elolvasná helyetted, megértené őket, és megmondaná, melyik csoportba tartozik az egyes e-mail? 
> 
> Ennek egyik módja a gépi tanulás. A modellt betanítanád az *ellenző* e-mailek egy részével és a *támogató* e-mailek egy részével. A modell az ellenzést és a támogatást bizonyos kifejezésekkel és szavakkal társítaná, *de a tartalmukat nem értené meg,*, csupán azt, hogy bizonyos szavak és minták nagyobb valószínűséggel fordulnak elő egy *ellenző* vagy egy *támogató* e-mailben. Kipróbálhatnád olyan e-mailekkel, amelyeket nem használtál a modell betanításához, és megnézhetnéd, ugyanarra a következtetésre jut-e, mint te. Ha elégedett vagy a modell pontosságával, a későbbiekben anélkül dolgozhatnád fel vele az e-maileket, hogy mindegyiket el kellene olvasnod.

✅ Ismerősnek hangzik ez a folyamat a korábbi leckékben használt eljárások alapján?

## Gyakorlat – érzelmi töltetű mondatok

A hangulatot egy *polarítási* érték méri, -1 és 1 között; a -1 a legnegatívabb, az 1 pedig a legpozitívabb hangulatot jelenti. Az objektivitást is mérjük egy 0 és 1 közötti értékkel, (0) valamint a szubjektivitást. (1).

Nézd meg újra Jane Austen *Büszkeség és balítélet*. című művét. A szöveg itt érhető el: [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Az alábbi példa egy rövid programot mutat be, amely elemzi a könyv első és utolsó mondatainak hangulatát, majd megjeleníti azok hangulatpolarítását és szubjektivitási/és objektivitási értékét.

A fent leírt `TextBlob` könyvtárat (kell használnod) annak meghatározásához, hogy `sentiment` (nem kell saját hangulatszámítót írnod) a következő feladatban.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

A következő kimenetet látod:

```output
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want # of a wife. has a sentiment of Sentiment(polarity=0.20952380952380953, subjectivity=0.27142857142857146)

Darcy, as well as Elizabeth, really loved them; and they were
     both ever sensible of the warmest gratitude towards the persons
      who, by bringing her into Derbyshire, had been the means of
      uniting them. has a sentiment of Sentiment(polarity=0.7, subjectivity=0.8)
```

## Kihívás – a hangulatpolarítás ellenőrzése

A feladatod annak meghatározása hangulatpolarítás alapján, hogy a *Büszkeség és balítélet* több teljesen pozitív mondatot tartalmaz-e, mint teljesen negatívat. Ehhez a feladathoz feltételezheted, hogy az 1-es vagy -1-es polaritási érték rendre teljesen pozitív vagy teljesen negatív hangulatot jelent.

**Lépések:**

1. Tölts le egy [példányt a Büszkeség és balítéletből](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) a Project Gutenbergről .txt fájlként. Távolítsd el a fájl elején és végén található metaadatokat, és csak az eredeti szöveget hagyd meg.
2. Nyisd meg a fájlt Pythonban, és olvasd be a tartalmát karakterláncként.
3. Hozz létre egy TextBlob-objektumot a könyv szövegéből.
4. Egy ciklusban elemezd a könyv minden mondatát.
   1. Ha a polaritás 1 vagy -1, tárold a mondatot a pozitív vagy negatív üzeneteket tartalmazó tömbben vagy listában.
5. A végén írasd ki az összes pozitív és negatív mondatot, (külön-külön,) valamint mindkét csoport elemszámát.

Itt találsz egy példa [megoldást](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Tudásellenőrzés

1. A hangulatelemzés a mondatban használt szavakon alapul, de vajon a kód *érti* a szavakat?
2. Szerinted pontos a hangulatpolarítás, vagyis *egyetértesz* a pontszámokkal?
   1. Különösen azt illetően értesz egyet vagy nem értesz egyet azzal, hogy a következő mondatok polaritása teljesen **pozitív** legyen?
      * „Milyen kiváló apátok van, lányok!” – mondta, amikor becsukódott az ajtó.
      * „Úgy látom, befejezte Mr. Darcy vizsgálatát” – mondta Miss Bingley. „És kérem, mi az eredmény?” „Teljesen meggyőződtem arról, hogy Mr. Darcyban nincs semmi hiba.”
      * Milyen csodálatosan történnek az ilyen dolgok!
      * A világon mindennél jobban utálom az efféle dolgokat.
      * Charlotte kiváló gazdasszony, azt hiszem.
      * „Ez igazán elragadó!
      * Annyira boldog vagyok!
      * Nagyszerű ötletnek tartod a pónikat.
   2. A következő három mondat teljesen pozitív hangulatú pontszámot kapott, de alaposabban elolvasva nem pozitívak. Miért gondolta a hangulatelemzés, hogy pozitív mondatok?
      * Boldog leszek, ha véget ér a Netherfieldben töltött idő!” „Bárcsak mondhatnék valamit, amivel megvigasztalhatom” – felelte Elizabeth –, „de ez teljességgel meghaladja az erőmet.”
      * Bárcsak láthatnám, hogy boldog vagy!
      * Kedves Lizzy, nagyon nagy a bánatunk.
   3. Egyetértesz vagy nem értesz egyet azzal, hogy a következő mondatok polaritása teljesen **negatív** legyen?
      - Mindenkit felháborít a gőgje.
      - „Szeretném tudni, hogyan viselkedik idegenek társaságában.” „Akkor majd megtudja – de készüljön fel valami rettenetesre.”
      - Elizabeth számára rettenetes volt a szünet.
      - Rettenetes lenne.!

✅ Jane Austen bármelyik rajongója tudja, hogy gyakran használta könyveit a régenskori angol társadalom nevetségesebb vonásainak bírálatára. Elizabeth Bennett, a *Büszkeség és balítélet*, főszereplője éles szemű társadalmi megfigyelő, (akárcsak a szerző,) és a nyelvezete gyakran sokrétű jelentéseket hordoz. Még Mr. Darcy, (a történet szerelmi hőse is) megjegyzi Elizabeth játékos, ugratódzó szóhasználatát: „Elég régóta van szerencsém az ismeretségéhez ahhoz, hogy tudjam: nagy örömét leli abban, ha időnként olyan véleményeket hangoztat, amelyek valójában nem is az önéi.”

---

## 🚀Kihívás

Tudod még jobbá tenni Marvint azzal, hogy további jellemzőket nyersz ki a felhasználói bemenetből?

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Áttekintés és önálló tanulás

A szövegek hangulatelemzésére számos módszer létezik. Gondolj azokra az üzleti alkalmazásokra, amelyek hasznosíthatják ezt a technikát. Azt is gondold át, hogyan vallhat kudarcot. Olvass többet az olyan kifinomult, vállalati használatra kész rendszerekről, amelyek hangulatelemzést végeznek, például [Azure Text Analysis](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Próbálj ki néhányat a fenti Büszkeség és balítélet-mondatok közül, és nézd meg, képes-e felismerni az árnyalatokat.

## Feladat 

[Költői szabadság](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->