# Fordítás és hangulatelemzés gépi tanulással

Az előző leckékben megtanultad, hogyan építs egyszerű botot a `TextBlob`segítségével, amely a háttérben gépi tanulást használ olyan alapvető NLP-feladatok elvégzésére, mint például a főnévi kifejezések kinyerése. A számítógépes nyelvészet másik fontos kihívása a pontos _fordítás_ egyik beszélt vagy írott nyelvről a másikra.

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/35)

A fordítás nagyon nehéz feladat, amit tovább bonyolít, hogy több ezer nyelv létezik, és mindegyiknek egészen eltérő nyelvtani szabályai lehetnek. Az egyik megközelítés az, hogy egy nyelv, például az angol formális nyelvtani szabályait nyelvfüggetlen struktúrává alakítjuk, majd egy másik nyelvre való átalakítással fordítjuk le. Ez a megközelítés a következő lépéseket jelenti:

1. **Azonosítás**. Azonosítsd vagy címkézd meg a bemeneti nyelv szavait, például főnévként, igeként stb.
2. **A fordítás elkészítése**. Készítsd el minden egyes szó közvetlen fordítását a célnyelv formátumában.

### Példamondat: angolról írre

Angolul a mondat _Boldognak érzem magam_ három szóból áll, ebben a sorrendben:

- **alany** (én)
- **ige** (érzek)
- **melléknév** (boldog)

Az ír nyelvben azonban ugyanez a mondat egészen más nyelvtani szerkezetű: az olyan érzelmeket, mint a "*boldog*" vagy "*szomorú*" úgy fejezik ki, mintha *rajtad* lennének.

Az angol kifejezés `I feel happy` írül így hangzik `Tá athas orm`. A *szó szerinti* fordítás így hangzana: `Happy is upon me`.

Egy ír beszélő angolra fordítva ezt mondaná: `I feel happy`, nem pedig azt, hogy `Happy is upon me`, mert érti a mondat jelentését akkor is, ha a szavak és a mondatszerkezet eltérnek.

Az ír mondat formális szórendje:

- **ige** (Tá, azaz van)
- **melléknév** (áthas, azaz boldog)
- **alany** (orm, azaz rajtam)

## Fordítás

Egy egyszerű fordítóprogram csak a szavakat fordíthatja le, a mondatszerkezet figyelmen kívül hagyásával.

✅ Ha felnőttként tanultál meg egy második (vagy akár egy harmadik vagy további) nyelvet, lehet, hogy az anyanyelveden gondolkodva kezdtél, fejben szóról szóra lefordítottál egy gondolatot a második nyelvre, majd kimondtad a fordítást. Az egyszerű fordítóprogramok is hasonlóan működnek. Fontos túllépni ezen a szakaszon ahhoz, hogy folyékonyan beszélj!

Az egyszerű fordítás hibás (és olykor nevetséges) félrefordításokhoz vezet: `I feel happy` szó szerint ezt jelenti: `Mise bhraitheann athas` írül. Ez azt jelenti, hogy (szó szerint) `me feel happy` és nem érvényes ír mondat. Bár az angolt és az írt két, egymáshoz közeli szigeten beszélik, nagyon különböző nyelvek, eltérő nyelvtani szerkezetekkel.

> Megnézhetsz néhány videót az ír nyelvi hagyományokról, például [ezt](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Gépi tanulási megközelítések

Eddig a természetes nyelvi feldolgozás formális szabályokon alapuló megközelítéséről tanultál. Egy másik megközelítés figyelmen kívül hagyja a szavak jelentését, és _ehelyett gépi tanulással ismeri fel a mintázatokat_. Ez a fordításban is működhet, ha sok szöveg áll rendelkezésedre (egy *korpusz*) vagy szövegek (*korpuszai*) mind a forrás-, mind a célnyelven.

Vegyük például *a Büszkeség és balítélet*, esetét, Jane Austen 1813-ban írt, jól ismert angol regényét. Ha összeveted a könyv angol változatát a könyv emberi fordításával *franciául*, felismerheted, hogy az egyik nyelv kifejezései hogyan vannak _idiomatikusan_ lefordítva a másik nyelvre. Mindjárt ezt fogod tenni.

Például, ha egy angol kifejezést, például `I have no money` szó szerint lefordítanak franciára, abból ez lehet: `Je n'ai pas de monnaie`. A „monnaie” egy trükkös francia „hamis barát”, mivel a „money” és a „monnaie” nem szinonimák. Egy ember által készített jobb fordítás lehetne `Je n'ai pas d'argent`, mert ez jobban visszaadja azt a jelentést, hogy nincs pénzed (ahelyett, hogy „aprópénzed” nincs, ami a „monnaie” jelentése).

![monnaie](../../../../translated_images/hu/monnaie.606c5fa8369d5c3b.webp)

> A kép forrása: [Jen Looper](https://twitter.com/jenlooper)

Ha egy gépi tanulási modell elegendő emberi fordításból épül fel, javíthatja a fordítások pontosságát azáltal, hogy felismeri a korábban mindkét nyelvet beszélő szakértők által lefordított szövegekben gyakran előforduló mintázatokat.

### Választható gyakorlat – gépi fordítás

`TextBlob.translate()` eltávolították a TextBlob 0.18.0-s verziójából. Az alábbi helyi hangulatelemzési gyakorlatok a `TextBlob` használják, és nincs szükségük fordítószolgáltatásra. Ha szeretnéd kipróbálni a gépi fordítást, opcionálisan használhatod a `GoogleTranslator` könyvtár `deep-translator` modulját.

Az élő fordítás opcionális. Ha van internet-hozzáférésed, és elérhető a Google Fordító, telepítsd a könyvtárakat az aktív Python-környezetedbe:

```bash
python -m pip install deep-translator textblob
```

Próbáld ki a híres első sort a következő műből: **Büszkeség és balítélet**. A példa futtatásakor a mondatot a Google külső fordítószolgáltatásának küldi el, ezért csak ezt a közzétett Jane Austen-szöveget használd, személyes, privát vagy bizalmas szöveget soha:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

A Google Fordító ilyen fordítást adhat: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Ez csak szemléltető példa, nem a jelenlegi futtatás eredménye; a pontos kimenet változhat a szolgáltatás frissítéseivel.

Hasonlítsd össze V. Leconte és Ch. Pressoir 1932-es francia fordításával:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

Az 1932-es változat olyan részleteket is tartalmaz, amelyek az eredeti mondatban nem szerepelnek. A példák segítségével gondold át, hogyan befolyásolhatják a fordítási döntések a jelentést és a kontextust; sem a gépi, sem az emberi fordítás nem mindig jobb a másiknál.

> Mi történik itt? A háttérben a `GoogleTranslator` Google Fordítót használja, egy kifinomult mesterségesintelligencia-rendszert, amely több millió kifejezést képes feldolgozni, hogy megjósolja az adott feladathoz legmegfelelőbb szöveget. Ehhez a példához internetkapcsolat szükséges, API-kulcs viszont nem. A szöveget külső szolgáltatásnak küldi el, ezért ne használj bizalmas vagy privát szöveget. A szolgáltatás elérhetősége és a sebességkorlátozások befolyásolhatják a gyakorlatot.

Ha nem férsz hozzá a Google Fordítóhoz, vagy a szolgáltatás nem érhető el, illetve korlátozza a kérések számát, hagyd ki az élő példát, és használd a fenti két mintát. Nem kell tudnod franciául, és könyvtárat sem kell telepítened: az angol mondat azt állítja, hogy egy gazdag, nőtlen férfitől elvárható, hogy feleséget akarjon. Az 1932-es szöveg azzal folytatódik, hogy a szomszédok a lányaik lehetséges férjeként tekintenek rá. Ez a kontextus segít a jelentés megvitatásában, de a hossz önmagában nem mutatja meg a pontosságot vagy a hangnemet. Ezután gondold át a következőket:

- Mely gondolatok szerepelnek az angol mondatból mindkét mintában? Milyen további gondolat jelenik meg az 1932-es szövegben?
- Hogyan befolyásolja ez a hozzáadott kontextus a jelentést és a pontosságot?
- Mit figyelhetsz meg a hossz és a megfogalmazás kapcsán? Mely, a pontos jelentésre vagy hangnemre vonatkozó megítéléshez kellene tudnod franciául?
- A részletek hozzáadása automatikusan jobbá teszi a fordítást? Miért igen vagy miért nem?

✅ Ha elérhető az élő fordítás, próbálj ki még néhány mondatot. Hasonlítsd össze az eredményeket a megadott példákkal, és beszéljétek meg, hogy mikor lehet hasznosak az eltérő fordítási megoldások.

## Hangulatelemzés

A gépi tanulás egy másik területe, ahol nagyon jól működhet, a hangulatelemzés. A hangulat gépi tanulás nélküli elemzéséhez azonosíthatjuk a „pozitív” és „negatív” szavakat és kifejezéseket. Ezután egy új szöveg esetén összeadhatjuk a pozitív, negatív és semleges szavak értékét, hogy meghatározzuk a szöveg általános hangulatát. 

Ez a megközelítés könnyen félrevezethető, ahogy azt a Marvin-feladatban is láthattad: a mondat `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` szarkasztikus, negatív hangulatú, de az egyszerű algoritmus a „great”, „wonderful” és „glad” szavakat pozitívnak, a „waste”, „lost” és „dark” szavakat pedig negatívnak érzékeli. Az egymásnak ellentmondó szavak befolyásolják az összesített hangulatot.

✅ Állj meg egy pillanatra, és gondold át, hogyan fejezzük ki a szarkazmust beszélőként. A hangsúly és a hanglejtés nagy szerepet játszik. Próbáld különböző módokon kimondani a következőt: „Nos, ez a film nagyszerű volt”, és figyeld meg, hogyan közvetíti a hangod a jelentést.

### Gépi tanulási megközelítések

A gépi tanulási megközelítés során kézzel gyűjtenénk össze negatív és pozitív szövegeket – például tweeteket, filmkritikákat vagy bármi mást, amit az emberek pontoznak *és* írásos véleménnyel látnak el. Ezután NLP-technikák alkalmazhatók a véleményekre és a pontszámokra, így mintázatok rajzolódhatnak ki (például a pozitív filmkritikákban gyakrabban fordulhat elő az „Oscar-díjra érdemes” kifejezés, mint a negatívakban, vagy a pozitív étteremértékelésekben sokkal többször szerepelhet a „gasztronómiai” szó, mint az „undorító”).

> ⚖️ **Példa**: Ha egy politikus irodájában dolgoznál, és egy új törvényről folyna vita, az állampolgárok támogató vagy a törvény ellenző e-maileket írhatnának az irodának. Tegyük fel, hogy azt a feladatot kapod, hogy olvasd el az e-maileket, és oszd őket két csoportba: *mellette* és *ellene*. Ha nagyon sok e-mail érkezne, könnyen túlterhelne, ha mindet megpróbálnád elolvasni. Nem lenne jó, ha egy bot el tudná olvasni mindet helyetted, megértené őket, és megmondaná, melyik e-mail melyik csoportba tartozik? 
> 
> Ennek egyik módja a gépi tanulás használata. A modellt az *ellene* szóló e-mailek egy részével és a *mellette* szóló e-mailek egy részével tanítanád be. A modell hajlamos lenne bizonyos kifejezéseket és szavakat az ellenző, másokat pedig a támogató állásponthoz társítani, *de a tartalmat nem értené meg*, csupán azt, hogy bizonyos szavak és mintázatok nagyobb valószínűséggel fordulnak elő egy *ellenző* vagy egy *támogató* e-mailben. A modellt olyan e-mailekkel tesztelhetnéd, amelyeket nem használtál a betanításához, és megnézhetnéd, ugyanarra a következtetésre jut-e, mint te. Ha elégedett lennél a modell pontosságával, a később érkező e-maileket mindegyik elolvasása nélkül is feldolgozhatnád.

✅ Ismerős ez a folyamat a korábbi leckékben használt eljárások közül valamelyikből?

## Gyakorlat – hangulati mondatok

A hangulatot egy *polaritásértékkel* mérjük, amely -1 és 1 között változik; a -1 a legnegatívabb, az 1 pedig a legpozitívabb hangulatot jelenti. Az objektivitást (0) és a szubjektivitást (1).

Nézzük meg újra Jane Austen *Büszkeség és balítélet*. című művét, amely itt érhető el: [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Az alábbi példa egy rövid programot mutat be, amely elemzi a könyv első és utolsó mondatának hangulatát, majd megjeleníti a polaritását és a szubjektivitási/objektivitási pontszámát.

Ez a gyakorlat helyben, a [kurzus követelményei](../../../../requirements.txt)között szereplő TextBlob használatával fut. Ha csak ezt a gyakorlatot végzed el, telepítsd a `python -m pip install textblob` könyvtárat az aktív környezetedbe. Nincs szükséged a könyv letöltésére, és arra sem, hogy `deep-translator` pontszámot rendelj ehhez a két mondathoz.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Olvasd el a mondatok mellett kiírt `polarity` és `subjectivity` értékeket. Melyik mondatot értékeli pozitívabbnak a TextBlob? Hasonlítsd össze az eredményt azzal, ahogyan te értelmezed a szavakat: *good fortune* és *warmest gratitude*.

## Kihívás – a hangulat polaritásának ellenőrzése

A feladatod annak megállapítása, hogy a hangulat polaritását használva a *Büszkeség és balítélet* több teljesen pozitív mondatot tartalmaz-e, mint teljesen negatívat. Ehhez feltételezheted, hogy az 1-es vagy -1-es polaritáspontszám rendre teljesen pozitív vagy teljesen negatív hangulatot jelent.

**Lépések:**

1. Válaszd ki a **Plain Text UTF-8** formátumot a [Project Gutenberg könyvoldalán](https://www.gutenberg.org/ebooks/1342). Mentsd el `pride.txt` a futtatni kívánt jegyzetfüzet mellé. Távolítsd el a metaadatokat a fájl elejéről és végéről, és csak a könyv szövege maradjon benne. A teljes könyvet feldolgozó gyakorlathoz a TextBlobnak az NLTK angol mondatokra szolgáló tokenizálójára is szüksége van: futtasd le egyszer `python -m nltk.downloader punkt_tab` az aktív környezetedben.
2. Nyisd meg a fájlt Pythonban, és olvasd be a tartalmát sztringként
3. Hozz létre egy TextBlob-objektumot a könyv szövegéből
4. Ciklusban elemezd a könyv minden mondatát
   1. Ha a polaritás értéke 1 vagy -1, tárold el a mondatot a pozitív vagy negatív üzenetek tömbjében vagy listájában
5. Végül írasd ki az összes pozitív és negatív mondatot (külön) és mindkét csoport darabszámát.

Íme egy minta [megoldás](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Tudásellenőrzés

1. A hangulatelemzés a mondatban használt szavakon alapul, de vajon a kód *megérti* a szavakat?
2. Szerinted pontos a hangulat polaritásának meghatározása, vagyis *egyetértesz* a pontszámokkal?
   1. Különösen: egyetértesz vagy nem értesz egyet az alábbi mondatok teljesen **pozitív** polaritásával?
      * „Milyen kiváló apjuk van nektek, lányok!” mondta, amikor becsukódott az ajtó.
      * „Úgy vélem, már befejezte Mr. Darcy vizsgálatát” – mondta Miss Bingley. „És kérem, mi az eredmény?” „Tökéletesen meggyőzött arról, hogy Mr. Darcy hibátlan.
      * Milyen csodálatosan történnek az ilyen dolgok!
      * A világon mindennél jobban irtózom az efféle dolgoktól.
      * Charlotte, azt hiszem, kiváló háziasszony.
      * „Ez valóban elragadó”!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. A következő 3 mondat egyértelműen pozitív érzelmi töltést kapott, de alaposabban elolvasva nem pozitív mondatok. Miért gondolta az érzelemelemzés, hogy pozitívak?
      * Akkor leszek igazán boldog, ha véget ér a netherfieldi tartózkodása!” „Bárcsak bármit mondhatnék, amivel megvigasztalhatlak” – felelte Elizabeth; „de ez teljesen meghaladja a képességeimet.”
      * Bárcsak láthatnálak boldognak!
      * A szorongásunk, drága Lizzy, nagyon nagy.
   3. Egyetértesz vagy nem értesz egyet az egyértelműen **negatív** polaritású alábbi mondatokkal?
      - Mindenkit visszataszít a büszkesége.
      - „Szeretném tudni, hogyan viselkedik idegenek között.” „Akkor majd megtudod — de készülj fel valami igazán rettenetesre.”
      - A szünet Elizabeth számára rettenetes volt.
      - Rettenetes lenne!

✅ Jane Austen bármely rajongója tudja, hogy műveiben gyakran bírálja az angol régenskor társadalmának nevetségesebb vonásait. Elizabeth Bennett, a *Büszkeség és balítélet*, főszereplője, éles társadalmi megfigyelő (akárcsak a szerző) nyelvezete pedig gyakran erősen árnyalt. Még Mr. Darcy is (a történet szerelmi hőse) megjegyzi Elizabeth játékos, incselkedő szóhasználatát: „Már elég régóta van szerencsém az ismeretségéhez ahhoz, hogy tudjam: nagy örömét leli abban, ha időnként olyan véleményeket hangoztat, amelyek valójában nem is az önéi.”

---

## 🚀Kihívás

Tudod még jobbá tenni Marvint azzal, hogy további jellemzőket nyersz ki a felhasználói bevitelből?

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Áttekintés és önálló tanulás

Számos módszer létezik a szöveg érzelmi töltésének becslésére. Gondolj olyan üzleti alkalmazásokra, amelyek használhatják ezt a technikát, és arra, hogyan vezethet félre. Gondold át újra a *Büszkeség és balítélet* fenti példákat: milyen kontextust vagy árnyalatot hagy figyelmen kívül egy szavakon alapuló pontszám?

## Feladat 

[Költői szabadság](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->