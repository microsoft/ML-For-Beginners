# Gépi tanulási megoldások készítése felelős MI-vel
 
![A felelős MI összefoglalása a gépi tanulásban, sketchnote formájában](../../../../translated_images/hu/ml-fairness.ef296ebec6afc98a.webp)
> A sketchnote-ot készítette: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Bevezetés

Ebben a tananyagban elkezdjük feltárni, hogyan van hatással a gépi tanulás a mindennapi életünkre, és hogyan lehet erre hatással. Már most is részt vesznek rendszerek és modellek a mindennapi döntéshozatalban, például az egészségügyi diagnózisok felállításában, a hitelkérelmek elbírálásában vagy a csalások felderítésében. Ezért fontos, hogy ezek a modellek jól működjenek, és megbízható eredményeket adjanak. Ahogy bármely szoftveralkalmazás, az MI-rendszerek sem mindig váltják be az elvárásokat, vagy nem kívánt eredményre vezetnek. Ezért elengedhetetlen, hogy megértsük és meg tudjuk magyarázni egy MI-modell viselkedését. 

Képzeljük el, mi történhet, ha az e modellek létrehozásához használt adatokból hiányoznak bizonyos demográfiai csoportok, például faji, nemi, politikai nézetek szerinti vagy vallási csoportok, vagy aránytalanul nagy mértékben szerepelnek bennük. Mi történik akkor, ha a modell kimenetét úgy értelmezik, hogy az egyes demográfiai csoportokat előnyben részesítsen? Milyen következményekkel jár ez az alkalmazásra nézve? Továbbá mi történik, ha a modell kedvezőtlen eredményt ad, és árt az embereknek? Ki felel az MI-rendszerek viselkedéséért? Ezeket a kérdéseket járjuk körül ebben a tananyagban. 

Ebben a leckében a következőkről lesz szó: 

- Ismerje fel a méltányosság fontosságát a gépi tanulásban és a méltányossággal kapcsolatos károkat.
- Ismerkedjen meg a kiugró értékek és szokatlan helyzetek vizsgálatának gyakorlatával a megbízhatóság és a biztonság szavatolása érdekében
- Értse meg, miért fontos mindenkit képessé tenni arra, hogy befogadó rendszereket tervezzünk
- Ismerje meg az adatok és az emberek adatvédelmének és biztonságának fontosságát
- Lássa át, milyen fontos az átlátható, „üvegdoboz” megközelítés az MI-modellek viselkedésének magyarázatához
- Tartsa szem előtt, hogy az elszámoltathatóság elengedhetetlen az MI-rendszerekbe vetett bizalom kiépítéséhez

## Előfeltétel

Előfeltételként kérjük, végezze el a „Felelős MI alapelvei” tanulási útvonalat, és nézze meg az alábbi videót a témáról:

Tudjon meg többet a felelős MI-ről az alábbi [tanulási útvonalon](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![A Microsoft felelős MI-vel kapcsolatos megközelítése](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Kattintson a fenti képre a videó megtekintéséhez: A Microsoft felelős MI-vel kapcsolatos megközelítése

## Méltányosság

Az MI-rendszereknek mindenkivel méltányosan kell bánniuk, és kerülniük kell, hogy hasonló embercsoportokra eltérő hatást gyakoroljanak. Például amikor az MI-rendszerek útmutatást adnak az orvosi kezeléssel, a hitelkérelmekkel vagy a foglalkoztatással kapcsolatban, azonos ajánlásokat kell tenniük mindenkinek, akinek hasonló tünetei, pénzügyi körülményei vagy szakmai képesítései vannak. Mindannyian örökölt előítéleteket hordozunk magunkban, amelyek hatással vannak döntéseinkre és cselekedeteinkre. Ezek az előítéletek megjelenhetnek azokban az adatokban, amelyeket az MI-rendszerek betanítására használunk. Az ilyen torzítás néha akaratlanul is bekövetkezhet. Gyakran nehéz tudatosan felismerni, mikor viszünk elfogultságot az adatokba. 

**“A méltánytalanság”** negatív hatásokat vagy „károkat” jelent egy embercsoport számára, például faji, nemi, életkori vagy fogyatékossági jellemzők alapján meghatározott csoportok esetében. A méltányossággal kapcsolatos fő károk a következőképpen osztályozhatók: 

- **Erőforrás-elosztás**, például az egyik nemet vagy etnikai csoportot előnyben részesítik a másikkal szemben.
- **Szolgáltatásminőség**. Ha egyetlen konkrét helyzetre jellemző adatokkal tanítja be a modellt, miközben a valóság sokkal összetettebb, a szolgáltatás gyengén fog teljesíteni. Például egy kéziszappan-adagoló nem érzékelte a sötét bőrű embereket. [Hivatkozás](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Lealacsonyítás**. Valaminek vagy valakinek a méltánytalan bírálata és megbélyegzése. Például egy kép címkézésére szolgáló technológia hírhedtté vált amiatt, hogy tévesen gorilláknak címkézte a sötét bőrű emberekről készült képeket.
- **Alul- vagy felülreprezentáltság**. Arról van szó, hogy egy adott csoportot nem látunk egy bizonyos szakmában, és minden olyan szolgáltatás vagy funkció, amely ezt a helyzetet tartja fenn, hozzájárul a károkozáshoz.
- **Sztereotipizálás**. Egy adott csoport előre meghatározott tulajdonságokkal való összekapcsolása. Például az angol és török nyelv közötti fordítórendszer pontatlan lehet a nemi sztereotípiákhoz kapcsolódó szavak miatt.

![törökre fordítás](../../../../translated_images/hu/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> törökre fordítás

![visszafordítás angolra](../../../../translated_images/hu/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> visszafordítás angolra

Az MI-rendszerek tervezésekor és tesztelésekor gondoskodnunk kell arról, hogy méltányosak legyenek, és ne legyenek úgy programozva, hogy elfogult vagy diszkriminatív döntéseket hozzanak, amelyeket az embereknek is tilos meghozniuk. A méltányosság biztosítása az MI-ben és a gépi tanulásban továbbra is összetett társadalmi-technikai kihívás. 

### Megbízhatóság és biztonság

A bizalom kiépítéséhez az MI-rendszereknek megbízhatónak, biztonságosnak és következetesnek kell lenniük normál és váratlan körülmények között is. Fontos tudni, hogyan viselkednek az MI-rendszerek különféle helyzetekben, különösen a szélsőséges esetekben. MI-megoldások készítésekor kiemelt figyelmet kell fordítani arra, hogyan kezeljék az általuk tapasztalható körülmények széles skáláját. Egy önvezető autónak például elsődleges szempontként kell kezelnie az emberek biztonságát. Ezért az autót vezérlő MI-nek számításba kell vennie minden lehetséges helyzetet, amellyel az autó szembesülhet, például az éjszakát, a zivatarokat vagy hóviharokat, az úttestre szaladó gyerekeket, a háziállatokat, az útépítéseket és így tovább. Az, hogy egy MI-rendszer mennyire képes megbízhatóan és biztonságosan kezelni a körülmények széles skáláját, tükrözi, mennyire számoltak előre az adattudósok vagy MI-fejlesztők a rendszer tervezésekor és tesztelésekor.  

> [🎥 Kattintson ide a videó megtekintéséhez: Megbízhatóság és biztonság az MI-ben](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Befogadás

Az MI-rendszereket úgy kell megtervezni, hogy mindenkit bevonjanak és képessé tegyenek. Az MI-rendszerek tervezése és megvalósítása során az adattudósok és az MI-fejlesztők azonosítják és elhárítják azokat a lehetséges akadályokat, amelyek akaratlanul kizárhatnak embereket. A világon például 1 milliárd fogyatékossággal élő ember van. Az MI fejlődésével a mindennapi életükben könnyebben férhetnek hozzá az információk és lehetőségek széles köréhez. Az akadályok elhárítása lehetőséget teremt olyan MI-termékek innovációjára és fejlesztésére, amelyek mindenki számára jobb élményt nyújtanak. 

> [🎥 Kattintson ide a videó megtekintéséhez: Befogadás az MI-ben](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Biztonság és adatvédelem 

Az MI-rendszereknek biztonságosnak kell lenniük, és tiszteletben kell tartaniuk az emberek magánéletét. Az emberek kevésbé bíznak azokban a rendszerekben, amelyek veszélyeztetik a magánéletüket, az adataikat vagy az életüket. A gépi tanulási modellek betanításakor az adatokra támaszkodunk a lehető legjobb eredmények eléréséhez. Ennek során figyelembe kell venni az adatok eredetét és sértetlenségét. Például a felhasználó küldte be az adatokat, vagy azok nyilvánosan elérhetők voltak? Továbbá az adatok kezelésekor elengedhetetlen olyan MI-rendszerek fejlesztése, amelyek védik a bizalmas információkat és ellenállnak a támadásoknak. Ahogy az MI egyre elterjedtebbé válik, az adatvédelem, valamint a fontos személyes és üzleti információk biztonságának megőrzése egyre kritikusabbá és összetettebbé válik. Az MI esetében különösen nagy figyelmet kell fordítani az adatvédelmi és adatbiztonsági kérdésekre, mivel az adatokhoz való hozzáférés elengedhetetlen ahhoz, hogy az MI-rendszerek pontos és megalapozott előrejelzéseket, illetve döntéseket hozzanak az emberekről. 

> [🎥 Kattintson ide a videó megtekintéséhez: Biztonság az MI-ben](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Iparágként jelentős előrelépést értünk el az adatvédelem és a biztonság terén, nagyrészt az olyan szabályozásoknak köszönhetően, mint a GDPR (Általános adatvédelmi rendelet). 
- Az MI-rendszerek esetében azonban el kell ismernünk a feszültséget a személyre szabottabb és hatékonyabb rendszerekhez szükséges több személyes adat, valamint a magánélet védelme között. 
- Ahogy az internetre kapcsolódó számítógépek megjelenésekor, most is jelentősen megnőtt az MI-hez kapcsolódó biztonsági problémák száma. 
- Ugyanakkor azt is láttuk, hogy az MI-t a biztonság javítására használják. Például manapság a legtöbb modern víruskereső az MI heurisztikájára támaszkodik. 
- Gondoskodnunk kell arról, hogy adattudományi folyamataink összhangban legyenek a legújabb adatvédelmi és biztonsági gyakorlatokkal. 


### Átláthatóság
Az MI-rendszereknek érthetőnek kell lenniük. Az átláthatóság egyik kulcsfontosságú eleme az MI-rendszerek és összetevőik viselkedésének magyarázata. Az MI-rendszerek jobb megértéséhez az érintetteknek tudniuk kell, hogyan és miért működnek, hogy azonosíthassák a lehetséges teljesítményproblémákat, biztonsági és adatvédelmi aggályokat, torzításokat, kirekesztő gyakorlatokat vagy nem szándékolt eredményeket. Azt is fontosnak tartjuk, hogy az MI-rendszerek használói őszintén és nyíltan tájékoztassanak arról, mikor, miért és hogyan döntenek a rendszerek bevezetése mellett, valamint az általuk használt rendszerek korlátairól. Ha például egy bank MI-rendszerrel támogatja a fogyasztói hitelezéssel kapcsolatos döntéseit, fontos megvizsgálni az eredményeket, és megérteni, mely adatok befolyásolják a rendszer ajánlásait. A kormányok egyre több ágazatban kezdik szabályozni az MI-t, ezért az adattudósoknak és a szervezeteknek el kell magyarázniuk, hogy egy MI-rendszer megfelel-e a szabályozási követelményeknek, különösen, ha nem kívánt eredmény születik. 

> [🎥 Kattintson ide a videó megtekintéséhez: Átláthatóság az MI-ben](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Mivel az MI-rendszerek rendkívül összetettek, nehéz megérteni a működésüket és értelmezni az eredményeiket. 
- Ez a megértésbeli hiányosság hatással van arra, hogyan kezelik, működtetik és dokumentálják ezeket a rendszereket. 
- Ami még fontosabb, ez a megértésbeli hiányosság az e rendszerek eredményei alapján meghozott döntéseket is befolyásolja. 

### Elszámoltathatóság 
 
Az MI-rendszerek tervezőinek és üzembe helyezőinek felelősséget kell vállalniuk rendszereik működéséért. Az elszámoltathatóság iránti igény különösen fontos az olyan érzékeny technológiák esetében, mint az arcfelismerés. Az utóbbi időben egyre nagyobb az igény az arcfelismerő technológiára, különösen a rendvédelmi szervezetek részéről, amelyek úgy látják, hogy a technológia olyan célokra is használható, mint az eltűnt gyermekek felkutatása. Ezeket a technológiákat azonban a kormányok arra is felhasználhatják, hogy veszélyeztessék polgáraik alapvető szabadságjogait, például bizonyos személyek folyamatos megfigyelésének lehetővé tételével. Ezért az adattudósoknak és a szervezeteknek felelősséget kell vállalniuk azért, hogy MI-rendszereik milyen hatást gyakorolnak az egyénekre vagy a társadalomra.

[![Vezető MI-kutató figyelmeztet a tömeges megfigyelés veszélyére az arcfelismerés révén](../../../../translated_images/hu/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Kattintson a fenti képre a videó megtekintéséhez: Figyelmeztetések az arcfelismerés révén történő tömeges megfigyelésre 

Végső soron az egyik legnagyobb kérdés a mi generációnk számára, amely elsőként hozza el a MI-t a társadalomnak, az, hogyan biztosíthatjuk, hogy a számítógépek továbbra is elszámoltathatók legyenek az emberek felé, és hogy a számítógépeket tervező emberek mindenki más felé elszámoltathatók maradjanak.

## Hatásvizsgálat 

A gépi tanulási modell betanítása előtt fontos hatásvizsgálatot végezni, hogy megértsük az MI-rendszer célját, rendeltetésszerű használatát, alkalmazásának helyét, valamint azt, hogy kik lépnek majd kapcsolatba a rendszerrel. Ezek az információk segítenek a rendszer értékelését végző(knek) vagy tesztelőknek megállapítaniuk, hogy a lehetséges kockázatok és várható következmények azonosításakor milyen tényezőket kell figyelembe venniük.

A hatásvizsgálat során az alábbi területekre kell összpontosítani:

* **Az egyénekre gyakorolt kedvezőtlen hatás**.  A rendszer teljesítményét akadályozó korlátozások, követelmények, nem támogatott felhasználási módok vagy ismert korlátok figyelembevétele elengedhetetlen annak biztosításához, hogy a rendszert ne használják olyan módon, amely árthat az embereknek.
* **Adatkövetelmények**.  Ha megértjük, hogyan és hol használja a rendszer az adatokat, a felülvizsgálók feltárhatják azokat az adatkövetelményeket, amelyeket szem előtt kell tartaniuk (például a GDPR vagy a HIPAA adatvédelmi szabályozásait). Ezenkívül meg kell vizsgálni, hogy az adatok forrása vagy mennyisége megfelelő-e a betanításhoz.
* **A hatás összefoglalása**.  Gyűjtsük össze a rendszer használatából eredő lehetséges károk listáját. A gépi tanulás életciklusa során vizsgáljuk felül, hogy az azonosított problémákat enyhítették-e vagy kezelték-e.
* **Alkalmazható célok** mind a hat alapelv esetében. Értékeljük, hogy teljesülnek-e az egyes alapelvek céljai, és vannak-e hiányosságok.


## Hibakeresés felelős MI-vel  

A szoftveralkalmazások hibakereséséhez hasonlóan az MI-rendszerek hibakeresése is szükséges folyamat, amely során azonosítjuk és megoldjuk a rendszer problémáit. Számos tényező okozhatja, hogy egy modell nem az elvárásoknak vagy nem felelősen működik. A hagyományos modell-teljesítménymutatók többsége a modell teljesítményének mennyiségi összesítése, ami nem elegendő annak elemzéséhez, hogy a modell miként sérti meg a felelős MI alapelveit. Ráadásul a gépi tanulási modell egy fekete doboz, ezért nehéz megérteni, mi áll az eredményei mögött, vagy magyarázatot adni, amikor hibázik. A tanfolyam későbbi részében megtanuljuk, hogyan segíthet a felelős MI irányítópult az MI-rendszerek hibakeresésében. Az irányítópult átfogó eszközt biztosít az adattudósok és az MI-fejlesztők számára a következő feladatok elvégzéséhez:

* **Hibaelemzés**.  A modell hibaeloszlásának azonosításához, amely hatással lehet a rendszer méltányosságára vagy megbízhatóságára.
* **Modelláttekintés**. A modell teljesítményében az adathalmazok csoportjai között tapasztalható eltérések feltárásához.
* **Adatelemzés**.  Az adatok eloszlásának megértéséhez, valamint az adatok esetleges torzításainak azonosításához, amelyek méltányossági, befogadási és megbízhatósági problémákhoz vezethetnek.
* **Modellértelmezhetőség**. Annak megértéséhez, mi befolyásolja a modell előrejelzéseit. Ez segít megmagyarázni a modell viselkedését, ami fontos az átláthatóság és az elszámoltathatóság szempontjából.


## 🚀 Kihívás 
 
Annak érdekében, hogy eleve megelőzzük a károk kialakulását, a következőkre van szükség: 

- a rendszereken dolgozó emberek hátterének és nézőpontjainak sokféleségére 
- olyan adathalmazokba való befektetésre, amelyek tükrözik társadalmunk sokszínűségét 
- jobb módszerek kidolgozására a gépi tanulás teljes életciklusa során, hogy felismerjük és kijavítsuk a felelőtlen MI-t, amikor az előfordul 

Gondoljon olyan valós élethelyzetekre, amelyekben nyilvánvalóvá válik egy modell megbízhatatlansága a modell létrehozása és használata során. Mit kellene még figyelembe vennünk? 

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Áttekintés és önálló tanulás 
 
Ebben a leckében megismerte a gépi tanulás méltányosságával és méltánytalanságával kapcsolatos fogalmak alapjait.  
 
Nézze meg ezt a workshopot, hogy mélyebben elmerüljön a témában: 

- A felelős MI nyomában: Az alapelvektől a gyakorlatig – Besmira Nushi, Mehrnoosh Sameki és Amit Sharma

[![Responsible AI Toolbox: nyílt forráskódú keretrendszer felelős AI létrehozásához](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Kattintson a fenti képre a videó megtekintéséhez: RAI Toolbox: nyílt forráskódú keretrendszer felelős AI létrehozásához – Besmira Nushi, Mehrnoosh Sameki és Amit Sharma előadásában

Továbbá olvassa el: 

- A Microsoft felelős AI-val foglalkozó erőforrásközpontja: [Felelős AI-val kapcsolatos erőforrások – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- A Microsoft FATE kutatócsoportja: [FATE: Méltányosság, elszámoltathatóság, átláthatóság és etika az AI-ban – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [A Responsible AI Toolbox GitHub-tárolója](https://github.com/microsoft/responsible-ai-toolbox)

Olvasson az Azure Machine Learning méltányosságot biztosító eszközeiről:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Feladat

[Ismerkedjen meg a RAI Toolboxszal](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->