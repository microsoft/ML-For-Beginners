# Gépi tanulási megoldások fejlesztése felelős MI-vel
 
![A felelős MI összefoglalása a gépi tanulásban, jegyzetrajz formájában](../../../../translated_images/hu/ml-fairness.ef296ebec6afc98a.webp)
> A jegyzetrajz készítője: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Bevezetés

Ebben a tananyagban elkezded felfedezni, hogyan hat a gépi tanulás a mindennapi életünkre, és hogyan képes erre. A rendszerek és modellek már most is részt vesznek a mindennapi döntéshozatalban, például az egészségügyi diagnózisok felállításában, a hitelkérelmek elbírálásában vagy a csalások felderítésében. Ezért fontos, hogy ezek a modellek jól működjenek, és megbízható eredményeket adjanak. Ahogy bármely szoftveralkalmazás esetében, az MI-rendszerek sem mindig felelnek meg az elvárásoknak, és nem kívánt eredményt is adhatnak. Ezért elengedhetetlen, hogy megértsük és meg tudjuk magyarázni az MI-modellek működését. 

Gondold végig, mi történhet, ha a modellek létrehozásához felhasznált adatokból hiányoznak bizonyos demográfiai csoportok, például faji, nemi, politikai nézetek, vallási csoportok, vagy ha ezek aránytalanul nagy számban szerepelnek bennük. Mi történik, ha a modell kimenetét úgy értelmezik, hogy az egyes demográfiai csoportokat előnyben részesítsen? Milyen következményei vannak ennek az alkalmazásra nézve? Mi történik továbbá, ha a modell kedvezőtlen eredményt ad, és árt az embereknek? Ki felelős az MI-rendszerek működéséért? Ezek közül néhány kérdést vizsgálunk meg ebben a tananyagban. 

Ebben a leckében a következőkről lesz szó: 

- Ismerd fel a méltányosság és a méltánytalanságból eredő károk fontosságát a gépi tanulásban.
- Ismerd meg a kiugró értékek és szokatlan helyzetek vizsgálatának gyakorlatát a megbízhatóság és a biztonság érdekében.
- Értsd meg, miért kell mindenkit felhatalmazni a befogadó rendszerek tervezésével.
- Ismerd meg, mennyire fontos az adatok és az emberek magánéletének, valamint biztonságának védelme.
- Lásd be, milyen fontos az átlátható, úgynevezett üvegdoboz-megközelítés az MI-modellek működésének magyarázatához.
- Tartsd szem előtt, hogy az elszámoltathatóság elengedhetetlen az MI-rendszerek iránti bizalom kiépítéséhez.

## Előfeltétel

Előfeltételként kérjük, végezd el a „Felelős MI alapelvei” tanulási útvonalat, és nézd meg az alábbi videót a témáról:

A felelős MI-ről bővebben az alábbi [tanulási útvonalon](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![A Microsoft megközelítése a felelős MI-hez](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Kattints a fenti képre a videó megtekintéséhez: A Microsoft megközelítése a felelős MI-hez

## Méltányosság

Az MI-rendszereknek mindenkivel méltányosan kell bánniuk, és kerülniük kell, hogy hasonló embercsoportokra eltérő módon hassanak. Például amikor az MI-rendszerek orvosi kezelésre, hitelkérelmekre vagy foglalkoztatásra vonatkozó útmutatást adnak, ugyanazokat az ajánlásokat kell tenniük mindenkinek, akinek hasonló tünetei, pénzügyi körülményei vagy szakmai képesítései vannak. Mindannyian hordozunk magunkban örökölt előítéleteket, amelyek hatással vannak a döntéseinkre és a cselekedeteinkre. Ezek az előítéletek megjelenhetnek az MI-rendszerek betanításához használt adatokban. Ilyen torzítások olykor akaratlanul is bekerülhetnek az adatokba. Gyakran nehéz tudatosan észrevenni, mikor viszünk torzítást az adatokba. 

**“A méltánytalanság”** egy embercsoportot érő negatív hatásokat vagy „károkat” jelent, például a faj, a nem, az életkor vagy a fogyatékossági státusz alapján meghatározott csoportok esetében. A méltányossággal kapcsolatos főbb károk a következőképpen osztályozhatók: 

- **Erőforrás-elosztás**, például ha az egyik nemet vagy etnikai csoportot előnyben részesítik a másikkal szemben.
- **A szolgáltatás minősége**. Ha egyetlen konkrét helyzet adataival tanítjuk be a modellt, miközben a valóság sokkal összetettebb, a szolgáltatás gyengén fog teljesíteni. Például egy szappanadagoló nem érzékelte a sötét bőrű embereket. [Hivatkozás](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Lealacsonyítás**. Valaminek vagy valakinek a méltánytalan bírálata és megbélyegzése. Például egy képcímkéző technológia hírhedt módon gorillaként címkézte fel a sötét bőrű emberekről készült képeket.
- **Alul- vagy túlreprezentáltság**. Arról van szó, hogy egy bizonyos csoportot nem látnak egy adott szakmában, és minden olyan szolgáltatás vagy funkció, amely ezt a helyzetet tovább erősíti, hozzájárul a károkozáshoz.
- **Sztereotipizálás**. Egy adott csoport előre meghatározott tulajdonságokkal való társítása. Például egy angol és török közötti fordítórendszer pontatlan lehet a nemi sztereotípiákhoz kapcsolódó szavak miatt.

![törökre fordítás](../../../../translated_images/hu/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> törökre fordítás

![visszafordítás angolra](../../../../translated_images/hu/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> visszafordítás angolra

Az MI-rendszerek tervezése és tesztelése során gondoskodnunk kell arról, hogy az MI méltányos legyen, és ne programozzuk elfogult vagy diszkriminatív döntések meghozatalára, amelyek meghozatala az emberek számára is tilos. A méltányosság biztosítása az MI-ben és a gépi tanulásban továbbra is összetett társadalmi és technikai kihívás. 

### Megbízhatóság és biztonság

A bizalom kiépítéséhez az MI-rendszereknek normál és váratlan körülmények között is megbízhatóan, biztonságosan és következetesen kell működniük. Fontos tudni, hogyan viselkednek az MI-rendszerek különféle helyzetekben, különösen a kiugró esetekben. MI-megoldások építésekor kiemelt figyelmet kell fordítani arra, hogyan kezeljék az általuk tapasztalható körülmények széles skáláját. Például az önvezető autónak elsődleges szempontként kell kezelnie az emberek biztonságát. Ezért az autót vezérlő MI-nek számításba kell vennie minden lehetséges helyzetet, amellyel az autó találkozhat, például az éjszakát, a zivatarokat vagy hóviharokat, az úttesten átfutó gyerekeket és háziállatokat, az útépítéseket és így tovább. Az, hogy egy MI-rendszer mennyire képes megbízhatóan és biztonságosan kezelni a körülmények széles skáláját, jól mutatja, mennyire vették számításba az adattudósok vagy az MI-fejlesztők a lehetséges helyzeteket a rendszer tervezése vagy tesztelése során.  

> [🎥 Kattints ide a videó megtekintéséhez: Megbízhatóság és biztonság az MI-ben](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Befogadás

Az MI-rendszereket úgy kell megtervezni, hogy mindenkit bevonjanak és képessé tegyenek. Az MI-rendszerek tervezésekor és megvalósításakor az adattudósok és MI-fejlesztők azonosítják és elhárítják a rendszer esetleges akadályait, amelyek akaratlanul is kizárhatnak embereket. Például világszerte egymilliárd fogyatékossággal élő ember van. Az MI fejlődésével a mindennapi életükben könnyebben férhetnek hozzá az információk és lehetőségek széles köréhez. Az akadályok elhárítása lehetőséget teremt az innovációra és olyan MI-termékek fejlesztésére, amelyek mindenki számára jobb élményt nyújtanak. 

> [🎥 Kattints ide a videó megtekintéséhez: Befogadás az MI-ben](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Biztonság és adatvédelem 

Az MI-rendszereknek biztonságosnak kell lenniük, és tiszteletben kell tartaniuk az emberek magánéletét. Az emberek kevésbé bíznak azokban a rendszerekben, amelyek veszélyeztetik a magánéletüket, az információikat vagy az életüket. A gépi tanulási modellek betanításakor az adatokra támaszkodunk a lehető legjobb eredmények eléréséhez. Ennek során figyelembe kell venni az adatok eredetét és sértetlenségét. Például a felhasználó adta meg az adatokat, vagy nyilvánosan hozzáférhetők? Az adatokkal való munka során pedig elengedhetetlen olyan MI-rendszerek fejlesztése, amelyek megvédik a bizalmas információkat és ellenállnak a támadásoknak. Ahogy az MI egyre elterjedtebbé válik, úgy lesz egyre fontosabb és összetettebb a magánélet védelme, valamint a személyes és üzleti információk biztonságának megőrzése. Az adatvédelemmel és az adatbiztonsággal kapcsolatos kérdések különösen nagy figyelmet igényelnek az MI esetében, mivel az adatokhoz való hozzáférés elengedhetetlen ahhoz, hogy az MI-rendszerek pontos és megalapozott előrejelzéseket, valamint döntéseket hozzanak az emberekről. 

> [🎥 Kattints ide a videó megtekintéséhez: Biztonság az MI-ben](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Iparági szinten jelentős előrelépést értünk el az adatvédelem és a biztonság terén, nagyrészt az olyan szabályozásoknak köszönhetően, mint a GDPR (Általános adatvédelmi rendelet). 
- Az MI-rendszerek esetében azonban el kell ismernünk a feszültséget aközött, hogy több személyes adatra van szükség a rendszerek személyre szabottabbá és hatékonyabbá tételéhez, illetve a magánélet védelme között. 
- Ahogy az internethez kapcsolódó számítógépek megjelenésekor, most is meredeken nő az MI-vel kapcsolatos biztonsági problémák száma. 
- Ugyanakkor azt is látjuk, hogy az MI-t a biztonság javítására használják. Például napjaink legtöbb modern víruskeresője MI-alapú heurisztikát alkalmaz. 
- Gondoskodnunk kell arról, hogy az adattudományi folyamataink összhangban legyenek a legújabb adatvédelmi és biztonsági gyakorlatokkal. 


### Átláthatóság
Az MI-rendszereknek érthetőnek kell lenniük. Az átláthatóság alapvető része az MI-rendszerek és összetevőik működésének magyarázata. Az MI-rendszerek jobb megértéséhez szükség van arra, hogy az érintettek megértsék, hogyan és miért működnek, így felismerhetik a lehetséges teljesítményproblémákat, biztonsági és adatvédelmi aggályokat, torzításokat, kirekesztő gyakorlatokat vagy nem szándékos következményeket. Azt is fontosnak tartjuk, hogy az MI-rendszereket használók őszintén és nyíltan tájékoztassanak arról, mikor, miért és hogyan döntenek a bevezetésük mellett, valamint az általuk használt rendszerek korlátairól. Ha például egy bank MI-rendszert használ a fogyasztói hitelkérelmek elbírálásának támogatására, fontos megvizsgálni az eredményeket, és megérteni, mely adatok befolyásolják a rendszer ajánlásait. A kormányok elkezdik szabályozni az MI-t az egyes iparágakban, ezért az adattudósoknak és a szervezeteknek meg kell magyarázniuk, hogy egy MI-rendszer megfelel-e a szabályozási követelményeknek, különösen akkor, ha nem kívánt eredmény születik. 

> [🎥 Kattints ide a videó megtekintéséhez: Átláthatóság az MI-ben](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Mivel az MI-rendszerek nagyon összetettek, nehéz megérteni, hogyan működnek, és értelmezni az eredményeiket. 
- A megértés hiánya hatással van arra, hogyan kezelik, működtetik és dokumentálják ezeket a rendszereket. 
- A megértés hiánya még fontosabb módon befolyásolja az e rendszerek által előállított eredmények felhasználásával meghozott döntéseket. 

### Elszámoltathatóság 
 
Az MI-rendszereket tervező és bevezető embereknek felelősséget kell vállalniuk a rendszereik működéséért. Az elszámoltathatóság különösen fontos az érzékeny felhasználási területeken alkalmazott technológiáknál, például az arcfelismerés esetében. Az utóbbi időben egyre nagyobb igény mutatkozik az arcfelismerő technológiára, különösen a rendvédelmi szervek részéről, amelyek olyan felhasználási módokban látják a technológia lehetőségeit, mint az eltűnt gyermekek felkutatása. Ezeket a technológiákat azonban a kormányok arra is használhatják, hogy veszélyeztessék polgáraik alapvető szabadságjogait, például bizonyos személyek folyamatos megfigyelésének lehetővé tételével. Ezért az adattudósoknak és a szervezeteknek felelősséget kell vállalniuk azért, hogy MI-rendszereik milyen hatással vannak az egyénekre és a társadalomra.

[![Vezető MI-kutató figyelmeztet az arcfelismerésen keresztüli tömeges megfigyelés veszélyére](../../../../translated_images/hu/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Kattints a fenti képre a videó megtekintéséhez: Figyelmeztetések az arcfelismerésen keresztüli tömeges megfigyelésre 

Végső soron nemzedékünk egyik legnagyobb kérdése – hiszen ez az első nemzedék, amely az MI-t bevezeti a társadalomba –, hogy miként biztosíthatjuk a számítógépek elszámoltathatóságát az emberek felé, és azt, hogy a számítógépeket tervező emberek mindenki felé elszámoltathatók legyenek.

## Hatásvizsgálat 

A gépi tanulási modell betanítása előtt fontos hatásvizsgálatot végezni, hogy megértsük az MI-rendszer célját, tervezett felhasználását, bevezetésének helyét, valamint azt, hogy kik lépnek majd kapcsolatba a rendszerrel. Ezek az információk hasznosak az értékelő(k) vagy a tesztelők számára, akik így tudni fogják, milyen tényezőket vegyenek figyelembe a lehetséges kockázatok és várható következmények azonosításakor.

A hatásvizsgálat során a következő területekre kell összpontosítani:

* **Az egyénekre gyakorolt kedvezőtlen hatás**.  Elengedhetetlen tisztában lenni a korlátozásokkal és követelményekkel, a nem támogatott felhasználási módokkal, valamint minden ismert korláttal, amely akadályozhatja a rendszer teljesítményét, hogy a rendszert ne használják olyan módon, amely kárt okozhat az egyéneknek.
* **Adatigény**.  Ha megértjük, hogyan és hol használja majd a rendszer az adatokat, az értékelők feltárhatják a figyelembe veendő adatigényeket, (például a GDPR vagy a HIPAA adatvédelmi szabályozásait). Emellett azt is vizsgálják meg, hogy az adatok forrása vagy mennyisége megfelelő-e a betanításhoz.
* **A hatások összefoglalása**.  Állíts össze listát a rendszer használatából eredő lehetséges károkról. A gépi tanulás teljes életciklusa során ellenőrizd, hogy az azonosított problémákat enyhítették vagy kezelték-e.
* **Alkalmazható célok** a hat alapelv mindegyikére vonatkozóan. Mérd fel, hogy az egyes alapelvek céljai teljesülnek-e, és vannak-e hiányosságok.


## Hibakeresés felelős MI-vel  

A szoftveralkalmazások hibakereséséhez hasonlóan az MI-rendszerek hibakeresése is szükséges folyamat a rendszer problémáinak azonosítására és megoldására. Számos tényező vezethet ahhoz, hogy egy modell nem az elvárásoknak vagy a felelős működés elveinek megfelelően teljesít. A legtöbb hagyományos modellteljesítmény-mérőszám a modell teljesítményének számszerű összesítése, ami nem elegendő annak elemzésére, hogy egy modell miként sérti meg a felelős MI alapelveit. Ráadásul a gépi tanulási modell feketedoboz, ezért nehéz megérteni, mi okozza az eredményt, vagy magyarázatot adni arra, amikor hibázik. A tanfolyam későbbi részében megtanuljuk, hogyan használhatjuk a Felelős MI irányítópultot az MI-rendszerek hibakereséséhez. Az irányítópult átfogó eszközt biztosít az adattudósok és MI-fejlesztők számára a következők elvégzéséhez:

* **Hibaelemzés**.  A modell hibáinak eloszlásának azonosítása, amelyek hatással lehetnek a rendszer méltányosságára vagy megbízhatóságára.
* **Modelláttekintés**. Annak feltárása, hogy az adatok csoportjai között hol vannak különbségek a modell teljesítményében.
* **Adatelemzés**.  Az adatok eloszlásának megértése, valamint az adatokban található lehetséges torzítások azonosítása, amelyek méltányossági, befogadási és megbízhatósági problémákhoz vezethetnek.
* **A modell értelmezhetősége**. Annak megértése, mi befolyásolja a modell előrejelzéseit. Ez segít megmagyarázni a modell működését, ami fontos az átláthatóság és az elszámoltathatóság szempontjából.


## 🚀 Kihívás 
 
Annak érdekében, hogy eleve megelőzzük a károk kialakulását, a következőket kell tennünk: 

- a rendszereken dolgozó emberek sokféle háttérrel és nézőponttal rendelkezzenek 
- olyan adatkészletekbe fektessünk, amelyek tükrözik társadalmunk sokszínűségét 
- a gépi tanulás teljes életciklusa során jobb módszereket dolgozzunk ki a felelőtlen MI észlelésére és kijavítására, amikor az előfordul 

Gondolj valós élethelyzetekre, ahol egy modell megbízhatatlansága nyilvánvalóvá válik a modell fejlesztése és használata során. Mit kell még figyelembe vennünk? 

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Áttekintés és önálló tanulás 
 
Ebben a leckében megismerted a gépi tanulásban alkalmazott méltányosság és méltánytalanság alapfogalmait.  
 
Nézd meg ezt a műhelyfelvételt, hogy elmélyítsd ismereteidet a témában: 

- A felelős MI nyomában: az alapelvek átültetése a gyakorlatba – Besmira Nushi, Mehrnoosh Sameki és Amit Sharma

[![Responsible AI Toolbox: nyílt forráskódú keretrendszer a felelős mesterséges intelligencia fejlesztéséhez](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Kattintson a fenti képre a videó megtekintéséhez: Responsible AI Toolbox: nyílt forráskódú keretrendszer a felelős mesterséges intelligencia fejlesztéséhez – Besmira Nushi, Mehrnoosh Sameki és Amit Sharma előadásában

Továbbá olvassa el: 

- A Microsoft felelős MI-vel foglalkozó erőforrásközpontja: [Felelős MI-erőforrások – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- A Microsoft FATE kutatócsoportja: [FATE: méltányosság, elszámoltathatóság, átláthatóság és etika a mesterséges intelligenciában – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [A Responsible AI Toolbox GitHub-adattára](https://github.com/microsoft/responsible-ai-toolbox)

Olvasson az Azure Machine Learning méltányosságot biztosító eszközeiről:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Feladat

[Fedezze fel a RAI Toolboxot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->