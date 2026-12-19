# Utóirat: Modellek hibakeresése gépi tanulásban a Responsible AI irányítópult összetevőivel
 

## [Előadás előtti kvíz](https://ff-quizzes.netlify.app/en/ml/)
 
## Bevezetés

A gépi tanulás hatással van mindennapi életünkre. A mesterséges intelligencia egyre több olyan fontos rendszerben jelenik meg, amely egyénekként és társadalomként egyaránt érint minket, az egészségügytől és a pénzügyektől kezdve az oktatáson át a foglalkoztatásig. Például a rendszerek és modellek részt vesznek a mindennapi döntéshozatalban, például az egészségügyi diagnózisok felállításában vagy a csalások felderítésében. Ennek következtében a mesterséges intelligencia fejlődése és gyorsuló elterjedése a társadalmi elvárások változásával és az ezekre válaszul megjelenő, egyre szigorúbb szabályozással jár együtt. Folyamatosan látjuk, hogy a mesterségesintelligencia-rendszerek nem felelnek meg az elvárásoknak; új kihívásokat tárnak fel; a kormányok pedig elkezdik szabályozni a mesterségesintelligencia-megoldásokat. Ezért fontos elemezni ezeket a modelleket, hogy mindenki számára méltányos, megbízható, befogadó, átlátható és elszámoltatható eredményeket biztosítsanak.

Ebben a tananyagban olyan gyakorlati eszközöket tekintünk át, amelyekkel felmérhető, hogy egy modell esetében fennállnak-e felelős AI-val kapcsolatos problémák. A hagyományos gépitanulás-hibakeresési technikák általában mennyiségi számításokra épülnek, például az összesített pontosságra vagy az átlagos hibaveszteségre. Gondoljunk bele, mi történhet, ha a modellek létrehozásához használt adatokból hiányoznak bizonyos demográfiai csoportok – például faji, nemi, politikai nézeti vagy vallási csoportok –, vagy ha ezek a csoportok aránytalanul nagy számban szerepelnek bennük. Mi történik akkor, ha a modell kimenetét úgy értelmezik, hogy az valamelyik demográfiai csoportnak kedvezzen? Ez az érzékeny jellemzőcsoportok túl- vagy alulreprezentáltságához vezethet, ami méltányossági, befogadási vagy megbízhatósági problémákat okozhat. További tényező, hogy a gépi tanulási modelleket fekete doboznak tekintik, ezért nehéz megérteni és megmagyarázni, mi áll a modell előrejelzése mögött. Mindezek olyan kihívások, amelyekkel az adattudósok és a mesterségesintelligencia-fejlesztők szembesülnek, ha nem állnak rendelkezésükre megfelelő eszközök a modell méltányosságának vagy megbízhatóságának hibakereséséhez és értékeléséhez.

Ebben a leckében megtanulhatja, hogyan végezhet hibakeresést a modelleken az alábbiak segítségével:

-	**Hibaelemzés**: azonosíthatja, hogy az adateloszlás mely részein magas a modell hibaaránya.
-	**Modelláttekintés**: összehasonlító elemzést végezhet különböző adatkohorszok között, hogy feltárja a modell teljesítménymutatóiban mutatkozó eltéréseket.
-	**Adatelemzés**: megvizsgálhatja, hol lehetnek az adatok túl- vagy alulreprezentáltak, ami miatt a modell az egyik demográfiai csoportnak kedvezhet a másikkal szemben.
-	**Jellemzők fontossága**: megértheti, mely jellemzők befolyásolják a modell előrejelzéseit globális vagy lokális szinten.

## Előfeltétel

Előfeltételként kérjük, tekintse át a következőt: [Responsible AI-eszközök fejlesztőknek](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF a Responsible AI-eszközökről](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Hibaelemzés

A pontosság mérésére használt hagyományos modell-teljesítménymutatók többnyire a helyes és helytelen előrejelzések összehasonlításán alapuló számítások. Például jó teljesítménynek tekinthető, ha egy modell pontossága 89%, a hibavesztesége pedig 0,001. A hibák gyakran nem egyenletesen oszlanak el az alapul szolgáló adatkészletben. Előfordulhat, hogy a modell pontossága 89%, mégis kiderül, hogy az adatok bizonyos területein a modell az esetek 42%-ában hibázik. Az ilyen hibamintázatok következményei bizonyos adatcsoportok esetében méltányossági vagy megbízhatósági problémákhoz vezethetnek. Fontos megérteni, hogy a modell mely területeken teljesít jól, és melyeken nem. Azok az adatterületek, ahol a modell sok hibát vét, fontos demográfiai csoportokat is képviselhetnek.  

![Modellhibák elemzése és hibakeresése](../../../../translated_images/hu/ea-error-distribution.117452e1177c1dd8.webp)

A RAI irányítópult Hibaelemzés összetevője faábrán szemlélteti, hogyan oszlanak el a modell hibái a különböző kohorszok között. Ez segít azonosítani azokat a jellemzőket vagy területeket az adatkészletben, ahol magas a hibaarány. Ha látja, honnan ered a legtöbb modellhiba, elkezdheti vizsgálni annak kiváltó okát. Elemzéshez adatkohorszokat is létrehozhat. Ezek az adatkohorszok segítik a hibakeresést annak feltárásában, hogy a modell miért teljesít jól az egyik kohorszban, miközben egy másikban hibázik.   

![Hibaelemzés](../../../../translated_images/hu/ea-error-cohort.6886209ea5d438c4.webp)

A fatérképen látható vizuális jelzések segítenek gyorsabban megtalálni a problémás területeket. Például minél sötétebb vörös egy faág csomópontja, annál magasabb a hibaarány.  

A hőtérkép egy másik vizualizációs lehetőség, amellyel a felhasználók egy vagy két jellemző segítségével vizsgálhatják a hibaarányt, és megtalálhatják, mi járul hozzá a modell hibáihoz a teljes adatkészletben vagy az egyes kohorszokban.

![Hibaelemzési hőtérkép](../../../../translated_images/hu/ea-heatmap.8d27185e28cee383.webp)

A hibaelemzést akkor használja, ha a következőkre van szüksége:

* Alaposan megérteni, hogyan oszlanak el a modellhibák az adatkészletben, valamint több bemeneti és jellemződimenzió mentén.
* Az összesített teljesítménymutatók lebontásával automatikusan feltárni a hibás kohorszokat, és ezek alapján célzott mérséklő intézkedéseket meghatározni.

## Modelláttekintés

A gépi tanulási modell teljesítményének értékeléséhez átfogó képet kell kapni a működéséről. Ehhez több mutatót is át kell tekinteni, például a hibaarányt, a pontosságot, a visszahívást, a precizitást vagy az MAE-t (átlagos abszolút hiba) a teljesítménymutatók közötti eltérések feltárásához. Előfordulhat, hogy az egyik teljesítménymutató kiválónak tűnik, egy másik azonban felfedi a pontatlanságokat. Emellett a teljes adatkészlet vagy a kohorszok mutatóinak összehasonlítása segít megérteni, hol teljesít jól a modell, és hol nem. Ez különösen fontos a modell érzékeny és nem érzékeny jellemzők szerinti teljesítményének vizsgálatakor (például a betegek faji hovatartozása, neme vagy életkora) hogy feltárjuk a modell esetleges méltánytalanságát. Például ha kiderül, hogy a modell érzékeny jellemzőkkel rendelkező kohorszban több hibát vét, az a modell esetleges méltánytalanságára utalhat.

A RAI irányítópult Modelláttekintés összetevője nemcsak a kohorszok adatainak teljesítménymutatóit segít elemezni, hanem lehetőséget ad arra is, hogy a felhasználók összehasonlítsák a modell működését a különböző kohorszokban.

![Adatkohorszok – modelláttekintés a RAI irányítópulton](../../../../translated_images/hu/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Az összetevő jellemzőalapú elemzési funkciója lehetővé teszi a felhasználóknak, hogy egy adott jellemzőn belül adatalcsoportokra szűkítsék a vizsgálatot, és részletes szinten azonosítsák az anomáliákat. Például az irányítópult beépített intelligenciája automatikusan kohorszokat hoz létre a felhasználó által kiválasztott jellemző alapján (például: *"time_in_hospital < 3"* vagy *"time_in_hospital >= 7"*). Ez lehetővé teszi, hogy a felhasználó egy nagyobb adathalmazból elkülönítsen egy adott jellemzőt, és megvizsgálja, hogy az jelentős hatással van-e a modell hibás eredményeire.

![Jellemzőkohorszok – modelláttekintés a RAI irányítópulton](../../../../translated_images/hu/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

A Modelláttekintés összetevő a különbségi mutatók két csoportját támogatja:

**A modell teljesítményében mutatkozó különbségek**: Ezek a mutatók a kiválasztott teljesítménymutató értékei közötti különbséget számítják ki (eltérést) az adatok alcsoportjai között. Íme néhány példa:

* A pontossági arány különbsége
* A hibaarány különbsége
* A precizitás különbsége
* A visszahívás különbsége
* Az átlagos abszolút hiba különbsége (MAE)

**A kiválasztási arány különbsége**: Ez a mutató a kiválasztási arány különbségét mutatja (kedvező előrejelzés) az alcsoportok között. Példa erre a hiteljóváhagyási arányok eltérése. A kiválasztási arány azt jelenti, hogy az egyes osztályok adatpontjainak mekkora hányadát sorolja a rendszer az 1-es osztályba (bináris osztályozás esetén) vagy az előrejelzett értékek eloszlása (regresszió esetén).

## Adatelemzés

> „Ha elég sokáig kínozzuk az adatokat, bármit bevallanak” – Ronald Coase

Ez a kijelentés szélsőségesnek hangzik, de igaz, hogy az adatok manipulálhatók bármilyen következtetés alátámasztására. Az ilyen manipuláció néha nem szándékosan történik. Emberként mindannyiunknak vannak előítéletei, és gyakran nehéz tudatosan felismerni, mikor viszünk elfogultságot az adatokba. A mesterséges intelligencia és a gépi tanulás méltányosságának biztosítása továbbra is összetett kihívás. 

Az adatok a hagyományos modell-teljesítménymutatók egyik nagy vakfoltját jelentik. Lehetnek magas pontossági értékei, de ezek nem mindig tükrözik az adatkészletben esetlegesen jelen lévő alapvető adathalmazbeli torzítást. Például ha egy vállalat alkalmazottairól készült adatkészletben a vezetői pozíciók 27%-át nők, 73%-át pedig férfiak töltik be, az ezen tanított álláshirdetési AI-modell főként férfiaknak célozhatja a felső vezetői állások hirdetéseit. Az adatok ilyen aránytalansága eltorzította a modell előrejelzését, és az egyik nemnek kedvezett. Ez méltányossági problémát jelez: a mesterségesintelligencia-modellben nemi torzítás van.  

A RAI irányítópult Adatelemzés összetevője segít azonosítani azokat a területeket, ahol az adatkészlet túl- vagy alulreprezentált. Segítségével a felhasználók diagnosztizálhatják az adatkiegyensúlyozatlanság vagy egy adott adatcsoport alulreprezentáltsága által előidézett hibák és méltányossági problémák kiváltó okát. Az összetevő lehetővé teszi az adatkészletek vizualizálását az előre jelzett és tényleges eredmények, a hibacsoportok és az egyes jellemzők alapján. Az alulreprezentált adatcsoportok felfedezése néha arra is rámutathat, hogy a modell nem tanul megfelelően, ami magyarázatot adhat a sok pontatlanságra. Az adatok torzítottsága nem csupán méltányossági probléma, hanem azt is jelzi, hogy a modell nem befogadó vagy nem megbízható.

![A RAI irányítópult Adatelemzés összetevője](../../../../translated_images/hu/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Adatelemzést akkor használjon, ha a következőkre van szüksége:

* Felfedezni az adatkészlet statisztikáit különböző szűrők kiválasztásával, amelyekkel az adatokat különböző dimenziók mentén bonthatja fel (más néven kohorszok).
* Megérteni, hogyan oszlik el az adatkészlet a különböző kohorszok és jellemzőcsoportok között.
* Meghatározni, hogy a méltányossággal, a hibaelemzéssel és az ok-okozati összefüggésekkel kapcsolatos megállapításai (amelyek az irányítópult más összetevőiből származnak) az adatkészlet eloszlásának következményei-e.
* Eldönteni, mely területeken érdemes több adatot gyűjteni a reprezentációs problémákból, címkezajból, jellemzőzajból, címketorzításból és hasonló tényezőkből eredő hibák mérséklésére.

## Modellértelmezhetőség

A gépi tanulási modellek gyakran fekete dobozként működnek. Nehéz megérteni, mely fontos adatjellemzők befolyásolják a modell előrejelzését. Fontos átláthatóvá tenni, hogy a modell miért hoz meg egy adott előrejelzést. Ha például egy AI-rendszer azt jelzi előre, hogy egy cukorbeteg páciensnél fennáll a kockázata annak, hogy 30 napon belül ismét kórházba kerül, a rendszernek alá kell tudnia támasztania az előrejelzését megalapozó adatokkal. Az alátámasztó adatmutatók átláthatóságot biztosítanak, és segítik az orvosokat vagy a kórházakat abban, hogy megalapozott döntéseket hozzanak. Emellett az, hogy meg tudjuk magyarázni, miért adott a modell előrejelzést egy adott páciensre, lehetővé teszi az egészségügyi szabályozások betartásának elszámoltatható ellenőrzését. Ha a gépi tanulási modelleket az emberek életére ható módon használjuk, elengedhetetlen megérteni és megmagyarázni, mi befolyásolja a modell működését. A modell magyarázhatósága és értelmezhetősége olyan kérdések megválaszolásában segít, mint például:

* Modellhibakeresés: Miért követte el ezt a hibát a modellem? Hogyan javíthatok a modellen?
* Ember és AI együttműködése: Hogyan érthetem meg és bízhatok meg a modell döntéseiben?
* Szabályozási megfelelőség: Megfelel a modellem a jogi követelményeknek?

A RAI irányítópult Jellemzők fontossága összetevője segít a hibakeresésben és annak átfogó megértésében, hogyan hoz előrejelzéseket a modell. Hasznos eszköz a gépi tanulással foglalkozó szakemberek és a döntéshozók számára is: megmutatja, és bizonyítékokkal támasztja alá, mely jellemzők befolyásolják a modell működését, ezzel támogatva a szabályozási megfelelést. A felhasználók ezután globális és lokális magyarázatokat is megvizsgálhatnak, hogy ellenőrizzék, mely jellemzők alakítják a modell előrejelzését. A globális magyarázatok felsorolják azokat a fő jellemzőket, amelyek a modell általános előrejelzésére hatottak. A lokális magyarázatok megmutatják, mely jellemzők vezettek a modell egy adott esetre vonatkozó előrejelzéséhez. A lokális magyarázatok értékelése egy konkrét eset hibakeresésében vagy auditálásában is hasznos, mivel segít megérteni és értelmezni, miért adott a modell helyes vagy helytelen előrejelzést. 

![A RAI irányítópult Jellemzők fontossága összetevője](../../../../translated_images/hu/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globális magyarázatok: Például mely jellemzők befolyásolják általában a cukorbetegek kórházi visszavételét előre jelző modell működését?
* Lokális magyarázatok: Például miért jelezte előre a rendszer egy korábban kórházban kezelt, 60 év feletti cukorbeteg páciensről, hogy 30 napon belül ismét kórházba kerül vagy sem?

A modell különböző kohorszok szerinti teljesítményét vizsgáló hibakeresési folyamat során a Jellemzők fontossága megmutatja, milyen mértékben hat egy jellemző az egyes kohorszokban. Segít feltárni az anomáliákat, amikor összehasonlítjuk, hogy a jellemző milyen mértékben befolyásolja a modell hibás előrejelzéseit. A Jellemzők fontossága összetevő megmutathatja, hogy egy jellemző mely értékei befolyásolták pozitívan vagy negatívan a modell eredményét. Ha például a modell hibás előrejelzést adott, az összetevő lehetővé teszi a részletes vizsgálatot, így meghatározhatja, mely jellemzők vagy jellemzőértékek vezettek az előrejelzéshez. Ez a részletesség nemcsak a hibakeresést segíti, hanem az auditálás során az átláthatóságot és az elszámoltathatóságot is biztosítja. Végül az összetevő a méltányossági problémák azonosításában is segíthet. Ha például egy érzékeny jellemző, például az etnikai hovatartozás vagy a nem, jelentősen befolyásolja a modell előrejelzését, az a modellben jelen lévő faji vagy nemi torzításra utalhat.

![Jellemzők fontossága](../../../../translated_images/hu/9-features-influence.3ead3d3f68a84029.webp)

Értelmezhetőséget akkor használjon, ha a következőkre van szüksége:

* Megállapítani, mennyire megbízhatók a mesterségesintelligencia-rendszer előrejelzései, annak megértésével, hogy mely jellemzők a legfontosabbak ezekhez az előrejelzésekhez.
* Úgy megközelíteni a modell hibakeresését, hogy először megérti a működését, és megállapítja, hogy a modell megbízható jellemzőket használ-e, vagy csupán téves korrelációkra támaszkodik.
* Feltárni a méltánytalanság lehetséges forrásait annak megértésével, hogy a modell érzékeny jellemzőkre vagy a velük szorosan összefüggő jellemzőkre alapozza-e az előrejelzéseit.
* Bizalmat kelteni a felhasználókban a modell döntései iránt olyan lokális magyarázatok készítésével, amelyek szemléltetik az eredményeket.
* Elvégezni egy mesterségesintelligencia-rendszer szabályozási auditját a modellek ellenőrzéséhez, valamint a modell döntései emberekre gyakorolt hatásának nyomon követéséhez.

## Összegzés

A RAI irányítópult összetevői gyakorlati eszközök, amelyek segítenek olyan gépi tanulási modelleket létrehozni, amelyek kevésbé ártalmasak és megbízhatóbbak a társadalom számára. Segítenek megelőzni az emberi jogokat fenyegető veszélyeket; azt, hogy bizonyos csoportokat hátrányosan megkülönböztessenek vagy kizárjanak az életlehetőségekből; valamint a fizikai vagy pszichológiai sérülések kockázatát. Emellett a lokális magyarázatok készítésével segítenek bizalmat építeni a modell döntései iránt, és szemléltetni azok eredményeit. A lehetséges károk közé tartozhatnak például:

- **Erőforrás-elosztás**, ha például az egyik nemet vagy etnikai csoportot előnyben részesítik a másikkal szemben.
- **A szolgáltatás minősége**. Ha az adatokat egy konkrét helyzetre tanítja be, miközben a valóság sokkal összetettebb, az gyenge teljesítményű szolgáltatáshoz vezet.
- **Sztereotipizálás**. Egy adott csoport előre meghatározott tulajdonságokkal való társítása.
- **Lealacsonyítás**. Valaminek vagy valakinek a méltánytalan bírálata és megbélyegzése.
- **Túl- vagy alulreprezentáltság**. Arról van szó, hogy egy bizonyos csoport nem jelenik meg egy adott szakmában, és minden olyan szolgáltatás vagy funkció, amely ezt tovább erősíti, hozzájárul a károkozáshoz.

### Azure RAI-irányítópult
 
[Azure RAI-irányítópult](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) a vezető tudományos intézmények és szervezetek, köztük a Microsoft által fejlesztett nyílt forráskódú eszközökre épül. Ezek az eszközök nélkülözhetetlenek az adattudósok és MI-fejlesztők számára a modellek viselkedésének jobb megértéséhez, valamint az MI-modellek nem kívánatos problémáinak feltárásához és enyhítéséhez.

- A különböző összetevők használatáról a RAI-irányítópult [dokumentációjából](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Nézd meg a RAI-irányítópult néhány [példajegyzetfüzetét](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) az Azure Machine Learningben felmerülő felelősebb MI-forgatókönyvek hibakereséséhez. 
  
---
## 🚀 Kihívás 
 
Annak érdekében, hogy eleve megelőzzük a statisztikai vagy adatokból eredő torzítások megjelenését, a következőket kell tennünk: 

- gondoskodnunk kell arról, hogy a rendszereken dolgozók sokféle háttérrel és nézőponttal rendelkezzenek 
- olyan adatkészletekbe kell befektetnünk, amelyek tükrözik társadalmunk sokszínűségét 
- jobb módszereket kell kidolgoznunk az elfogultság felismerésére és korrigálására, amikor az előfordul 

Gondolj olyan valós élethelyzetekre, amelyekben méltánytalanság figyelhető meg a modellek létrehozása és használata során. Mit kell még figyelembe vennünk? 

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/)
## Áttekintés és önálló tanulás 
 
Ebben a leckében megismerkedtél a felelős MI gépi tanulásba való beépítésének néhány gyakorlati eszközével.  

A témák alaposabb megismeréséhez nézd meg ezt a workshopot: 

- Felelős MI-irányítópult: egyetlen helyen minden, amire a felelős MI gyakorlatba ültetéséhez szükség van – Besmira Nushi és Mehrnoosh Sameki előadásában

[![Felelős MI-irányítópult: egyetlen helyen minden, amire a felelős MI gyakorlatba ültetéséhez szükség van](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Kattints a fenti képre a videó megtekintéséhez: Felelős MI-irányítópult: egyetlen helyen minden, amire a felelős MI gyakorlatba ültetéséhez szükség van – Besmira Nushi és Mehrnoosh Sameki előadásában
 
A felelős MI-ről és a megbízhatóbb modellek létrehozásáról az alábbi anyagokból tájékozódhatsz bővebben: 

- A Microsoft RAI-irányítópultjának eszközei ML-modellek hibakereséséhez: [A felelős MI eszközeivel kapcsolatos források](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Ismerd meg a felelős MI eszköztárát: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- A Microsoft felelős MI-vel foglalkozó forrásközpontja: [Felelős MI-források – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- A Microsoft FATE kutatócsoportja: [FATE: Méltányosság, elszámoltathatóság, átláthatóság és etika a mesterséges intelligenciában – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Feladat

[Ismerd meg a RAI-irányítópultot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->