# Utóirat: Modellhibakeresés a gépi tanulásban a felelős MI-irányítópult összetevőinek használatával
 

## [Előadás előtti kvíz](https://ff-quizzes.netlify.app/en/ml/)
 
## Bevezetés

A gépi tanulás hatással van a mindennapi életünkre. A mesterséges intelligencia egyre több olyan fontos rendszerben jelenik meg, amely egyénekként és társadalomként egyaránt érint bennünket: az egészségügyben, a pénzügyekben, az oktatásban és a foglalkoztatásban. Például rendszerek és modellek vesznek részt a mindennapi döntéshozatalban, például az egészségügyi diagnózisok felállításában vagy a csalások felderítésében. Következésképpen a mesterséges intelligencia fejlődését és gyorsuló elterjedését a társadalmi elvárások változása és az erre válaszul bevezetett, egyre szigorúbb szabályozás kíséri. Folyamatosan látjuk, hogy a MI-rendszerek nem felelnek meg az elvárásoknak; új kihívásokat jelentenek; a kormányok pedig elkezdik szabályozni a MI-megoldásokat. Ezért fontos, hogy elemezzük ezeket a modelleket, és olyan méltányos, megbízható, befogadó, átlátható és elszámoltatható eredményeket biztosítsunk, amelyek mindenki számára megfelelőek.

Ebben a tananyagban olyan gyakorlati eszközöket tekintünk át, amelyekkel felmérhető, hogy egy modell esetében felmerülnek-e felelős MI-vel kapcsolatos problémák. A hagyományos gépitanulás-hibakeresési módszerek jellemzően mennyiségi számításokra, például összesített pontosságra vagy átlagos hibaveszteségre épülnek. Képzeljük el, mi történhet, ha a modellek létrehozásához használt adatokból bizonyos demográfiai csoportok – például a faji, nemi, politikai vagy vallási csoportok – hiányoznak, vagy aránytalanul nagy számban szerepelnek bennük. Mi történik akkor, ha a modell kimenetét úgy értelmezik, hogy az valamely demográfiai csoportnak kedvez? Ez az érzékeny jellemzőcsoportok túl- vagy alulreprezentáltságához vezethet, ami méltányossági, befogadási vagy megbízhatósági problémákat okozhat. További tényező, hogy a gépi tanulási modelleket fekete doboznak tekintjük, ezért nehéz megérteni és megmagyarázni, mi áll a modell előrejelzéseinek hátterében. Az adattudósok és a MI-fejlesztők mindezekkel a kihívásokkal szembesülnek, ha nem állnak rendelkezésükre megfelelő eszközök a modell méltányosságának és megbízhatóságának hibakereséséhez és felméréséhez.

Ebben a leckében megtanulhatja, hogyan végezzen hibakeresést a modelljein az alábbiak segítségével:

-	**Hibaelemzés**: azonosíthatja, hogy az adatok eloszlásának mely részein magas a modell hibaaránya.
-	**Modelláttekintés**: összehasonlító elemzést végezhet különböző adatkohorszok között, hogy feltárja a modell teljesítménymutatóiban mutatkozó eltéréseket.
-	**Adatelemzés**: megvizsgálhatja, hogy az adatok túl- vagy alulreprezentáltsága miként késztetheti a modellt arra, hogy az egyik demográfiai csoportnak a másikkal szemben kedvezzen.
-	**Jellemzők fontossága**: megértheti, hogy globális vagy helyi szinten mely jellemzők befolyásolják a modell előrejelzéseit.

## Előfeltétel

Előfeltételként kérjük, tekintse át a következő anyagot: [Felelős MI-eszközök fejlesztőknek](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![Animáció a felelős MI eszközeiről](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Hibaelemzés

A pontosság mérésére használt hagyományos modell-teljesítménymutatók többnyire a helyes és a helytelen előrejelzések összehasonlításán alapulnak. Például jó teljesítménynek tekinthető, ha egy modell az esetek 89%-ában pontos, hibavesztesége pedig 0,001. A hibák gyakran nem egyenletesen oszlanak el az alapul szolgáló adatkészletben. Lehet, hogy a modell pontossága 89%, mégis kiderül, hogy az adatok egyes részein az esetek 42%-ában hibázik. Az ilyen hibaminták bizonyos adatcsoportokban méltányossági vagy megbízhatósági problémákhoz vezethetnek. Fontos megérteni, hogy a modell mely területeken teljesít jól, és melyeken nem. Az adatok azon részei, ahol sok a modell pontatlansága, fontos demográfiai csoportokat takarhatnak.  

![Modellhibák elemzése és hibakeresése](../../../../translated_images/hu/ea-error-distribution.117452e1177c1dd8.webp)

A RAI-irányítópult Hibaelemzés összetevője faábrán szemlélteti, hogyan oszlanak el a modell hibái a különböző kohorszok között. Ez segít azonosítani azokat a jellemzőket vagy adatterületeket, ahol magas a hibaarány. Ha látja, hogy honnan ered a legtöbb modellhiba, elkezdheti vizsgálni azok kiváltó okát. Elemzés céljából adatkohorszokat is létrehozhat. Ezek a kohorszok segítenek a hibakeresésben annak megállapítására, hogy a modell miért teljesít jól az egyik kohorszban, miközben a másikban hibázik.   

![Hibaelemzés](../../../../translated_images/hu/ea-error-cohort.6886209ea5d438c4.webp)

A faábrán látható vizuális jelzések segítenek gyorsabban megtalálni a problémás területeket. Például minél sötétebb vörös egy csomópont, annál magasabb a hibaarány.  

A hőtérkép egy másik vizualizációs funkció, amellyel a felhasználók egy vagy két jellemző alapján vizsgálhatják a hibaarányt, és megtalálhatják, mi járul hozzá a modell hibáihoz a teljes adatkészletben vagy az egyes kohorszokban.

![Hibaelemzési hőtérkép](../../../../translated_images/hu/ea-heatmap.8d27185e28cee383.webp)

A hibaelemzés akkor használható, ha a következőkre van szüksége:

* Alaposan megérteni, hogyan oszlanak el a modell hibái az adatkészletben, valamint a különböző bemeneti és jellemződimenziók mentén.
* Az összesített teljesítménymutatók lebontása, hogy automatikusan feltárja a hibás kohorszokat, és meghatározhassa a célzott enyhítő intézkedéseket.

## Modelláttekintés

A gépi tanulási modell teljesítményének értékeléséhez átfogóan meg kell érteni a viselkedését. Ehhez több mutatót is át kell tekinteni, például a hibaarányt, a pontosságot, a visszahívást, a precizitást vagy az MAE-t (Átlagos abszolút hiba) a teljesítménymutatók közötti eltérések feltárásához. Előfordulhat, hogy az egyik teljesítménymutató kiválónak tűnik, egy másik azonban pontatlanságokat tár fel. Emellett az adatkészlet egészében vagy az egyes kohorszokban mutatkozó eltérések összehasonlítása rávilágít arra, hogy a modell hol teljesít jól, és hol nem. Ez különösen fontos a modell érzékeny és nem érzékeny jellemzők szerinti teljesítményének vizsgálatakor (például a betegek faji hovatartozása, neme vagy életkora) hogy feltárjuk a modell esetleges méltánytalanságát. Például, ha kiderül, hogy a modell több hibát vét egy érzékeny jellemzőkkel rendelkező kohorszban, az a modell esetleges méltánytalanságára utalhat.

A RAI-irányítópult Modelláttekintés összetevője nemcsak a kohorszok adatainak teljesítménymutatóit segít elemezni, hanem lehetővé teszi a felhasználóknak a modell viselkedésének összehasonlítását is a különböző kohorszok között.

![Adatkohorszok – modelláttekintés a RAI-irányítópulton](../../../../translated_images/hu/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Az összetevő jellemzőalapú elemzési funkciója lehetővé teszi a felhasználóknak, hogy egy adott jellemzőn belül adatalcsoportokat válasszanak ki, és részletesen azonosítsák az anomáliákat. Például az irányítópult beépített intelligenciája automatikusan kohorszokat hoz létre a felhasználó által kiválasztott jellemzőhöz (például *"time_in_hospital < 3"* vagy *"time_in_hospital >= 7"*). Így a felhasználó egy nagyobb adatcsoportból elkülöníthet egy adott jellemzőt, és megvizsgálhatja, hogy az jelentős szerepet játszik-e a modell hibás kimeneteiben.

![Jellemző szerinti kohorszok – modelláttekintés a RAI-irányítópulton](../../../../translated_images/hu/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

A Modelláttekintés összetevő kétféle eltérésmutatót támogat:

**A modell teljesítményének eltérése**: Ezek a mutatók az eltérést számítják ki (különbséget) a kiválasztott teljesítménymutató értékeiben az adatok alcsoportjai között. Íme néhány példa:

* A pontossági arány eltérése
* A hibaarány eltérése
* A precizitás eltérése
* A visszahívás eltérése
* Az átlagos abszolút hiba eltérése (MAE)

**A kiválasztási arány eltérése**: Ez a mutató a kiválasztási arányban mutatkozó különbséget jelzi (kedvező előrejelzés) az alcsoportok között. Erre példa a hiteljóváhagyási arányok közötti eltérés. A kiválasztási arány azt jelenti, hogy az egyes osztályok adatpontjainak mekkora hányadát sorolja a rendszer az 1-es osztályba (bináris osztályozás esetén) vagy az előrejelzett értékek eloszlását (regresszió esetén).

## Adatelemzés

> „Ha elég sokáig kínozzuk az adatokat, bármit bevallanak” – Ronald Coase

Ez a kijelentés szélsőségesnek hangzik, de igaz, hogy az adatok manipulálhatók bármilyen következtetés alátámasztására. Az ilyen manipuláció olykor akaratlanul is megtörténhet. Emberként mindannyiunknak vannak előítéletei, és gyakran nehéz tudatosítani, mikor viszünk előítéletet az adatokba. A méltányosság biztosítása a mesterséges intelligenciában és a gépi tanulásban továbbra is összetett kihívás. 

Az adatok a hagyományos modell-teljesítménymutatók egyik nagy vakfoltját jelentik. Lehetnek magasak a pontossági értékei, de ez nem mindig tükrözi az adatkészletben esetlegesen jelen lévő mögöttes adatelőítéletet. Ha például egy vállalat alkalmazottainak adatkészletében a vezetői pozíciók 27%-át nők, 73%-át pedig férfiak töltik be, az ezeken az adatokon betanított, álláshirdetéseket kezelő MI-modell főként férfiakat célozhat meg a magasabb szintű állásokkal. Ez az adatokban lévő egyensúlyhiány úgy torzította a modell előrejelzését, hogy az az egyik nemnek kedvezzen. Ez méltányossági problémát jelez: a MI-modell nemi előítéletet tartalmaz.  

A RAI-irányítópult Adatelemzés összetevője segít azonosítani az adatkészlet túl- és alulreprezentáltságát. Segít a felhasználóknak feltárni az adategyensúlyhiányból vagy egy adott adatcsoport alulreprezentáltságából eredő hibák és méltányossági problémák kiváltó okát. A felhasználók az előrejelzett és tényleges eredmények, a hibacsoportok és az egyes jellemzők alapján vizualizálhatják az adatkészleteket. Az alulreprezentált adatcsoportok feltárása olykor arra is rávilágíthat, hogy a modell nem tanul megfelelően, ami a nagyszámú pontatlanság oka lehet. Az adatelőítéletet tartalmazó modell nemcsak méltányossági problémát jelent, hanem azt is, hogy a modell nem befogadó vagy nem megbízható.

![Az RAI-irányítópult Adatelemzés összetevője](../../../../translated_images/hu/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Az adatelemzést akkor használja, ha a következőkre van szüksége:

* Az adatok különböző dimenziók szerinti felosztásához különböző szűrőket választva feltárni az adatkészlet statisztikáit (más néven kohorszok).
* Megérteni az adatkészlet eloszlását a különböző kohorszokban és jellemzőcsoportokban.
* Megállapítani, hogy a méltányossággal, a hibaelemzéssel és az oksági viszonyokkal kapcsolatos megállapításai (a vezérlőpult más összetevőiből származnak-e,) vagy az adatkészlet eloszlásából következnek.
* Eldönteni, mely területeken kell több adatot gyűjteni az adatok reprezentációjával, címkezajjal, jellemzőzajjal, címkeelőítélettel és hasonló tényezőkkel összefüggő hibák enyhítéséhez.

## Modellértelmezhetőség

A gépi tanulási modellek gyakran fekete dobozként működnek. Nehéz megérteni, mely fontos adatjellemzők befolyásolják a modell előrejelzését. Fontos átláthatóvá tenni, hogy a modell miért hoz meg egy adott előrejelzést. Ha például egy MI-rendszer azt jelzi előre, hogy egy cukorbeteg páciensnél fennáll az újbóli kórházi felvétel kockázata a következő 30 napon belül, meg kell tudnia mutatni az előrejelzés alapjául szolgáló adatokat. Az alátámasztó adatjelzések átláthatóságot teremtenek, és segítenek az orvosoknak és a kórházaknak megalapozott döntéseket hozni. Emellett az, hogy megmagyarázható, miért adott a modell előrejelzést egy adott páciensre, elősegíti az egészségügyi szabályozások betartásáért való elszámoltathatóságot. Ha olyan módon használ gépi tanulási modelleket, amely hatással van az emberek életére, alapvető fontosságú megérteni és megmagyarázni, mi befolyásolja a modell viselkedését. A modell magyarázhatósága és értelmezhetősége az alábbi helyzetekben segít választ adni a kérdésekre:

* Modellhibakeresés: Miért követte el a modellem ezt a hibát? Hogyan javíthatok a modellen?
* Ember és MI együttműködése: Hogyan érthetem meg és bízhatok meg a modell döntéseiben?
* Szabályozási megfelelés: Megfelel a modellem a jogszabályi követelményeknek?

A RAI-irányítópult Jellemzők fontossága összetevője segít a hibakeresésben, valamint annak átfogó megértésében, hogyan készít előrejelzéseket a modell. Hasznos eszköz a gépi tanulással foglalkozó szakembereknek és a döntéshozóknak is, mert a szabályozási megfelelés érdekében megmutathatja és bizonyítékokkal támaszthatja alá, mely jellemzők befolyásolják a modell viselkedését. A felhasználók ezután globális és helyi magyarázatokat is megvizsgálhatnak, hogy ellenőrizzék, mely jellemzők alakítják a modell előrejelzését. A globális magyarázatok felsorolják a modell általános előrejelzését leginkább befolyásoló jellemzőket. A helyi magyarázatok megmutatják, hogy egy adott esetben mely jellemzők vezettek a modell előrejelzéséhez. A helyi magyarázatok értékelése egy adott eset hibakereséséhez vagy ellenőrzéséhez is hasznos, mivel segít megérteni és értelmezni, miért adott a modell helyes vagy helytelen előrejelzést. 

![A RAI-irányítópult Jellemzők fontossága összetevője](../../../../translated_images/hu/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globális magyarázatok: Például mely jellemzők befolyásolják a cukorbetegek kórházi visszavételét előrejelző modell általános viselkedését?
* Helyi magyarázatok: Például miért jelezte előre a modell, hogy egy 60 év feletti, korábban már kórházban kezelt cukorbeteg pácienst 30 napon belül ismét felvesznek a kórházba, vagy miért nem?

A modell különböző kohorszokban nyújtott teljesítményének vizsgálatakor a hibakeresés során a Jellemzők fontossága megmutatja, hogy egy jellemző milyen mértékben hat az egyes kohorszokra. Segít feltárni az anomáliákat, amikor összehasonlítjuk, mennyire befolyásolja a jellemző a modell hibás előrejelzéseit. A Jellemzők fontossága összetevő megmutathatja, hogy egy jellemző mely értékei befolyásolták pozitívan vagy negatívan a modell kimenetét. Ha például a modell hibás előrejelzést adott, az összetevő segítségével részletesen megvizsgálhatja és pontosan meghatározhatja, mely jellemzők vagy jellemzőértékek vezettek az előrejelzéshez. Ez a részletesség nemcsak a hibakeresést segíti, hanem átláthatóságot és elszámoltathatóságot is biztosít az ellenőrzések során. Végül az összetevő a méltányossági problémák azonosításában is segíthet. Ha például egy érzékeny jellemző, például az etnikai hovatartozás vagy a nem, jelentősen befolyásolja a modell előrejelzését, az faji vagy nemi előítélet jele lehet a modellben.

![Jellemzők fontossága](../../../../translated_images/hu/9-features-influence.3ead3d3f68a84029.webp)

Az értelmezhetőséget akkor használja, ha a következőkre van szüksége:

* Annak megértésével felmérni, mennyire megbízhatók a MI-rendszer előrejelzései, hogy mely jellemzők a legfontosabbak ezekhez az előrejelzésekhez.
* A modell megértésével kezdeni a hibakeresést, és megállapítani, hogy a modell releváns jellemzőket használ-e, vagy csupán hamis korrelációkra támaszkodik.
* Feltárni a méltánytalanság lehetséges forrásait annak megértésével, hogy a modell érzékeny jellemzőkre vagy azokkal szorosan korreláló jellemzőkre alapozza-e az előrejelzéseit.
* Helyi magyarázatokat készítve bizalmat építeni a felhasználókban a modell döntései iránt, és szemléltetni azok kimenetelét.
* Elvégezni a MI-rendszer szabályozási ellenőrzését a modellek érvényesítése és a modell döntéseinek emberekre gyakorolt hatása nyomon követése érdekében.

## Összegzés

A RAI-irányítópult összes összetevője gyakorlati eszköz ahhoz, hogy kevésbé káros, a társadalom számára pedig megbízhatóbb gépi tanulási modelleket hozzon létre. Segítenek megelőzni az emberi jogokat fenyegető veszélyeket, az egyes csoportokat az életlehetőségekből hátrányosan megkülönböztető vagy kizáró gyakorlatokat, valamint a fizikai vagy pszichológiai sérülés kockázatát. A helyi magyarázatokkal a felhasználók bizalmát is erősítik a modell döntései iránt, és szemléltetik azok kimenetelét. A lehetséges károk közé sorolhatók:

- **Erőforrás-elosztás**, ha például az egyik nemnek vagy etnikai csoportnak a másikkal szemben kedveznek.
- **A szolgáltatás minősége**. Ha az adatokat egyetlen konkrét helyzetre tanítja be, miközben a valóság ennél sokkal összetettebb, a szolgáltatás gyengén fog teljesíteni.
- **Sztereotipizálás**. Egy adott csoport előre meghatározott tulajdonságokkal való társítása.
- **Lealacsonyítás**. Valaminek vagy valakinek a tisztességtelen bírálata és megbélyegzése.
- **Túl- vagy alulreprezentáltság**. A lényege, hogy egy bizonyos csoport nem jelenik meg egy adott szakmában, és minden olyan szolgáltatás vagy funkció, amely ezt tovább erősíti, hozzájárul a károkozáshoz.

### Azure RAI-irányítópult
 
[Azure RAI-irányítópult](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) nyílt forráskódú eszközökre épül, amelyeket vezető tudományos intézmények és szervezetek fejlesztettek ki; ezek között a Microsoft eszközei is kulcsfontosságúak az adattudósok és MI-fejlesztők számára, hogy jobban megértsék a modellek viselkedését, valamint feltárják és enyhítsék az MI-modellek nemkívánatos problémáit.

- A különböző összetevők használatának elsajátításához tekintsd meg az RAI-irányítópult [dokumentációját.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Tekints meg néhányat az RAI-irányítópult [példajegyzetfüzetei közül](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) az Azure Machine Learningben a felelősebb MI-forgatókönyvek hibakereséséhez. 
  
---
## 🚀 Kihívás 
 
Annak érdekében, hogy eleve megelőzzük a statisztikai vagy adatokból eredő torzítások kialakulását, a következőket kell tennünk: 

- biztosítanunk kell a rendszereken dolgozók hátterének és nézőpontjainak sokféleségét 
- olyan adatkészletekbe kell befektetnünk, amelyek tükrözik társadalmunk sokszínűségét 
- jobb módszereket kell kidolgoznunk az elfogultság észlelésére és korrigálására, amikor az előfordul 

Gondolj olyan valós élethelyzetekre, amelyekben nyilvánvaló az igazságtalanság a modellek építése és használata során. Mit kellene még figyelembe vennünk? 

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/)
## Áttekintés és önálló tanulás 
 
Ebben a leckében megismerted a felelős MI gépi tanulásba való beépítésének néhány gyakorlati eszközét.  

Nézd meg ezt a műhelyfoglalkozást, hogy mélyebben megismerd a témákat: 

- Felelős MI-irányítópult: egyetlen hely a felelős MI gyakorlati megvalósításához – Besmira Nushi és Mehrnoosh Sameki előadása

[![Felelős MI-irányítópult: egyetlen hely a felelős MI gyakorlati megvalósításához](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Kattints a fenti képre a videó megtekintéséhez: Felelős MI-irányítópult: egyetlen hely a felelős MI gyakorlati megvalósításához – Besmira Nushi és Mehrnoosh Sameki előadása
 
Az alábbi anyagokból többet is megtudhatsz a felelős MI-ről és arról, hogyan építhetsz megbízhatóbb modelleket: 

- A Microsoft RAI-irányítópultjának eszközei az ML-modellek hibakereséséhez: [Felelős MI-eszközök és -források](https://aka.ms/rai-dashboard)

- Ismerd meg a felelős MI eszköztárát: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- A Microsoft felelős MI-vel foglalkozó erőforrásközpontja: [Felelős MI-erőforrások – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- A Microsoft FATE kutatócsoportja: [FATE: Méltányosság, elszámoltathatóság, átláthatóság és etika az MI-ben – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Feladat

[Ismerd meg az RAI-irányítópultot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->