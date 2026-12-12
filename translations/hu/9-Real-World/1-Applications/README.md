# Utóirat: Gépi tanulás a való világban


![A gépi tanulás a való világban témájának összefoglalása sketchnote-ban](../../../../translated_images/hu/ml-realworld.26ee274671615577.webp)
> Sketchnote: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Ebben a tananyagban számos módszert ismertél meg az adatok tanításra való előkészítésére és gépi tanulási modellek létrehozására. Klasszikus regressziós, klaszterezési, osztályozási, természetesnyelv-feldolgozási és idősorelemzési modelleket építettél. Gratulálunk! Most talán azon töprengsz, hogy mire jó mindez… Milyen valós alkalmazásai vannak ezeknek a modelleknek?

Bár az iparban nagy érdeklődés övezi a mesterséges intelligenciát, amely rendszerint mélytanulást alkalmaz, a klasszikus gépi tanulási modelleknek is vannak értékes alkalmazásai. Lehet, hogy már ma is használsz néhányat ezek közül! Ebben a leckében azt vizsgálod meg, hogyan használják nyolc különböző iparágban és szakterületen ezeket a modelleket arra, hogy alkalmazásaik nagyobb teljesítményűek, megbízhatóbbak, intelligensebbek és értékesebbek legyenek a felhasználók számára.

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Pénzügy

A pénzügyi szektor számos lehetőséget kínál a gépi tanulás alkalmazására. Ezen a területen sok probléma modellezhető és megoldható gépi tanulással.

### Bankkártyás csalások felderítése

Korábban tanultunk a [k-means klaszterezésről](../../5-Clustering/2-K-Means/README.md) a kurzus során, de hogyan használható a bankkártyás csalásokkal kapcsolatos problémák megoldására?

A k-means klaszterezés jól használható a bankkártyás csalások felderítésének egy úgynevezett **kiugróérték-felderítési**. technikájában. A kiugró értékek, vagyis egy adathalmaz megfigyeléseitől való eltérések megmutathatják, hogy normál módon használják-e a bankkártyát, vagy valami szokatlan történik. Az alább hivatkozott tanulmány szerint a bankkártyaadatok k-means klaszterező algoritmussal rendezhetők, és minden tranzakció egy olyan klaszterhez rendelhető, amely aszerint tükrözi a kiugró jellegét, hogy mennyire számít annak. Ezután megvizsgálhatók a legkockázatosabb klaszterek, hogy megkülönböztessük a csalárd tranzakciókat a jogszerűektől.
[Hivatkozás](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf)

### Vagyonkezelés

A vagyonkezelés során egy magánszemély vagy vállalat az ügyfelei nevében kezeli a befektetéseket. Feladatuk a vagyon hosszú távú megőrzése és növelése, ezért alapvető fontosságú, hogy jól teljesítő befektetéseket válasszanak.

Egy adott befektetés teljesítményének értékelésére szolgáló egyik módszer a statisztikai regresszió. [A lineáris regresszió](../../2-Regression/1-Tools/README.md) értékes eszköz annak megértéséhez, hogyan teljesít egy alap valamely viszonyítási alaphoz képest. Azt is megállapíthatjuk, hogy a regresszió eredményei statisztikailag szignifikánsak-e, illetve mennyiben befolyásolhatják az ügyfél befektetéseit. Az elemzést többszörös regresszióval tovább is bővítheted, amelyben további kockázati tényezők is figyelembe vehetők. Ha szeretnéd látni, hogyan működik mindez egy konkrét alap esetében, olvasd el az alábbi tanulmányt, amely regresszió segítségével értékeli az alapok teljesítményét.
[Hivatkozás](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Oktatás

Az oktatás szintén érdekes terület a gépi tanulás alkalmazására. Megoldásra váró izgalmas problémák például a dolgozatokban vagy esszékben elkövetett csalás felismerése, illetve a javítási folyamat során fellépő – szándékos vagy nem szándékos – torzítás kezelése.

### A tanulói viselkedés előrejelzése

[A Coursera](https://coursera.com), az online nyílt kurzusok egyik szolgáltatója, remek technológiai blogot vezet, ahol számos mérnöki döntésről írnak. Ebben az esettanulmányban regressziós egyenest ábrázoltak, hogy megvizsgálják az alacsony NPS (Net Promoter Score (nettó ajánlói mutató)) értékelés, valamint a kurzus befejezése vagy félbehagyása közötti összefüggést.
[Hivatkozás](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### A torzítás mérséklése

[A Grammarly](https://grammarly.com), a helyesírási és nyelvtani hibákat ellenőrző írássegéd, kifinomult [természetesnyelv-feldolgozó rendszereket](../../6-NLP/README.md) használ termékei számos funkciójában. Technológiai blogjukon érdekes esettanulmányt tettek közzé arról, hogyan kezelték a nemi előítéleteket a gépi tanulásban, amiről a [méltányosságról szóló bevezető leckében](../../1-Introduction/3-fairness/README.md).
[Hivatkozás](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Kiskereskedelem

A kiskereskedelmi szektor mindenképpen profitálhat a gépi tanulás használatából: a jobb vásárlói élmény kialakításától a készletek optimális szinten tartásáig.

### A vásárlói élmény személyre szabása

A Wayfairnél, egy lakberendezési termékeket – például bútorokat – árusító vállalatnál kiemelten fontos, hogy segítsék a vásárlókat az ízlésüknek és igényeiknek megfelelő termékek megtalálásában. Ebben a cikkben a vállalat mérnökei leírják, hogyan használják a gépi tanulást és a természetesnyelv-feldolgozást arra, hogy „a megfelelő találatokat jelenítsék meg a vásárlóknak”. Figyelemre méltó, hogy a Query Intent Engine nevű rendszerük entitáskinyerést, osztályozómodellek tanítását, tulajdonság- és véleménykinyerést, valamint a vásárlói értékelések hangulatelemzését használja. Ez jól példázza a természetesnyelv-feldolgozás online kiskereskedelmi alkalmazását.
[Hivatkozás](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Készletgazdálkodás

Az olyan innovatív és rugalmas vállalatok, mint a [StitchFix](https://stitchfix.com), egy ruházatot dobozban házhoz szállító szolgáltatás, nagymértékben támaszkodnak a gépi tanulásra az ajánlások és a készletgazdálkodás terén. A stílustanácsadó csapataik együtt dolgoznak az árubeszerzési csapataikkal. Ahogy fogalmaznak: „Az egyik adattudósunk kísérletezett egy genetikus algoritmussal, és ruházati termékekre alkalmazta, hogy előre jelezze, milyen sikeres ruhadarabok jelenhetnek meg a jövőben. Ezt bemutattuk az árubeszerzési csapatnak, és most már eszközként használhatják.”
[Hivatkozás](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Egészségügy

Az egészségügyi szektor a gépi tanulást kutatási feladatok optimalizálására, valamint olyan logisztikai problémák megoldására is használhatja, mint a betegek újbóli kórházi felvételének megelőzése vagy a betegségek terjedésének megállítása.

### Klinikai vizsgálatok kezelése

A klinikai vizsgálatok során fellépő toxicitás komoly aggodalomra ad okot a gyógyszergyártók számára. Mekkora toxicitás fogadható el? Ebben a tanulmányban a különféle klinikai vizsgálati módszerek elemzése egy új, a klinikai vizsgálatok kimenetelének valószínűségét előrejelző megközelítés kidolgozásához vezetett. Konkrétan véletlenerdő-algoritmussal olyan [osztályozót](../../4-Classification/README.md) hoztak létre, amely képes megkülönböztetni egymástól a gyógyszercsoportokat.
[Hivatkozás](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### A kórházi visszavételek kezelése

A kórházi ellátás költséges, különösen akkor, ha a betegeket ismét fel kell venni. Ez a tanulmány egy olyan vállalatról szól, amely gépi tanulással, [klaszterező](../../5-Clustering/README.md) algoritmusok segítségével próbálja előre jelezni a visszavétel valószínűségét. Ezek a klaszterek segítenek az elemzőknek „olyan visszavételi csoportokat felfedezni, amelyeknek közös okuk lehet”.
[Hivatkozás](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Betegségkezelés

A közelmúltbeli világjárvány rávilágított, hogyan segíthet a gépi tanulás a betegségek terjedésének megállításában. Ebben a cikkben az ARIMA, a logisztikus görbék, a lineáris regresszió és a SARIMA alkalmazásával találkozhatsz. „A munka célja a vírus terjedési sebességének kiszámítása, majd a halálesetek, a gyógyulások és az igazolt esetek előrejelzése, hogy segítsen jobban felkészülni és túlélni.”
[Hivatkozás](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7979218/)

## 🌲 Ökológia és zöld technológiák

A természet és az ökológia számos érzékeny rendszerből áll, amelyekben az állatok és a természet kölcsönhatása kerül előtérbe. Fontos, hogy ezeket a rendszereket pontosan mérjük, és megfelelően cselekedjünk, ha valami történik, például erdőtűz üt ki vagy csökken az állatállomány.

### Erdőgazdálkodás

Korábban tanultál a [megerősítéses tanulásról](../../8-Reinforcement/README.md) a leckékben. Nagyon hasznos lehet, amikor a természetben előforduló mintázatokat próbáljuk előre jelezni. Különösen alkalmas olyan ökológiai problémák nyomon követésére, mint az erdőtüzek és az invazív fajok terjedése. Kanadában kutatók egy csoportja megerősítéses tanulással épített erdőtűz-dinamikai modelleket műholdképekből. Egy újszerű, „térben terjedő folyamat” (SSP)nevű módszerrel az erdőtüzet úgy képzelték el, mint „a táj bármely cellájában lévő ágenst”. „A tűz egy adott helyről, bármely időpontban észak, dél, kelet vagy nyugat felé terjedhet, illetve nem terjedhet tovább.”

Ez a megközelítés megfordítja a szokásos megerősítéses tanulási felállást, hiszen a megfelelő Markov-döntési folyamat (MDP) dinamikája az erdőtűz azonnali terjedését leíró, ismert függvény.” Az alábbi hivatkozáson többet is olvashatsz a csoport által használt klasszikus algoritmusokról.
[Hivatkozás](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Az állatok mozgásának érzékelése

Bár a mélytanulás forradalmasította az állatok mozgásának vizuális követését (te magad is készíthetsz [jegesmedve-követőt](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) itt), a klasszikus gépi tanulásnak továbbra is megvan a helye ezen a területen.

A haszonállatok mozgását követő érzékelők és a tárgyak internete használják ezt a fajta képfeldolgozást, de az adatok előfeldolgozásához egyszerűbb gépi tanulási módszerek is hasznosak. Ebben a tanulmányban például különféle osztályozó algoritmusokkal figyelték meg és elemezték a juhok testtartását. A 335. oldalon talán felismered a ROC-görbét.
[Hivatkozás](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energiagazdálkodás
  
Az [idősor-előrejelzésről](../../7-TimeSeries/README.md)szóló leckéinkben az okos parkolóórák példáján mutattuk be, hogyan lehet a kínálat és a kereslet ismeretében bevételt termelni egy településnek. Ez a cikk részletesen bemutatja, hogyan segített a klaszterezés, a regresszió és az idősor-előrejelzés kombinálása az írországi jövőbeli energiafelhasználás előrejelzésében az okos mérőórák adatai alapján.
[Hivatkozás](https://www-cdn.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Biztosítás

A biztosítási szektor szintén használ gépi tanulást életképes pénzügyi és aktuáriusi modellek kidolgozására és optimalizálására. 

### Volatilitáskezelés

A MetLife életbiztosító nyíltan beszél arról, hogyan elemzi és mérsékli a pénzügyi modelljeiben jelentkező volatilitást. Ebben a cikkben bináris és ordinális osztályozási vizualizációkat láthatsz. Előrejelzési vizualizációkkal is találkozhatsz.
[Hivatkozás](https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf)

## 🎨 Művészet, kultúra és irodalom

A művészetekben, például az újságírásban, számos érdekes problémával találkozhatunk. Az álhírek felismerése óriási kihívás, mivel bizonyítottan befolyásolja az emberek véleményét, sőt akár demokráciákat is megdönthet. A múzeumok is profitálhatnak a gépi tanulásból: a műtárgyak közötti kapcsolatok feltárásától az erőforrások tervezéséig.

### Álhírek felismerése

A mai médiában az álhírek felderítése macska-egér harccá vált. Ebben a cikkben a kutatók azt javasolják, hogy teszteljenek egy olyan rendszert, amely az általunk tanulmányozott gépi tanulási módszerek közül többet is ötvöz, majd vezessék be a legjobb modellt: „A rendszer természetesnyelv-feldolgozással nyeri ki a jellemzőket az adatokból, majd ezekkel a jellemzőkkel tanítja be a gépi tanulási osztályozókat, például a Naive Bayest, a támogató vektorgépet (SVM), a véletlen erdőt (RF), a sztochasztikus gradienscsökkentést (SGD)és a logisztikus regressziót(LR)."
[Hivatkozás](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

A cikk bemutatja, hogy a gépi tanulás különböző területeinek ötvözése érdekes eredményeket hozhat, amelyek segíthetnek megakadályozni az álhírek terjedését és az általuk okozott valós károkat. Ebben az esetben a kutatást a COVID-kezelésekről szóló pletykák terjedése indította el, amelyek tömegerőszakhoz vezettek.

### Gépi tanulás a múzeumokban

A múzeumok az MI-forradalom küszöbén állnak: a technológia fejlődésével egyre könnyebbé válik a gyűjtemények katalogizálása és digitalizálása, valamint a műtárgyak közötti kapcsolatok feltárása. Az olyan projektek, mint az [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) segítenek feltárni a nehezen hozzáférhető gyűjtemények, például a Vatikáni Apostoli Levéltár titkait. A múzeumok működési oldalán is hasznosak a gépi tanulási modellek.

A chicagói Művészeti Intézet például modelleket készített annak előrejelzésére, hogy milyen kiállítások érdeklik a közönséget, és mikor látogatják meg azokat. A cél személyre szabott és optimalizált látogatói élmény biztosítása minden múzeumlátogatás alkalmával. „A 2017-es pénzügyi évben a modell legfeljebb 1 százalékos eltéréssel jelezte előre a látogatottságot és a belépőjegyek értékesítését” – mondta Andrew Simnick, a Művészeti Intézet vezető alelnöke.
[Hivatkozás](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Vevőszegmentálás

A leghatékonyabb marketingstratégiák különféle csoportosítások alapján más-más módon szólítják meg a vásárlókat. Ez a cikk azt mutatja be, hogyan használhatók a klaszterező algoritmusok a differenciált marketing támogatására. A differenciált marketing segíti a vállalatokat a márkaismertség növelésében, több ügyfél elérésében és a bevétel fokozásában.
[Hivatkozás](https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/)

## 🚀 Kihívás

Keress egy másik olyan szektort, amely profitálhat a tananyagban megismert módszerek valamelyikéből, és nézd meg, hogyan használja a gépi tanulást.

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Ismétlés és önálló tanulás

A Wayfair adattudományi csapatának több érdekes videója is van arról, hogyan használják a gépi tanulást a vállalatnál. Érdemes [megnézni őket](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Feladat

[Gépi tanulási kincsvadászat](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->