# Utószó: Gépi tanulás a való világban


![A gépi tanulás a való világban – összefoglaló rajzjegyzet](../../../../translated_images/hu/ml-realworld.26ee274671615577.webp)
> Rajzjegyzet készítette: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Ebben a tananyagban számos módszert tanultál az adatok előkészítésére és a gépi tanulási modellek létrehozására. Klasszikus regressziós, klaszterezési, osztályozási, természetesnyelv-feldolgozási és idősorelemzési modellek sorát építetted fel. Gratulálunk! Most talán azon tűnődsz, hogy mi értelme az egésznek... milyen valós alkalmazásai vannak ezeknek a modelleknek?

Bár az iparágban nagy érdeklődés övezi a mesterséges intelligenciát, amely rendszerint mélytanulást alkalmaz, a klasszikus gépi tanulási modelleknek is vannak értékes alkalmazási területei. Lehet, hogy ma is használsz néhányat ezek közül! Ebben a leckében azt vizsgáljuk meg, hogy nyolc különböző iparág és szakterület hogyan használja ezeket a modelleket alkalmazásai teljesítményének, megbízhatóságának, intelligenciájának és a felhasználók számára nyújtott értékének növelésére.

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Pénzügy

A pénzügyi szektor számos lehetőséget kínál a gépi tanulás alkalmazására. Ezen a területen sok probléma modellezhető és megoldható ML segítségével.

### Hitelkártyás csalások felderítése

Korábban tanultunk a [k-közép klaszterezésről](../../5-Clustering/2-K-Means/README.md) a tanfolyam során, de hogyan használható ez a hitelkártyás csalásokkal kapcsolatos problémák megoldására?

A k-közép klaszterezés jól használható a hitelkártyás csalások felderítésének egy úgynevezett **kiugróérték-észlelési**. módszerében. A kiugró értékek, vagyis az adathalmaz megfigyeléseitől való eltérések jelezhetik, hogy a hitelkártyát szokásos módon használják-e, vagy valami szokatlan történik. Az alább hivatkozott tanulmányban bemutatott módon a hitelkártyaadatok k-közép klaszterező algoritmussal rendezhetők, és minden tranzakció egy olyan klaszterhez rendelhető, amely az alapján határozható meg, mennyire számít kiugró értéknek. Ezután megvizsgálhatod a legkockázatosabb klasztereket, és összevetheted a csalárd, illetve a jogszerű tranzakciókat.
[Hivatkozás](https://ijariie.com/manuscript/4783)

### Vagyonkezelés

A vagyonkezelés során egy magánszemély vagy vállalat az ügyfelei nevében kezeli a befektetéseket. Feladatuk a vagyon hosszú távú megőrzése és gyarapítása, ezért elengedhetetlen, hogy jól teljesítő befektetéseket válasszanak.

Egy adott befektetés teljesítményének értékelésére az egyik módszer a statisztikai regresszió. [Lineáris regresszió](../../2-Regression/1-Tools/README.md) értékes eszköz annak megértéséhez, hogyan teljesít egy alap valamely referenciaértékhez viszonyítva. Azt is megállapíthatjuk, hogy a regresszió eredményei statisztikailag szignifikánsak-e, illetve milyen mértékben befolyásolnák az ügyfél befektetéseit. Az elemzést akár többváltozós regresszióval is kibővítheted, amely további kockázati tényezőket is figyelembe vesz. Ha szeretnéd látni, hogyan működik ez egy konkrét alap esetében, olvasd el az alábbi, regresszióval végzett alapteljesítmény-értékelésről szóló tanulmányt.
[Hivatkozás](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Oktatás

Az oktatás szintén nagyon érdekes terület a gépi tanulás alkalmazására. Számos izgalmas probléma vár megoldásra, például a dolgozatokban vagy esszékben előforduló csalás felismerése, illetve a javítás során megjelenő – szándékos vagy akaratlan – elfogultság kezelése.

### A diákok viselkedésének előrejelzése

[A Coursera](https://www.coursera.org/), egy online nyílt kurzusokat kínáló szolgáltató, remek technológiai blogot működtet, ahol számos mérnöki döntésről írnak. Ebben az esettanulmányban regressziós egyenest illesztettek, hogy feltárják, van-e összefüggés az alacsony NPS (nettó ajánlói pontszám) és a kurzus megtartása, illetve lemorzsolódása között.
[Hivatkozás](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Az elfogultság mérséklése

[A Grammarly](https://grammarly.com), a helyesírási és nyelvtani hibákat ellenőrző írássegéd, kifinomult [természetesnyelv-feldolgozó rendszereket](../../6-NLP/README.md) alkalmaz termékei egészében. Technológiai blogjukon egy érdekes esettanulmányt tettek közzé arról, hogyan kezelték a gépi tanulásban megjelenő nemi elfogultságot, amelyről a [méltányosságról szóló bevezető leckénkben](../../1-Introduction/3-fairness/README.md).
[Hivatkozás](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Kiskereskedelem

A kiskereskedelmi szektor sokat profitálhat a gépi tanulás használatából, legyen szó a vásárlói út javításáról vagy a készletek optimális feltöltéséről.

### A vásárlói út személyre szabása

A Wayfairnél, egy bútorokhoz hasonló otthoni termékeket árusító vállalatnál kiemelten fontos, hogy a vásárlók megtalálják az ízlésüknek és igényeiknek megfelelő termékeket. Ebben a cikkben a vállalat mérnökei leírják, hogyan használják az ML-t és az NLP-t arra, hogy „a megfelelő találatokat jelenítsék meg a vásárlóknak”. Figyelemre méltó, hogy a Query Intent Engine entitások kinyerésére, osztályozók tanítására, termékek és vélemények kinyerésére, valamint az ügyfélvélemények hangulatelemzésére készült. Ez jól példázza az NLP alkalmazását az online kiskereskedelemben.
[Hivatkozás](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Készletgazdálkodás

Az olyan innovatív, rugalmas vállalatok, mint a [StitchFix](https://stitchfix.com), egy ruhákat dobozban házhoz szállító szolgáltatás, nagymértékben támaszkodnak az ML-re az ajánlások és a készletgazdálkodás terén. A stílustanácsadó csapataik együtt dolgoznak az árubeszerző csapatokkal. Ahogy fogalmaznak: „Az egyik adattudósunk kísérletezett egy genetikus algoritmussal, és ruházati termékekre alkalmazta, hogy megjósolja, melyik ma még nem létező ruhadarab lehet sikeres. Ezt megmutattuk az árubeszerző csapatnak, akik most már eszközként használhatják.”
[Hivatkozás](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Egészségügy

Az egészségügyi szektor az ML segítségével optimalizálhatja a kutatási feladatokat, valamint olyan logisztikai problémákat is kezelhet, mint a betegek újbóli kórházi felvételének csökkentése vagy a betegségek terjedésének megakadályozása.

### Klinikai vizsgálatok kezelése

A klinikai vizsgálatok során fellépő toxicitás komoly aggodalomra ad okot a gyógyszergyártók számára. Mekkora toxicitás fogadható el? Ebben a tanulmányban különféle klinikai vizsgálati módszerek elemzése vezetett egy új megközelítés kidolgozásához, amellyel előre jelezhető a klinikai vizsgálatok kimenetelének valószínűsége. Konkrétan véletlen erdő módszerével olyan [osztályozót](../../4-Classification/README.md) hoztak létre, amely képes megkülönböztetni a gyógyszercsoportokat.
[Hivatkozás](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### A kórházi visszavételek kezelése

A kórházi ellátás költséges, különösen akkor, ha a betegeket ismét fel kell venni. Ez a tanulmány egy olyan vállalatról szól, amely ML segítségével, [klaszterező](../../5-Clustering/README.md) algoritmusok használatával jelzi előre az újbóli kórházi felvétel valószínűségét. Ezek a klaszterek segítenek az elemzőknek „olyan visszavételi csoportokat felfedezni, amelyeknek közös okuk lehet”.
[Hivatkozás](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Betegségkezelés

A COVID-19-világjárvány idején a kutatók SIR-, lineáris regressziós, logisztikus függvényen alapuló és ARIMA-modelleket vetettek össze az esetszámok előrejelzésére.
[Hivatkozás](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ökológia és zöld technológiák

A természet és az ökológia számos érzékeny rendszerből áll, amelyekben az állatok és a természet kölcsönhatása kerül a középpontba. Fontos, hogy pontosan mérjük ezeket a rendszereket, és megfelelően reagáljunk, ha valami történik, például erdőtűz üt ki vagy csökken az állatállomány.

### Erdőgazdálkodás

Korábban tanultál a [megerősítéses tanulásról](../../8-Reinforcement/README.md) a leckékben. Nagyon hasznos lehet, amikor a természetben megfigyelhető mintázatokat szeretnénk előre jelezni. Különösen alkalmas olyan ökológiai problémák nyomon követésére, mint az erdőtüzek és az invazív fajok terjedése. Kanadában egy kutatócsoport megerősítéses tanulással épített modelleket az erdőtüzek dinamikájának leírására, műholdfelvételek alapján. Egy innovatív, „térben terjedő folyamatot (SSP)” alkalmazva az erdőtüzet úgy képzelték el, mint „a táj bármely pontján lévő ügynököt”. „A tűz az adott helyről, bármely időpontban észak, dél, kelet vagy nyugat felé terjedhet, illetve nem terjedhet tovább.

Ez a megközelítés megfordítja a szokásos megerősítéses tanulási felállást, mivel a megfelelő Markov-döntési folyamat (MDP) dinamikája az azonnali tűzterjedés ismert függvénye.” Az alábbi hivatkozáson többet is megtudhatsz a csoport által használt klasszikus algoritmusokról.
[Hivatkozás](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Az állatok mozgásának érzékelése

Bár a mélytanulás forradalmasította az állatok mozgásának vizuális követését (te magad is építhetsz [jegesmedve-követőt](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) itt), a klasszikus gépi tanulásnak továbbra is van helye ezen a területen.

A haszonállatok mozgását követő érzékelők és a dolgok internete is használ ilyen típusú képfeldolgozást, de az adatok előfeldolgozásához egyszerűbb gépi tanulási technikák is hasznosak. Ebben a tanulmányban például különböző osztályozó algoritmusokkal követték nyomon és elemezték a juhok testtartását. A 335. oldalon talán felismered az ROC-görbét.
[Hivatkozás](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energiagazdálkodás
  
Az [idősorok előrejelzéséről](../../7-TimeSeries/README.md)szóló leckéinkben az okos parkolóórák példájával szemléltettük, hogyan növelheti egy város bevételeit a kínálat és a kereslet megértése. Ez a cikk részletesen bemutatja, hogyan segített a klaszterezés, a regresszió és az idősorok előrejelzése együttesen az írországi jövőbeli energiafelhasználás megjóslásában, okosmérők adatai alapján.
[Hivatkozás](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Biztosítás

A biztosítási szektor szintén használ ML-t életképes pénzügyi és aktuáriusi modellek létrehozására és optimalizálására. 

### Volatilitáskezelés

A MetLife, egy életbiztosító, nyíltan bemutatja, hogyan elemzi és mérsékli a pénzügyi modelljeiben jelentkező volatilitást. Ebben a cikkben bináris és ordinális osztályozási vizualizációkat is találsz. Emellett előrejelzési vizualizációkat is megismerhetsz.
[Hivatkozás](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (archivált példány)

## 🎨 Művészet, kultúra és irodalom

A művészetek területén – például az újságírásban – számos érdekes probléma merül fel. Az álhírek felismerése komoly kihívás, hiszen bizonyítottan befolyásolja az emberek véleményét, sőt akár demokráciák bukásához is vezethet. A múzeumok is profitálhatnak az ML használatából: a műtárgyak közötti kapcsolatok feltárásától az erőforrás-tervezésig számos területen.

### Álhírek felismerése

Az álhírek felismerése napjaink médiájában macska-egér játékká vált. Ebben a cikkben a kutatók azt javasolják, hogy teszteljék a tanult ML-technikák közül többet ötvöző rendszert, majd vezessék be a legjobb modellt: „Ez a rendszer természetesnyelv-feldolgozással nyeri ki a jellemzőket az adatokból, majd ezeket a jellemzőket olyan gépi tanulási osztályozók tanítására használja, mint a naiv Bayes, a Support Vector Machine (SVM), a véletlen erdő (RF), a sztochasztikus gradienscsökkentés (SGD)és a logisztikus regresszió(LR)."
[Hivatkozás](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Ez a cikk azt mutatja be, hogy a különböző gépi tanulási területek ötvözése érdekes eredményekhez vezethet, amelyek segíthetnek megállítani az álhírek terjedését és az általuk okozott valós károkat. Ebben az esetben a COVID-kezelésekkel kapcsolatos, tömeges erőszakot kiváltó álhírek terjedése adta a kutatás kiindulópontját.

### ML a múzeumokban

A múzeumok az MI-forradalom küszöbén állnak: a technológia fejlődésével egyre könnyebbé válik a gyűjtemények katalogizálása és digitalizálása, valamint a műtárgyak közötti kapcsolatok feltárása. Az olyan projektek, mint a [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) segítenek feltárni az olyan nehezen hozzáférhető gyűjtemények titkait, mint a Vatikáni Levéltár. A múzeumok működése azonban az ML-modellekből is profitálhat.

A Chicagói Művészeti Intézet például olyan modelleket épített, amelyek előre jelzik, milyen kiállítások érdeklik a látogatókat, és mikor látogatják meg azokat. A cél minden egyes látogatás alkalmával személyre szabott és optimalizált látogatói élményt nyújtani. „A 2017-es pénzügyi évben a modell a látogatottságot és a belépések számát 1 százalékos pontossággal jelezte előre” – mondja Andrew Simnick, a Művészeti Intézet vezető alelnöke.
[Hivatkozás](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Vevőszegmentálás

A leghatékonyabb marketingstratégiák különböző csoportokba sorolva, eltérő módon célozzák meg a vásárlókat. A klaszterelemzés segíthet azonosítani a vásárlói csoportokat, hogy célzottabb marketinget lehessen alkalmazni. Tudj meg többet ebből a [marketinges klaszterelemzést bemutató áttekintésből](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Kihívás

Válassz egy másik ágazatot, amely profitálhat a tananyagban megismert technikák valamelyikéből, és derítsd ki, hogyan használja az ML-t.

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Áttekintés és önálló tanulás

A Wayfair adattudományi csapatának több érdekes videója is van arról, hogyan használják az ML-t a vállalatnál. Érdemes [megnézni](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Feladat

[ML-kincskeresés](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->