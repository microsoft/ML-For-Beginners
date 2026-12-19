# Postskriptum: Strojové učení v reálném světě


![Shrnutí strojového učení v reálném světě ve formě sketchnotu](../../../../translated_images/cs/ml-realworld.26ee274671615577.webp)
> Sketchnote od [Tomomi Imura](https://www.twitter.com/girlie_mac)

V tomto kurikulu jste se naučili mnoho způsobů, jak připravit data pro trénování a vytvářet modely strojového učení. Sestavili jste řadu klasických modelů regrese, shlukování, klasifikace, zpracování přirozeného jazyka a časových řad. Gratulujeme! Teď vás možná napadá, k čemu to všechno je... Jaké jsou praktické aplikace těchto modelů?

Ačkoli se v průmyslu těší velkému zájmu umělá inteligence, která obvykle využívá hluboké učení, klasické modely strojového učení mají stále řadu cenných uplatnění. Některé z těchto aplikací možná používáte už dnes! V této lekci prozkoumáte, jak osm různých odvětví a oborů využívá tyto typy modelů, aby jejich aplikace byly výkonnější, spolehlivější, inteligentnější a pro uživatele přínosnější.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finance

Finanční sektor nabízí mnoho příležitostí pro strojové učení. Řadu problémů v této oblasti lze modelovat a řešit pomocí ML.

### Odhalování podvodů s kreditními kartami

V průběhu kurzu jsme se seznámili s metodou [shlukování k-means](../../5-Clustering/2-K-Means/README.md) , ale jak ji lze použít k řešení problémů souvisejících s podvody s kreditními kartami?

Shlukování k-means se uplatňuje při technice odhalování podvodů s kreditními kartami zvané **detekce odlehlých hodnot**. Odlehlé hodnoty neboli odchylky v pozorováních v rámci souboru dat nám mohou napovědět, zda se kreditní karta používá běžným způsobem, nebo zda se děje něco neobvyklého. Jak ukazuje níže odkazovaný článek, data o kreditních kartách můžete roztřídit pomocí algoritmu shlukování k-means a každou transakci přiřadit do shluku podle toho, nakolik se jeví jako odlehlá. Poté můžete vyhodnotit nejrizikovější shluky a rozlišit podvodné transakce od legitimních.
[Odkaz](https://ijariie.com/manuscript/4783)

### Správa majetku

Při správě majetku spravuje jednotlivec nebo firma investice jménem svých klientů. Jejich úkolem je dlouhodobě zachovávat a zhodnocovat majetek, proto je nezbytné vybírat výkonné investice.

Výkonnost konkrétní investice lze posoudit například pomocí statistické regrese. [Lineární regrese](../../2-Regression/1-Tools/README.md) je cenným nástrojem pro pochopení toho, jak si fond vede ve srovnání s určitým referenčním ukazatelem. Můžeme také zjistit, zda jsou výsledky regrese statisticky významné, případně jaký vliv by měly na investice klienta. Analýzu můžete dále rozšířit pomocí vícenásobné regrese, která zohlední další rizikové faktory. Příklad jejího použití u konkrétního fondu najdete v níže uvedeném článku o hodnocení výkonnosti fondů pomocí regrese.
[Odkaz](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Vzdělávání

Oblast vzdělávání je také velmi zajímavým prostorem pro uplatnění ML. Nabízí řadu zajímavých problémů k řešení, například odhalování podvádění při testech nebo psaní esejí či řešení zkreslení, ať už záměrného, nebo neúmyslného, při hodnocení.

### Předvídání chování studentů

[Coursera](https://www.coursera.org/), poskytovatel online kurzů, má skvělý technický blog, kde rozebírá řadu technických rozhodnutí. V této případové studii vykreslili regresní přímku, aby prozkoumali možnou souvislost mezi nízkým NPS (Net Promoter Score) a tím, zda studenti v kurzu pokračují, nebo z něj odcházejí.
[Odkaz](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Omezování zkreslení

[Grammarly](https://grammarly.com), nástroj pro psaní, který kontroluje pravopisné a gramatické chyby, využívá ve svých produktech pokročilé [systémy zpracování přirozeného jazyka](../../6-NLP/README.md) . Na svém technickém blogu zveřejnili zajímavou případovou studii o tom, jak řešili genderové zkreslení ve strojovém učení, o kterém jste se učili v naší [úvodní lekci o spravedlivosti](../../1-Introduction/3-fairness/README.md).
[Odkaz](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Maloobchod

Maloobchodní sektor může ze strojového učení rozhodně těžit, ať už jde o vytváření lepší zákaznické cesty, nebo o optimální skladování zásob.

### Personalizace zákaznické cesty

Pro společnost Wayfair, která prodává vybavení do domácnosti, například nábytek, je zásadní pomáhat zákazníkům najít produkty odpovídající jejich vkusu a potřebám. V tomto článku její inženýři popisují, jak pomocí ML a NLP „zákazníkům zobrazují ty správné výsledky“. Jejich nástroj Query Intent Engine konkrétně využívá extrakci entit, trénování klasifikátorů, extrakci vlastností a názorů a označování sentimentu v zákaznických recenzích. Jde o klasický příklad fungování NLP v online maloobchodě.
[Odkaz](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Řízení zásob

Inovativní a flexibilní společnosti, jako je [StitchFix](https://stitchfix.com), služba, která zasílá oblečení spotřebitelům v krabici, se při doporučování i řízení zásob ve velké míře spoléhají na ML. Jejich stylistické týmy úzce spolupracují s týmy prodeje zboží: „Jeden z našich datových vědců si pohrál s genetickým algoritmem a použil ho na oblečení, aby předpověděl, jaký nový kus oděvu by se mohl osvědčit. Předali jsme to týmu prodeje zboží a ten to teď může používat jako nástroj.“
[Odkaz](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Zdravotnictví

Zdravotnictví může využívat ML k optimalizaci výzkumných úkolů i logistických problémů, jako je opětovné přijímání pacientů nebo předcházení šíření nemocí.

### Řízení klinických studií

Toxicita v klinických studiích je pro výrobce léčiv velkým problémem. Jaká míra toxicity je přijatelná? V této studii vedla analýza různých metod klinických studií k vytvoření nového přístupu pro předpovídání pravděpodobnosti výsledků klinických studií. Konkrétně dokázali pomocí náhodného lesa vytvořit [klasifikátor](../../4-Classification/README.md) schopný rozlišovat mezi skupinami léčiv.
[Odkaz](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Řízení opětovného přijímání pacientů

Péče v nemocnicích je nákladná, zejména když musí být pacienti znovu přijati. Tento článek popisuje společnost, která pomocí ML předpovídá pravděpodobnost opětovného přijetí na základě algoritmů [shlukování](../../5-Clustering/README.md) . Tyto shluky pomáhají analytikům „odhalit skupiny opětovně přijatých pacientů, u nichž může být příčina společná“.
[Odkaz](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Řízení nemocí

Během pandemie COVID-19 vědci porovnávali modely SIR, lineární regrese, logistické funkce a ARIMA, aby předpovídali počty případů.
[Odkaz](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekologie a zelené technologie

Příroda a ekologie zahrnují řadu citlivých systémů, v nichž se dostává do popředí vzájemné působení zvířat a přírody. Je důležité umět tyto systémy přesně měřit a vhodně reagovat, pokud se něco stane, například vypukne lesní požár nebo klesne početnost živočišné populace.

### Správa lesů

V předchozích lekcích jste se seznámili s [posilovaným učením](../../8-Reinforcement/README.md) . Může být velmi užitečné při předpovídání vzorců v přírodě. Lze jej využít zejména ke sledování ekologických problémů, jako jsou lesní požáry a šíření invazních druhů. V Kanadě použila skupina výzkumníků posilované učení k vytvoření modelů dynamiky lesních požárů ze satelitních snímků. Pomocí inovativního „prostorově se šířícího procesu (SSP)“ si představili lesní požár jako „agenta nacházejícího se v libovolné buňce krajiny“. „Množina akcí, které může požár v daném místě a čase provést, zahrnuje šíření na sever, jih, východ či západ, případně nešíření.“

Tento přístup obrací obvyklé uspořádání posilovaného učení, protože dynamika odpovídajícího Markovova rozhodovacího procesu (MDP) je známou funkcí okamžitého šíření lesního požáru.“ Více o klasických algoritmech, které tato skupina použila, se dozvíte na níže uvedeném odkazu.
[Odkaz](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Snímání pohybu zvířat

Přestože hluboké učení způsobilo revoluci ve vizuálním sledování pohybu zvířat (můžete si vytvořit vlastní [sledovací zařízení pro lední medvědy](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) zde), klasické ML má při tomto úkolu stále své místo.

Senzory pro sledování pohybu hospodářských zvířat a IoT využívají tento typ vizuálního zpracování, ale k předzpracování dat se hodí i základnější techniky ML. Například v tomto článku byly pomocí různých klasifikačních algoritmů sledovány a analyzovány polohy ovcí. Možná poznáte ROC křivku na straně 335.
[Odkaz](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Řízení spotřeby energie
  
V našich lekcích o [předpovídání časových řad](../../7-TimeSeries/README.md)jsme zmínili chytré parkovací automaty, které městu generují příjmy na základě pochopení nabídky a poptávky. Tento článek podrobně popisuje, jak kombinace shlukování, regrese a předpovídání časových řad pomohla předpovědět budoucí spotřebu energie v Irsku na základě údajů z chytrých měřičů.
[Odkaz](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Pojišťovnictví

Pojišťovnictví je dalším odvětvím, které využívá ML k sestavování a optimalizaci životaschopných finančních a pojistněmatematických modelů. 

### Řízení volatility

Poskytovatel životního pojištění MetLife otevřeně popisuje, jak ve svých finančních modelech analyzuje a zmírňuje volatilitu. V tomto článku si všimnete vizualizací binární a ordinální klasifikace. Objevíte také vizualizace předpovědí.
[Odkaz](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (archivovaná kopie)

## 🎨 Umění, kultura a literatura

V umění, například v žurnalistice, existuje řada zajímavých problémů. Odhalování falešných zpráv představuje zásadní problém, protože se prokázalo, že ovlivňují názory lidí a mohou dokonce svrhnout demokracie. Muzea mohou ML využít v mnoha oblastech, od hledání souvislostí mezi artefakty až po plánování zdrojů.

### Odhalování falešných zpráv

Odhalování falešných zpráv se v dnešních médiích stalo hrou na kočku a myš. V tomto článku výzkumníci navrhují otestovat systém kombinující několik technik ML, které jsme studovali, a nasadit nejlepší model: „Tento systém využívá zpracování přirozeného jazyka k extrakci příznaků z dat a tyto příznaky se pak používají k trénování klasifikátorů strojového učení, jako jsou Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)a Logistic Regression(LR)."
[Odkaz](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Tento článek ukazuje, že kombinace různých oblastí ML může přinést zajímavé výsledky, které pomohou zabránit šíření falešných zpráv a skutečným škodám. V tomto případě bylo podnětem šíření fám o léčbě COVID-19, které vyvolaly násilí davu.

### ML v muzeích

Muzea stojí na prahu revoluce v oblasti umělé inteligence: s rozvojem technologií je snazší katalogizovat a digitalizovat sbírky i hledat souvislosti mezi artefakty. Projekty jako [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) pomáhají odhalovat tajemství nepřístupných sbírek, jako jsou Vatikánské archivy. Modely ML však přinášejí výhody i v obchodní oblasti muzeí.

Například Art Institute of Chicago vytvořil modely pro předpovídání toho, co návštěvníky zajímá a kdy navštíví výstavy. Cílem je při každé návštěvě muzea vytvořit individuální a optimalizovaný zážitek. „Ve fiskálním roce 2017 model předpověděl návštěvnost a počet vstupů s přesností do 1 %, říká Andrew Simnick, senior viceprezident Art Institute.“
[Odkaz](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentace zákazníků

Nejúčinnější marketingové strategie oslovují zákazníky různými způsoby podle různých skupin. Analýza shluků může pomoci určit skupiny zákazníků, na které lze marketing lépe cílit. Více se dozvíte v tomto [přehledu analýzy shluků v marketingu](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Výzva

Určete další odvětví, které může těžit z některých technik, jež jste se v tomto kurikulu naučili, a zjistěte, jak využívá ML.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Opakování a samostudium

Tým datové vědy společnosti Wayfair vytvořil několik zajímavých videí o tom, jak ve firmě využívají ML. Stojí za to [se na ně podívat](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Úkol

[Honba za ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->