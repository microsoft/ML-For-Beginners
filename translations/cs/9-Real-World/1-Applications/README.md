# Doslov: Strojové učení v praxi


![Shrnutí strojového učení v praxi ve formě sketchnotu](../../../../translated_images/cs/ml-realworld.26ee274671615577.webp)
> Sketchnot vytvořila [Tomomi Imura](https://www.twitter.com/girlie_mac)

V tomto kurikulu jste se naučili mnoho způsobů, jak připravit data pro trénování a vytvářet modely strojového učení. Vytvořili jste řadu klasických modelů pro regresi, shlukování, klasifikaci, zpracování přirozeného jazyka a časové řady. Gratulujeme! Možná si teď kladete otázku, k čemu to všechno je… Jaké jsou skutečné aplikace těchto modelů v praxi?

Ačkoli v průmyslu vzbudila velký zájem umělá inteligence, která obvykle využívá hluboké učení, klasické modely strojového učení mají stále mnoho užitečných aplikací. Některé z nich možná využíváte už dnes! V této lekci se podíváte na to, jak osm různých odvětví a odborných oblastí používá tyto typy modelů, aby jejich aplikace byly výkonnější, spolehlivější, inteligentnější a pro uživatele přínosnější.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finance

Finanční sektor nabízí mnoho příležitostí pro strojové učení. Mnoho problémů v této oblasti lze modelovat a řešit pomocí ML.

### Odhalování podvodů s platebními kartami

V kurzu jsme se už naučili [shlukování k-means](../../5-Clustering/2-K-Means/README.md) — jak ho ale lze využít při řešení problémů souvisejících s podvody s platebními kartami?

Shlukování k-means se hodí při technice odhalování podvodů s platebními kartami, které se říká **detekce odlehlých hodnot**. Odlehlé hodnoty neboli odchylky v pozorováních souboru dat nám mohou napovědět, zda se platební karta používá běžným způsobem, nebo zda se děje něco neobvyklého. Jak ukazuje níže odkazovaný článek, data o platebních kartách lze roztřídit pomocí algoritmu shlukování k-means a každou transakci přiřadit ke shluku podle toho, nakolik se jeví jako odlehlá. Poté lze vyhodnotit nejrizikovější shluky a určit, zda obsahují podvodné, nebo legitimní transakce.
[Odkaz](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf)

### Správa majetku

Při správě majetku spravuje jednotlivec nebo firma investice jménem svých klientů. Jejich úkolem je dlouhodobě zachovávat a zhodnocovat majetek, proto je nezbytné vybírat investice s dobrými výsledky.

Jedním ze způsobů, jak vyhodnotit výkonnost konkrétní investice, je statistická regrese. [Lineární regrese](../../2-Regression/1-Tools/README.md) je užitečný nástroj k pochopení toho, jak si fond vede ve srovnání s určitým referenčním ukazatelem. Můžeme také zjistit, zda jsou výsledky regrese statisticky významné a jaký dopad by mohly mít na investice klienta. Analýzu lze dále rozšířit pomocí vícenásobné regrese, která zohledňuje další rizikové faktory. Příklad použití této metody při hodnocení výkonnosti konkrétního fondu najdete v níže uvedeném článku.
[Odkaz](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Vzdělávání

Vzdělávání je také velmi zajímavou oblastí, v níž lze využít ML. Je zde řada zajímavých problémů, například odhalování podvádění u testů nebo esejí či řešení úmyslného i neúmyslného zkreslení při hodnocení.

### Předpovídání chování studentů

[Coursera](https://coursera.com), poskytovatel bezplatných online kurzů, má skvělý technický blog, kde se věnuje mnoha technickým rozhodnutím. V této případové studii vykreslili regresní přímku, aby prozkoumali možnou souvislost mezi nízkým skóre NPS (čisté skóre doporučení) a dokončením kurzu, případně jeho předčasným opuštěním.
[Odkaz](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Zmírňování zkreslení

[Grammarly](https://grammarly.com), asistent pro psaní, který kontroluje pravopisné a gramatické chyby, používá pokročilé [systémy zpracování přirozeného jazyka](../../6-NLP/README.md) ve všech svých produktech. Na svém technickém blogu zveřejnili zajímavou případovou studii o tom, jak řešili genderové zkreslení ve strojovém učení, o kterém jste se učili v naší [úvodní lekci o férovosti](../../1-Introduction/3-fairness/README.md).
[Odkaz](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Maloobchod

Maloobchodní sektor může z využití ML rozhodně těžit, ať už jde o zlepšení zákaznické cesty, nebo o optimální skladování zásob.

### Personalizace zákaznické cesty

Pro společnost Wayfair, která prodává vybavení do domácnosti, například nábytek, je zásadní pomáhat zákazníkům najít produkty odpovídající jejich vkusu a potřebám. V tomto článku inženýři společnosti popisují, jak používají ML a NLP k tomu, aby „zákazníkům zobrazili ty správné výsledky“. Jejich nástroj Query Intent Engine využívá extrakci entit, trénování klasifikátorů, extrakci aspektů a názorů i označování sentimentu v zákaznických recenzích. Jde o klasický příklad využití NLP v online maloobchodě.
[Odkaz](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Správa zásob

Inovativní a pružné společnosti, jako je [StitchFix](https://stitchfix.com), služba, která zákazníkům zasílá krabice s oblečením, se při doporučování a správě zásob ve velké míře spoléhají na ML. Jejich stylistické a merchandisingové týmy spolupracují; jak sami říkají: „Jeden z našich datových vědců experimentoval s genetickým algoritmem a aplikoval ho na oblečení, aby předpověděl, jaký kus oděvu, který dnes ještě neexistuje, by mohl být úspěšný. Předali jsme to týmu merchandisingu a ten to teď může používat jako nástroj.“
[Odkaz](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Zdravotnictví

Zdravotnictví může využívat ML k optimalizaci výzkumných úkolů i logistických problémů, například opětovného přijímání pacientů nebo zastavení šíření nemocí.

### Řízení klinických studií

Toxicita v klinických studiích je pro výrobce léčiv závažným problémem. Jaká míra toxicity je přijatelná? Analýza různých metod klinických studií v této studii vedla k vytvoření nového přístupu k předpovídání pravděpodobnosti výsledků klinických studií. Konkrétně se podařilo pomocí náhodných lesů vytvořit [klasifikátor](../../4-Classification/README.md) schopný rozlišovat mezi skupinami léčiv.
[Odkaz](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Řízení opětovného přijímání pacientů do nemocnice

Nemocniční péče je nákladná, zvláště když musí být pacienti znovu přijati. Tento článek pojednává o společnosti, která pomocí algoritmů [shlukování](../../5-Clustering/README.md) předpovídá pravděpodobnost opětovného přijetí. Tyto shluky pomáhají analytikům „odhalovat skupiny opětovně přijatých pacientů, které mohou mít společnou příčinu“.
[Odkaz](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Řízení nemocí

Nedávná pandemie výrazně upozornila na to, jak může strojové učení pomáhat zastavit šíření nemocí. V tomto článku rozpoznáte využití ARIMA, logistických křivek, lineární regrese a SARIMA. „Cílem této práce je vypočítat rychlost šíření tohoto viru a předpovědět tak počet úmrtí, uzdravení a potvrzených případů, aby nám to pomohlo lépe se připravit a přežít.“
[Odkaz](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7979218/)

## 🌲 Ekologie a zelené technologie

Příroda a ekologie zahrnují mnoho citlivých systémů, v nichž se prolínají vztahy mezi zvířaty a přírodou. Je důležité tyto systémy přesně měřit a vhodně reagovat, když se něco stane, například vypukne lesní požár nebo poklesne početnost zvířecí populace.

### Správa lesů

V předchozích lekcích jste se seznámili s [posilovaným učením](../../8-Reinforcement/README.md) . Může být velmi užitečné při předpovídání přírodních jevů. Lze ho například využít ke sledování ekologických problémů, jako jsou lesní požáry a šíření invazních druhů. V Kanadě skupina výzkumníků využila posilované učení k vytvoření modelů dynamiky lesních požárů ze satelitních snímků. Pomocí inovativního „procesu prostorového šíření (SSP)“ si představili lesní požár jako „agenta v libovolné buňce krajiny“. „Mezi akce, které může požár v daném místě a čase provést, patří šíření na sever, jih, východ či západ, případně další nešíření.“

Tento přístup obrací obvyklé nastavení posilovaného učení, protože dynamika odpovídajícího Markovova rozhodovacího procesu (MDP) je známou funkcí okamžitého šíření lesního požáru.“ Více o klasických algoritmech, které tato skupina použila, se dozvíte na níže uvedeném odkazu.
[Odkaz](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Snímání pohybu zvířat

Hluboké učení sice způsobilo revoluci ve vizuálním sledování pohybu zvířat, (ale vlastní [sledovač ledních medvědů](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) si můžete vytvořit), přesto má klasické ML v této oblasti stále své místo.

Senzory pro sledování pohybu hospodářských zvířat a IoT využívají tento typ vizuálního zpracování, ale k předzpracování dat se hodí i základnější techniky ML. Například v tomto článku byly pomocí různých klasifikačních algoritmů sledovány a analyzovány polohy ovcí. Možná poznáte křivku ROC na straně 335.
[Odkaz](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Hospodaření s energií
  
V našich lekcích o [předpovídání časových řad](../../7-TimeSeries/README.md)jsme se zmínili o konceptu chytrých parkovacích automatů, které mohou městu přinášet příjmy na základě pochopení nabídky a poptávky. Tento článek podrobně popisuje, jak kombinace shlukování, regrese a předpovídání časových řad pomohla předpovědět budoucí spotřebu energie v Irsku na základě údajů z chytrých měřičů.
[Odkaz](https://www-cdn.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Pojišťovnictví

Pojišťovnictví je dalším odvětvím, které využívá ML k tvorbě a optimalizaci životaschopných finančních a pojistněmatematických modelů. 

### Řízení volatility

Životní pojišťovna MetLife otevřeně popisuje způsob, jakým ve svých finančních modelech analyzuje a zmírňuje volatilitu. V tomto článku si všimnete vizualizací binární a ordinální klasifikace. Objevíte také vizualizace předpovědí.
[Odkaz](https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf)

## 🎨 Umění, kultura a literatura

V umění, například v žurnalistice, existuje mnoho zajímavých problémů. Odhalování falešných zpráv je zásadní problém, protože se prokázalo, že ovlivňují názory lidí a dokonce mohou svrhnout demokracie. Muzea mohou ML využívat v mnoha oblastech, od hledání souvislostí mezi artefakty až po plánování zdrojů.

### Odhalování falešných zpráv

Odhalování falešných zpráv se v dnešních médiích stalo hrou na kočku a myš. V tomto článku výzkumníci navrhují otestovat systém kombinující několik technik ML, které jsme studovali, a nasadit nejlepší model: „Tento systém využívá zpracování přirozeného jazyka k extrakci příznaků z dat. Tyto příznaky se pak používají k trénování klasifikátorů strojového učení, jako jsou Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)a Logistic Regression(LR)."
[Odkaz](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Tento článek ukazuje, jak kombinováním různých oblastí ML dosáhnout zajímavých výsledků, které mohou pomoci zastavit šíření falešných zpráv a předcházet skutečným škodám. V tomto případě podnítil výzkum nárůst fám o léčbě COVID, které vyvolaly násilí davů.

### ML v muzeích

Muzea stojí na prahu revoluce v oblasti umělé inteligence, při níž je díky technologickému pokroku stále snazší katalogizovat a digitalizovat sbírky i hledat souvislosti mezi artefakty. Projekty jako [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) pomáhají odhalovat tajemství nepřístupných sbírek, jako jsou vatikánské archivy. Modely ML však přinášejí užitek i z hlediska provozu muzeí.

Například Art Institute of Chicago vytvořil modely, které předpovídají, co návštěvníky zajímá a kdy přijdou na výstavy. Cílem je při každé návštěvě muzea vytvářet individuální a optimální zážitky. „Ve fiskálním roce 2017 model předpověděl návštěvnost a příjmy ze vstupného s přesností na 1 procento,“ říká Andrew Simnick, senior viceprezident Art Institute.
[Odkaz](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentace zákazníků

Nejúčinnější marketingové strategie oslovují různé zákazníky různými způsoby podle jejich zařazení do skupin. Tento článek popisuje využití algoritmů shlukování na podporu diferencovaného marketingu. Ten pomáhá společnostem zlepšit povědomí o značce, oslovit více zákazníků a zvýšit zisky.
[Odkaz](https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/)

## 🚀 Výzva

Určete další odvětví, které může těžit z některých technik, jež jste se v tomto kurikulu naučili, a zjistěte, jak využívá ML.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Opakování a samostudium

Datový tým společnosti Wayfair vytvořil několik zajímavých videí o tom, jak ve firmě používají ML. Určitě stojí za to [se na ně podívat](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Zadání

[Honba za poklady v oblasti ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->