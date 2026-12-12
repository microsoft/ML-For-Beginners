# Doslov: Strojové učenie v reálnom svete


![Prehľad strojového učenia v reálnom svete vo forme sketchnote](../../../../translated_images/sk/ml-realworld.26ee274671615577.webp)
> Sketchnote vytvorila [Tomomi Imura](https://www.twitter.com/girlie_mac)

V tomto učebnom pláne ste sa naučili mnoho spôsobov, ako pripraviť údaje na trénovanie a vytvárať modely strojového učenia. Vytvorili ste sériu klasických modelov regresie, zhlukovania, klasifikácie, spracovania prirodzeného jazyka a časových radov. Gratulujeme! Teraz sa možno pýtate, na čo to všetko slúži... aké sú praktické využitia týchto modelov?

Hoci veľký záujem v priemysle vyvolala umelá inteligencia, ktorá zvyčajne využíva hlboké učenie, klasické modely strojového učenia majú stále hodnotné využitie. Niektoré z týchto aplikácií možno používate aj dnes! V tejto lekcii preskúmate, ako osem rôznych odvetví a odborných oblastí využíva tieto typy modelov, aby ich aplikácie boli výkonnejšie, spoľahlivejšie, inteligentnejšie a hodnotnejšie pre používateľov.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Financie

Finančný sektor ponúka mnoho príležitostí pre strojové učenie. Mnohé problémy v tejto oblasti sa dajú modelovať a riešiť pomocou ML.

### Odhaľovanie podvodov s kreditnými kartami

Už sme sa oboznámili s [zhlukovaním k-means](../../5-Clustering/2-K-Means/README.md) na začiatku kurzu, ale ako ho možno použiť na riešenie problémov súvisiacich s podvodmi s kreditnými kartami?

Zhlukovanie k-means sa hodí pri technike odhaľovania podvodov s kreditnými kartami, ktorá sa nazýva **odhaľovanie odľahlých hodnôt**. Odľahlé hodnoty alebo odchýlky v pozorovaniach v množine údajov nám môžu napovedať, či sa kreditná karta používa bežným spôsobom, alebo sa deje niečo nezvyčajné. Ako ukazuje článok v odkaze nižšie, údaje o kreditných kartách možno usporiadať pomocou algoritmu zhlukovania k-means a každú transakciu priradiť ku klastru podľa toho, nakoľko sa javí ako odľahlá. Potom možno vyhodnotiť najrizikovejšie klastre a rozlíšiť podvodné transakcie od legitímnych.
[Zdroj](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf)

### Správa majetku

Pri správe majetku jednotlivec alebo firma spravuje investície v mene svojich klientov. Ich úlohou je dlhodobo zachovať a zhodnocovať majetok, preto je nevyhnutné vyberať investície s dobrými výsledkami.

Jedným zo spôsobov, ako vyhodnotiť výkonnosť konkrétnej investície, je štatistická regresia. [Lineárna regresia](../../2-Regression/1-Tools/README.md) je užitočným nástrojom na pochopenie toho, ako si fond vedie v porovnaní s určitým referenčným ukazovateľom. Môžeme tiež zistiť, či sú výsledky regresie štatisticky významné alebo do akej miery by ovplyvnili investície klienta. Analýzu môžete ďalej rozšíriť pomocou viacnásobnej regresie, ktorá zohľadňuje ďalšie rizikové faktory. Príklad jej použitia pri konkrétnom fonde nájdete v článku nižšie, ktorý sa zaoberá hodnotením výkonnosti fondov pomocou regresie.
[Zdroj](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Vzdelávanie

Aj sektor vzdelávania je veľmi zaujímavou oblasťou, v ktorej možno uplatniť ML. Riešiť možno zaujímavé problémy, ako je odhaľovanie podvádzania pri testoch či písomných prácach alebo zmierňovanie zaujatosti, úmyselnej či neúmyselnej, pri opravovaní.

### Predpovedanie správania študentov

[Coursera](https://coursera.com), poskytovateľ online kurzov, má skvelý technický blog, v ktorom sa venuje mnohým technickým rozhodnutiam. V tejto prípadovej štúdii vykreslili regresnú priamku, aby preskúmali možnú súvislosť medzi nízkym skóre NPS (skóre čistých promotérov) a udržaním účastníkov kurzu alebo ich odchodom.
[Zdroj](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Zmierňovanie zaujatosti

[Grammarly](https://grammarly.com), asistent na písanie, ktorý kontroluje pravopisné a gramatické chyby, využíva pokročilé [systémy spracovania prirodzeného jazyka](../../6-NLP/README.md) vo svojich produktoch. Na svojom technickom blogu zverejnili zaujímavú prípadovú štúdiu o tom, ako riešili rodovú zaujatosť v strojovom učení, o ktorej ste sa učili v našej [úvodnej lekcii o spravodlivosti](../../1-Introduction/3-fairness/README.md).
[Zdroj](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Maloobchod

Maloobchodný sektor môže rozhodne profitovať z využitia ML, od vytvárania lepšej zákazníckej skúsenosti až po optimálne skladovanie zásob.

### Prispôsobenie zákazníckej skúsenosti

Pre spoločnosť Wayfair, ktorá predáva vybavenie domácnosti, napríklad nábytok, je zásadné pomáhať zákazníkom nájsť správne produkty podľa ich vkusu a potrieb. V tomto článku inžinieri spoločnosti opisujú, ako pomocou ML a NLP „zobrazujú zákazníkom tie správne výsledky“. Ich nástroj Query Intent Engine využíva extrakciu entít, trénovanie klasifikátorov, extrakciu aktív a názorov a označovanie sentimentu v recenziách zákazníkov. Ide o klasický príklad využitia NLP v online maloobchode.
[Zdroj](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Riadenie zásob

Inovatívne a pružné spoločnosti, ako je [StitchFix](https://stitchfix.com), služba, ktorá posiela oblečenie spotrebiteľom v balíkoch, sa pri odporúčaniach a riadení zásob vo veľkej miere spoliehajú na ML. Ich tímy stylistov v skutočnosti spolupracujú s tímami pre merchandising: „Jeden z našich dátových vedcov sa pohral s genetickým algoritmom a použil ho na oblečenie, aby predpovedal, aký kus oblečenia, ktorý dnes ešte neexistuje, by bol úspešný. Predstavili sme ho tímu pre merchandising a teraz ho môžu používať ako nástroj.“
[Zdroj](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Zdravotníctvo

Zdravotnícky sektor môže využiť ML na optimalizáciu výskumných úloh aj logistických problémov, napríklad opätovného prijímania pacientov alebo zastavenia šírenia chorôb.

### Riadenie klinických skúšaní

Toxicita v klinických skúšaniach predstavuje pre výrobcov liekov veľký problém. Aká miera toxicity je prijateľná? V tejto štúdii viedla analýza rôznych metód klinických skúšaní k vývoju nového prístupu na predpovedanie pravdepodobných výsledkov klinických skúšaní. Konkrétne sa im podarilo použiť náhodný les na vytvorenie [klasifikátora](../../4-Classification/README.md) schopného rozlišovať medzi skupinami liekov.
[Zdroj](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Riadenie opätovného prijímania pacientov

Nemocničná starostlivosť je nákladná, najmä ak musia byť pacienti opätovne prijatí. Tento článok opisuje spoločnosť, ktorá pomocou ML predpovedá pravdepodobnosť opätovného prijatia na základe algoritmov [zhlukovania](../../5-Clustering/README.md) . Tieto klastre pomáhajú analytikom „odhaľovať skupiny opätovne prijatých pacientov, ktoré môžu mať spoločnú príčinu“.
[Zdroj](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Riadenie chorôb

Nedávna pandémia jasne ukázala, ako môže strojové učenie pomáhať zastaviť šírenie chorôb. V tomto článku rozpoznáte použitie ARIMA, logistických kriviek, lineárnej regresie a SARIMA. „Táto práca sa pokúša vypočítať mieru šírenia tohto vírusu, a tým predpovedať počet úmrtí, uzdravení a potvrdených prípadov, aby nám pomohla lepšie sa pripraviť a prežiť.“
[Zdroj](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7979218/)

## 🌲 Ekológia a zelené technológie

Príroda a ekológia pozostávajú z mnohých citlivých systémov, v ktorých sa dostávajú do popredia vzájomné vzťahy medzi zvieratami a prírodou. Je dôležité vedieť tieto systémy presne merať a správne konať, ak sa niečo stane, napríklad vypukne lesný požiar alebo poklesne populácia zvierat.

### Správa lesov

Už ste sa učili o [posilňovanom učení](../../8-Reinforcement/README.md) v predchádzajúcich lekciách. Môže byť veľmi užitočné pri predpovedaní vzorcov v prírode. Možno ho použiť najmä na sledovanie ekologických problémov, ako sú lesné požiare a šírenie inváznych druhov. V Kanade skupina výskumníkov použila posilňované učenie na vytvorenie modelov dynamiky lesných požiarov zo satelitných snímok. Pomocou inovatívneho „priestorovo sa šíriaceho procesu (SSP)“ si lesný požiar predstavili ako „agenta v ľubovoľnej bunke krajiny“. „Medzi akcie, ktoré môže požiar v danej lokalite a v ľubovoľnom okamihu vykonať, patrí šírenie na sever, juh, východ alebo západ, prípadne nešírenie.“

Tento prístup obracia obvyklé usporiadanie posilňovaného učenia, pretože dynamika príslušného Markovovho rozhodovacieho procesu (MDP) je známa funkcia okamžitého šírenia lesného požiaru.“ Viac o klasických algoritmoch, ktoré táto skupina použila, sa dozviete v odkaze nižšie.
[Zdroj](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Snímanie pohybu zvierat

Hoci hlboké učenie prinieslo revolúciu vo vizuálnom sledovaní pohybu zvierat (vlastný sledovač ľadových medveďov [si môžete vytvoriť](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) tu), klasické ML má pri tejto úlohe stále svoje miesto.

Snímače na sledovanie pohybu hospodárskych zvierat a IoT využívajú tento typ vizuálneho spracovania, no na predspracovanie údajov sú užitočné aj základnejšie techniky ML. Napríklad v tomto článku sa pomocou rôznych klasifikačných algoritmov sledovali a analyzovali polohy oviec. Možno spoznáte ROC krivku na strane 335.
[Zdroj](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Riadenie energetiky
  
V našich lekciách o [predpovedaní časových radov](../../7-TimeSeries/README.md)sme uviedli príklad inteligentných parkovacích automatov, ktoré mestu prinášajú príjmy vďaka pochopeniu ponuky a dopytu. Tento článok podrobne opisuje, ako kombinácia zhlukovania, regresie a predpovedania časových radov pomohla predpovedať budúcu spotrebu energie v Írsku na základe inteligentných meračov.
[Zdroj](https://www-cdn.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Poisťovníctvo

Poisťovníctvo je ďalším sektorom, ktorý využíva ML na vytváranie a optimalizáciu vhodných finančných a poistno-matematických modelov. 

### Riadenie volatility

MetLife, poskytovateľ životného poistenia, otvorene opisuje, ako analyzuje a zmierňuje volatilitu vo svojich finančných modeloch. V tomto článku si všimnete vizualizácie binárnej a ordinálnej klasifikácie. Objavíte aj vizualizácie predpovedí.
[Zdroj](https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf)

## 🎨 Umenie, kultúra a literatúra

V umení, napríklad v žurnalistike, existuje mnoho zaujímavých problémov. Odhaľovanie falošných správ je veľkým problémom, pretože sa ukázalo, že ovplyvňujú názory ľudí a dokonca môžu zvrhnúť demokracie. Múzeá môžu využívať ML na rôzne účely, od hľadania súvislostí medzi artefaktmi až po plánovanie zdrojov.

### Odhaľovanie falošných správ

Odhaľovanie falošných správ sa v dnešných médiách zmenilo na hru na mačku a myš. V tomto článku výskumníci navrhujú otestovať systém, ktorý kombinuje niekoľko techník ML, o ktorých sme sa učili, a nasadiť najlepší model: „Tento systém využíva spracovanie prirodzeného jazyka na extrakciu príznakov z údajov a tie sa potom používajú na trénovanie klasifikátorov strojového učenia, ako sú Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)a Logistic Regression(LR)."
[Zdroj](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Tento článok ukazuje, ako možno kombináciou rôznych oblastí ML dosiahnuť zaujímavé výsledky, ktoré pomôžu zastaviť šírenie falošných správ a predísť skutočným škodám; v tomto prípade bol podnetom šíriaci sa internetovými fámami o liečbe COVID-u, ktoré vyvolali násilie davu.

### ML v múzeách

Múzeá stoja na prahu revolúcie umelej inteligencie: s pokrokom technológií je čoraz jednoduchšie katalogizovať a digitalizovať zbierky a hľadať súvislosti medzi artefaktmi. Projekty, ako je [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) , pomáhajú odhaľovať tajomstvá neprístupných zbierok, ako sú Vatikánske archívy. Z modelov ML však môže profitovať aj obchodná stránka múzeí.

Napríklad Art Institute of Chicago vytvoril modely na predpovedanie toho, čo zaujíma návštevníkov a kedy prídu na výstavy. Cieľom je vytvoriť pri každej návšteve individuálny a optimalizovaný zážitok. „Vo fiškálnom roku 2017 model predpovedal návštevnosť a počet vstupov s presnosťou na jedno percento,“ hovorí Andrew Simnick, senior viceprezident Art Institute.
[Zdroj](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentácia zákazníkov

Najúčinnejšie marketingové stratégie oslovujú zákazníkov rôznymi spôsobmi podľa rozličných skupín. Tento článok rozoberá využitie algoritmov zhlukovania na podporu diferencovaného marketingu. Diferencovaný marketing pomáha spoločnostiam zvyšovať povedomie o značke, oslovovať viac zákazníkov a zarábať viac.
[Zdroj](https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/)

## 🚀 Výzva

Identifikujte ďalší sektor, ktorý môže profitovať z niektorých techník, ktoré ste sa naučili v tomto učebnom pláne, a zistite, ako využíva ML.

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Zopakujte si a samostatne študujte

Dátový vedecký tím spoločnosti Wayfair vytvoril niekoľko zaujímavých videí o tom, ako vo firme využívajú ML. Oplatí sa [pozrieť si ich](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Zadanie

[Pátracia výprava za ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->