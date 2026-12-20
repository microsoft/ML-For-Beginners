# Doslov: Strojové učenie v skutočnom svete


![Zhrnutie strojového učenia v skutočnom svete vo forme sketchnote](../../../../translated_images/sk/ml-realworld.26ee274671615577.webp)
> Sketchnote vytvorila [Tomomi Imura](https://www.twitter.com/girlie_mac)

V tomto učebnom programe ste sa naučili mnoho spôsobov, ako pripraviť údaje na trénovanie a vytvárať modely strojového učenia. Vytvorili ste sériu klasických modelov regresie, zhlukovania, klasifikácie, spracovania prirodzeného jazyka a časových radov. Blahoželáme! Teraz vás možno zaujíma, na čo to všetko slúži... aké sú skutočné aplikácie týchto modelov?

Hoci záujem priemyslu vzbudila najmä umelá inteligencia, ktorá zvyčajne využíva hlboké učenie, klasické modely strojového učenia majú stále hodnotné využitie. Niektoré z týchto aplikácií možno používate aj dnes! V tejto lekcii preskúmate, ako osem rôznych odvetví a odborných oblastí využíva tieto typy modelov na to, aby ich aplikácie boli výkonnejšie, spoľahlivejšie, inteligentnejšie a užitočnejšie pre používateľov.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Financie

Finančný sektor ponúka mnoho možností využitia strojového učenia. Mnohé problémy v tejto oblasti sa dajú modelovať a riešiť pomocou ML.

### Detekcia podvodov s kreditnými kartami

Už sme sa učili o [zhlukovaní k-means](../../5-Clustering/2-K-Means/README.md) v predchádzajúcej časti kurzu, ale ako ho možno použiť pri riešení problémov súvisiacich s podvodmi s kreditnými kartami?

Zhlukovanie k-means sa hodí pri technike detekcie podvodov s kreditnými kartami nazývanej **detekcia odľahlých hodnôt**. Odľahlé hodnoty alebo odchýlky v pozorovaniach súboru údajov nám môžu napovedať, či sa kreditná karta používa bežným spôsobom alebo či sa deje niečo nezvyčajné. Ako ukazuje nižšie uvedená práca, údaje o kreditných kartách možno usporiadať pomocou algoritmu zhlukovania k-means a každú transakciu priradiť do zhluku podľa toho, nakoľko sa javí ako odľahlá. Potom možno vyhodnotiť najrizikovejšie zhluky a rozlíšiť podvodné transakcie od legitímnych.
[Zdroj](https://ijariie.com/manuscript/4783)

### Správa majetku

Pri správe majetku spravuje jednotlivec alebo firma investície v mene svojich klientov. Ich úlohou je dlhodobo udržiavať a zvyšovať majetok, preto je nevyhnutné vyberať výkonné investície.

Jedným zo spôsobov, ako vyhodnotiť výkonnosť konkrétnej investície, je štatistická regresia. [Lineárna regresia](../../2-Regression/1-Tools/README.md) je cenným nástrojom na pochopenie toho, ako si fond vedie v porovnaní s určitým referenčným ukazovateľom. Môžeme tiež zistiť, či sú výsledky regresie štatisticky významné, prípadne do akej miery by ovplyvnili investície klienta. Analýzu možno ďalej rozšíriť pomocou viacnásobnej regresie, ktorá zohľadňuje ďalšie rizikové faktory. Príklad použitia tejto metódy pri konkrétnom fonde nájdete v nižšie uvedenej práci o hodnotení výkonnosti fondu pomocou regresie.
[Zdroj](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Vzdelávanie

Vzdelávanie je tiež veľmi zaujímavou oblasťou, v ktorej možno uplatniť ML. Riešiť možno zaujímavé problémy, napríklad odhaľovanie podvádzania pri testoch alebo v esejach či predchádzanie zaujatosti, neúmyselnej aj úmyselnej, pri opravovaní.

### Predpovedanie správania študentov

[Coursera](https://www.coursera.org/), poskytovateľ online otvorených kurzov, má skvelý technický blog, v ktorom rozoberá mnohé technické rozhodnutia. V tejto prípadovej štúdii zostrojili regresnú priamku, aby preskúmali prípadnú súvislosť medzi nízkym NPS (skóre čistého odporúčania) a zotrvaním v kurze alebo jeho opustením.
[Zdroj](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Zmierňovanie zaujatosti

[Grammarly](https://grammarly.com), asistent na písanie, ktorý kontroluje pravopisné a gramatické chyby, používa pokročilé [systémy spracovania prirodzeného jazyka](../../6-NLP/README.md) vo všetkých svojich produktoch. Na svojom technickom blogu zverejnili zaujímavú prípadovú štúdiu o tom, ako riešili rodovú zaujatosť v strojovom učení, o ktorej ste sa učili v našej [úvodnej lekcii o férovosti](../../1-Introduction/3-fairness/README.md).
[Zdroj](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Maloobchod

Maloobchodný sektor môže zo strojového učenia určite profitovať, či už ide o vytvorenie lepšej zákazníckej cesty, alebo o optimálne riadenie zásob.

### Prispôsobenie zákazníckej cesty

Pre spoločnosť Wayfair, ktorá predáva potreby do domácnosti, napríklad nábytok, je zásadné pomáhať zákazníkom nájsť produkty zodpovedajúce ich vkusu a potrebám. V tomto článku inžinieri spoločnosti opisujú, ako pomocou ML a NLP „zobrazujú zákazníkom tie správne výsledky“. Ich nástroj Query Intent Engine využíva extrakciu entít, trénovanie klasifikátorov, extrakciu atribútov a názorov a označovanie sentimentu v zákazníckych recenziách. Ide o klasický príklad využitia NLP v online maloobchode.
[Zdroj](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Riadenie zásob

Inovatívne a flexibilné spoločnosti, ako je [StitchFix](https://stitchfix.com), služba, ktorá posiela oblečenie spotrebiteľom v krabici, sa pri odporúčaniach a riadení zásob vo veľkej miere spoliehajú na ML. Ich stylistické tímy v skutočnosti spolupracujú s tímami pre merchandising: „Jeden z našich dátových vedcov experimentoval s genetickým algoritmom a použil ho na oblečenie, aby predpovedal, aký kus oblečenia, ktorý dnes ešte neexistuje, by bol úspešný. Predstavili sme to tímu pre merchandising a teraz to môžu využívať ako nástroj.“
[Zdroj](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Zdravotníctvo

Zdravotnícky sektor môže využívať ML na optimalizáciu výskumných úloh, ako aj logistických problémov, napríklad opätovného prijímania pacientov do nemocníc či zastavenia šírenia chorôb.

### Riadenie klinických skúšaní

Toxicita v klinických skúšaniach predstavuje pre výrobcov liekov veľký problém. Aká miera toxicity je prijateľná? Analýza rôznych metód klinických skúšaní v tejto štúdii viedla k vývoju nového prístupu na predpovedanie pravdepodobnosti výsledkov klinických skúšaní. Konkrétne sa im podarilo použiť náhodný les na vytvorenie [klasifikátora](../../4-Classification/README.md) schopného rozlišovať medzi skupinami liekov.
[Zdroj](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Riadenie opätovného prijímania pacientov do nemocníc

Nemocničná starostlivosť je nákladná, najmä keď musia byť pacienti opätovne prijatí. Táto práca opisuje spoločnosť, ktorá pomocou ML predpovedá pravdepodobnosť opätovného prijatia s využitím algoritmov [zhlukovania](../../5-Clustering/README.md) . Tieto zhluky pomáhajú analytikom „objavovať skupiny opätovných prijatí, ktoré môžu mať spoločnú príčinu“.
[Zdroj](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Riadenie chorôb

Počas pandémie COVID-19 výskumníci porovnávali modely SIR, lineárnej regresie, logistickej funkcie a ARIMA na predpovedanie počtu prípadov.
[Zdroj](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekológia a zelené technológie

Príroda a ekológia zahŕňajú mnoho citlivých systémov, v ktorých sa prelínajú vzťahy medzi živočíchmi a prírodou. Je dôležité vedieť tieto systémy presne merať a primerane konať, ak sa niečo stane, napríklad lesný požiar alebo pokles populácie živočíchov.

### Správa lesov

Učili ste sa o [posilňovanom učení](../../8-Reinforcement/README.md) v predchádzajúcich lekciách. Môže byť veľmi užitočné pri predpovedaní vzorcov v prírode. Dá sa použiť najmä na sledovanie ekologických problémov, ako sú lesné požiare a šírenie inváznych druhov. V Kanade skupina výskumníkov použila posilňované učenie na vytvorenie modelov dynamiky lesných požiarov zo satelitných snímok. Pomocou inovatívneho „procesu priestorového šírenia (SSP)“ si lesný požiar predstavili ako „agenta v ľubovoľnej bunke krajiny“. „Medzi akcie, ktoré môže požiar vykonať z určitého miesta v ľubovoľnom okamihu, patrí šírenie na sever, juh, východ alebo západ, prípadne nešírenie.“

Tento prístup obracia obvyklé nastavenie posilňovaného učenia, pretože dynamika príslušného Markovovho rozhodovacieho procesu (MDP) je známa funkcia okamžitého šírenia lesného požiaru.“ Viac o klasických algoritmoch, ktoré táto skupina použila, sa dozviete na nižšie uvedenom odkaze.
[Zdroj](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Snímanie pohybu zvierat

Hoci hlboké učenie prinieslo revolúciu vo vizuálnom sledovaní pohybu zvierat (vlastný [sledovač ľadových medveďov](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) si môžete vytvoriť), klasické ML má pri tejto úlohe stále svoje miesto.

Senzory na sledovanie pohybu hospodárskych zvierat a IoT využívajú tento typ vizuálneho spracovania, no na predspracovanie údajov sa hodia aj základnejšie techniky ML. Napríklad v tejto práci sa pomocou rôznych klasifikačných algoritmov sledovali a analyzovali polohy oviec. Možno spoznáte krivku ROC na strane 335.
[Zdroj](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Riadenie energetiky
  
V našich lekciách o [predpovedaní časových radov](../../7-TimeSeries/README.md)sme uviedli príklad inteligentných parkovacích automatov, ktoré pomáhajú mestu zarábať na základe porozumenia ponuke a dopytu. Tento článok podrobne opisuje, ako sa zhlukovanie, regresia a predpovedanie časových radov spojili pri predpovedaní budúcej spotreby energie v Írsku na základe údajov z inteligentných meračov.
[Zdroj](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Poistenie

Poisťovníctvo je ďalším odvetvím, ktoré využíva ML na tvorbu a optimalizáciu použiteľných finančných a poistno-matematických modelov. 

### Riadenie volatility

MetLife, poskytovateľ životného poistenia, otvorene opisuje, ako analyzuje a zmierňuje volatilitu vo svojich finančných modeloch. V tomto článku si všimnete vizualizácie binárnej a ordinálnej klasifikácie. Objavíte aj vizualizácie predpovedí.
[Zdroj](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (archivovaná kópia)

## 🎨 Umenie, kultúra a literatúra

V umení, napríklad v žurnalistike, existuje mnoho zaujímavých problémov. Odhaľovanie falošných správ je veľkým problémom, pretože sa dokázalo, že ovplyvňujú názory ľudí a dokonca môžu zvrhnúť demokracie. Múzeá môžu využívať ML aj na hľadanie prepojení medzi artefaktmi či plánovanie zdrojov.

### Odhaľovanie falošných správ

Odhaľovanie falošných správ sa v dnešných médiách zmenilo na hru na mačku a myš. V tomto článku výskumníci navrhujú otestovať systém, ktorý kombinuje niekoľko techník ML, ktorým sme sa venovali, a nasadiť najlepší model: „Tento systém využíva spracovanie prirodzeného jazyka na extrakciu príznakov z údajov a tieto príznaky sa potom používajú na trénovanie klasifikátorov strojového učenia, ako sú Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)a Logistic Regression(LR)."
[Zdroj](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Tento článok ukazuje, ako kombinovanie rôznych oblastí ML môže priniesť zaujímavé výsledky, ktoré pomôžu zastaviť šírenie falošných správ a predísť skutočným škodám; v tomto prípade podnietilo výskum šírenie klebiet o liečbe COVID-u, ktoré vyvolali násilie davu.

### ML v múzeách

Múzeá stoja na prahu revolúcie v oblasti AI, v rámci ktorej sa vďaka technologickému pokroku zjednodušuje katalogizácia a digitalizácia zbierok aj hľadanie prepojení medzi artefaktmi. Projekty ako [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) pomáhajú odhaľovať tajomstvá nedostupných zbierok, akou sú napríklad Vatikánske archívy. Z modelov ML však profituje aj obchodná stránka múzeí.

Napríklad Art Institute of Chicago vytvoril modely na predpovedanie záujmu publika a času jeho návštevy výstav. Cieľom je vytvoriť pri každej návšteve múzea individuálny a optimálny zážitok. „V rozpočtovom roku 2017 model predpovedal návštevnosť a počet vstupov s presnosťou do 1 %, hovorí Andrew Simnick, senior viceprezident Art Institute.“
[Zdroj](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentácia zákazníkov

Najúčinnejšie marketingové stratégie oslovujú zákazníkov rôznymi spôsobmi podľa rozličných skupín. Zhluková analýza môže pomôcť identifikovať skupiny zákazníkov a cielenejšie ich oslovovať. Viac sa dozviete v tomto [prehľade zhlukovej analýzy v marketingu](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Výzva

Identifikujte ďalšie odvetvie, ktorému prospievajú niektoré techniky, ktoré ste sa naučili v tomto učebnom programe, a zistite, ako využíva ML.

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Opakovanie a samoštúdium

Dátový vedecký tím spoločnosti Wayfair má niekoľko zaujímavých videí o tom, ako vo firme využívajú ML. Oplatí sa [pozrieť si ich](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Zadanie

[Pátracia hra na ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->