# Gradnja rešitev strojnega učenja z odgovorno umetno inteligenco
 
![Povzetek odgovorne umetne inteligence v strojnem učenju v obliki sketchnota](../../../../translated_images/sl/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnot ustvaril [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kviz pred predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Uvod

V tem učnem načrtu boste začeli spoznavati, kako strojno učenje vpliva in lahko vpliva na naše vsakdanje življenje. Sistemi in modeli že zdaj sodelujejo pri vsakodnevnih odločitvah, kot so diagnoze v zdravstvu, odobravanje posojil ali odkrivanje goljufij. Zato je pomembno, da ti modeli delujejo dobro in zagotavljajo zaupanja vredne rezultate. Tako kot vsaka programska aplikacija tudi sistemi umetne inteligence včasih ne izpolnijo pričakovanj ali dajo neželen rezultat. Zato je bistveno, da lahko razumemo in pojasnimo delovanje modela umetne inteligence. 

Predstavljajte si, kaj se lahko zgodi, če podatki, ki jih uporabljate za gradnjo teh modelov, ne vključujejo določenih demografskih skupin, na primer glede na raso, spol, politično prepričanje ali veroizpoved, ali pa so te skupine nesorazmerno zastopane. Kaj pa, če se rezultat modela razume kot naklonjen določeni demografski skupini? Kakšne so posledice za aplikacijo? Kaj se zgodi, če ima model poleg tega škodljiv rezultat, ki ljudem povzroča škodo? Kdo odgovarja za delovanje sistemov umetne inteligence? To je nekaj vprašanj, ki jih bomo obravnavali v tem učnem načrtu. 

V tej lekciji boste: 

- ozavestili pomen pravičnosti v strojnem učenju in škodo, povezano z nepravičnostjo.
- spoznali prakso raziskovanja odstopajočih vrednosti in neobičajnih scenarijev za zagotavljanje zanesljivosti in varnosti
- razumeli potrebo po opolnomočenju vseh z oblikovanjem vključujočih sistemov
- raziskali, kako pomembno je varovati zasebnost in varnost podatkov ter ljudi
- spoznali pomen pristopa prozorne škatle pri pojasnjevanju delovanja modelov umetne inteligence
- se zavedali, da je odgovornost bistvena za vzpostavljanje zaupanja v sisteme umetne inteligence

## Predpogoji

Za predpogoj opravite učno pot »Načela odgovorne umetne inteligence« in si oglejte spodnji videoposnetek na to temo:

Več o odgovorni umetni inteligenci lahko izveste na tej [učni poti](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsoftov pristop k odgovorni umetni inteligenci](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Kliknite zgornjo sliko za videoposnetek: Microsoftov pristop k odgovorni umetni inteligenci

## Pravičnost

Sistemi umetne inteligence bi morali z vsemi ravnati pravično in se izogibati temu, da bi na podobne skupine ljudi vplivali na različne načine. Kadar na primer sistemi umetne inteligence svetujejo glede zdravljenja, vlog za posojilo ali zaposlitve, bi morali enaka priporočila dajati vsem z enakimi simptomi, finančnimi okoliščinami ali poklicnimi kvalifikacijami. Ljudje s seboj nosimo podedovane pristranskosti, ki vplivajo na naše odločitve in dejanja. Te pristranskosti se lahko odražajo v podatkih, ki jih uporabljamo za učenje sistemov umetne inteligence. Do takšnega izkrivljanja lahko včasih pride nenamerno. Pogosto je težko zavestno prepoznati, kdaj vnašamo pristranskost v podatke. 

**“Nepravičnost”** zajema negativne vplive ali »škodo« za skupino ljudi, na primer skupino, opredeljeno glede na raso, spol, starost ali invalidnost. Glavne oblike škode, povezane s pravičnostjo, lahko razvrstimo tako: 

- **Dodeljevanje**, če ima na primer en spol ali narodnost prednost pred drugim.
- **Kakovost storitve**. Če podatke učite za en sam specifičen scenarij, čeprav je resničnost veliko bolj zapletena, bo storitev delovala slabo. Na primer, dozirnik mila, ki očitno ni zaznal ljudi s temno poltjo. [Vir](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Omalovaževanje**. Nepravično kritizirati in označiti nekaj ali nekoga. Tehnologija za označevanje slik je na primer zloglasno napačno označila slike temnopoltih ljudi kot gorile.
- **Prekomerna ali nezadostna zastopanost**. Gre za to, da določena skupina ni zastopana v določenem poklicu; vsaka storitev ali funkcija, ki to še naprej spodbuja, prispeva k škodi.
- **Stereotipiziranje**. Povezovanje določene skupine z vnaprej pripisanimi lastnostmi. Prevajalski sistem med angleščino in turščino lahko na primer vsebuje netočnosti zaradi besed, ki so stereotipno povezane s spolom.

![prevod v turščino](../../../../translated_images/sl/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> prevod v turščino

![prevod nazaj v angleščino](../../../../translated_images/sl/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> prevod nazaj v angleščino

Pri načrtovanju in preizkušanju sistemov umetne inteligence moramo zagotoviti, da so pravični in niso programirani za pristranske ali diskriminatorne odločitve, kakršnih tudi ljudje ne smejo sprejemati. Zagotavljanje pravičnosti v umetni inteligenci in strojnem učenju ostaja zapleten družbenotehnični izziv. 

### Zanesljivost in varnost

Za vzpostavitev zaupanja morajo biti sistemi umetne inteligence zanesljivi, varni in dosledni v običajnih ter nepričakovanih okoliščinah. Pomembno je vedeti, kako se bodo sistemi umetne inteligence obnašali v različnih situacijah, zlasti pri odstopajočih primerih. Pri gradnji rešitev umetne inteligence se je treba močno osredotočiti na obravnavo najrazličnejših okoliščin, s katerimi se bodo te rešitve srečale. Samovozeči avtomobil mora na primer varnost ljudi postaviti na prvo mesto. Zato mora umetna inteligenca, ki poganja avtomobil, upoštevati vse možne scenarije, na katere lahko naleti, kot so noč, nevihte ali snežni meteži, otroci, ki stečejo čez cesto, hišni ljubljenčki, dela na cesti in podobno. To, kako dobro lahko sistem umetne inteligence zanesljivo in varno obvladuje širok nabor okoliščin, odraža, koliko predvidevanja sta podatkovni znanstvenik ali razvijalec umetne inteligence upoštevala pri načrtovanju in preizkušanju sistema.  

> [🎥 Kliknite tukaj za videoposnetek: Zanesljivost in varnost umetne inteligence](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Vključujočnost

Sistemi umetne inteligence bi morali biti zasnovani tako, da vključujejo in opolnomočijo vse. Pri načrtovanju in uvajanju sistemov umetne inteligence podatkovni znanstveniki in razvijalci prepoznajo in odpravijo morebitne ovire v sistemu, ki bi lahko nenamerno izključevale ljudi. Po svetu na primer živi milijarda ljudi z invalidnostjo. Z napredkom umetne inteligence lahko v vsakdanjem življenju lažje dostopajo do številnih informacij in priložnosti. Z odstranjevanjem ovir ustvarjamo priložnosti za inovacije in razvoj izdelkov umetne inteligence, ki zagotavljajo boljšo izkušnjo vsem. 

> [🎥 Kliknite tukaj za videoposnetek: Vključujočnost v umetni inteligenci](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Varnost in zasebnost 

Sistemi umetne inteligence bi morali biti varni in spoštovati zasebnost ljudi. Ljudje manj zaupajo sistemom, ki ogrožajo njihovo zasebnost, informacije ali življenje. Pri učenju modelov strojnega učenja se zanašamo na podatke, da dosežemo najboljše rezultate. Pri tem moramo upoštevati izvor podatkov in njihovo celovitost. Ali je podatke na primer posredoval uporabnik ali so bili javno dostopni? Poleg tega je pri delu s podatki ključnega pomena razvijati sisteme umetne inteligence, ki lahko varujejo zaupne informacije in se upirajo napadom. Z vse večjo razširjenostjo umetne inteligence postajata varovanje zasebnosti ter zaščita pomembnih osebnih in poslovnih informacij vse pomembnejša in zapletenejša. Vprašanja zasebnosti in varnosti podatkov zahtevajo posebno pozornost pri umetni inteligenci, saj je dostop do podatkov bistven za natančne in premišljene napovedi ter odločitve sistemov o ljudeh. 

> [🎥 Kliknite tukaj za videoposnetek: Varnost v umetni inteligenci](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Kot panoga smo dosegli znaten napredek na področju zasebnosti in varnosti, k čemur so pomembno prispevali predpisi, kot je GDPR (Splošna uredba o varstvu podatkov). 
- Vendar se moramo pri sistemih umetne inteligence zavedati napetosti med potrebo po več osebnih podatkih, da bi bili sistemi bolj prilagojeni posamezniku in učinkovitejši, ter zasebnostjo. 
- Tako kot ob pojavu povezanih računalnikov in interneta smo tudi zdaj priča velikemu porastu varnostnih težav, povezanih z umetno inteligenco. 
- Hkrati pa smo videli, da se umetna inteligenca uporablja tudi za izboljšanje varnosti. Večino sodobnih protivirusnih pregledovalnikov danes na primer poganjajo hevristične metode umetne inteligence. 
- Zagotoviti moramo, da so naši procesi podatkovne znanosti skladno povezani z najnovejšimi praksami zasebnosti in varnosti. 


### Preglednost
Sistemi umetne inteligence bi morali biti razumljivi. Ključni del preglednosti je pojasnjevanje delovanja sistemov umetne inteligence in njihovih komponent. Za boljše razumevanje sistemov morajo deležniki razumeti, kako in zakaj delujejo, da lahko prepoznajo morebitne težave z učinkovitostjo, pomisleke glede varnosti in zasebnosti, pristranskosti, prakse izključevanja ali nenamerne rezultate. Menimo tudi, da bi morali uporabniki sistemov umetne inteligence odkrito in pošteno povedati, kdaj, zakaj in kako se odločijo za njihovo uporabo ter kakšne so omejitve uporabljenih sistemov. Če banka na primer uporablja sistem umetne inteligence za podporo pri odločanju o potrošniških posojilih, je pomembno preučiti rezultate in razumeti, kateri podatki vplivajo na priporočila sistema. Vlade začenjajo urejati umetno inteligenco v različnih panogah, zato morajo podatkovni znanstveniki in organizacije pojasniti, ali sistem izpolnjuje regulativne zahteve, zlasti kadar pride do neželenega rezultata. 

> [🎥 Kliknite tukaj za videoposnetek: Preglednost v umetni inteligenci](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Ker so sistemi umetne inteligence tako zapleteni, je težko razumeti njihovo delovanje in razlagati rezultate. 
- To pomanjkanje razumevanja vpliva na upravljanje, operativno uporabo in dokumentiranje teh sistemov. 
- Še pomembneje pa je, da to pomanjkanje razumevanja vpliva na odločitve, sprejete na podlagi rezultatov teh sistemov. 

### Odgovornost 
 
Ljudje, ki načrtujejo in uvajajo sisteme umetne inteligence, morajo odgovarjati za njihovo delovanje. Odgovornost je še posebej ključna pri tehnologijah občutljive uporabe, kot je prepoznavanje obrazov. V zadnjem času narašča povpraševanje po tehnologiji za prepoznavanje obrazov, zlasti s strani organov kazenskega pregona, ki vidijo njen potencial pri iskanju pogrešanih otrok. Vendar bi lahko vlada te tehnologije uporabila za ogrožanje temeljnih svoboščin svojih državljanov, na primer z omogočanjem neprekinjenega nadzora nad posamezniki. Zato morajo podatkovni znanstveniki in organizacije prevzeti odgovornost za vpliv svojih sistemov umetne inteligence na posameznike ali družbo.

[![Vodilni raziskovalec umetne inteligence opozarja na množični nadzor s prepoznavanjem obrazov](../../../../translated_images/sl/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Kliknite zgornjo sliko za videoposnetek: Opozorila o množičnem nadzoru s prepoznavanjem obrazov 

Eno največjih vprašanj za našo generacijo, prvo, ki uvaja umetno inteligenco v družbo, je, kako zagotoviti, da bodo računalniki še naprej odgovarjali ljudem, in kako poskrbeti, da bodo ljudje, ki načrtujejo računalnike, odgovarjali vsem drugim.

## Ocena učinka 

Pred učenjem modela strojnega učenja je pomembno opraviti oceno učinka, da bi razumeli namen sistema umetne inteligence, predvideno uporabo, kraj uvedbe in osebe, ki bodo z njim sodelovale. To pomaga(m) ali preizkuševalcem, ki ocenjujejo sistem, razumeti, katere dejavnike je treba upoštevati pri prepoznavanju morebitnih tveganj in pričakovanih posledic.

Pri oceni učinka se osredotočite na naslednja področja:

* **Škodljivi vplivi na posameznike**.  Zavedanje o morebitnih omejitvah ali zahtevah, nepodprtih načinih uporabe ali znanih omejitvah, ki ovirajo delovanje sistema, je ključno za zagotovitev, da se sistem ne uporablja na način, ki bi lahko škodoval posameznikom.
* **Zahteve glede podatkov**.  Z razumevanjem, kako in kje bo sistem uporabljal podatke, lahko ocenjevalci preučijo morebitne zahteve glede podatkov, na katere morate biti pozorni, (npr. predpisi o podatkih GDPR ali HIPAA). Poleg tega preverite, ali sta vir in količina podatkov zadostna za učenje.
* **Povzetek učinka**.  Pripravite seznam morebitne škode, ki bi lahko nastala zaradi uporabe sistema. Med celotnim življenjskim ciklom strojnega učenja preverjajte, ali so ugotovljene težave ublažene ali odpravljene.
* **Ustrezni cilji** za vsako od šestih temeljnih načel. Ocenite, ali so cilji vsakega načela doseženi in ali obstajajo pomanjkljivosti.


## Odpravljanje napak z odgovorno umetno inteligenco  

Tako kot pri odpravljanju napak v programski aplikaciji je tudi pri sistemu umetne inteligence treba prepoznati in odpraviti težave. Na delovanje modela, ki ne izpolnjuje pričakovanj ali ni odgovorno, vpliva veliko dejavnikov. Večina tradicionalnih meril uspešnosti modela so kvantitativni povzetki njegove učinkovitosti, ki ne zadoščajo za analizo, kako model krši načela odgovorne umetne inteligence. Poleg tega je model strojnega učenja črna skrinjica, zato je težko razumeti, kaj povzroča njegov rezultat, ali pojasniti, zakaj je prišlo do napake. Pozneje v tem tečaju se bomo naučili uporabljati nadzorno ploščo za odgovorno umetno inteligenco pri odpravljanju napak v sistemih umetne inteligence. Nadzorna plošča podatkovnim znanstvenikom in razvijalcem umetne inteligence ponuja celovito orodje za:

* **Analizo napak**.  Prepoznavanje porazdelitve napak modela, ki lahko vpliva na pravičnost ali zanesljivost sistema.
* **Pregled modela**. Odkrivanje razlik v delovanju modela med skupinami podatkov.
* **Analizo podatkov**.  Razumevanje porazdelitve podatkov in prepoznavanje morebitnih pristranskosti v podatkih, ki bi lahko povzročile težave s pravičnostjo, vključujočnostjo in zanesljivostjo.
* **Razložljivost modela**. Razumevanje, kaj vpliva na napovedi modela. To pomaga pojasniti njegovo delovanje, kar je pomembno za preglednost in odgovornost.


## 🚀 Izziv 
 
Da bi preprečili nastanek škode, bi morali: 

- zagotoviti raznolikost ozadij in perspektiv med ljudmi, ki delajo na sistemih 
- vlagati v podatkovne zbirke, ki odražajo raznolikost naše družbe 
- v celotnem življenjskem ciklu strojnega učenja razvijati boljše metode za odkrivanje in odpravljanje neodgovorne umetne inteligence, kadar se pojavi 

Razmislite o resničnih scenarijih, v katerih se nezanesljivost modela pokaže pri njegovi gradnji in uporabi. Kaj bi morali še upoštevati? 

## [Kviz po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Ponovitev in samostojno učenje 
 
V tej lekciji ste spoznali nekaj osnovnih pojmov pravičnosti in nepravičnosti v strojnem učenju.  
 
Oglejte si to delavnico in podrobneje spoznajte te teme: 

- K odgovorni umetni inteligenci: od načel do prakse, avtorji Besmira Nushi, Mehrnoosh Sameki in Amit Sharma

[![RAI Toolbox: odprtokodno ogrodje za razvoj odgovorne UI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Kliknite zgornjo sliko za ogled videoposnetka: RAI Toolbox: odprtokodno ogrodje za razvoj odgovorne UI avtorjev Besmire Nushi, Mehrnoosh Sameki in Amita Sharme

Preberite tudi: 

- Microsoftov center virov za odgovorno UI: [Viri za odgovorno UI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoftova raziskovalna skupina FATE: [FATE: pravičnost, odgovornost, preglednost in etika v UI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repozitorij Responsible AI Toolbox na GitHubu](https://github.com/microsoft/responsible-ai-toolbox)

Preberite o orodjih Azure Machine Learning za zagotavljanje pravičnosti:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Naloga

[Raziščite RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->