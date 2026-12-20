# Pogovor: otklanjanje pogrešaka u modelima strojnog učenja pomoću komponenti nadzorne ploče Responsible AI
 

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/)
 
## Uvod

Strojno učenje utječe na naš svakodnevni život. Umjetna inteligencija pronalazi svoje mjesto u nekim od najvažnijih sustava koji utječu na nas kao pojedince, kao i na naše društvo, od zdravstva, financija, obrazovanja i zapošljavanja. Primjerice, sustavi i modeli sudjeluju u svakodnevnim zadacima donošenja odluka, kao što su dijagnosticiranje bolesti ili otkrivanje prijevara. Slijedom toga, napredak umjetne inteligencije i njezino ubrzano prihvaćanje prate sve veća očekivanja društva i sve stroža regulacija. Stalno nailazimo na područja u kojima sustavi umjetne inteligencije i dalje ne ispunjavaju očekivanja; otvaraju se novi izazovi, a vlade počinju regulirati rješenja umjetne inteligencije. Stoga je važno analizirati te modele kako bi se svima osigurali pravedni, pouzdani, uključivi, transparentni i odgovorni ishodi.

U ovom ćemo kurikulumu razmotriti praktične alate koji se mogu upotrijebiti za procjenu ima li model probleme povezane s odgovornom umjetnom inteligencijom. Tradicionalne tehnike otklanjanja pogrešaka u strojnome učenju obično se temelje na kvantitativnim izračunima, kao što su ukupna točnost ili prosječni gubitak pogreške. Zamislite što se može dogoditi ako podaci koje upotrebljavate za izgradnju tih modela ne obuhvaćaju određene demografske skupine, primjerice prema rasi, spolu, političkom opredjeljenju ili vjeri, ili ako ih nerazmjerno zastupaju. Što ako se izlaz modela tumači tako da pogoduje nekoj demografskoj skupini? To može dovesti do prekomjerne ili nedovoljne zastupljenosti tih osjetljivih skupina značajki, što uzrokuje probleme s pravednošću, uključivošću ili pouzdanošću modela. Dodatni je čimbenik to što se modeli strojnog učenja smatraju crnim kutijama, zbog čega je teško razumjeti i objasniti što utječe na predviđanje modela. Sa svim se tim izazovima suočavaju podatkovni znanstvenici i razvojni inženjeri umjetne inteligencije kada nemaju odgovarajuće alate za otklanjanje pogrešaka i procjenu pravednosti ili pouzdanosti modela.

U ovoj ćete lekciji naučiti kako otklanjati pogreške u modelima pomoću sljedećeg:

-	**Analiza pogrešaka**: utvrditi gdje u distribuciji podataka model ima visoke stope pogrešaka.
-	**Pregled modela**: provesti usporednu analizu različitih skupina podataka kako biste otkrili razlike u pokazateljima učinkovitosti modela.
-	**Analiza podataka**: istražiti gdje su vaši podaci možda prekomjerno ili nedovoljno zastupljeni, što može navesti model da daje prednost jednoj demografskoj skupini u odnosu na drugu.
-	**Važnost značajki**: razumjeti koje značajke utječu na predviđanja modela na globalnoj ili lokalnoj razini.

## Preduvjet

Kao preduvjet, proučite pregled [Alati Responsible AI za razvojne inženjere](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF o alatima Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analiza pogrešaka

Tradicionalni pokazatelji učinkovitosti modela koji se upotrebljavaju za mjerenje točnosti uglavnom su izračuni temeljeni na točnim i netočnim predviđanjima. Primjerice, može se smatrati da model dobro radi ako mu je točnost 89 %, a gubitak pogreške 0,001. Pogreške često nisu jednoliko raspoređene u vašem temeljnom skupu podataka. Možete dobiti rezultat točnosti modela od 89 %, a zatim otkriti da u različitim dijelovima podataka model griješi u 42 % slučajeva. Takvi obrasci pogrešaka u određenim skupinama podataka mogu dovesti do problema s pravednošću ili pouzdanošću. Važno je razumjeti područja u kojima model radi dobro ili loše. Područja podataka u kojima vaš model ima mnogo netočnosti mogu se pokazati kao važna demografska skupina.  

![Analizirajte i otklonite pogreške modela](../../../../translated_images/hr/ea-error-distribution.117452e1177c1dd8.webp)

Komponenta Analiza pogrešaka na nadzornoj ploči RAI prikazuje raspodjelu pogrešaka modela među različitim skupinama podataka u obliku stabla. To je korisno za prepoznavanje značajki ili područja skupa podataka u kojima je stopa pogrešaka visoka. Uvidom u to odakle potječe većina netočnosti modela možete početi istraživati njihov temeljni uzrok. Možete izraditi i skupine podataka za analizu. Te skupine pomažu u otklanjanju pogrešaka jer omogućuju utvrđivanje zašto model dobro radi u jednoj skupini, a u drugoj griješi.   

![Analiza pogrešaka](../../../../translated_images/hr/ea-error-cohort.6886209ea5d438c4.webp)

Vizualni pokazatelji na prikazu stabla pomažu brže pronaći problematična područja. Primjerice, što je čvor stabla tamnije crvene boje, to je stopa pogrešaka veća.  

Toplinska karta još je jedna vizualizacija koju korisnici mogu upotrijebiti za istraživanje stope pogrešaka na temelju jedne ili dvije značajke i pronalaženje uzroka pogrešaka modela u cijelom skupu podataka ili pojedinim skupinama.

![Toplinska karta analize pogrešaka](../../../../translated_images/hr/ea-heatmap.8d27185e28cee383.webp)

Analizu pogrešaka upotrijebite kada trebate:

* Steći dublje razumijevanje raspodjele pogrešaka modela u skupu podataka te u više ulaznih dimenzija i dimenzija značajki.
* Razložiti ukupne pokazatelje učinkovitosti kako biste automatski otkrili skupine s pogreškama i lakše odredili ciljane mjere za njihovo ublažavanje.

## Pregled modela

Procjena učinkovitosti modela strojnog učenja zahtijeva cjelovito razumijevanje njegova ponašanja. To se može postići pregledom više pokazatelja, kao što su stopa pogrešaka, točnost, odziv, preciznost ili MAE (srednja apsolutna pogreška) kako bi se uočile razlike među pokazateljima učinkovitosti. Jedan pokazatelj učinkovitosti može izgledati odlično, ali drugi može otkriti netočnosti. Osim toga, usporedba pokazatelja radi utvrđivanja razlika u cijelom skupu podataka ili među skupinama pomaže otkriti gdje model radi dobro, a gdje ne. To je osobito važno za uočavanje učinkovitosti modela s obzirom na osjetljive i neosjetljive značajke (npr. rasa, spol ili dob pacijenta) kako bi se otkrila moguća nepravednost modela. Primjerice, otkriće da model češće griješi u skupini s osjetljivim značajkama može ukazivati na moguću nepravednost modela.

Komponenta Pregled modela na nadzornoj ploči RAI ne služi samo za analizu pokazatelja učinkovitosti prikaza podataka u skupini već korisnicima omogućuje i usporedbu ponašanja modela među različitim skupinama.

![Skupine podataka – pregled modela na nadzornoj ploči RAI](../../../../translated_images/hr/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Funkcija analize na temelju značajki u ovoj komponenti omogućuje korisnicima sužavanje podskupina podataka unutar određene značajke radi prepoznavanja anomalija na detaljnoj razini. Primjerice, nadzorna ploča sadrži ugrađenu funkciju koja automatski generira skupine za značajku koju odabere korisnik (npr. *"time_in_hospital < 3"* ili *"time_in_hospital >= 7"*). To korisniku omogućuje izdvajanje određene značajke iz veće skupine podataka kako bi utvrdio je li ona ključni čimbenik netočnih ishoda modela.

![Skupine značajki – pregled modela na nadzornoj ploči RAI](../../../../translated_images/hr/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponenta Pregled modela podržava dvije vrste pokazatelja nejednakosti:

**Nejednakost u učinkovitosti modela**: Ovi skupovi pokazatelja izračunavaju nejednakost (razliku) u vrijednostima odabranog pokazatelja učinkovitosti među podskupinama podataka. Evo nekoliko primjera:

* Nejednakost u stopi točnosti
* Nejednakost u stopi pogrešaka
* Nejednakost u preciznosti
* Nejednakost u odzivu
* Nejednakost u srednjoj apsolutnoj pogrešci (MAE)

**Nejednakost u stopi odabira**: Ovaj pokazatelj obuhvaća razliku u stopi odabira (povoljno predviđanje) među podskupinama. Primjer je nejednakost u stopama odobravanja kredita. Stopa odabira označava udio podatkovnih točaka u svakoj klasi koje su klasificirane kao 1 (u binarnoj klasifikaciji) ili raspodjelu vrijednosti predviđanja (u regresiji).

## Analiza podataka

> „Ako dovoljno dugo mučite podatke, priznat će bilo što.” – Ronald Coase

Ova izjava zvuči ekstremno, ali istina je da se podacima može manipulirati kako bi se potkrijepio bilo koji zaključak. Takva se manipulacija ponekad može dogoditi nenamjerno. Svi imamo predrasude i često je teško svjesno prepoznati kada ih unosimo u podatke. Osiguravanje pravednosti u umjetnoj inteligenciji i strojnom učenju i dalje je složen izazov. 

Podaci su velika slijepa točka tradicionalnih pokazatelja učinkovitosti modela. Možete imati visoke rezultate točnosti, ali oni ne odražavaju uvijek temeljnu pristranost podataka koja može biti prisutna u vašem skupu podataka. Primjerice, ako je 27 % zaposlenika na rukovodećim položajima u tvrtki ženskog spola, a 73 % muškog, model umjetne inteligencije za oglašavanje poslova treniran na tim podacima mogao bi oglase za rukovodeće položaje ciljati uglavnom na muškarce. Ta je neravnoteža u podacima iskrivila predviđanja modela u korist jednog spola. To otkriva problem pravednosti, odnosno rodnu pristranost u modelu umjetne inteligencije.  

Komponenta Analiza podataka na nadzornoj ploči RAI pomaže prepoznati područja u kojima su skupine u skupu podataka prekomjerno ili nedovoljno zastupljene. Korisnicima pomaže utvrditi temeljni uzrok pogrešaka i problema s pravednošću nastalih zbog neravnoteže podataka ili nedovoljne zastupljenosti određene skupine. Korisnici tako mogu vizualizirati skupove podataka prema predviđenim i stvarnim ishodima, skupinama pogrešaka i određenim značajkama. Ponekad otkrivanje nedovoljno zastupljene skupine podataka može pokazati i da model ne uči dobro, što objašnjava velik broj netočnosti. Pristranost podataka u modelu nije samo problem pravednosti nego pokazuje i da model nije uključiv ni pouzdan.

![Komponenta Analiza podataka na nadzornoj ploči RAI](../../../../translated_images/hr/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Analizu podataka upotrijebite kada trebate:

* Istražiti statističke podatke skupa podataka odabirom različitih filtara kako biste podatke podijelili prema različitim dimenzijama (poznatima i kao skupine).
* Razumjeti raspodjelu skupa podataka među različitim skupinama i grupama značajki.
* Utvrditi jesu li vaši nalazi povezani s pravednošću, analizom pogrešaka i uzročnošću (izvedeni iz drugih komponenti nadzorne ploče) posljedica raspodjele vašeg skupa podataka.
* Odlučiti u kojim područjima prikupiti više podataka radi ublažavanja pogrešaka uzrokovanih problemima zastupljenosti, šumom oznaka, šumom značajki, pristranošću oznaka i sličnim čimbenicima.

## Interpretabilnost modela

Modeli strojnog učenja obično su crne kutije. Može biti teško razumjeti koje ključne značajke podataka utječu na predviđanje modela. Važno je objasniti zašto model donosi određeno predviđanje. Primjerice, ako sustav umjetne inteligencije predvidi da postoji rizik da će pacijent s dijabetesom biti ponovno primljen u bolnicu za manje od 30 dana, trebao bi moći navesti podatke na kojima se predviđanje temelji. Pokazatelji koji potkrepljuju predviđanje osiguravaju transparentnost i pomažu liječnicima ili bolnicama da donose dobro informirane odluke. Osim toga, mogućnost objašnjenja zašto je model donio predviđanje za pojedinog pacijenta osigurava odgovornost u skladu sa zdravstvenim propisima. Kada modele strojnog učenja upotrebljavate na načine koji utječu na živote ljudi, ključno je razumjeti i objasniti što utječe na ponašanje modela. Objašnjivost i interpretabilnost modela pomažu odgovoriti na pitanja u situacijama kao što su:

* Otklanjanje pogrešaka u modelu: Zašto je moj model pogriješio? Kako mogu poboljšati model?
* Suradnja čovjeka i umjetne inteligencije: Kako mogu razumjeti odluke modela i vjerovati im?
* Usklađenost s propisima: Ispunjava li moj model zakonske zahtjeve?

Komponenta Važnost značajki na nadzornoj ploči RAI pomaže vam otkloniti pogreške i sveobuhvatno razumjeti kako model donosi predviđanja. Koristan je alat i stručnjacima za strojno učenje te donositeljima odluka za objašnjavanje i prikaz dokaza o značajkama koje utječu na ponašanje modela, radi usklađenosti s propisima. Zatim korisnici mogu istražiti globalna i lokalna objašnjenja kako bi potvrdili koje značajke utječu na predviđanja modela. Globalna objašnjenja navode najvažnije značajke koje su utjecale na ukupno predviđanje modela. Lokalna objašnjenja prikazuju koje su značajke dovele do predviđanja modela za pojedinačni slučaj. Mogućnost procjene lokalnih objašnjenja korisna je i za otklanjanje pogrešaka ili reviziju određenog slučaja kako bi se bolje razumjelo i protumačilo zašto je model donio točno ili netočno predviđanje. 

![Komponenta Važnost značajki na nadzornoj ploči RAI](../../../../translated_images/hr/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globalna objašnjenja: Primjerice, koje značajke utječu na ukupno ponašanje modela za predviđanje ponovnog prijma dijabetičara u bolnicu?
* Lokalna objašnjenja: Primjerice, zašto je za dijabetičara starijeg od 60 godina s prethodnim hospitalizacijama predviđeno da će biti ponovno primljen u bolnicu u roku od 30 dana ili da neće biti ponovno primljen?

Tijekom otklanjanja pogrešaka pri ispitivanju učinkovitosti modela u različitim skupinama, komponenta Važnost značajki prikazuje koliko određena značajka utječe na pojedine skupine. Pomaže otkriti anomalije pri usporedbi utjecaja značajke na netočna predviđanja modela. Komponenta Važnost značajki može prikazati koje su vrijednosti značajke pozitivno ili negativno utjecale na ishod modela. Primjerice, ako model donese netočno predviđanje, komponenta vam omogućuje da istražite koje su značajke ili njihove vrijednosti dovele do tog predviđanja. Ta razina detalja ne pomaže samo pri otklanjanju pogrešaka nego osigurava transparentnost i odgovornost tijekom revizija. Naposljetku, komponenta vam može pomoći prepoznati probleme s pravednošću. Primjerice, ako osjetljiva značajka kao što su etnička pripadnost ili spol snažno utječe na predviđanje modela, to može upućivati na rasnu ili rodnu pristranost u modelu.

![Važnost značajki](../../../../translated_images/hr/9-features-influence.3ead3d3f68a84029.webp)

Interpretabilnost upotrijebite kada trebate:

* Utvrdite koliko su pouzdana predviđanja vašeg sustava umjetne inteligencije tako što ćete razumjeti koje su značajke najvažnije za predviđanja.
* Pristupiti otklanjanju pogrešaka u modelu tako da ga najprije razumijete i utvrdite upotrebljava li model smislene značajke ili se oslanja samo na lažne korelacije.
* Otkriti moguće izvore nepravednosti utvrđivanjem temelji li model predviđanja na osjetljivim značajkama ili na značajkama koje su s njima snažno povezane.
* Izgraditi povjerenje korisnika u odluke modela generiranjem lokalnih objašnjenja koja prikazuju njihove ishode.
* Provesti regulatornu reviziju sustava umjetne inteligencije kako biste potvrdili valjanost modela i pratili utjecaj odluka modela na ljude.

## Zaključak

Sve komponente nadzorne ploče RAI praktični su alati koji vam pomažu izgraditi modele strojnog učenja koji su manje štetni i kojima društvo može više vjerovati. One poboljšavaju sprječavanje prijetnji ljudskim pravima, diskriminacije ili isključivanja određenih skupina iz životnih prilika te rizika od fizičkih ili psihičkih ozljeda. Pomažu i izgraditi povjerenje u odluke modela generiranjem lokalnih objašnjenja koja prikazuju njihove ishode. Neke od mogućih šteta mogu se svrstati u sljedeće kategorije:

- **Raspodjela**, primjerice, ako se jednom spolu ili etničkoj skupini daje prednost u odnosu na drugu.
- **Kvaliteta usluge**. Ako podatke trenirate za jedan konkretan scenarij, a stvarnost je mnogo složenija, usluga će biti nekvalitetna.
- **Stereotipizacija**. Pripisivanje unaprijed određenih svojstava određenoj skupini.
- **Ocrnjivanje**. Nepravedno kritizirati i etiketirati nešto ili nekoga.
- **Prekomjerna ili nedovoljna zastupljenost**. Ideja je da određena skupina nije zastupljena u određenoj profesiji te da svaka usluga ili funkcija koja to nastavlja promicati doprinosi šteti.

### Nadzorna ploča Azure RAI-ja
 
[Nadzorna ploča Azure RAI-ja](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) izrađena je pomoću alata otvorenog koda koje su razvile vodeće akademske institucije i organizacije, uključujući Microsoft, a koji su ključni podatkovnim znanstvenicima i razvojnim inženjerima umjetne inteligencije za bolje razumijevanje ponašanja modela te otkrivanje i ublažavanje neželjenih problema u modelima umjetne inteligencije.

- Saznajte kako koristiti različite komponente u [dokumentaciji](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Pogledajte neke [primjere bilježnica za nadzornu ploču RAI-ja](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) za otklanjanje pogrešaka u scenarijima odgovornije umjetne inteligencije u usluzi Azure Machine Learning. 
  
---
## 🚀 Izazov 
 
Kako bismo spriječili uvođenje statističkih pristranosti ili pristranosti u podacima, trebali bismo: 

- osigurati raznolikost podrijetla i perspektiva među osobama koje rade na sustavima 
- ulagati u skupove podataka koji odražavaju raznolikost našeg društva 
- razvijati bolje metode za otkrivanje i ispravljanje pristranosti kada se pojavi 

Razmislite o stvarnim situacijama u kojima je nepravednost očita pri izradi i korištenju modela. Što bismo još trebali uzeti u obzir? 

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/)
## Ponavljanje i samostalno učenje 
 
U ovoj ste lekciji upoznali neke praktične alate za uključivanje odgovorne umjetne inteligencije u strojno učenje.  

Pogledajte ovu radionicu kako biste detaljnije istražili teme: 

- Nadzorna ploča odgovorne umjetne inteligencije: sveobuhvatno rješenje za primjenu RAI-ja u praksi, Besmira Nushi i Mehrnoosh Sameki

[![Nadzorna ploča odgovorne umjetne inteligencije: sveobuhvatno rješenje za primjenu RAI-ja u praksi](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Kliknite gornju sliku za prikaz videozapisa: Nadzorna ploča odgovorne umjetne inteligencije: sveobuhvatno rješenje za primjenu RAI-ja u praksi, Besmira Nushi i Mehrnoosh Sameki
 
Proučite sljedeće materijale da biste saznali više o odgovornoj umjetnoj inteligenciji i načinima izrade pouzdanijih modela: 

- Microsoftovi alati nadzorne ploče RAI za otklanjanje pogrešaka u modelima strojnog učenja: [Resursi za alate odgovorne umjetne inteligencije](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Istražite komplet alata za odgovornu umjetnu inteligenciju: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Microsoftov centar resursa za RAI: [Resursi za odgovornu umjetnu inteligenciju – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoftova istraživačka skupina FATE: [FATE: pravednost, odgovornost, transparentnost i etika u umjetnoj inteligenciji – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Zadatak

[Istražite nadzornu ploču RAI-ja](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->