# Izrada rješenja strojnog učenja uz odgovornu umjetnu inteligenciju
 
![Sažetak odgovorne umjetne inteligencije u strojnom učenju u obliku sketchnotea](../../../../translated_images/hr/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote izradila [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Uvod

U ovom ćete kurikulumu početi otkrivati kako strojno učenje utječe na naše svakodnevne živote i kako bi to moglo činiti u budućnosti. Sustavi i modeli već sudjeluju u svakodnevnim odlukama, primjerice pri postavljanju dijagnoza, odobravanju kredita ili otkrivanju prijevara. Zato je važno da ti modeli dobro rade i daju rezultate kojima se može vjerovati. Kao i svaki softverski program, sustavi umjetne inteligencije mogu iznevjeriti očekivanja ili dati neželjene rezultate. Zbog toga je važno moći razumjeti i objasniti ponašanje modela umjetne inteligencije. 

Zamislite što se može dogoditi ako podaci koje upotrebljavate za izradu tih modela ne obuhvaćaju određene demografske skupine, primjerice prema rasi, rodu, političkim stavovima ili vjeri, ili ako su takve skupine nerazmjerno zastupljene. Što ako se izlazni rezultat modela protumači tako da pogoduje nekoj demografskoj skupini? Kakve su posljedice za aplikaciju? Što se događa ako model da nepovoljan rezultat koji šteti ljudima? Tko je odgovoran za ponašanje sustava umjetne inteligencije? To su neka od pitanja koja ćemo istražiti u ovom kurikulumu. 

U ovoj ćete lekciji: 

- postati svjesniji važnosti pravednosti u strojnom učenju i štetnih posljedica povezanih s nepravednošću
- upoznati se s praksom istraživanja odstupajućih vrijednosti i neuobičajenih scenarija radi osiguravanja pouzdanosti i sigurnosti
- razumjeti potrebu za osnaživanjem svih ljudi osmišljavanjem uključivih sustava
- istražiti koliko je važno zaštititi privatnost i sigurnost podataka i ljudi
- uočiti važnost pristupa „staklene kutije” za objašnjavanje ponašanja modela umjetne inteligencije
- imati na umu da je odgovornost ključna za izgradnju povjerenja u sustave umjetne inteligencije

## Preduvjet

Kao preduvjet prođite put učenja „Načela odgovorne umjetne inteligencije” i pogledajte videozapis u nastavku o toj temi:

Saznajte više o odgovornoj umjetnoj inteligenciji prateći ovaj [put učenja](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsoftov pristup odgovornoj umjetnoj inteligenciji](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Kliknite gornju sliku da biste pogledali videozapis: Microsoftov pristup odgovornoj umjetnoj inteligenciji

## Pravednost

Sustavi umjetne inteligencije trebali bi se prema svima odnositi pravedno i izbjegavati različit utjecaj na slične skupine ljudi. Primjerice, pri davanju preporuka o liječenju, zahtjevima za kredit ili zapošljavanju, sustavi umjetne inteligencije trebali bi davati jednake preporuke svima sa sličnim simptomima, financijskim okolnostima ili stručnim kvalifikacijama. Svatko od nas nosi naslijeđene predrasude koje utječu na naše odluke i postupke. Te predrasude mogu biti prisutne u podacima koje upotrebljavamo za treniranje sustava umjetne inteligencije. Takva pristranost ponekad se može pojaviti nenamjerno. Često je teško svjesno prepoznati da unosite pristranost u podatke. 

**“Nepravednost”** obuhvaća negativne učinke ili „štetu” za skupinu ljudi, primjerice definiranu rasom, rodom, dobi ili invaliditetom. Glavne štetne posljedice povezane s pravednošću mogu se razvrstati u sljedeće kategorije: 

- **Raspodjela**, primjerice, ako se jednom rodu ili etničkoj skupini daje prednost pred drugom.
- **Kvaliteta usluge**. Ako podatke trenirate za jedan određeni scenarij, a stvarnost je mnogo složenija, usluga će loše funkcionirati. Primjerice, dozator sapuna koji kao da nije mogao prepoznati osobe tamne puti. [Referenca](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Omalovažavanje**. Nepravedno kritizirati i označiti nešto ili nekoga. Primjerice, tehnologija za označavanje slika ozloglašeno je pogrešno označila slike osoba tamne puti kao slike gorila.
- **Prekomjerna ili nedovoljna zastupljenost**. Riječ je o tome da se određena skupina ne povezuje s određenim zanimanjem, a svaka usluga ili funkcija koja to nastavlja promicati pridonosi šteti.
- **Stereotipiziranje**. Povezivanje određene skupine s unaprijed pripisanim osobinama. Primjerice, sustav za prevođenje između engleskog i turskog može biti netočan zbog riječi koje se stereotipno povezuju s rodom.

![prijevod na turski](../../../../translated_images/hr/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> prijevod na turski

![prijevod natrag na engleski](../../../../translated_images/hr/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> prijevod natrag na engleski

Pri osmišljavanju i testiranju sustava umjetne inteligencije moramo osigurati da budu pravedni i da nisu programirani donositi pristrane ili diskriminirajuće odluke, kakve ni ljudima nije dopušteno donositi. Osiguravanje pravednosti u umjetnoj inteligenciji i strojnom učenju i dalje je složen sociotehnički izazov. 

### Pouzdanost i sigurnost

Da bi se izgradilo povjerenje, sustavi umjetne inteligencije moraju biti pouzdani, sigurni i dosljedni u uobičajenim i neočekivanim okolnostima. Važno je znati kako će se sustavi umjetne inteligencije ponašati u raznim situacijama, osobito u slučaju odstupajućih vrijednosti. Pri izradi rješenja umjetne inteligencije potrebno je znatnu pozornost posvetiti tome kako obraditi širok raspon okolnosti s kojima bi se ta rješenja mogla susresti. Primjerice, samovozeći automobil mora sigurnost ljudi staviti na prvo mjesto. Stoga umjetna inteligencija koja upravlja automobilom mora uzeti u obzir sve moguće scenarije s kojima bi se automobil mogao susresti, primjerice noć, grmljavinsko nevrijeme ili mećavu, djecu koja trče preko ceste, kućne ljubimce, radove na cesti i slično. To koliko pouzdano i sigurno sustav umjetne inteligencije može raditi u širokom rasponu uvjeta odražava koliko su podatkovni znanstvenik ili razvojni inženjer umjetne inteligencije predvidjeli tijekom osmišljavanja ili testiranja sustava.  

> [🎥 Kliknite ovdje da biste pogledali videozapis: Pouzdanost i sigurnost umjetne inteligencije](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Uključivost

Sustavi umjetne inteligencije trebali bi biti osmišljeni tako da uključe i osnaže sve ljude. Pri osmišljavanju i implementaciji sustava umjetne inteligencije podatkovni znanstvenici i razvojni inženjeri umjetne inteligencije prepoznaju i uklanjaju moguće prepreke u sustavu koje bi mogle nenamjerno isključiti neke ljude. Primjerice, u svijetu živi milijarda osoba s invaliditetom. Zahvaljujući napretku umjetne inteligencije, one u svakodnevnom životu mogu lakše pristupiti širokom rasponu informacija i prilika. Uklanjanjem prepreka stvaraju se prilike za inovacije i razvoj proizvoda umjetne inteligencije koji pružaju bolje iskustvo i koriste svima. 

> [🎥 Kliknite ovdje da biste pogledali videozapis: Uključivost u umjetnoj inteligenciji](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Sigurnost i privatnost 

Sustavi umjetne inteligencije trebali bi biti sigurni i poštovati privatnost ljudi. Ljudi manje vjeruju sustavima koji ugrožavaju njihovu privatnost, informacije ili živote. Pri treniranju modela strojnog učenja oslanjamo se na podatke kako bismo postigli najbolje rezultate. Pritom moramo uzeti u obzir podrijetlo i cjelovitost podataka. Primjerice, je li podatke dostavio korisnik ili su javno dostupni? Nadalje, pri radu s podacima ključno je razviti sustave umjetne inteligencije koji mogu zaštititi povjerljive informacije i oduprijeti se napadima. Kako umjetna inteligencija postaje sve raširenija, zaštita privatnosti i važnih osobnih i poslovnih informacija postaje sve nužnija i složenija. Pitanjima privatnosti i sigurnosti podataka u području umjetne inteligencije treba posvetiti posebnu pozornost jer je pristup podacima ključan za to da sustavi umjetne inteligencije donose točna i informirana predviđanja i odluke o ljudima. 

> [🎥 Kliknite ovdje da biste pogledali videozapis: Sigurnost u umjetnoj inteligenciji](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Kao industrija ostvarili smo znatan napredak u području privatnosti i sigurnosti, ponajviše zahvaljujući propisima kao što je GDPR (Opća uredba o zaštiti podataka). 
- Ipak, kod sustava umjetne inteligencije moramo uvažiti napetost između potrebe za većom količinom osobnih podataka kako bi sustavi bili personaliziraniji i učinkovitiji te potrebe za zaštitom privatnosti. 
- Kao i u vrijeme pojave povezanih računala i interneta, i sada bilježimo nagli porast broja sigurnosnih problema povezanih s umjetnom inteligencijom. 
- Istodobno smo vidjeli kako se umjetna inteligencija upotrebljava za poboljšanje sigurnosti. Primjerice, većina suvremenih antivirusnih programa danas se temelji na heuristici umjetne inteligencije. 
- Moramo osigurati da naši procesi znanosti o podacima budu usklađeni s najnovijim praksama zaštite privatnosti i sigurnosti. 


### Transparentnost
Sustavi umjetne inteligencije trebali bi biti razumljivi. Ključan dio transparentnosti jest objašnjavanje ponašanja sustava umjetne inteligencije i njihovih komponenti. Bolje razumijevanje sustava umjetne inteligencije zahtijeva da dionici shvate kako i zašto ti sustavi funkcioniraju, kako bi mogli prepoznati moguće probleme s učinkom, probleme sigurnosti i privatnosti, pristranost, prakse isključivanja ili neželjene rezultate. Smatramo i da bi korisnici sustava umjetne inteligencije trebali otvoreno i iskreno navesti kada, zašto i kako ih odlučuju primjenjivati, kao i koja su ograničenja sustava kojima se koriste. Primjerice, ako banka upotrebljava sustav umjetne inteligencije za podršku pri donošenju odluka o kreditiranju potrošača, važno je provjeriti rezultate i razumjeti koji podaci utječu na preporuke sustava. Vlade počinju regulirati umjetnu inteligenciju u raznim industrijama, pa podatkovni znanstvenici i organizacije moraju objasniti ispunjava li sustav umjetne inteligencije regulatorne zahtjeve, osobito ako dođe do neželjenog ishoda. 

> [🎥 Kliknite ovdje da biste pogledali videozapis: Transparentnost u umjetnoj inteligenciji](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Budući da su sustavi umjetne inteligencije vrlo složeni, teško je razumjeti njihov rad i protumačiti rezultate. 
- Taj nedostatak razumijevanja utječe na način upravljanja tim sustavima, njihove operativne primjene i dokumentiranja. 
- Još važnije, taj nedostatak razumijevanja utječe na odluke koje se donose na temelju rezultata tih sustava. 

### Odgovornost 
 
Osobe koje osmišljavaju i primjenjuju sustave umjetne inteligencije moraju odgovarati za njihov rad. Odgovornost je osobito važna kod tehnologija za osjetljive primjene, kao što je prepoznavanje lica. U posljednje vrijeme raste potražnja za tehnologijom prepoznavanja lica, osobito među tijelima za provedbu zakona koja u toj tehnologiji vide mogućnost primjene, primjerice za pronalaženje nestale djece. Međutim, vlada bi te tehnologije mogla upotrijebiti na način koji ugrožava temeljne slobode svojih građana, primjerice omogućavanjem neprekidnog nadzora određenih osoba. Stoga podatkovni znanstvenici i organizacije moraju preuzeti odgovornost za utjecaj svojih sustava umjetne inteligencije na pojedince i društvo.

[![Vodeći istraživač umjetne inteligencije upozorava na masovni nadzor putem prepoznavanja lica](../../../../translated_images/hr/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Kliknite gornju sliku da biste pogledali videozapis: Upozorenja na masovni nadzor putem prepoznavanja lica 

U konačnici, jedno od najvećih pitanja za naš naraštaj, prvi naraštaj koji uvodi umjetnu inteligenciju u društvo, jest kako osigurati da računala i dalje odgovaraju ljudima te da osobe koje ih osmišljavaju odgovaraju svima ostalima.

## Procjena utjecaja 

Prije treniranja modela strojnog učenja važno je provesti procjenu utjecaja kako bi se razumjela svrha sustava umjetne inteligencije, njegova namjena, mjesto primjene i osobe koje će s njim komunicirati. To pomaže procjenitelj(ima) ili ispitivačima koji procjenjuju sustav da znaju koje čimbenike uzeti u obzir pri utvrđivanju mogućih rizika i očekivanih posljedica.

Pri procjeni utjecaja pozornost se usmjerava na sljedeća područja:

* **Nepovoljan utjecaj na pojedince**.  Svijest o svim ograničenjima ili zahtjevima, nepodržanim načinima uporabe ili poznatim ograničenjima koja narušavaju rad sustava ključna je za osiguravanje da se sustav ne upotrebljava na način koji bi mogao naštetiti pojedincima.
* **Zahtjevi za podacima**.  Razumijevanje načina i mjesta na kojem će sustav upotrebljavati podatke omogućuje procjeniteljima da razmotre zahtjeve za podacima koje treba uzeti u obzir (npr. propisi o podacima GDPR-a ili HIPAA-e). Osim toga, provjerite jesu li izvor ili količina podataka dovoljni za treniranje.
* **Sažetak utjecaja**.  Prikupite popis mogućih štetnih posljedica koje bi mogle proizaći iz uporabe sustava. Tijekom životnog ciklusa strojnog učenja provjeravajte jesu li utvrđeni problemi ublaženi ili riješeni.
* **Primjenjivi ciljevi** za svako od šest temeljnih načela. Procijenite jesu li ispunjeni ciljevi svakog načela i postoje li nedostaci.


## Otklanjanje pogrešaka uz odgovornu umjetnu inteligenciju  

Kao i kod otklanjanja pogrešaka u softverskoj aplikaciji, otklanjanje pogrešaka u sustavu umjetne inteligencije nužan je postupak prepoznavanja i rješavanja problema u sustavu. Mnogi čimbenici mogu uzrokovati da model ne radi očekivano ili odgovorno. Većina tradicionalnih mjera učinkovitosti modela predstavlja kvantitativne zbirne pokazatelje njegove učinkovitosti, koji nisu dovoljni za analizu načina na koji model krši načela odgovorne umjetne inteligencije. Osim toga, model strojnog učenja crna je kutija, zbog čega je teško razumjeti što određuje njegov rezultat ili objasniti pogrešku. Kasnije na ovom tečaju naučit ćemo kako upotrijebiti nadzornu ploču odgovorne umjetne inteligencije za otklanjanje pogrešaka u sustavima umjetne inteligencije. Nadzorna ploča podatkovnim znanstvenicima i razvojnim inženjerima umjetne inteligencije pruža cjelovit alat za:

* **Analizu pogrešaka**.  Prepoznavanje raspodjele pogrešaka modela koje mogu utjecati na pravednost ili pouzdanost sustava.
* **Pregled modela**. Otkrivanje razlika u učinkovitosti modela među skupinama podataka.
* **Analizu podataka**.  Razumijevanje raspodjele podataka i prepoznavanje moguće pristranosti u podacima koja bi mogla dovesti do problema s pravednošću, uključivošću i pouzdanošću.
* **Interpretabilnost modela**. Razumijevanje čimbenika koji utječu na predviđanja modela. To pomaže objasniti ponašanje modela, što je važno za transparentnost i odgovornost.


## 🚀 Izazov 
 
Kako bismo spriječili pojavu štetnih posljedica, trebali bismo: 

- osigurati raznolikost iskustava i perspektiva među osobama koje rade na sustavima 
- ulagati u skupove podataka koji odražavaju raznolikost našeg društva 
- razviti bolje metode za otkrivanje i ispravljanje neodgovorne umjetne inteligencije tijekom cijelog životnog ciklusa strojnog učenja 

Razmislite o stvarnim scenarijima u kojima je nepouzdanost modela očita tijekom izrade i uporabe modela. Što bismo još trebali uzeti u obzir? 

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Ponavljanje i samostalno učenje 
 
U ovoj ste lekciji naučili osnove pojmova pravednosti i nepravednosti u strojnom učenju.  
 
Pogledajte ovu radionicu kako biste bolje upoznali te teme: 

- U potrazi za odgovornom umjetnom inteligencijom: Primjena načela u praksi, autorice i autori Besmira Nushi, Mehrnoosh Sameki i Amit Sharma

[![RAI Toolbox: okvir otvorenog koda za razvoj odgovorne umjetne inteligencije](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Kliknite gornju sliku za videozapis: RAI Toolbox: okvir otvorenog koda za razvoj odgovorne umjetne inteligencije autora Besmire Nushi, Mehrnoosh Sameki i Amita Sharme

Pročitajte i: 

- Microsoftov centar resursa za odgovornu umjetnu inteligenciju: [Resursi za odgovornu umjetnu inteligenciju – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoftova istraživačka skupina FATE: [FATE: pravednost, odgovornost, transparentnost i etika u umjetnoj inteligenciji – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [GitHubovo spremište Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Pročitajte o alatima usluge Azure Machine Learning za osiguravanje pravednosti:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Zadatak

[Istražite RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->