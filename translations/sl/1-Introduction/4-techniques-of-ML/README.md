# Tehnike strojnega učenja

Proces ustvarjanja, uporabe in vzdrževanja modelov strojnega učenja ter podatkov, ki jih uporabljajo, se precej razlikuje od številnih drugih razvojnih delovnih tokov. V tej lekciji bomo pojasnili ta proces in predstavili glavne tehnike, ki jih morate poznati. Spoznali boste:

- Na visoki ravni razumeli procese, ki so podlaga za strojno učenje.
- Raziskali osnovne pojme, kot so »modeli«, »napovedi« in »učni podatki«.

## [Kviz pred predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Strojno učenje za začetnike – Tehnike strojnega učenja](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Kliknite zgornjo sliko za kratek videoposnetek, ki obravnava to lekcijo.

## Uvod

Na visoki ravni je področje ustvarjanja modelov strojnega učenja (ML) sestavljeno iz več korakov:

1. **Odločite se za vprašanje**. Večina procesov strojnega učenja se začne z vprašanjem, na katerega ni mogoče odgovoriti s preprostim pogojnim programom ali mehanizmom, ki temelji na pravilih. Ta vprašanja se pogosto nanašajo na napovedi na podlagi zbirke podatkov.
2. **Zberite in pripravite podatke**. Da bi lahko odgovorili na svoje vprašanje, potrebujete podatke. Kakovost in včasih tudi količina vaših podatkov bosta določili, kako dobro lahko odgovorite na začetno vprašanje. Pomemben del te faze je vizualizacija podatkov. V tej fazi podatke razdelite tudi na učni in testni nabor, s katerima zgradite model.
3. **Izberite metodo učenja**. Glede na vaše vprašanje in naravo podatkov morate izbrati, kako boste učili model, da bo čim bolje odražal vaše podatke in na njih omogočal natančne napovedi. Ta del procesa strojnega učenja zahteva posebno strokovno znanje in pogosto precej eksperimentiranja.
4. **Naučite model**. Z učnimi podatki boste z različnimi algoritmi naučili model prepoznavati vzorce v podatkih. Model lahko uporablja notranje uteži, ki jih je mogoče prilagajati tako, da dajejo prednost nekaterim delom podatkov pred drugimi in tako omogočajo izdelavo boljšega modela.
5. **Ocenite model**. Uporabite še nikoli videne podatke (svoje testne podatke) iz zbranega nabora, da preverite, kako se model obnese.
6. **Uglasitev parametrov**. Glede na uspešnost modela lahko postopek ponovite z drugimi parametri ali spremenljivkami, ki nadzorujejo delovanje algoritmov, uporabljenih za učenje modela.
7. **Napovedovanje**. Uporabite nove vhodne podatke, da preverite natančnost modela.

## Katero vprašanje zastaviti

Računalniki so še posebej dobri pri odkrivanju skritih vzorcev v podatkih. Ta sposobnost je zelo koristna za raziskovalce, ki imajo vprašanja o določenem področju, na katera ni mogoče preprosto odgovoriti z ustvarjanjem mehanizma pravil, ki temelji na pogojih. Podatkovni znanstvenik bi lahko na primer pri aktuarski nalogi izdelal ročno napisana pravila o umrljivosti kadilcev v primerjavi z nekadilci.

Ko pa v enačbo vključimo še številne druge spremenljivke, se lahko model strojnega učenja izkaže za učinkovitejšega pri napovedovanju prihodnjih stopenj umrljivosti na podlagi pretekle zdravstvene anamneze. Bolj prijazen primer bi bilo napovedovanje vremena za april na določeni lokaciji na podlagi podatkov, ki vključujejo zemljepisno širino in dolžino, podnebne spremembe, bližino oceana, vzorce višinskega zračnega toka in še več.

✅ Ta [predstavitev](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) o vremenskih modelih ponuja zgodovinski vpogled v uporabo strojnega učenja pri analizi vremena.  

## Naloge pred gradnjo modela

Preden začnete graditi model, morate opraviti več nalog. Če želite preveriti svoje vprašanje in oblikovati hipotezo na podlagi napovedi modela, morate določiti in konfigurirati več elementov.

### Podatki

Da bi lahko z določeno mero gotovosti odgovorili na svoje vprašanje, potrebujete dovolj veliko količino ustreznih podatkov. Na tej točki morate storiti dvoje:

- **Zberite podatke**. Upoštevajte prejšnjo lekcijo o pravičnosti pri analizi podatkov in jih zbirajte skrbno. Bodite pozorni na vire podatkov, morebitne pristranskosti, ki so v njih prisotne, ter dokumentirajte njihov izvor.
- **Pripravite podatke**. Priprava podatkov obsega več korakov. Če podatki izvirajo iz različnih virov, jih boste morda morali združiti in normalizirati. Kakovost in količino podatkov lahko izboljšate z različnimi metodami, na primer s pretvarjanjem nizov v števila (kot to počnemo pri [Gručenje](../../5-Clustering/1-Visualize/README.md)). Morda boste ustvarili tudi nove podatke na podlagi izvirnih (kot to počnemo pri [Klasifikacija](../../4-Classification/1-Introduction/README.md)). Podatke lahko očistite in uredite (kot bomo storili pred lekcijo [Spletna aplikacija](../../3-Web-App/README.md) lekcija). Nazadnje jih boste morda morali tudi naključno preurediti in premešati, odvisno od uporabljenih tehnik učenja.

✅ Ko zberete in obdelate podatke, preverite, ali vam njihova oblika omogoča odgovoriti na zastavljeno vprašanje. Morda podatki za vašo nalogo ne bodo ustrezni, kot bomo ugotovili v naših [lekcijah o gručenju](../../5-Clustering/1-Visualize/README.md) lekcijah!

### Značilke in ciljna spremenljivka

Ena [značilka](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) je merljiva lastnost vaših podatkov. V številnih naborih podatkov je predstavljena z imenom stolpca, kot so »datum«, »velikost« ali »barva«. Spremenljivka značilke, ki jo običajno predstavljamo kot `X` v kodi, je vhodna spremenljivka, ki se uporabi za učenje modela.

Cilj, ki ga običajno predstavljamo kot `y` v kodi, je odgovor na vprašanje, ki ga želite zastaviti svojim podatkom: decembra, katere **barve** buče bodo najcenejše? V San Franciscu, katere soseske bodo imele najugodnejšo **ceno**? Včasih ciljno spremenljivko imenujemo tudi atribut oznake.

### Izbiranje značilke

🎓 **Izbira značilk in pridobivanje značilk** Kako veste, katero spremenljivko izbrati pri gradnji modela? Verjetno boste izbrali ustrezne spremenljivke za čim učinkovitejši model s postopkom izbire značilk ali pridobivanja značilk. Vendar to ni isto: »Pridobivanje značilk ustvari nove značilke iz funkcij izvirnih značilk, medtem ko izbira značilk vrne podmnožico značilk.« ([vir](https://wikipedia.org/wiki/Feature_selection))

### Vizualizirajte podatke

Pomemben del orodij podatkovnega znanstvenika je zmožnost vizualizacije podatkov z odličnimi knjižnicami, kot sta Seaborn in MatPlotLib. Vizualni prikaz podatkov vam lahko pomaga odkriti skrite korelacije, ki jih lahko izkoristite. Vizualizacije vam lahko pomagajo odkriti tudi pristranskost ali neuravnoteženost podatkov (kot ugotovimo pri [Klasifikacija](../../4-Classification/2-Classifiers-1/README.md)).

### Razdelite nabor podatkov

Pred učenjem morate nabor podatkov razdeliti na dva ali več neenako velikih delov, ki še vedno dobro predstavljajo podatke.

- **Učenje**. Ta del nabora podatkov se uporabi za učenje modela. Predstavlja večino izvirnega nabora podatkov.
- **Testiranje**. Testni nabor podatkov je neodvisna skupina podatkov, pogosto zbrana iz izvirnih podatkov, s katero preverite uspešnost zgrajenega modela.
- **Validacija**. Validacijski nabor je manjša, neodvisna skupina primerov, ki jo uporabite za uglaševanje hiperparametrov ali arhitekture modela, da ga izboljšate. Glede na velikost podatkov in zastavljeno vprašanje vam tega tretjega nabora morda ne bo treba ustvariti (kot omenjamo pri [Napovedovanju časovnih vrst](../../7-TimeSeries/1-Introduction/README.md)).

## Gradnja modela

Z učnimi podatki je vaš cilj z različnimi algoritmi zgraditi model oziroma statistično predstavitev podatkov in ga **naučiti** ga. Pri učenju je model izpostavljen podatkom, na podlagi katerih oblikuje predpostavke o zaznanih vzorcih, jih preverja ter sprejme ali zavrne.

### Odločite se za metodo učenja

Glede na svoje vprašanje in naravo podatkov boste izbrali metodo učenja. Če se poglobite v [dokumentacijo Scikit-learn](https://scikit-learn.org/stable/user_guide.html) — ki jo uporabljamo v tem tečaju — boste odkrili številne načine učenja modela. Glede na svoje izkušnje boste morda morali preizkusiti več različnih metod, da zgradite najboljši model. Verjetno boste šli skozi postopek, v katerem podatkovni znanstveniki ocenijo uspešnost modela tako, da mu posredujejo nevidene podatke, preverijo natančnost, pristranskost in druge dejavnike, ki zmanjšujejo kakovost, nato pa izberejo najprimernejšo metodo učenja za dano nalogo.

### Naučite model

Z učnimi podatki ste pripravljeni, da model »prilagodite«. Opazili boste, da v številnih knjižnicah za strojno učenje najdete kodo »model.fit« — takrat kot polje vrednosti podate svojo značilko (običajno »X«) in ciljno spremenljivko (običajno »y«).

### Ocenite model

Ko je učenje končano (lahko učenje velikega modela zahteva veliko iteracij ali »epoh«), lahko kakovost modela ocenite s testnimi podatki in preverite njegovo uspešnost. Ti podatki so podmnožica izvirnih podatkov, ki jih model še ni analiziral. Izpišete lahko preglednico z merili kakovosti modela.

🎓 **Prileganje modela**

V kontekstu strojnega učenja se prileganje modela nanaša na natančnost njegove osnovne funkcije pri analiziranju podatkov, ki mu niso znani.

🎓 **Podprileganje** in **preprileganje** sta pogosti težavi, ki zmanjšujeta kakovost modela, saj se model podatkom prilega bodisi premalo bodisi preveč. Zaradi tega so njegove napovedi bodisi preveč bodisi premalo usklajene z učnimi podatki. Preprilagojen model preveč natančno napove učne podatke, ker se je naučil tudi preveč podrobnosti in šuma v njih. Podprilagojen model ni natančen, saj ne more natančno analizirati niti učnih podatkov niti podatkov, ki jih še ni »videl«.

![model s preprileganjem](../../../../translated_images/sl/overfitting.1c132d92bfd93cb6.webp)
> Infografika: [Jen Looper](https://twitter.com/jenlooper)

## Uglasitev parametrov

Ko končate začetno učenje, preverite kakovost modela in razmislite o izboljšavah s prilagajanjem njegovih »hiperparametrov«. Več o postopku si preberite [v dokumentaciji](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Napovedovanje

Takrat lahko z novimi podatki preverite natančnost modela. V »uporabnem« okolju strojnega učenja, kjer ustvarjate spletna sredstva za uporabo modela v produkciji, lahko ta postopek vključuje zbiranje uporabniških vnosov (na primer s pritiskom gumba) za nastavitev spremenljivke in pošiljanje modelu za sklepanje ali vrednotenje.

V teh lekcijah boste spoznali, kako uporabiti te korake za pripravo, gradnjo, testiranje, vrednotenje in napovedovanje — vse to in še več so opravila podatkovnega znanstvenika, ki jih boste izvajali na poti do tega, da postanete inženir strojnega učenja za celoten sklad.

---

## 🚀Izziv

Narišite diagram poteka, ki prikazuje korake dela strokovnjaka za strojno učenje. Kje v procesu ste trenutno? Kje predvidevate, da boste naleteli na težave? Kaj se vam zdi preprosto?

## [Kviz po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Pregled in samostojno učenje

Na spletu poiščite intervjuje s podatkovnimi znanstveniki, ki govorijo o svojem vsakodnevnem delu. Tukaj je [eden](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Naloga

[Intervjuvajte podatkovnega znanstvenika](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->