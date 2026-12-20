# Pregled stanja repozitorija

Datum pregleda: **9. december 2026**. Prvotno izhodišče: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Poznejši popravki in preverjanja kandidatov so bili izvedeni na posamezno opredeljenih vejah, opisanih spodaj; to **ni** enotno čisto certificiranje vseh vadnic po popravkih.

Pregled je sledil `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, in `TROUBLESHOOTING.md`. Delni checkout je izključil ustvarjene `translations/` in `translated_images/`. Popravki zadevajo samo angleške izvorne datoteke; ustvarjeni prevodi učnega načrta se morajo znova sinhronizirati prek Co-op Translator. Obstoječi avtorji, zahvale, licenciranje in nadomestna mesta za vaje udeležencev so bili ohranjeni.

## 1. Povzetek

**Splošno stanje: 5/10, začasno.** To je vzdrževalčeva presoja, ne statistična ocena kakovosti. Izvajanje, tehnična pravilnost, povezave, varnostno preverjanje in avtomatizacija vzdrževanja so ocenjeni vsak z 1/2: potrjene so bistvene izboljšave, vendar nobeno od teh področij še ni v celoti potrjeno. Ocene ne smemo razumeti kot odobritev izdaje.

Začetni dnevnik izvajanj vsebuje **51 zvezkov: 20 uspešnih, 22 neuspešnih in 9 blokiranih, ker R ni bil na voljo**. Od 42 zvezkov Python jih je bilo sprva uspešno izvedenih 20; prazne vaje so vključene v te surove številke. Poznejši ciljni ponovni zagoni so potrdili popravljene rešitve, obnovljeno strukturo začetnih predlog, dejanske napovedi Flaska, sklepanje ONNX, aplikacijo kviza in navigacijo Docsify. Uspešno izvedena prazna začetna predloga je le preverjanje razčlenjevalnika/in izvajanja, ne pa dokončanje lekcije.

Odprtih je bilo devet ciljnih zahtevkov PR za popravke. GitHub je pozneje poročal, da je bilo vseh devet združenih; do teh združitev je prišlo zunaj ukazov za združevanje v tej seji. Vseh 25 že odprtih zahtevkov PR je bilo pregledanih z zaščito glave; pregleda dveh izvajanj sta bila posodobljena, ko sta se dolga izvajanja končala. Sedem prvotnih prijav težav je še odprtih; spodaj so navedeni njihova obravnava in osnutki komentarjev.

### 10 največjih preostalih tveganj in odločitev

1. **Uhajanje podatkov pri vrednotenju:** podatki za klasifikacijo so v prvotni izvorni datoteki ponovno vzorčeni pred razdelitvijo na učno/in testno množico. #1069 vsebuje bistveni popravek; združeno preverjanje v Pythonu z #1070 je bilo uspešno, vendar ga mora še pregledati vzdrževalec.
2. **Nepopolna kvalifikacija med jeziki:** devet zvezkov R in devet izvornih datotek Rmd ni bilo izvedenih/ali upodobljenih. Združljivosti paketov R in HTML-ja, ustvarjenega z R, ni mogoče potrditi na podlagi izvajanj v Pythonu.
3. **Zastareli API-ji za ojačitveno učenje:** #Rešitev 1087 za Gymnasium se izvede, vendar je migracija še vedno obstoječi funkcionalni PR, ki ga je treba pregledati. Eno stohastično izvajanje je doseglo povprečno nagrado 190.17; s tem ni bilo dokazano, da je bil CartPole-v1 rešen.
4. **Nerešeni varnostni zaostanki:** izhodišče je vsebovalo 26 opozoril Dependabota in 60 opozoril skeniranja kode. Čiste lokalne revizije izbranih okolij teh opozoril ne odpravijo in ne potrjujejo varnosti celotnega repozitorija.
5. **Ustvarjeni HTML za R:** 57 opozoril skeniranja kode se nanaša na ustvarjeni HTML za R/in vsebino tretjih oseb. Znova ustvarite z uporabo podprtega nabora orodij R in ponovno preglejte; ne urejajte ročno vključenih/minificiranih knjižnic.
6. **Predpogoji za zunanje podatke:** rešitve za ocene hotelov zahtevajo ločeno pridobljen nabor podatkov Kaggle in izpeljane datoteke. Noben predpogoj glede preverjanja pristnosti, licenciranja ali prenosa nabora podatkov ni bil zaobiden.
7. **Semantika ARIMA:** združljivost urnega/tenzorja je popravljena, vendar so popravki osi napovednega obzorja v README/v #1072 ločena odločitev za pregled. Dodatne tabele za cilje ne združite v #1065.
8. **Preostali dolg glede povezav:** 29 edinstvenih zunanjih ciljev je sprva vrnilo 404/410, 32 pa jih ni bilo mogoče preveriti. Enajst opuščenih končnih točk kviza R je bilo zamenjanih, vendar celoten pregled povezav ni bil ponovno izveden na eni sami končni združeni reviziji.
9. **Nepopolna avtomatizirana preverjanja:** trenutni delovni tokovi gradnje ne preverjajo vseh rešitev Python/in R, predpogojev za nabore podatkov ter povezav pri vsakem PR. Samodejno združevanje v repozitoriju je onemogočeno; ni bilo zaobideno.
10. **Poreklo izdaje še vedno uporablja artefakte predloge:** povezava izhoda SLSA je popravljena, vendar delovni tok še vedno ustvarja nadomestne artefakte. Vzdrževalec mora izbrati dejanske predmete izdaje ali opustiti neuporabljeno predlogo.

### Okolje in pokritost

| Področje | Izmerjeni rezultat |
|---|---|
| Python | Izolirano okolje Python 3.11.14; izvajanje izvorne kode v začasnih kopijah |
| Preizkušeni osnovni nabor | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Druga preizkušena izvajalna okolja | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / vsebnik | `Rscript` ni na voljo; Linuxov pogon Docker ni na voljo. Ni mogoče trditi, da je bila izvedena gradnja za R 4.x ali devcontainer |
| Celovitost kviza | 52 angleških ID-jev kviza, 156 vprašanj, natanko en ključ odgovorov za vsako vprašanje |
| Popis povezav | 1.409 pojavitev izluščenih povezav; 570 edinstvenih zunanjih URL-jev: 509 uspešnih, 29 HTTP 404/410, 32 blokiranih/nepreverjenih; štirje dejansko manjkajoči notranji cilji |
| Docsify | Upodobljena različica 4.13.1; korenska stranska vrstica je imela 19 povezav; navigacija lekcije z orodji za regresijo je bila upodobljena s 15 povezavami v stranski vrstici in ID-ji kviza 9/10 |
| Pregled vsebine | Ciljni tehnični pregled napak, API-jev, vrstnega reda vrednotenja, semantike napovedovanja in kvizov; ne gre za izčrpno neodvisno preverjanje vsake trditve v besedilu, grafikona ali navedbe avtorstva |

Odvisnosti/popis uvozov vključuje pomožne funkcije in celice zvezkov Python, manifest zahtev za Python, oba manifesta npm/in zaklepni datoteki ter deklaracije knjižnic R. Spodnje številke in zastareli API-ji so zanesljivejši od predpostavke, da je vsaka deklarirana odvisnost neodvisno zaklenjena na različico ali preizkušena.

## 2. Rezultati po posameznih lekcijah

Tabela ločuje izvedeno rešitev od začetne predloge z vajami. **R blokiran** pomeni, da niso bili preverjeni niti zvezek R niti ustrezna datoteka Rmd. **N/A** pomeni, da v tej lekciji ni ustreznega zvezka, ne pa, da je bilo njeno besedilo neodvisno potrjeno.

Stolpec o nedelujočih povezavah šteje edinstvene zunanje cilje, ki so v prvotnem posnetku vrnili 404/410 znotraj drevesa te lekcije. Ničla ne izključuje blokiranih zahtev, vsebine z napačnim odzivom 404, splošnih povezav na domačo stran kviza ali manjkajočih notranjih ciljev. Vseh 26 ocenjenih parov README-ja angleških lekcij in kvizov je bilo popravljenih in preverjenih glede na trenutne naslove v #1097.

| Lekcija | Izvajanja (Py/R) | Težave s pravilnostjo / Omejitve | Zastareli API-ji | Nedelujoče povezave, izhodišče | Ukrepi |
|---|---|---|---|---:|---|
| 1. Uvod v strojno učenje | N/A / N/A | Trije pojmi v kvizu so potrebovali natančnejše besedilo; brez trditve, da vse strojno učenje posnema možgane | Pri ciljnem pregledu besedila ni bila ugotovljena nobena | 0 | #1104 spremeni štiri nize v angleškem kvizu |
| 2. Zgodovina strojnega učenja | N/A / N/A | Pri ciljnem tehničnem pregledu ni bila ugotovljena nobena napaka; zgodovinske trditve niso bile izčrpno ponovno preverjene z viri | N/A | 0 | Povezave v kvizu popravljene; ohraniti nadaljnji pregled vsebine |
| 3. Pravičnost | N/A / N/A | Zamenjave virov o odgovorni umetni inteligenci so bile neodvisno razrešene | Cilji opuščenih virov | 0 | #1046 pregledan; samodejno združevanje zavrnjeno zaradi pravilnika repozitorija |
| 4. Tehnike strojnega učenja | N/A / N/A | Ciljno preverjanje ni odkrilo napake; ne gre za popolno potrditev pravilnosti | N/A | 0 | Povezave v kvizu popravljene |
| 5. Orodja za regresijo | Rešitev uspešno izvedena; uspešno je prestal tudi preizkus začetne predloge / R blokiran | Prazna začetna predloga mora ostati vaja, ne pa kopirana rešitev | Nič ne ovira rešitve Python | 1 | #1096 združen; preverjanje R je še vedno potrebno |
| 6. Regresijski podatki | Začetna predloga Python/rešitev uspešno izvedena / R blokiran | Nova napaka pri izvajanju ni bila ugotovljena | Noben blokirajoči API za Python ni bil odkrit | 0 | Ohraniti razliko med izhodom rešitve in začetniško vajo |
| 7. Linearna in / polinomska regresija | Python uspešen / R blokiran | Predlagana zamenjava v #1057 kaže na razdelek o logaritemski transformaciji | Povezava do vira, ne API modela | 3 | Objavljen predlog sidra za polinom; #1048 obravnava več povezav R/in slik |
| 8. Logistična regresija | Python uspešen / R blokiran | Nova napaka pri izvajanju ni bila ugotovljena | Odstranjeni cilj dokumentacije pandas je treba nadomestiti z ustrezno povezavo | 1 | Ohraniti semantiko modela; dokončati preverjanje R in/povezav |
| 9. Spletna aplikacija UFO | Rešitev uspešno izvedena; uspešno je prestal tudi preizkus začetne predloge / N/A | Preverjanja dejanske napovedi in/vrstnega reda značilk so bila uspešna po popravkih preverjanja/nastavitve; brez trditev o točnosti | V nespremenjenem zvezku za učenje so še vedno opozorila | 0 | #1096 in #1100 sta združena |
| 10. Uvod v klasifikacijo | Rešitev uspešno izvedena; ponovljeno je bilo tudi izvajanje s kandidatskimi popravki / R blokiran | SMOTE mora slediti razdelitvi izvirnih podatkov; staro uravnoteženo datoteko CSV je treba znova ustvariti | Popravek vrstnega reda vrednotenja, ne zgolj sintakse | 2 | #1069 pregledan; štiri združena izvajanja rešitve Python so bila uspešna |
| 11. Prvi klasifikatorji | Izhodišče neuspešno; kandidatska rešitev uspešna / R blokiran | Ohraniti izrecen namen OvR in odstraniti zastareli argument | Odstranjeno `multi_class` | 3 | #1070 + #Združeno izvajanje 1069 je bilo uspešno; ne gre za neodvisni CI na glavi PR |
| 12. Dodatni klasifikatorji | Rešitev uspešno izvedena; uspešen tudi ponovni kandidatski zagon / R blokiran | Podeduje težavo z vrstnim redom vrednotenja/podatkov za klasifikacijo | Ni bila ugotovljena ločena blokirajoča težava API-ja | 2 | #1069; R in izvorne povezave je treba še preveriti |
| 13. Uporabljena klasifikacija | Rešitev uspešno izvedena; izvorno in brskalniško sklepanje ONNX je bilo uspešno / N/A | Enaka skrb glede uhajanja podatkov; preizkus sklepanja ni preverjanje točnosti | Obstoječe izvajalno okolje CDN v brskalniku je prav tako naložilo model | 0 | #1069 pregledan; vektor sojine omake je dal rezultat `japanese` v obeh izvajalnih okoljih |
| 14. Vizualizacija gručenja | Izhodišče neuspešno; popravljena celotna rešitev uspešna / R blokiran | Izračun korelacije omejiti na številske značilke | `corr` mešanih tipov; seaborn `FacetGrid(size=...)` | 3 | #1098 združen; preverjanja invariant numeričnega/grafa uspešna |
| 15. K-means | Izhodišče neuspešno; popravljena celotna rešitev uspešna / R blokiran | Zvezek za preizkuševalce napačno obravnava zvezno ciljno spremenljivko kot klasifikacijsko; namerno ni bil preoblikovan | Pozicijski argument za seaborn `lineplot`; celica z besedilom označena kot Python | 2 | #1098 združen; preverjanja komolčne metode/in gručenja uspešna; za zvezek preizkuševalcev je potrebna odločitev o modeliranju |
| 16. Uvod v NLP | N/A / N/A | Poleg paketov Python je treba namestiti tudi vire NLTK | Korpusni/predpogoji za vire | 0 | Namestitve paketov ne obravnavajte kot namestitve korpusa |
| 17. Naloge NLP | N/A / N/A | Za primere, ki vsebujejo samo besedilo, ni bila podana nobena ciljna trditev o izvajanju | Cilj zunanjega korpusnega/vira je opuščen | 1 | Izbrati nadomestni vir |
| 18. Prevajanje in / analiza sentimenta | V izhodišču ni bilo lokalnega besedila; vseh šest celic rešitve je pozneje uspešno prestalo izvajanje s predpogoji / N/A | Knjiga v javni domeni + `punkt_tab` je obvezno; nadomestna prevajalska storitev je omejevala hitrost zahtevkov | Odstranjeno `TextBlob.translate()` iz besedila | 0 | #1071/#1062 pregledan; odobritev odvisnosti še ni javno razrešena |
| 19. Ocene hotelov 1 | Preizkus začetne predloge uspešen; rešitev blokirana zaradi predpogoja / N/A | Potreben je nabor podatkov Kaggle; celotna rešitev ni bila preverjena | Sklepov o API-ju ni, razen blokade zaradi podatkov | 0 | #1096 združen; pridobiti dovoljen nabor podatkov in ponoviti izvajanje |
| 20. Ocene hotelov 2 | Preizkus začetne predloge uspešen; tri rešitve blokirane zaradi predpogojev / N/A | Izvorni/podatki o hotelih, filtrirani iz vira, so obvezni; točnost izhoda ni preverjena | Sklepov o API-ju ni, razen blokade zaradi podatkov | 0 | #1096 združen; po dovoljeni pripravi podatkov izvedite vse stopnje |
| 21. Uvod v časovne vrste | Izhodišče neuspešno; celotna popravljena rešitev je bila uspešna v 46.25 s / N/A | Preverjeno je bilo natančno ohranjanje vhodnih podatkov z 26.304 vrsticami | Velike črke pri urni frekvenci | 0 | #1101 združen; zajete so vse kopije pomožnih datotek |
| 22. ARIMA | Izhodišče neuspešno; celotna rešitev za združljivost je bila uspešna v 581.67 s / N/A | Napovedno obzorje/besedila/težava z osmi ostaja ločena; navedeni MAPE je odvisen od posameznega izvajanja | `H` frekvenca, odstranjena `as_matrix` | 0 | #1101 združen; #1072 pregledan, #1065 zahteva spremembe |
| 23. SVR | Izhodišče neuspešno; rešitev uspešna v 45.81 s / N/A | Delovni zvezek namenoma konča pri `x_train, y_train = None`; ne gre za napako dokončane rešitve | Odstranjeno `as_matrix`, privzete urne vrednosti | 0 | #1101 združen; opozorilo glede imen značilk ostaja |
| 24. Q-learning | Izhodišče neuspešno; obe kandidatski rešitvi uspešni / N/A | Glavni del 78.5 s, naloga 156.9 s; stohastični časi in izhodi niso deterministična zagotovila | Odstranjeno `np.float`; zamik v README | 0 | #1088 pregledan na podlagi dokazov iz končnega celotnega izvajanja |
| 25. Gym | Izhodišče neuspešno; celotna kandidatska rešitev uspešna v 1,207.9 s / N/A | 100.000 učnih epizod; povprečna nagrada pri vrednotenju 190.17/100 epizod, ne trditev, da je naloga rešena | Gym v Gymnasium; API-ji reset/step/in render | 1 | #1087 pregledan; združiti #1082; namizni uporabniški vmesnik ni preverjen |
| 26. Uporabe v resničnem svetu | N/A / N/A | Pri ciljnem pregledu ni bila ugotovljena nobena tehnična napaka | Viri za uvajanje/in segmentacijo so opuščeni | 2 | Povezave kviza popravljene; izbor virov ostaja odprt |
| Dodatek z dodatnimi nasveti za odpravljanje napak | N/A / N/A | Ni določenega angleškega para kviza; ne izmišljajte si ID-jev ocenjevanja in ne uporabite nepovezanih | N/A | 0 | Lastnik učnega načrta mora odločiti, ali gre za ocenjevalno lekcijo ali neocenjevani dodatek |
| Dodatek: osnove PyTorcha | Celoten zvezek se je uspešno izvedel v 18,6 s / N/A | Izvedba ne pomeni popolnega pedagoškega/potrdila vsebine | V preizkušenem PyTorchu ni blokirajočega API-ja | Glejte osnovni inventar | Ohranite ločeno od 26 klasičnih ocen strojnega učenja |

Vseh 27 datotek README za lekcije/v dodatkih je vsebovalo oznake za nalogo/izziv/ali preverjanje znanja. To strukturno preverjanje ne dokazuje kakovosti ali popolnosti posamezne vaje. Osnovna navigacija navaja 25 oštevilčenih lekcij in dva dodatka, medtem ko repozitorij opisuje 26 ocenjenih lekcij; to predstavitev pojasnite, ne da bi spreminjali navedbe avtorstva ali si izmišljali ocenjevanja.

### Preverjanja aplikacije

Popravek za Flask vključuje deset namenskih testov, ki v začasnem podatkovnem drevesu uporabljajo model, naučen iz dejanskega zvezka z rešitvijo. Zajemajo veljavne/preurejene/decimalne značilke, točno število elementov, manjkajoče/odvečne/podvojene/nenumerične/neštevilske/in zunaj dovoljenega obsega podane vrednosti, vključujoče meje, lokacijo modela pri zagonu iz drugega delovnega imenika, navodila za manjkajoči model ter neposredni zagon brez razhroščevalnega načina. Stara sledena datoteka pickle ni bila zamenjana ali predstavljena kot prenosljiv model.

Uporabljeni model ONNX za klasifikacijo se je naložil v ONNX Runtime 1.32.0 in vrnil `thai` pri preizkusnem vnosu ničelnega vektorja float32 oblike `(1, 380)`. Prava spletna aplikacija je prav tako naložila izvajalno okolje CDN/model: izbira sojine omake je dala rezultat `japanese`, ki se ujema z izvornim sklepanjem, pri katerem je nastavljena značilka 327. Prazna izbira je prikazala pričakovano sporočilo za preverjanje, pri čemer ni bilo zabeleženih napak pri sklepanju. To so preizkusi nalaganja,/vnosa/izhodov in uporabniškega vmesnika, ne pa preverjanje točnosti ali vseh kombinacij vhodov.

## 3. Razvrščanje težav

Vseh sedem odprtih težav je bilo pridobljenih z `gh issue list --state open --limit 500` in strukturiranimi polji. Vseh sedem je veljavnih glede na ustrezno izvirno osnovo; nobena ni bila tiho zaprta kot zastarela ali označena kot odpravljena zgolj zato, ker obstaja kandidatni PR.

Spodnji komentarji so osnutki in niso bili objavljeni kot komentarji težav. Oznake so priporočila, ne trditve, da so bile oznake uporabljene. V teh javnih komentarjih o težavah ni prostora za informacije o ranljivostih.

| # | Naslov | Kategorija | Ponovitev / stanje | Priporočeni ukrep |
|---|---|---|---|---|
| #1084 | Povezava do podatkovnega nabora za nalogo ne deluje (Pesniško dovoljenje / Emily Dickinson) | Nedelujoča povezava / predpogoj glede podatkov | Veljavno; nadomestna končna točka PoetryDB je vrnila 446 pesmi, lokalni preizkus sentimenta pa je uspel | Povezava #1085; pregled vzdrževalca, nato zaprite po združitvi/potrjeno |
| #1081 | 8-Utrjevanje/2-Gym je zastarel | Napaka / odvisnost | Veljavna napaka starega API-ja; #kandidatna rešitev 1087 se v celoti izvede | Združite #1087/#1082; migracije ne združite samodejno |
| #1063 | 7-Časovne vrste/2-Napake ARIMA | Vsebina / pravilnost napovedi | Veljavno vprašanje glede horizonta/in grafa, neodvisno od popravka združljivosti s pandasom | Preglejte #1072; dajte prednost pred #1065; pustite odprto, dokler ne preverite pomenskega popravka |
| #1061 | v textblob manjka funkcija translate | Napaka / odstranjen API | Veljavno pri trenutnem TextBlobu; predlagana zamenjava je naletela na omejevanje zahtev | Združite #1071/#1062; odločitev glede odvisnosti ostane zasebna |
| #1059 | multi_class uporabljeno v vadnici, zastarelo v sklearn 1.5 | Napaka / odstranjen API | Trenutna rešitev ni uspela; kandidatna rešitev z izrecnim OvR je uspela | Preglejte #1070 z #1069; dajte prednost pred #1060 |
| #1056 | Povezava do primera polinomske regresije je zastarela | Nedelujoča povezava | Veljavno; predlagana nova stran deluje, vendar je napačen njen razdelek | Uporabite predlog v vrstici pri #1057; primerna manjša dokumentacijska naloga, zanjo že obstaja aktiven PR |
| #1055 | SMOTE pred train_test_split kontaminira vrednotenje | Vsebina / pravilnost vrednotenja | Veljavno; sintetični vzorci ne smejo biti del porazdelitve testnih podatkov | Preglejte #1069, znova ustvarite podatke in preglejte metrike; ni primerna sprememba modeliranja za začetnike |

**Osnutek za #1084:** »Hvala, ker ste opozorili na to. Povezavo do korpusa za nalogo je treba zamenjati. Preveril sem končno točko PoetryDB, predlagano v #1085: JSON vsebuje naslove in vrstice pesmi, primer sentimenta TextBlob pa/deluje z datoteko, shranjeno lokalno. Prosimo, preglejte to omejeno zamenjavo; težava naj ostane odprta, dokler posodobitev naloge ni združena in potrjena.«

**Osnutek za #1081:** »Potrjeno glede na trenutne odvisnosti. Celotna rešitev #1087 zdaj deluje z Gymnasiumom, vključno s 100.000 učnimi epizodami in izhodom GIF v okolju brez grafičnega vmesnika. To potrjuje izvedbo, ne pa uspešno rešitve naloge ali prikaza na namizju. Prosimo, združite spremembe, ki se prekrivajo z #1082, in zaprite to težavo šele po pregledu in združitvi migracije.«

**Osnutek za #1063:** »Potrjeno. Popravki združljivosti v #1101 sami po sebi ne odpravijo semantike ciljnih vrednosti napovedi in grafov v datoteki README. #1072 obravnava te pomisleke; #1065 namesto tega doda dodatno ciljno vrednost za trikorakni horizont. Pred zaprtjem preverite horizonte 1 in 3 ter uskladite datoteko README in rešitev.«

**Osnutek za #1061:** »Potrjeno: trenutni TextBlob ne ponuja več translate(). #1071 ponuja ločeno odvisnost za prevajanje, medtem ko #1062 zaradi starega klica ni izvedljiv. Zahteva za zamenjavo v živo je bila med pregledom omejena, zato ne trdimo, da je v celoti ustrezno opredeljena. Pred zaprtjem se prosimo dogovorite o podprtem pristopu za izbirno storitev.«

**Osnutek za #1059:** »Potrjeno v trenutnem okolju scikit-learn. Ko sta skupaj uporabljena #1070 in ločen popravek vrstnega reda vrednotenja v #1069, se izvedejo vse štiri rešitve klasifikacije v Pythonu. To so dokazi na podlagi kombiniranega popravka, ne pa neodvisni CI za glave PR-jev. Prosimo, preglejte spremembo z izrecnim OneVsRestClassifier namesto da ohranite zastareli primarni klic.«

**Osnutek za #1056:** »Potrjeno. Predlagana nadomestna stran v #1057 obstaja, vendar njen odlomek vodi do logaritemske transformacije namesto do primerov polinomskih modelov. Predlog v vrstici zdaj kaže na obstoječi razdelek polynomial-regression-examples. Prosimo, uporabite ta ciljni popravek in ponovno sinhronizirajte samodejno ustvarjene prevode iz angleščine.«

**Osnutek za #1055:** »Potrjeno. Razdelitev po ponovnem vzorčenju ogrozi porazdelitev pri vrednotenju. #1069 prestavi ponovno vzorčenje na učne podatke; z njim in #1070 se izvedejo vsi štirje zvezki rešitev v Pythonu. Prosimo, znova ustvarite prvotni neuravnoteženi očiščeni CSV, namesto da uporabite že uravnotežen artefakt, in pred zaprtjem preglejte metrike na zadržanih podatkih.«

## 4. Pregled zahtevkov za združitev

Izvirni inventar je uporabljal `gh pr list --state open --limit 200`. Vseh 25 obstoječih PR-jev je bilo pregledanih glede obsega, revizije glave, preverjanj, CLA, konfliktov,/stanja združitve, ustvarjenih prevodov in starosti. Pregledi so bili objavljeni šele po potrditvi, da je bil PR ob pregledu še vedno odprt pri pregledani glavi; napačno sidro za polinomski primer je prejelo dejanski predlog GitHuba v vrstici.

Stolpec CI spodaj vsebuje preverjanja, ki jih je GitHub prikazal v zajetem posnetku stanja. Uspešno preverjanje CLA ali CodeQL ne pomeni izvedbe zvezka. Izvirni metapodatki za združitev so navajali, da je združitev mogoča, vendar je blokirana zaradi obveznega pregleda; poznejši odgovori s seznama so včasih vrnili/, kar ni dokaz, da sta konflikt ali zahteva po pregledu izginila. `UNKNOWN`’

Starost in nedejavnost sta razliki v koledarskih dneh do 9. decembra 2026, izračunani iz časov ustvarjanja in/posodobitve, zajetih pred objavo teh pregledov. Ne gre za meritve pretečenih ur ali razlog za samodejno zaprtje sicer veljavnega popravka.

<!-- PR_TABLE -->

| # | Naslov | Starost / dni nedejavnosti | Posnetek stanja CI | Tveganje | Odločitev / dejanski pregled |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Popravi odstranjeni np.float in napako pri zamiku v 1-QLearning | 8 / 8 | licenca/cla: SUCCESS | Funkcionalna sprememba lekcije | Celoten kandidat je uspešno prestal preverjanje; pregled človeka; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migriraj lekcijo 2-Gym s starega Gyma na Gymnasium | 8 / 8 | licenca/cla: SUCCESS | Funkcionalna migracija; nenujno učenje | Celoten kandidat je uspešno prestal preverjanje; združite z #1082; pregled človeka; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Popravi nalaganje urnih podatkov v pandas 3 | 8 / 8 | licenca/cla: SUCCESS | Delna pokritost združljivosti | Priporočilo: zaprite; nadomeščen z združenim #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Obnovi možnost prenosa korpusa poezije za nalogo analize sentimenta v NLP | 13 / 13 | licenca/cla: SUCCESS | Majhna sprememba dokumentacije podatkovnega vira | Končna točka/lokalni sentiment preverjen; odločitev vzdrževalca; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Posodobitev kode v datoteki README za gručenje | 19 / 19 | licenca/cla: SUCCESS | Mešan obseg poteka dela; neveljaven zvezek | Zahtevane spremembe; razdelite/in odstranite nadomeščene spremembe; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migriraj primere Gym na Gymnasium | 31 / 18 | licenca/cla: QUEUED | Prekrivajoča se funkcionalna migracija | Združite z #1087; ločena glava ni bila izvedena; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | vzdrževalna sprememba(internacionalizacija): sinhroniziraj prevode z najnovejšimi spremembami izvornih datotek | 33 / 32 | Analiza (actions): SUCCESS; Analiza (javascript-typescript): SUCCESS; Analiza (python): SUCCESS; licenca/cla: QUEUED; CodeQL: SUCCESS | Ustvarjeni prevodi; zunaj obsega urejanja | Pregled prevajalskega vzdrževalca; brez samodejne združitve; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Popravi ciljne vrednosti napovedi ARIMA in osi grafov | 33 / 0 | Analiza (actions): SUCCESS; Analiza (javascript-typescript): SUCCESS; Analiza (python): SUCCESS; CodeQL: SUCCESS; licenca/cla: SUCCESS | Pravilnost napovedi | Predlagano preverjanje/horizonta in grafa; pregled človeka; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Zamenjaj odstranjeni API za prevajanje v TextBlobu | 33 / 0 | Analiza (actions): SUCCESS; Analiza (javascript-typescript): SUCCESS; Analiza (python): SUCCESS; CodeQL: SUCCESS; licenca/cla: SUCCESS | Nova storitev/odvisnost; omejevanje zahtev med izvajanjem | Predlagane spremembe; čaka se na zasebno odločitev glede odvisnosti; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Zamenjaj zastareli parameter LogisticRegression multi_class Analiza | 33 / 0 | actions (: SUCCESS; Analiza)javascript-typescript (: SUCCESS; Analiza)python (: SUCCESS; CodeQL: SUCCESS; licenca)cla: SUCCESS/Odstranjeni API; ohrani semantiko OvR | Kombinirani zagoni Pythona so uspeli; pregled človeka; | COMMENT [Uporabi SMOTE šele po razdelitvi učnih in testnih podatkov](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Analiza | 33 / 0 | actions (: SUCCESS; Analiza)javascript-typescript (: SUCCESS; Analiza)python (: SUCCESS; CodeQL: SUCCESS; licenca)cla: SUCCESS/Uhajanje pri vrednotenju | metrike / Kombinirani zagoni Pythona so uspeli; čaka se na pregled | R/COMMENT [Popravi izhodno tabelo in grafe lekcije ARIMA](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | licenca | 33 / 33 | cla: SUCCESS/Napačna četrta ciljna vrednost | Zahtevane spremembe; dajte prednost pred | Popravi primer prevajanja TextBlob v 3-Translation-Sentiment #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] licenca | 35 / 33 | cla: SUCCESS/Vaje še vedno ni mogoče izvesti | Združite podprt pristop z | COMMENT #1071; [Popravek:](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | napaka zaradi zastarelega parametra multi_class licenca | 38 / 32 | cla: SUCCESS/Zastareli glavni klic je ohranjen | Zahtevane spremembe; dajte prednost pred | Popravi nedelujočo povezavo do primerov polinomske regresije #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | licenca (#1056) | 41 / 33 | cla: SUCCESS/Cilj je napačen podrazdelek | Zahtevane spremembe; objavljen predlog zamenjave v vrstici; | COMMENT [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | SPLETNA APLIKACIJA | 57 / 33 | licenca/cla: QUEUED | Nepovezan osnovni projekt, ki ni vključen v integracijo | Priporočilo: zaprite ali ločite predlog z omejenim obsegom; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Popravi prazen zvezek z obnovitvijo veljavne strukture JSON (#1010) | 62 / 33 | licenca/cla: QUEUED | Delujoča rešitev nadomesti vajo za učeče se | Priporočilo: zaprite; nadomeščen z #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Popravi napačne poti do slik in povezave v zvezkih rešitev za R | 63 / 33 | licenca/cla: SUCCESS | Dokumentacijske povezave v izvornih datotekah R | Predlagano ponovno osnovanje; izris R ni na voljo; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Poveži STAT 501 Polynomial Regression Examples z aktualno stranjo | 72 / 33 | licenca/cla: SUCCESS | Ustvarjeni prevodi; napačen podrazdelek | Zahtevane spremembe; uskladite angleški popravek; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Zamenjaj ukinjeno povezavo Microsoft Responsible AI | 72 / 26 | licenca/cla: SUCCESS | Trivialna sprememba povezave do vira | Zavrnjena varovana samodejna združitev; odločitev vzdrževalca; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | popravi zastarelo uporabo pandsa as_matrix uporaba | 88 / 33 | licenca/cla: SUCCESS | Delna/podvojena sprememba pomožne funkcije | Priporočilo: zaprite; nadomeščen z #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Dodajte hitri začetek za GitHub Codespaces in načrt učnih poti v README | 88 / 33 | licenca/cla: USPEŠNO | obsežna dopolnitev nastavitev/načrta | Predlagana razdelitev/pojasnilo zahtev; pregled skrbnika; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | popravek(dokumentacije): posodobitev oblikovanja besedila v beležnici 2-Regression tools | 90 / 33 | licenca/cla: V ČAKALNI VRSTI | Delujoč primer nadomesti začetni primer | Priporočam zaprtje; nadomeščen z #1096; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Zamenjaj as_matrix() z to_numpy() za polja | 121 / 33 | licenca/cla: USPEŠNO | Podvojena sprememba osrednje pomožne funkcije | Priporočam zaprtje; nadomeščen z #1101; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Zamenjaj as_matrix() z to_numpy() zaradi združljivosti | 121 / 33 | licenca/cla: USPEŠNO | Samo ena lokalna pomožna funkcija | Priporočam zaprtje; nadomeščen z #1101; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Dejanja združitve

Edini poskus združitve je bil zaščiten z `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, potem ko je bil preverjen njegov omejeni obseg in cilji nadomestitev. GitHub ga je zavrnil, ker samodejna združitev za ta repozitorij ni omogočena. Temu ni sledila takojšnja združitev, uporaba drugega API-ja za združevanje, prisilni potisk ali obid zaščite.

Ta seja ni samodejno združila nobene migracije glavne različice, spremembe poteka dela, ustvarjene PR-je za prevode ali vsebinske spremembe modeliranja. GitHub je pozneje poročal o združitvah na novo odprtih PR-jev s popravki; njihova trenutna stanja so navedena spodaj, ne da bi bila ta zunanja dejanja združitve pripisana temu pregledu.

## 5. Varnostne ugotovitve in omejitve

Zapisi občutljivih pregledovalnikov in raziskave uporabljivosti so bili shranjeni v zasebnih artefaktih seje. V javnih prijavah ni bilo objavljenih podrobnosti o ranljivostih. Zasebni osnutek triaže, usmerjen na MSRC, **ni** oddano varnostno obvestilo in ne trdi, da so bile ugotovitve pregledovalnika potrjene kot izkoristljive ranljivosti.

Izhodiščno stanje je imelo **26 odprtih opozoril Dependabot** (3 kritična, 8 visokih, 13 srednjih, 2 nizki), **60 odprtih opozoril pregledovanja kode** (43 visokih, 17 srednjih), v zajetem odgovoru API-ja pa ni bilo vrnjenih zapisov opozoril pregledovanja skrivnosti. Števila različnih pregledovalnikov se prekrivajo in jih ni dovoljeno seštevati v število edinstvenih izkoristljivih ranljivosti. Prazen odgovor pregledovanja skrivnosti ne dokazuje, da v zgodovini ni nobene skrivnosti.

| Resnost | Področje | Ugotovitev / stanje dokazov | Popravek ali naslednji korak | PR |
|---|---|---|---|---|
| KRITIČNO / VISOKO / SREDNJE / NIZKO, določil pregledovalnik | Opozorila o odvisnostih | 26 opozoril v izhodiščnem stanju; vpliv na celoten repozitorij in odprava nista bila ugotovljena | Znova preglejte združene grafe; preostala opozorila, specifična za manifeste, obravnavajte zasebno | #1102 nadomesti graf kviza, ne pa vseh odvisnosti repozitorija |
| VISOKO / SREDNJE, določil pregledovalnik | Pregledovanje kode | 60 opozoril v izhodiščnem stanju; 57 se nanaša na ustvarjeno vsebino HTML R/vsebina prodajalca | Znova ustvarite z orodji R, ki jih je mogoče podpreti, in ponovno preglejte; preostale zapise prve osebe ocenite zasebno | Brez splošnega zavračanja opozoril ali ročnega popravka pomanjšane knjižnice |
| Ugotovitev revizije odvisnosti, ne trditev o izkoriščanju | Graf npm kviza | Prvotna revizija: 41 ugotovitev; novi zaklenjeni graf: prijavljenih nič | Uspešni so bili čista namestitev, gradnja, lint, ciljni preizkusi in celovit pregled brskalnika | #1102 |
| NIZKA utrditev | Obsegi žetonov obstoječega poteka dela | Zaklepanje/Gradnji SLSA so manjkali izrecni najmanjši obsegi | Opravilo za zaklepanje prijav lahko piše samo v prijave; privzete pravice gradnje so bile nastavljene samo za branje; obstoječi obsegi provenience so bili ohranjeni | #1103 |
| NIZKA pravilnost / celovitost | Izhod poteka dela za provenienco | Korak za zgoščeno vrednost je ustvaril drug ključ od tistega, ki ga je uporabljal porabnik izhoda opravila | Povežite ustvarjeni `digests` ključ in preverite dejanske zgoščene vrednosti datotek | #1103; o dejanskih predmetih izdaje je še vedno treba odločiti |
| Utrditev, oddaljeno izkoriščanje ni bilo ugotovljeno | Lokalni učni primer Flask | Vhod/nastavitev/obnašanje razhroščevalnika je bilo krhko; opaženo je bilo samo nalaganje zaupanja vrednega lokalnega modela | Imenovane, končne/funkcije z omejenimi obsegi, izrecne napake, deterministična pot do modela in zagon brez razhroščevalnika | #1100 |
| Nepotrjena uporabljivost | Izbirna odvisnost, namenjena samo preverjanju | Odprti obseg v zgodovinskem varnostnem obvestilu je povzročil dodatno zastavico; zlonamernost poznejše različice ni bila ugotovljena | Dodatek je bil odstranjen, ne da bi bilo varnostno obvestilo utišano; obnovljena revizija okolja ne poroča o ničemer; zasebno nadaljnje preverjanje je ohranjeno | Ta pregled ni dodal nobene nove odvisnosti iz tega poskusa |
| Nepreverjeno | Orodja PDF v korenu | Revizija npm v korenu ni uspela z napako "must provide string spec" tako pri poskusu prek obeh nastavljenih registrov kot pri neposrednem poskusu | Popravite/ločeno ponovite revizijo/grafa orodij; to ni čist rezultat | Nadaljnje preverjanje skrbnika |

Vseh pet pregledanih trenutnih potekov dela je že uporabljalo sklice na dejanja, določene z zgoščeno vrednostjo objave. Ni bilo ugotovljene `pull_request_target` uporabe ali neposrednega vstavljanja nezaupanja vrednega izraza dogodka v ukaze lupine. Omejeni pregled izvorne kode ne zagotavlja celovitega zagotovila za prihodnje spremembe potekov dela ali notranje delovanje dejanj tretjih oseb.

Končno, izolirano okolje `pip-audit` poroča o nič znanih ranljivostih **po odstranitvi izbirne odvisnosti, namenjene samo preverjanju**. To ne dokazuje, da je bilo prejšnje izvajanje varno, ne potrjuje provenience artefaktov, ne preverja vseh možnih namestitev učencev in ne nadomešča triaže opozoril GitHub. Pred nadaljnjim delom z nezaupanja vrednimi odvisnostmi znova ustvarite začasna okolja za preverjanje.

### Oblika povzetka varnostnega pregleda

Spodnja potrjena ugotovitev o utrditvi je nizke resnosti; ne gre za novo dokazano izkoristljivo ranljivost. Zapisi, ki izvirajo samo iz pregledovalnika, so ločeni od te ugotovitve na ravni izvorne kode.

| # | Resnost | Datoteka | Vrstice | Ranljivost | Zanesljivost |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ NIZKA | `.github/workflows/lock.yml` | 10–11, določen obseg | Manjkal je izrecno določen najmanjši obseg žetona; popravljeno | 10/10 za opažanje glede konfiguracije |

Skrbnik je med pregledom izbral »Popravi vse težave«. Zgoraj navedeni ciljno omejeni popravki so bili izvedeni; nerešena vprašanja uporabljivosti opozoril pregledovalnika, ponovne izdelave R in ustreznosti okolja so izrecno še odprta in niso predstavljena kot odpravljene ranljivosti.

## 6. Odprti PR-ji s popravki

Vsak popravek uporablja ločeno vejo/temo in ohranja celotno predlogo repozitorija za PR-je prevodov z N/A. Izvor kviza v angleščini pod `quiz-app/src/assets/translations/en.json` ni ustvarjen korenski prevod. Izvorne datoteke kviza v drugih jezikih niso bile urejene.

Spodnja stanja so trenutni posnetki, ne obljube glede prihodnjega stanja. Celotni dokazi in preostale omejitve so navedeni v telesu posameznega PR-ja; poročilo je treba posodobiti, namesto da bi vsako poznejšo spremembo repozitorija tiho obravnavali kot del tega pregleda.

<!-- FIX_PR_TABLE -->

| PR | Tema | Trenutno stanje | Preverjanje |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Obnovitev štirih veljavnih praznih začetnih beležnic | ZDRUŽENO | Štirje preizkusi nbformat/povezav/preverjanje z nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Dodajanje povezav 26 angleških parov kvizov README | ZDRUŽENO | 52 naslovov v živo/ID-ji; natančen seznam dovoljenih sprememb samo vsebine |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Združljivost gručenja pandas/in seaborn | ZDRUŽENO | Dve celotni rešitvi in graf/invarianti gručenja |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Popravilo zastarelih povezav kvizov v angleških izvornih datotekah R | ZDRUŽENO | 14 datotek / 22 zamenjav; 11 naslovov aktivnih končnih točk |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Vnosi za napovedovanje Flask in lokalna nastavitev | ZDRUŽENO | 10 regresijskih preizkusov z dejanskim modelom |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Pomožna funkcija za časovne vrste/združljivost nalagalnika | ZDRUŽENO | Pet pomožnih funkcij, trije ciljni preizkusi, tri celotne rešitve |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Izvajalno okolje Vue za kviz/med izvajanjem/uskladitev gradnje | ZDRUŽENO | Čista namestitev, revizija, preizkusi/lint/gradnja in celovit pregled DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Obsegi potekov dela in izhod provenience | ZDRUŽENO | Dejanski cevovod zgoščenih vrednosti Bash in invarianti YAML/zaklepanja |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Pravilnost uvodnega kviza v angleščini | ZDRUŽENO | Samo štirje nizi; celovitost kviza/lint/gradnja |

Ključna preverjanja izidov:

- Štiri začetne datoteke z nič bajti so postale veljavne, prazne beležnice formata 4. Vse štiri so uspešno prestale preverjanja nbformat in nbconvert; vaje niso bile dopolnjene z rešitvami ali zunanjimi nabori podatkov.
- Vseh 52 ocenjenih končnih točk angleških kvizov README je vrnilo HTTP 200 **in pričakovani H1 kviza**, ne zgolj nadomestne strani SPA. Nadaljnji popravek izvornih datotek R je odpravil 22 zamenjav v 14 datotekah in preveril vseh 11 različnih naslovov končnih točk; ne trdi pa, da je bilo izvajanje R preizkušeno.
- Obe rešitvi gručenja sta se izvedli po popravkih za numerične korelacije, sodobni seaborn in vrste celic. Preverjeno je bilo deset nenaraščajočih vrednosti metode komolca in popolna dodelitev trem gru­čam.
- Vseh pet nalagalnikov časovnih vrst/je ohranilo natančne urne vrednosti in invariante tenzorjev, tudi pri več horizontih. Tri celotne rešitve so uspešno prestale preizkuse; omejitve obstoječega filtra opozoril za imena značilk/in kovariance/so zabeležene v #1101.
- Končni pregled produkcijskega DOM kvizov je zajel vseh 52 angleških kvizov, 156 klikov pravilnih odgovorov, 52 preverjanj povratnih informacij za napačne odgovore, po en kviz v vsakem od sedmih jezikovnih nastavitev, ponastavitve poti, neposredno inicializacijo francoskega jezika, nadomestno uporabo podedovanega ključa za jezikovno nastavitev in prikaz neznane poti. Tudi pri uvedbi v podimenik je bila prikazana francoska vsebina s pravilno osnovno potjo usmerjevalnika/in sredstev.
- Poznejši popravek pravilnosti kviza s štirimi nizi je uspešno prestal preizkuse celovitosti, lint in gradnjo. Ne smemo napačno prikazati, kot da je bil predhodni pregled 52 kvizov v brskalniku izveden po teh naknadnih spremembah besedila.

## 7. Odločitve človeških skrbnikov in nadaljnje delo

Ta pregled ni tiho zapiral prijav, brisal vej drugih sodelavcev, spreminjal avtorstva/ali licenciranja niti ročno urejal ustvarjenih prevodov. Preostale postavke so resnične omejitve preverjanja/in odgovornosti, ne trditve, da je manjkajoči predpogoj nujno napaka v kodi.

Naslednje preverjanje ustreznosti naj uporabi eno združeno revizijo po vključitvi pregledanih popravkov. Ne izračunavajte novega skupnega popolnega rezultata s seštevanjem izvajanj iz različnih vej, okolij, naborov podatkov in pravil izvajanja.

| Odločitev / delo | Zahtevani izid |
|---|---|
| Modeliranje klasifikacije | Pregled #1069/#1070 skupaj, znova ustvarite neuravnoteženo izvorno datoteko CSV, ponovno zaženite Python in R ter ocenite metrike na izločenih podatkih |
| Semantika ARIMA | Pregled #1072 po #1101; preizkusite horizonte 1/in 3 ter grafe; nepravilno alternativo z dodatno ciljno spremenljivko zaprite šele po dogovoru |
| Migracija okrepljenega učenja | Združite #1087/#1082, preglejte prikaz na namizju in dokumentirajte nedeterministično uspešnost učenja; ločeno preučite #1088 |
| Prevajalska vaja | Izberite podprto izbirno storitev/odvisnost po zasebnem pregledu odvisnosti in obravnavi omejitev hitrosti; združite #1071/#1062 |
| Orodna veriga R | Priskrbite R 4.x, pakete CRAN in jedro R za Jupyter; zaženite devet beležnic R in upodobite vseh devet izvornih datotek Rmd |
| Ustvarjeni HTML R | Znova ustvarite in preglejte; zasebno hranite dokaze o uporabljivosti opozoril pregledovalnika |
| Hotelski nabori podatkov | Pridobite podatke pod pogoji, ki veljajo zanje, ustvarite zahtevane filtrirane datoteke in nato izvedite vse faze pregleda hotelov |
| Manjkajoče interne/povezave do virov | Pregled #1048, uporabite #vstavljeni popravek iz 1057 in uredite preostale zunanje vire, navedene v dodatku |
| Struktura ocenjevanja | Odločite, ali se ocenjuje razhroščevanje; uskladite 25 oštevilčenih lekcij in dodatnih zapisov s predstavitvijo 26 ocenjevanj; namenoma sinhronizirajte izvor kvizov v lokaliziranih različicah |
| Izdaja/Orodja PDF | Zamenjajte nadomestne predmete SLSA z dejanskimi artefakti ali odstranite neuporabljeno predlogo; ponovite gradnjo PDF-ja v korenu/preden trdite, da je podprta |
| Pravilnik združevanja | Ohranite trenutno prepoved ali pa prek običajnega pravilnika repozitorija izrecno omogočite samodejno združevanje; nikoli ga ne obidite |
| Popolnost vsebine | Dokončajte neodvisne grafe/prozo/avtorstvo/pregled razpoložljivosti Python-R; pregledi strukturnih označevalcev in izvajanje ne potrjujejo pravilnosti vsake razlage |

### Predlagani CI, ki ni implementiran ali združen

Predlagajte ločen PR/tedenskega poteka dela za preverjanje ustreznosti na `pull_request` in tedenskega urnika z dovoljenji samo za branje kot privzetimi, dejanji, pripetimi na zgoščeno vrednost SHA, omejeno sočasnostjo/časovnimi omejitvami in naloženimi dokazi o neuspehu. Zagnati mora čisto namestitev kviza/preizkuse/lint/gradnjo in preverjanja ustvarjenih sredstev, preverjanja povezav, dokončane rešitve Python prek nbconvert ter beležnice R/in Rmd v opravilu z nastavljenim R 4.x.

Začetne nadomestne vsebine razvrstite ločeno od dokončanih rešitev. Izrecno navedite zahteve glede zunanjih naborov podatkov ter uporabite dovoljene predpomnjene testne podatke ali namenska opravila z omogočenimi podatki; nikoli ne ustvarite navidezno uspešnega rezultata tako, da preskočite neuspele celice kode, globalno utišate opozorila ali tiho uporabite drug nabor podatkov. Poverilnic in omejenih naborov podatkov ne vključujte v izvajanje PR-jev iz razcepov. Ta nadrejeni potek dela je zgolj predlog; #1103 spreminja dva obstoječa poteka dela, ne pa tega predlaganega novega preverjanja.

## Dokazi in dodatek o odvisnostih

Strojno berljivi dokazi so shranjeni v zasebnih artefaktih seje: izhodiščni inventar, rezultati vseh 51 beležnic/časi/dnevniki, izluščeni rezultati povezav, končni rezultati brskalnika, izvajanja kandidatnih PR-jev, preverjanja zgoščenih vrednosti potekov dela, različice odvisnosti/zastareli rezultati in objavljeni ID-ji pregledov. Neobdelani JSON varnostnih opozoril, zasebni zapiski o varnostnem obvestilu in preneseni podatki korpusa niso **bili** zapisani v tem poročilu.

Spodaj ustvarjeni razdelki prikazujejo samo neobčutljive dokaze o izvajanju/odvisnostih/in povezavah. Blokirano ali neuspešno preverjanje je namenoma ohranjeno, namesto da bi ga nadomestil povzetek, ki bi dajal vtis uspeha.

<!-- GENERATED_EVIDENCE -->

### A. Inventar odvisnosti in odločitve glede različic

Spodaj so uvozi Python po potrebi povezani z distribucijami. Moduli standardne knjižnice in lokalni moduli repozitorija so navedeni ločeno; leksikalni inventar uvozov ne more odkriti vseh morebitnih dinamično naloženih odvisnosti. Nameščene različice opisujejo izolirano okolje za pregled, ne pa univerzalne zaklenjene datoteke, vključene v repozitorij.

Strojno berljivi [inventar odvisnosti](../../REVIEW_DEPENDENCIES.json) vključuje uvoze za posamezne izvorne datoteke/preslikave paketov R, vsak vnos v obeh datotekah za zaklepanje npm (brez poverilnic za register/URL-ji), neposredne manifeste, datoteke requirements in izolirano okolje za preverjanje. Vrednosti SHA-256 datotek za zaklepanje povezujejo ta inventar s pregledanimi datotekami.

| Uvoženo v korenu | Distribucija / nameščena različica | Izvorne datoteke |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Pythonova standardna knjižnica | 1 |
| `collections` | Pythonova standardna knjižnica | 5 |
| `common` | modul v repozitoriju | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Pythonova standardna knjižnica | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Pythonova standardna knjižnica | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Pythonova standardna knjižnica | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Pythonova standardna knjižnica | 2 |
| `random` | Pythonova standardna knjižnica | 8 |
| `rlboard` | modul v repozitoriju | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Pythonova standardna knjižnica | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Pythonova standardna knjižnica | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Pythonova standardna knjižnica | 4 |
| `zipfile` | Pythonova standardna knjižnica | 4 |

Edina najdena datoteka z zahtevami za Python, ki je sledena v obsegu, je `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, brez določenih različic. Drugi učni materiali se zanašajo na navodila/za uvoz namesto na popolno skupno zaklepno datoteko.

**Neposredni popis paketov R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Različice/in zastarelost nista bili preverjeni, ker R ni bil na voljo; odvisnosti, ki jih namestijo ti metapaketi, tukaj niso neodvisno pripete na določene različice.

| manifest npm | Neposredna odvisnost | Deklarirani razpon |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Popisana sta bila tako korenski zaklepni seznam kot zaklepni seznam kviza. Korenski manifest PDF navaja docsify-to-pdf 0.0.5; register je prav tako poročal, da je najnovejša različica 0.0.5, kar ne dokazuje, da sta njegovo prehodno drevo odvisnosti ali izvajanje PDF-ja varna. Neuspešna varnostna revizija ostaja nerešena.

| Odvisnost kviza, o kateri je poročal npm outdated | Trenutno | Želeno | Najnovejše v registru |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/prevajalnik 3.6 RC in Vue I18n 12 alpha nista bila sprejeta. Router 5 in ESLint 10 sta dodatna kandidata za nadgradnjo glavne različice; nista bila tiho nadgrajena niti predstavljena kot preizkušena z Router 4 / in preverjanjem z ESLint 9. Vsi obstoječi deklarirani razponi so bili izpolnjeni. Edini nameščeni paket Python, za katerega je bilo navedeno, da je zastarel, je bil mpmath 1.3.0 namesto 1.4.1; nameščeni SymPy zahteva `mpmath>=1.1.0,<1.4`, zato bi slepa nadgradnja kršila to omejitev.

**Zastarele/reproducirane odstranjene vmesnike:** sklearn `multi_class`; urne funkcije pandas `H` in `as_matrix`; NumPy `np.float`; mešanega tipa `corr`; seaborn `FacetGrid(size=...)` in pozicijske `lineplot`; TextBlob `translate`; zastarele pogodbe Gym za ponastavitev/korak/izris. V pregledanih angleških virih časovnih vrst `mean_squared_error(squared=...)` ni bilo klica, zato ni bila uvedena nobena špekulativna zamenjava.

**Odvisnosti/brskalnika s CDN-ja:** Med izvajanjem je bil zaznan Docsify 4.13.1. HTML za kuhinjski model navaja ONNX Runtime Web 1.9.0. Dejanska brskalniška aplikacija je naložila ta izvajalni/model, zavrnila prazen izbor in za sojino omako vrnila japanese, kar se ujema z izvajanjem ONNX v izvornem okolju. Ti preizkusi delovanja ne dokazujejo vseh kombinacij, točnosti, celovitosti CDN-ja ali podpore za prihodnje različice brskalnikov.

### B. Evidenca izvajanja izvirnih beležnic

To so izvirni osnovni rezultati, ne pa posodobljeni seštevki po neodvisnih popravkih. Trajanja so meritve posameznih procesov beležnic in se ne seštevajo v skupni čas izvajanja.

| Beležnica | Osnovni rezultat | Sekunde |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | neuspešno | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blokirano – R ni na voljo | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | uspešno | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | uspešno | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blokirano – R ni na voljo | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | uspešno | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | uspešno | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blokirano – R ni na voljo | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | uspešno | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | uspešno | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blokirano – R ni na voljo | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | uspešno | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | neuspešno | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | uspešno | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | uspešno | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blokirano – R ni na voljo | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | uspešno | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | uspešno | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blokirano – R ni na voljo | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | neuspešno | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | uspešno | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blokirano – R ni na voljo | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | uspešno | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | uspešno | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | uspešno | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | uspešno | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blokirano – R ni na voljo | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | neuspešno | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | uspešno | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blokirano – R ni na voljo | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | neuspešno | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | neuspešno | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | neuspešno | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | neuspešno | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | neuspešno | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | neuspešno | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | neuspešno | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | neuspešno | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | neuspešno | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | neuspešno | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | uspešno | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | neuspešno | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | uspešno | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | neuspešno | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | neuspešno | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | neuspešno | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | neuspešno | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | neuspešno | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | neuspešno | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | neuspešno | 41.7 |
| `PyTorch_Fundamentals.ipynb` | uspešno | 18.6 |

Popisanih je bilo tudi devet izvornih datotek Rmd, vendar niso bile upodobljene. Izvirne napake, opozorila in izvedene kopije ostajajo zasebni. Nekatere izvirne beležnice opozorila interno skrijejo, zato zajem opozoril ni izčrpen. Obvestila/o zanki dogodkov Jupyter v sistemu Windows in nenevarna opozorila modelov niso bila napačno označena kot uspešna odprava zastarelosti.

### C. Zunanje ciljne strani, ki vračajo 404/410 v osnovnem stanju

Stanje HTTP je posnetek in ne dokaz trajne ukinitve. URL-ji so prikazani kot koda, da ta priloga z dokazi ne bi predstavljala znanih nedelujočih ciljev kot priporočenih učnih povezav. Enajst ukinjenih ciljnih strani kviza R je bilo zamenjanih v #1099; preostale ciljne strani iz osnovnega stanja še vedno zahtevajo uredniški pregled in/ponovno preverjanje.

| Stanje | Izvirni cilj |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Štiri manjkajoče interne reference so bile poti do slik v dveh regresijskih zvezkih R (`../images/slope.png`, `../images/calculation.png`) in manjkajoče `https://` na URL-ju za janitor v zvezku R in datoteki Rmd. #1048 obravnava te in povezane poti iz prejšnjih lekcij; ni bilo obravnavano, kot da bi bila že združena.

### D. Ponovljive družine ukazov in omejitve

Ohranjeni skripti seje beležijo natančne argumente in pripravo začasnih kopij. V nadaljevanju so navedene družine ukazov, ne pa trditev, da je bil uspešen vsak neobvezni klic.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Zgornji ukazi za kviz so uspešno delovali na novem grafu; preizkus produkcijskih sredstev je uspešno deloval dvakrat. Dokumentirana `/ml-test/` gradnja z osnovno potjo in tudi pot v brskalniku sta bili uspešni. Stari zamrznjeni posredniški preizkusni ogrodje PR-1089 ni splošen preizkus za Vite in ni bilo predstavljeno, kot da bi uspešno delovalo z novo aplikacijo.

Razvrstitev kandidatov/Izvedbe reinforcement so uporabljale začasne kopije. Ukazi za namestitev so bili izključeni, da ne bi spreminjali skupnega okolja za preverjanje; celice z mešano namestitvijo/in uvozom so ohranile svoje uvoze. Učne zanke niso bile skrajšane. Začetna napaka Gym zaradi preskočenega uvoza in časovna omejitev Q-learninga zaradi kratkega časovnega proračuna sta bili odpravljeni težavi preizkusnega ogrodja glede/časovnega proračuna; končni rezultati celotnega izvajanja so zabeleženi ločeno, ne pa izbrisani.

Rešitev za analizo sentimenta je pozneje uspešno prestala vseh šest celic, potem ko je bila pripravljena lokalna knjiga 1342 iz Project Gutenberg v javni domeni in nameščen vir `punkt_tab` NLTK. Ta lokalni testni primer ni bil objavljen in se razlikuje od uspešne zahteve zunanji prevajalski storitvi, ki je bila omejena zaradi preveč zahtev.

Ukaz root npm audit je spodletel; upodabljanje R/izvajanja jedra, gradnja vsebnika, celotne rešitve za hotelske ocene in en sam poenoten ponovni zagon celotne vsebine po popravkih ostajajo nedokončani. Te vrzeli onemogočajo splošno trditev, da je vse uspešno ali da so odpravljene vse varnostne težave.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->