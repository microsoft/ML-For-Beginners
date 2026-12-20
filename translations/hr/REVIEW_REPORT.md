# Pregled stanja repozitorija

Datum pregleda: **9. prosinca 2026.**. Izvorna početna osnova: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Naknadni popravci i provjere kandidata provedeni su na zasebno navedenim granama opisanim u nastavku; ovo **nije** jedinstvena čista certifikacija svakog vodiča nakon popravaka.

Pregled je slijedio `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, i `TROUBLESHOOTING.md`. Djelomično preuzimanje izostavilo je generirane `translations/` i `translated_images/`. Popravci se odnose samo na izvore na engleskom; generirani prijevodi kurikuluma moraju se ponovno sinkronizirati putem Co-op Translatora. Postojeći autori, zahvale, licenciranje i rezervirana mjesta za vježbe polaznika sačuvani su.

## 1. Sažetak za rukovodstvo

**Ukupno stanje: 5/10, privremeno.** Ovo je procjena održavatelja, a ne statistička ocjena kvalitete. Izvršavanje, tehnička točnost, poveznice, sigurnosna provjera i automatizacija održavanja ocijenjeni su svaki s 1/2: potvrđena su znatna poboljšanja, ali nijedno od tih područja nije u potpunosti riješeno. Ocjenu ne treba tumačiti kao odobrenje za izdanje.

Početna evidencija izvršavanja sadržava **51 bilježnicu: 20 je prošlo, 22 nisu prošle, a 9 je bilo blokirano jer R nije bio dostupan**. Od 42 Python bilježnice, 20 ih je prvotno dovršeno; prazne vježbe uključene su u te sirove brojke. Ciljana ponovna pokretanja naknadno su potvrdila popravljena rješenja, obnovljenu početnu strukturu, stvarna predviđanja Flaska, zaključivanje ONNX-a, aplikaciju kviza i navigaciju Docsifyja. Prolazna prazna početna datoteka samo je provjera raščlanjivanja/i izvršavanja, a ne dovršetak lekcije.

Otvoreno je devet ciljanih PR-ova za popravke. GitHub je naknadno izvijestio da je svih devet spojeno; ta su spajanja provedena izvan naredbi za spajanje u ovoj sesiji. Za svih 25 ranije otvorenih PR-ova provedeni su pregledi zaštićeni provjerom glave grane; dva pregleda izvršavanja ažurirana su nakon dovršetka dugih pokretanja. Sedam izvornih problema i dalje je otvoreno, s obrazloženjima i sastavljenim komentarima u nastavku.

### 10 najvećih preostalih rizika i odluka

1. **Propuštanje podataka pri evaluaciji:** klasifikacijski podaci ponovno se uzorkuju prije podjele na skupove za treniranje/i testiranje u izvornom izvoru. #1069 je suštinski popravak; njegova kombinirana Python provjera s #1070 prošla je, ali i dalje je potreban pregled održavatelja.
2. **Nedovršena kvalifikacija među jezicima:** devet R bilježnica i devet izvora Rmd nije izvršeno/ni prikazano. Kompatibilnost paketa R i HTML generirani iz R-a ne mogu se certificirati na temelju izvođenja u Pythonu.
3. **Zastarjeli API-ji za učenje s potkrepljenjem:** #Rješenje za Gymnasium u 1087. izvršava se, ali migracija je i dalje postojeći funkcionalni PR koji treba pregledati. U jednom stohastičkom pokretanju prosječna je nagrada iznosila 190.17; time nije utvrđeno da je CartPole-v1 riješen.
4. **Neriješeni sigurnosni zaostatak:** početna osnova sadržavala je 26 upozorenja Dependabota i 60 upozorenja skeniranja koda. Čiste lokalne revizije odabranih okruženja ne zatvaraju ta upozorenja niti dokazuju sigurnost cijelog repozitorija.
5. **Generirani HTML iz R-a:** 57 upozorenja skeniranja koda odnosi se na generirani HTML iz R-a/i dobavljački sadržaj. Ponovno ga generirajte podržanim skupom alata R i ponovno skenirajte; nemojte ručno uređivati uključene/minificirane biblioteke.
6. **Preduvjeti za vanjske podatke:** Rješenja za hotelske recenzije zahtijevaju zasebno pribavljeni skup podataka Kaggle i izvedene datoteke. Nisu zaobiđeni preduvjeti za autentifikaciju, licenciranje ni preuzimanje skupa podataka.
7. **Semantika ARIMA-e:** Kompatibilnost/satnog tenzora popravljena je, ali ispravci osi horizonta u README-u/u #1072. ostaju zasebna odluka za pregled. Nemojte spajati tablicu dodatnih ciljnih vrijednosti u #1065.
8. **Preostali dug poveznica:** 29 jedinstvenih vanjskih odredišta prvotno je vraćalo 404/410, a 32 se nisu mogla provjeriti. Zamijenjeno je jedanaest povučenih krajnjih točaka kvizova R-a, ali cjelovito skeniranje poveznica nije ponovno provedeno na jednoj konačnoj, objedinjenoj reviziji.
9. **Nedovršene automatizirane provjere:** trenutačni tijekovi izgradnje ne provjeravaju svaki Python/i R rješenje, preduvjet skupa podataka i poveznicu pri svakom PR-u. Automatsko spajanje u repozitoriju onemogućeno je; nije zaobiđeno.
10. **Podrijetlo izdanja i dalje se temelji na predlošcima artefakata:** poveznica izlaza SLSA-e popravljena je, ali tijek rada i dalje stvara rezervne artefakte. Održavatelj mora odabrati stvarne artefakte izdanja ili ukloniti neiskorišteni predložak.

### Okruženje i obuhvat

| Područje | Izmjereni rezultat |
|---|---|
| Python | Izolirano okruženje Python 3.11.14; izvršavanje izvornog koda u privremenim kopijama |
| Testirani temeljni skup | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Ostala testirana izvršna okruženja | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / spremnik | `Rscript` nije dostupan; Linuxov pogon Docker nije dostupan. Nema tvrdnje da su R 4.x ili devcontainer izgrađeni |
| Cjelovitost kviza | 52 engleska ID-a kvizova, 156 pitanja, točno jedan ključ odgovora po pitanju |
| Popis poveznica | 1,409 izdvojenih pojavljivanja poveznica; 570 jedinstvenih vanjskih URL-ova: 509 uspješnih, 29 HTTP 404/410, 32 blokirana/neprovjerena; četiri doista nedostajuća interna odredišta |
| Docsify | Prikazano u verziji 4.13.1; bočna traka korijenske stranice imala je 19 poveznica; navigacija lekcije regression-tools prikazana je s 15 poveznica bočne trake i ID-ovima kviza 9/10 |
| Pregled sadržaja | Ciljani tehnički pregled neuspjeha, API-ja, redoslijeda evaluacije, semantike predviđanja i kvizova; ne radi se o iscrpnoj neovisnoj provjeri svake tvrdnje u tekstu, grafikona ili atribucije autorstva |

Ovisnosti/popis uvezenih modula obuhvaća pomoćne Python module i ćelije bilježnica, manifest zahtjeva za Python, oba manifesta npm-a/datoteke zaključavanja i deklaracije biblioteka R-a. Brojke i zastarjeli API-ji u nastavku pouzdaniji su od pretpostavke da je svaka deklarirana ovisnost zasebno zaključana na verziju ili testirana.

## 2. Rezultati po lekcijama

Tablica razlikuje izvršeno rješenje od početne datoteke koja sadržava vježbe. **R blokirano** znači da nisu provjereni ni bilježnica R ni odgovarajuća datoteka Rmd. **N/A** znači da u toj lekciji nema odgovarajuće bilježnice, a ne da je njezin tekst neovisno certificiran.

Stupac neispravnih poveznica broji jedinstvena vanjska odredišta koja su u početnom snimku unutar stabla lekcije vraćala odgovor 404/410. Nula ne isključuje blokirane zahtjeve, sadržaj s lažnim odgovorom 404, generičke poveznice na početnu stranicu kviza ni nedostajuća interna odredišta. Svih 26 procijenjenih parova kvizova i README-a na engleskom popravljeno je i provjereno prema trenutačnim naslovima u #1097.

| Lekcija | Izvršavanja (Py/R) | Problemi s točnošću / Ograničenja | Zastarjeli API-ji | Neispravne poveznice, početno stanje | Radnja |
|---|---|---|---|---:|---|
| 1. Uvod u ML | N/A / N/A | Tri pojma u kvizu zahtijevala su preciznije formulacije; nema tvrdnje da sav ML oponaša mozak | U ciljanom pregledu teksta nije utvrđeno ništa | 0 | #1104 mijenja četiri engleska niza u kvizu |
| 2. Povijest ML-a | N/A / N/A | Nije utvrđen ciljani tehnički nedostatak; povijesne tvrdnje nisu iscrpno provjerene prema izvorima | N/A | 0 | Poveznice kviza popravljene; zadržati naknadni pregled sadržaja |
| 3. Pravednost | N/A / N/A | Zamjene za resurse o odgovornoj umjetnoj inteligenciji neovisno su riješene | Odredišta povučenih resursa | 0 | #1046 pregledan; pravila repozitorija odbila su automatsko spajanje |
| 4. Tehnike ML-a | N/A / N/A | Nije utvrđen ciljani nedostatak; nije riječ o potpunoj certifikaciji točnosti | N/A | 0 | Poveznice kviza popravljene |
| 5. Alati za regresiju | Rješenje je prošlo; prošla je i provjera početne datoteke / R blokirano | Prazna početna datoteka mora ostati vježba, a ne kopirano rješenje | Nema ničega što bi blokiralo Python rješenje | 1 | #1096 spojen; provjera R-a i dalje je potrebna |
| 6. Podaci za regresiju | Početna datoteka za Python/rješenje je prošlo / R blokirano | Nije utvrđen novi nedostatak u izvršavanju | Nije pronađen API koji blokira Python | 0 | Sačuvati razliku između izlaza rješenja i vježbe za početnike |
| 7. Linearna / polinomska regresija | Python je prošao / R blokirano | Predložena zamjena u #1057 upućuje na odjeljak o logaritamskoj transformaciji | Poveznica na resurs, a ne API modela | 3 | Objavljen prijedlog sidra za polinomsku regresiju; #1048 obuhvaća nekoliko poveznica na R/slike |
| 8. Logistička regresija | Python je prošao / R blokirano | Nije utvrđen novi nedostatak u izvršavanju | Uklonjenom odredištu dokumentacije pandas treba pronaći odgovarajuću zamjenu | 1 | Očuvati semantiku modela; dovršiti provjeru R-a/i poveznica |
| 9. Web-aplikacija UFO | Rješenje je prošlo; prošla je i provjera početne datoteke / N/A | Testovi stvarnog predviđanja/i redoslijeda značajki prošli su nakon provjere/popravaka postavljanja; nema tvrdnje o točnosti | Upozorenja i dalje postoje u neizmijenjenoj bilježnici za treniranje | 0 | #1096 i #1100 spojeni |
| 10. Uvod u klasifikaciju | Rješenje je prošlo; ponovno je pokrenuto i s popravcima kandidata / R blokirano | SMOTE mora slijediti nakon podjele izvornih podataka; staru uravnoteženu CSV datoteku treba ponovno izraditi | Popravak redoslijeda evaluacije, ne samo syntakse | 2 | #1069 pregledan; prošla su četiri kombinirana Python pokretanja rješenja |
| 11. Prvi klasifikatori | Početna verzija nije prošla; rješenje kandidata prošlo je / R blokirano | Sačuvati izričitu namjeru OvR-a i pritom ukloniti zastarjeli argument | Uklonjeno `multi_class` | 3 | #1070 + #Kombinirano pokretanje 1069. prošlo je; nema neovisnog CI-ja na glavi PR-a |
| 12. Više klasifikatora | Rješenje je prošlo; prošlo je i ponovno pokretanje kandidata / R blokirano | Nasljeđuje problem/redoslijeda evaluacije podataka klasifikacije | Nije utvrđen zaseban API koji blokira | 2 | #1069; R i izvorne poveznice još treba provjeriti |
| 13. Primijenjena klasifikacija | Rješenje je prošlo; zaključivanje ONNX-a u izvornom okruženju i pregledniku prošlo je / N/A | Ista zabrinutost zbog curenja podataka; provjera zaključivanja ne potvrđuje točnost | Postojeće vrijeme izvođenja CDN-a preglednika također je učitalo model | 0 | #1069 pregledan; vektor umaka od soje dao je rezultate `japanese` u oba okruženja |
| 14. Vizualizacija grupiranja | Početna verzija nije prošla; popravljeno je potpuno rješenje i prošlo je / R blokirano | Ograničiti korelaciju na numeričke značajke | `corr` mješovitih tipova; seaborn `FacetGrid(size=...)` | 3 | #1098 spojen; provjere numeričkih/invarijanti grafikona prošle su |
| 15. K-means | Početna verzija nije prošla; popravljeno je potpuno rješenje i prošlo je / R blokirano | Bilježnica za testiranje pogrešno klasificira kontinuirani cilj; nije namjerno redizajnirana | Pozicijski argument seaborn `lineplot`; ćelija proze označena je kao Python | 2 | #1098 spojen; provjere lakta/i grupiranja prošle su; za bilježnicu za testiranje potrebna je odluka o modeliranju |
| 16. Uvod u NLP | N/A / N/A | Resursi NLTK-a moraju se instalirati uz Python pakete | Korpus/preduvjeti za resurse | 0 | Nemojte smatrati da instalacija paketa podrazumijeva instalaciju korpusa |
| 17. Zadaci NLP-a | N/A / N/A | Nema ciljane tvrdnje o izvršavanju primjera koji sadrže samo tekst | Vanjski resurs korpusa koji je povučen/odredište resursa | 1 | Odaberite zamjenski resurs |
| 18. Prijevod / sentiment | Početnoj verziji nedostajao je lokalni tekst; svih šest ćelija rješenja naknadno je prošlo uz preduvjete / N/A | Knjiga u javnoj domeni + `punkt_tab` obvezno; zamjenska usluga prevođenja vratila je ograničenje broja zahtjeva | Uklonjeno `TextBlob.translate()` u tekstu | 0 | #1071/#1062 pregledan; odobrenje ovisnosti neriješeno je privatno |
| 19. Hotelske recenzije 1 | Provjera početne datoteke prošla je; rješenje je blokirano preduvjetima / N/A | Potreban je skup podataka Kaggle; cjelovito rješenje nije provjereno | Nema zaključka o API-ju osim blokade zbog podataka | 0 | #1096 spojen; pribaviti dopušteni skup podataka i ponovno pokrenuti |
| 20. Hotelske recenzije 2 | Provjera početne datoteke prošla je; tri su rješenja blokirana preduvjetima / N/A | Izvorno/potrebni su filtrirani podaci o hotelima; točnost izlaza nije provjerena | Nema zaključka o API-ju osim blokade zbog podataka | 0 | #1096 spojen; izvršiti sve faze nakon dopuštene pripreme podataka |
| 21. Uvod u vremenske nizove | Početna verzija nije prošla; potpuno popravljeno rješenje prošlo je za 46.25s / N/A | Potvrđeno je točno očuvanje ulaza od 26,304 retka | Frekvencija s velikim slovima | 0 | #1101 spojen; obuhvaćene su sve kopije pomoćnih datoteka |
| 22. ARIMA | Početna verzija nije prošla; potpuno rješenje kompatibilnosti prošlo je za 581.67s / N/A | Horizont/teksta/problem s osima ostaje zaseban; prijavljeni MAPE specifičan je za pokretanje | `H` frekvencija, uklonjeno `as_matrix` | 0 | #1101 spojen; #1072 pregledan, #1065 tražene izmjene |
| 23. SVR | Početna verzija nije prošla; rješenje je prošlo za 45.81s / N/A | Radna bilježnica namjerno završava na `x_train, y_train = None`; nije riječ o nedostatku dovršenog rješenja | Uklonjeno `as_matrix`, zadane su satne vrijednosti | 0 | #1101 spojen; upozorenje o nazivu značajke i dalje postoji |
| 24. Q-učenje | Početna verzija nije prošla; oba rješenja kandidata prošla su / N/A | Glavni zadatak 78.5s, zadatak 156.9s; stohastička vremena i izlazi nisu deterministička jamstva | Uklonjeno `np.float`; uvlaka u README-u | 0 | #1088 pregledan uz dokaze završnog potpunog pokretanja |
| 25. Gym | Početna verzija nije prošla; potpuno rješenje kandidata prošlo je za 1,207.9s / N/A | 100,000 epizoda treniranja; prosječna nagrada evaluacije 190.17/100 epizoda, nije tvrdnja da je zadatak riješen | Gym u Gymnasium; API-ji reset/step/render | 1 | #1087 pregledan; objediniti #1082; sučelje za stolno računalo nije provjereno |
| 26. Primjene u stvarnom svijetu | N/A / N/A | Nije utvrđen ciljani tehnički nedostatak | Resursi za postavljanje koji su povučeni/segmentacija | 2 | Poveznice kviza popravljene; odabir resursa još treba dovršiti |
| Dodatni pogovor o otklanjanju pogrešaka | N/A / N/A | Nema definiranog para engleskog kviza; nemojte izmišljati ni ponovno upotrebljavati nepovezane ID-ove procjene | N/A | 0 | Vlasnik kurikuluma mora odlučiti hoće li to biti ocjenjivana lekcija ili neocjenjivani pogovor |
| Dodatak: osnove Pythorcha | Cijela bilježnica uspješno je prošla za 18,6 s / N/A | Izvršavanje nije potpuna potvrda pedagoškog/sadržaja | U testiranom PyTorchu nema blokirajućih API-ja | Pogledajte glavni inventar | Zadržati odvojeno od 26 procjena klasičnog strojnog učenja |

Svih 27 datoteka/README za lekcije u dodacima sadržavalo je oznake za zadatke,/izazove/pregled ili provjeru znanja. Ova strukturna provjera ne dokazuje kvalitetu ni potpunost svake vježbe. Navigacija u korijenu navodi 25 numeriranih lekcija i dva dodatka, dok se u repozitoriju opisuje 26 lekcija s procjenom; pojasniti taj prikaz bez mijenjanja zasluga autora ili izmišljanja procjena.

### Provjere aplikacije

Popravak Flaska obuhvaća deset ciljanih testova koji koriste model treniran iz stvarne bilježnice s rješenjem u privremenom stablu podataka. Obuhvaćaju valjane/poredane drukčijim redoslijedom/decimalne značajke, točan broj elemenata, nedostajuće/dodatne/duplicirane/nenumeričke/ne konačne/ulaze izvan dopuštenog raspona, uključive granice, lokaciju modela iz drugog radnog direktorija, upute za slučaj nedostajućeg modela i izravno pokretanje bez načina rada za otklanjanje pogrešaka. Stari praćeni pickle nije zamijenjen niti predstavljen kao prenosiv model.

Primijenjeni klasifikacijski model ONNX učitan je u ONNX Runtimeu 1.32.0 i vratio je `thai` za probni ulaz nultog vektora tipa float32 oblika `(1, 380)`. Stvarna web-aplikacija u pregledniku učitala je i vrijeme izvođenja s CDN-a/model: odabirom umaka od soje dobiveno je `japanese`, što odgovara izvornom zaključivanju s postavljenom značajkom 327. Prazan odabir prikazao je očekivanu poruku o provjeri valjanosti, bez zabilježenih pogrešaka pri zaključivanju. Riječ je o provjerama učitavanja,/ulaza/izlaza i sučelja, a ne o provjeri točnosti ili svih kombinacija ulaza.

## 3. Razvrstavanje problema

Svih sedam otvorenih problema dohvaćeno je pomoću `gh issue list --state open --limit 500` i strukturiranih polja. Svih sedam valjano je u odnosu na relevantno izvorno stanje; nijedan nije prešutno zatvoren kao zastario niti označen kao riješen samo zato što postoji mogući PR.

Sljedeći komentari su nacrti, a ne objavljeni komentari na problemima. Oznake su preporuke, a ne tvrdnje da su oznake primijenjene. U tim javnim komentarima na probleme ne treba navoditi informacije o ranjivostima.

| # | Naslov | Kategorija | Reprodukcija / status | Preporučena radnja |
|---|---|---|---|---|
| #1084 | Veza na skup podataka za zadatak ne radi (Pjesnička licencija / Emily Dickinson) | Neispravna veza / preduvjet za podatke | Valjano; zamjenska krajnja točka PoetryDB vratila je 446 pjesama, a lokalni test sentimenta prošao je | Veza #1085; pregled održavatelja, zatim zatvoriti nakon spajanja/potvrđena |
| #1081 | 8-Potkrepljujuće učenje/2-Zastarjeli Gym | Pogreška / ovisnost | Valjan neuspjeh naslijeđenog API-ja; #mogući PR 1087 izvršava se do kraja | Objediniti s #1087/#1082; migraciju nemojte automatski spojiti |
| #1063 | 7-Vremenski nizovi/2-Problemi s ARIMA-om | Sadržaj / ispravnost predviđanja | Valjan problem s horizontom/grafikona, neovisan o popravku kompatibilnosti s pandasom | Pregledati #1072; dati prednost pred #1065; ostaviti otvorenim dok se ne provjeri semantički popravak |
| #1061 | funkcija translate nije pronađena u textblobu | Pogreška / uklonjeni API | Valjano uz aktualni TextBlob; predloženi zamjenski API naišao je na ograničenje broja zahtjeva | Objediniti s #1071/#1062; odluka o ovisnosti ostaje privatna |
| #1059 | multi_class upotrijebljeno u vodiču, zastarjelo u sklearnu 1.5 | Pogreška / uklonjeni API | Trenutačno rješenje nije uspjelo; kandidat s eksplicitnim OvR-om prošao je | Pregledati #1070 s #1069; dati prednost pred #1060 |
| #1056 | Veza na primjer polinomne regresije nije ažurirana | Neispravna veza | Valjano; predložena nova stranica postoji, ali upućuje na pogrešan pododjeljak | Primijeniti prijedlog u retku na #1057; prikladan manji dokumentacijski zadatak, već ima aktivan PR |
| #1055 | SMOTE prije train_test_split uzorkovanja narušava evaluaciju | Sadržaj / ispravnost evaluacije | Valjano; sintetički uzorci ne smiju ući u distribuciju testnih podataka | Pregledati #1069, ponovno generirati podatke i pregledati metrike; nije dobra prva izmjena modeliranja |

**Nacrt za #1084:** „Hvala što ste prijavili problem. Vezu na korpus za zadatak treba zamijeniti. Provjerio sam krajnju točku PoetryDB predloženu u #1085: JSON sadrži naslove i retke pjesama, a primjer analize sentimenta u spremljenoj datoteci/s TextBlobom radi. Pregledajte tu ciljanu zamjenu; ovaj problem treba ostati otvoren dok se ne spoji ažuriranje zadatka i ne potvrdi.”

**Nacrt za #1081:** „Potvrđeno uz aktualne ovisnosti. Cjelovito rješenje #1087 sada se pokreće uz Gymnasium, uključujući 100 000 epizoda treniranja i GIF izlaz u okruženju bez grafičkog sučelja. Time se potvrđuje izvršavanje, a ne rezultat riješenog zadatka ili prikaz na stolnom računalu. Objedinite preklapajuće izmjene iz #1082 i zatvorite ovaj problem tek nakon pregleda i spajanja migracije.”

**Nacrt za #1063:** „Potvrđeno. Popravci kompatibilnosti u #1101 sami po sebi ne rješavaju semantiku ciljne vrijednosti predviđanja i grafikona u README-u. #1072 obuhvaća te probleme; #1065 umjesto toga dodaje dodatnu ciljnu vrijednost za horizont od tri koraka. Provjerite horizonte 1 i 3 te uskladite README i rješenje prije zatvaranja ovog problema.”

**Nacrt za #1061:** „Potvrđeno: aktualni TextBlob više ne sadrži translate(). #1071 nudi zasebnu ovisnost za prevođenje, dok #1062 ne može izvršiti stari poziv. Tijekom pregleda zamjenski zahtjev naišao je na ograničenje broja zahtjeva, stoga se ne tvrdi da je u potpunosti provjeren. Prije zatvaranja dogovorite podržani pristup neobveznoj usluzi.”

**Nacrt za #1059:** „Potvrđeno u trenutačnom okruženju scikit-learn. Kad se zajedno primijene #1070 i zaseban ispravak redoslijeda evaluacije u #1069, izvršavaju se sva četiri Pythonova klasifikacijska rješenja. To su dokazi iz zajedničkog zakrpnog skupa, a ne CI rezultati zasebnih PR-ova. Pregledajte izmjenu s eksplicitnim OneVsRestClassifierom umjesto zadržavanja zastarjelog glavnog poziva.”

**Nacrt za #1056:** „Potvrđeno. Predložena zamjenska stranica u #1057 postoji, ali njezin odjeljak odnosi se na logaritamsku transformaciju, a ne na polinomne primjere. Prijedlog u retku sada upućuje na aktivni odjeljak s primjerima polinomne regresije. Primijenite tu ciljanu ispravku i ponovno sinkronizirajte generirane prijevode s engleskim izvornikom.”

**Nacrt za #1055:** „Potvrđeno. Podjela nakon ponovnog uzorkovanja narušava distribuciju za evaluaciju. #1069 premješta ponovno uzorkovanje na podatke za treniranje; uz njega i #1070 izvršavaju se sve četiri Pythonove bilježnice s rješenjima. Ponovno generirajte izvorni očišćeni CSV s neuravnoteženim podacima, umjesto da ponovno upotrijebite prethodno uravnoteženi artefakt, pa pregledajte metrike na izdvojenim podacima prije zatvaranja ovog problema.”

## 4. Pregled zahtjeva za povlačenje

Izvorni inventar koristio je `gh pr list --state open --limit 200`. Pregledano je svih 25 postojećih PR-ova u pogledu opsega, revizije grane, provjera, CLA-a, sukoba, stanja spajanja, generiranih prijevoda i starosti. Recenzije su objavljene tek nakon potvrde da je PR još otvoren na pregledanoj reviziji; pogrešno sidro za polinomnu regresiju dobilo je stvarni prijedlog u retku na GitHubu./Stupac CI sadržava provjere koje je GitHub prikazao u snimci stanja. Uspješna provjera CLA-a ili CodeQuesta ne znači da je bilježnica izvršena. Izvorni metapodaci o spajanju navodili su da se može spojiti, ali da je blokirano zbog obveznog pregleda; kasniji odgovori popisa katkad su vratili

Snimka stupca CI u nastavku sadržava provjere koje je GitHub prikazao. Uspješna provjera CLA-a ili CodeQuesta ne znači da je bilježnica izvršena. Izvorni metapodaci o spajanju navodili su da se može spojiti, ali da je blokirano zbog obveznog pregleda; kasniji odgovori popisa katkad su vratili/, što nije dokaz da je sukob ili uvjet pregleda nestao. `UNKNOWN`, što nije dokaz da je sukob ili uvjet pregleda nestao.

Starost i neaktivnost razlike su u kalendarskim danima prema UTC-u do 9. prosinca 2026., izračunate prema vremenima izrade i ažuriranja zabilježenima prije objave ovih recenzija. To nisu mjerenja proteklih sati niti razlog za automatsko zatvaranje inače valjanog popravka./Starost i neaktivnost razlike su u kalendarskim danima prema UTC-u do 9. prosinca 2026., izračunate prema vremenima izrade i ažuriranja zabilježenima prije objave ovih recenzija. To nisu mjerenja proteklih sati niti razlog za automatsko zatvaranje inače valjanog popravka.

<!-- PR_TABLE -->

| # | Naslov | Starost / dana neaktivnosti | Snimka CI-ja | Rizik | Odluka / stvarna recenzija |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Popravak uklonjenog np.float i pogreške uvlačenja u 1-QLearningu | 8 / 8 | licencija/cla: SUCCESS | Promjena funkcionalnosti lekcije | Cijeli kandidat prošao je provjere; ljudski pregled; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migracija lekcije 2-Gym sa zastarjelog Gyma na Gymnasium | 8 / 8 | licencija/cla: SUCCESS | Funkcionalna migracija; učenje nije determinističko | Cijeli kandidat prošao je provjere; objediniti s #1082; ljudski pregled; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Popravak učitavanja satnih podataka u pandas 3 | 8 / 8 | licencija/cla: SUCCESS | Djelomična pokrivenost kompatibilnosti | Preporuka za zatvaranje; zamijenjen spojenim #1101; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Vraćanje korpusa pjesama za preuzimanje za zadatak analize sentimenta u NLP-u | 13 / 13 | licencija/cla: SUCCESS | Manja promjena dokumentacije podatkovnog resursa | Krajnja točka/sentiment provjeren lokalno; odluka održavatelja; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Ažuriranje koda u README-u za klasteriranje | 19 / 19 | licencija/cla: SUCCESS | Mješovit opseg tijeka rada; neispravna bilježnica | Zatražene izmjene; razdvojiti/ukloniti zastarjele izmjene; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migracija primjera za Gym na Gymnasium | 31 / 18 | licencija/cla: QUEUED | Preklapajuća funkcionalna migracija | Objediniti s #1087; zasebna grana nije izvršena; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | posao(i18n): sinkronizirati prijevode s najnovijim promjenama izvornika | 33 / 32 | Analiza (radnji): USPJEH; Analiza (javascript-typescript): USPJEH; Analiza (python): USPJEH; licencija/cla: QUEUED; CodeQL: SUCCESS | Generirani prijevodi; izvan opsega izmjena | Pregled održavatelja prijevoda; bez automatskog spajanja; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Ispravak ciljnih vrijednosti predviđanja ARIMA-om i osi grafikona | 33 / 0 | Analiza (radnji): USPJEH; Analiza (javascript-typescript): USPJEH; Analiza (python): USPJEH; CodeQL: SUCCESS; licencija/cla: SUCCESS | Ispravnost predviđanja | Predloženi horizont/provjera grafikona; ljudski pregled; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Zamjena uklonjenog API-ja za prevođenje u TextBlobu | 33 / 0 | Analiza (radnji): USPJEH; Analiza (javascript-typescript): USPJEH; Analiza (python): USPJEH; CodeQL: SUCCESS; licencija/cla: SUCCESS | Nova usluga/ovisnost; ograničenje broja zahtjeva tijekom izvođenja | Predložene izmjene; čeka se privatna odluka o ovisnosti; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Zamjena zastarjelog parametra LogisticRegression multi_class parametar | 33 / 0 | Analiza (radnji): USPJEH; Analiza (javascript-typescript): USPJEH; Analiza (python): USPJEH; CodeQL: SUCCESS; licencija/cla: SUCCESS | Uklonjeni API; očuvati semantiku OvR-a | Zajednička izvođenja Pythona prošla su provjere; ljudski pregled; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Primjena SMOTE-a tek nakon podjele podataka za treniranje i testiranje | 33 / 0 | Analiza (radnji): USPJEH; Analiza (javascript-typescript): USPJEH; Analiza (python): USPJEH; CodeQL: SUCCESS; licencija/cla: SUCCESS | Curenje podataka u evaluaciju / metrike | Zajednička izvođenja Pythona prošla su provjere; ljudski/pregled; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Ispravak izlazne tablice i grafikona lekcije ARIMA | 33 / 33 | licencija/cla: SUCCESS | Neispravna četvrta ciljna vrijednost | Zatražene izmjene; dati prednost PR-u #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Popravak primjera TextBlob translate u 3-Translation-Sentiment | 35 / 33 | licencija/cla: SUCCESS | Vježba se i dalje ne može izvršiti | Objediniti podržani pristup s #1071; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Popravak: multi_class pogreška zbog zastarjelog parametra | 38 / 32 | licencija/cla: SUCCESS | Zadržan je zastarjeli glavni poziv | Zatražene izmjene; dati prednost PR-u #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Popravak neispravne veze na primjere polinomne regresije (#1056) | 41 / 33 | licencija/cla: SUCCESS | Odredište vodi na pogrešan pododjeljak | Zatražene izmjene; objavljena je zamjena u retku; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licencija/cla: QUEUED | Nepovezan projekt u korijenu koji nije integriran | Preporuka za zatvaranje ili zaseban prijedlog ograničenog opsega; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Popravak prazne bilježnice vraćanjem valjane strukture JSON-a (#1010) | 62 / 33 | licencija/cla: QUEUED | Rješenje s cjelovitim postupkom zamjenjuje vježbu za učenike | Preporuka za zatvaranje; zamijenjen s #1096; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Popravak neispravnih putanja slika i veza u bilježnicama s rješenjima u R-u | 63 / 33 | licencija/cla: SUCCESS | Veze dokumentacije u izvornim datotekama za R | Predložiti rebase; iscrtavanje u R-u nije dostupno; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Usmjeravanje veze na primjere polinomne regresije iz STAT 501 na aktualnu stranicu | 72 / 33 | licencija/cla: SUCCESS | Generirani prijevodi; pogrešan pododjeljak | Zatražene izmjene; objediniti ispravak engleskog izvornika; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Zamjena ugašene veze Microsoft Responsible AI | 72 / 26 | licencija/cla: SUCCESS | Trivijalna izmjena veze na resurs | Odbijeno zaštićeno automatsko spajanje; potrebna odluka održavatelja; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | popravak zastarjele upotrebe as_matrix pandasa | 88 / 33 | licencija/cla: SUCCESS | Djelomično/izmijenjena pomoćna funkcija u duplikatu | Preporuka za zatvaranje; zamijenjen s #1101; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Dodati brzi početak za GitHub Codespaces i plan nastavnih cjelina u README | 88 / 33 | licenca/cla: USPJEŠNO | Značajno dodavanje uputa za postavljanje/plana | Predložena podjela/pojašnjenje zahtjeva; pregled vlasnika; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | ispravak(dokumentacije): ažurirati oblikovanje teksta u bilježnici 2-Regression tools | 90 / 33 | licenca/cla: NA ČEKANJU | Primjer s razrađenim rješenjem zamjenjuje početni predložak | Preporučuje se zatvaranje; zamijenjen je s #1096; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Zamijeniti as_matrix() s to_numpy() za polja | 121 / 33 | licenca/cla: USPJEŠNO | Duplicirana izmjena središnje pomoćne funkcije | Preporučuje se zatvaranje; zamijenjen je s #1101; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Zamijeniti as_matrix() s to_numpy() radi kompatibilnosti | 121 / 33 | licenca/cla: USPJEŠNO | Samo jedna lokalna pomoćna funkcija | Preporučuje se zatvaranje; zamijenjen je s #1101; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Radnje spajanja

Jedini pokušaj spajanja bio je uz provjeru `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, nakon provjere njegova uskog opsega i odredišta zamjene. GitHub ga je odbio jer automatsko spajanje nije omogućeno za ovo spremište. Nakon toga nije bilo neposrednog spajanja, alternativnog API-ja za spajanje, prisilnog slanja ni zaobilaženja zaštite.

Ova sesija nije automatski spojila nijednu migraciju glavne verzije, promjenu tijeka rada, PR s generiranim prijevodom ni sadržajnu izmjenu modeliranja. GitHub je kasnije prijavio spajanja novootvorenih PR-ova s ispravcima; njihova trenutačna stanja navedena su u nastavku, bez pripisivanja tih vanjskih radnji spajanja ovom pregledu.

## 5. Sigurnosni nalazi i ograničenja

Zapisi osjetljivih skenera i istraživanje primjenjivosti sačuvani su u privatnim artefaktima sesije. U javnim prijavama nisu objavljeni pojedinosti o ranjivostima. Privatni nacrt trijaže usmjeren na MSRC **nije** poslano sigurnosno upozorenje i ne tvrdi da su nalazi skenera potvrđeni kao iskoristive ranjivosti.

Početno stanje imalo je **26 otvorenih upozorenja Dependabota** (3 kritična, 8 visokih, 13 srednjih, 2 niska), **60 otvorenih upozorenja skeniranja koda** (43 visoka, 17 srednjih), a u zabilježenom odgovoru API-ja nisu vraćeni zapisi upozorenja skeniranja tajni. Brojevi različitih skenera preklapaju se i ne smiju se zbrajati kao broj jedinstvenih iskoristivih ranjivosti. Prazan odgovor skeniranja tajni ne dokazuje da u povijesti nema tajne.

| Ozbiljnost | Područje | Nalaz / status dokaza | Ispravak ili sljedeća radnja | PR |
|---|---|---|---|---|
| KRITIČNO / VISOKO / SREDNJE / NISKO, dodijelio skener | Upozorenja o ovisnostima | 26 upozorenja u početnom stanju; nije utvrđeno jesu li zahvaćeni cijelo spremište ni jesu li upozorenja zatvorena | Ponovno skenirati spojene grafove; preostala upozorenja specifična za manifeste trijažirati privatno | #1102 zamjenjuje graf kviza, a ne sve ovisnosti spremišta |
| VISOKO / SREDNJE, dodijelio skener | Skeniranje koda | 60 upozorenja u početnom stanju; 57 se odnose na generirani R HTML/sadržaj dobavljača | Ponovno generirati pomoću podržanog lanca alata za R i ponovno skenirati; preostale zapise prve strane procijeniti privatno | Nema općeg odbacivanja upozorenja ni ručnog ispravljanja minificirane biblioteke |
| Nalaz revizije ovisnosti, a ne tvrdnja o iskorištavanju | Graf npm kviza | Izvorna revizija: 41 nalaz; novi zaključani graf: prijavljeno nula | Čista instalacija, izgradnja, lint, ciljano testiranje i potpuni pregled u pregledniku uspješno su prošli | #1102 |
| NISKO, ojačavanje | Opsezi tokena postojećeg tijeka rada | Zaključavanje/SLSA izgradnja nije imala izričito postavljene minimalne opsege | Posao zaključavanja prijava ograničen je na zapisivanje prijava; zadani opseg izgradnje postavljen je samo za čitanje; postojeći opsezi provenijencije zadržani su | #1103 |
| NISKO, ispravnost / integritet | Izlaz tijeka rada provenijencije | Korak raspršivanja ispisao je drukčiji ključ od onog koji koristi potrošač izlaza posla | Povezati ispisani `digests` ključ i provjeriti stvarne sažete vrijednosti datoteka | #1103; o stvarnim artefaktima izdanja još treba odlučiti |
| Ojačavanje; nije utvrđen udaljeni napad | Lokalni vodič za Flask | Ulazni/podaci za postavljanje/ponašanje za debug bilo je krhko; opaženo je samo učitavanje modela iz pouzdanog lokalnog izvora | Imenovane konačne/značajke s provjerom raspona, izričite pogreške, deterministička putanja modela i pokretanje bez debug načina | #1100 |
| Nepotvrđena primjenjivost | Neobavezna ovisnost samo za validaciju | Otvoreni raspon u povijesnom sigurnosnom upozorenju izazvao je dodatnu oznaku; nije utvrđena zlonamjernost kasnije verzije | Dodatak je uklonjen bez potiskivanja upozorenja; vraćena revizija okruženja prijavljuje nula; privatno praćenje zadržano | Ovaj pregled nije dodao novu ovisnost iz tog eksperimenta |
| Nepotvrđeno | PDF alati u korijenu | npm audit u korijenu nije uspio uz poruku "must provide string spec" i putem oba konfigurirana i izravna pokušaja pristupa registru | Popraviti/zasebno reproducirati reviziju/grafa alata; rezultat nije čist | Daljnja provjera održavatelja |

Svih pet pregledanih trenutačnih tijekova rada već je koristilo reference akcija s fiksiranim SHA-om commita. Ograničeni pregled izvornog koda nije utvrdio `pull_request_target` upotrebu ni izravnu interpolaciju nepouzdanih izraza događaja u naredbe ljuske. To ne predstavlja sveobuhvatno jamstvo za buduće promjene tijekova rada ni za interne pojedinosti akcija trećih strana.

Završna provjera u izoliranom okruženju `pip-audit` prijavljuje nula poznatih ranjivosti **nakon uklanjanja neobavezne ovisnosti koja se koristila samo za validaciju**. Time se ne dokazuje da je ranije izvršavanje bilo sigurno, ne utvrđuje provenijencija artefakata, ne revidiraju se sve moguće instalacije polaznika niti se zamjenjuje trijaža GitHubovih upozorenja. Prije daljnjeg rada s nepouzdanim ovisnostima ponovno izradite privremena okruženja za validaciju.

### Format sažetka sigurnosnog pregleda

Potvrđeno opažanje ojačavanja u nastavku niskog je stupnja ozbiljnosti; nije riječ o novootkrivenoj iskoristivoj ranjivosti. Zapisi koji potječu samo od skenera odvojeni su od ovog opažanja na razini izvornog koda.

| # | Ozbiljnost | Datoteka | Redci | Ranjivost | Pouzdanost |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ NISKO | `.github/workflows/lock.yml` | 10–11, fiksiran opseg | Nedostajao je izričiti minimalni opseg tokena; ispravljeno | 10/10 za opažanje konfiguracije |

Održavatelj je tijekom pregleda odabrao „Ispravi sve probleme”. Gore navedeni ograničeni ispravci implementirani su; neriješeni problemi primjenjivosti skenera, regeneracija R-a i kvalifikacija okruženja ostaju izričito otvoreni i ne prikazuju se kao ispravljene ranjivosti.

## 6. Otvoreni PR-ovi s ispravcima

Svaki ispravak koristi zasebnu granu/temu i zadržava potpuni predložak PR-a za prijevode u spremištu s N/A kontekstom. Engleski izvor kviza pod `quiz-app/src/assets/translations/en.json` nije generirani prijevod u korijenu. Izvorne datoteke kvizova na neengleskim jezicima nisu mijenjane.

Stanja u nastavku prikazuju trenutačni presjek, a ne jamstvo budućeg stanja. Potpuni dokazi i preostala ograničenja navedeni su u tijelu svakog PR-a; izvješće treba ažurirati, a ne prešutno smatrati svaku kasniju promjenu spremišta dijelom ovog pregleda.

<!-- FIX_PR_TABLE -->

| PR | Tema | Trenutačno stanje | Validacija |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Vratiti četiri valjane prazne početne bilježnice | SPOJENO | Četiri provjere formata nbformat/poveznica/i nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Dodati poveznice na 26 parova engleskih kvizova u README-u | SPOJENO | 52 naslova uživo/ID-jeva; precizni popis dopuštenog sadržaja |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kompatibilnost pandas/i seaborn za klasteriranje | SPOJENO | Dva potpuna rješenja i graf/invarijante klastera |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Popraviti zastarjele poveznice na kvizove u engleskim R izvorima | SPOJENO | 14 datoteka / 22 zamjene; 11 naslova krajnjih odredišta uživo |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask ulazi za predviđanje i lokalno postavljanje | SPOJENO | 10 regresijskih testova sa stvarnim modelom |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Kompatibilnost pomoćne funkcije/i učitavača vremenskih nizova | SPOJENO | Pet pomoćnih funkcija, tri ciljana testa, tri potpuna rješenja |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Usklađivanje kvizova s Vueom/i okruženja izvršavanja/za izgradnju | SPOJENO | Čista instalacija, revizija, testovi/lint/izgradnja i potpuni DOM pregled |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Opsezi tijeka rada i izlaz provenijencije | SPOJENO | Stvarni Bash cjevovod za sažetke i invarijante/zaključavanja YAML-a |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Točnost uvodnog kviza na engleskom | SPOJENO | Samo četiri niza; integritet kviza/lint/izgradnja |

Ključne provjere ishoda:

- Četiri prazne datoteke početnih predložaka postale su valjane prazne bilježnice formata 4. Sve četiri uspješno su prošle provjere nbformat i nbconvert; u vježbe nisu kopirana dovršena rješenja ni vanjski skupovi podataka.
- Svih 52 procijenjenih krajnjih točaka kvizova na engleskom u README-u vratilo je HTTP 200 **i očekivani H1 kviza**, a ne samo rezervni prikaz SPA-a. Naknadni rad na R izvorima ispravio je 22 zamjene u 14 datoteka i provjerio svih 11 različitih naslova krajnjih točaka; nije se tvrdilo da je R izvršavan.
- Oba rješenja za klasteriranje izvršena su nakon popravaka korelacije numeričkih podataka, suvremenog seaborn i vrsta ćelija. Provjereno je deset neopadajućih vrijednosti metode lakta i potpuna dodjela u tri klastera.
- Svih pet pomoćnih funkcija za učitavanje vremenskih nizova/zadržalo je točne satne vrijednosti i invarijante tenzora, uključujući više horizonta. Tri potpuna rješenja uspješno su prošla; postojeća ograničenja filtra upozorenja za nazive značajki/i kovarijancu/zabilježena su u #1101.
- Završni pregled DOM-a za kvizove u produkciji obuhvatio je svih 52 kviza na engleskom, 156 klikova na točne odgovore, 52 provjere povratnih informacija za netočne odgovore, po jedan kviz na svakom od sedam jezika, resetiranje ruta, izravnu inicijalizaciju francuskog jezika, rezervni prikaz naslijeđenih jezičnih ključeva i prikaz nepoznate rute. I implementacija u poddirektoriju prikazala je francuski sadržaj uz ispravnu osnovnu putanju usmjerivača/za resurse.
- Kasniji ispravak točnosti kviza s četiri niza uspješno je prošao testove integriteta, lint i izgradnju. Ne smije se pogrešno tvrditi da je prethodni pregled 52 kvizova u pregledniku pokrenut nakon tih naknadnih izmjena teksta.

## 7. Odluke i daljnje postupanje ljudskog održavatelja

Ovaj pregled nije prešutno zatvarao prijave, brisao grane drugih suradnika ni mijenjao autorstvo/ili licenciranje, niti je ručno uređivao generirane prijevode. Preostale stavke predstavljaju stvarna ograničenja validacije/i vlasništva, a ne tvrdnje da je nedostajući preduvjet nužno greška u kodu.

Sljedeća kvalifikacija trebala bi se provesti na jednoj objedinjenoj reviziji nakon spajanja pregledanih ispravaka. Nemojte izračunavati novi ukupni rezultat „sve zeleno” zbrajanjem izvođenja s različitih grana, okruženja, skupova podataka i pravila izvršavanja.

| Odluka / rad | Potreban ishod |
|---|---|
| Modeliranje klasifikacije | Pregledati #1069/#1070 zajedno, ponovno generirati neuravnoteženu izvornu CSV datoteku, ponovno pokrenuti Python i R te procijeniti metrike na izdvojenim podacima |
| Semantika ARIMA-e | Pregledati #1072 nakon #1101; testirati horizonte 1/i 3 te grafove; zatvoriti netočnu alternativu s dodatnim ciljem tek nakon dogovora |
| Migracija učenja potkrepljenog povratnom informacijom | Objediniti #1087/#1082, pregledati prikaz na stolnom računalu, dokumentirati nedeterminističku uspješnost učenja; razmotriti #1088 zasebno |
| Vježba prevođenja | Odabrati podržanu neobaveznu uslugu/ovisnost nakon privatnog pregleda ovisnosti i rješavanja ograničenja brzine; objediniti #1071/#1062 |
| Lanac alata za R | Osigurati R 4.x, CRAN pakete i jezgru R za Jupyter; izvršiti devet R bilježnica i prikazati svih devet Rmd izvora |
| Generirani R HTML | Ponovno generirati i skenirati; dokaze o primjenjivosti skenera čuvati privatno |
| Skupovi hotelskih podataka | Pribaviti podatke u skladu s njihovim uvjetima, generirati potrebne filtrirane datoteke, a zatim izvršiti sve faze recenzija hotela |
| Nedostajuće poveznice na interne/resurse | Pregledati #1048, primijeniti #ugrađeni ispravak iz 1057. i urediti preostale vanjske resurse navedene u dodatku |
| Struktura provjera znanja | Odlučiti provjerava li se otklanjanje pogrešaka; uskladiti 25 numeriranih lekcija i dodatnih napomena s prikazom 26 provjera znanja; namjerno uskladiti lokalizirane izvore kvizova |
| Izdanje/PDF alati | Zamijeniti rezervne oznake subjekata SLSA-e stvarnim artefaktima ili ukloniti neiskorišteni predložak; reproducirati/reviziju izgradnje PDF-a u korijenu prije nego što se podrška proglasi dostupnom |
| Pravilo spajanja | Zadržati trenutačnu zabranu ili izričito omogućiti automatsko spajanje uobičajenim pravilima spremišta; nikad ga ne zaobilaziti |
| Potpunost sadržaja | Dovršiti neovisni pregled grafikona/i proze/te autora/za dostupnost Pythona i R-a; strukturno skeniranje oznaka i izvršavanje ne potvrđuju točnost svakog objašnjenja |

### Predloženi CI, nije implementiran ni spojen

Predložiti zaseban PR/za tjedni tijek rada kvalifikacije na `pull_request` i tjedni raspored, sa zadanim dopuštenjima samo za čitanje, akcijama fiksiranim SHA-om te ograničenom konkurentnošću/vremenskim ograničenjima i učitavanjem dokaza o neuspjehu. Trebao bi pokretati čistu instalaciju kviza/testove/lint/izgradnju i provjere generiranih resursa, provjere poveznica, dovršena Python rješenja putem nbconvert te R bilježnice/i Rmd u konfiguriranom poslu s R 4.x.

Rezervirana mjesta u početnim predlošcima klasificirati odvojeno od dovršenih rješenja. Izričito navesti zahtjeve za vanjske skupove podataka te koristiti dopuštene predmemorirane testne podatke ili namjenske poslove koji imaju pristup podacima; nikad nemojte stvarati lažno uspješan rezultat preskakanjem ćelija koda koje nisu uspjele, globalnim potiskivanjem upozorenja ili prešutnom upotrebom drugog skupa podataka. Vjerodajnice i ograničene skupove podataka držati izvan izvršavanja PR-ova s račvanja. Ovaj objedinjeni tijek rada samo je prijedlog; #1103 mijenja dva postojeća tijeka rada, a ne ovaj predloženi kontrolni mehanizam.

## Dodatak s dokazima i ovisnostima

Strojno čitljivi dokazi čuvaju se u privatnim artefaktima sesije: popis početnog stanja, rezultati svih 51 bilježnica/vremena/izvođenja, zapisnici, izdvojeni rezultati poveznica, završni rezultati preglednika, izvođenja kandidatskih PR-ova, provjere sažetaka tijekova rada, verzije ovisnosti/zastarjeli rezultati i objavljeni ID-jevi pregleda. Sirovi JSON sigurnosnih upozorenja, privatne bilješke o savjetima i preuzeti korpusni podaci **nisu** predani uz ovo izvješće.

Generirani odjeljci u nastavku prikazuju samo neosjetljive dokaze o izvršavanju/ovisnostima/i poveznicama. Blokirana ili neuspjela provjera namjerno je zadržana, a nije zamijenjena sažetkom koji bi prikazivao uspjeh.

<!-- GENERATED_EVIDENCE -->

### A. Popis ovisnosti i odluke o verzijama

Uvozi Pythona u nastavku povezani su s distribucijama gdje je to primjenjivo. Moduli standardne biblioteke i lokalni moduli spremišta navedeni su odvojeno; leksički popis uvoza ne može otkriti sve moguće dinamički učitane ovisnosti. Instalirane verzije opisuju izolirano okruženje za pregled, a ne univerzalnu zaključanu datoteku predanu u spremište.

Strojno čitljiv [popis ovisnosti](../../REVIEW_DEPENDENCIES.json) sadrži uvoze za svaki izvor/preslikavanja paketa R, svaku stavku u obje npm zaključane datoteke (bez vjerodajnica za registar/URL-ove), izravne manifeste, zahtjeve i izolirano okruženje za validaciju. Vrijednosti SHA-256 sažetaka zaključanih datoteka povezuju taj popis s pregledanim datotekama.

| Uvezeni korijenski paket | Distribucija / instalirana verzija | Izvorne datoteke |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python standard library | 1 |
| `collections` | Python standard library | 5 |
| `common` | modul lokalni u repozitoriju | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python standard library | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python standard library | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python standard library | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python standard library | 2 |
| `random` | Python standard library | 8 |
| `rlboard` | modul lokalni u repozitoriju | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python standard library | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python standard library | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python standard library | 4 |
| `zipfile` | Python standard library | 4 |

Jedina pronađena datoteka sa zahtjevima za Python koja je praćena u obuhvaćenom opsegu jest `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, a svi su zahtjevi bez fiksiranih verzija. Ostale se lekcije oslanjaju na upute/za uvoz, a ne na potpunu zajedničku datoteku za zaključavanje verzija.

**Izravni inventar paketa za R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Verzije/i status zastarjelosti nisu provjereni jer R nije bio dostupan; ovdje nisu zasebno fiksirane verzije tranzitivnih paketa koje instaliraju ti metapaketi.

| npm manifest | Izravna ovisnost | Deklarirani raspon |
|---|---|---|
| `package.json` (razvojne ovisnosti) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (ovisnosti) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (ovisnosti) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (ovisnosti) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (razvojne ovisnosti) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (razvojne ovisnosti) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (razvojne ovisnosti) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (razvojne ovisnosti) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (razvojne ovisnosti) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (razvojne ovisnosti) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (razvojne ovisnosti) | `vue-eslint-parser` | `^10.0.0` |

Pregledane su datoteke za zaključavanje u korijenu projekta i kvizu. Korijenski PDF manifest navodi docsify-to-pdf 0.0.5; registar je također prijavio 0.0.5 kao najnoviju verziju, što ne potvrđuje da su njezin tranzitivni graf ovisnosti ni izvršavanje PDF-a sigurni. Neuspjeh revizije ostaje neriješen.

| Ovisnost kviza koju je prijavio npm outdated | Trenutačno | Željeno | Najnovije u registru |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/kompajler 3.6 RC i Vue I18n 12 alpha nisu uvedeni. Router 5 i ESLint 10 dodatni su kandidati za nadogradnju na glavnu verziju; nisu tiho nadograđeni niti prikazani kao testirani validacijom Routera 4 / i ESLinta 9. Svi postojeći deklarirani rasponi bili su zadovoljeni. Jedini instalirani Pythonov paket prijavljen kao zastario bio je mpmath 1.3.0, naspram verzije 1.4.1; instalirani SymPy zahtijeva `mpmath>=1.1.0,<1.4`, pa bi nasumična nadogradnja prekršila to ograničenje.

**Zastarjela/uklonjena sučelja koja se pojavljuju u:** sklearn `multi_class`; pandas po satu `H` i `as_matrix`; NumPy `np.float`; mješoviti tipovi `corr`; seaborn `FacetGrid(size=...)` i pozicijski `lineplot`; TextBlob `translate`; ugovori za legacy Gym reset/step/render. U pregledanim engleskim izvorima vremenskih serija nije postojao poziv `mean_squared_error(squared=...)` , stoga nije uvedena nikakva nagađana zamjena.

**Pregledničke/CDN ovisnosti:** Docsify 4.13.1 zabilježen je tijekom izvođenja. HTML datoteka za kuhinju referencira ONNX Runtime Web 1.9.0. Stvarna preglednička aplikacija učitala je tu izvršnu okolinu/model, odbila prazan odabir i vratila japanese za soy sauce, što odgovara izvornom ONNX zaključivanju. Ove brze provjere ne dokazuju ispravnost svih kombinacija, točnost, integritet CDN-a ni podršku za buduće verzije preglednika.

### B. Evidencija izvođenja izvornih bilježnica

Ovo su izvorni rezultati osnovne provjere, a ne ažurirani zbrojevi nakon neovisnih ispravaka. Trajanja su mjerenja pojedinačnih procesa za svaku bilježnicu, a ne zbrojeno proteklo vrijeme.

| Bilježnica | Rezultat osnovne provjere | Sekunde |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | neuspješno | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blokirano – R nije dostupan | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | uspješno | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | uspješno | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blokirano – R nije dostupan | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | uspješno | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | uspješno | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blokirano – R nije dostupan | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | uspješno | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | uspješno | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blokirano – R nije dostupan | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | uspješno | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | neuspješno | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | uspješno | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | uspješno | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blokirano – R nije dostupan | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | uspješno | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | uspješno | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blokirano – R nije dostupan | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | neuspješno | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | uspješno | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blokirano – R nije dostupan | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | uspješno | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | uspješno | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | uspješno | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | uspješno | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blokirano – R nije dostupan | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | neuspješno | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | uspješno | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blokirano – R nije dostupan | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | neuspješno | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | neuspješno | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | neuspješno | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | neuspješno | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | neuspješno | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | neuspješno | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | neuspješno | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | neuspješno | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | neuspješno | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | neuspješno | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | uspješno | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | neuspješno | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | uspješno | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | neuspješno | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | neuspješno | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | neuspješno | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | neuspješno | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | neuspješno | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | neuspješno | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | neuspješno | 41.7 |
| `PyTorch_Fundamentals.ipynb` | uspješno | 18.6 |

Izvori Rmd također su popisani, ali nisu renderirani. Sirove pogreške, upozorenja i izvršene kopije ostaju privatni. Neke izvorne bilježnice interno potiskuju upozorenja, pa prikupljanje upozorenja nije sveobuhvatno. Windowsove/obavijesti o petlji događaja u Jupyteru i nefatalna upozorenja modela nisu pogrešno označeni kao uspješno otklanjanje zastarjelosti.

### C. Vanjska odredišta koja vraćaju 404/410 u osnovnoj provjeri

HTTP status trenutačni je prikaz, a ne dokaz trajnog povlačenja. URL-ovi su prikazani kao kod kako ovaj dodatak s dokazima ne bi predstavljao poznato neispravna odredišta kao preporučene poveznice za učenje. Jedanaest povučenih odredišta kvizova za R zamijenjeno je u #1099; preostala odredišta iz osnovne provjere još treba urediti i/ponovno provjeriti.

| Status | Izvorno odredište |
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

Četiri nedostajuće interne reference bile su dvije putanje do slika u regresijskom R notebooku (`../images/slope.png`, `../images/calculation.png`) i nedostajući `https://` na URL-u paketa janitor u R notebooku i Rmd-u. #1048 obuhvaća te i povezane putanje iz prethodnih lekcija; ne smatra se već spojenim.

### D. Ponovljive skupine naredbi i ograničenja

Sačuvane skripte sesija bilježe točne argumente i pripremu privremenih kopija. Sljedeće su skupine naredbi, a ne tvrdnja da je svako neobavezno pozivanje prošlo.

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

Gornje naredbe za kviz prošle su na novom grafu; test produkcijskih resursa prošao je dvaput. Dokumentirana `/ml-test/` izgradnja s osnovnom putanjom i putanja u pregledniku također su prošle. Stari zamrznuti proxy testni okvir PR-1089 nije generički test za Vite i nije prikazan kao da je nova aplikacija prošla testiranje.

Klasifikacija kandidata/izvođenja s potkrepljenjem koristila su privremene kopije. Naredbe za instalaciju izostavljene su kako bi se izbjegle promjene u zajedničkom okruženju za validaciju; ćelije s miješanom instalacijom/zadržale su svoje uvoze. Petlje za treniranje nisu skraćene. Početni neuspjeh Gym-a zbog preskočenog uvoza i istek vremena za Q-learning s kratkim proračunom bili su problemi s proračunom testnog okvira; konačni ishodi potpunih izvođenja zabilježeni su zasebno, a nisu izbrisani./problemi s proračunom; konačni ishodi potpunih izvođenja zabilježeni su zasebno, a nisu izbrisani.

Rješenje za analizu sentimenta kasnije je prošlo svih šest ćelija nakon pripreme lokalne knjige 1342 iz javne domene, preuzete s Project Gutenberga, i instalacije resursa NLTK-a. `punkt_tab` Taj lokalni testni skup nije predan u repozitorij i razlikuje se od uspješnog zahtjeva vanjskoj usluzi za prevođenje, koji je bio ograničen zbog prevelikog broja zahtjeva.

npm audit u korijenu nije prošao; renderiranje R-a/pokretanja kernela, izgradnja spremnika, cjelovita rješenja za hotelske recenzije i jedno objedinjeno ponovno pokretanje cjelokupnog sadržaja nakon popravaka još nisu dovršeni. Ti nedostaci onemogućuju opću tvrdnju da je sve prošlo ili da su riješeni svi sigurnosni problemi.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->