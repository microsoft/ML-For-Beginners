# Saugyklos būklės peržiūra

Peržiūros data: **2026 m. gruodžio 9 d.**. Pradinė bazinė versija: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Vėlesni pataisymai ir kandidatų patikros atlikti toliau nurodytose atskirai identifikuotose šakose; tai **nėra** vienas bendras švarios kiekvienos pamokos pataisytos versijos sertifikavimas.

Peržiūra atlikta vadovaujantis `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, ir `TROUBLESHOOTING.md`. Dalinis išsiregistravimas neįtraukė sugeneruotų `translations/` ir `translated_images/`. Pataisymai taikomi tik angliškiems šaltiniams; sugeneruoti mokymo programos vertimai turi būti iš naujo sinchronizuoti naudojant Co-op Translator. Esami autoriai, padėkos, licencijavimas ir besimokančiųjų pratimų vietaženkliai išsaugoti.

## 1. Santrauka

**Bendra būklė: 5/10, preliminariai.** Tai prižiūrėtojo vertinimas, o ne statistinis kokybės balas. Vykdymas, techninis tikslumas, nuorodos, saugumo patikra ir priežiūros automatizavimas įvertinti po 1/2 balus: patvirtinti reikšmingi patobulinimai, tačiau nė viena iš šių sričių nėra visiškai sutvarkyta. Šio balo negalima laikyti leidimu išleisti.

Pradiniame vykdymų žurnale nurodyta **51 bloknotas: 20 sėkmingų, 22 nesėkmingi, o 9 užblokuoti, nes nebuvo R**. Iš 42 Python bloknotų pradžioje sėkmingai užbaigta 20; tušti pratimai įtraukti į šiuos neapdorotus skaičius. Vėliau atlikus tikslinius pakartotinius vykdymus patvirtinti pataisyti sprendimai, atkurta pradinė struktūra, tikros Flask prognozės, ONNX išvedimas, viktorinos programa ir Docsify navigacija. Tuščio pradinio šablono sėkmė tėra analizatoriaus/vykdymo dūmų testas, o ne pamokos užbaigimas.

Sukurti devyni tiksliniai pataisymų PR. Vėliau GitHub pranešė, kad visi devyni sujungti; šie sujungimai įvyko ne šios sesijos sujungimo komandomis. Visų 25 anksčiau atidarytų PR apžvalgos atliktos apsaugant jų antraštines versijas; dviejų vykdymo peržiūros buvo atnaujintos jiems pasibaigus. Septynios pradinės problemos tebėra atviros; jų sprendimo būdai ir parengti komentarai pateikiami toliau.

### 10 svarbiausių likusių rizikų ir sprendimų

1. **Vertinimo duomenų nutekėjimas:** klasifikavimo duomenys pradiniame šaltinyje persamplingojami prieš mokymo/ir testavimo rinkinių atskyrimą. #1069 yra esminis pataisymas; bendras jo Python patvirtinimas su #1070 buvo sėkmingas, tačiau jam dar reikia prižiūrėtojo peržiūros.
2. **Neužbaigtas kelių kalbų tinkamumo patvirtinimas:** devyni R bloknotai ir devyni Rmd šaltiniai nebuvo vykdyti/ar atvaizduoti. R paketų suderinamumo ir R sugeneruoto HTML negalima patvirtinti vykdant Python.
3. **Pasenusios sustiprinamojo mokymosi API:** #1087 Gymnasium sprendimas vykdomas, tačiau perkėlimas tebėra esamas funkcinis PR, kurį reikia peržiūrėti. Vieno stochastinio vykdymo vidutinis atlygis buvo 190.17; tai neįrodo, kad CartPole-v1 užduotis išspręsta.
4. **Neišspręstas saugumo darbų sąrašas:** pradinėje versijoje buvo 26 Dependabot ir 60 kodo analizės įspėjimų. Pasirinktų aplinkų švarūs vietiniai auditai šių įspėjimų nepašalina ir nepatvirtina visos saugyklos saugumo.
5. **Sugeneruotas R HTML:** 57 kodo analizės įspėjimai susiję su sugeneruotu R HTML/tiekėjo turiniu. Sugeneruokite iš naujo naudodami palaikomą R įrankių grandinę ir pakartokite analizę; nekeiskite rankiniu būdu įtrauktų/sumažintų bibliotekų.
6. **Išorinės duomenų sąlygos:** viešbučių apžvalgų sprendimams reikia atskirai gauto Kaggle duomenų rinkinio ir išvestinių failų. Nebuvo apeiti autentifikavimo, licencijavimo ar duomenų rinkinio atsisiuntimo reikalavimai.
7. **ARIMA semantika:** valandinio/tenzoriaus suderinamumas pataisytas, tačiau README horizonto/ašių pataisymai, nurodyti #1072, yra atskiras peržiūros sprendimas. Nesujunkite papildomų tikslų lentelės, nenurodytos #1065.
8. **Likusi nuorodų skola:** iš pradžių 29 unikalūs išoriniai adresai grąžino 404/arba 410, o 32 nepavyko patikrinti. Vienuolika nebeveikiančių R viktorinos adresų pakeisti, tačiau visa nuorodų patikra nebuvo pakartota vienoje galutinėje bendroje revizijoje.
9. **Neužbaigti automatiniai patikros vartai:** dabartinės komponavimo darbo eigos netikrina kiekvieno Python/ir R sprendimo, duomenų sąlygos bei nuorodos kiekviename PR. Saugyklos automatinis sujungimas išjungtas; jis nebuvo apeitas.
10. **Leidimo kilmės duomenys vis dar naudoja šabloninius artefaktus:** SLSA išvesties jungtis pataisyta, tačiau darbo eiga vis dar sukuria vietaženklių artefaktus. Prižiūrėtojas turi pasirinkti tikrus leidimo objektus arba atsisakyti nenaudojamo šablono.

### Aplinka ir aprėptis

| Sritis | Išmatuotas rezultatas |
|---|---|
| Python | Izoliuota Python 3.11.14 aplinka; šaltinio vykdymas laikinosiose kopijose |
| Pagrindiniai išbandyti paketai | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Kitos išbandytos vykdymo aplinkos | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / konteineris | `Rscript` nepasiekiamas; Docker Linux variklis nepasiekiamas. Neteigiama, kad R 4.x arba devcontainer komponavimas veikia |
| Viktorinos vientisumas | 52 angliški viktorinos ID, 156 klausimų, kiekvienam klausimui tiksliai vienas atsakymo raktas |
| Nuorodų inventorius | 1 409 ištrauktų nuorodų pasikartojimų; 570 unikalių išorinių URL: 509 veikė, 29 grąžino HTTP 404/arba 410, 32 užblokuoti/nepatikrinti; keturi tikrai neegzistuojantys vidiniai adresai |
| Docsify | Atvaizduota 4.13.1 versija; šoniniame pagrindinio puslapio meniu buvo 19 nuorodų; regresijos įrankių pamokos navigacija atvaizduota su 15 šoninio meniu nuorodų ir viktorinos ID 9/10 |
| Turinio peržiūra | Tikslinė techninė nesėkmių, API, vertinimo eiliškumo, prognozių semantikos ir viktorinų peržiūra; nebuvo išsamiai ir nepriklausomai tikrintas kiekvienas prozos teiginys, grafikas ar autorystės priskyrimas |

Priklausomybės/importų inventoriuje yra Python pagalbinės priemonės ir bloknotų langeliai, Python reikalavimų manifestas, abu npm manifestai/bei užrakinimo failai ir R bibliotekų deklaracijos. Toliau pateikti skaičiai ir pasenusios API yra patikimesni už prielaidą, kad kiekviena deklaruota priklausomybė yra atskirai užrakinta ar išbandyta.

## 2. Rezultatai pagal pamokas

Lentelėje atskiriamas įvykdytas sprendimas nuo pradinio šablono su pratimais. **R užblokuota** reiškia, kad nei R bloknoto, nei atitinkamo Rmd tinkamumas nebuvo patvirtintas. **N/A** reiškia, kad atitinkamoje pamokoje nėra bloknoto, o ne tai, kad proza buvo nepriklausomai patvirtinta.

Sugedusių nuorodų stulpelyje skaičiuojami unikalūs išoriniai adresai, grąžinę 404/arba 410 pradiniame tos pamokos medžio momentiniame vaizde. Nulis nereiškia, kad nebuvo užblokuotų užklausų, netikrų 404 puslapių, bendrųjų viktorinos pradžios puslapio nuorodų ar trūkstamų vidinių adresų. Visos 26 vertintos angliškų pamokų README ir viktorinos poros pataisytos ir patikrintos pagal tiesioginius pavadinimus #1097.

| Pamoka | Vykdymai (Py/R) | Tikslumo problemos / Ribos | Pasenusios API | Sugedusios nuorodos, pradinė versija | Veiksmas |
|---|---|---|---|---:|---|
| 1. Įvadas į ML | N/A / N/A | Trims viktorinos sąvokoms reikėjo tikslesnės formuluotės; netvirtinama, kad visas ML imituoja smegenis | Tikslinėje prozos peržiūroje nieko nenustatyta | 0 | #1104 pakeičia keturias angliškas viktorinos eilutes |
| 2. ML istorija | N/A / N/A | Tikslinių techninių trūkumų nenustatyta; istoriniai teiginiai nebuvo išsamiai patikrinti pagal šaltinius | N/A | 0 | Viktorinos nuorodos pataisytos; palikti turinio peržiūros veiksmus |
| 3. Sąžiningumas | N/A / N/A | Atsakingo AI išteklių pakaitalai nepriklausomai patikrinti | Nebenaudojamų išteklių adresai | 0 | #1046 peržiūrėtas; automatinį sujungimą atmetė saugyklos politika |
| 4. ML metodai | N/A / N/A | Tikslinių trūkumų nenustatyta; tai nėra išsamus tikslumo patvirtinimas | N/A | 0 | Viktorinos nuorodos pataisytos |
| 5. Regresijos įrankiai | Sprendimas sėkmingas; atkurtas pradinio šablono dūmų testas taip pat sėkmingas / R užblokuota | Tuščias pradinis šablonas turi likti pratimu, o ne nukopijuotu sprendimu | Nėra Python sprendimą blokuojančių problemų | 1 | #1096 sujungtas; R patikrą dar reikia atlikti |
| 6. Regresijos duomenys | Python pradinis šablonas/sprendimas sėkmingas / R užblokuota | Naujų vykdymo trūkumų nenustatyta | Nerasta Python API, kuri blokuotų vykdymą | 0 | Išsaugoti skirtumą tarp sprendimo išvesties ir pradedančiųjų pratimo |
| 7. Tiesinė / polinominė regresija | Python sėkmingai įvykdyta / R užblokuota | Siūlomas pakaitalas, nurodytas #1057, veda į logaritminės transformacijos skyrių | Ištekliaus nuoroda, ne modelio API | 3 | Paskelbtas pasiūlymas dėl polinominio inkaro; #1048 apima kelias R nuorodas/ir vaizdus |
| 8. Logistinė regresija | Python sėkmingai įvykdyta / R užblokuota | Naujų vykdymo trūkumų nenustatyta | Pašalintam pandas dokumentacijos adresui reikia tinkamai parinkto pakaitalo | 1 | Išsaugoti modelio semantiką; užbaigti R/nuorodų tinkamumo patikrą |
| 9. UFO žiniatinklio programa | Sprendimas sėkmingas; pradinio šablono dūmų testas sėkmingas / N/A | Tikros prognozės/po validavimo sėkmingai išlaikė požymių tvarkos testus/sąrankos pataisymai; tikslumo teiginio nėra | Nepakeistame mokymo bloknote liko įspėjimų | 0 | #1096 ir #1100 sujungti |
| 10. Įvadas į klasifikavimą | Sprendimas sėkmingas; taip pat pakartotinai vykdytas su pataisymų kandidatais / R užblokuota | SMOTE turi būti taikomas atskyrus pradinius duomenis; seną subalansuotą CSV reikia sugeneruoti iš naujo | Vertinimo eiliškumo pataisymas, ne vien sintaksės | 2 | #1069 peržiūrėtas; keturi bendri Python sprendimo vykdymai sėkmingi |
| 11. Pirmieji klasifikatoriai | Pradinė versija nesėkminga; kandidatinis sprendimas sėkmingas / R užblokuota | Išsaugoti aiškų OvR ketinimą ir pašalinti pasenusį argumentą | Pašalinta `multi_class` | 3 | #1070 + #1069 bendras vykdymas sėkmingas; tai nėra nepriklausoma PR antraštinės versijos CI patikra |
| 12. Daugiau klasifikatorių | Sprendimas sėkmingas; kandidatas pakartotinai įvykdytas sėkmingai / R užblokuota | Paveldi klasifikavimo duomenų/vertinimo eiliškumo problemą | Atskiros blokuojančios API nenustatyta | 2 | #1069; R ir šaltinių nuorodas dar reikia patikrinti |
| 13. Taikomasis klasifikavimas | Sprendimas sėkmingas; vietinis ir naršyklės ONNX išvedimas sėkmingas / N/A | Ta pati duomenų nutekėjimo problema; išvedimo dūmų testas nėra tikslumo patvirtinimas | Esama naršyklės CDN vykdymo aplinka taip pat įkėlė modelį | 0 | #1069 peržiūrėtas; sojų padažo vektorius pateikė rezultatą `japanese` abiejose vykdymo aplinkose |
| 14. Klasterizavimo vizualizavimas | Pradinė versija nesėkminga; visas pataisytas sprendimas sėkmingas / R užblokuota | Koreliaciją skaičiuoti tik skaitiniams požymiams | `corr` mišrūs tipai; seaborn `FacetGrid(size=...)` | 3 | #1098 sujungtas; skaitinių/grafiko invariantai patikrinti |
| 15. K-means | Pradinė versija nesėkminga; visas pataisytas sprendimas sėkmingas / R užblokuota | Testavimo bloknote tęstinis tikslas klaidingai klasifikuojamas; sąmoningai neperdaryta | Pozicinė seaborn `lineplot`; prozos langelis pažymėtas kaip Python | 2 | #1098 sujungtas; alkūnės/klasterių patikros sėkmingos; testavimo bloknotui reikia modeliavimo sprendimo |
| 16. NLP įvadas | N/A / N/A | Reikia įdiegti ir NLTK išteklius, ne vien Python paketus | Korpuso/išteklių sąlygos | 0 | Nepainioti paketų diegimo su korpuso įdiegimu |
| 17. NLP užduotys | N/A / N/A | Tikslinių vykdymo teiginių apie vien prozos pavyzdžius nėra | Nebenaudojamas išorinio korpuso/ištekliaus adresas | 1 | Atrinkti tinkamą ištekliaus pakaitalą |
| 18. Vertimas / sentimentas | Pradinėje versijoje trūko vietinio teksto; vėliau, įvykdžius būtinas sąlygas, sėkmingai įvykdyti visi šeši sprendimo langeliai / N/A | Viešojo naudojimo knyga ir `punkt_tab` būtini; vertimo paslaugos pakaitalas grąžino per daug užklausų apribojimų | Pašalinta `TextBlob.translate()` iš prozos | 0 | #1071/#1062 peržiūrėtas; priklausomybės patvirtinimas privačiai neišspręstas |
| 19. Viešbučių apžvalgos 1 | Pradinio šablono dūmų testas sėkmingas; sprendimą blokuoja būtina sąlyga / N/A | Reikalingas Kaggle duomenų rinkinys; visas sprendimas nepatikrintas | Išvada apie API neperžengia duomenų blokavimo ribos | 0 | #1096 sujungtas; gauti leidžiamą naudoti duomenų rinkinį ir pakartoti vykdymą |
| 20. Viešbučių apžvalgos 2 | Pradinio šablono dūmų testas sėkmingas; tris sprendimus blokavo būtinos sąlygos / N/A | Šaltinio/reikalingi filtruoti viešbučių duomenys; išvesties tikslumas nepatikrintas | Išvada apie API neperžengia duomenų blokavimo ribos | 0 | #1096 sujungtas; atlikti visus etapus paruošus duomenis leistinu būdu |
| 21. Įvadas į laiko eilutes | Pradinė versija nesėkminga; visas pataisytas sprendimas sėkmingai įvykdytas per 46.25 s / N/A | Patvirtinta, kad tiksliai išsaugotos 26 304 įvesties eilutės | Didžiosios raidės valandinio dažnio žymuo | 0 | #1101 sujungtas; aprėptos visos pagalbinių priemonių kopijos |
| 22. ARIMA | Pradinė versija nesėkminga; visas suderinamumo sprendimas sėkmingai įvykdytas per 581.67 s / N/A | Horizonto/prozos/ašių problema lieka atskira; nurodyta MAPE priklauso nuo konkretaus vykdymo | `H` dažnio žymuo, pašalintas `as_matrix` | 0 | #1101 sujungtas; #1072 peržiūrėtas, #1065 paprašyta pakeitimų |
| 23. SVR | Pradinė versija nesėkminga; sprendimas sėkmingai įvykdytas per 45.81 s / N/A | Veikiantis bloknotas sąmoningai sustoja ties `x_train, y_train = None`; tai nėra užbaigto sprendimo trūkumas | Pašalinta `as_matrix`, numatytasis valandinis dažnis | 0 | #1101 sujungtas; įspėjimas dėl požymių pavadinimų liko |
| 24. Q-learning | Pradinė versija nesėkminga; abu kandidatiniai sprendimai sėkmingi / N/A | Pagrindinis vykdymas truko 78.5 s, užduotis – 156.9 s; stochastinis laikas ir išvestys nėra deterministinės garantijos | Pašalinta `np.float`; README įtraukos | 0 | #1088 peržiūrėtas remiantis galutinio viso vykdymo įrodymais |
| 25. Gym | Pradinė versija nesėkminga; visas kandidatinis sprendimas sėkmingai įvykdytas per 1 207.9 s / N/A | 100 000 mokymo epizodų; vidutinis vertinimo atlygis 190.17/100 epizodų, tai nėra teiginys, kad užduotis išspręsta | Gym pakeistas į Gymnasium; reset/step/ir render API | 1 | #1087 peržiūrėtas; sujungti #1082; darbalaukio sąsaja nepatikrinta |
| 26. Praktiniai taikymai | N/A / N/A | Tikslinių techninių trūkumų nenustatyta | Nebenaudojamo diegimo/segmentavimo ištekliai | 2 | Viktorinos nuorodos pataisytos; išteklių atranka dar nebaigta |
| Papildomas derinimo pabaigos tekstas | N/A / N/A | Nėra apibrėžtos angliškos viktorinos poros; nesugalvokite ir nenaudokite nesusijusių vertinimo ID | N/A | 0 | Mokymo programos savininkas turi nuspręsti, ar tai vertinama pamoka, ar nevertinamas pabaigos tekstas |
| Papildymas: PyTorch pagrindai | Visas sąsiuvinis įvykdytas per 18,6 s / N/A | Vykdymas nėra viso pedagoginio/turinio kokybės patvirtinimas | Tikrinant PyTorch nerasta blokuojančių API | Žr. pagrindinį inventorių | Laikyti atskirai nuo 26 klasikinių ML vertinimų |

Visuose 27 pamokų/papildomuose README failuose buvo užduoties/iššūkio/peržiūros arba žinių patikrinimo žymeklių. Ši struktūrinė patikra neįrodo kiekvienos užduoties kokybės ar išsamumo. Pagrindinėje navigacijoje pateikiamos 25 sunumeruotos pamokos ir du papildomi įrašai, o saugykloje aprašoma 26 vertinamų pamokų; šį pateikimą reikia patikslinti nekeičiant autorių kreditų ir neišgalvojant vertinimų.

### Programos patikros

Flask pataisai skirta dešimt tikslinių testų, kuriuose naudojamas modelis, išmokytas iš tikrojo sprendimo sąsiuvinio laikiname duomenų medyje. Jie apima tinkamus/perrikiuotus/dešimtainius požymius, tikslų kategorijų skaičių, trūkstamus/papildomus/pasikartojančius/ne skaitinius/ne baigtinius/ir leistinas ribas viršijančius įvesties duomenis, įskaitant ribines reikšmes, modelio vietą iš kito darbinio katalogo, trūkstamo modelio pranešimą ir tiesioginį paleidimą ne derinimo režimu. Senasis sekamas pickle failas nebuvo pakeistas ir nepateiktas kaip perkeliamas modelis.

Klasifikavimo ONNX modelis įkeltas naudojant ONNX Runtime 1.32.0 ir pateikė `thai` kai buvo atliktas float32 nulio vektoriaus bandomasis paleidimas, kurio forma `(1, 380)`. Tikroji naršyklės programa taip pat įkėlė savo CDN vykdymo aplinką/modelis: pasirinkus sojų padažą gauta `japanese`, tai atitiko savąją išvadą, kai nustatytas 327 požymis. Pasirinkus nieko, pateiktas numatytas patvirtinimo pranešimas; užfiksuotų išvadų klaidų nebuvo. Tai yra įkėlimo,/įvesties/išvesties ir sąsajos bandomosios patikros, o ne tikslumo ar visų įvesties derinių patvirtinimas.

## 3. Problemos rūšiavimas

Visos septynios atviros problemos buvo gautos su `gh issue list --state open --limit 500` ir struktūriniais laukais. Visos septynios galiojo atitinkamoje pradinėje būsenoje; nė viena nebuvo tyliai uždaryta kaip pasenusi ar pažymėta kaip išspręsta vien dėl to, kad yra galimas PR.

Toliau pateikti komentarai yra juodraščiai, o ne paskelbti problemų komentarai. Žymos yra rekomendacijos, o ne teiginiai, kad jos buvo pritaikytos. Šiuose viešuose problemų komentaruose neturi būti jokios informacijos apie pažeidžiamumus.

| # | Pavadinimas | Kategorija | Atkūrimo / būsena | Rekomenduojamas veiksmas |
|---|---|---|---|---|
| #1084 | Užduoties duomenų rinkinio nuoroda neveikia (Poetinė licencija / Emily Dickinson) | Neveikianti nuoroda / duomenų prielaida | Galioja; PoetryDB pakeitimo galutinis taškas grąžino 446 eilėraščių įrašus, o vietinis nuotaikos testas buvo sėkmingas | Nuoroda #1085; prižiūrėtojo peržiūra, tada uždaryti sujungus/patvirtinta |
| #1081 | 8-Reinforcement/2-Gym pasenęs | Klaida / priklausomybė | Galiojanti senosios API klaida; #galimas 1087 pakeitimas vykdomas iki galo | Sujungti #1087/#1082; migracijos automatiškai nesujungti |
| #1063 | 7-TimeSeries/2-ARIMA klaidos | Turinys / prognozės teisingumas | Galiojanti horizonto/grafiko problema, nepriklausanti nuo pandas suderinamumo pataisos | Peržiūrėti #1072; teikti pirmenybę, o ne #1065; palikti atvirą, kol bus patvirtintas semantinis pataisymas |
| #1061 | translate funkcijos nerasta textblob | Klaida / pašalinta API | Galioja naudojant dabartinę TextBlob versiją; siūlomas pakeitimas apribotas dažnio ribojimu | Sujungti #1071/#1062; priklausomybės sprendimas lieka privatus |
| #1059 | multi_class mokomojoje medžiagoje naudojama, bet sklearn 1.5 pasenusi | Klaida / pašalinta API | Dabartinis sprendimas neveikė; aiškus OvR kandidatas veikė | Peržiūrėti #1070 su #1069; teikti pirmenybę, o ne #1060 |
| #1056 | Polinominės regresijos pavyzdžio nuoroda pasenusi | Neveikianti nuoroda | Galioja; siūlomas naujas puslapis išsprendžia problemą, bet nuoroda į netinkamą poskyrį | Pritaikyti tiesioginį pasiūlymą #1057; tinkama nedidelė dokumentacijos užduotis, jau yra aktyvus PR |
| #1055 | SMOTE prieš train_test_split užteršia vertinimą | Turinys / vertinimo teisingumas | Galioja; sintetiniai pavyzdžiai neturi patekti į testo pasiskirstymą | Peržiūrėti #1069, iš naujo generuoti duomenis ir peržiūrėti metrikas; modeliavimo pakeitimas netinka žymai „good first issue“ |

**Juodraštis problemai #1084:** „Ačiū, kad pranešėte. Reikia pakeisti užduotyje naudojamą tekstyno nuorodą. Patikrinau pasiūlytą PoetryDB galutinį tašką, nurodytą #1085: JSON pateikia pavadinimus ir eilėraščių eilutes, o išsaugoto failo/TextBlob nuotaikos pavyzdys veikia. Peržiūrėkite šį tikslinį pakeitimą; problema turėtų likti atvira, kol užduoties atnaujinimas bus sujungtas ir patvirtintas.“

**Juodraštis problemai #1081:** „Patvirtinta naudojant dabartines priklausomybes. Visas #1087 sprendimas dabar veikia su Gymnasium, įskaitant 100 000 mokymo epizodų ir GIF išvestį aplinkoje be grafinės sąsajos. Tai patvirtina vykdymą, bet ne išspręstos užduoties rezultatą ar atvaizdavimą darbalaukyje. Sujunkite persidengiančius #1082 pakeitimus ir uždarykite šią problemą tik po to, kai migracija bus peržiūrėta ir sujungta.“

**Juodraštis problemai #1063:** „Patvirtinta. Suderinamumo pataisos, esančios #1101, savaime neišsprendžia README aprašytų prognozės tikslo ir grafikų semantikos problemų. #1072 sprendžia šias problemas; #1065 vietoje to prideda papildomą tikslą trijų žingsnių horizontui. Patikrinkite 1 ir 3 horizontus, o prieš uždarydami užtikrinkite, kad README ir sprendimas sutaptų.“

**Juodraštis problemai #1061:** „Patvirtinta: dabartinė TextBlob versija nebeturi translate(). #1071 pateikia atskirą vertimo priklausomybę, o #1062 senąjį kvietimą palieka neveikiantį. Peržiūros metu tiesioginę užklausą pakeitimui gauti apribojo dažnio limitas, todėl neteigiu, kad ji visiškai kvalifikuota. Prieš uždarydami nuspręskite dėl palaikomo pasirenkamosios paslaugos būdo.“

**Juodraštis problemai #1059:** „Patvirtinta dabartinėje scikit-learn aplinkoje. Kartu pritaikius #1070 ir atskirą vertinimo eiliškumo pataisą iš #1069, veikia visi keturi Python klasifikavimo sprendimai. Tai bendro pataisų rinkinio įrodymai, o ne nepriklausomas PR galvos CI. Peržiūrėkite aiškų OneVsRestClassifier pakeitimą, o ne palikite pasenusį pagrindinį kvietimą.“

**Juodraštis problemai #1056:** „Patvirtinta. Siūlomas pakaitinis puslapis, nurodytas #1057, egzistuoja, tačiau jo fragmentas nukreipia į logaritminę transformaciją, o ne į polinominių pavyzdžių skiltį. Tiesioginis pasiūlymas dabar nukreipia į esamą polinominės regresijos pavyzdžių skiltį. Pritaikykite šį tikslinį pataisymą ir leiskite sugeneruotiems vertimams iš naujo sinchronizuotis su anglų kalba.“

**Juodraštis problemai #1055:** „Patvirtinta. Duomenų padalijimas po persamplinimo iškreipia vertinimo pasiskirstymą. #1069 perkelia persamplinimą į mokymo duomenis; kartu su #1070 veikia visi keturi Python sprendimų sąsiuviniai. Iš naujo sugeneruokite pradinį nesubalansuotą išvalytą CSV, o ne pakartotinai naudokite jau subalansuotą failą, ir prieš uždarydami peržiūrėkite gautas atidėtosios imties metrikas.“

## 4. Užklausų dėl pakeitimų peržiūra

Pradiniame inventoriuje naudota `gh pr list --state open --limit 200`. Peržiūrėtos visos 25 esamos užklausos dėl pakeitimų: jų apimtis, galvos revizija, patikros, CLA, konfliktai,/sujungimo būsena, sugeneruoti vertimai ir senumas. Peržiūros buvo pateiktos tik patvirtinus, kad tikrintas PR vis dar atviras su peržiūrėta galva; netinkamam polinominės regresijos inkarui pateiktas tikras tiesioginis GitHub pasiūlymas.

Toliau esančiame CI stulpelyje pateiktos patikros, kurias GitHub nurodė užfiksuotoje momentinėje kopijoje. Sėkminga CLA arba CodeQL patikra nereiškia, kad sąsiuvinis buvo įvykdytas. Pradiniai sujungimo metaduomenys nurodė, kad sujungti galima, bet laukiama privalomos peržiūros; vėlesniuose sąrašo atsakymuose kartais buvo pateikta/, o tai neįrodo, kad konfliktas ar peržiūros reikalavimas išnyko. `UNKNOWN`“

Senumas ir neveiklumas apskaičiuoti UTC kalendorinėmis dienomis iki 2026 m. gruodžio 9 d., naudojant prieš šias peržiūras užfiksuotus sukūrimo ir/atnaujinimo laikus. Tai nėra praėjusių valandų matavimai ir nėra pagrindas automatiškai uždaryti kitaip tinkamą pataisą.

<!-- PR_TABLE -->

| # | Pavadinimas | Senumas / neveiklumo dienos | CI momentinė kopija | Rizika | Sprendimas / tikroji peržiūra |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Pataisyti pašalintą np.float ir įtraukos klaidą 1-QLearning | 8 / 8 | licencija/cla: SUCCESS | Funkcinis pamokos pakeitimas | Visas kandidatas išbandytas; žmogaus peržiūra; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Perkelti 2-Gym pamoką iš senosios Gym į Gymnasium | 8 / 8 | licencija/cla: SUCCESS | Funkcinė migracija; nedeterministinis mokymasis | Visas kandidatas išbandytas; sujungti #1082; žmogaus peržiūra; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Pataisyti valandinių duomenų įkėlimą pandas 3 aplinkoje | 8 / 8 | licencija/cla: SUCCESS | Dalinė suderinamumo aprėptis | Rekomenduojama uždaryti; pakeista sujungtu #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Atkurti atsisiunčiamą poezijos tekstyną NLP nuotaikos analizės užduočiai | 13 / 13 | licencija/cla: SUCCESS | Nedidelis duomenų išteklių dokumentacijos pakeitimas | Galutinis taškas/vietinė nuotaikos analizė patikrinta; reikia prižiūrėtojo sprendimo; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Atnaujinti klasterizavimo README kodą | 19 / 19 | licencija/cla: SUCCESS | Mišri darbo eiga; netinkamas sąsiuvinis | Prašoma pakeitimų; išskaidyti/pašalinti pakeitimus, kuriuos pakeitė naujesni; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Perkelti Gym pavyzdžius į Gymnasium | 31 / 18 | licencija/cla: QUEUED | Persidengianti funkcinė migracija | Sujungti su #1087; atskira galva neįvykdyta; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | techninis pakeitimas(i18n): sinchronizuoti vertimus su naujausiais šaltinio pakeitimais | 33 / 32 | Analizuoti (veiksmai): SUCCESS; analizuoti (javascript-typescript): SUCCESS; analizuoti (python): SUCCESS; licencija/cla: QUEUED; CodeQL: SUCCESS | Sugeneruoti vertimai; pakeitimų apimtis netinkama | Vertimų prižiūrėtojo peržiūra; automatiškai nejungti; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Pataisyti ARIMA prognozių tikslus ir grafiko ašis | 33 / 0 | Analizuoti (veiksmai): SUCCESS; analizuoti (javascript-typescript): SUCCESS; analizuoti (python): SUCCESS; CodeQL: SUCCESS; licencija/cla: SUCCESS | Prognozės teisingumas | Siūlomo horizonto/grafiko patvirtinimas; žmogaus peržiūra; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Pakeisti pašalintą TextBlob vertimo API | 33 / 0 | Analizuoti (veiksmai): SUCCESS; analizuoti (javascript-typescript): SUCCESS; analizuoti (python): SUCCESS; CodeQL: SUCCESS; licencija/cla: SUCCESS | Nauja paslauga/priklausomybė; vykdymo dažnio apribojimas | Siūlomi pakeitimai; laukiama privataus sprendimo dėl priklausomybės; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Pakeisti pasenusį LogisticRegression multi_class parametrą | 33 / 0 | Analizuoti (veiksmai): SUCCESS; analizuoti (javascript-typescript): SUCCESS; analizuoti (python): SUCCESS; CodeQL: SUCCESS; licencija/cla: SUCCESS | Pašalinta API; išsaugoti OvR semantiką | Bendri Python vykdymai sėkmingi; žmogaus peržiūra; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Taikyti SMOTE tik padalijus duomenis į mokymo ir testavimo rinkinius | 33 / 0 | Analizuoti (veiksmai): SUCCESS; analizuoti (javascript-typescript): SUCCESS; analizuoti (python): SUCCESS; CodeQL: SUCCESS; licencija/cla: SUCCESS | Duomenų nutekėjimas vertinant / metrikos | Bendri Python vykdymai sėkmingi; žmogaus/peržiūra; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Pataisyti ARIMA pamokos rezultatų lentelę ir grafikus | 33 / 33 | licencija/cla: SUCCESS | Neteisingas ketvirtasis tikslas | Prašoma pakeitimų; teikti pirmenybę #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Pataisyti TextBlob translate pavyzdį 3-Translation-Sentiment | 35 / 33 | licencija/cla: SUCCESS | Užduotis vis dar nevykdoma | Sujungti su palaikomo metodo sprendimu #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Pataisa: multi_class pasenusio parametro klaida | 38 / 32 | licencija/cla: SUCCESS | Paliktas pasenęs pagrindinis kvietimas | Prašoma pakeitimų; teikti pirmenybę #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Pataisyti neveikiančią polinominės regresijos pavyzdžių nuorodą (#1056) | 41 / 33 | licencija/cla: SUCCESS | Nuoroda į netinkamą poskyrį | Prašoma pakeitimų; paskelbtas tiesioginis pakeitimo pasiūlymas; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licencija/cla: QUEUED | Neintegruotas, nesusijęs pagrindinio katalogo projektas | Rekomenduojama uždaryti arba pateikti atskirą, aiškios apimties pasiūlymą; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Pataisyti tuščią sąsiuvinį atkuriant tinkamą JSON struktūrą (#1010) | 62 / 33 | licencija/cla: QUEUED | Veikiantis sprendimas pakeičia besimokančiojo užduotį | Rekomenduojama uždaryti; pakeista #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Pataisyti paveikslėlių kelius ir nuorodas R sprendimų sąsiuviniuose | 63 / 33 | licencija/cla: SUCCESS | Dokumentacijos nuorodos R šaltiniuose | Siūloma atnaujinti bazę; R atvaizdavimas neprieinamas; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Nukreipti STAT 501 polinominės regresijos pavyzdžių nuorodą į dabartinį puslapį | 72 / 33 | licencija/cla: SUCCESS | Sugeneruoti vertimai; netinkamas poskyris | Prašoma pakeitimų; sujungti anglišką pataisą; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Pakeisti nebeveikiančią „Microsoft Responsible AI“ nuorodą | 72 / 26 | licencija/cla: SUCCESS | Paprastas išteklių nuorodos pakeitimas | Apsaugotas automatinis sujungimas atmestas; reikia prižiūrėtojo sprendimo; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | Pataisyti pasenusią pandas as_matrix naudojimo tvarką | 88 / 33 | licencija/cla: SUCCESS | Dalinė/pasikartojanti pagalbinės funkcijos pataisa | Rekomenduojama uždaryti; pakeista #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Į README įtraukti „GitHub Codespaces“ greitosios pradžios ir mokymo programų krypčių planą | 88 / 33 | licencija/CLA: SĖKMINGAI PATVIRTINTA | Reikšmingas sąrankos/plano papildymas | Siūlomas išskaidymas/reikalavimų patikslinimas; savininko peržiūra; [KOMENTARAS](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | pataisyti(dokumentacijos): atnaujinti teksto formatavimą 2-Regresijos įrankių užrašinėje | 90 / 33 | licencija/CLA: EILĖJE | Pradinį variantą pakeičia išsamus pavyzdys | Rekomenduojama uždaryti; pakeitė #1096; [KOMENTARAS](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Pakeisti as_matrix() į to_numpy() masyvams | 121 / 33 | licencija/CLA: SĖKMINGAI PATVIRTINTA | Pasikartojantis bendro pagalbinio įrankio pakeitimas | Rekomenduojama uždaryti; pakeitė #1101; [KOMENTARAS](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Pakeisti as_matrix() į to_numpy() suderinamumui | 121 / 33 | licencija/CLA: SĖKMINGAI PATVIRTINTA | Tik vienas vietinis pagalbinis įrankis | Rekomenduojama uždaryti; pakeitė #1101; [KOMENTARAS](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Sujungimo veiksmai

Vienintelis bandymas sujungti buvo apsaugotas `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, patikrinus jo ribotą apimtį ir pakeitimo tikslus. „GitHub“ jį atmetė, nes šioje saugykloje automatinis sujungimas neįjungtas. Tiesioginis sujungimas, alternatyvi sujungimo API, priverstinis perkėlimas ar apsaugos apėjimas nebuvo atlikti.

Šios sesijos metu automatiškai nebuvo sujungta jokia pagrindinės versijos migracija, darbo eigos pakeitimas, sugeneruotas vertimo PR ar reikšmingas modeliavimo pakeitimas. Vėliau „GitHub“ pranešė apie naujai atidarytų taisymo PR sujungimus; jų dabartinės būsenos pateiktos toliau, nepriskiriant šių išorinių sujungimo veiksmų šiai peržiūrai.

## 5. Saugumo išvados ir apribojimai

Jautrūs skaitytuvų įrašai ir pritaikomumo tyrimai buvo saugomi privačiuose sesijos artefaktuose. Viešose užduotyse nebuvo paskelbta jokios pažeidžiamumo informacijos. Privatus, į MSRC orientuotas pirminis vertinimo projektas **nėra** pateiktas pranešimas apie saugumo spragą ir neteigiamas, kad skaitytuvų išvados patvirtintos kaip išnaudojami pažeidžiamumai.

Pradinėje būsenoje buvo **26 atviros „Dependabot“ įspėjamosios žinutės** (3 kritinės, 8 aukšto, 13 vidutinio ir 2 žemo lygio), **60 atvirų kodo analizės įspėjimų** (43 aukšto ir 17 vidutinio lygio), o užfiksuotame API atsakyme nebuvo pateikta jokių slaptųjų duomenų analizės įspėjimų įrašų. Skirtingų skaitytuvų skaičiai persidengia, todėl jų negalima sudėti ir laikyti unikalių išnaudojamų pažeidžiamumų skaičiumi. Tuščias slaptųjų duomenų analizės atsakymas neįrodo, kad istorijoje nėra jokių slaptųjų duomenų.

| Rimta | Sritis | Išvada / įrodymų būsena | Pataisymas arba tolesnis veiksmas | PR |
|---|---|---|---|---|
| KRITINIS / AUKŠTAS / VIDUTINIS / ŽEMAS, priskirtas skaitytuvo | Priklausomybių įspėjimai | 26 pradinės būsenos įspėjimai; nenustatyta, kurios priklausomybės paveiktos visoje saugykloje ir ar visi įspėjimai pašalinti | Iš naujo nuskaityti sujungtus priklausomybių grafus; likusius su konkrečiais aprašais susijusius įspėjimus įvertinti privačiai | #1102 pakeičia viktorinos priklausomybių grafą, bet ne visas saugyklos priklausomybes |
| AUKŠTAS / VIDUTINIS, priskirtas skaitytuvo | Kodo analizė | 60 pradinės būsenos įspėjimų; 57 susiję su sugeneruotu R HTML/tiekėjo turinys | Sugeneruoti iš naujo naudojant palaikomą R įrankių grandinę ir nuskaityti; likusius pirmosios šalies įrašus įvertinti privačiai | Nebuvo nei visuotinio atmetimo, nei rankinio sumažintų bibliotekų pataisymo |
| Priklausomybių audito išvada, o ne teiginys apie išnaudojimą | Viktorinos npm grafas | Pirminis auditas: 41 radinys; naujame užrakintame grafe pranešta apie nulį | Sėkmingai atliktas švarus įdiegimas, kompiliavimas, lint, tiksliniai testai ir išsami naršyklės patikra | #1102 |
| Žemo lygio sustiprinimas | Esamos darbo eigos prieigos raktų apimtys | Užrakinti/SLSA kompiliavimui trūko aiškiai nustatytų minimalių apimčių | Issue-lock užduočiai suteikta tik teisių rašyti į užduotis apimtis; numatytoji kompiliavimo teisė pakeista į tik skaitymo; esamos kilmės patvirtinimo apimtys paliktos | #1103 |
| Žemo lygio teisingumas / vientisumas | Kilmės patvirtinimo darbo eigos išvestis | Maišos skaičiavimo žingsnis pateikė kitą raktą nei tas, kurį naudojo užduoties išvesties vartotojas | Susieti pateiktą `digests` raktą ir patikrinti tikrąsias failų maišas | #1103; dėl tikrųjų leidimo artefaktų dar reikia apsispręsti |
| Sustiprinimas, nuotolinis išnaudojimas nenustatytas | Vietinė „Flask“ mokomoji programa | Įvestis/sąranka/derinimo veikimas buvo nepatikimas; pastebėtas tik patikimas vietinis modelio įkėlimas | Aiškios baigtinės/ribos tikrinamos savybės, aiškios klaidos, deterministinis modelio kelias ir paleidimas be derinimo režimo | #1100 |
| Pritaikomumas nepatvirtintas | Pasirenkama, tikrinimui skirta priklausomybė | Istoriniame saugumo pranešime nurodytas atviras versijų intervalas sukėlė papildomą vėliavėlę; vėlesnių versijų kenkėjiškumas nenustatytas | Papildymas pašalintas, saugumo pranešimo nenuslopinant; atkurtos aplinkos auditas rodo nulį; tolesnis privatus tyrimas tęsiamas | Šios peržiūros metu iš šio eksperimento nebuvo pridėta jokia nauja priklausomybė |
| Nepatikrinta | Šakninio katalogo PDF įrankiai | Šakninio katalogo npm auditas nepavyko su klaida „must provide string spec“ tiek naudojant sukonfigūruotą, tiek tiesioginį registrą | Pataisyti/ir atskirai pakartoti įrankių/auditą; tai nėra švarus rezultatas | Prižiūrėtojo tolesni veiksmai |

Visos penkios patikrintos dabartinės darbo eigos jau naudojo pagal commit SHA nurodytas veiksmų versijas. Nebuvo nustatyta `pull_request_target` nei naudojimo, nei tiesioginio nepatikimo įvykio išraiškos įterpimo į apvalkalo komandas. Ribota šaltinio kodo peržiūra negarantuoja, kad būsimi darbo eigos pakeitimai ar trečiųjų šalių veiksmų vidus bus saugūs.

Galutinės izoliuotos aplinkos ataskaitos `pip-audit` rodo nulį žinomų pažeidžiamumų **pašalinus pasirenkamą, tikrinimui skirtą priklausomybę**. Tai neįrodo, kad ankstesnis vykdymas buvo saugus, nepatvirtina artefaktų kilmės, neapima visų galimų besimokančiųjų įdiegimų ir nepakeičia „GitHub“ įspėjimų vertinimo. Prieš toliau dirbant su nepatikimomis priklausomybėmis, sukurkite naujas vienkartines tikrinimo aplinkas.

### Saugumo peržiūros santraukos formatas

Toliau pateiktas patvirtintas sustiprinimo pastebėjimas yra žemo rimtumo lygio; tai nėra naujai įrodytas išnaudojamas pažeidžiamumas. Vien skaitytuvų aptikti įrašai atskirti nuo šio šaltinio lygmens pastebėjimo.

| # | Rimta | Failas | Eilutės | Pažeidžiamumas | Patikimumas |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ ŽEMAS | `.github/workflows/lock.yml` | 10–11, nustatyta apimtis | Nenurodyta aiški minimali prieigos rakto apimtis; pataisyta | 10/10 konfigūracijos pastebėjimui |

Peržiūros metu prižiūrėtojas pasirinko „Pataisyti visas problemas“. Pirmiau nurodyti ribotos apimties pataisymai įgyvendinti; neišspręsti skaitytuvų pritaikomumo, R generavimo ir aplinkos kvalifikavimo klausimai aiškiai palikti atviri, o ne pateikti kaip ištaisyti pažeidžiamumai.

## 6. Atidaryti taisymo PR

Kiekviename pataisyme naudojama atskira šaka/tema ir išsaugomas visas saugyklos vertimo PR šablonas su N/A kontekstu. Viktorinos šaltinio tekstas anglų kalba, esantis `quiz-app/src/assets/translations/en.json` nėra sugeneruotas šakninis vertimas. Viktorinos šaltinio failai kitomis nei anglų kalbomis nebuvo redaguoti.

Toliau pateiktos būsenos yra dabartinės momentinės kopijos, o ne būsimos būsenos garantija. Visi įrodymai ir likę apribojimai pateikti kiekvieno PR apraše; ataskaitą reikia atnaujinti, o ne tyliai laikyti kiekvieną vėlesnį saugyklos pakeitimą šios peržiūros dalimi.

<!-- FIX_PR_TABLE -->

| PR | Tema | Dabartinė būsena | Patvirtinimas |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Atkurti keturias tinkamas tuščias pradines užrašines | SUJUNGTA | Keturi nbformat/nuorodos/nbconvert patikros testai |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Susieti 26 angliškas README viktorinų poras | SUJUNGTA | 52 galiojančių pavadinimų/ID; tikslus tik turinio leidžiamų pakeitimų sąrašas |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Pandas klasterizavimo/suderinamumas su seaborn | SUJUNGTA | Du išsamūs sprendimai ir grafikas/klasterio invariantai |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Pataisyti pasenusias viktorinų nuorodas angliškuose R šaltiniuose | SUJUNGTA | 14 failų / 22 pakeitimai; 11 galiojančių galinių taškų pavadinimų |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | „Flask“ prognozių įvestys ir vietinė sąranka | SUJUNGTA | 10 regresijos testų su tikraisiais modeliais |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Laiko eilučių pagalbinio įrankio/įkėlimo suderinamumas | SUJUNGTA | Penki pagalbiniai įrankiai, trys tiksliniai testai, trys išsamūs sprendimai |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Viktorinos Vue/vykdymo aplinkos/kompiliavimo suderinimas | SUJUNGTA | Švarus įdiegimas, auditas, testai/lint/kompiliavimas ir išsami DOM patikra |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Darbo eigos apimtys ir kilmės patvirtinimo išvestis | SUJUNGTA | Tikras Bash maišos skaičiavimo konvejeris ir YAML/versijų fiksavimo invariantai |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Angliškos pradinės viktorinos tikslumas | SUJUNGTA | Tik keturios eilutės; viktorinos vientisumas/lint/kompiliavimas |

Pagrindinių rezultatų patikros:

- Keturios nulinio baitų dydžio pradinės užrašinės pakeistos tinkamomis, tuščiomis 4 formato užrašinėmis. Visos keturios sėkmingai praėjo nbformat ir nbconvert patikros testus; į pratimus nebuvo nukopijuoti išsamūs sprendimai ar išoriniai duomenų rinkiniai.
- Visi 52 įvertinti angliškų README viktorinų galiniai taškai grąžino HTTP 200 **ir laukiamą viktorinos H1 antraštę**, o ne vien SPA atsarginį puslapį. Tolesniame R šaltinių pataisyme 14 failų buvo atlikti 22 pakeitimai ir patikrinti visi 11 skirtingų galinių taškų pavadinimų; nebuvo teigiama, kad R kodas buvo vykdytas.
- Abu klasterizavimo sprendimai įvykdyti sutvarkius skaitinę koreliaciją, šiuolaikinį seaborn ir langelių tipus. Patikrintos dešimt nemažėjančių alkūnės reikšmių ir priskyrimas visiems trims klasteriams.
- Visi penki laiko eilučių įkėlimo pagalbiniai įrankiai/išsaugojo tikslias valandines reikšmes ir tensorių invariantus, įskaitant kelis horizontus. Visi trys išsamūs sprendimai buvo sėkmingi; esami požymių pavadinimų/kovariacijos/įspėjimų filtravimo apribojimai užfiksuoti #1101.
- Galutinės gamybinės viktorinų DOM patikros metu sėkmingai patikrintos visos 52 angliškos viktorinos, 156 teisingo atsakymo paspaudimai, 52 neteisingo atsakymo grįžtamojo ryšio patikros, po vieną viktoriną kiekvienoje iš septynių lokalizacijų, maršrutų atkūrimas, tiesioginis prancūzų lokalizacijos inicijavimas, paveldėto rakto lokalizacijos atsarginis variantas ir nežinomo maršruto atvaizdavimas. Įdiegus poaplankyje taip pat buvo pateiktas prancūziškas turinys su teisingu maršrutizatoriaus/išteklių baziniu keliu.
- Vėlesnis keturių eilučių viktorinos tikslumo pataisymas sėkmingai praėjo vientisumo testus, lint ir kompiliavimą. Negalima klaidingai teigti, kad ankstesnė 52 viktorinų naršyklės patikra atlikta po šių vėliau pakeistų formuluočių.

## 7. Žmogaus prižiūrėtojo sprendimai ir tolesni veiksmai

Šios peržiūros metu nebuvo tyliai uždaromos užduotys, trinamos kitų bendraautorių šakos, keičiama autorystė/ar licencijavimas, taip pat nebuvo rankiniu būdu redaguojami sugeneruoti vertimai. Likę punktai yra tikri patvirtinimo ir/atsakomybės apribojimai, o ne teiginiai, kad trūkstama prielaida būtinai yra kodo defektas.

Kitą kvalifikavimą reikėtų atlikti pagal vieną bendrą pataisytą versiją, kai peržiūrėti pataisymai bus sujungti. Neskaičiuokite naujo visiškai sėkmingų rezultatų skaičiaus, sudėdami skirtingų šakų, aplinkų, duomenų rinkinių ir vykdymo politikų bandymus.

| Sprendimas / darbas | Reikalaujamas rezultatas |
|---|---|
| Klasifikavimo modeliavimas | Peržiūrėti #1069/#1070 kartu, iš naujo sugeneruoti nesubalansuotą šaltinio CSV, pakartoti Python ir R vykdymą ir įvertinti atidėtosios imties metrikas |
| ARIMA semantika | Peržiūrėti #1072 po #1101; išbandyti 1/ir 3 horizontus bei grafikus; alternatyvą su klaidingu papildomu tikslu uždaryti tik susitarus |
| Mokymosi pastiprinant migracija | Suderinti #1087/#1082, patikrinti atvaizdavimą staliniame kompiuteryje, aprašyti nedeterministinį mokymosi našumą; apsvarstyti #1088 atskirai |
| Vertimo pratimas | Pasirinkti palaikomą pasirenkamą paslaugą/priklausomybę po privačios priklausomybių peržiūros ir greičio ribojimo tvarkymo; suderinti #1071/#1062 |
| R įrankių grandinė | Parūpinti R 4.x, CRAN paketus ir R Jupyter branduolį; vykdyti devynias R užrašines ir atvaizduoti visus devynis Rmd šaltinius |
| Sugeneruotas R HTML | Generuoti iš naujo ir nuskaityti; pritaikomumo įrodymus laikyti privačiai |
| Viešbučių duomenų rinkiniai | Gauti duomenis laikantis jų sąlygų, sugeneruoti būtinus filtruotus failus, tada vykdyti visus viešbučių apžvalgos etapus |
| Trūkstami vidiniai/išteklių saitai | Peržiūrėti #1048, pritaikyti #1057 įterptą pataisą ir atrinkti likusius priede nurodytus išorinius išteklius |
| Vertinimo struktūra | Nuspręsti, ar vertinamas derinimas; suderinti 25 numeruotas pamokas ir papildomus įrašus su 26 vertinimų pristatymu; sąmoningai sinchronizuoti lokalizuotus viktorinos šaltinius |
| Leidimo/PDF įrankiai | SLSA šablono vieta įrašyti tikrus artefaktus arba pašalinti nenaudojamą šabloną; pakartoti šakninio PDF kompiliavimo/auditą prieš teigiant, kad jis palaikomas |
| Sujungimo politika | Palikti esamą draudimą arba aiškiai įjungti automatinį sujungimą pagal įprastą saugyklos politiką; niekada jos neapeiti |
| Turinio išsamumas | Užbaigti nepriklausomą diagramų/tekstų/ir/Python bei R prieinamumo peržiūrą; struktūrinių žymeklių skenavimas ir vykdymas nepatvirtina kiekvieno paaiškinimo |

### Siūlomas CI, neįgyvendintas ir nesujungtas

Pasiūlyti atskirą PR/savaitinei kvalifikavimo darbo eigai, vykdomai `pull_request` pagal savaitinį tvarkaraštį, su tik skaitymo numatytosiomis teisėmis, SHA fiksuotais veiksmais, apribotu lygiagretumu/ir skirtuoju vykdymo laiku bei įkeliamais nesėkmių įrodymais. Joje turėtų būti vykdomas švarus viktorinos įdiegimas/testai/lint/kompiliavimas ir sugeneruotų išteklių patikros, nuorodų patikros, užbaigti Python sprendimai naudojant nbconvert ir R užrašinės/bei Rmd failai sukonfigūruotoje R 4.x užduotyje.

Pradinių užduočių šablonų vietas klasifikuoti atskirai nuo užbaigtų sprendimų. Aiškiai nurodyti išorinių duomenų rinkinių reikalavimus ir naudoti leidžiamus talpykloje esančius fiktyvius duomenis arba specialias užduotis su duomenų prieiga; niekada nekurti sėkmės įspūdžio praleidžiant nepavykusias kodo ląsteles, visuotinai nutildant įspėjimus ar tyliai naudojant kitą duomenų rinkinį. Neleisti prieiti prie kredencialų ir ribotos prieigos duomenų rinkinių vykdant fork PR. Ši apibendrinanti darbo eiga tėra pasiūlymas; #1103 keičia dvi esamas darbo eigas, o ne šiuo pasiūlymu numatytą naują patikrą.

## Įrodymų ir priklausomybių priedas

Kompiuterio skaitomi įrodymai saugomi privačiuose sesijos artefaktuose: pradinis inventorius, visų 51 užrašinės rezultatų/laikai/žurnalai, išgauti nuorodų rezultatai, galutiniai naršyklės rezultatai, kandidatų PR vykdymai, darbo eigos maišų patikros, priklausomybių versijos/ir pasenę rezultatai bei paskelbtų peržiūrų ID. Neapdorotas saugumo įspėjimų JSON, privačios rekomendacijos ir atsisiųsti korpuso duomenys **nėra** įtraukti į šią ataskaitą.

Toliau pateiktuose sugeneruotuose skyriuose pateikiami tik nejautrūs vykdymo/priklausomybių/ir nuorodų įrodymai. Užblokuota ar nepavykusi patikra sąmoningai paliekama, o ne pakeičiama sėkmę imituojančia santrauka.

<!-- GENERATED_EVIDENCE -->

### A. Priklausomybių inventorius ir versijų sprendimai

Toliau nurodyti Python importai, jei taikoma, susieti su platinimo paketais. Standartinės bibliotekos ir vietiniai saugyklos moduliai atskirti; leksinis importų inventorius negali aptikti visų galimų dinamiškai įkeliamų priklausomybių. Įdiegtos versijos apibūdina izoliuotą peržiūros aplinką, o ne universalią užrakinimo rinkmeną saugykloje.

Kompiuterio skaitomas [priklausomybių inventorius](../../REVIEW_DEPENDENCIES.json) apima importų susiejimus pagal šaltinį/su R paketais, visus abiejų npm užrakinimo failų įrašus (be registrų kredencialų/URL adresus), tiesioginius manifestus, reikalavimų failus ir izoliuotą tikrinimo aplinką. Užrakinimo failų SHA-256 reikšmės susieja tą inventorių su patikrintais failais.

| Importuotas šakninis paketas | Platinimo paketas / įdiegta versija | Šaltinio failai |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python standartinė biblioteka | 1 |
| `collections` | Python standartinė biblioteka | 5 |
| `common` | vietinis saugyklos modulis | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python standartinė biblioteka | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python standartinė biblioteka | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python standartinė biblioteka | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python standartinė biblioteka | 2 |
| `random` | Python standartinė biblioteka | 8 |
| `rlboard` | vietinis saugyklos modulis | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python standartinė biblioteka | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python standartinė biblioteka | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python standartinė biblioteka | 4 |
| `zipfile` | Python standartinė biblioteka | 4 |

Vienintelis į aprėptį patekęs ir sekamas Python reikalavimų failas yra `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, visos versijos nenurodytos. Kitos pamokos remiasi instrukcijomis/ir importais, o ne bendru išsamiu užrakto failu.

**R tiesiogiai naudojamų paketų sąrašas:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versijų/ir pasenimo būsenos nebuvo tikrinamos, nes nebuvo R; šių meta-paketų įdiegtos priklausomybės atskirai neužfiksuotos.

| npm manifeste nurodyta | Tiesioginė priklausomybė | Nurodytas intervalas |
|---|---|---|
| `package.json` (kūrimo priklausomybės) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (priklausomybės) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (priklausomybės) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (priklausomybės) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (kūrimo priklausomybės) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (kūrimo priklausomybės) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (kūrimo priklausomybės) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (kūrimo priklausomybės) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (kūrimo priklausomybės) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (kūrimo priklausomybės) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (kūrimo priklausomybės) | `vue-eslint-parser` | `^10.0.0` |

Buvo sudarytos pagrindinio projekto ir viktorinų užrakto failų inventorizacijos. Pagrindiniame PDF manifeste nurodyta docsify-to-pdf 0.0.5 versija; registras taip pat nurodė, kad naujausia yra 0.0.5, tačiau tai neįrodo, kad jos pereinamųjų priklausomybių medis ar PDF vykdymas yra saugūs. Audito klaida lieka neišspręsta.

| npm pranešime „outdated“ nurodyta viktorinos priklausomybė | Dabartinė | Pageidaujama | Naujausia registre |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/kompiliatorius 3.6 RC ir Vue I18n 12 alfa versija nebuvo pritaikyti. Router 5 ir ESLint 10 yra kiti pagrindinės versijos atnaujinimo kandidatai; jie nebuvo nepastebimai atnaujinti ir nėra pateikiami kaip išbandyti atliekant Router 4 / ir ESLint 9 patikrą. Visi esami deklaruoti versijų intervalai buvo tenkinami. Vienintelis įdiegtas Python paketas, kurį sistema nurodė kaip pasenusį, buvo mpmath 1.3.0, palyginti su 1.4.1; įdiegtai SymPy versijai reikalinga `mpmath>=1.1.0,<1.4`, todėl aklas atnaujinimas pažeistų šį apribojimą.

**Nebenaudojamos/pašalintos sąsajos buvo atkurtos:** sklearn `multi_class`; pandas valandinės dažnių API `H` ir `as_matrix`; NumPy `np.float`; mišraus tipo API `corr`; seaborn `FacetGrid(size=...)` ir pozicinė API `lineplot`; TextBlob `translate`; senoji Gym reset/step/render sutarčių versija. Patikrintuose angliškuose laiko eilučių šaltiniuose nebuvo rasta `mean_squared_error(squared=...)` iškvietimų, todėl nebuvo kuriamas joks spėjamas pakaitalas.

**Naršyklės/CDN priklausomybės:** Vykdymo metu buvo naudojama Docsify 4.13.1 versija. Virtuvės HTML nurodo ONNX Runtime Web 1.9.0. Tikroji naršyklės programa įkėlė šį vykdymo aplinkos/modelį, atmetė tuščią pasirinkimą ir grąžino reikšmę japanese, sutampančią su vietine ONNX išvada. Šie greitieji patikrinimai neįrodo, kad išbandyti visi deriniai, tikslumas, CDN vientisumas ar būsimas palaikymas naršyklėse.

### B. Pradinis užrašinių vykdymo žurnalas

Tai pradiniai rezultatai, o ne po atskirų pataisymų atnaujinti bendri rodikliai. Trukmė matuota kiekvienam užrašinės procesui atskirai; jos nesumuojamos į bendrą vykdymo laiką.

| Užrašinė | Pradinis rezultatas | Sekundės |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | nepavyko | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | užblokuota – R neprieinamas | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | pavyko | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | pavyko | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | užblokuota – R neprieinamas | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | pavyko | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | pavyko | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | užblokuota – R neprieinamas | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | pavyko | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | pavyko | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | užblokuota – R neprieinamas | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | pavyko | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | nepavyko | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | pavyko | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | pavyko | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | užblokuota – R neprieinamas | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | pavyko | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | pavyko | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | užblokuota – R neprieinamas | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | nepavyko | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | pavyko | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | užblokuota – R neprieinamas | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | pavyko | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | pavyko | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | pavyko | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | pavyko | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | užblokuota – R neprieinamas | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | nepavyko | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | pavyko | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | užblokuota – R neprieinamas | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | nepavyko | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | nepavyko | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | nepavyko | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | nepavyko | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | nepavyko | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | nepavyko | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | nepavyko | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | nepavyko | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | nepavyko | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | nepavyko | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | pavyko | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | nepavyko | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | pavyko | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | nepavyko | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | nepavyko | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | nepavyko | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | nepavyko | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | nepavyko | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | nepavyko | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | nepavyko | 41.7 |
| `PyTorch_Fundamentals.ipynb` | pavyko | 18.6 |

Taip pat buvo sudaryta devynių Rmd šaltinių inventorizacija, tačiau jie nebuvo atvaizduoti. Neapdorotos klaidos, įspėjimai ir vykdytos kopijos lieka privačios. Kai kurios pradinės užrašinės įspėjimus paslepia, todėl įspėjimų surinkimas nėra išsamus. „Windows“/Jupyter įvykių ciklo pranešimai ir nepavojingi modelio įspėjimai nebuvo klaidingai priskirti sėkmingai pasenusios funkcijos šalinimo korekcijai.

### C. Išoriniai adresai, grąžinantys 404/Pradinio patikrinimo metu grąžino 410

HTTP būsena yra momentinė nuotrauka, o ne įrodymas, kad adresas visam laikui panaikintas. Adresai pateikiami kaip kodas, kad šiame įrodymų priede nebūtų pateikiamos žinomos neveikiančios vietos kaip rekomenduojamos mokymosi nuorodos. Vienuolika panaikintų R viktorinų adresų buvo pakeista 1099; likusius pradinius adresus dar reikia sutvarkyti ir #iš naujo patikrinti./pakartotinio patikrinimo.

| Būsena | Pradinis adresas |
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

Keturi trūkstami vidiniai saitai buvo du regresijos R bloknoto vaizdų keliai (`../images/slope.png`, `../images/calculation.png`) ir trūkstamas `https://` janitor URL adresas R bloknote ir Rmd. #1048 apima šiuos ir susijusius ankstesnės pamokos kelius; jis nebuvo laikomas jau sujungtu.

### D. Atkuriamos komandų grupės ir apribojimai

Išsaugoti sesijų scenarijai fiksuoja tikslius argumentus ir paruošimą naudojant ištrinamas kopijas. Toliau pateikiamos komandų grupės, o ne teiginys, kad kiekvienas pasirenkamas iškvietimas buvo sėkmingas.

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

Aukščiau pateiktos viktorinos komandos naujame grafike buvo sėkmingos; gamybinio turto testas buvo sėkmingas du kartus. Dokumentuotas `/ml-test/` pagrindinio kelio komponavimas ir naršyklės maršrutas taip pat veikė. Senasis užfiksuotas PR-1089 tarpinio serverio testų įrankis nėra bendrosios paskirties Vite testas ir nebuvo pateiktas kaip sėkmingai veikiantis naujoje programoje.

Kandidatų klasifikacija/pastiprinimo mokymosi vykdymai buvo atlikti naudojant ištrinamas kopijas. Diegimo komandos nebuvo vykdomos, kad nebūtų keičiama bendra validavimo aplinka; mišriose diegimo/importavimo langeliuose importai palikti. Mokymo ciklai nebuvo sutrumpinti. Pradinė Gym klaida dėl praleisto importo ir Q-learning skirto trumpo laiko limito viršijimas buvo taisytini testų aplinkos/laiko limito nustatymo klausimai; galutiniai viso vykdymo rezultatai užfiksuoti atskirai, o ne ištrinti.

Vėliau sprendimas apie nuotaikų analizę sėkmingai įvykdė visus šešis langelius, paruošus vietinę viešo naudojimo Project Gutenberg 1342 knygą ir įdiegus NLTK `punkt_tab` išteklių. Šis vietinis bandomasis duomenų rinkinys nebuvo įtrauktas į saugyklą ir skiriasi nuo sėkmingos išorinės vertimo paslaugos užklausos, kuriai buvo pritaikytas užklausų dažnio ribojimas.

Pagrindiniame kataloge vykdytas npm audit nepavyko; R atvaizdavimas/branduolio vykdymai, konteinerio komponavimas, visi viešbučių apžvalgų sprendimai ir vienas bendras pataisytas viso turinio pakartotinis vykdymas vis dar neužbaigti. Dėl šių spragų negalima teigti, kad viskas sėkminga arba kad ištaisytos visos saugumo problemos.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->