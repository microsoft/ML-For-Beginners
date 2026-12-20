# Mašininio mokymosi metodai

Mašininio mokymosi modelių kūrimo, naudojimo ir priežiūros procesas bei jų naudojami duomenys labai skiriasi nuo daugelio kitų kūrimo procesų. Šioje pamokoje išsklaidysime su šiuo procesu susijusias paslaptis ir apžvelgsime pagrindinius metodus, kuriuos turite žinoti. Jūs:

- Bendrai suprasite mašininio mokymosi procesų pagrindus.
- Susipažinsite su pagrindinėmis sąvokomis, pavyzdžiui, „modeliai“, „prognozės“ ir „mokymo duomenys“.

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Mašininio mokymosi pagrindai – mašininio mokymosi metodai](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Spustelėkite aukščiau esantį vaizdą ir peržiūrėkite trumpą vaizdo įrašą, kuriame aptariama ši pamoka.

## Įvadas

Bendrai tariant, mašininio mokymosi (ML) procesą sudaro keli etapai:

1. **Nuspręskite, į kokį klausimą atsakyti**. Dauguma ML procesų prasideda nuo klausimo, į kurį negalima atsakyti paprasta sąlygine programa ar taisyklėmis pagrįstu mechanizmu. Dažnai tokie klausimai susiję su prognozėmis, paremtomis duomenų rinkiniu.
2. **Surinkite ir paruoškite duomenis**. Kad galėtumėte atsakyti į savo klausimą, jums reikia duomenų. Duomenų kokybė ir kartais jų kiekis lems, kaip gerai galėsite atsakyti į pradinį klausimą. Duomenų vizualizavimas yra svarbi šio etapo dalis. Šiame etape duomenys taip pat padalijami į mokymo ir testavimo rinkinius, skirtus modeliui kurti.
3. **Pasirinkite mokymo metodą**. Atsižvelgdami į klausimą ir duomenų pobūdį, turite pasirinkti, kaip mokyti modelį, kad jis kuo geriau atspindėtų jūsų duomenis ir pagal juos pateiktų tikslias prognozes. Šiai ML proceso daliai reikia specialių žinių ir dažnai nemažai eksperimentuoti.
4. **Išmokykite modelį**. Naudodami mokymo duomenis, įvairiais algoritmais mokysite modelį atpažinti duomenų šablonus. Modelis gali naudoti vidinius svorius, kuriuos galima koreguoti, kad vienos duomenų dalys būtų svarbesnės už kitas ir taip būtų sukurtas geresnis modelis.
5. **Įvertinkite modelį**. Naudokite dar nematytus duomenis (jūsų testavimo duomenis) iš surinkto rinkinio ir patikrinkite, kaip veikia modelis.
6. **Parametrų derinimas**. Atsižvelgdami į modelio našumą, galite pakartoti procesą su kitais parametrais arba kintamaisiais, kurie valdo modeliui mokyti naudojamų algoritmų veikimą.
7. **Prognozuokite**. Išbandykite modelio tikslumą naudodami naujas įvestis.

## Kokį klausimą užduoti

Kompiuteriai ypač gerai aptinka paslėptus duomenų šablonus. Tai labai naudinga tyrėjams, kurie nagrinėja konkrečią sritį ir turi klausimų, į kuriuos negalima lengvai atsakyti sukūrus sąlygomis pagrįstą taisyklių mechanizmą. Pavyzdžiui, spręsdamas aktuarinį uždavinį duomenų mokslininkas galėtų sukurti rankiniu būdu nustatytas taisykles, susijusias su rūkančiųjų ir nerūkančiųjų mirtingumu.

Tačiau įtraukus daug kitų kintamųjų, ML modelis gali veiksmingiau prognozuoti būsimą mirtingumą, remdamasis ankstesne sveikatos istorija. Linksmesnis pavyzdys galėtų būti balandžio mėnesio orų prognozės konkrečioje vietovėje, parengtos pagal duomenis apie platumą, ilgumą, klimato kaitą, atstumą iki vandenyno, reaktyvinių srautų šablonus ir dar daugiau.

✅ Šioje [skaidrėje](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) apie orų modelius pateikiama istorinė ML taikymo orų analizei perspektyva.  

## Parengiamieji darbai

Prieš pradėdami kurti modelį turite atlikti keletą užduočių. Norėdami patikrinti savo klausimą ir suformuluoti hipotezę, pagrįstą modelio prognozėmis, turite nustatyti ir sukonfigūruoti kelis elementus.

### Duomenys

Kad galėtumėte pakankamai užtikrintai atsakyti į savo klausimą, jums reikia pakankamai tinkamo tipo duomenų. Šiame etape turite atlikti du dalykus:

- **Surinkite duomenis**. Turėdami omenyje ankstesnę pamoką apie sąžiningumą analizuojant duomenis, rinkite duomenis atidžiai. Atkreipkite dėmesį į jų šaltinius ir galimą šališkumą, taip pat dokumentuokite jų kilmę.
- **Paruoškite duomenis**. Ruošiant duomenis reikia atlikti kelis veiksmus. Jei duomenys gaunami iš įvairių šaltinių, gali tekti juos sujungti ir normalizuoti. Duomenų kokybę ir kiekį galite pagerinti įvairiais būdais, pavyzdžiui, eilutes paversdami skaičiais (kaip darome [Klasterizavimo](../../5-Clustering/1-Visualize/README.md))pamokoje. Taip pat galite generuoti naujus duomenis pagal pradinius duomenis, (kaip darome [Klasifikavimo](../../4-Classification/1-Introduction/README.md))pamokoje. Galite išvalyti ir redaguoti duomenis, (kaip darysime prieš [žiniatinklio programos](../../3-Web-App/README.md) pamoką). Galiausiai, atsižvelgiant į taikomus mokymo metodus, gali tekti duomenis atsitiktinai išdėstyti ir permaišyti.

✅ Surinkę ir apdoroję duomenis, skirkite akimirką ir įvertinkite, ar jų struktūra leis atsakyti į numatytą klausimą. Gali būti, kad šie duomenys netiks jūsų užduočiai, kaip pastebėsime [Klasterizavimo](../../5-Clustering/1-Visualize/README.md) pamokose!

### Požymiai ir tikslinis kintamasis

A [požymis](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) yra išmatuojama jūsų duomenų savybė. Daugelyje duomenų rinkinių ji nurodoma stulpelio antrašte, pavyzdžiui, „data“, „dydis“ arba „spalva“. Požymio kintamasis, paprastai žymimas `X` kodu, yra įvesties kintamasis, naudojamas modeliui mokyti.

Tikslinis kintamasis yra tai, ką bandote prognozuoti. Tikslinis kintamasis, paprastai žymimas `y` kodu, yra atsakymas į klausimą, kurį norite užduoti apie savo duomenis: kokios **spalvos** moliūgai bus pigiausi gruodį? Kuriuose San Fransisko rajonuose nekilnojamojo turto **kainos**? kartais tikslinis kintamasis dar vadinamas žymos atributu.

### Požymio kintamojo pasirinkimas

🎓 **Požymių atranka ir požymių išskyrimas** Kaip žinoti, kurį kintamąjį pasirinkti kuriant modelį? Tikriausiai atliksite požymių atranką arba požymių išskyrimą, kad parinktumėte tinkamus kintamuosius ir sukurtumėte kuo našesnį modelį. Tačiau tai nėra tas pats: „Požymių išskyrimas sukuria naujus požymius iš pradinių požymių funkcijų, o požymių atranka grąžina požymių poaibį.“ ([šaltinis](https://wikipedia.org/wiki/Feature_selection))

### Vizualizuokite duomenis

Svarbi duomenų mokslininko priemonių rinkinio dalis – galimybė vizualizuoti duomenis naudojant tokias puikias bibliotekas kaip Seaborn ar MatPlotLib. Vizualiai pateikę duomenis galite atskleisti paslėptas koreliacijas, kuriomis galėsite pasinaudoti. Vizualizacijos taip pat gali padėti aptikti šališkumą ar nesubalansuotus duomenis (kaip pastebime [Klasifikavimo](../../4-Classification/2-Classifiers-1/README.md)).

### pamokoje

Prieš mokydami modelį, turite padalyti duomenų rinkinį į dvi ar daugiau nevienodo dydžio dalių, kurios vis tiek tinkamai atspindėtų duomenis.

- **Mokymo**. Ši duomenų rinkinio dalis naudojama modeliui pritaikyti ir mokyti. Ji sudaro didžiąją pradinio duomenų rinkinio dalį.
- **Testavimo**. Testavimo duomenų rinkinys yra nepriklausoma duomenų grupė, dažnai surinkta iš pradinių duomenų, kurią naudojate sukurto modelio našumui patikrinti.
- **Validavimo**. Validavimo rinkinys – tai mažesnė nepriklausoma pavyzdžių grupė, kurią naudojate modelio hiperparametrams arba architektūrai derinti ir modeliui tobulinti. Atsižvelgiant į duomenų rinkinio dydį ir užduodamą klausimą, šio trečiojo rinkinio gali neprireikti (kaip pažymime [Laiko eilučių prognozavimo](../../7-TimeSeries/1-Introduction/README.md)).

## pamokoje

Naudodami mokymo duomenis, įvairiais algoritmais siekiate sukurti modelį, arba statistinį duomenų vaizdavimą, ir jį **išmokyti** . Mokant modelį, jis supažindinamas su duomenimis ir gali daryti prielaidas apie pastebėtus šablonus, juos patikrinti ir priimti arba atmesti.

### Pasirinkite mokymo metodą

Atsižvelgdami į klausimą ir duomenų pobūdį, pasirinksite modelio mokymo metodą. Peržvelgę [Scikit-learn dokumentaciją](https://scikit-learn.org/stable/user_guide.html) – kurią naudojame šiame kurse – galėsite susipažinti su daugybe modelio mokymo būdų. Priklausomai nuo patirties, gali tekti išbandyti kelis skirtingus metodus, kad sukurtumėte geriausią modelį. Tikėtina, kad duomenų mokslininkai vertins modelio našumą pateikdami jam nematytus duomenis, tikrindami tikslumą, šališkumą ir kitas kokybę bloginančias problemas bei pasirinkdami tinkamiausią mokymo metodą konkrečiai užduočiai.

### Išmokykite modelį

Turėdami mokymo duomenis, galite juos „pritaikyti“, kad sukurtumėte modelį. Pastebėsite, kad daugelyje ML bibliotekų rasite kodą „model.fit“ – būtent tada kaip reikšmių masyvą pateikiate savo požymio kintamąjį, (paprastai „X“,) ir tikslinį kintamąjį, (paprastai „y“.).

### Įvertinkite modelį

Baigę mokymo procesą (dideliam modeliui išmokyti gali prireikti daugybės iteracijų arba „epochų“), galėsite įvertinti modelio kokybę, testavimo duomenimis išmatuodami jo našumą. Tai pradinių duomenų poaibis, kurio modelis anksčiau neanalizavo. Galite išvesti modelio kokybės metrikų lentelę.

🎓 **Modelio pritaikymas**

Mašininio mokymosi kontekste modelio pritaikymas reiškia, kaip tiksliai modelio pagrindinė funkcija analizuoja duomenis, su kuriais anksčiau nebuvo susidūrusi.

🎓 **Nepakankamas pritaikymas** ir **perteklinis pritaikymas** yra dažnos problemos, bloginančios modelio kokybę: modelis pritaikomas arba nepakankamai, arba pernelyg gerai. Dėl to modelio prognozės pernelyg tiksliai arba nepakankamai tiksliai atitinka mokymo duomenis. Perteklinio pritaikymo modelis pernelyg gerai prognozuoja mokymo duomenis, nes per daug išmoksta jų detalių ir triukšmo. Nepakankamai pritaikytas modelis nėra tikslus, nes negali tiksliai analizuoti nei mokymo duomenų, nei dar „nematytų“ duomenų.

![perteklinio pritaikymo modelis](../../../../translated_images/lt/overfitting.1c132d92bfd93cb6.webp)
> Infografiką sukūrė [Jen Looper](https://twitter.com/jenlooper)

## Parametrų derinimas

Baigę pradinį mokymą, stebėkite modelio kokybę ir apsvarstykite galimybę ją pagerinti pakoreguodami jo „hiperparametrus“. Daugiau apie šį procesą skaitykite [dokumentacijoje](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Prognozavimas

Šiuo metu galite naudoti visiškai naujus duomenis ir patikrinti modelio tikslumą. „Taikomojoje“ ML aplinkoje, kurioje kuriate žiniatinklio išteklius, kad modelis būtų naudojamas gamybinėje aplinkoje, šis procesas gali apimti naudotojo įvesties surinkimą (pavyzdžiui, mygtuko paspaudimą) kintamajam nustatyti ir perduoti jį modeliui išvadoms gauti arba įvertinti.

Šiose pamokose sužinosite, kaip atlikti šiuos veiksmus: paruošti duomenis, sukurti modelį, jį išbandyti ir įvertinti bei prognozuoti – ir dar daugiau duomenų mokslininko veiklų – žengdami keliu į „visapusio“ ML inžinieriaus karjerą.

---

## 🚀Iššūkis

Nubraižykite mašininio mokymosi specialisto veiksmų seką atspindinčią schemą. Kurioje proceso vietoje esate dabar? Kur, jūsų manymu, kils sunkumų? Kas jums atrodo lengva?

## [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Apžvalga ir savarankiškas mokymasis

Internete paieškokite duomenų mokslininkų interviu, kuriuose jie pasakoja apie savo kasdienį darbą. Štai [vienas](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Užduotis

[Pakalbinkite duomenų mokslininką](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->