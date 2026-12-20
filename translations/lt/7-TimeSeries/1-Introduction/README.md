# Įvadas į laiko eilučių prognozavimą

![Laiko eilutės santrauka eskizų pavidalu](../../../../translated_images/lt/ml-timeseries.fb98d25f1013fc0c.webp)

> Eskizą sukūrė [Tomomi Imura](https://www.twitter.com/girlie_mac)

Šioje ir kitoje pamokoje šiek tiek sužinosite apie laiko eilučių prognozavimą – įdomią ir vertingą mašininio mokymosi mokslininko įgūdžių dalį, kuri mažiau žinoma nei kitos temos. Laiko eilučių prognozavimas yra tarsi „krištolinis rutulys“: remiantis ankstesniais kintamojo, pavyzdžiui, kainos, rodikliais galima nuspėti jo būsimą galimą vertę.

[![Įvadas į laiko eilučių prognozavimą](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir peržiūrėkite vaizdo įrašą apie laiko eilučių prognozavimą

## [Testas prieš pamoką](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Tai naudinga ir įdomi sritis, turinti realią vertę verslui, nes ją galima tiesiogiai taikyti sprendžiant kainodaros, atsargų ir tiekimo grandinės problemas. Nors giluminio mokymosi metodai jau pradėti taikyti siekiant gauti daugiau įžvalgų ir geriau prognozuoti būsimus rodiklius, laiko eilučių prognozavimas tebėra sritis, kurioje daugiausia remiamasi klasikiniais mašininio mokymosi metodais.

> Naudingą Penn State laiko eilučių mokymo programą rasite [čia](https://online.stat.psu.edu/stat510/Lesson01)

## Įvadas

Tarkime, prižiūrite išmaniųjų parkavimo matuoklių tinklą, kuris pateikia duomenis apie tai, kaip dažnai ir kiek laiko jie naudojami.

> O kas, jei pagal ankstesnius matuoklio rodiklius galėtumėte numatyti jo būsimą vertę, atsižvelgdami į pasiūlos ir paklausos dėsnius?

Tikslus numatymas, kada imtis veiksmų, kad pasiektumėte savo tikslą, yra iššūkis, kurį galima spręsti pasitelkus laiko eilučių prognozavimą. Žmonės nebūtų patenkinti, jei už stovėjimą tektų mokėti daugiau būtent tuo metu, kai jie ieško vietos automobiliui, tačiau tai būtų patikimas būdas gauti pajamų gatvėms valyti!

Panagrinėkime kai kuriuos laiko eilučių algoritmų tipus ir pradėkime kurti užrašinę, kurioje išvalysime ir paruošime duomenis. Analizuojami duomenys paimti iš GEFCom2014 prognozavimo konkurso. Juos sudaro 2012–2014 m. trejų metų valandiniai elektros apkrovos ir temperatūros rodikliai. Remdamiesi istoriniais elektros apkrovos ir temperatūros duomenų dėsningumais, galite prognozuoti būsimas elektros apkrovos reikšmes.

Šioje pamokoje braižysite istorinę apkrovą, o ne rengsite prognozę. Jei norėtumėte vienai valandai į priekį prognozuoti paprastu būdu, šios valandos apkrovą galėtumėte laikyti kitos valandos prognoze. Taip gaunamas **bazinis modelis**: – paprasta prognozė, su kuria galima palyginti modelį.

## Keletas apibrėžčių

Susidūrus su terminu „laiko eilutė“, svarbu suprasti, kokiame kontekste jis vartojamas.

🎓 **Laiko eilutė**

Matematikoje „laiko eilutė – tai duomenų taškų seka, išdėstyta (arba išvardyta, arba pavaizduota grafike) laiko tvarka. Dažniausiai tai seka, sudaryta iš duomenų taškų, užfiksuotų vienodais laiko intervalais.“ Laiko eilutės pavyzdys – dienos pabaigos [Dow Jones Industrial Average indeksas](https://wikipedia.org/wiki/Time_series). Laiko eilučių grafikai ir statistinis modeliavimas dažnai naudojami signalų apdorojimo, orų prognozavimo, žemės drebėjimų numatymo ir kitose srityse, kuriose vyksta įvykiai ir duomenų taškus galima išdėstyti laiko atžvilgiu.

🎓 **Laiko eilučių analizė**

Laiko eilučių analizė – tai anksčiau minėtų laiko eilučių duomenų analizė. Laiko eilučių duomenys gali būti įvairių formų, įskaitant „pertrauktąsias laiko eilutes“, kurios padeda aptikti laiko eilutės raidos dėsningumus prieš pertraukiantį įvykį ir po jo. Laiko eilutės analizės metodas priklauso nuo duomenų pobūdžio. Patys laiko eilučių duomenys gali būti skaičių arba simbolių sekos.

Atliekant analizę taikomi įvairūs metodai: dažnių srities ir laiko srities, tiesiniai ir netiesiniai bei kiti. [Sužinokite daugiau](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) apie įvairius šio tipo duomenų analizės būdus.

🎓 **Laiko eilučių prognozavimas**

Laiko eilučių prognozavimas – tai modelio naudojimas būsimoms reikšmėms numatyti pagal anksčiau surinktų duomenų dėsningumus. Nors laiko eilučių duomenims tirti galima naudoti regresijos modelius, kai laiko indeksai grafike yra x kintamieji, tokius duomenis geriausia analizuoti specialiais modeliais.

Laiko eilučių duomenys yra surikiuotų stebėjimų sąrašas – tai skiriasi nuo duomenų, kuriuos galima analizuoti taikant tiesinę regresiją. Dažniausiai naudojamas ARIMA – akronimas, reiškiantis „autoregresinis integruotas slankiojo vidurkio modelis“.

[ARIMA modeliai](https://online.stat.psu.edu/stat510/Lesson01) „susieja dabartinę sekos reikšmę su ankstesnėmis reikšmėmis ir ankstesnių prognozių paklaidomis“. Jie geriausiai tinka laiko srities duomenims, kuriuose duomenys surikiuoti pagal laiką, analizuoti.

> Yra kelių tipų ARIMA modelių; apie juos galite sužinoti [čia](https://people.duke.edu/~rnau/411arim.htm) o kitą pamoką juos aptarsite.

Kitoje pamokoje sukursite ARIMA modelį, naudodami [vienmatę laiko eilutę](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), kurioje viena reikšmė laikui bėgant kinta. Tokio tipo duomenų pavyzdys – [šis duomenų rinkinys](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) , kuriame užfiksuota mėnesinė CO2 koncentracija Mauna Loa observatorijoje:

|  CO2   | YearMonth | Year  | Month |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Nustatykite, kuris šio duomenų rinkinio kintamasis kinta laikui bėgant

## Laiko eilučių duomenų ypatybės, į kurias verta atsižvelgti

Nagrinėdami laiko eilučių duomenis galite pastebėti, kad jie pasižymi [tam tikromis ypatybėmis](https://online.stat.psu.edu/stat510/Lesson01) į kurias reikia atsižvelgti ir kurias reikia pašalinti, kad geriau suprastumėte duomenų dėsningumus. Jei laikysite laiko eilučių duomenis signalu, kurį norite analizuoti, šias ypatybes galima laikyti triukšmu. Dažnai šį triukšmą reikia sumažinti, taikant statistinius metodus kai kurių ypatybių poveikiui kompensuoti.

Štai keletas sąvokų, kurias verta žinoti norint dirbti su laiko eilutėmis:

🎓 **Tendencijos**

Tendencijos – tai išmatuojamas reikšmių didėjimas arba mažėjimas laikui bėgant. [Skaitykite daugiau](https://machinelearningmastery.com/time-series-trends-in-python). Laiko eilučių kontekste tai reiškia, kaip nustatyti tendencijas ir, jei reikia, jas pašalinti.

🎓 **[Sezoniškumas](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sezoniškumas – tai periodiniai svyravimai, pavyzdžiui, švenčių laikotarpiu išaugę pardavimai. [Peržiūrėkite](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) kaip skirtingų tipų grafikai vaizduoja duomenų sezoniškumą.

🎓 **Išskirtys**

Išskirtys yra toli nuo įprastų duomenų sklaidos ribų.

🎓 **Ilgalaikis ciklas**

Nepriklausomai nuo sezoniškumo, duomenyse gali atsispindėti ilgalaikis ciklas, pavyzdžiui, ilgiau nei metus trunkantis ekonomikos nuosmukis.

🎓 **Pastovi dispersija**

Kai kuriuose duomenyse laikui bėgant matomi pastovūs svyravimai, pavyzdžiui, dienos ir nakties energijos suvartojimo svyravimai.

🎓 **Staigūs pokyčiai**

Duomenyse gali būti staigių pokyčių, kuriuos reikia toliau analizuoti. Pavyzdžiui, dėl COVID pandemijos staiga užsidarius įmonėms, duomenys pasikeitė.

✅ Štai [laiko eilutės diagramos pavyzdys](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) kuriame pavaizduota per kelerius metus kasdien žaidime išleista valiuta. Ar šiuose duomenyse galite nustatyti kurią nors iš pirmiau išvardytų ypatybių?

![Žaidime išleista valiuta](../../../../translated_images/lt/currency.e7429812bfc8c608.webp)

## Praktinė užduotis – pradžia: elektros energijos suvartojimo duomenys

Panagrinėkime ankstesnio elektros energijos suvartojimo dėsningumus, kurie galėtų padėti prognozuoti būsimą suvartojimą.

> Šiame pavyzdyje naudojami duomenys paimti iš GEFCom2014 prognozavimo konkurso. Juos sudaro 2012–2014 m. trejų metų valandiniai elektros apkrovos ir temperatūros rodikliai.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli ir Rob J. Hyndman, „Tikimybinis energijos prognozavimas: pasaulinis energijos prognozavimo konkursas 2014 ir vėliau“, International Journal of Forecasting, t. 32, Nr. 3, p. 896–913, 2016 m. liepa–rugsėjis.

1. Šios pamokos `working` aplanke atverkite _notebook.ipynb_ failą. Pradėkite įtraukdami bibliotekas, kurios padės įkelti ir vizualizuoti duomenis

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Atkreipkite dėmesį: naudojate failus iš pateikto `common` aplanko, kuriame paruošiama jūsų aplinka ir atsisiunčiami duomenys.

2. Tada išnagrinėkite duomenis kaip duomenų rėmelį, iškviesdami `load_data()` ir `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Matote, kad yra du stulpeliai, kuriuose pateikiama data ir apkrova:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Dabar nubraižykite duomenis, iškviesdami `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![energijos grafikas](../../../../translated_images/lt/energy-plot.5fdac3f397a910bc.webp)

4. Dabar nubraižykite pirmąją 2014 m. liepos savaitę, kaip įvestį pateikdami ją `energy` naudojant `[from date]: [to date]` šabloną:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![liepa](../../../../translated_images/lt/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Kitoje pamokoje sukursite ARIMA modelį ir parengsite prognozes.

---

## 🚀 Iššūkis

Sudarykite visų pramonės šakų ir tyrimų sričių, kurioms galėtų būti naudingas laiko eilučių prognozavimas, sąrašą. Ar galite sugalvoti, kaip šiuos metodus pritaikyti mene? Ekonometrijoje? Ekologijoje? Mažmeninėje prekyboje? Pramonėje? Finansų srityje? Kur dar?

## [Testas po pamokos](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Apžvalga ir savarankiškas mokymasis

Nors jų čia nenagrinėsime, neuroniniai tinklai kartais naudojami klasikiniams laiko eilučių prognozavimo metodams tobulinti. Daugiau apie juos skaitykite [šiame straipsnyje](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Užduotis

[Pavaizduokite daugiau laiko eilučių](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->