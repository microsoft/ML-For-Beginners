# Pradėkite kurti regresijos modelius su Python ir Scikit-learn

![Regresijos santrauka sketchnote stiliumi](../../../../translated_images/lt/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote autorė: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Testas prieš pamoką](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Ši pamoka prieinama ir R kalba!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Įvadas

Per šias keturias pamokas sužinosite, kaip kurti regresijos modelius. Netrukus aptarsime, kam jie naudojami. Tačiau prieš pradėdami įsitikinkite, kad turite tinkamus įrankius!

Šioje pamokoje išmoksite:

- Sukonfigūruoti kompiuterį vietinėms mašininio mokymosi užduotims.
- Dirbti su Jupyter užrašinėmis.
- Naudoti Scikit-learn, įskaitant jo įdiegimą.
- Praktiškai išbandyti tiesinę regresiją.

## Diegimas ir konfigūravimas

[![Mašininis mokymasis pradedantiesiems – paruoškite įrankius mašininio mokymosi modeliams kurti](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Spustelėkite aukščiau esantį vaizdą ir pažiūrėkite trumpą vaizdo įrašą, kuriame parodoma, kaip sukonfigūruoti kompiuterį mašininiam mokymuisi.

1. **Įdiekite Python**. Įsitikinkite, kad [Python](https://www.python.org/downloads/) įdiegtas jūsų kompiuteryje. Python naudosite daugeliui duomenų mokslo ir mašininio mokymosi užduočių. Daugumoje kompiuterių Python jau būna įdiegtas. Jei norite nuoseklių diegimo nurodymų, vadovaukitės [Python vadovu, skirtu Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Tačiau kai kuriais atvejais reikia vienos Python versijos, o kitais – kitos. Todėl naudinga dirbti [virtualiojoje aplinkoje](https://docs.python.org/3/library/venv.html).

2. **Įdiekite Visual Studio Code**. Įsitikinkite, kad jūsų kompiuteryje įdiegtas Visual Studio Code. Vadovaukitės šiomis instrukcijomis, kad [įdiegtumėte Visual Studio Code](https://code.visualstudio.com/) pagrindiniam diegimui. Šiame kurse Python naudosite Visual Studio Code, todėl galbūt norėsite išmokti [naudoti Python Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Geriau susipažinkite su Python atlikdami šio rinkinio [mokymosi modulius](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Python sąranka su Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Spustelėkite aukščiau esantį vaizdą ir pažiūrėkite vaizdo įrašą apie Python naudojimą VS Code.

3. **Įdiekite Scikit-learn**, vadovaudamiesi [šiomis instrukcijomis](https://scikit-learn.org/stable/install.html). Kadangi turite naudoti Python 3, rekomenduojama sukurti virtualiąją aplinką. Atkreipkite dėmesį: jei šią biblioteką diegiate „M1 Mac“ kompiuteryje, anksčiau pateiktame puslapyje rasite specialias instrukcijas.

1. **Įdiekite Jupyter Notebook**. Jums reikės [įdiegti Jupyter paketą](https://pypi.org/project/jupyter/).

## Jūsų mašininio mokymosi kūrimo aplinka

Naudosite **užrašines** Python kodui kurti ir mašininio mokymosi modeliams sudaryti. Šio tipo failai yra įprastas duomenų mokslininkų įrankis, juos galima atpažinti pagal galūnę arba plėtinį `.ipynb`.

Užrašinės yra interaktyvi aplinka, kurioje kūrėjas gali ne tik rašyti kodą, bet ir pridėti pastabų bei dokumentuoti kodą. Tai labai naudinga eksperimentiniams ar moksliniams projektams.

[![Mašininis mokymasis pradedantiesiems – nustatykite Jupyter užrašines ir pradėkite kurti regresijos modelius](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Spustelėkite aukščiau esantį vaizdą ir pažiūrėkite trumpą vaizdo įrašą, kuriame atliekama ši užduotis.

### Praktinė užduotis – dirbkite su užrašine

Šiame aplanke rasite failą _notebook.ipynb_.

1. Atidarykite _notebook.ipynb_ programoje Visual Studio Code.

   Bus paleistas Jupyter serveris su Python 3+. Užrašinėje rasite sričių, kurias galima redaguoti `run`, ir kodo fragmentų. Kodo bloką galite paleisti pasirinkę piktogramą, panašią į paleidimo mygtuką.

1. Pasirinkite `md` piktogramą, pridėkite šiek tiek Markdown teksto ir įrašykite šį tekstą **# Sveiki atvykę į savo užrašinę**.

   Toliau pridėkite Python kodo.

1. Įveskite **print('hello notebook')** kodo bloke.
1. Pasirinkite rodyklę, kad paleistumėte kodą.

   Turėtumėte matyti išspausdintą sakinį:

    ```output
    hello notebook
    ```

![VS Code su atidaryta užrašine](../../../../translated_images/lt/notebook.4a3ee31f396b8832.webp)

Kodo fragmentus galite kaitalioti su komentarais, kad užrašinė būtų savaime dokumentuota.

✅ Trumpai pagalvokite, kuo skiriasi saityno kūrėjo ir duomenų mokslininko darbo aplinkos.

## Pradėkite dirbti su Scikit-learn

Dabar, kai Python jau nustatytas jūsų vietinėje aplinkoje ir jau išmokote dirbti su Jupyter užrašinėmis, susipažinkime ir su Scikit-learn (tarkite `sci` kaip `science`). Scikit-learn teikia [išsamią API](https://scikit-learn.org/stable/modules/classes.html#api-ref) mašininio mokymosi užduotims atlikti.

Kaip teigiama jų [svetainėje](https://scikit-learn.org/stable/getting_started.html), „Scikit-learn yra atvirojo kodo mašininio mokymosi biblioteka, palaikanti mokymąsi su mokytoju ir be mokytojo. Joje taip pat yra įvairių modelių pritaikymo, duomenų paruošimo, modelių pasirinkimo ir vertinimo įrankių bei daug kitų priemonių.“

Šiame kurse naudosite Scikit-learn ir kitus įrankius mašininio mokymosi modeliams kurti ir vadinamosioms „tradicinio mašininio mokymosi“ užduotims atlikti. Sąmoningai neįtraukėme neuroninių tinklų ir giluminio mokymosi, nes jie geriau aptariami būsimoje mūsų mokymo programoje „AI for Beginners“.

Su Scikit-learn lengva kurti modelius ir įvertinti, ar juos galima naudoti. Ši biblioteka daugiausia skirta skaitiniams duomenims ir turi kelis paruoštus duomenų rinkinius, kuriuos galima naudoti mokantis. Joje taip pat yra iš anksto sukurtų modelių, kuriuos gali išbandyti mokiniai. Išnagrinėkime, kaip įkelti paruoštus duomenis ir naudojant integruotą įvertinimo priemonę sukurti pirmąjį Scikit-learn mašininio mokymosi modelį iš paprastų duomenų.

## Praktinė užduotis – pirmoji Scikit-learn užrašinė

> Šį vadovą įkvėpė [tiesinės regresijos pavyzdys](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) Scikit-learn svetainėje.


[![Mašininis mokymasis pradedantiesiems – pirmasis tiesinės regresijos projektas su Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Spustelėkite aukščiau esantį vaizdą ir pažiūrėkite trumpą vaizdo įrašą, kuriame atliekama ši užduotis.

Su šia pamoka susietame faile _notebook.ipynb_ išvalykite visus langelius paspausdami šiukšliadėžės piktogramą.

Šioje dalyje dirbsite su nedideliu diabeto duomenų rinkiniu, įtrauktu į Scikit-learn mokymosi tikslais. Įsivaizduokite, kad norite išbandyti diabeto gydymą. Mašininio mokymosi modeliai galėtų padėti nustatyti, kuriems pacientams gydymas būtų veiksmingesnis, atsižvelgiant į kintamųjų derinius. Net ir labai paprastas regresijos modelis, pavaizduotas grafike, galėtų parodyti informaciją apie kintamuosius, kuri padėtų planuoti klinikinius tyrimus.

✅ Yra daug regresijos metodų, o kurį pasirinkti, priklauso nuo to, kokio atsakymo ieškote. Jei norite numatyti tikėtiną tam tikro amžiaus žmogaus ūgį, naudotumėte tiesinę regresiją, nes ieškote **skaitinės reikšmės**. Jei norite išsiaiškinti, ar tam tikrą virtuvę reikėtų laikyti veganiška, ieškote **priskyrimo kategorijai** todėl naudotumėte logistinę regresiją. Apie logistinę regresiją sužinosite vėliau. Pagalvokite apie klausimus, kuriuos galima užduoti nagrinėjant duomenis, ir apie tai, kuris iš šių metodų būtų tinkamesnis.

Pradėkime šią užduotį.

### Importuokite bibliotekas

Šiai užduočiai importuosime kelias bibliotekas:

- **matplotlib**. Tai naudingas [grafikų kūrimo įrankis](https://matplotlib.org/) ir naudosime jį linijiniam grafikui sudaryti.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) yra naudinga biblioteka skaitiniams duomenims apdoroti Python kalba.
- **sklearn**. Tai [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) biblioteka.

Importuokite bibliotekas, kurios padės atlikti užduotis.

1. Pridėkite importavimo komandas įvesdami šį kodą:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Čia importuojate `matplotlib`, `numpy` o taip pat importuojate `datasets`, `linear_model` ir `model_selection` iš `sklearn`. `model_selection` naudojama duomenims padalyti į mokymo ir testavimo rinkinius.

### Diabeto duomenų rinkinys

Integruotame [diabeto duomenų rinkinyje](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) yra 442 diabeto duomenų pavyzdžiai ir 10 požymių kintamųjų, tarp kurių yra:

- age: amžius metais
- bmi: kūno masės indeksas
- bp: vidutinis kraujospūdis
- s1 tc: T ląstelės (tam tikros rūšies baltieji kraujo kūneliai)

✅ Šiame duomenų rinkinyje lytis įtraukta kaip požymio kintamasis, svarbus diabeto tyrimams. Daugelyje medicininių duomenų rinkinių taikomas toks dvejetainis klasifikavimas. Pagalvokite, kaip tokios kategorijos galėtų lemti, kad kai kurioms gyventojų grupėms nebūtų skiriamas gydymas.

Dabar įkelkite X ir y duomenis.

> 🎓 Atminkite, kad tai mokymasis su mokytoju, todėl mums reikia įvardyto „y“ tikslo kintamojo.

Naujame kodo langelyje įkelkite diabeto duomenų rinkinį, iškviesdami `load_diabetes()`. Įvesties argumentas `return_X_y=True` nurodo, kad `X` bus duomenų matrica, o `y` bus regresijos tikslinis kintamasis.

1. Pridėkite kelias spausdinimo komandas, kad būtų parodyta duomenų matricos forma ir pirmasis jos elementas:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Gautas atsakymas yra kortežas. Dvi pirmąsias kortežo reikšmes priskiriate kintamiesiems `X` ir `y` atitinkamai. Sužinokite daugiau [apie kortežus](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Pagalvokite apie duomenų ir regresijos tikslinio kintamojo ryšį. Tiesinė regresija prognozuoja ryšius tarp požymio X ir tikslinio kintamojo y. Ar dokumentacijoje galite rasti šio diabeto duomenų rinkinio [tikslinį kintamąjį](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) ? Ką šis duomenų rinkinys parodo, atsižvelgiant į šį tikslinį kintamąjį?

2. Toliau pasirinkite dalį šio duomenų rinkinio, kurią pavaizduosite grafike: pasirinkite trečiąją duomenų rinkinio skiltį. Tai galite padaryti naudodami `:` operatorių, kad pasirinktumėte visas eilutes, o tada indeksu pasirinkdami trečiąją skiltį (2). Duomenis taip pat galite pertvarkyti į 2D masyvą (tokio reikia grafikui sudaryti) naudodami `reshape(n_rows, n_columns)`. Jei vienas iš parametrų yra -1, atitinkamas matmuo apskaičiuojamas automatiškai.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Bet kuriuo metu išveskite duomenis, kad patikrintumėte jų formą.

3. Dabar, kai turite grafike vaizduoti paruoštus duomenis, galite patikrinti, ar mašina gali padėti nustatyti logišką šio duomenų rinkinio skaičių atskyrimo ribą. Tam reikia padalyti ir duomenis (X) ir tikslinį kintamąjį (y) į testavimo ir mokymo rinkinius. Scikit-learn tai galima lengvai atlikti; testavimo duomenis galite atskirti nurodytame taške.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Dabar galite mokyti savo modelį! Įkelkite tiesinės regresijos modelį ir išmokykite jį naudodami X ir y mokymo rinkinius su `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` yra funkcija, kurią rasite daugelyje mašininio mokymosi bibliotekų, pavyzdžiui, TensorFlow

5. Tada, naudodami testavimo duomenis, sukurkite prognozę naudodami funkciją `predict()`. Ji bus naudojama linijai tarp duomenų grupių nubrėžti

    ```python
    y_pred = model.predict(X_test)
    ```

6. Dabar atėjo laikas grafike parodyti duomenis. Matplotlib yra labai naudingas įrankis šiai užduočiai. Sukurkite visų X ir y testavimo duomenų taškinę diagramą, o prognozę panaudokite linijai nubrėžti tinkamiausioje vietoje – tarp modelio duomenų grupių.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![taškinė diagrama, kurioje aplink diabetą išsidėstę duomenų taškai](../../../../translated_images/lt/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Pagalvokite, kas čia vyksta. Tarp daugybės mažų duomenų taškų nubrėžta tiesė, bet ką ji iš tikrųjų daro? Ar suprantate, kaip šią tiesę galima naudoti numatant, kur grafike pagal y ašį turėtų atsidurti naujas, dar nematytas duomenų taškas? Pabandykite savais žodžiais apibūdinti praktinę šio modelio paskirtį.

Sveikiname sukūrus pirmąjį tiesinės regresijos modelį, apskaičiavus jo prognozę ir ją pavaizdavus grafike!

---
## 🚀Iššūkis

Pavaizduokite grafike kitą šio duomenų rinkinio kintamąjį. Užuomina: pakeiskite šią eilutę: `X = X[:,2]`. Ką, remdamiesi šio duomenų rinkinio tiksliniu kintamuoju, galite sužinoti apie diabeto, kaip ligos, progresavimą?
## [Testas po pamokos](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Apžvalga ir savarankiškas mokymasis

Šioje pamokoje dirbote su paprastąja tiesine regresija, o ne vienmațe ar daugiamate tiesine regresija. Šiek tiek paskaitykite apie šių metodų skirtumus arba peržiūrėkite [šį vaizdo įrašą](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Skaitykite daugiau apie regresijos sąvoką ir pagalvokite, į kokius klausimus galima atsakyti taikant šį metodą. Pasinaudokite šia [mokymo priemone](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) ir pagilinkite savo supratimą.

## Užduotis

[Kitas duomenų rinkinys](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->