# Započnite s Pythonom i Scikit-learnom za regresijske modele

![Sažetak regresija u obliku sketchnotea](../../../../translated_images/hr/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote autorice [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kviz prije lekcije](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Ova je lekcija dostupna u jeziku R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Uvod

U ove ćete četiri lekcije otkriti kako izraditi regresijske modele. Uskoro ćemo raspraviti čemu služe. No prije nego što išta poduzmete, provjerite imate li odgovarajuće alate za početak!

U ovoj ćete lekciji naučiti kako:

- konfigurirati računalo za lokalne zadatke strojnog učenja.
- raditi s Jupyter bilježnicama.
- koristiti Scikit-learn, uključujući njegovu instalaciju.
- istražiti linearnu regresiju kroz praktičnu vježbu.

## Instalacije i konfiguracije

[![ML za početnike – pripremite alate za izradu modela strojnog učenja](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Kliknite gornju sliku za kratki videozapis koji prikazuje konfiguriranje računala za strojno učenje.

1. **Instalirajte Python**. Provjerite je li [Python](https://www.python.org/downloads/) instaliran na vašem računalu. Python ćete koristiti za mnoge zadatke u području znanosti o podacima i strojnog učenja. Većina računalnih sustava već ima instaliran Python. Za upute o postavljanju slijedite [vodič za Python za Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Međutim, za neke načine korištenja Pythona potrebna je jedna verzija softvera, a za druge druga verzija. Zato je korisno raditi u [virtualnom okruženju](https://docs.python.org/3/library/venv.html).

2. **Instalirajte Visual Studio Code**. Provjerite je li Visual Studio Code instaliran na vašem računalu. Slijedite ove upute za [instalaciju Visual Studio Codea](https://code.visualstudio.com/) za osnovnu instalaciju. U ovom ćete tečaju koristiti Python u Visual Studio Codeu pa biste možda željeli naučiti kako [koristiti Python u Visual Studio Codeu](https://code.visualstudio.com/docs/python/python-tutorial).

   > Upoznajte Python radeći s ovom zbirkom [modula za učenje](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Postavljanje Pythona uz Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Kliknite gornju sliku za videozapis o korištenju Pythona u VS Codeu.

3. **Instalirajte Scikit-learn**, slijedeći [ove upute](https://scikit-learn.org/stable/install.html). Budući da morate koristiti Python 3, preporučujemo da upotrijebite virtualno okruženje. Napomena: ako ovu biblioteku instalirate na Macu s čipom M1, na gore povezanoj stranici pronaći ćete posebne upute.

1. **Instalirajte Jupyter Notebook**. Morat ćete [instalirati paket Jupyter](https://pypi.org/project/jupyter/).

## Okruženje za izradu modela strojnog učenja

Koristit ćete **bilježnice** za razvoj Python koda i izradu modela strojnog učenja. Ova je vrsta datoteke uobičajen alat za znanstvenike koji se bave podacima, a prepoznaje se po sufiksu ili nastavku `.ipynb`.

Bilježnice su interaktivno okruženje koje razvojnom programeru omogućuje pisanje koda, dodavanje bilješki i dokumentacije uz kod, što je vrlo korisno za projekte usmjerene na eksperimentiranje ili istraživanje.

[![ML za početnike – postavite Jupyter bilježnice i počnite izrađivati regresijske modele](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Kliknite gornju sliku za kratki videozapis koji prikazuje ovu vježbu.

### Vježba – rad s bilježnicom

U ovoj ćete mapi pronaći datoteku _notebook.ipynb_.

1. Otvorite _notebook.ipynb_ u Visual Studio Codeu.

   Pokrenut će se poslužitelj Jupyter s pokrenutim Pythonom 3+. U bilježnici ćete pronaći područja u koja možete `run`, dijelove koda. Blok koda možete pokrenuti tako da odaberete ikonu koja izgleda poput gumba za reprodukciju.

1. Odaberite ikonu `md` i dodajte malo Markdowna i sljedeći tekst **# Dobro došli u svoju bilježnicu**.

   Zatim dodajte nešto Python koda.

1. Upišite **print('hello notebook')** u blok koda.
1. Odaberite strelicu da biste pokrenuli kod.

   Trebali biste vidjeti ispisanu izjavu:

    ```output
    hello notebook
    ```

![VS Code s otvorenom bilježnicom](../../../../translated_images/hr/notebook.4a3ee31f396b8832.webp)

Kod možete ispreplitati komentarima kako biste sami sebi dokumentirali bilježnicu.

✅ Zastanite na trenutak i razmislite o tome koliko se radno okruženje web-razvojnog programera razlikuje od onoga znanstvenika koji se bavi podacima.

## Počnite raditi sa Scikit-learnom

Sada kada je Python postavljen u vašem lokalnom okruženju i kada se snalazite u Jupyter bilježnicama, upoznajmo se jednako dobro i sa Scikit-learnom (izgovara se `sci` kao `science`). Scikit-learn pruža [opsežan API](https://scikit-learn.org/stable/modules/classes.html#api-ref) koji vam pomaže u obavljanju zadataka strojnog učenja.

Prema njihovoj [web-stranici](https://scikit-learn.org/stable/getting_started.html), „Scikit-learn je biblioteka strojnog učenja otvorenog koda koja podržava nadzirano i nenadzirano učenje. Pruža i razne alate za prilagodbu modela, pretprocesiranje podataka, odabir i procjenu modela te mnoge druge uslužne funkcije.”

U ovom ćete tečaju koristiti Scikit-learn i druge alate za izradu modela strojnog učenja koji služe za zadatke koje nazivamo zadacima „tradicionalnog strojnog učenja”. Namjerno smo izostavili neuronske mreže i duboko učenje jer će one biti bolje obrađene u našem budućem kurikulumu „AI za početnike”.

Scikit-learn olakšava izradu modela i procjenu njihove upotrebljivosti. Prvenstveno je usmjeren na rad s numeričkim podacima i sadrži nekoliko gotovih skupova podataka koji služe kao alati za učenje. Uključuje i unaprijed izrađene modele koje polaznici mogu isprobati. Istražimo postupak učitavanja unaprijed pripremljenih podataka i upotrebe ugrađenog procjenitelja za izradu vašeg prvog ML modela pomoću Scikit-learna i osnovnih podataka.

## Vježba – vaša prva bilježnica Scikit-learn

> Ovaj je vodič nadahnut [primjerom linearne regresije](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) na web-stranici Scikit-learn.


[![ML za početnike – vaš prvi projekt linearne regresije u Pythonu](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Kliknite gornju sliku za kratki videozapis koji prikazuje ovu vježbu.

U datoteci _notebook.ipynb_ povezanoj s ovom lekcijom izbrišite sve ćelije klikom na ikonu koša za smeće.

U ovom ćete odjeljku raditi s malim skupom podataka o dijabetesu koji je ugrađen u Scikit-learn u obrazovne svrhe. Zamislite da želite ispitati liječenje za pacijente s dijabetesom. Modeli strojnog učenja mogli bi vam pomoći utvrditi koji bi pacijenti bolje reagirali na liječenje na temelju kombinacija varijabli. Čak bi i vrlo jednostavan regresijski model, kada se prikaže vizualno, mogao pokazati informacije o varijablama koje bi vam pomogle organizirati teorijska klinička ispitivanja.

✅ Postoji mnogo vrsta regresijskih metoda, a odabir metode ovisi o odgovoru koji tražite. Ako želite predvidjeti vjerojatnu visinu osobe određene dobi, koristili biste linearnu regresiju jer tražite **numeričku vrijednost**. Ako vas zanima treba li neku vrstu kuhinje smatrati veganskom ili ne, tražite **razvrstavanje u kategorije** pa biste koristili logističku regresiju. Više ćete o logističkoj regresiji naučiti poslije. Razmislite o nekim pitanjima koja možete postaviti o podacima i o tome koja bi od ovih metoda bila prikladnija.

Započnimo ovaj zadatak.

### Uvezite biblioteke

Za ovaj ćemo zadatak uvesti neke biblioteke:

- **matplotlib**. To je koristan [alat za izradu grafikona](https://matplotlib.org/) koji ćemo upotrijebiti za izradu linijskog grafikona.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) korisna je biblioteka za rukovanje numeričkim podacima u Pythonu.
- **sklearn**. To je [biblioteka Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Uvezite neke biblioteke koje će vam pomoći u zadacima.

1. Dodajte naredbe za uvoz tako da upišete sljedeći kod:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Gore uvozite `matplotlib`, `numpy` a uvozite i `datasets`, `linear_model` te `model_selection` iz `sklearn`. `model_selection` služi za podjelu podataka na skupove za treniranje i testiranje.

### Skup podataka o dijabetesu

Ugrađeni [skup podataka o dijabetesu](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) sadrži 442 uzorka podataka o dijabetesu s 10 značajki, među kojima su:

- age: dob u godinama
- bmi: indeks tjelesne mase
- bp: prosječni krvni tlak
- s1 tc: T-stanice (vrsta bijelih krvnih stanica)

✅ Ovaj skup podataka uključuje „spol” kao značajku važnu za istraživanja dijabetesa. Mnogi medicinski skupovi podataka sadrže ovu vrstu binarne klasifikacije. Razmislite o tome kako bi kategorizacije poput ove mogle isključiti određene skupine stanovništva iz mogućnosti liječenja.

Sada učitajte podatke X i y.

> 🎓 Zapamtite, ovo je nadzirano učenje i potreban nam je imenovani cilj „y”.

U novoj ćeliji koda učitajte skup podataka o dijabetesu pozivom `load_diabetes()`. Ulaz `return_X_y=True` označava da će `X` biti matrica podataka, a `y` će biti ciljna vrijednost regresije.

1. Dodajte nekoliko naredbi za ispis kojima ćete prikazati oblik matrice podataka i njezin prvi element:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Odgovor koji dobivate jest n-torka. Dodjeljujete prve dvije vrijednosti n-torke varijablama `X` i `y` redom. Saznajte više [o n-torkama](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Razmislite o odnosu između podataka i ciljne vrijednosti regresije. Linearna regresija predviđa odnose između značajke X i ciljne varijable y. Možete li pronaći [ciljnu vrijednost](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) skupa podataka o dijabetesu u dokumentaciji? Što ovaj skup podataka pokazuje s obzirom na tu ciljnu vrijednost?

2. Zatim odaberite dio ovog skupa podataka za prikaz tako da odaberete treći stupac skupa. To možete učiniti pomoću operatora `:` za odabir svih redaka, a zatim odabirom trećeg stupca pomoću indeksa (2). Podatke možete i preoblikovati u 2D polje – kako je potrebno za prikaz – pomoću `reshape(n_rows, n_columns)`. Ako je jedan od parametara -1, odgovarajuća se dimenzija izračunava automatski.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Ispišite podatke u bilo kojem trenutku da biste provjerili njihov oblik.

3. Sada kada su podaci spremni za prikaz, možete provjeriti može li stroj odrediti logičnu podjelu između brojeva u ovom skupu podataka. Da biste to učinili, morate podijeliti i podatke (X) i ciljnu vrijednost (y) na skupove za testiranje i treniranje. Scikit-learn nudi jednostavan način za to; testne podatke možete podijeliti na određenoj točki.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Sada ste spremni trenirati svoj model! Učitajte model linearne regresije i istrenirajte ga pomoću skupova za treniranje X i y koristeći `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` funkcija je koju ćete pronaći u mnogim bibliotekama strojnog učenja, kao što je TensorFlow

5. Zatim izradite predviđanje pomoću testnih podataka i funkcije `predict()`. To će poslužiti za iscrtavanje linije između skupina podataka

    ```python
    y_pred = model.predict(X_test)
    ```

6. Sada je vrijeme za prikaz podataka na grafikonu. Matplotlib je vrlo koristan alat za ovaj zadatak. Izradite dijagram raspršenja svih testnih podataka X i y te pomoću predviđanja povucite liniju na najprikladnijem mjestu između skupina podataka modela.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![dijagram raspršenja s podatkovnim točkama o dijabetesu](../../../../translated_images/hr/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Razmislite o tome što se ovdje događa. Ravna linija prolazi kroz mnogo malih podatkovnih točaka, no što točno radi? Vidite li kako biste tom linijom trebali moći predvidjeti gdje bi se nova, dosad neviđena podatkovna točka trebala nalaziti u odnosu na os y na grafikonu? Pokušajte riječima opisati praktičnu primjenu ovog modela.

Čestitamo, izradili ste svoj prvi model linearne regresije, pomoću njega stvorili predviđanje i prikazali ga na grafikonu!

---
## 🚀Izazov

Prikažite drugu varijablu iz ovog skupa podataka. Savjet: uredite ovaj redak: `X = X[:,2]`. S obzirom na ciljnu vrijednost ovog skupa podataka, što možete otkriti o napredovanju dijabetesa kao bolesti?
## [Kviz nakon lekcije](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Ponavljanje i samostalno učenje

U ovom ste vodiču radili s jednostavnom linearnom regresijom, a ne s jednovarijantnom ili višestrukom linearnom regresijom. Pročitajte malo o razlikama između tih metoda ili pogledajte [ovaj video](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Pročitajte više o pojmu regresije i razmislite o tome na kakva pitanja može odgovoriti ova tehnika. Prođite kroz ovaj [vodič](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) kako biste produbili svoje razumijevanje.

## Zadatak

[Drugi skup podataka](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->