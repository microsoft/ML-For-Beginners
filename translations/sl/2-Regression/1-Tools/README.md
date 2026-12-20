# Začnite s Pythonom in Scikit-learnom za regresijske modele

![Povzetek regresij v obliki sketchnota](../../../../translated_images/sl/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnot je ustvarila [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Preizkus pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Ta lekcija je na voljo v R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Uvod

V teh štirih lekcijah boste odkrili, kako zgraditi regresijske modele. Kmalu bomo razpravljali o tem, čemu služijo. Preden pa se lotite dela, se prepričajte, da imate pripravljena prava orodja za začetek!

V tej lekciji se boste naučili:

- Konfigurirati računalnik za lokalna opravila strojnega učenja.
- Delati z beležnicami Jupyter.
- Uporabljati Scikit-learn, vključno z njegovo namestitvijo.
- Raziskati linearno regresijo s praktično vajo.

## Namestitve in konfiguracija

[![Strojno učenje za začetnike – nastavite orodja za izdelavo modelov strojnega učenja](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Kliknite zgornjo sliko za kratek videoposnetek, ki prikazuje konfiguracijo računalnika za strojno učenje.

1. **Namestite Python**. Prepričajte se, da je [Python](https://www.python.org/downloads/) nameščen v vašem računalniku. Python boste uporabljali pri številnih opravilih s podatkovno znanostjo in strojnim učenjem. Večina računalniških sistemov že vključuje namestitev Pythona. Za vodeno namestitev upoštevajte [vadnico za Python za Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Nekatere uporabe Pythona pa zahtevajo eno različico programske opreme, druge pa drugo. Zato je koristno delati v [navideznem okolju](https://docs.python.org/3/library/venv.html).

2. **Namestite Visual Studio Code**. Prepričajte se, da imate v računalniku nameščen Visual Studio Code. Upoštevajte ta navodila za [namestitev Visual Studio Code](https://code.visualstudio.com/) za osnovno namestitev. V tem tečaju boste Python uporabljali v Visual Studio Code, zato se boste morda želeli naučiti, kako [uporabljati Python v Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > S Pythonom se bolje seznanite tako, da predelate to zbirko [učnih modulov](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Nastavitev Pythona z Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Kliknite zgornjo sliko za videoposnetek o uporabi Pythona v VS Code.

3. **Namestite Scikit-learn**, tako, da upoštevate [ta navodila](https://scikit-learn.org/stable/install.html). Ker morate zagotoviti, da uporabljate Python 3, priporočamo uporabo navideznega okolja. Opomba: če to knjižnico nameščate na računalnik Mac z M1, so na zgoraj povezani strani na voljo posebna navodila.

1. **Namestite Jupyter Notebook**. Namestiti boste morali [paket Jupyter](https://pypi.org/project/jupyter/).

## Vaše okolje za razvoj strojnega učenja

Uporabljali boste **beležnice** za razvoj kode Python in izdelavo modelov strojnega učenja. Ta vrsta datoteke je običajno orodje podatkovnih znanstvenikov; prepoznate jo lahko po priponi oziroma končnici `.ipynb`.

Beležnice so interaktivno okolje, ki razvijalcem omogoča pisanje kode, dodajanje opomb in dokumentiranje kode, kar je zelo koristno pri poskusnih projektih ali projektih, usmerjenih v raziskave.

[![Strojno učenje za začetnike – nastavite beležnice Jupyter za začetek izdelave regresijskih modelov](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Kliknite zgornjo sliko za kratek videoposnetek, ki prikazuje to vajo.

### Vaja – delo z beležnico

V tej mapi boste našli datoteko _notebook.ipynb_.

1. Odprite _notebook.ipynb_ v Visual Studio Code.

   Zagnal se bo strežnik Jupyter z izvajalnikom Python 3+. V beležnici boste našli območja, ki so lahko `run`, deli kode. Blok kode lahko zaženete tako, da izberete ikono, ki je videti kot gumb za predvajanje.

1. Izberite `md` ikono in dodajte nekaj Markdowna ter naslednje besedilo **# Dobrodošli v svoji beležnici**.

   Nato dodajte nekaj kode Python.

1. Vnesite **print('hello notebook')** v blok kode.
1. Izberite puščico, da zaženete kodo.

   Videti bi morali izpisano izjavo:

    ```output
    hello notebook
    ```

![VS Code z odprto beležnico](../../../../translated_images/sl/notebook.4a3ee31f396b8832.webp)

Kodo lahko prepletate s komentarji, da beležnico sproti dokumentirate.

✅ Za trenutek razmislite, kako se delovno okolje spletnega razvijalca razlikuje od okolja podatkovnega znanstvenika.

## Začnite uporabljati Scikit-learn

Zdaj, ko je Python nastavljen v vašem lokalnem okolju in ste se navadili na beležnice Jupyter, se seznanimo še s Scikit-learnom (izgovorite `sci` kot `science`). Scikit-learn ponuja [obsežen API](https://scikit-learn.org/stable/modules/classes.html#api-ref) za pomoč pri izvajanju opravil strojnega učenja.

Kot piše na njihovi [spletni strani](https://scikit-learn.org/stable/getting_started.html): »Scikit-learn je odprtokodna knjižnica za strojno učenje, ki podpira nadzorovano in nenadzorovano učenje. Ponuja tudi različna orodja za prilagajanje modelov, predobdelavo podatkov, izbiro in vrednotenje modelov ter številne druge pripomočke.«

V tem tečaju boste uporabljali Scikit-learn in druga orodja za izdelavo modelov strojnega učenja, s katerimi boste izvajali naloge, imenovane »tradicionalno strojno učenje«. Nevronske mreže in globoko učenje smo namenoma izpustili, saj so bolje obravnavani v našem prihajajočem učnem načrtu »Umetna inteligenca za začetnike«.

Scikit-learn omogoča preprosto izdelavo modelov in vrednotenje njihove uporabnosti. Osredotoča se predvsem na uporabo numeričnih podatkov ter vsebuje več že pripravljenih naborov podatkov za učenje. Vključuje tudi vnaprej pripravljene modele, ki jih lahko preizkusijo učenci. Raziščimo, kako naložiti vnaprej pripravljene podatke in uporabiti vgrajeni ocenjevalnik za izdelavo svojega prvega modela strojnega učenja s Scikit-learnom na podlagi nekaj osnovnih podatkov.

## Vaja – vaša prva beležnica Scikit-learn

> Ta vadnica je nastala po navdihu [primera linearne regresije](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) na spletnem mestu Scikit-learn.


[![Strojno učenje za začetnike – vaš prvi projekt linearne regresije v Pythonu](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Kliknite zgornjo sliko za kratek videoposnetek, ki prikazuje to vajo.

V datoteki _notebook.ipynb_ povezani s to lekcijo izbrišite vse celice s klikom na ikono koša za smeti.

V tem razdelku boste uporabili majhen nabor podatkov o sladkorni bolezni, ki je v Scikit-learn vgrajen za učenje. Predstavljajte si, da želite preizkusiti zdravljenje za bolnike s sladkorno boleznijo. Modeli strojnega učenja bi vam lahko pomagali ugotoviti, kateri bolniki bi se na zdravljenje bolje odzvali, glede na kombinacije spremenljivk. Tudi zelo osnovni regresijski model bi lahko ob vizualizaciji prikazal informacije o spremenljivkah, ki bi vam pomagale načrtovati teoretična klinična preskušanja.

✅ Obstaja veliko vrst regresijskih metod; izbira je odvisna od odgovora, ki ga iščete. Če želite napovedati verjetno višino osebe določene starosti, bi uporabili linearno regresijo, saj iščete **številsko vrednost**. Če želite ugotoviti, ali je treba določeno vrsto kulinarike obravnavati kot vegansko ali ne, iščete **razvrstitev v kategorijo** zato bi uporabili logistično regresijo. Več o logistični regresiji boste izvedeli pozneje. Razmislite o vprašanjih, ki jih lahko zastavite na podlagi podatkov, in o tem, katera od teh metod bi bila primernejša.

Začnimo z nalogo.

### Uvoz knjižnic

Za to nalogo bomo uvozili nekaj knjižnic:

- **matplotlib**. Je uporabno [orodje za grafično prikazovanje](https://matplotlib.org/) in z njim bomo ustvarili črtni graf.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) je uporabna knjižnica za obdelavo numeričnih podatkov v Pythonu.
- **sklearn**. To je knjižnica [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Uvozite nekaj knjižnic, ki vam bodo pomagale pri nalogah.

1. Dodajte uvoze tako, da vnesete naslednjo kodo:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Zgornja koda uvozi `matplotlib`, `numpy` in uvozi `datasets`, `linear_model` ter `model_selection` iz `sklearn`. `model_selection` se uporablja za razdelitev podatkov na učne in testne množice.

### Nabor podatkov o sladkorni bolezni

Vgrajeni [nabor podatkov o sladkorni bolezni](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) vsebuje 442 vzorcev podatkov o sladkorni bolezni z 10 značilkami, med katerimi so:

- age: starost v letih
- bmi: indeks telesne mase
- bp: povprečni krvni tlak
- s1 tc: celice T (vrsta belih krvnih celic)

✅ Ta nabor podatkov vključuje »spol« kot značilko, pomembno za raziskave o sladkorni bolezni. Številni medicinski nabori podatkov vključujejo tovrstno binarno razvrščanje. Razmislite, kako bi lahko takšne kategorizacije nekatere skupine prebivalstva izključile iz zdravljenja.

Zdaj naložite podatke X in y.

> 🎓 Ne pozabite, da gre za nadzorovano učenje, zato potrebujemo poimenovano ciljno spremenljivko »y«.

V novi celici kode naložite nabor podatkov o sladkorni bolezni tako, da pokličete `load_diabetes()`. Vhodni podatek `return_X_y=True` pomeni, da bo `X` matrika podatkov, medtem ko bo `y` regresijska ciljna spremenljivka.

1. Dodajte nekaj ukazov print, da prikažete obliko matrike podatkov in njen prvi element:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Vrednost, ki jo dobite kot odgovor, je terka. Prvi dve vrednosti terke dodelite spremenljivkama `X` in `y` oziroma. Več o tem [preberite v razdelku o terkah](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Razmislite o povezavi med podatki in regresijsko ciljno spremenljivko. Linearna regresija napoveduje povezave med značilko X in ciljno spremenljivko y. Ali lahko v dokumentaciji najdete [ciljno spremenljivko](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) za nabor podatkov o sladkorni bolezni? Kaj ta nabor podatkov prikazuje glede na to ciljno spremenljivko?

2. Nato izberite del tega nabora podatkov, ki ga boste prikazali na grafu, tako da izberete tretji stolpec nabora podatkov. To lahko storite z uporabo operatorja `:` za izbiro vseh vrstic, nato pa izberete tretji stolpec z indeksom (2). Podatke lahko tudi preoblikujete v 2D-matriko – kot je potrebno za prikaz na grafu – z uporabo `reshape(n_rows, n_columns)`. Če je eden od parametrov -1, se ustrezna dimenzija izračuna samodejno.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Podatke lahko kadar koli izpišete in preverite njihovo obliko.

3. Zdaj, ko so podatki pripravljeni za prikaz na grafu, lahko preverite, ali lahko stroj pomaga določiti smiselno ločnico med številkami v tem naboru podatkov. Za to morate razdeliti tako podatke (X) kot ciljno spremenljivko (y) na testno in učno množico. Scikit-learn to omogoča preprosto; testne podatke lahko razdelite na določeni točki.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Zdaj ste pripravljeni na učenje modela! Naložite model linearne regresije in ga naučite z učnima množicama X in y z uporabo `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` je funkcija, ki jo boste srečali v številnih knjižnicah za strojno učenje, kot je TensorFlow

5. Nato ustvarite napoved na podlagi testnih podatkov s funkcijo `predict()`. Z njo boste narisali črto med skupinami podatkov

    ```python
    y_pred = model.predict(X_test)
    ```

6. Zdaj je čas, da podatke prikažete na grafu. Matplotlib je za to zelo uporabno orodje. Ustvarite razsevni diagram vseh testnih podatkov X in y ter z napovedjo narišite črto na najprimernejšem mestu med skupinami podatkov modela.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![razsevni diagram s podatkovnimi točkami o sladkorni bolezni](../../../../translated_images/sl/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Razmislite, kaj se tukaj dogaja. Skozi številne majhne podatkovne točke poteka ravna črta, toda kaj natančno počne? Ali vidite, kako bi lahko s to črto napovedali, kam bi se glede na os y na grafu uvrstila nova, še nevidena podatkovna točka? Poskusite ubesediti praktično uporabo tega modela.

Čestitamo, zgradili ste svoj prvi model linearne regresije, z njim ustvarili napoved in jo prikazali na grafu!

---
## 🚀Izziv

Na grafu prikažite drugo spremenljivko iz tega nabora podatkov. Namig: uredite to vrstico: `X = X[:,2]`. Kaj lahko glede na ciljno spremenljivko tega nabora podatkov ugotovite o napredovanju sladkorne bolezni?
## [Preizkus po lekciji](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Ponovitev in samostojno učenje

V tej vadnici ste delali s preprosto linearno regresijo, ne pa z enostavno ali večkratno linearno regresijo. Preberite nekaj o razlikah med temi metodami ali si oglejte [ta videoposnetek](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Preberite več o pojmu regresije in razmislite, na kakšna vprašanja je mogoče odgovoriti s to tehniko. Oglejte si to [vadnico](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) za poglobitev razumevanja.

## Naloga

[Drug nabor podatkov](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->