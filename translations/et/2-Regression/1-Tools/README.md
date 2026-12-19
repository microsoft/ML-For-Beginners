# Alustamine Pythoni ja Scikit-learniga regressioonimudelite jaoks

![Regressioonide kokkuvõte visuaalmärkmikus](../../../../translated_images/et/ml-regression.4e4f70e3b3ed446e.webp)

> Visuaalmärkmete autor [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [See õppetund on saadaval R-is!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Sissejuhatus

Nendes neljas õppetunnis saad teada, kuidas regressioonimudeleid luua. Räägime peagi, milleks neid kasutatakse. Enne alustamist veendu aga, et sul on protsessi käivitamiseks vajalikud tööriistad olemas!

Selles õppetunnis õpid, kuidas:

- Seadistada oma arvuti kohaliku masinõppe ülesannete jaoks.
- Töötada Jupyter Notebookidega.
- Kasutada Scikit-learni, sealhulgas seda installida.
- Uurida lineaarset regressiooni praktilise harjutuse abil.

## Installimine ja seadistamine

[![Masinõpe algajatele – seadista tööriistad masinõppemudelite loomiseks](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Klõpsa ülaloleval pildil, et vaadata lühikest videot arvuti masinõppe jaoks seadistamisest.

1. **Installi Python**. Veendu, et [Python](https://www.python.org/downloads/) oleks sinu arvutisse installitud. Kasutad Pythonit paljudes andmeteaduse ja masinõppe ülesannetes. Enamikus arvutisüsteemides on Python juba installitud. Juhendatud seadistamiseks järgi [Visual Studio Code’i Pythoni õpetust](https://code.visualstudio.com/docs/python/python-tutorial).

   Mõne Pythoni kasutusviisi jaoks on aga vaja üht tarkvaraversiooni, teiste jaoks teist. Seetõttu on kasulik töötada [virtuaalkeskkonnas](https://docs.python.org/3/library/venv.html).

2. **Installi Visual Studio Code**. Veendu, et Visual Studio Code oleks sinu arvutisse installitud. Järgi neid juhiseid, et [installida Visual Studio Code](https://code.visualstudio.com/) põhiseadistuse jaoks. Selle kursuse käigus kasutad Pythonit Visual Studio Codes, seega tasub õppida, kuidas [kasutada Pythonit Visual Studio Codes](https://code.visualstudio.com/docs/python/python-tutorial).

   > Õpi Pythonit paremini tundma, läbides selle [õppemoodulite kogu](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Pythoni seadistamine Visual Studio Code’iga](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Klõpsa ülaloleval pildil, et vaadata videot Pythoni kasutamisest VS Codes.

3. **Installi Scikit-learn**, järgides [neid juhiseid](https://scikit-learn.org/stable/install.html). Kuna pead kasutama Python 3, soovitame kasutada virtuaalkeskkonda. Pane tähele, et kui installid selle teegi M1 Maci, leiad ülal lingitud lehelt erijuhised.

1. **Installi Jupyter Notebook**. Sul tuleb [Jupyteri pakett installida](https://pypi.org/project/jupyter/).

## Sinu masinõppe arenduskeskkond

Kasutad **märkmikke** Pythoni koodi kirjutamiseks ja masinõppemudelite loomiseks. Seda tüüpi fail on andmeteadlaste seas levinud tööriist ning selle tunneb ära failinime lõpu ehk laiendi järgi `.ipynb`.

Märkmikud on interaktiivne keskkond, kus arendaja saab koodi kirjutada, lisada märkmeid ja dokumenteerida koodi. See on väga kasulik katse- ja uurimistööga seotud projektide puhul.

[![Masinõpe algajatele – seadista Jupyter Notebookid, et alustada regressioonimudelite loomist](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Klõpsa ülaloleval pildil, et vaadata lühikest videot selle harjutuse läbimisest.

### Harjutus – tööta märkmikuga

Sellest kaustast leiad faili _notebook.ipynb_.

1. Ava _notebook.ipynb_ Visual Studio Codes.

   Käivitub Jupyteri server, kus töötab Python 3 või uuem versioon. Märkmikust leiad alasid, mida saab `run`, koodilõikudeks muuta. Koodiploki käivitamiseks vali ikoon, mis näeb välja nagu esitusnupp.

1. Vali `md` ikoon ja lisa veidi Markdowni ning järgmine tekst **# Tere tulemast oma märkmikku**.

   Seejärel lisa veidi Pythoni koodi.

1. Sisesta **print('hello notebook')** koodiplokki.
1. Koodi käivitamiseks vali nool.

   Näed prinditud lauset:

    ```output
    hello notebook
    ```

![Avatud märkmikuga VS Code](../../../../translated_images/et/notebook.4a3ee31f396b8832.webp)

Saad koodi vahele lisada enda jaoks kommentaare, et märkmiku sisu paremini dokumenteerida.

✅ Mõtle hetkeks, kui erinev on veebiarendaja töökeskkond andmeteadlase omast.

## Alustamine Scikit-learniga

Nüüd, kui Python on sinu kohalikus keskkonnas seadistatud ja oled Jupyter Notebookidega tuttav, õpime ka Scikit-learni kasutama (häälda seda `sci` nagu `science`). Scikit-learn pakub [ulatuslikku API-t](https://scikit-learn.org/stable/modules/classes.html#api-ref) masinõppeülesannete täitmiseks.

Nende [veebisaidi](https://scikit-learn.org/stable/getting_started.html)kohaselt on Scikit-learn avatud lähtekoodiga masinõppeteek, mis toetab juhendatud ja juhendamata õppimist. Samuti pakub see mitmesuguseid tööriistu mudelite sobitamiseks, andmete eeltöötlemiseks, mudelite valimiseks ja hindamiseks ning palju muud.

Sellel kursusel kasutad Scikit-learni ja teisi tööriistu, et luua masinõppemudeleid nn traditsioonilise masinõppe ülesannete täitmiseks. Oleme sihilikult jätnud kõrvale närvivõrgud ja süvaõppe, sest neid käsitletakse põhjalikumalt peagi ilmuvas õppekavas „Tehisintellekt algajatele“.

Scikit-learniga on mudelite loomine ja kasutusvalmiduse hindamine lihtne. See keskendub peamiselt arvandmetega töötamisele ning sisaldab mitut õppimiseks mõeldud valmisandmestikku. Lisaks on seal valmis mudeleid, mida õpilased saavad katsetada. Uurime, kuidas laadida pakendatud andmeid ja kasutada sisseehitatud hindajat, et luua Scikit-learniga põhiandmete abil oma esimene masinõppemudel.

## Harjutus – sinu esimene Scikit-learni märkmik

> See õpetus sai inspiratsiooni [lineaarse regressiooni näitest](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) Scikit-learni veebisaidil.


[![Masinõpe algajatele – sinu esimene lineaarse regressiooni projekt Pythonis](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Klõpsa ülaloleval pildil, et vaadata lühikest videot selle harjutuse läbimisest.

Selle õppetunniga seotud failis _notebook.ipynb_ tühjenda kõik lahtrid, klõpsates prügikastiikoonil.

Selles jaotises töötad väikese diabeeti käsitleva andmestikuga, mis on Scikit-learnis õppimise eesmärgil olemas. Kujutle, et soovid diabeedihaigetele mõeldud ravi katsetada. Masinõppemudelid võivad aidata kindlaks teha, millised patsiendid ravile tõenäolisemalt reageerivad, lähtudes muutujate kombinatsioonidest. Isegi väga lihtne regressioonimudel võib visualiseerituna näidata muutujate kohta teavet, mis aitaks sul kavandada teoreetilisi kliinilisi uuringuid.

✅ Regressioonimeetodeid on palju ning valik sõltub sellest, millist vastust otsid. Kui soovid ennustada inimese tõenäolist pikkust tema vanuse põhjal, kasutaksid lineaarset regressiooni, sest otsid **arvväärtust**. Kui tahad teada, kas mõnd kööki tuleks pidada veganlikuks või mitte, otsid **kategooria määramist** ja kasutaksid seega logistilist regressiooni. Logistilise regressiooni kohta saad hiljem rohkem teada. Mõtle veidi, milliseid küsimusi saad andmete kohta esitada ja milline neist meetoditest sobiks paremini.

Alustame selle ülesandega.

### Teekide importimine

Selle ülesande jaoks impordime mõned teegid:

- **matplotlib**. See on kasulik [graafikute koostamise tööriist](https://matplotlib.org/) ning kasutame seda joondiagrammi loomiseks.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) on kasulik teek arvandmete töötlemiseks Pythonis.
- **sklearn**. See on [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) teek.

Impordi ülesannete täitmiseks mõned teegid.

1. Lisa impordid, sisestades järgmise koodi:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Ülal impordid `matplotlib`, `numpy` ja impordid `datasets`, `linear_model` ning `model_selection` teegist `sklearn`. `model_selection` kasutatakse andmete jaotamiseks treening- ja testandmeteks.

### Diabeediandmestik

Sisseehitatud [diabeediandmestik](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) sisaldab 442 diabeediga seotud andmenäidist ja 10 tunnusmuutujat, sealhulgas:

- age: vanus aastates
- bmi: kehamassiindeks
- bp: keskmine vererõhk
- s1 tc: T-rakud (teatud tüüpi valged verelibled)

✅ See andmestik sisaldab tunnusmuutujana mõistet „sugu“, mis on diabeediuuringute seisukohast oluline. Paljud meditsiinilised andmestikud kasutavad sellist binaarset klassifikatsiooni. Mõtle veidi, kuidas sellised kategooriad võivad jätta osa elanikkonnast ravist kõrvale.

Nüüd laadi X- ja y-andmed.

> 🎓 Pea meeles, et see on juhendatud õpe ja meil on vaja nimetatud sihtmuutujat „y“.

Laadi uues koodilahtris diabeediandmestik, kutsudes välja `load_diabetes()`. Sisend `return_X_y=True` näitab, et `X` on andmemaatriks ja `y` on regressiooni sihtmuutuja.

1. Lisa mõned print-käsud, et kuvada andmemaatriksi kuju ja selle esimene element:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Tagastatav tulemus on korteež. Määrad korteeži kaks esimest väärtust vastavalt muutujatele `X` ja `y` . Loe rohkem [korteežide kohta](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Mõtle veidi andmete ja regressiooni sihtmuutuja seosele. Lineaarne regressioon ennustab tunnuse X ja sihtmuutuja y vahelisi seoseid. Kas leiad dokumentatsioonist diabeediandmestiku [sihtmuutuja](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) ? Mida see andmestik seda sihtmuutujat arvestades näitab?

2. Seejärel vali joonistamiseks osa sellest andmestikust, valides andmestiku 3. veeru. Selleks saad kasutada `:` tehet, et valida kõik read, ja seejärel valida 3. veeru indeksi abil (2). Samuti saad andmed joonistamiseks vajalikuks kahemõõtmeliseks massiiviks ümber kujundada, kasutades `reshape(n_rows, n_columns)`. Kui üks parameetritest on -1, arvutatakse vastav mõõde automaatselt.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Kontrolli andmeid nende kuju vaatamiseks igal ajal välja printides.

3. Nüüd, kui andmed on joonistamiseks valmis, saad uurida, kas masin suudab selle andmestiku arvude vahel mõistliku piiri leida. Selleks pead jaotama nii andmed (X) kui ka sihtmuutuja (y) test- ja treeningandmeteks. Scikit-learn pakub selleks lihtsat võimalust; saad testandmed kindla piiri järgi jaotada.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Nüüd oled valmis oma mudelit treenima! Laadi lineaarse regressiooni mudel ja treeni seda X- ja y-treeningandmetega, kasutades `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` on funktsioon, mida kohtad paljudes masinõppeteekides, näiteks TensorFlow's

5. Seejärel loo testandmete põhjal ennustus, kasutades funktsiooni `predict()`. Seda kasutatakse andmerühmade vahele joone joonistamiseks

    ```python
    y_pred = model.predict(X_test)
    ```

6. Nüüd on aeg andmed diagrammil kuvada. Matplotlib on selle ülesande jaoks väga kasulik tööriist. Koosta kõigist X- ja y-testandmetest hajuvusdiagramm ning kasuta ennustust joone tõmbamiseks sobivasse kohta, mudeli andmerühmade vahele.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![hajuvusdiagramm, millel on diabeediga seotud andmepunktid](../../../../translated_images/et/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Mõtle veidi, mis siin toimub. Paljudest väikestest andmepunktidest jookseb läbi sirge joon, aga mida see täpselt teeb? Kas näed, kuidas saad selle joone abil ennustada, kuhu peaks graafikul y-telje suhtes paigutuma uus, seni nägemata andmepunkt? Püüa sõnastada selle mudeli praktiline kasutus.

Palju õnne! Lõid oma esimese lineaarse regressiooni mudeli, tegid selle abil ennustuse ja kuvasid selle diagrammil!

---
## 🚀 Väljakutse

Joonista sellest andmestikust mõni teine muutuja. Vihje: muuda seda rida: `X = X[:,2]`. Mida saad selle andmestiku sihtmuutuja põhjal teada diabeedi kui haiguse kulgemise kohta?
## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Kordamine ja iseseisev õpe

Selles õpetuses kasutasid lihtsat lineaarset regressiooni, mitte ühe tunnusega või mitme tunnusega lineaarset regressiooni. Loe veidi nende meetodite erinevuste kohta või vaata [seda videot](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Loe lähemalt regressioonist ja mõtle, millistele küsimustele saab selle meetodiga vastata. Kasuta seda [õpetust](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) oma arusaamise süvendamiseks.

## Ülesanne

[Teistsugune andmestik](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->