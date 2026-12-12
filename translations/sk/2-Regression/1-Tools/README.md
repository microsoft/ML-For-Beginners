# Začíname s Pythonom a Scikit-learnom pre regresné modely

![Súhrn regresie vo forme sketchnotu](../../../../translated_images/sk/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote od [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Táto lekcia je dostupná v jazyku R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Úvod

V týchto štyroch lekciách zistíte, ako vytvárať regresné modely. Čoskoro si povieme, na čo slúžia. Skôr než sa do toho pustíte, uistite sa, že máte pripravené správne nástroje!

V tejto lekcii sa naučíte:

- Nakonfigurovať počítač na lokálne úlohy strojového učenia.
- Pracovať so zápisníkmi Jupyter.
- Používať Scikit-learn vrátane jeho inštalácie.
- Preskúmať lineárnu regresiu pomocou praktického cvičenia.

## Inštalácia a konfigurácia

[![ML pre začiatočníkov – Pripravte si nástroje na vytváranie modelov strojového učenia](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátke video s postupom konfigurácie počítača na strojové učenie.

1. **Nainštalujte Python**. Uistite sa, že máte [Python](https://www.python.org/downloads/) nainštalovaný v počítači. Python budete používať pri mnohých úlohách v oblasti dátovej vedy a strojového učenia. Väčšina počítačových systémov už obsahuje inštaláciu Pythonu. K dispozícii sú aj užitočné [balíky Pythonu na programovanie](https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott) ktoré niektorým používateľom uľahčia nastavenie.

   Niektoré spôsoby použitia Pythonu však vyžadujú jednu verziu softvéru, zatiaľ čo iné vyžadujú inú verziu. Preto je vhodné pracovať vo [virtuálnom prostredí](https://docs.python.org/3/library/venv.html).

2. **Nainštalujte Visual Studio Code**. Uistite sa, že máte v počítači nainštalovaný Visual Studio Code. Pri základnej inštalácii postupujte podľa týchto pokynov na [inštaláciu Visual Studio Code](https://code.visualstudio.com/) V tomto kurze budete používať Python vo Visual Studio Code, preto si možno budete chcieť zopakovať, ako [nakonfigurovať Visual Studio Code](https://docs.microsoft.com/learn/modules/python-install-vscode?WT.mc_id=academic-77952-leestott) na vývoj v Pythone.

   > Zoznámte sa s Pythonom pomocou tejto zbierky [vzdelávacích modulov](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Nastavenie Pythonu vo Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Kliknutím na obrázok vyššie si pozriete video o používaní Pythonu vo VS Code.

3. **Nainštalujte Scikit-learn**, podľa [týchto pokynov](https://scikit-learn.org/stable/install.html). Keďže musíte používať Python 3, odporúčame vám použiť virtuálne prostredie. Upozorňujeme, že pri inštalácii tejto knižnice na Macu s čipom M1 platia osobitné pokyny uvedené na stránke vyššie.

1. **Nainštalujte Jupyter Notebook**. Budete si musieť [nainštalovať balík Jupyter](https://pypi.org/project/jupyter/).

## Prostredie na tvorbu modelov strojového učenia

Budete používať **zápisníky** na písanie kódu v Pythone a vytváranie modelov strojového učenia. Tento typ súboru je bežným nástrojom dátových vedcov a spoznáte ho podľa prípony `.ipynb`.

Zápisníky sú interaktívnym prostredím, ktoré vývojárom umožňuje písať kód, pridávať poznámky a dokumentovať kód. To je veľmi užitočné pri experimentálnych projektoch alebo projektoch zameraných na výskum.

[![ML pre začiatočníkov – Nastavte si zápisníky Jupyter a začnite vytvárať regresné modely](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátke video s postupom tohto cvičenia.

### Cvičenie – práca so zápisníkom

V tomto priečinku nájdete súbor _notebook.ipynb_.

1. Otvorte _notebook.ipynb_ vo Visual Studio Code.

   Spustí sa server Jupyter s Pythonom 3+. V zápisníku nájdete oblasti, do ktorých môžete pridávať `run`, teda časti kódu. Blok kódu spustíte kliknutím na ikonu, ktorá vyzerá ako tlačidlo prehrávania.

1. Vyberte `md` ikonu a pridajte trochu markdownu a nasledujúci text **# Vitajte vo svojom zápisníku**.

   Potom pridajte kód v Pythone.

1. Napíšte **print('hello notebook')** do bloku kódu.
1. Kliknutím na šípku spustite kód.

   Mali by ste vidieť vypísané vyhlásenie:

    ```output
    hello notebook
    ```

![VS Code s otvoreným zápisníkom](../../../../translated_images/sk/notebook.4a3ee31f396b8832.webp)

Kód môžete prekladať komentármi, aby ste si zápisník sami dokumentovali.

✅ Zamyslite sa na chvíľu nad tým, ako sa líši pracovné prostredie webového vývojára od prostredia dátového vedca.

## Začíname so Scikit-learn

Teraz, keď máte Python nastavený vo svojom lokálnom prostredí a viete pracovať so zápisníkmi Jupyter, poďme sa rovnako dobre oboznámiť so Scikit-learn (vyslovuje sa `sci` ako `science`). Scikit-learn poskytuje [rozsiahle API](https://scikit-learn.org/stable/modules/classes.html#api-ref) ktoré vám pomôže vykonávať úlohy strojového učenia.

Podľa ich [webovej stránky](https://scikit-learn.org/stable/getting_started.html), „Scikit-learn je knižnica strojového učenia s otvoreným zdrojovým kódom, ktorá podporuje učenie s učiteľom aj bez učiteľa. Poskytuje tiež rôzne nástroje na prispôsobovanie modelov, predspracovanie údajov, výber a vyhodnocovanie modelov a mnoho ďalších pomôcok.“

V tomto kurze budete používať Scikit-learn a ďalšie nástroje na vytváranie modelov strojového učenia na riešenie úloh, ktoré nazývame „tradičné strojové učenie“. Zámerne sme vynechali neurónové siete a hlboké učenie, ktorým sa bude podrobnejšie venovať pripravovaný učebný plán „AI pre začiatočníkov“.

Scikit-learn uľahčuje vytváranie modelov a ich vyhodnocovanie na praktické použitie. Zameriava sa najmä na používanie číselných údajov a obsahuje niekoľko pripravených súborov údajov, ktoré možno použiť ako učebné pomôcky. Zahŕňa aj vopred vytvorené modely, ktoré si môžu študenti vyskúšať. Preskúmajme postup načítania pripravených údajov a použitia vstavaného odhadovača na vytvorenie prvého modelu strojového učenia pomocou Scikit-learn a základných údajov.

## Cvičenie – váš prvý zápisník Scikit-learn

> Tento návod vychádza z [príkladu lineárnej regresie](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) na webovej stránke Scikit-learn.


[![ML pre začiatočníkov – váš prvý projekt lineárnej regresie v Pythone](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátke video s postupom tohto cvičenia.

V súbore _notebook.ipynb_ priradenom k tejto lekcii vymažte všetky bunky kliknutím na ikonu koša.

V tejto časti budete pracovať s malou množinou údajov o cukrovke, ktorá je súčasťou Scikit-learn a slúži na vzdelávacie účely. Predstavte si, že chcete otestovať liečbu pacientov s cukrovkou. Modely strojového učenia vám môžu pomôcť určiť, ktorí pacienti by na liečbu reagovali lepšie, a to na základe kombinácií premenných. Aj veľmi základný regresný model môže po vizualizácii odhaliť informácie o premenných, ktoré by vám pomohli usporiadať teoretické klinické skúšania.

✅ Existuje mnoho typov regresných metód a výber závisí od toho, akú odpoveď hľadáte. Ak chcete predpovedať pravdepodobnú výšku človeka v určitom veku, použili by ste lineárnu regresiu, pretože hľadáte **číselnú hodnotu**. Ak chcete zistiť, či sa má určitý druh kuchyne považovať za vegánsky alebo nie, hľadáte **zaradenie do kategórie** a preto by ste použili logistickú regresiu. O logistickej regresii sa dozviete viac neskôr. Zamyslite sa nad otázkami, ktoré môžete položiť o údajoch, a nad tým, ktorá z týchto metód by bola vhodnejšia.

Pustime sa do tejto úlohy.

### Importujte knižnice

Pri tejto úlohe importujeme niekoľko knižníc:

- **matplotlib**. Je to užitočný [nástroj na tvorbu grafov](https://matplotlib.org/) ktorý použijeme na vytvorenie čiarového grafu.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) je užitočná knižnica na spracovanie číselných údajov v Pythone.
- **sklearn**. Ide o knižnicu [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Importujte niekoľko knižníc, ktoré vám pomôžu pri práci.

1. Pridajte importy zadaním nasledujúceho kódu:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Vyššie importujete `matplotlib`, `numpy` a importujete `datasets`, `linear_model` a `model_selection` z `sklearn`. `model_selection` sa používa na rozdelenie údajov na trénovaciu a testovaciu množinu.

### Množina údajov o cukrovke

Vstavaná [množina údajov o cukrovke](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) obsahuje 442 vzoriek údajov o cukrovke a 10 premenných príznakov. Medzi ne patria napríklad:

- age: vek v rokoch
- bmi: index telesnej hmotnosti
- bp: priemerný krvný tlak
- s1 tc: T-bunky (typ bielych krviniek)

✅ Táto množina údajov obsahuje „pohlavie“ ako premennú príznaku dôležitú pre výskum cukrovky. Mnohé medicínske množiny údajov obsahujú tento typ binárnej klasifikácie. Zamyslite sa nad tým, ako môžu takéto kategorizácie vylúčiť určitých ľudí z populácie z možnosti podstúpiť liečbu.

Teraz načítajte údaje X a y.

> 🎓 Nezabudnite, že ide o učenie s učiteľom a potrebujeme pomenovaný cieľ „y“.

V novej bunke kódu načítajte množinu údajov o cukrovke volaním `load_diabetes()`. Vstup `return_X_y=True` označuje, že `X` bude maticou údajov a `y` bude cieľovou premennou regresie.

1. Pridajte príkazy print, ktoré zobrazia tvar matice údajov a jej prvý prvok:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Ako odpoveď dostanete dvojicu. Prvé dve hodnoty dvojice priradíte k premenným `X` a `y` v uvedenom poradí. Ďalšie informácie nájdete [o dvojiciach](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Zamyslite sa nad vzťahom medzi údajmi a cieľovou premennou regresie. Lineárna regresia predpovedá vzťahy medzi príznakom X a cieľovou premennou y. Nájdete v dokumentácii [cieľovú premennú](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) pre množinu údajov o cukrovke? Čo táto množina údajov na základe tohto cieľa znázorňuje?

2. Ďalej vyberte časť tejto množiny údajov, ktorú chcete vykresliť, výberom jej 3. stĺpca. Môžete to urobiť pomocou operátora `:` na výber všetkých riadkov a následným výberom 3. stĺpca pomocou indexu (2). Údaje môžete tiež zmeniť na 2D pole, ako sa vyžaduje pri vykresľovaní, pomocou `reshape(n_rows, n_columns)`. Ak je jeden z parametrov -1, príslušný rozmer sa vypočíta automaticky.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Kedykoľvek si môžete vypísať údaje a skontrolovať ich tvar.

3. Teraz, keď máte údaje pripravené na vykreslenie, môžete zistiť, či vám stroj pomôže nájsť v tejto množine údajov logické rozdelenie čísel. Na tento účel musíte rozdeliť údaje (X) aj cieľovú premennú (y) na testovaciu a trénovaciu množinu. Scikit-learn ponúka jednoduchý spôsob, ako to urobiť; testovacie údaje môžete rozdeliť v určenom bode.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Teraz môžete začať trénovať svoj model! Načítajte model lineárnej regresie a natrénujte ho pomocou trénovacích množín X a y, pričom použite `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` je funkcia, ktorú nájdete v mnohých knižniciach strojového učenia, napríklad v TensorFlow

5. Potom vytvorte predikciu pomocou testovacích údajov a funkcie `predict()`. Pomocou nej vykreslíte čiaru medzi skupinami údajov

    ```python
    y_pred = model.predict(X_test)
    ```

6. Teraz je čas zobraziť údaje v grafe. Matplotlib je na túto úlohu veľmi užitočný nástroj. Vytvorte bodový graf všetkých testovacích údajov X a y a pomocou predikcie vykreslite čiaru na najvhodnejšom mieste medzi skupinami údajov modelu.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![bodový graf zobrazujúci dátové body o cukrovke](../../../../translated_images/sk/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Zamyslite sa nad tým, čo sa tu deje. Cez množstvo malých dátových bodov vedie rovná čiara, ale čo presne robí? Vidíte, ako by ste pomocou tejto čiary mohli predpovedať, kam by mal na osi y grafu patriť nový, dosiaľ neznámy dátový bod? Skúste vlastnými slovami opísať praktické využitie tohto modelu.

Blahoželáme, vytvorili ste svoj prvý model lineárnej regresie, pomocou neho ste vytvorili predikciu a zobrazili ju v grafe!

---
## 🚀 Výzva

Vykreslite inú premennú z tejto množiny údajov. Pomôcka: upravte tento riadok: `X = X[:,2]`. Čo môžete zistiť o priebehu cukrovky ako ochorenia na základe cieľovej premennej tejto množiny údajov?
## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Opakovanie a samostatné štúdium

V tomto návode ste pracovali s jednoduchou lineárnou regresiou, nie s jednorozmernou ani viacnásobnou lineárnou regresiou. Prečítajte si niečo o rozdieloch medzi týmito metódami alebo si pozrite [toto video](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Prečítajte si viac o koncepte regresie a zamyslite sa nad tým, na aké otázky možno touto technikou odpovedať. Využite tento [tutoriál](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) na prehĺbenie svojich vedomostí.

## Zadanie

[Iná množina údajov](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->