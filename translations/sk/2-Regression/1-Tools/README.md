# Začíname s Pythonom a Scikit-learn pre regresné modely

![Prehľad regresie v sketchnote](../../../../translated_images/sk/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote od [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Táto lekcia je dostupná v jazyku R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Úvod

V týchto štyroch lekciách zistíte, ako vytvárať regresné modely. Čoskoro si povieme, na čo slúžia. Skôr než sa do toho pustíte, uistite sa, že máte pripravené správne nástroje!

V tejto lekcii sa naučíte:

- Nastaviť počítač na lokálne úlohy strojového učenia.
- Pracovať s Jupyter Notebookmi.
- Používať Scikit-learn vrátane jeho inštalácie.
- Preskúmať lineárnu regresiu prostredníctvom praktického cvičenia.

## Inštalácia a konfigurácia

[![ML pre začiatočníkov – Pripravte si nástroje na tvorbu modelov strojového učenia](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátke video, v ktorom si nastavíte počítač na strojové učenie.

1. **Nainštalujte Python**. Uistite sa, že máte v počítači nainštalovaný [Python](https://www.python.org/downloads/) . Python budete používať pri mnohých úlohách dátovej vedy a strojového učenia. Väčšina počítačových systémov už obsahuje inštaláciu Pythonu. Podrobný návod na nastavenie nájdete v [návode na Python pre Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Niektoré použitia Pythonu však vyžadujú jednu verziu softvéru, iné zase inú. Preto je užitočné pracovať vo [virtuálnom prostredí](https://docs.python.org/3/library/venv.html).

2. **Nainštalujte Visual Studio Code**. Uistite sa, že máte v počítači nainštalovaný Visual Studio Code. Postupujte podľa týchto pokynov a [nainštalujte Visual Studio Code](https://code.visualstudio.com/) v rámci základnej inštalácie. V tomto kurze budete používať Python vo Visual Studio Code, preto sa možno budete chcieť naučiť, ako [používať Python vo Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Získajte istotu pri práci s Pythonom a prejdite si túto zbierku [vzdelávacích modulov](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Nastavenie Pythonu vo Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Kliknutím na obrázok vyššie si pozrite video o používaní Pythonu vo VS Code.

3. **Nainštalujte Scikit-learn**, podľa [týchto pokynov](https://scikit-learn.org/stable/install.html). Keďže musíte používať Python 3, odporúčame vám použiť virtuálne prostredie. Ak túto knižnicu inštalujete na počítač Mac s čipom M1, na stránke odkazovanej vyššie nájdete špeciálne pokyny.

1. **Nainštalujte Jupyter Notebook**. Budete si musieť [nainštalovať balík Jupyter](https://pypi.org/project/jupyter/).

## Prostredie na tvorbu modelov strojového učenia

Budete používať **notebooky** na vývoj kódu v Pythone a tvorbu modelov strojového učenia. Tento typ súboru je bežným nástrojom dátových vedcov a rozpoznáte ho podľa prípony `.ipynb`.

Notebooky sú interaktívne prostredie, ktoré vývojárom umožňuje písať kód, pridávať k nemu poznámky a dokumentáciu. To je veľmi užitočné pri experimentálnych alebo výskumne orientovaných projektoch.

[![ML pre začiatočníkov – Nastavte si Jupyter Notebooky a začnite vytvárať regresné modely](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátke video, ktoré vás prevedie týmto cvičením.

### Cvičenie – práca s notebookom

V tomto priečinku nájdete súbor _notebook.ipynb_.

1. Otvorte _notebook.ipynb_ vo Visual Studio Code.

   Spustí sa server Jupyter s Pythonom verzie 3 alebo novším. V notebooku nájdete oblasti, do ktorých môžete písať `run`, teda časti kódu. Blok kódu spustíte výberom ikony, ktorá vyzerá ako tlačidlo prehrávania.

1. Vyberte `md` ikonu a pridajte trochu Markdownu s nasledujúcim textom **# Vitajte vo svojom notebooku**.

   Potom pridajte kód v Pythone.

1. Napíšte **print('hello notebook')** do bloku kódu.
1. Výberom šípky spustite kód.

   Mali by ste vidieť vypísaný príkaz:

    ```output
    hello notebook
    ```

![VS Code s otvoreným notebookom](../../../../translated_images/sk/notebook.4a3ee31f396b8832.webp)

Kód môžete prekladať komentármi, aby ste si notebook sami zdokumentovali.

✅ Zamyslite sa na chvíľu nad tým, ako sa pracovné prostredie webového vývojára líši od pracovného prostredia dátového vedca.

## Začíname pracovať so Scikit-learn

Teraz, keď máte Python nastavený v lokálnom prostredí a viete pracovať s Jupyter Notebookmi, poďme sa rovnako dobre oboznámiť aj so Scikit-learn (vyslovuje sa `sci` ako `science`). Scikit-learn poskytuje [rozsiahle API](https://scikit-learn.org/stable/modules/classes.html#api-ref) na vykonávanie úloh strojového učenia.

Podľa ich [webovej stránky](https://scikit-learn.org/stable/getting_started.html): „Scikit-learn je open source knižnica strojového učenia, ktorá podporuje učenie s učiteľom aj bez učiteľa. Poskytuje tiež rôzne nástroje na prispôsobovanie modelov, predspracovanie údajov, výber a vyhodnocovanie modelov a mnohé ďalšie funkcie.“

V tomto kurze budete používať Scikit-learn a ďalšie nástroje na tvorbu modelov strojového učenia na úlohy, ktoré nazývame „tradičné strojové učenie“. Zámerne sme vynechali neurónové siete a hlboké učenie, ktorým sa podrobnejšie venuje náš pripravovaný učebný plán „AI pre začiatočníkov“.

Scikit-learn uľahčuje tvorbu modelov a ich vyhodnocovanie. Zameriava sa predovšetkým na prácu s číselnými údajmi a obsahuje niekoľko pripravených súborov údajov, ktoré možno použiť na učenie. Zahŕňa aj vopred vytvorené modely, ktoré si študenti môžu vyskúšať. Preskúmajme, ako načítať zabalené údaje a pomocou vstavaného odhadovača vytvoriť prvý model strojového učenia v Scikit-learn s jednoduchými údajmi.

## Cvičenie – váš prvý notebook Scikit-learn

> Tento návod vychádza z [príkladu lineárnej regresie](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) na webovej stránke Scikit-learn.


[![ML pre začiatočníkov – Váš prvý projekt lineárnej regresie v Pythone](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátke video, ktoré vás prevedie týmto cvičením.

V súbore _notebook.ipynb_ priradenom k tejto lekcii odstráňte všetky bunky kliknutím na ikonu „odpadkového koša“.

V tejto časti budete pracovať s malým súborom údajov o cukrovke, ktorý je súčasťou Scikit-learn a slúži na učenie. Predstavte si, že chcete otestovať liečbu pacientov s cukrovkou. Modely strojového učenia vám môžu pomôcť určiť, ktorí pacienti by na liečbu reagovali lepšie, a to na základe kombinácie premenných. Aj veľmi jednoduchý regresný model môže po vizualizácii odhaliť informácie o premenných, ktoré by vám pomohli usporiadať teoretické klinické skúšky.

✅ Existuje mnoho druhov regresných metód a výber závisí od toho, akú odpoveď hľadáte. Ak chcete predpovedať približnú výšku osoby v danom veku, použili by ste lineárnu regresiu, pretože hľadáte **číselnú hodnotu**. . Ak chcete zistiť, či sa má určitý typ kuchyne považovať za vegánsky alebo nie, hľadáte **priradenie kategórie** , preto by ste použili logistickú regresiu. Viac sa o logistickej regresii dozviete neskôr. Zamyslite sa nad otázkami, ktoré môžete položiť na základe údajov, a nad tým, ktorá z týchto metód by bola vhodnejšia.

Začnime s touto úlohou.

### Importovanie knižníc

V tejto úlohe importujeme niekoľko knižníc:

- **matplotlib**. Je to užitočný [nástroj na vykresľovanie grafov](https://matplotlib.org/) a použijeme ho na vytvorenie čiarového grafu.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) je užitočná knižnica na prácu s číselnými údajmi v Pythone.
- **sklearn**. Ide o knižnicu [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Importujte niekoľko knižníc, ktoré vám pomôžu pri práci.

1. Pridajte importy zadaním nasledujúceho kódu:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Vyššie importujete `matplotlib`, `numpy` a importujete `datasets`, `linear_model` a `model_selection` z `sklearn`. `model_selection` sa používa na rozdelenie údajov na tréningové a testovacie množiny.

### Súbor údajov o cukrovke

Vstavaný [súbor údajov o cukrovke](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) obsahuje 442 vzoriek údajov o cukrovke s 10 príznakovými premennými, medzi ktoré patria napríklad:

- age: vek v rokoch
- bmi: index telesnej hmotnosti
- bp: priemerný krvný tlak
- s1 tc: T-bunky (typ bielych krviniek)

✅ Tento súbor údajov obsahuje „pohlavie“ ako príznakovú premennú dôležitú pre výskum cukrovky. Mnohé medicínske súbory údajov zahŕňajú tento typ binárnej klasifikácie. Zamyslite sa nad tým, ako môžu takéto kategorizácie vylúčiť určité skupiny obyvateľstva z liečby.

Teraz načítajte údaje X a y.

> 🎓 Nezabudnite, že ide o učenie s učiteľom a potrebujeme pomenovaný cieľ „y“.

V novej bunke kódu načítajte súbor údajov o cukrovke volaním `load_diabetes()`. Vstup `return_X_y=True` označuje, že `X` bude matica údajov a `y` bude regresný cieľ.

1. Pridajte niekoľko príkazov print, ktoré zobrazia tvar matice údajov a jej prvý prvok:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Výsledkom, ktorý dostanete, je n-tica. Prvé dve hodnoty n-tice priraďujete k `X` a `y` v uvedenom poradí. Viac sa dozviete [o n-ticiach](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Zamyslite sa nad vzťahom medzi údajmi a regresným cieľom. Lineárna regresia predpovedá vzťahy medzi príznakom X a cieľovou premennou y. Dokážete v dokumentácii nájsť [cieľovú hodnotu](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) pre súbor údajov o cukrovke? Čo tento súbor údajov ukazuje vzhľadom na túto cieľovú hodnotu?

2. Ďalej vyberte časť tohto súboru údajov, ktorú vykreslíte, a to výberom tretieho stĺpca. Urobíte to pomocou operátora `:` na výber všetkých riadkov a potom výberom tretieho stĺpca pomocou indexu (2). Údaje môžete tiež zmeniť na 2D pole – potrebné na vykreslenie – pomocou `reshape(n_rows, n_columns)`. Ak je jeden z parametrov -1, príslušný rozmer sa vypočíta automaticky.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Kedykoľvek si môžete vypísať údaje a skontrolovať ich tvar.

3. Teraz, keď máte údaje pripravené na vykreslenie, môžete zistiť, či stroj dokáže nájsť logické rozdelenie čísel v tomto súbore údajov. Na to musíte rozdeliť údaje (X) aj cieľ (y) na testovaciu a tréningovú množinu. Scikit-learn na to ponúka jednoduchý spôsob; testovacie údaje môžete rozdeliť v zadanom bode.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Teraz môžete natrénovať svoj model! Načítajte model lineárnej regresie a natrénujte ho pomocou tréningových množín X a y s použitím `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` je funkcia, s ktorou sa stretnete v mnohých knižniciach strojového učenia, napríklad v TensorFlow

5. Potom vytvorte predikciu pomocou testovacích údajov a funkcie `predict()`. Použijete ju na vykreslenie čiary medzi skupinami údajov

    ```python
    y_pred = model.predict(X_test)
    ```

6. Teraz je čas zobraziť údaje v grafe. Matplotlib je na túto úlohu veľmi užitočný nástroj. Vytvorte bodový graf všetkých testovacích údajov X a y a pomocou predikcie nakreslite čiaru na najvhodnejšom mieste medzi skupinami údajov modelu.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![bodový graf zobrazujúci dátové body týkajúce sa cukrovky](../../../../translated_images/sk/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Zamyslite sa nad tým, čo sa tu deje. Cez množstvo malých dátových bodov prechádza priamka, ale čo presne robí? Vidíte, ako by ste túto čiaru mohli použiť na predpovedanie toho, kam by nový, dosiaľ nevidený dátový bod zapadol vzhľadom na os y grafu? Skúste vlastnými slovami opísať praktické využitie tohto modelu.

Gratulujeme, vytvorili ste svoj prvý model lineárnej regresie, pomocou neho ste vytvorili predikciu a zobrazili ju v grafe!

---
## 🚀Výzva

Vykreslite inú premennú z tohto súboru údajov. Pomôcka: upravte tento riadok: `X = X[:,2]`. Čo môžete na základe cieľovej hodnoty tohto súboru údajov zistiť o priebehu cukrovky?
## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Opakovanie a samoštúdium

V tomto návode ste pracovali s jednoduchou lineárnou regresiou, nie s jednorozmernou alebo viacnásobnou lineárnou regresiou. Prečítajte si niečo o rozdieloch medzi týmito metódami alebo si pozrite [toto video](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Prečítajte si viac o koncepte regresie a zamyslite sa nad tým, na aké otázky možno touto technikou odpovedať. Prejdite si tento [návod](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) a prehĺbte si svoje porozumenie.

## Zadanie

[Iný súbor údajov](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->