# Začínáme s Pythonem a Scikit-learnem pro regresní modely

![Shrnutí regresí ve sketchnotě](../../../../translated_images/cs/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote od [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Tato lekce je dostupná v R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Úvod

V těchto čtyřech lekcích zjistíte, jak vytvářet regresní modely. Brzy si vysvětlíme, k čemu slouží. Než se do toho ale pustíte, ujistěte se, že máte k dispozici správné nástroje, abyste mohli začít!

V této lekci se naučíte:

- Nakonfigurovat počítač pro úlohy strojového učení v lokálním prostředí.
- Pracovat s Jupyter Notebooks.
- Používat Scikit-learn včetně jeho instalace.
- Prozkoumat lineární regresi pomocí praktického cvičení.

## Instalace a konfigurace

[![Strojové učení pro začátečníky – připravte si nástroje pro vytváření modelů strojového učení](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Kliknutím na obrázek výše si přehrajete krátké video, které vás provede konfigurací počítače pro strojové učení.

1. **Nainstalujte Python**. Ujistěte se, že [Python](https://www.python.org/downloads/) je na vašem počítači nainstalován. Python budete používat při mnoha úlohách datové vědy a strojového učení. Většina počítačových systémů už instalaci Pythonu obsahuje. K dispozici jsou také užitečné [balíčky Pythonu pro programování](https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott) které některým uživatelům usnadňují nastavení.

   Některá použití Pythonu však vyžadují jednu verzi softwaru, zatímco jiná jinou. Proto je užitečné pracovat ve [virtuálním prostředí](https://docs.python.org/3/library/venv.html).

2. **Nainstalujte Visual Studio Code**. Ujistěte se, že máte v počítači nainstalovaný Visual Studio Code. Podle těchto pokynů [nainstalujte Visual Studio Code](https://code.visualstudio.com/) pro základní instalaci. V tomto kurzu budete používat Python ve Visual Studio Code, takže si možná budete chtít osvěžit, jak [nakonfigurovat Visual Studio Code](https://docs.microsoft.com/learn/modules/python-install-vscode?WT.mc_id=academic-77952-leestott) pro vývoj v Pythonu.

   > Seznamte se s Pythonem pomocí této série [výukových modulů](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Nastavení Pythonu ve Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Kliknutím na obrázek výše si přehrajete video o používání Pythonu ve VS Code.

3. **Nainstalujte Scikit-learn**, podle [těchto pokynů](https://scikit-learn.org/stable/install.html). Protože je potřeba používat Python 3, doporučujeme použít virtuální prostředí. Upozorňujeme, že pokud tuto knihovnu instalujete na Macu s čipem M1, na stránce uvedené výše najdete zvláštní pokyny.

1. **Nainstalujte Jupyter Notebook**. Budete muset [nainstalovat balíček Jupyter](https://pypi.org/project/jupyter/).

## Vaše prostředí pro tvorbu modelů strojového učení

Budete používat **sešity** k vývoji kódu v Pythonu a vytváření modelů strojového učení. Tento typ souboru je běžným nástrojem datových vědců a poznáte ho podle přípony `.ipynb`.

Sešity jsou interaktivním prostředím, které vývojářům umožňuje psát kód, přidávat poznámky a dokumentovat jej. To se hodí zejména u experimentálních projektů nebo projektů zaměřených na výzkum.

[![Strojové učení pro začátečníky – nastavte si Jupyter Notebooks a začněte vytvářet regresní modely](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Kliknutím na obrázek výše si přehrajete krátké video, které vás provede tímto cvičením.

### Cvičení – práce se sešitem

V této složce najdete soubor _notebook.ipynb_.

1. Otevřete _notebook.ipynb_ ve Visual Studio Code.

   Spustí se server Jupyter s Pythonem 3 nebo novějším. V sešitu najdete oblasti, do kterých můžete `run`, tedy části kódu. Blok kódu spustíte výběrem ikony připomínající tlačítko přehrávání.

1. Vyberte `md` ikonu a přidejte trochu textu v Markdownu, například následující text **# Vítejte ve svém sešitu**.

   Dále přidejte nějaký kód v Pythonu.

1. Zadejte **print('hello notebook')** do bloku kódu.
1. Vyberte šipku a spusťte kód.

   Měli byste vidět vypsaný text:

    ```output
    hello notebook
    ```

![VS Code s otevřeným sešitem](../../../../translated_images/cs/notebook.4a3ee31f396b8832.webp)

Kód můžete prokládat komentáři, abyste si sešit zdokumentovali.

✅ Zamyslete se na chvíli, jak se liší pracovní prostředí webového vývojáře od prostředí datového vědce.

## Začínáme se Scikit-learnem

Teď, když máte Python nastavený v lokálním prostředí a umíte pracovat s Jupyter Notebooks, pojďme se stejně dobře seznámit i se Scikit-learnem (vyslovte `sci` jako `science`). Scikit-learn nabízí [rozsáhlé API](https://scikit-learn.org/stable/modules/classes.html#api-ref) které vám pomůže provádět úlohy strojového učení.

Podle jejich [webu](https://scikit-learn.org/stable/getting_started.html): „Scikit-learn je knihovna pro strojové učení s otevřeným zdrojovým kódem, která podporuje učení s učitelem i bez učitele. Nabízí také různé nástroje pro přizpůsobení modelů, předzpracování dat, výběr a vyhodnocování modelů a mnoho dalších užitečných funkcí.“

V tomto kurzu budete pomocí Scikit-learnu a dalších nástrojů vytvářet modely strojového učení pro úlohy označované jako „tradiční strojové učení“. Záměrně jsme vynechali neuronové sítě a hluboké učení, kterým se lépe věnuje náš připravovaný učební plán „AI pro začátečníky“.

Scikit-learn usnadňuje vytváření modelů a jejich vyhodnocování pro další použití. Zaměřuje se především na práci s číselnými daty a obsahuje několik připravených datových sad, které lze použít jako výukové nástroje. Součástí jsou také předpřipravené modely, které si mohou studenti vyzkoušet. Prozkoumejme načtení předpřipravených dat a použití vestavěného odhadovače k vytvoření vašeho prvního modelu strojového učení pomocí Scikit-learnu a základních dat.

## Cvičení – váš první sešit Scikit-learn

> Tento návod vychází z [příkladu lineární regrese](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) na webu Scikit-learn.


[![Strojové učení pro začátečníky – váš první projekt lineární regrese v Pythonu](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Kliknutím na obrázek výše si přehrajete krátké video, které vás provede tímto cvičením.

V souboru _notebook.ipynb_ přidruženém k této lekci odstraňte všechny buňky kliknutím na ikonu „koše“.

V této části budete pracovat s malou datovou sadou o cukrovce, která je součástí Scikit-learnu a slouží k výukovým účelům. Představte si, že chcete otestovat léčbu pacientů s cukrovkou. Modely strojového učení vám mohou pomoci určit, kteří pacienti by na léčbu reagovali lépe, a to na základě kombinací různých proměnných. I velmi základní regresní model může po vizualizaci ukázat informace o proměnných, které by vám pomohly uspořádat teoretické klinické studie.

✅ Existuje mnoho typů regresních metod a výběr závisí na tom, jakou odpověď hledáte. Pokud chcete předpovědět pravděpodobnou výšku člověka daného věku, použijete lineární regresi, protože hledáte **číselnou hodnotu**. Pokud chcete zjistit, zda lze určitý druh kuchyně považovat za veganský, hledáte **přiřazení kategorie** a použijete logistickou regresi. O logistické regresi se dozvíte více později. Zamyslete se nad otázkami, které můžete položit datům, a nad tím, která z těchto metod by byla vhodnější.

Pusťme se do toho.

### Import knihoven

Pro tento úkol naimportujeme několik knihoven:

- **matplotlib**. Je to užitečný [nástroj pro vykreslování grafů](https://matplotlib.org/) který použijeme k vytvoření spojnicového grafu.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) je užitečná knihovna pro práci s číselnými daty v Pythonu.
- **sklearn**. Jde o knihovnu [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Naimportujte několik knihoven, které vám pomohou s úkoly.

1. Přidejte importy zadáním následujícího kódu:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Výše importujete `matplotlib`, `numpy` a importujete `datasets`, `linear_model` a `model_selection` z `sklearn`. `model_selection` se používá k rozdělení dat na trénovací a testovací sady.

### Datová sada o cukrovce

Vestavěná [datová sada o cukrovce](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) obsahuje 442 vzorků dat o cukrovce s 10 příznakovými proměnnými, mezi nimiž jsou například:

- age: věk v letech
- bmi: index tělesné hmotnosti
- bp: průměrný krevní tlak
- s1 tc: T-lymfocyty (druh bílých krvinek)

✅ Tato datová sada obsahuje proměnnou „sex“, která je důležitým příznakem pro výzkum cukrovky. Mnoho lékařských datových sad obsahuje tento typ binární klasifikace. Zamyslete se nad tím, jak by kategorizace tohoto typu mohla některé části populace vyloučit z léčby.

Nyní načtěte data X a y.

> 🎓 Pamatujte, že jde o učení s učitelem a potřebujeme pojmenovaný cílový údaj „y“.

V nové buňce kódu načtěte datovou sadu o cukrovce voláním `load_diabetes()`. Vstup `return_X_y=True` označuje, že `X` bude datovou maticí a `y` bude cílovou proměnnou regrese.

1. Přidejte několik příkazů print, které zobrazí tvar datové matice a její první prvek:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Jako výsledek získáte n-tici. První dvě hodnoty n-tice přiřazujete proměnným `X` a `y` v tomto pořadí. Další informace najdete [o n-ticích](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Zamyslete se nad vztahem mezi daty a cílovou proměnnou regrese. Lineární regrese předpovídá vztahy mezi příznakem X a cílovou proměnnou y. Dokážete v dokumentaci najít [cílovou proměnnou](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) datové sady o cukrovce? Co tato datová sada ukazuje, když vezmeme v úvahu tuto cílovou proměnnou?

2. Dále vyberte část této datové sady, kterou vykreslíte, a to tak, že zvolíte její 3. sloupec. Můžete to udělat pomocí operátoru `:` pro výběr všech řádků a potom vybrat 3. sloupec pomocí indexu (2). Data můžete také přetvořit na 2D pole – jak je potřeba pro vykreslování – pomocí `reshape(n_rows, n_columns)`. Pokud je některý z parametrů -1, příslušná dimenze se vypočítá automaticky.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Kdykoli můžete data vypsat a zkontrolovat jejich tvar.

3. Teď, když máte data připravená k vykreslení, můžete zjistit, zda stroj dokáže určit logické rozdělení čísel v této datové sadě. K tomu je potřeba rozdělit data (X) i cílovou proměnnou (y) na testovací a trénovací sady. Scikit-learn nabízí jednoduchý způsob, jak to provést; testovací data můžete rozdělit v určeném bodě.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Teď můžete svůj model natrénovat! Načtěte model lineární regrese a natrénujte ho pomocí trénovacích sad X a y s použitím `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` je funkce, se kterou se setkáte v mnoha knihovnách strojového učení, například v TensorFlow

5. Potom vytvořte předpověď pomocí testovacích dat a funkce `predict()`. Ta se použije k vykreslení přímky mezi skupinami dat

    ```python
    y_pred = model.predict(X_test)
    ```

6. Teď je čas zobrazit data v grafu. Matplotlib je pro tento úkol velmi užitečný nástroj. Vytvořte bodový graf všech testovacích dat X a y a pomocí předpovědi vykreslete přímku na nejvhodnějším místě, mezi skupinami dat modelu.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![bodový graf zobrazující datové body související s cukrovkou](../../../../translated_images/cs/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Zamyslete se nad tím, co se tu děje. Mnoha malými datovými body prochází přímka, ale co přesně dělá? Vidíte, jak byste tuto přímku mohli použít k předpovědi, kam by v grafu vzhledem k ose y patřil nový, dosud neviděný datový bod? Zkuste vlastními slovy popsat praktické využití tohoto modelu.

Gratulujeme, vytvořili jste svůj první model lineární regrese, pomocí něj předpověď a zobrazili ji v grafu!

---
## 🚀Výzva

Vykreslete jinou proměnnou z této datové sady. Nápověda: upravte tento řádek: `X = X[:,2]`. Co můžete na základě cílové proměnné této datové sady zjistit o průběhu cukrovky jako onemocnění?
## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Opakování a samostudium

V tomto návodu jste pracovali s jednoduchou lineární regresí, nikoli s jednorozměrnou nebo vícenásobnou lineární regresí. Přečtěte si něco o rozdílech mezi těmito metodami nebo se podívejte na [toto video](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Přečtěte si více o konceptu regrese a zamyslete se nad tím, na jaké druhy otázek lze touto technikou odpovědět. Projděte si tento [návod](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) a prohlubte své porozumění.

## Zadání

[Jiná datová sada](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->