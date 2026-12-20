# Klasifikátory kuchýň 1

V tejto lekcii použijete množinu údajov, ktorú ste si uložili v minulej lekcii. Obsahuje čisté, nevyvážené údaje o kuchyniach.

Túto množinu údajov použijete s rôznymi klasifikátormi na _predpovedanie národnej kuchyne na základe skupiny ingrediencií_. Pritom sa dozviete viac o niektorých spôsoboch, ako možno algoritmy využiť na klasifikačné úlohy.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Príprava

Za predpokladu, že ste dokončili [Lekciu 1](../1-Introduction/README.md), uistite sa, že _vyčistený_cuisines.csv_ súbor sa nachádza v koreňovom `/data` priečinku týchto štyroch lekcií.

## Cvičenie – predpovedanie národnej kuchyne

1. Pracujte v priečinku _notebook.ipynb_ tejto lekcie a importujte tento súbor spolu s knižnicou Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Údaje vyzerajú takto:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Teraz importujte niekoľko ďalších knižníc:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Rozdeľte súradnice X a y do dvoch dátových rámcov na trénovanie. `cuisine` môže tvoriť dátový rámec so štítkami:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Bude to vyzerať takto:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Odstráňte stĺpec `Unnamed: 0` a stĺpec `cuisine` a nazvite ho `drop()`. Zvyšok údajov uložte ako trénovateľné príznaky:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Vaše príznaky vyzerajú takto:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Teraz ste pripravení trénovať svoj model!

## Výber klasifikátora

Teraz, keď sú vaše údaje čisté a pripravené na trénovanie, musíte sa rozhodnúť, ktorý algoritmus na túto úlohu použijete. 

Scikit-learn zaraďuje klasifikáciu pod učenie s učiteľom a v tejto kategórii nájdete mnoho spôsobov klasifikácie. [Táto rozmanitosť](https://scikit-learn.org/stable/supervised_learning.html) môže na prvý pohľad pôsobiť mätúco. Všetky nasledujúce metódy zahŕňajú klasifikačné techniky:

- Lineárne modely
- Metódy podporných vektorov
- Stochastický gradientný zostup
- Metódy najbližších susedov
- Gaussovské procesy
- Rozhodovacie stromy
- Ensemble metódy (hlasovací klasifikátor)
- Algoritmy pre viac tried a viac výstupov (klasifikácia viacerých tried a viacerých štítkov, klasifikácia viacerých tried a viacerých výstupov)

> Na klasifikáciu údajov môžete použiť aj [neurónové siete](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), ale to presahuje rámec tejto lekcie.

### Ktorý klasifikátor zvoliť?

Ktorý klasifikátor by ste si teda mali vybrať? Často je dobrým spôsobom testovania vyskúšať ich niekoľko a hľadať dobrý výsledok. Scikit-learn ponúka [porovnanie vedľa seba](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) na vytvorenej množine údajov, v ktorom sa porovnávajú KNeighbors, SVC dvoma spôsobmi, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB a QuadraticDiscrinationAnalysis a výsledky sa zobrazujú vo vizuálnej podobe: 

![porovnanie klasifikátorov](../../../../translated_images/sk/comparison.edfab56193a85e7f.webp)
> Grafy vytvorené v dokumentácii Scikit-learn

> AutoML tento problém elegantne rieši spustením týchto porovnaní v cloude, vďaka čomu si môžete vybrať najlepší algoritmus pre svoje údaje. Vyskúšajte ho [tu](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Lepší prístup

Lepším prístupom než náhodné hádanie je riadiť sa odporúčaniami v tomto dokumente, ktorý si môžete stiahnuť: [ťahák k ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Zistíme tu, že pri našom probléme s viacerými triedami máme niekoľko možností:

![ťahák pre problémy s viacerými triedami](../../../../translated_images/sk/cheatsheet.07a475ea444d2223.webp)
> Časť ťaháka k algoritmom od Microsoftu, ktorá opisuje možnosti klasifikácie viacerých tried

✅ Stiahnite si tento ťahák, vytlačte ho a zaveste si ho na stenu!

### Úvaha

Skúsme zistiť, či dokážeme na základe dostupných obmedzení zvážiť rôzne prístupy:

- **Neurónové siete sú príliš náročné**. Vzhľadom na to, že naša množina údajov je čistá, ale malá, a že trénovanie spúšťame lokálne v notebookoch, sú neurónové siete na túto úlohu príliš náročné.
- **Klasifikátor pre dve triedy potrebuje stratégiu pre viac tried**. Môžeme použiť prístup jeden proti všetkým a natrénovať binárny klasifikátor pre každú kuchyňu v porovnaní so všetkými ostatnými.
- **Rozhodovací strom alebo logistická regresia by mohli fungovať**. Pre údaje s viacerými triedami by mohol fungovať rozhodovací strom alebo logistická regresia. 
- **Rozhodovacie stromy s posilňovaním pre viac tried riešia iný problém**. Rozhodovací strom s posilňovaním pre viac tried sa najviac hodí na neparametrické úlohy, napríklad na vytváranie zoradení, takže pre nás nie je užitočný.

### Používanie Scikit-learn 

Na analýzu našich údajov použijeme Scikit-learn. V Scikit-learn však existuje mnoho spôsobov použitia logistickej regresie. Pozrite si [parametre, ktoré treba zadať](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Musíme zvoliť stratégiu pre viac tried a parameter `solver` keď požiadame Scikit-learn o vykonanie logistickej regresie. Solver určuje, ktorý algoritmus sa použije na prispôsobenie modelu. Parameter `multi_class` bol v Scikit-learn 1.5 označený ako zastaraný a odvtedy bol odstránený, preto použijeme `OneVsRestClassifier` na explicitný výber stratégie jeden proti všetkým.

Podľa dokumentácie tréningový algoritmus v prípade viacerých tried:

- **Používa prístup jeden proti všetkým (OvR) schému** keď `LogisticRegression` je obalený v [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Týmto sa natrénuje jeden binárny klasifikátor pre každú triedu a môžeme použiť solver `liblinear` , ktorý podporuje iba binárnu klasifikáciu.
- **Používa stratu multinomickej krížovej entropie** keď `LogisticRegression` sa používa priamo so solverom, ktorý podporuje klasifikáciu viacerých tried, napríklad `lbfgs`, `sag`, `saga`, alebo `newton-cg`.

> 🎓 „Schéma“ tu môže byť buď „ovr“ (jeden proti všetkým) alebo „multinomial“. Keďže logistická regresia je v skutočnosti navrhnutá na podporu binárnej klasifikácie, tieto schémy jej umožňujú lepšie zvládať úlohy klasifikácie viacerých tried. [zdroj](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Solver“ je definovaný ako „algoritmus, ktorý sa má použiť pri optimalizačnom probléme“. [zdroj](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn ponúka túto tabuľku, ktorá vysvetľuje, ako si solvery poradia s rôznymi problémami vyplývajúcimi z rôznych typov dátových štruktúr:

![solvery](../../../../translated_images/sk/solvers.5fc648618529e627.webp)

## Cvičenie – rozdelenie údajov

Pri prvom pokuse o trénovanie sa môžeme zamerať na logistickú regresiu, pretože ste sa o nej nedávno učili v predchádzajúcej lekcii.
Rozdeľte údaje na tréningovú a testovaciu skupinu pomocou `train_test_split()`, pričom zachovajte pomery tried pomocou `stratify`. Potom použite SMOTE iba na tréningových údajoch:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Testovaciu množinu nikdy nevzorkujte opakovane: mala by obsahovať iba pôvodné recepty s ich prirodzeným rozdelením tried. Použitie SMOTE pred rozdelením spôsobuje únik informácií medzi tréningovou a testovacou množinou a môže nadhodnotiť skóre vyhodnotenia.

## Cvičenie – použitie logistickej regresie

Keďže používate prípad s viacerými triedami, musíte si zvoliť, ktorú _schému_ použijete a ktorý _solver_ nastavíte. Obaľte LogisticRegression do OneVsRestClassifier a na trénovanie použite solver **liblinear** .

1. Vytvorte logistickú regresiu typu jeden proti všetkým a nastavte solver na `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Vyskúšajte iný solver, napríklad `lbfgs`, ktorý je často nastavený ako predvolený.

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Tento model si môžete pozrieť v akcii tak, že otestujete jeden riadok údajov (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Zobrazí sa výsledok:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Skúste iné číslo riadka a skontrolujte výsledky

1. Ak chcete ísť viac do hĺbky, môžete skontrolovať presnosť tejto predikcie:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Zobrazí sa výsledok – model najviac tipuje kórejskú kuchyňu s vysokou pravdepodobnosťou:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Viac podrobností získate výpisom správy o klasifikácii, ako ste to urobili v lekciách o regresii:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | presnosť | úplnosť | skóre F1 | počet prípadov |
    | ------------ | --------- | ------ | -------- | ------- |
    | čínska      | 0.72      | 0.71   | 0.72     | 133     |
    | indická       | 0.92      | 0.95   | 0.94     | 179     |
    | japonská     | 0.62      | 0.68   | 0.65     | 96      |
    | kórejská       | 0.85      | 0.77   | 0.81     | 240     |
    | thajská         | 0.70      | 0.77   | 0.73     | 87      |
    | presnosť     |           |        | 0.79     | 735     |
    | makropriemer    | 0.76      | 0.78   | 0.77     | 735     |
    | vážený priemer | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Výzva

V tejto lekcii ste použili vyčistené údaje na zostavenie modelu strojového učenia, ktorý dokáže predpovedať národnú kuchyňu na základe zoznamu ingrediencií. Nájdite si čas a prezrite si množstvo možností, ktoré Scikit-learn ponúka na klasifikáciu údajov. Preskúmajte podrobnejšie pojem „solver“, aby ste pochopili, čo sa deje na pozadí.

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Zopakujte si učivo a samostatne študujte

Preniknite trochu hlbšie do matematiky logistickej regresie v [tejto lekcii](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Zadanie 

[Preštudujte si riešiče](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->