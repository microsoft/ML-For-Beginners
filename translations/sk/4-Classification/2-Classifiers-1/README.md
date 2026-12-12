# Klasifikátory kuchýň 1

V tejto lekcii použijete množinu údajov, ktorú ste si uložili v minulej lekcii a ktorá obsahuje čisté, nevyvážené údaje o kuchyniach.

Túto množinu údajov použijete s rôznymi klasifikátormi na _predpovedanie národnej kuchyne na základe skupiny ingrediencií_. Pri tom sa dozviete viac o niektorých spôsoboch, ako možno algoritmy využívať pri klasifikačných úlohách.

## [Kvíz pred prednáškou](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Príprava

Ak ste dokončili [Lekciu 1](../1-Introduction/README.md), uistite sa, že _vyčistený súbor_cuisines.csv_ sa nachádza v koreňovom `/data` priečinku týchto štyroch lekcií.

## Cvičenie – predpovedanie národnej kuchyne

1. V priečinku _notebook.ipynb_ tejto lekcie importujte tento súbor spolu s knižnicou Pandas:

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

1. Rozdeľte súradnice X a y do dvoch dátových rámcov na trénovanie. `cuisine` môže byť dátový rámec s označeniami:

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

1. Odstráňte tento `Unnamed: 0` stĺpec a `cuisine` stĺpec a zavolajte `drop()`. Zvyšné údaje uložte ako trénovacie príznaky:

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

Teraz môžete začať trénovať svoj model!

## Výber klasifikátora

Keď sú vaše údaje čisté a pripravené na trénovanie, musíte sa rozhodnúť, ktorý algoritmus na túto úlohu použijete. 

Knižnica Scikit-learn zaraďuje klasifikáciu pod učenie s učiteľom a v tejto kategórii nájdete mnoho spôsobov klasifikácie. [Široká škála možností](https://scikit-learn.org/stable/supervised_learning.html) môže na prvý pohľad pôsobiť dosť neprehľadne. Všetky nasledujúce metódy zahŕňajú techniky klasifikácie:

- Lineárne modely
- Metódy podporných vektorov
- Stochastický gradientný zostup
- Metódy najbližších susedov
- Gaussovské procesy
- Rozhodovacie stromy
- Súborové metódy (hlasovací klasifikátor)
- Algoritmy pre viac tried a viac výstupov (klasifikácia s viacerými triedami a štítkami, klasifikácia s viacerými triedami a viacerými výstupmi)

> Na klasifikáciu údajov môžete použiť aj [neurónové siete](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), ale to presahuje rámec tejto lekcie.

### Ktorý klasifikátor si vybrať?

Ktorý klasifikátor by ste si teda mali vybrať? Často je dobrým spôsobom, ako to zistiť, vyskúšať ich niekoľko a hľadať dobrý výsledok. Scikit-learn ponúka [porovnanie vedľa seba](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) na vytvorenej množine údajov, ktoré porovnáva KNeighbors, SVC dvoma spôsobmi, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB a QuadraticDiscrinationAnalysis a zobrazuje výsledky vo vizualizovanej podobe: 

![porovnanie klasifikátorov](../../../../translated_images/sk/comparison.edfab56193a85e7f.webp)
> Grafy vytvorené podľa dokumentácie Scikit-learn

> AutoML tento problém elegantne rieši vykonaním týchto porovnaní v cloude, takže si môžete vybrať najlepší algoritmus pre svoje údaje. Vyskúšajte ho [tu](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Lepší prístup

Lepším prístupom než náhodné hádanie je riadiť sa pokynmi v tomto súbore na stiahnutie: [ťahák o strojovom učení](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Zistíme v ňom, že pre náš problém s viacerými triedami máme niekoľko možností:

![ťahák pre problémy s viacerými triedami](../../../../translated_images/sk/cheatsheet.07a475ea444d2223.webp)
> Časť ťaháka k algoritmom od Microsoftu s možnosťami klasifikácie s viacerými triedami

✅ Stiahnite si tento ťahák, vytlačte ho a zaveste si ho na stenu!

### Úvaha

Pozrime sa, či dokážeme na základe našich obmedzení zvážiť rôzne prístupy:

- **Neurónové siete sú príliš náročné**. Vzhľadom na to, že naša čistá množina údajov je malá a trénovanie spúšťame lokálne v notebookoch, sú neurónové siete pre túto úlohu príliš náročné.
- **Dvojtriedny klasifikátor potrebuje stratégiu pre viac tried**. Môžeme použiť prístup jeden proti zvyšku a natrénovať binárny klasifikátor pre každú kuchyňu oproti všetkým ostatným.
- **Rozhodovací strom alebo logistická regresia by mohli fungovať**. Mohol by fungovať rozhodovací strom alebo logistická regresia pre údaje s viacerými triedami. 
- **Zosilnené rozhodovacie stromy pre viac tried riešia iný problém**. Zosilnený rozhodovací strom pre viac tried sa najlepšie hodí na neparametrické úlohy, napríklad úlohy zamerané na tvorbu poradí, takže sa nám nehodí.

### Používanie Scikit-learn 

Na analýzu našich údajov použijeme Scikit-learn. V Scikit-learn však existuje mnoho spôsobov, ako využiť logistickú regresiu. Pozrite si [parametre, ktoré treba odovzdať](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Musíme zvoliť stratégiu pre viac tried a parameter `solver` keď požiadame Scikit-learn o vykonanie logistickej regresie. Solver určuje, ktorý algoritmus sa použije na prispôsobenie modelu. Parameter `multi_class` bol v Scikit-learn 1.5 označený ako zastaraný a odvtedy bol odstránený, preto použijeme `OneVsRestClassifier` na výslovné zvolenie stratégie jeden proti zvyšku.

Podľa dokumentácie v prípade viacerých tried trénovací algoritmus:

- **Používa stratégiu jeden proti zvyšku (OvR) vtedy,** keď `LogisticRegression` je obalený do [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Takto sa natrénuje jeden binárny klasifikátor pre každú triedu a môžeme použiť solver `liblinear` , ktorý podporuje iba binárnu klasifikáciu.
- **Používa stratatu multinomiálneho krížového entropického** keď `LogisticRegression` sa používa priamo so solverom, ktorý podporuje klasifikáciu s viacerými triedami, napríklad `lbfgs`, `sag`, `saga`, alebo `newton-cg`.

> 🎓 „Stratégia“ tu môže byť buď „ovr“ (jeden proti zvyšku) alebo „multinomial“. Keďže logistická regresia je v skutočnosti určená na podporu binárnej klasifikácie, tieto stratégie jej umožňujú lepšie zvládať klasifikačné úlohy s viacerými triedami. [zdroj](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Solver“ je definovaný ako „algoritmus používaný pri optimalizačnom probléme“. [zdroj](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn ponúka túto tabuľku, ktorá vysvetľuje, ako si jednotlivé solvery poradia s rôznymi problémami vyplývajúcimi z rôznych druhov dátových štruktúr:

![solvery](../../../../translated_images/sk/solvers.5fc648618529e627.webp)

## Cvičenie – rozdelenie údajov

Pri prvom pokuse s trénovaním sa môžeme zamerať na logistickú regresiu, keďže ste sa jej nedávno venovali v predchádzajúcej lekcii.
Rozdeľte údaje na trénovaciu a testovaciu množinu zavolaním `train_test_split()`, pričom zachovajte pomery jednotlivých tried pomocou `stratify`. Potom použite SMOTE iba na trénovacích údajoch:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Testovaciu množinu nikdy nevzorkujte opätovne: mala by obsahovať iba pôvodné recepty s ich prirodzeným rozdelením tried. Použitie SMOTE pred rozdelením spôsobí únik informácií medzi trénovacou a testovacou množinou a môže umelo zvýšiť skóre vyhodnotenia.

## Cvičenie – použitie logistickej regresie

Keďže pracujete s prípadom viacerých tried, musíte si vybrať, akú _stratégiu_ použiť a aký _solver_ nastaviť. Obaľte LogisticRegression do OneVsRestClassifier a na trénovanie použite solver **liblinear** .

1. Vytvorte logistickú regresiu jeden proti zvyšku a nastavte solver na `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Vyskúšajte iný solver, napríklad `lbfgs`, ktorý je často predvolenou možnosťou

    > Note, use Pandas [`ravel`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Môžete si tento model vyskúšať na jednom riadku údajov (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Výsledok sa vypíše:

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

    Výsledok sa vypíše – model najlepšie odhaduje kórejskú kuchyňu s vysokou pravdepodobnosťou:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Viac podrobností získate výpisom klasifikačnej správy, ako ste to urobili v lekciách o regresii:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | presnosť | úplnosť | skóre f1 | počet vzoriek |
    | ------------ | --------- | ------ | -------- | ------- |
    | čínska      | 0.72      | 0.71   | 0.72     | 133     |
    | indická       | 0.92      | 0.95   | 0.94     | 179     |
    | japonská     | 0.62      | 0.68   | 0.65     | 96      |
    | kórejská       | 0.85      | 0.77   | 0.81     | 240     |
    | thajská         | 0.70      | 0.77   | 0.73     | 87      |
    | presnosť     |           |        | 0.79     | 735     |
    | makro priemer    | 0.76      | 0.78   | 0.77     | 735     |
    | vážený priemer | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 Výzva

V tejto lekcii ste použili vyčistené údaje na zostavenie modelu strojového učenia, ktorý dokáže predpovedať národnú kuchyňu na základe zoznamu ingrediencií. Nájdite si čas a prezrite si množstvo možností, ktoré Scikit-learn ponúka na klasifikáciu údajov. Preskúmajte podrobnejšie pojem „solver“, aby ste pochopili, čo sa deje na pozadí.

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Opakovanie a samoštúdium

Zistite viac o matematike, ktorá stojí za logistickou regresiou, v [tejto lekcii](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Zadanie 

[Preskúmajte riešitele](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->