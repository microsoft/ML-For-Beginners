# Klasifikátory kuchyní 1

V této lekci použijete datovou sadu, kterou jste si uložili v minulé lekci. Obsahuje čistá, nevyvážená data o kuchyních.

Tuto datovou sadu použijete s různými klasifikátory, abyste _na základě skupiny ingrediencí předpověděli národní kuchyni_. Přitom se dozvíte více o některých způsobech, jak lze algoritmy využít při klasifikačních úlohách.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Příprava

Pokud jste dokončili [Lekci 1](../1-Introduction/README.md), ujistěte se, že _vyčištěný soubor_cuisines.csv_ se nachází v kořenové `/data` složce pro tyto čtyři lekce.

## Cvičení – předpovězte národní kuchyni

1. V této lekci pracujte ve složce _notebook.ipynb_ a importujte tento soubor spolu s knihovnou Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Data vypadají takto:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Nyní importujte několik dalších knihoven:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Rozdělte souřadnice X a y do dvou datových rámců určených k trénování. `cuisine` může být datový rámec se štítky:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Bude to vypadat takto:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Odeberte tento `Unnamed: 0` sloupec a `cuisine` sloupec, přičemž `drop()`. Zbývající data uložte jako trénovatelné příznaky:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Vaše příznaky vypadají takto:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Nyní jste připraveni natrénovat svůj model!

## Výběr klasifikátoru

Teď, když jsou vaše data čistá a připravená k trénování, musíte se rozhodnout, který algoritmus pro tento úkol použít. 

Scikit-learn řadí klasifikaci pod učení s učitelem a v této kategorii najdete mnoho způsobů klasifikace. [Tato rozmanitost](https://scikit-learn.org/stable/supervised_learning.html) může být zpočátku poněkud matoucí. Všechny následující metody zahrnují klasifikační techniky:

- Lineární modely
- Metody podpůrných vektorů
- Stochastický gradientní sestup
- Metody nejbližších sousedů
- Gaussovské procesy
- Rozhodovací stromy
- Ensemble metody (hlasovací klasifikátor)
- Algoritmy pro vícetřídní klasifikaci a více výstupů (vícetřídní klasifikace a klasifikace s více štítky, vícetřídní klasifikace s více výstupy)

> Klasifikovat data můžete také pomocí [neuronových sítí](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), ale to přesahuje rámec této lekce.

### Který klasifikátor zvolit?

Který klasifikátor byste tedy měli zvolit? Často je dobrým způsobem, jak to ověřit, vyzkoušet jich několik a hledat dobrý výsledek. Scikit-learn nabízí [přímé srovnání](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) na vytvořené datové sadě, které porovnává KNeighbors, dvě varianty SVC, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB a QuadraticDiscrinationAnalysis a vizuálně znázorňuje výsledky: 

![srovnání klasifikátorů](../../../../translated_images/cs/comparison.edfab56193a85e7f.webp)
> Grafy vytvořené v dokumentaci Scikit-learn

> AutoML tento problém elegantně řeší tím, že tato srovnání provádí v cloudu, takže si můžete vybrat nejlepší algoritmus pro svá data. Vyzkoušejte jej [zde](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Lepší přístup

Lepší než bezhlavé hádání je však řídit se principy uvedenými v tomto souboru ke stažení [tahákem k ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Zde zjistíme, že pro náš problém s více třídami máme několik možností:

![tahák pro problémy s více třídami](../../../../translated_images/cs/cheatsheet.07a475ea444d2223.webp)
> Část taháku Microsoftu k algoritmům s podrobnostmi o možnostech vícetřídní klasifikace

✅ Stáhněte si tento tahák, vytiskněte ho a pověste na zeď!

### Úvaha

Zkusme se na základě daných omezení zamyslet nad různými přístupy:

- **Neuronové sítě jsou příliš náročné**. Vzhledem k tomu, že naše datová sada je čistá, ale malá, a trénování probíhá lokálně v noteboocích, jsou neuronové sítě pro tento úkol příliš náročné.
- **Dvou třídní klasifikátor potřebuje strategii pro více tříd**. Můžeme použít strategii one-vs-rest a natrénovat binární klasifikátor pro každou kuchyni oproti všem ostatním.
- **Rozhodovací strom nebo logistická regrese by mohly fungovat**. Pro data s více třídami by mohl fungovat rozhodovací strom nebo logistická regrese. 
- **Vícetřídní zesílené rozhodovací stromy řeší jiný problém**. Vícetřídní zesílený rozhodovací strom se nejlépe hodí pro neparametrické úlohy, například pro úlohy zaměřené na vytváření žebříčků, takže se nám nehodí.

### Použití Scikit-learn 

K analýze našich dat použijeme Scikit-learn. Logistickou regresi lze ale v Scikit-learn použít mnoha způsoby. Podívejte se na [parametry, které lze předat](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Musíme zvolit strategii pro více tříd a `solver` když požádáme Scikit-learn, aby provedl logistickou regresi. Solver určuje, který algoritmus se použije k natrénování modelu. Parametr `multi_class` byl ve Scikit-learn 1.5 označen jako zastaralý a později byl odstraněn, proto použijeme `OneVsRestClassifier` k výslovnému výběru strategie one-vs-rest.

Podle dokumentace trénovací algoritmus v případě více tříd:

- **Používá strategii one-vs-rest (OvR) schéma** když `LogisticRegression` je obalen třídou [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Tím se natrénuje jeden binární klasifikátor pro každou třídu a můžeme použít `liblinear` solver, který podporuje pouze binární klasifikaci.
- **Používá ztrátovou funkci multinomické křížové entropie** když `LogisticRegression` se použije přímo se solverem, který podporuje klasifikaci s více třídami, například `lbfgs`, `sag`, `saga`nebo `newton-cg`.

> 🎓 „Schéma“ zde může být buď „ovr“ (one-vs-rest) nebo „multinomial“. Logistická regrese je totiž navržena především pro binární klasifikaci a tato schémata jí umožňují lépe zvládat úlohy s více třídami. [zdroj](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Solver“ je definován jako „algoritmus používaný při optimalizační úloze“. [zdroj](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn nabízí tuto tabulku, která vysvětluje, jak solvery zvládají různé výzvy spojené s různými typy datových struktur:

![solvery](../../../../translated_images/cs/solvers.5fc648618529e627.webp)

## Cvičení – rozdělení dat

Při prvním pokusu o trénování se můžeme zaměřit na logistickou regresi, protože jste se s ní nedávno seznámili v předchozí lekci.
Rozdělte data na trénovací a testovací skupiny voláním `train_test_split()`, přičemž zachováte poměry jednotlivých tříd pomocí `stratify`. Poté použijte SMOTE pouze na trénovací data:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Testovací sadu nikdy převzorkovávejte: měla by obsahovat pouze původní recepty s jejich přirozeným rozložením tříd. Použití SMOTE před rozdělením dat způsobí únik informací mezi trénovací a testovací sadou a může nadhodnotit skóre vyhodnocení.

## Cvičení – použití logistické regrese

Protože pracujete s více třídami, musíte zvolit, které _schéma_ použít a který _solver_ nastavit. Obalte LogisticRegression třídou OneVsRestClassifier a k trénování použijte solver **liblinear** .

1. Vytvořte logistickou regresi one-vs-rest a nastavte solver na `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Vyzkoušejte jiný solver, například `lbfgs`, který bývá často nastaven jako výchozí

    > Note, use Pandas [`ravel`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Tento model si můžete vyzkoušet na jednom řádku dat (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Výsledek se vypíše:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Zkuste jiné číslo řádku a zkontrolujte výsledky

1. Pokud chcete jít více do hloubky, můžete ověřit přesnost této predikce:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Výsledek se vypíše – nejlepším odhadem je korejská kuchyně s vysokou pravděpodobností:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Podrobnější informace získáte výpisem klasifikačního přehledu, stejně jako v lekcích o regresi:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | přesnost | úplnost | skóre F1 | počet případů |
    | ------------ | --------- | ------ | -------- | ------- |
    | čínská      | 0.72      | 0.71   | 0.72     | 133     |
    | indická       | 0.92      | 0.95   | 0.94     | 179     |
    | japonská     | 0.62      | 0.68   | 0.65     | 96      |
    | korejská       | 0.85      | 0.77   | 0.81     | 240     |
    | thajská         | 0.70      | 0.77   | 0.73     | 87      |
    | přesnost     |           |        | 0.79     | 735     |
    | makro průměr    | 0.76      | 0.78   | 0.77     | 735     |
    | vážený průměr | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Výzva

V této lekci jste použili vyčištěná data k vytvoření modelu strojového učení, který dokáže na základě seznamu ingrediencí předpovědět národní kuchyni. Věnujte čas prohlédnutí mnoha možností, které Scikit-learn nabízí pro klasifikaci dat. Prozkoumejte podrobněji koncept „solver“, abyste pochopili, co se děje na pozadí.

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Opakování a samostudium

Ponořte se trochu hlouběji do matematiky, která stojí za logistickou regresí, v [této lekci](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Zadání 

[Prostudujte si řešiče](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->