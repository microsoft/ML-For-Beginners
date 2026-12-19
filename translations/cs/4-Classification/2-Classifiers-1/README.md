# Klasifikátory kuchyní 1

V této lekci použijete datovou sadu, kterou jste si uložili v minulé lekci a která obsahuje čistá, nevyvážená data o kuchyních.

Tuto datovou sadu použijete s různými klasifikátory k _předpovědi národní kuchyně na základě skupiny ingrediencí_. Přitom se dozvíte více o některých způsobech, jak lze algoritmy využít ke klasifikačním úlohám.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Příprava

Za předpokladu, že jste dokončili [Lekci 1](../1-Introduction/README.md), ujistěte se, že _vyčištěný_cuisines.csv_ soubor existuje v kořenové `/data` složce těchto čtyř lekcí.

## Cvičení – předpověď národní kuchyně

1. Ve složce _notebook.ipynb_ této lekce naimportujte tento soubor spolu s knihovnou Pandas:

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
  

1. Nyní naimportujte několik dalších knihoven:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Rozdělte proměnné X a y do dvou datových rámců pro trénování. `cuisine` může být datovým rámcem se štítky:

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

1. Odstraňte `Unnamed: 0` sloupec a `cuisine` sloupec a pojmenujte jej `drop()`. Zbytek dat uložte jako trénovací příznaky:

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

Nyní můžete začít trénovat model!!

## Výběr klasifikátoru

Teď, když jsou vaše data čistá a připravená k trénování, musíte se rozhodnout, který algoritmus pro tuto úlohu použít. 

Scikit-learn řadí klasifikaci mezi učení s učitelem a v této kategorii najdete mnoho způsobů klasifikace. [Škála](https://scikit-learn.org/stable/supervised_learning.html) je na první pohled docela ohromující. Následující metody zahrnují klasifikační techniky:

- Lineární modely
- Metody podpůrných vektorů
- Stochastický gradientní sestup
- Metody nejbližších sousedů
- Gaussovské procesy
- Rozhodovací stromy
- Ensemble metody (hlasovací klasifikátor)
- Algoritmy pro více tříd a více výstupů (klasifikace s více třídami a více štítky, klasifikace s více třídami a více výstupy)

> Ke klasifikaci dat můžete použít také [neuronové sítě](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), ale to přesahuje rámec této lekce.

### Jaký klasifikátor zvolit?

Který klasifikátor byste tedy měli zvolit? Často je dobrým způsobem, jak to ověřit, vyzkoušet jich několik a hledat dobrý výsledek. Scikit-learn nabízí [srovnání vedle sebe](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) na vytvořené datové sadě. Porovnává KNeighbors, dvě varianty SVC, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB a QuadraticDiscrinationAnalysis a výsledky zobrazuje vizuálně: 

![porovnání klasifikátorů](../../../../translated_images/cs/comparison.edfab56193a85e7f.webp)
> Grafy vytvořené v dokumentaci Scikit-learn

> AutoML tento problém elegantně řeší tím, že tato porovnání provádí v cloudu, takže můžete zvolit nejlepší algoritmus pro svá data. Vyzkoušejte jej [zde](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Lepší přístup

Místo nahodilého hádání je však lepší řídit se doporučeními v tomto souboru ke stažení: [Tahák k ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Zjistíme v něm, že pro náš problém s více třídami máme několik možností:

![tahák pro problémy s více třídami](../../../../translated_images/cs/cheatsheet.07a475ea444d2223.webp)
> Část taháku s algoritmy od Microsoftu, která popisuje možnosti klasifikace s více třídami

✅ Stáhněte si tento tahák, vytiskněte ho a pověste si ho na zeď!

### Úvaha

Podívejme se, zda dokážeme s ohledem na naše omezení rozumně vybrat vhodný přístup:

- **Neuronové sítě jsou příliš náročné**. Vzhledem k tomu, že naše čistá, ale malá datová sada a samotné trénování probíhají lokálně v noteboocích, jsou neuronové sítě pro tuto úlohu příliš náročné.
- **Binární klasifikátor potřebuje strategii pro více tříd**. Můžeme použít strategii one-vs-rest a natrénovat binární klasifikátor pro každou kuchyni proti všem ostatním.
- **Rozhodovací strom nebo logistická regrese by mohly fungovat**. Pro data s více třídami by mohl fungovat rozhodovací strom nebo logistická regrese. 
- **Rozhodovací stromy s posílením pro více tříd řeší jiný problém**. Rozhodovací strom s posílením pro více tříd se nejlépe hodí pro neparametrické úlohy, například pro vytváření pořadí, takže se nám nehodí.

### Použití Scikit-learn 

K analýze našich dat použijeme Scikit-learn. Logistickou regresi lze v Scikit-learn použít mnoha způsoby. Podívejte se na [parametry, které lze předat](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Musíme zvolit strategii pro více tříd a také `solver` když požádáme Scikit-learn o provedení logistické regrese. Řešitel určuje, který algoritmus se použije k přizpůsobení modelu. Parametr `multi_class` byl ve Scikit-learn 1.5 označen jako zastaralý a od té doby byl odstraněn, proto použijeme `OneVsRestClassifier` k výslovnému výběru strategie one-vs-rest.

Podle dokumentace trénovací algoritmus v případě více tříd:

- **Používá schéma one-vs-rest (OvR) v případě, že** je zabalen do `LogisticRegression` Tím se natrénuje jeden binární klasifikátor pro každou třídu a můžeme použít řešitel [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Ten `liblinear` , který podporuje pouze binární klasifikaci.
- **Používá ztrátovou funkci multinomické křížové entropie** v případě, že `LogisticRegression` se použije přímo s řešitelem, který podporuje klasifikaci s více třídami, například `lbfgs`, `sag`, `saga`nebo `newton-cg`.

> 🎓 Výraz „scheme“ zde může označovat buď „ovr“ (one-vs-rest) nebo „multinomial“. Logistická regrese je totiž navržena především pro binární klasifikaci a tato schémata jí umožňují lépe zvládat úlohy klasifikace s více třídami. [zdroj](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Řešitel“ je definován jako „algoritmus, který se má použít při optimalizační úloze“. [zdroj](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn nabízí tuto tabulku, která vysvětluje, jak si řešitelé poradí s různými problémy, jež představují různé druhy datových struktur:

![řešitelé](../../../../translated_images/cs/solvers.5fc648618529e627.webp)

## Cvičení – rozdělení dat

Při prvním trénování se můžeme zaměřit na logistickou regresi, protože jste se s ní nedávno seznámili v předchozí lekci.
Rozdělte data na trénovací a testovací skupiny voláním `train_test_split()`a zachovejte poměry tříd pomocí `stratify`. Poté použijte SMOTE pouze na trénovací data:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Testovací sadu nikdy převzorkováním neupravujte: měla by obsahovat pouze původní recepty s jejich přirozeným rozložením tříd. Použití SMOTE před rozdělením dat způsobí únik informací mezi trénovací a testovací sadou a může uměle zvýšit hodnocení modelu.

## Cvičení – použití logistické regrese

Protože používáte případ s více třídami, musíte zvolit, jaké _schéma_ použít a jaký _řešitel_ nastavit. Zabalte LogisticRegression do OneVsRestClassifier a k trénování použijte řešitel **liblinear** .

1. Vytvořte logistickou regresi one-vs-rest s řešitelem nastaveným na `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Vyzkoušejte jiný řešitel, například `lbfgs`, který bývá často nastaven jako výchozí

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Tento model si můžete prohlédnout v akci tak, že otestujete jeden řádek dat (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Zobrazí se tento výsledek:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Zkuste jiné číslo řádku a zkontrolujte výsledky

1. Když se na to podíváte podrobněji, můžete ověřit přesnost této předpovědi:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Zobrazí se tento výsledek – nejlepším odhadem je korejská kuchyně, s vysokou pravděpodobností:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Další podrobnosti získáte výpisem klasifikační sestavy, stejně jako v lekcích o regresi:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | přesnost | úplnost | skóre F1 | podpora |
    | ------------ | --------- | ------ | -------- | ------- |
    | čínská      | 0.72      | 0.71   | 0.72     | 133     |
    | indická       | 0.92      | 0.95   | 0.94     | 179     |
    | japonská     | 0.62      | 0.68   | 0.65     | 96      |
    | korejská       | 0.85      | 0.77   | 0.81     | 240     |
    | thajská         | 0.70      | 0.77   | 0.73     | 87      |
    | přesnost     |           |        | 0.79     | 735     |
    | makro průměr    | 0.76      | 0.78   | 0.77     | 735     |
    | vážený průměr | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 Výzva

V této lekci jste použili vyčištěná data k vytvoření modelu strojového učení, který dokáže na základě seznamu ingrediencí předpovědět národní kuchyni. Věnujte chvíli prozkoumání mnoha možností, které Scikit-learn nabízí pro klasifikaci dat. Podrobněji se seznamte s konceptem „solver“, abyste pochopili, co se děje na pozadí.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Opakování a samostudium

Ponořte se trochu hlouběji do matematiky logistické regrese v [této lekci](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Zadání 

[Prostudujte si řešitele](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->