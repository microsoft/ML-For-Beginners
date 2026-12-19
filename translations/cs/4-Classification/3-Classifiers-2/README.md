# Klasifikátory kuchyní 2

V této druhé lekci o klasifikaci prozkoumáte další způsoby klasifikace číselných dat. Dozvíte se také, jaké důsledky má volba jednoho klasifikátoru místo jiného.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Předpoklady

Předpokládáme, že jste dokončili předchozí lekce a máte vyčištěnou datovou sadu ve své `data` složce s názvem _cleaned_cuisines.csv_ v kořenové složce této čtyřlekční složky.

### Příprava

Načetli jsme váš soubor _notebook.ipynb_ s vyčištěnou datovou sadou a rozdělili jsme ji do datových rámců X a y, které jsou připravené pro tvorbu modelu.

## Klasifikační mapa

V předchozích lekcích jste se seznámili s různými možnostmi klasifikace dat pomocí taháku od Microsoftu. Scikit-learn nabízí podobný, ale podrobnější tahák, který vám může dále pomoci zúžit výběr odhadovačů (jiný výraz pro klasifikátory):

![Mapa ML od Scikit-learn](../../../../translated_images/cs/map.e963a6a51349425a.webp)
> Tip: [navštivte tuto mapu online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) a klikejte na jednotlivé kroky a čtěte dokumentaci.

### Postup

Tato mapa je velmi užitečná, jakmile dobře znáte svá data, protože můžete „procházet“ jejími cestami a dojít k rozhodnutí:

- Máme >50 vzorků
- Chceme předpovědět kategorii
- Máme označená data
- Máme méně než 100 tisíc vzorků
- ✨ Můžeme zvolit Linear SVC
- Pokud to nefunguje a máme číselná data,
    - můžeme zkusit ✨ KNeighbors Classifier 
      - Pokud to nefunguje, zkuste ✨ SVC a ✨ Ensemble Classifiers

Toto je velmi užitečná cesta, kterou se můžete vydat.

## Cvičení – rozdělení dat

Podle tohoto postupu bychom měli začít importem několika knihoven, které použijeme.

1. Importujte potřebné knihovny:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Rozdělte trénovací a testovací data:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Testovací množinu ponechte bez převzorkování, aby obsahovala pouze původní recepty s jejich přirozeným rozložením tříd. SMOTE musí být spuštěno až po rozdělení, pouze na trénovacích datech, aby nedošlo k úniku informací do vyhodnocení. Níže uvedené výsledky jsou příklady; skóre se může lišit podle verzí knihoven a náhodnosti klasifikátoru.

## Klasifikátor Linear SVC

Shlukování pomocí podpůrných vektorů (SVC) patří do rodiny technik strojového učení zvaných Support-Vector machines (více se o nich dozvíte níže). V této metodě můžete zvolit „jádro“, které určuje, jak se budou štítky shlukovat. Parametr „C“ označuje „regularizaci“, která reguluje vliv parametrů. Jádro může být jedním z [několika](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); zde jsme zvolili „linear“, abychom využili Linear SVC. Pravděpodobnost má ve výchozím nastavení hodnotu „false“; zde jsme ji nastavili na „true“, abychom získali odhady pravděpodobnosti. Náhodný stav jsme nastavili na „0“, abychom data promíchali a získali pravděpodobnosti.

### Cvičení – použití Linear SVC

Začněte vytvořením pole klasifikátorů. Během testování budete do tohoto pole postupně přidávat další. 

1. Začněte s Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Natrénujte model pomocí Linear SVC a vypište přehled výsledků:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Výsledek je docela dobrý:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## Klasifikátor K-Neighbors

K-Neighbors patří do rodiny metod strojového učení „neighbors“, které lze použít pro učení s učitelem i bez něj. V této metodě se vytvoří předem stanovený počet bodů a kolem těchto bodů se shromažďují data, aby bylo možné předpovídat zobecněné štítky dat.

### Cvičení – použití klasifikátoru K-Neighbors

Předchozí klasifikátor byl dobrý a s daty fungoval dobře, ale možná můžeme dosáhnout vyšší přesnosti. Vyzkoušejte klasifikátor K-Neighbors.

1. Přidejte řádek do pole klasifikátorů (za položku Linear SVC přidejte čárku):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Výsledek je o něco horší:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ Další informace o [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Klasifikátory Support-Vector patří do rodiny [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) metod strojového učení, které se používají pro úlohy klasifikace a regrese. SVM „mapují trénovací příklady na body v prostoru“, aby maximalizovaly vzdálenost mezi dvěma kategoriemi. Následná data se mapují do tohoto prostoru, aby bylo možné předpovědět jejich kategorii.

### Cvičení – použití klasifikátoru Support Vector

Zkusme s klasifikátorem Support Vector dosáhnout o něco vyšší přesnosti.

1. Za položku K-Neighbors přidejte čárku a poté přidejte tento řádek:

    ```python
    'SVC': SVC(),
    ```

    Výsledek je docela dobrý!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ Další informace o [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Klasifikátory Ensemble

Pojďme pokračovat až na konec této cesty, přestože předchozí test dopadl docela dobře. Vyzkoušejme „Ensemble Classifiers“, konkrétně Random Forest a AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Výsledky nám umožňují porovnat Random Forest a AdaBoost na stejných původních testovacích receptech:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ Další informace o [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

Tato metoda strojového učení „kombinuje předpovědi několika základních odhadovačů“, aby zlepšila kvalitu modelu. V našem příkladu jsme použili Random Trees a AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), metoda průměrování, vytváří „les“ „rozhodovacích stromů“ obohacených o náhodnost, aby se předešlo přeučení. Parametr n_estimators je nastaven na počet stromů.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) natrénuje klasifikátor na datové sadě a poté jeho kopie natrénuje na téže datové sadě. Zaměřuje se na váhy nesprávně klasifikovaných položek a upravuje trénování dalšího klasifikátoru tak, aby chybu napravil.

---

## 🚀Výzva

Každá z těchto technik má velké množství parametrů, které můžete upravovat. Prozkoumejte výchozí hodnoty parametrů každé z nich a zamyslete se nad tím, jak by jejich změna ovlivnila kvalitu modelu.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Opakování a samostudium

V těchto lekcích se používá spousta odborných výrazů, proto si chvíli vyhraďte na zopakování [tohoto seznamu](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) užitečných pojmů!

## Úkol 

[Hra s parametry](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->