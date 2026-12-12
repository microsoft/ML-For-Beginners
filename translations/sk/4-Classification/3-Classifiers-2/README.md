# Klasifikátory kuchýň 2

V tejto druhej lekcii o klasifikácii preskúmate ďalšie spôsoby klasifikácie číselných údajov. Dozviete sa tiež, aké dôsledky má výber jedného klasifikátora namiesto iného.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Predpoklady

Predpokladáme, že ste absolvovali predchádzajúce lekcie a máte vyčistenú množinu údajov vo svojom `data` priečinku s názvom _vyčistené_cuisines.csv_ v koreňovom priečinku tohto priečinka so 4 lekciami.

### Príprava

Pripravili sme váš súbor _notebook.ipynb_ s vyčistenou množinou údajov a rozdelili sme ju do dátových rámcov X a y, ktoré sú pripravené na vytvorenie modelu.

## Mapa klasifikácie

V predchádzajúcich lekciách ste sa oboznámili s rôznymi možnosťami klasifikácie údajov pomocou ťaháka od Microsoftu. Scikit-learn ponúka podobný, ale podrobnejší ťahák, ktorý vám môže pomôcť ešte viac zúžiť výber odhadovačov (iný výraz pre klasifikátory):

![Mapa ML od Scikit-learn](../../../../translated_images/sk/map.e963a6a51349425a.webp)
> Tip: [otvorte túto mapu online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) a kliknutím na jednotlivé body si prečítajte dokumentáciu.

### Postup

Táto mapa je veľmi užitočná, keď dobre poznáte svoje údaje, pretože sa môžete „prechádzať“ po jej cestách a dospieť k rozhodnutiu:

- Máme >50 vzoriek
- Chceme predpovedať kategóriu
- Máme označené údaje
- Máme menej ako 100 000 vzoriek
- ✨ Môžeme zvoliť Linear SVC
- Ak to nebude fungovať, keďže máme číselné údaje
    - Môžeme vyskúšať klasifikátor ✨ KNeighbors 
      - Ak to nebude fungovať, vyskúšajme ✨ SVC a ✨ klasifikátory Ensemble

Toto je veľmi užitočná cesta, ktorou sa môžete vydať.

## Cvičenie – rozdelenie údajov

Podľa tohto postupu by sme mali začať importovaním niekoľkých knižníc, ktoré použijeme.

1. Importujte potrebné knižnice:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Rozdeľte údaje na tréningovú a testovaciu množinu:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Testovaciu množinu nechajte prevzorkovanú, aby obsahovala iba pôvodné recepty s ich prirodzeným rozdelením tried. SMOTE sa musí spustiť až po rozdelení, a to iba na tréningových údajoch, aby sa zabránilo úniku informácií do vyhodnocovania. Nižšie uvedené výsledky sú príklady; skóre sa môže líšiť v závislosti od verzií knižníc a náhodnosti klasifikátora.

## Klasifikátor Linear SVC

Zhlukovanie pomocou podporných vektorov (SVC) patrí do rodiny techník strojového učenia Support-Vector Machines (viac sa o nich dozviete nižšie). Pri tejto metóde si môžete zvoliť „kernel“, ktorý určuje spôsob zhlukovania označení. Parameter „C“ označuje „regularizáciu“, ktorá reguluje vplyv parametrov. Kernel môže byť jedným z [niekoľkých typov](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); tu nastavujeme hodnotu „linear“, aby sme využili Linear SVC. Predvolená hodnota pre pravdepodobnosť je „false“; tu ju nastavujeme na „true“, aby sme získali odhady pravdepodobností. Náhodný stav nastavujeme na „0“, aby sa údaje premiešali a bolo možné získať pravdepodobnosti.

### Cvičenie – použitie Linear SVC

Najprv vytvorte pole klasifikátorov. Počas testovania ho budete postupne dopĺňať. 

1. Začnite s Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Natrénujte model pomocou Linear SVC a vypíšte správu o jeho výsledkoch:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Výsledok je celkom dobrý:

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

K-Neighbors patrí do rodiny metód strojového učenia „neighbors“, ktoré možno použiť na učenie s učiteľom aj bez učiteľa. Pri tejto metóde sa vytvorí vopred určený počet bodov a údaje sa zhromažďujú okolo týchto bodov, aby bolo možné predpovedať zovšeobecnené označenia údajov.

### Cvičenie – použitie klasifikátora K-Neighbors

Predchádzajúci klasifikátor bol dobrý a s údajmi pracoval dobre, ale možno dosiahneme ešte vyššiu presnosť. Vyskúšajte klasifikátor K-Neighbors.

1. Pridajte riadok do poľa klasifikátorov (za položku Linear SVC pridajte čiarku):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Výsledok je o niečo horší:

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

    ✅ Zistite viac o [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Klasifikátor Support Vector

Klasifikátory Support-Vector patria do rodiny metód strojového učenia [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ktoré sa používajú na klasifikačné a regresné úlohy. SVM „mapujú tréningové príklady na body v priestore“, aby maximalizovali vzdialenosť medzi dvoma kategóriami. Následné údaje sa mapujú do tohto priestoru, aby bolo možné predpovedať ich kategóriu.

### Cvičenie – použitie klasifikátora Support Vector

Skúsme dosiahnuť o niečo vyššiu presnosť pomocou klasifikátora Support Vector.

1. Za položku K-Neighbors pridajte čiarku a potom pridajte tento riadok:

    ```python
    'SVC': SVC(),
    ```

    Výsledok je celkom dobrý!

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

    ✅ Zistite viac o [podporných vektoroch](https://scikit-learn.org/stable/modules/svm.html#svm)

## Klasifikátory Ensemble

Pokračujme až na koniec tejto cesty, hoci predchádzajúci test dopadol celkom dobre. Vyskúšajme niekoľko klasifikátorov Ensemble, konkrétne Random Forest a AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Výsledky nám umožňujú porovnať Random Forest a AdaBoost na tých istých pôvodných testovacích receptoch:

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

✅ Zistite viac o [klasifikátoroch Ensemble](https://scikit-learn.org/stable/modules/ensemble.html)

Táto metóda strojového učenia „kombinuje predpovede niekoľkých základných odhadovačov“, aby zlepšila kvalitu modelu. V našom príklade sme použili Random Trees a AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), metóda priemerovania, vytvára „les“ „rozhodovacích stromov“ s náhodnými prvkami, aby zabránila preučeniu. Parameter n_estimators sa nastavuje na počet stromov.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) prispôsobí klasifikátor množine údajov a potom vytvorí kópie tohto klasifikátora a prispôsobí ich tej istej množine údajov. Zameriava sa na váhy nesprávne klasifikovaných položiek a upravuje prispôsobenie ďalšieho klasifikátora, aby chyby opravil.

---

## 🚀 Výzva

Každá z týchto techník má veľké množstvo parametrov, ktoré môžete upravovať. Preskúmajte predvolené parametre každej z nich a zamyslite sa nad tým, ako by ich úprava ovplyvnila kvalitu modelu.

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Opakovanie a samoštúdium

V týchto lekciách sa používa veľa odborných výrazov, preto si nájdite chvíľu na zopakovanie [tohto zoznamu](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) užitočných pojmov!

## Zadanie 

[Hra s parametrami](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->