# Klasifikatorji kuhinj 2

V tej drugi lekciji o klasifikaciji boste raziskali več načinov za klasifikacijo številskih podatkov. Spoznali boste tudi posledice izbire enega klasifikatorja namesto drugega.

## [Kviz pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Predpogoji

Predpostavljamo, da ste opravili prejšnje lekcije in imate očiščen nabor podatkov v svoji `data` mapi z imenom _cleaned_cuisines.csv_ v korenski mapi te mape s štirimi lekcijami.

### Priprava

Naložili smo vašo datoteko _notebook.ipynb_ z očiščenim naborom podatkov in ga razdelili na podatkovna okvira X in y, pripravljena za postopek gradnje modela.

## Zemljevid klasifikacije

V prejšnjih lekcijah ste spoznali različne možnosti za klasifikacijo podatkov z uporabo Microsoftovega goljufijskega lista. Scikit-learn ponuja podoben, vendar podrobnejši goljufijski list, ki vam lahko dodatno pomaga zožiti izbor ocenjevalnikov (drug izraz za klasifikatorje):

![Zemljevid ML iz Scikit-learn](../../../../translated_images/sl/map.e963a6a51349425a.webp)
> Namig: [obiščite ta zemljevid v spletu](https://scikit-learn.org/stable/tutorial/machine_learning_map/) in klikajte po poti, da preberete dokumentacijo.

### Načrt

Ta zemljevid je zelo uporaben, ko dobro poznate svoje podatke, saj se lahko po njegovih poteh »sprehodite« do odločitve:

- Imamo >50 vzorcev
- Napovedati želimo kategorijo
- Imamo označene podatke
- Imamo manj kot 100.000 vzorcev
- ✨ Izberemo lahko Linear SVC
- Če to ne deluje, lahko zaradi številskih podatkov
    - preizkusimo ✨ klasifikator KNeighbors 
      - Če to ne deluje, preizkusimo ✨ SVC in ✨ ansambelske klasifikatorje

To je zelo uporabna pot, ki ji lahko sledite.

## Vaja – razdelitev podatkov

Če sledimo tej poti, moramo najprej uvoziti nekaj knjižnic, ki jih bomo uporabili.

1. Uvozite potrebne knjižnice:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Razdelite podatke na učni in testni nabor:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Testni nabor pustite brez ponovnega vzorčenja, da bo vseboval samo izvirne recepte z njihovo naravno porazdelitvijo razredov. SMOTE zaženite šele po razdelitvi in samo na učnih podatkih, da preprečite uhajanje informacij v vrednotenje. Spodnji rezultati so primeri; ocene se lahko razlikujejo glede na različice knjižnic in naključnost klasifikatorja.

## Klasifikator Linear SVC

Gručenje s podpornimi vektorji (SVC) je podrazred družine tehnik strojnega učenja Support-Vector Machines (več o tem preberite spodaj). Pri tej metodi lahko izberete »jedro«, ki določa, kako se oznake razvrstijo v gruče. Parameter »C« se nanaša na »regularizacijo«, ki uravnava vpliv parametrov. Jedro je lahko eno od [več možnosti](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); tukaj ga nastavimo na »linear«, da uporabimo Linear SVC. Privzeta vrednost za Probability je »false«; tukaj jo nastavimo na »true«, da pridobimo ocene verjetnosti. Naključno stanje nastavimo na »0«, da premešamo podatke in pridobimo verjetnosti.

### Vaja – uporaba Linear SVC

Najprej ustvarite polje klasifikatorjev. Ko jih preizkušamo, boste v to polje postopoma dodajali nove. 

1. Začnite z Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Naučite model z uporabo Linear SVC in izpišite poročilo:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Rezultat je precej dober:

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

## Klasifikator K-Neighbors

K-Neighbors spada v družino metod strojnega učenja »neighbors«, ki se lahko uporabljajo tako za nadzorovano kot nenadzorovano učenje. Pri tej metodi se ustvari vnaprej določeno število točk, okoli katerih se zberejo podatki, tako da je mogoče napovedati posplošene oznake za podatke.

### Vaja – uporaba klasifikatorja K-Neighbors

Prejšnji klasifikator je bil dober in je dobro deloval s podatki, vendar bi morda lahko dosegli še večjo natančnost. Preizkusite klasifikator K-Neighbors.

1. Dodajte vrstico v polje klasifikatorjev (za element Linear SVC dodajte vejico):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Rezultat je nekoliko slabši:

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

    ✅ Več o tem: [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Klasifikator Support Vector

Klasifikatorji Support-Vector so del družine metod strojnega učenja [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ki se uporabljajo za klasifikacijo in regresijske naloge. SVM »preslikajo učne primere v točke v prostoru«, da povečajo razdaljo med dvema kategorijama. Nadaljnji podatki se preslikajo v ta prostor, da je mogoče napovedati njihovo kategorijo.

### Vaja – uporaba klasifikatorja Support Vector

Poskusimo doseči nekoliko večjo natančnost s klasifikatorjem Support Vector.

1. Za elementom K-Neighbors dodajte vejico, nato pa dodajte to vrstico:

    ```python
    'SVC': SVC(),
    ```

    Rezultat je zelo dober!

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

    ✅ Več o tem: [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ansambelski klasifikatorji

Sledimo poti vse do konca, čeprav je bil prejšnji preizkus precej uspešen. Preizkusimo še nekaj »ansambelskih klasifikatorjev«, zlasti Random Forest in AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Rezultati nam omogočajo primerjavo Random Forest in AdaBoost na istem izvirnem testnem naboru receptov:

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

✅ Več o tem: [ansambelski klasifikatorji](https://scikit-learn.org/stable/modules/ensemble.html)

Ta metoda strojnega učenja »združuje napovedi več osnovnih ocenjevalnikov«, da izboljša kakovost modela. V našem primeru smo uporabili Random Trees in AdaBoost. 

- [Naključni gozd](https://scikit-learn.org/stable/modules/ensemble.html#forest), metoda povprečenja, zgradi »gozd« »odločitvenih dreves«, ki jim je dodana naključnost za preprečevanje prekomernega prilagajanja. Parameter n_estimators je nastavljen na število dreves.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) prilagodi klasifikator naboru podatkov, nato pa temu istemu naboru prilagodi njegove kopije. Osredotoči se na uteži napačno klasificiranih elementov in prilagodi prileganje naslednjega klasifikatorja, da popravi napake.

---

## 🚀Izziv

Vsaka od teh tehnik ima veliko parametrov, ki jih lahko prilagodite. Raziščite privzete vrednosti parametrov za vsako tehniko in razmislite, kaj bi njihovo spreminjanje pomenilo za kakovost modela.

## [Kviz po lekciji](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Ponovitev in samostojno učenje

V teh lekcijah je veliko strokovnih izrazov, zato si vzemite trenutek za pregled [tega seznama](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) uporabnih izrazov!

## Naloga 

[Igranje s parametri](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->