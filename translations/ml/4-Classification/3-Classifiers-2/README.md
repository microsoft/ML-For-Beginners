# ഭക്ഷ്യവിഭവ വർഗ്ഗീകരണങ്ങൾ 2

ഈ രണ്ടാം വർഗ്ഗീകരണ പാഠത്തിൽ, സംഖ്യാത്മക ഡാറ്റ വർഗ്ഗീകരിക്കാനുള്ള കൂടുതൽ വഴികൾ നിങ്ങൾ പരിശോധിക്കും. ഒരു വർഗ്ഗീകരണ രീതിക്ക് പകരം മറ്റൊന്ന് തിരഞ്ഞെടുക്കുന്നതിന്റെ പ്രത്യാഘാതങ്ങളും നിങ്ങൾ പഠിക്കും.

## [പാഠത്തിനു മുമ്പുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### മുൻവ്യവസ്ഥ

മുൻപത്തെ പാഠങ്ങൾ പൂർത്തിയാക്കിയെന്നും വൃത്തിയാക്കിയ ഡാറ്റാസെറ്റ് നിങ്ങളുടെ `data` എന്ന പേരുള്ള ഫോൾഡറിൽ _വൃത്തിയാക്കിയ_cuisines.csv_ ഈ 4 പാഠങ്ങളുള്ള ഫോൾഡറിന്റെ റൂട്ട് ഡയറക്ടറിയിൽ ഉണ്ടെന്നും ഞങ്ങൾ കരുതുന്നു.

### തയ്യാറെടുപ്പ്

ഞങ്ങൾ നിങ്ങളുടെ _notebook.ipynb_ ഫയലിൽ വൃത്തിയാക്കിയ ഡാറ്റാസെറ്റ് ലോഡ് ചെയ്യുകയും മോഡൽ നിർമ്മാണ പ്രക്രിയയ്ക്കായി തയ്യാറാക്കി അതിനെ X, y ഡാറ്റാഫ്രെയിമുകളായി വിഭജിക്കുകയും ചെയ്തിട്ടുണ്ട്.

## വർഗ്ഗീകരണ ഭൂപടം

മുമ്പ്, Microsoft-ന്റെ ചീറ്റ് ഷീറ്റ് ഉപയോഗിച്ച് ഡാറ്റ വർഗ്ഗീകരിക്കുമ്പോൾ നിങ്ങൾക്കുള്ള വിവിധ ഓപ്ഷനുകളെക്കുറിച്ച് പഠിച്ചു. Scikit-learn-ലും ഇതിന് സമാനമായ, എന്നാൽ കൂടുതൽ വിശദമായ ഒരു ചീറ്റ് ഷീറ്റ് ഉണ്ട്; നിങ്ങളുടെ എസ്റ്റിമേറ്ററുകളുടെ തിരഞ്ഞെടുപ്പ് കൂടുതൽ ചുരുക്കാൻ ഇത് സഹായിക്കും (വർഗ്ഗീകരണ രീതികൾക്കുള്ള മറ്റൊരു പദം):

![Scikit-learn-ൽ നിന്നുള്ള ML ഭൂപടം](../../../../translated_images/ml/map.e963a6a51349425a.webp)
> നുറുങ്ങ്: [ഈ ഭൂപടം ഓൺലൈനിൽ സന്ദർശിക്കുക](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ഡോക്യുമെന്റേഷൻ വായിക്കാൻ പാതയിലെ ഘട്ടങ്ങളിൽ ക്ലിക്ക് ചെയ്യുക.

### പദ്ധതി

നിങ്ങളുടെ ഡാറ്റയെക്കുറിച്ച് വ്യക്തമായ ധാരണയുണ്ടായാൽ ഈ ഭൂപടം വളരെ പ്രയോജനകരമാണ്; ഒരു തീരുമാനത്തിലെത്താൻ അതിലെ പാതകളിലൂടെ 'നടക്കാം':

- ഞങ്ങൾക്ക് ഉണ്ട് >50 സാമ്പിളുകൾ
- ഒരു വിഭാഗം പ്രവചിക്കാനാണ് ഞങ്ങളുടെ ആഗ്രഹം
- ഞങ്ങളുടെ പക്കൽ ലേബൽ ചെയ്ത ഡാറ്റയുണ്ട്
- ഞങ്ങൾക്ക് 100K-ൽ താഴെ സാമ്പിളുകളുണ്ട്
- ✨ നമുക്ക് Linear SVC തിരഞ്ഞെടുക്കാം
- അത് പ്രവർത്തിച്ചില്ലെങ്കിൽ, ഞങ്ങളുടെ പക്കൽ സംഖ്യാത്മക ഡാറ്റയുള്ളതിനാൽ
    - ✨ KNeighbors Classifier പരീക്ഷിക്കാം 
      - അതും പ്രവർത്തിച്ചില്ലെങ്കിൽ, ✨ SVC, ✨ Ensemble Classifiers എന്നിവ പരീക്ഷിക്കുക

പിന്തുടരാൻ വളരെ സഹായകരമായൊരു പാതയാണിത്.

## വ്യായാമം - ഡാറ്റ വിഭജിക്കുക

ഈ പാത പിന്തുടർന്ന്, ഉപയോഗിക്കാനുള്ള ചില ലൈബ്രറികൾ ഇംപോർട്ട് ചെയ്തുകൊണ്ട് തുടങ്ങണം.

1. ആവശ്യമായ ലൈബ്രറികൾ ഇംപോർട്ട് ചെയ്യുക:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. നിങ്ങളുടെ പരിശീലന ഡാറ്റയും പരീക്ഷണ ഡാറ്റയും വിഭജിക്കുക:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

പരീക്ഷണ സെറ്റ് റീസാംപിൾ ചെയ്യാതെ സൂക്ഷിക്കുക; അതിൽ സ്വാഭാവിക ക്ലാസ് വിതരണമുള്ള യഥാർത്ഥ പാചകക്കുറിപ്പുകൾ മാത്രം ഉണ്ടായിരിക്കണം. മൂല്യനിർണ്ണയത്തിലേക്ക് വിവരങ്ങൾ ചോർന്നുപോകുന്നത് ഒഴിവാക്കാൻ, വിഭജനത്തിനു ശേഷം പരിശീലന ഡാറ്റയിൽ മാത്രം SMOTE പ്രവർത്തിപ്പിക്കണം. താഴെയുള്ള ഫലങ്ങൾ ഉദാഹരണങ്ങളാണ്; ലൈബ്രറി പതിപ്പുകളും വർഗ്ഗീകരണ രീതിയുടെ യാദൃച്ഛികതയും അനുസരിച്ച് സ്കോറുകൾ മാറാം.

## Linear SVC വർഗ്ഗീകരണ രീതി

Support-Vector ക്ലസ്റ്ററിംഗ് (SVC) എന്നത് ML സാങ്കേതികവിദ്യകളിലെ Support-Vector machines കുടുംബത്തിലെ ഒരു ഉപവിഭാഗമാണ് (ഇവയെക്കുറിച്ച് താഴെ കൂടുതൽ അറിയുക). ഈ രീതിയിൽ, ലേബലുകൾ എങ്ങനെ ക്ലസ്റ്റർ ചെയ്യണമെന്ന് തീരുമാനിക്കാൻ ഒരു 'kernel' തിരഞ്ഞെടുക്കാം. 'C' പാരാമീറ്റർ പാരാമീറ്ററുകളുടെ സ്വാധീനം നിയന്ത്രിക്കുന്ന 'regularization'-നെ സൂചിപ്പിക്കുന്നു. kernel ഇവയിൽ ഒന്നായിരിക്കാം [നിരവധി](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); ഇവിടെ linear SVC പ്രയോജനപ്പെടുത്തുന്നുവെന്ന് ഉറപ്പാക്കാൻ അതിനെ 'linear' ആയി സജ്ജീകരിക്കുന്നു. Probability-യുടെ ഡിഫോൾട്ട് മൂല്യം 'false' ആണ്; സാധ്യതാ കണക്കുകൾ ലഭിക്കാൻ ഇവിടെ അത് 'true' ആയി സജ്ജീകരിക്കുന്നു. സാധ്യതകൾ ലഭിക്കാൻ ഡാറ്റ ഷഫിൾ ചെയ്യുന്നതിനായി random state '0' ആയി സജ്ജീകരിക്കുന്നു.

### വ്യായാമം - linear SVC പ്രയോഗിക്കുക

വർഗ്ഗീകരണ രീതികളുടെ ഒരു അറേ സൃഷ്ടിച്ചുകൊണ്ട് തുടങ്ങുക. പരീക്ഷിക്കുന്നതിനനുസരിച്ച് ഈ അറേയിലേക്ക് ക്രമേണ കൂടുതൽ രീതികൾ ചേർക്കും. 

1. Linear SVC ഉപയോഗിച്ച് തുടങ്ങുക:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC ഉപയോഗിച്ച് നിങ്ങളുടെ മോഡലിനെ പരിശീലിപ്പിച്ച് ഒരു റിപ്പോർട്ട് പ്രിന്റ് ചെയ്യുക:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    ഫലം വളരെ മികച്ചതാണ്:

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

## K-Neighbors വർഗ്ഗീകരണ രീതി

K-Neighbors എന്നത് "neighbors" കുടുംബത്തിലെ ML രീതികളുടെ ഭാഗമാണ്; മേൽനോട്ടത്തോടെയുള്ളതും മേൽനോട്ടമില്ലാത്തതുമായ പഠനങ്ങൾക്ക് ഇവ ഉപയോഗിക്കാം. ഈ രീതിയിൽ, മുൻകൂട്ടി നിശ്ചയിച്ച എണ്ണം പോയിന്റുകൾ സൃഷ്ടിക്കുകയും അവയ്ക്ക് ചുറ്റുമുള്ള ഡാറ്റ ശേഖരിക്കുകയും ചെയ്യുന്നു; അതുവഴി ഡാറ്റയ്ക്കായി പൊതുവായ ലേബലുകൾ പ്രവചിക്കാം.

### വ്യായാമം - K-Neighbors വർഗ്ഗീകരണ രീതി പ്രയോഗിക്കുക

മുൻപത്തെ വർഗ്ഗീകരണ രീതി മികച്ചതായിരുന്നു, ഡാറ്റയോടൊപ്പം നന്നായി പ്രവർത്തിക്കുകയും ചെയ്തു; എന്നാൽ കൂടുതൽ കൃത്യത നേടാനാകുമോ എന്ന് നോക്കാം. K-Neighbors വർഗ്ഗീകരണ രീതി പരീക്ഷിക്കുക.

1. നിങ്ങളുടെ വർഗ്ഗീകരണ രീതികളുടെ അറേയിലേക്ക് ഒരു വരി ചേർക്കുക (Linear SVC ഇനത്തിനുശേഷം ഒരു കോമ ചേർക്കുക):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    ഫലം കുറച്ചുകൂടി മോശമാണ്:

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

    ✅ ഇതിനെക്കുറിച്ച് പഠിക്കുക [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector വർഗ്ഗീകരണ രീതികൾ ഇതിന്റെ ഭാഗമാണ് [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) വർഗ്ഗീകരണത്തിനും റിഗ്രഷൻ ജോലികൾക്കും ഉപയോഗിക്കുന്ന ML രീതികളുടെ കുടുംബം. രണ്ട് വിഭാഗങ്ങൾക്കിടയിലെ ദൂരം പരമാവധിയാക്കാൻ SVM-കൾ "പരിശീലന ഉദാഹരണങ്ങളെ സ്ഥലത്തിലെ പോയിന്റുകളായി മാപ്പ് ചെയ്യുന്നു". തുടർന്ന് വരുന്ന ഡാറ്റ ഈ സ്ഥലത്തേക്ക് മാപ്പ് ചെയ്യുന്നതിനാൽ അതിന്റെ വിഭാഗം പ്രവചിക്കാനാകും.

### വ്യായാമം - Support Vector Classifier പ്രയോഗിക്കുക

Support Vector Classifier ഉപയോഗിച്ച് കുറച്ചുകൂടി കൃത്യത നേടാൻ ശ്രമിക്കാം.

1. K-Neighbors ഇനത്തിനു ശേഷം ഒരു കോമ ചേർക്കുക, തുടർന്ന് ഈ വരി ചേർക്കുക:

    ```python
    'SVC': SVC(),
    ```

    ഫലം വളരെ മികച്ചതാണ്!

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

    ✅ ഇതിനെക്കുറിച്ച് പഠിക്കുക [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

മുൻപത്തെ പരീക്ഷണം വളരെ മികച്ചതായിരുന്നെങ്കിലും, നമുക്ക് പാതയുടെ അവസാനംവരെ പോകാം. ചില 'Ensemble Classifiers, പ്രത്യേകിച്ച് Random Forest, AdaBoost എന്നിവ പരീക്ഷിക്കാം:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

ഒരേ യഥാർത്ഥ പരീക്ഷണ പാചകക്കുറിപ്പുകളിൽ Random Forest-ഉം AdaBoost-ഉം താരതമ്യം ചെയ്യാൻ ഫലങ്ങൾ സഹായിക്കുന്നു:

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

✅ ഇതിനെക്കുറിച്ച് പഠിക്കുക [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

ഈ മെഷീൻ ലേണിംഗ് രീതി മോഡലിന്റെ ഗുണനിലവാരം മെച്ചപ്പെടുത്താൻ "നിരവധി അടിസ്ഥാന എസ്റ്റിമേറ്ററുകളുടെ പ്രവചനങ്ങൾ സംയോജിപ്പിക്കുന്നു". ഞങ്ങളുടെ ഉദാഹരണത്തിൽ Random Trees-ഉം AdaBoost-ഉം ഉപയോഗിച്ചു. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)എന്ന ശരാശരി കണക്കാക്കൽ രീതി, അമിതമായി പൊരുത്തപ്പെടുന്നത് ഒഴിവാക്കാൻ യാദൃച്ഛികത ചേർത്ത 'decision trees'-ന്റെ ഒരു 'വനം' നിർമ്മിക്കുന്നു. ഇതിലെ n_estimators പാരാമീറ്റർ മരങ്ങളുടെ എണ്ണമായി സജ്ജീകരിച്ചിരിക്കുന്നു.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) ഒരു ഡാറ്റാസെറ്റിൽ ഒരു വർഗ്ഗീകരണ രീതിയെ പരിശീലിപ്പിക്കുകയും തുടർന്ന് അതേ ഡാറ്റാസെറ്റിൽ ആ രീതിയുടെ പകർപ്പുകൾ പരിശീലിപ്പിക്കുകയും ചെയ്യുന്നു. തെറ്റായി വർഗ്ഗീകരിച്ച ഇനങ്ങളുടെ വെയ്റ്റുകളിൽ ശ്രദ്ധ കേന്ദ്രീകരിച്ച്, അടുത്ത വർഗ്ഗീകരണ രീതി തെറ്റുകൾ തിരുത്തുന്ന വിധം ഫിറ്റിംഗ് ക്രമീകരിക്കുന്നു.

---

## 🚀 വെല്ലുവിളി

ഈ സാങ്കേതികവിദ്യകളിൽ ഓരോന്നിനും നിങ്ങൾ ക്രമീകരിക്കാവുന്ന അനവധി പാരാമീറ്ററുകളുണ്ട്. ഓരോന്നിന്റെയും ഡിഫോൾട്ട് പാരാമീറ്ററുകൾ അന്വേഷിച്ച് അവ ക്രമീകരിക്കുന്നത് മോഡലിന്റെ ഗുണനിലവാരത്തിന് എന്താണ് അർത്ഥമാക്കുകയെന്ന് ചിന്തിക്കുക.

## [പാഠത്തിനു ശേഷമുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## ആവർത്തനവും സ്വയംപഠനവും

ഈ പാഠങ്ങളിൽ ധാരാളം സാങ്കേതിക പദങ്ങളുണ്ട്; അതിനാൽ അവലോകനം ചെയ്യാൻ കുറച്ച് സമയം ചെലവഴിക്കുക [ഈ പട്ടിക](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ഉപയോഗപ്രദമായ പദങ്ങളുടെ!

## അസൈൻമെന്റ് 

[പാരാമീറ്ററുകൾ പരീക്ഷിച്ചുനോക്കൽ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->