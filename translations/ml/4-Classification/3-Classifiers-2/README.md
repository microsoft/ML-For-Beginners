# വിഭവവർഗ്ഗ ക്ലാസിഫയറുകൾ 2

ഈ രണ്ടാമത്തെ വർഗ്ഗീകരണ പാഠത്തിൽ, സംഖ്യാത്മക ഡാറ്റ വർഗ്ഗീകരിക്കാനുള്ള കൂടുതൽ മാർഗങ്ങൾ നിങ്ങൾ പരിശോധിക്കും. ഒരു ക്ലാസിഫയറിനു പകരം മറ്റൊന്ന് തിരഞ്ഞെടുക്കുന്നതിന്റെ പ്രത്യാഘാതങ്ങളെക്കുറിച്ചും നിങ്ങൾ പഠിക്കും.

## [പാഠത്തിന് മുമ്പുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### മുൻവ്യവസ്ഥ

മുമ്പത്തെ പാഠങ്ങൾ നിങ്ങൾ പൂർത്തിയാക്കിയിട്ടുണ്ടെന്നും വൃത്തിയാക്കിയ ഡാറ്റാസെറ്റ് നിങ്ങളുടെ `data` എന്ന പേരുള്ള ഫോൾഡറിൽ ഉണ്ടെന്നും ഞങ്ങൾ കരുതുന്നു _cleaned_cuisines.csv_ ഈ 4 പാഠങ്ങളുള്ള ഫോൾഡറിന്റെ റൂട്ടിൽ.

### തയ്യാറെടുപ്പ്

ഞങ്ങൾ നിങ്ങളുടെ _notebook.ipynb_ ഫയൽ വൃത്തിയാക്കിയ ഡാറ്റാസെറ്റിനൊപ്പം ലോഡ് ചെയ്ത് X, y ഡാറ്റാഫ്രെയിമുകളായി വിഭജിച്ചിട്ടുണ്ട്; മോഡൽ നിർമ്മാണ പ്രക്രിയ ആരംഭിക്കാൻ അവ തയ്യാറാണ്.

## ഒരു വർഗ്ഗീകരണ ഭൂപടം

മുമ്പ്, Microsoft-ന്റെ ചീറ്റ് ഷീറ്റ് ഉപയോഗിച്ച് ഡാറ്റ വർഗ്ഗീകരിക്കുമ്പോൾ നിങ്ങൾക്കുള്ള വിവിധ ഓപ്ഷനുകളെക്കുറിച്ച് പഠിച്ചു. Scikit-learn-ലും ഇതിന് സമാനമായ, എന്നാൽ കൂടുതൽ വിശദമായ ഒരു ചീറ്റ് ഷീറ്റുണ്ട്; അത് നിങ്ങളുടെ എസ്റ്റിമേറ്ററുകളുടെ എണ്ണം കൂടുതൽ ചുരുക്കാൻ സഹായിക്കും (ക്ലാസിഫയറുകൾക്കുള്ള മറ്റൊരു പദം):

![Scikit-learn-ൽ നിന്നുള്ള ML മാപ്പ്](../../../../translated_images/ml/map.e963a6a51349425a.webp)
> സൂചന: [ഈ മാപ്പ് ഓൺലൈനിൽ സന്ദർശിച്ച്](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ഡോക്യുമെന്റേഷൻ വായിക്കാൻ പാതയിലെ ഓരോ ഘട്ടത്തിലും ക്ലിക്ക് ചെയ്യുക.

### പദ്ധതി

നിങ്ങളുടെ ഡാറ്റയെക്കുറിച്ച് വ്യക്തമായ ധാരണയുണ്ടായാൽ ഈ മാപ്പ് വളരെ സഹായകരമാണ്; തീരുമാനത്തിലെത്താൻ അതിന്റെ പാതകളിലൂടെ 'നടക്കാം':

- നമ്മുടെ പക്കൽ >50 സാമ്പിളുകൾ
- ഒരു വിഭാഗം പ്രവചിക്കണം
- ലേബൽ ചെയ്ത ഡാറ്റയുണ്ട്
- 100K-ൽ താഴെ സാമ്പിളുകളുണ്ട്
- ✨ നമുക്ക് Linear SVC തിരഞ്ഞെടുക്കാം
- അത് പ്രവർത്തിച്ചില്ലെങ്കിൽ, നമ്മുടെ പക്കൽ സംഖ്യാത്മക ഡാറ്റയുള്ളതിനാൽ
    - ✨ KNeighbors Classifier പരീക്ഷിക്കാം 
      - അതും പ്രവർത്തിച്ചില്ലെങ്കിൽ, ✨ SVC, ✨ Ensemble Classifiers എന്നിവ പരീക്ഷിക്കുക

പിന്തുടരാൻ വളരെ സഹായകരമായ പാതയാണിത്.

## വ്യായാമം - ഡാറ്റ വിഭജിക്കുക

ഈ പാത പിന്തുടർന്ന്, ഉപയോഗിക്കാനുള്ള ചില ലൈബ്രറികൾ ഇറക്കുമതി ചെയ്തുകൊണ്ട് നമുക്ക് തുടങ്ങാം.

1. ആവശ്യമായ ലൈബ്രറികൾ ഇറക്കുമതി ചെയ്യുക:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. നിങ്ങളുടെ പരിശീലന, പരീക്ഷണ ഡാറ്റ വിഭജിക്കുക:

    ```python
    X_train, X_test, y_train, y_test = train_test_split(cuisines_features_df, cuisines_label_df, test_size=0.3)
    ```

## Linear SVC ക്ലാസിഫയർ

Support-Vector ക്ലസ്റ്ററിംഗ് (SVC) ML സാങ്കേതികവിദ്യകളിലെ Support-Vector machines കുടുംബത്തിലെ ഒരു ഉപവിഭാഗമാണ് (ഇവയെക്കുറിച്ച് താഴെ കൂടുതൽ അറിയുക). ഈ രീതിയിൽ, ലേബലുകൾ എങ്ങനെ ക്ലസ്റ്റർ ചെയ്യണമെന്ന് നിശ്ചയിക്കാൻ ഒരു 'kernel' തിരഞ്ഞെടുക്കാം. 'C' പാരാമീറ്റർ, പാരാമീറ്ററുകളുടെ സ്വാധീനം നിയന്ത്രിക്കുന്ന 'regularization'-നെ സൂചിപ്പിക്കുന്നു. kernel ഇനിപ്പറയുന്നവയിൽ ഒന്നാകാം [നിരവധിയിലൊന്ന്](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); ഇവിടെ, Linear SVC ഉപയോഗിക്കുന്നുവെന്ന് ഉറപ്പാക്കാൻ അതിനെ 'linear' ആയി സജ്ജമാക്കുന്നു. Probability-യുടെ ഡിഫോൾട്ട് മൂല്യം 'false' ആണ്; സാധ്യതാ കണക്കുകൾ ശേഖരിക്കാൻ ഇവിടെ അതിനെ 'true' ആയി സജ്ജമാക്കുന്നു. സാധ്യതകൾ ലഭിക്കുന്നതിനായി ഡാറ്റ ഷഫിൾ ചെയ്യാൻ random state '0' ആയി സജ്ജമാക്കുന്നു.

### വ്യായാമം - linear SVC പ്രയോഗിക്കുക

ക്ലാസിഫയറുകളുടെ ഒരു അറേ സൃഷ്ടിച്ചുകൊണ്ട് തുടങ്ങുക. പരീക്ഷിക്കുന്തോറും ഈ അറേയിലേക്ക് ക്രമേണ ചേർക്കും. 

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
        print("Accuracy (train) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    ഫലം വളരെ നല്ലതാണ്:

    ```output
    Accuracy (train) for Linear SVC: 78.6% 
                  precision    recall  f1-score   support
    
         chinese       0.71      0.67      0.69       242
          indian       0.88      0.86      0.87       234
        japanese       0.79      0.74      0.76       254
          korean       0.85      0.81      0.83       242
            thai       0.71      0.86      0.78       227
    
        accuracy                           0.79      1199
       macro avg       0.79      0.79      0.79      1199
    weighted avg       0.79      0.79      0.79      1199
    ```

## K-Neighbors ക്ലാസിഫയർ

K-Neighbors എന്നത് മേൽനോട്ടമുള്ളതും അല്ലാത്തതുമായ പഠനത്തിന് ഉപയോഗിക്കാവുന്ന ML രീതികളിലെ "neighbors" കുടുംബത്തിന്റെ ഭാഗമാണ്. ഈ രീതിയിൽ, മുൻകൂട്ടി നിശ്ചയിച്ച എണ്ണം പോയിന്റുകൾ സൃഷ്ടിക്കുകയും അവയ്ക്കു ചുറ്റും ഡാറ്റ ശേഖരിക്കുകയും ചെയ്യുന്നു; ഇതിലൂടെ ഡാറ്റയ്ക്കായി പൊതുവായ ലേബലുകൾ പ്രവചിക്കാനാകും.

### വ്യായാമം - K-Neighbors ക്ലാസിഫയർ പ്രയോഗിക്കുക

മുമ്പത്തെ ക്ലാസിഫയർ നല്ലതായിരുന്നു, ഡാറ്റയോടൊപ്പം നന്നായി പ്രവർത്തിക്കുകയും ചെയ്തു; പക്ഷേ കൂടുതൽ കൃത്യത നേടാനാകുമോ എന്ന് നോക്കാം. K-Neighbors ക്ലാസിഫയർ പരീക്ഷിക്കുക.

1. നിങ്ങളുടെ ക്ലാസിഫയർ അറേയിലേക്ക് ഒരു വരി ചേർക്കുക (Linear SVC ഇനത്തിനുശേഷം ഒരു കോമ ചേർക്കുക):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    ഫലം കുറച്ചുകൂടി മോശമാണ്:

    ```output
    Accuracy (train) for KNN classifier: 73.8% 
                  precision    recall  f1-score   support
    
         chinese       0.64      0.67      0.66       242
          indian       0.86      0.78      0.82       234
        japanese       0.66      0.83      0.74       254
          korean       0.94      0.58      0.72       242
            thai       0.71      0.82      0.76       227
    
        accuracy                           0.74      1199
       macro avg       0.76      0.74      0.74      1199
    weighted avg       0.76      0.74      0.74      1199
    ```

    ✅ ഇതിനെക്കുറിച്ച് പഠിക്കുക [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector ക്ലാസിഫയറുകൾ ഇതിന്റെ ഭാഗമാണ് [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) വർഗ്ഗീകരണത്തിനും റിഗ്രഷൻ ജോലികൾക്കും ഉപയോഗിക്കുന്ന ML രീതികളുടെ കുടുംബം. SVM-കൾ "പരിശീലന ഉദാഹരണങ്ങളെ സ്ഥലത്തിലെ പോയിന്റുകളിലേക്ക് മാപ്പ് ചെയ്യുന്നു"; രണ്ട് വിഭാഗങ്ങൾക്കിടയിലെ ദൂരം പരമാവധിയാക്കാനാണിത്. തുടർന്ന് വരുന്ന ഡാറ്റയും ഈ സ്ഥലത്തേക്ക് മാപ്പ് ചെയ്യുന്നു, അതുവഴി അതിന്റെ വിഭാഗം പ്രവചിക്കാനാകും.

### വ്യായാമം - Support Vector Classifier പ്രയോഗിക്കുക

Support Vector Classifier ഉപയോഗിച്ച് കുറച്ചുകൂടി കൃത്യത നേടാൻ ശ്രമിക്കാം.

1. K-Neighbors ഇനത്തിനുശേഷം ഒരു കോമ ചേർക്കുക, തുടർന്ന് ഈ വരി ചേർക്കുക:

    ```python
    'SVC': SVC(),
    ```

    ഫലം വളരെ നല്ലതാണ്!

    ```output
    Accuracy (train) for SVC: 83.2% 
                  precision    recall  f1-score   support
    
         chinese       0.79      0.74      0.76       242
          indian       0.88      0.90      0.89       234
        japanese       0.87      0.81      0.84       254
          korean       0.91      0.82      0.86       242
            thai       0.74      0.90      0.81       227
    
        accuracy                           0.83      1199
       macro avg       0.84      0.83      0.83      1199
    weighted avg       0.84      0.83      0.83      1199
    ```

    ✅ ഇതിനെക്കുറിച്ച് പഠിക്കുക [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

മുമ്പത്തെ പരീക്ഷണം വളരെ നല്ലതായിരുന്നെങ്കിലും നമുക്ക് പാതയുടെ അവസാനം വരെ പോകാം. 'Ensemble Classifiers', പ്രത്യേകിച്ച് Random Forest, AdaBoost എന്നിവ പരീക്ഷിക്കാം:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

ഫലം വളരെ നല്ലതാണ്, പ്രത്യേകിച്ച് Random Forest-ന്:

```output
Accuracy (train) for RFST: 84.5% 
              precision    recall  f1-score   support

     chinese       0.80      0.77      0.78       242
      indian       0.89      0.92      0.90       234
    japanese       0.86      0.84      0.85       254
      korean       0.88      0.83      0.85       242
        thai       0.80      0.87      0.83       227

    accuracy                           0.84      1199
   macro avg       0.85      0.85      0.84      1199
weighted avg       0.85      0.84      0.84      1199

Accuracy (train) for ADA: 72.4% 
              precision    recall  f1-score   support

     chinese       0.64      0.49      0.56       242
      indian       0.91      0.83      0.87       234
    japanese       0.68      0.69      0.69       254
      korean       0.73      0.79      0.76       242
        thai       0.67      0.83      0.74       227

    accuracy                           0.72      1199
   macro avg       0.73      0.73      0.72      1199
weighted avg       0.73      0.72      0.72      1199
```

✅ ഇതിനെക്കുറിച്ച് പഠിക്കുക [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

മോഡലിന്റെ ഗുണനിലവാരം മെച്ചപ്പെടുത്താൻ ഈ മെഷീൻ ലേണിങ് രീതി "നിരവധി അടിസ്ഥാന എസ്റ്റിമേറ്ററുകളുടെ പ്രവചനങ്ങൾ സംയോജിപ്പിക്കുന്നു". നമ്മുടെ ഉദാഹരണത്തിൽ, Random Trees, AdaBoost എന്നിവയാണ് ഉപയോഗിച്ചത്. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), ശരാശരി കണക്കാക്കുന്ന ഒരു രീതി, ഓവർഫിറ്റിങ് ഒഴിവാക്കാൻ ക്രമരഹിതത ഉൾപ്പെടുത്തിയ 'decision trees' കൊണ്ടുള്ള ഒരു 'forest' നിർമ്മിക്കുന്നു. ഇതിലെ n_estimators പാരാമീറ്റർ, മരങ്ങളുടെ എണ്ണമായി സജ്ജീകരിക്കുന്നു.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) ഒരു ഡാറ്റാസെറ്റിൽ ഒരു ക്ലാസിഫയറിനെ ഘടിപ്പിക്കുകയും തുടർന്ന് അതേ ഡാറ്റാസെറ്റിലേക്ക് ആ ക്ലാസിഫയറിന്റെ പകർപ്പുകൾ ഘടിപ്പിക്കുകയും ചെയ്യുന്നു. തെറ്റായി വർഗ്ഗീകരിച്ച ഇനങ്ങളുടെ വെയ്റ്റുകൾക്ക് ഇത് പ്രാധാന്യം നൽകി, അടുത്ത ക്ലാസിഫയറിന്റെ ഘടിപ്പിക്കൽ തിരുത്തുന്നതിനായി ക്രമീകരിക്കുന്നു.

---

## 🚀വെല്ലുവിളി

ഈ സാങ്കേതികതകളിൽ ഓരോന്നിനും ക്രമീകരിക്കാവുന്ന നിരവധി പാരാമീറ്ററുകളുണ്ട്. ഓരോന്നിന്റെയും ഡിഫോൾട്ട് പാരാമീറ്ററുകൾ അന്വേഷിച്ച്, അവ മാറ്റുന്നത് മോഡലിന്റെ ഗുണനിലവാരത്തെ എങ്ങനെ ബാധിക്കുമെന്ന് ചിന്തിക്കുക.

## [പാഠത്തിന് ശേഷമുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## ആവർത്തനപഠനവും സ്വയംപഠനവും

ഈ പാഠങ്ങളിൽ സാങ്കേതിക പദങ്ങൾ ധാരാളമുണ്ട്; അതിനാൽ അവലോകനം ചെയ്യാൻ ഒരു നിമിഷം ചെലവഴിക്കൂ [ഈ പട്ടിക](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ഉപയോഗപ്രദമായ പദങ്ങളുടെ!

## അസൈൻമെന്റ് 

[പാരാമീറ്റർ പരീക്ഷണം](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->