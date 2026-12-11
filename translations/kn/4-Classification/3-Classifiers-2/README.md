# ಪಾಕಪದ್ಧತಿ ವರ್ಗೀಕಾರಕಗಳು 2

ಈ ಎರಡನೇ ವರ್ಗೀಕರಣ ಪಾಠದಲ್ಲಿ, ಸಂಖ್ಯಾತ್ಮಕ ಡೇಟಾವನ್ನು ವರ್ಗೀಕರಿಸುವ ಇನ್ನಷ್ಟು ವಿಧಾನಗಳನ್ನು ನೀವು ಅನ್ವೇಷಿಸುವಿರಿ. ಒಂದು ವರ್ಗೀಕಾರಕದ ಬದಲಿಗೆ ಮತ್ತೊಂದನ್ನು ಆಯ್ಕೆ ಮಾಡುವುದರಿಂದ ಉಂಟಾಗುವ ಪರಿಣಾಮಗಳ ಬಗ್ಗೆಯೂ ನೀವು ಕಲಿಯುವಿರಿ.

## [ಪೂರ್ವ-ಉಪನ್ಯಾಸ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### ಪೂರ್ವಾಪೇಕ್ಷೆ

ನೀವು ಹಿಂದಿನ ಪಾಠಗಳನ್ನು ಪೂರ್ಣಗೊಳಿಸಿದ್ದೀರಿ ಮತ್ತು ಈ 4-ಪಾಠಗಳ ಫೋಲ್ಡರ್‌ನ ಮೂಲದಲ್ಲಿರುವ `data` ಫೋಲ್ಡರ್‌ನಲ್ಲಿ _cleaned_cuisines.csv_ ಎಂಬ ಸ್ವಚ್ಛಗೊಳಿಸಿದ ಡೇಟಾಸೆಟ್ ಹೊಂದಿದ್ದೀರಿ ಎಂದು ನಾವು ಭಾವಿಸುತ್ತೇವೆ.

### ತಯಾರಿ

ಸ್ವಚ್ಛಗೊಳಿಸಿದ ಡೇಟಾಸೆಟ್ ಹೊಂದಿರುವ ನಿಮ್ಮ _notebook.ipynb_ ಫೈಲ್ ಅನ್ನು ನಾವು ಲೋಡ್ ಮಾಡಿ, ಅದನ್ನು X ಮತ್ತು y ಡೇಟಾಫ್ರೇಮ್‌ಗಳಾಗಿ ವಿಭಜಿಸಿದ್ದೇವೆ. ಅವು ಮಾದರಿ ನಿರ್ಮಾಣ ಪ್ರಕ್ರಿಯೆಗೆ ಸಿದ್ಧವಾಗಿವೆ.

## ವರ್ಗೀಕರಣ ನಕ್ಷೆ

ಈ ಹಿಂದೆ, Microsoft‌ನ ಚೀಟ್ ಶೀಟ್ ಬಳಸಿ ಡೇಟಾವನ್ನು ವರ್ಗೀಕರಿಸುವಾಗ ನಿಮಗೆ ಲಭ್ಯವಿರುವ ವಿವಿಧ ಆಯ್ಕೆಗಳ ಬಗ್ಗೆ ನೀವು ಕಲಿತಿದ್ದೀರಿ. Scikit-learn ಇದೇ ರೀತಿಯ, ಆದರೆ ಹೆಚ್ಚು ವಿವರವಾದ ಚೀಟ್ ಶೀಟ್ ಅನ್ನು ಒದಗಿಸುತ್ತದೆ; ಇದು ನಿಮ್ಮ ಅಂದಾಜಕಗಳನ್ನು (ವರ್ಗೀಕಾರಕಗಳಿಗೆ ಬಳಸುವ ಮತ್ತೊಂದು ಪದ) ಇನ್ನಷ್ಟು ಸೀಮಿತಗೊಳಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ:

![Scikit-learn‌ನ ML ನಕ್ಷೆ](../../../../translated_images/kn/map.e963a6a51349425a.webp)
> ಸಲಹೆ: [ಈ ನಕ್ಷೆಯನ್ನು ಆನ್‌ಲೈನ್‌ನಲ್ಲಿ ನೋಡಿ](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ಮತ್ತು ದಸ್ತಾವೇಜನ್ನು ಓದಲು ಮಾರ್ಗದಲ್ಲಿನ ಆಯ್ಕೆಗಳ ಮೇಲೆ ಕ್ಲಿಕ್ ಮಾಡಿ.

### ಯೋಜನೆ

ನಿಮ್ಮ ಡೇಟಾದ ಬಗ್ಗೆ ಸ್ಪಷ್ಟ ತಿಳುವಳಿಕೆ ಇದ್ದಾಗ ಈ ನಕ್ಷೆ ಬಹಳ ಉಪಯುಕ್ತವಾಗುತ್ತದೆ; ಏಕೆಂದರೆ ನಿರ್ಧಾರಕ್ಕೆ ಬರಲು ಅದರ ಮಾರ್ಗಗಳನ್ನು ನೀವು ಅನುಸರಿಸಬಹುದು:

- ನಮ್ಮಲ್ಲಿ >50 ಮಾದರಿಗಳಿವೆ
- ನಾವು ಒಂದು ವರ್ಗವನ್ನು ಊಹಿಸಲು ಬಯಸುತ್ತೇವೆ
- ನಮ್ಮಲ್ಲಿ ಲೇಬಲ್ ಮಾಡಲಾದ ಡೇಟಾ ಇದೆ
- ನಮ್ಮಲ್ಲಿ 100K ಗಿಂತ ಕಡಿಮೆ ಮಾದರಿಗಳಿವೆ
- ✨ ನಾವು Linear SVC ಅನ್ನು ಆಯ್ಕೆ ಮಾಡಬಹುದು
- ಅದು ಕೆಲಸ ಮಾಡದಿದ್ದರೆ, ನಮ್ಮಲ್ಲಿ ಸಂಖ್ಯಾತ್ಮಕ ಡೇಟಾ ಇರುವುದರಿಂದ
    - ನಾವು ✨ KNeighbors Classifier ಅನ್ನು ಪ್ರಯತ್ನಿಸಬಹುದು 
      - ಅದು ಕೆಲಸ ಮಾಡದಿದ್ದರೆ, ✨ SVC ಮತ್ತು ✨ Ensemble Classifiers ಅನ್ನು ಪ್ರಯತ್ನಿಸಿ

ಅನುಸರಿಸಲು ಇದು ಬಹಳ ಉಪಯುಕ್ತವಾದ ಮಾರ್ಗವಾಗಿದೆ.

## ಅಭ್ಯಾಸ - ಡೇಟಾವನ್ನು ವಿಭಜಿಸಿ

ಈ ಮಾರ್ಗವನ್ನು ಅನುಸರಿಸಿ, ಬಳಸಲು ಕೆಲವು ಲೈಬ್ರರಿಗಳನ್ನು ಆಮದು ಮಾಡಿಕೊಳ್ಳುವ ಮೂಲಕ ನಾವು ಪ್ರಾರಂಭಿಸಬೇಕು.

1. ಅಗತ್ಯವಿರುವ ಲೈಬ್ರರಿಗಳನ್ನು ಆಮದು ಮಾಡಿಕೊಳ್ಳಿ:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. ನಿಮ್ಮ ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಡೇಟಾವನ್ನು ವಿಭಜಿಸಿ:

    ```python
    X_train, X_test, y_train, y_test = train_test_split(cuisines_features_df, cuisines_label_df, test_size=0.3)
    ```

## Linear SVC ವರ್ಗೀಕಾರಕ

Support-Vector clustering (SVC), Support-Vector machines ಎಂಬ ML ತಂತ್ರಗಳ ಕುಟುಂಬದ ಒಂದು ಭಾಗವಾಗಿದೆ (ಇವುಗಳ ಬಗ್ಗೆ ಕೆಳಗೆ ಇನ್ನಷ್ಟು ತಿಳಿಯಿರಿ). ಈ ವಿಧಾನದಲ್ಲಿ, ಲೇಬಲ್‌ಗಳನ್ನು ಹೇಗೆ ಗುಂಪು ಮಾಡಬೇಕೆಂದು ನಿರ್ಧರಿಸಲು ನೀವು ಒಂದು 'ಕರ್ನಲ್' ಅನ್ನು ಆಯ್ಕೆ ಮಾಡಬಹುದು. 'C' ಪ್ಯಾರಾಮೀಟರ್ 'ರೆಗ್ಯುಲರೈಸೇಶನ್' ಅನ್ನು ಸೂಚಿಸುತ್ತದೆ; ಇದು ಪ್ಯಾರಾಮೀಟರ್‌ಗಳ ಪ್ರಭಾವವನ್ನು ನಿಯಂತ್ರಿಸುತ್ತದೆ. ಕರ್ನಲ್ [ಹಲವು ಆಯ್ಕೆಗಳಲ್ಲಿ](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC) ಒಂದಾಗಿರಬಹುದು; ಇಲ್ಲಿ ನಾವು ರೇಖೀಯ SVC ಬಳಸುವುದನ್ನು ಖಚಿತಪಡಿಸಲು ಅದನ್ನು 'linear' ಎಂದು ಹೊಂದಿಸಿದ್ದೇವೆ. Probability ಪೂರ್ವನಿಯೋಜಿತವಾಗಿ 'false' ಆಗಿರುತ್ತದೆ; ಸಂಭವನೀಯತೆಯ ಅಂದಾಜುಗಳನ್ನು ಸಂಗ್ರಹಿಸಲು ಇಲ್ಲಿ ಅದನ್ನು 'true' ಎಂದು ಹೊಂದಿಸಿದ್ದೇವೆ. ಸಂಭವನೀಯತೆಗಳನ್ನು ಪಡೆಯಲು ಡೇಟಾವನ್ನು ಷಫಲ್ ಮಾಡಲು ನಾವು random state ಅನ್ನು '0' ಎಂದು ಹೊಂದಿಸಿದ್ದೇವೆ.

### ಅಭ್ಯಾಸ - Linear SVC ಅನ್ವಯಿಸಿ

ವರ್ಗೀಕಾರಕಗಳ ಒಂದು ಅರೇ ರಚಿಸುವ ಮೂಲಕ ಪ್ರಾರಂಭಿಸಿ. ನಾವು ಪರೀಕ್ಷಿಸುತ್ತಾ ಹೋದಂತೆ ಈ ಅರೇಗೆ ಹಂತ ಹಂತವಾಗಿ ಸೇರಿಸುವಿರಿ. 

1. Linear SVC ಯಿಂದ ಪ್ರಾರಂಭಿಸಿ:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC ಬಳಸಿ ನಿಮ್ಮ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿ ಮತ್ತು ವರದಿಯನ್ನು ಮುದ್ರಿಸಿ:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (train) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    ಫಲಿತಾಂಶ ಬಹಳ ಉತ್ತಮವಾಗಿದೆ:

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

## K-Neighbors ವರ್ಗೀಕಾರಕ

K-Neighbors ಎಂಬುದು ML ವಿಧಾನಗಳ "neighbors" ಕುಟುಂಬದ ಭಾಗವಾಗಿದ್ದು, ಇದನ್ನು ಮೇಲ್ವಿಚಾರಿತ ಮತ್ತು ಮೇಲ್ವಿಚಾರಣೆಯಿಲ್ಲದ ಕಲಿಕೆ ಎರಡಕ್ಕೂ ಬಳಸಬಹುದು. ಈ ವಿಧಾನದಲ್ಲಿ, ಪೂರ್ವನಿರ್ಧರಿತ ಸಂಖ್ಯೆಯ ಬಿಂದುಗಳನ್ನು ರಚಿಸಿ, ಅವುಗಳ ಸುತ್ತಲೂ ಡೇಟಾವನ್ನು ಸಂಗ್ರಹಿಸಲಾಗುತ್ತದೆ. ಇದರಿಂದ ಡೇಟಾಗೆ ಸಾಮಾನ್ಯೀಕೃತ ಲೇಬಲ್‌ಗಳನ್ನು ಊಹಿಸಬಹುದು.

### ಅಭ್ಯಾಸ - K-Neighbors ವರ್ಗೀಕಾರಕವನ್ನು ಅನ್ವಯಿಸಿ

ಹಿಂದಿನ ವರ್ಗೀಕಾರಕ ಉತ್ತಮವಾಗಿತ್ತು ಮತ್ತು ಡೇಟಾದೊಂದಿಗೆ ಚೆನ್ನಾಗಿ ಕೆಲಸ ಮಾಡಿತು; ಆದರೆ ಬಹುಶಃ ನಾವು ಇನ್ನೂ ಉತ್ತಮ ನಿಖರತೆಯನ್ನು ಪಡೆಯಬಹುದು. K-Neighbors ವರ್ಗೀಕಾರಕವನ್ನು ಪ್ರಯತ್ನಿಸಿ.

1. ನಿಮ್ಮ ವರ್ಗೀಕಾರಕಗಳ ಅರೇಗೆ ಒಂದು ಸಾಲನ್ನು ಸೇರಿಸಿ (Linear SVC ಅಂಶದ ನಂತರ ಅಲ್ಪವಿರಾಮ ಸೇರಿಸಿ):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    ಫಲಿತಾಂಶ ಸ್ವಲ್ಪ ಕೆಟ್ಟದಾಗಿದೆ:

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

    ✅ [K-Neighbors ಬಗ್ಗೆ ತಿಳಿಯಿರಿ](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector ವರ್ಗೀಕಾರಕ

Support-Vector ವರ್ಗೀಕಾರಕಗಳು, ವರ್ಗೀಕರಣ ಮತ್ತು ರಿಗ್ರೆಶನ್ ಕಾರ್ಯಗಳಿಗೆ ಬಳಸುವ ML ವಿಧಾನಗಳ [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ಕುಟುಂಬದ ಭಾಗವಾಗಿವೆ. SVMಗಳು "ತರಬೇತಿ ಉದಾಹರಣೆಗಳನ್ನು ಸ್ಥಳದಲ್ಲಿನ ಬಿಂದುಗಳಿಗೆ ನಕ್ಷೆಗೊಳಿಸುತ್ತವೆ"; ಇದರಿಂದ ಎರಡು ವರ್ಗಗಳ ನಡುವಿನ ಅಂತರವನ್ನು ಗರಿಷ್ಠಗೊಳಿಸಲಾಗುತ್ತದೆ. ನಂತರದ ಡೇಟಾವನ್ನು ಈ ಸ್ಥಳಕ್ಕೆ ನಕ್ಷೆಗೊಳಿಸಲಾಗುತ್ತದೆ, ಇದರಿಂದ ಅದರ ವರ್ಗವನ್ನು ಊಹಿಸಬಹುದು.

### ಅಭ್ಯಾಸ - Support Vector ವರ್ಗೀಕಾರಕವನ್ನು ಅನ್ವಯಿಸಿ

Support Vector ವರ್ಗೀಕಾರಕದೊಂದಿಗೆ ಸ್ವಲ್ಪ ಉತ್ತಮ ನಿಖರತೆಯನ್ನು ಪಡೆಯಲು ಪ್ರಯತ್ನಿಸೋಣ.

1. K-Neighbors ಅಂಶದ ನಂತರ ಅಲ್ಪವಿರಾಮ ಸೇರಿಸಿ, ನಂತರ ಈ ಸಾಲನ್ನು ಸೇರಿಸಿ:

    ```python
    'SVC': SVC(),
    ```

    ಫಲಿತಾಂಶ ಬಹಳ ಉತ್ತಮವಾಗಿದೆ!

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

    ✅ [Support-Vectors ಬಗ್ಗೆ ತಿಳಿಯಿರಿ](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble ವರ್ಗೀಕಾರಕಗಳು

ಹಿಂದಿನ ಪರೀಕ್ಷೆ ಸಾಕಷ್ಟು ಉತ್ತಮವಾಗಿದ್ದರೂ, ಮಾರ್ಗದ ಕೊನೆಯವರೆಗೂ ಸಾಗೋಣ. ಕೆಲವು 'Ensemble Classifiers' ಅನ್ನು ಪ್ರಯತ್ನಿಸೋಣ; ನಿರ್ದಿಷ್ಟವಾಗಿ Random Forest ಮತ್ತು AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

ಫಲಿತಾಂಶ ಬಹಳ ಉತ್ತಮವಾಗಿದೆ, ವಿಶೇಷವಾಗಿ Random Forest:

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

✅ [Ensemble Classifiers ಬಗ್ಗೆ ತಿಳಿಯಿರಿ](https://scikit-learn.org/stable/modules/ensemble.html)

ಈ ಯಂತ್ರ ಕಲಿಕೆ ವಿಧಾನವು ಮಾದರಿಯ ಗುಣಮಟ್ಟವನ್ನು ಸುಧಾರಿಸಲು "ಹಲವು ಮೂಲ ಅಂದಾಜಕಗಳ ಊಹೆಗಳನ್ನು ಸಂಯೋಜಿಸುತ್ತದೆ". ನಮ್ಮ ಉದಾಹರಣೆಯಲ್ಲಿ, ನಾವು Random Trees ಮತ್ತು AdaBoost ಅನ್ನು ಬಳಸಿದ್ದೇವೆ. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), ಸರಾಸರಿ ಆಧಾರಿತ ವಿಧಾನವಾಗಿದ್ದು, ಅತಿಯಾಗಿ ಹೊಂದಿಕೊಳ್ಳುವುದನ್ನು ತಪ್ಪಿಸಲು ಯಾದೃಚ್ಛಿಕತೆಯನ್ನು ಸೇರಿಸಿ 'ನಿರ್ಧಾರ ವೃಕ್ಷಗಳ' 'ಅರಣ್ಯ'ವನ್ನು ನಿರ್ಮಿಸುತ್ತದೆ. n_estimators ಪ್ಯಾರಾಮೀಟರ್ ಅನ್ನು ವೃಕ್ಷಗಳ ಸಂಖ್ಯೆಗೆ ಹೊಂದಿಸಲಾಗುತ್ತದೆ.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) ಒಂದು ಡೇಟಾಸೆಟ್‌ಗೆ ವರ್ಗೀಕಾರಕವನ್ನು ಹೊಂದಿಸುತ್ತದೆ; ನಂತರ ಅದೇ ಡೇಟಾಸೆಟ್‌ಗೆ ಆ ವರ್ಗೀಕಾರಕದ ಪ್ರತಿಗಳನ್ನು ಹೊಂದಿಸುತ್ತದೆ. ತಪ್ಪಾಗಿ ವರ್ಗೀಕರಿಸಲಾದ ಅಂಶಗಳ ತೂಕಗಳ ಮೇಲೆ ಇದು ಗಮನಹರಿಸಿ, ಮುಂದಿನ ವರ್ಗೀಕಾರಕವು ದೋಷವನ್ನು ಸರಿಪಡಿಸುವಂತೆ ಹೊಂದಾಣಿಕೆಯನ್ನು ಮಾಡುತ್ತದೆ.

---

## 🚀ಸವಾಲು

ಈ ಪ್ರತಿಯೊಂದು ತಂತ್ರದಲ್ಲೂ ನೀವು ಹೊಂದಿಸಬಹುದಾದ ಹಲವು ಪ್ಯಾರಾಮೀಟರ್‌ಗಳಿವೆ. ಪ್ರತಿಯೊಂದರ ಪೂರ್ವನಿಯೋಜಿತ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳನ್ನು ಅಧ್ಯಯನ ಮಾಡಿ; ಈ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳನ್ನು ಹೊಂದಿಸುವುದರಿಂದ ಮಾದರಿಯ ಗುಣಮಟ್ಟದ ಮೇಲೆ ಏನು ಪರಿಣಾಮ ಬೀರುತ್ತದೆ ಎಂದು ಯೋಚಿಸಿ.

## [ಉಪನ್ಯಾಸಾನಂತರದ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## ಪುನರವಲೋಕನ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

ಈ ಪಾಠಗಳಲ್ಲಿ ಸಾಕಷ್ಟು ತಾಂತ್ರಿಕ ಪದಗಳಿವೆ; ಆದ್ದರಿಂದ ಉಪಯುಕ್ತ ಪರಿಭಾಷೆಗಳ [ಈ ಪಟ್ಟಿಯನ್ನು](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ಪರಿಶೀಲಿಸಲು ಸ್ವಲ್ಪ ಸಮಯ ತೆಗೆದುಕೊಳ್ಳಿ!

## ಕಾರ್ಯ 

[ಪ್ಯಾರಾಮೀಟರ್‌ಗಳ ಪ್ರಯೋಗ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->