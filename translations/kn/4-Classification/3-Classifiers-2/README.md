# ಪಾಕವಿಧಾನ ವರ್ಗೀಕರಣಕಾರರು 2

ಈ ಎರಡನೇ ವರ್ಗೀಕರಣ ಪಾಠದಲ್ಲಿ, ಸಂಖ್ಯಾತ್ಮಕ ದತ್ತಾಂಶವನ್ನು ವರ್ಗೀಕರಿಸುವ ಇನ್ನಷ್ಟು ವಿಧಾನಗಳನ್ನು ನೀವು ಅನ್ವೇಷಿಸುವಿರಿ. ಒಂದು ವರ್ಗೀಕರಣಕಾರರ ಬದಲಿಗೆ ಮತ್ತೊಂದನ್ನು ಆಯ್ಕೆ ಮಾಡುವ ಪರಿಣಾಮಗಳನ್ನೂ ನೀವು ಕಲಿಯುವಿರಿ.

## [ಪೂರ್ವ-ಪಾಠದ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### ಪೂರ್ವಾಪೇಕ್ಷೆ

ಹಿಂದಿನ ಪಾಠಗಳನ್ನು ನೀವು ಪೂರ್ಣಗೊಳಿಸಿದ್ದೀರಿ ಮತ್ತು ಸ್ವಚ್ಛಗೊಳಿಸಿದ ದತ್ತಾಂಶ ಸಮೂಹವನ್ನು ನಿಮ್ಮ `data` ಎಂಬ ಫೋಲ್ಡರ್‌ನಲ್ಲಿ ಹೊಂದಿದ್ದೀರಿ ಎಂದು ನಾವು ಊಹಿಸುತ್ತೇವೆ _ಸ್ವಚ್ಛಗೊಳಿಸಿದ_cuisines.csv_ ಈ 4-ಪಾಠಗಳ ಫೋಲ್ಡರ್‌ನ ಮೂಲದಲ್ಲಿರುವ.

### ತಯಾರಿ

ನಾವು ನಿಮ್ಮ _notebook.ipynb_ ಫೈಲ್‌ಗೆ ಸ್ವಚ್ಛಗೊಳಿಸಿದ ದತ್ತಾಂಶ ಸಮೂಹವನ್ನು ಲೋಡ್ ಮಾಡಿ, ಅದನ್ನು X ಮತ್ತು y ಡೇಟಾಫ್ರೇಮ್‌ಗಳಾಗಿ ವಿಂಗಡಿಸಿದ್ದೇವೆ; ಮಾದರಿ ನಿರ್ಮಾಣ ಪ್ರಕ್ರಿಯೆಗೆ ಅವು ಸಿದ್ಧವಾಗಿವೆ.

## ವರ್ಗೀಕರಣ ನಕ್ಷೆ

ಹಿಂದೆ, Microsoft‌ನ ಚೀಟ್ ಶೀಟ್ ಬಳಸಿ ದತ್ತಾಂಶವನ್ನು ವರ್ಗೀಕರಿಸುವಾಗ ನಿಮಗೆ ಲಭ್ಯವಿರುವ ವಿವಿಧ ಆಯ್ಕೆಗಳ ಬಗ್ಗೆ ಕಲಿತಿದ್ದೀರಿ. Scikit-learn ಇದೇ ರೀತಿಯ, ಆದರೆ ಹೆಚ್ಚು ವಿವರವಾದ ಚೀಟ್ ಶೀಟ್ ಅನ್ನು ಒದಗಿಸುತ್ತದೆ; ಇದು ನಿಮ್ಮ ಎಸ್ಟಿಮೇಟರ್‌ಗಳ ಆಯ್ಕೆಯನ್ನು ಇನ್ನಷ್ಟು ಸಂಕುಚಿತಗೊಳಿಸಲು ಸಹಾಯ ಮಾಡಬಹುದು (ವರ್ಗೀಕರಣಕಾರರಿಗೆ ಬಳಸುವ ಮತ್ತೊಂದು ಪದ):

![Scikit-learn‌ನ ML ನಕ್ಷೆ](../../../../translated_images/kn/map.e963a6a51349425a.webp)
> ಸಲಹೆ: [ಈ ನಕ್ಷೆಯನ್ನು ಆನ್‌ಲೈನ್‌ನಲ್ಲಿ ವೀಕ್ಷಿಸಿ](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ಮತ್ತು ದಸ್ತಾವೇಜನ್ನು ಓದಲು ಮಾರ್ಗದಲ್ಲಿರುವ ಆಯ್ಕೆಗಳನ್ನು ಕ್ಲಿಕ್ ಮಾಡಿ.

### ಯೋಜನೆ

ನಿಮ್ಮ ದತ್ತಾಂಶದ ಬಗ್ಗೆ ಸ್ಪಷ್ಟ ತಿಳುವಳಿಕೆ ಇದ್ದಾಗ ಈ ನಕ್ಷೆ ಬಹಳ ಸಹಾಯಕವಾಗುತ್ತದೆ; ನಿರ್ಧಾರಕ್ಕೆ ಬರಲು ಅದರ ಮಾರ್ಗಗಳಲ್ಲಿ 'ಸಂಚರಿಸಬಹುದು':

- ನಮ್ಮಲ್ಲಿ >50 ಮಾದರಿಗಳಿವೆ
- ನಾವು ಒಂದು ವರ್ಗವನ್ನು ಊಹಿಸಲು ಬಯಸುತ್ತೇವೆ
- ನಮ್ಮಲ್ಲಿ ಲೇಬಲ್ ಮಾಡಲಾದ ದತ್ತಾಂಶವಿದೆ
- ನಮ್ಮಲ್ಲಿ 100K ಗಿಂತ ಕಡಿಮೆ ಮಾದರಿಗಳಿವೆ
- ✨ ನಾವು Linear SVC ಆಯ್ಕೆ ಮಾಡಬಹುದು
- ಅದು ಕೆಲಸ ಮಾಡದಿದ್ದರೆ, ನಮ್ಮಲ್ಲಿ ಸಂಖ್ಯಾತ್ಮಕ ದತ್ತಾಂಶ ಇರುವುದರಿಂದ
    - ನಾವು ✨ KNeighbors Classifier ಪ್ರಯತ್ನಿಸಬಹುದು 
      - ಅದು ಕೆಲಸ ಮಾಡದಿದ್ದರೆ, ✨ SVC ಮತ್ತು ✨ Ensemble Classifiers ಪ್ರಯತ್ನಿಸಿ

ಅನುಸರಿಸಲು ಇದು ಬಹಳ ಸಹಾಯಕವಾದ ಮಾರ್ಗವಾಗಿದೆ.

## ಅಭ್ಯಾಸ - ದತ್ತಾಂಶವನ್ನು ವಿಭಜಿಸಿ

ಈ ಮಾರ್ಗವನ್ನು ಅನುಸರಿಸಿ, ಬಳಸಲು ಕೆಲವು ಲೈಬ್ರರಿಗಳನ್ನು ಆಮದು ಮಾಡಿಕೊಳ್ಳುವುದರಿಂದ ಪ್ರಾರಂಭಿಸಬೇಕು.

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

1. ನಿಮ್ಮ ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ದತ್ತಾಂಶವನ್ನು ವಿಭಜಿಸಿ:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

ಪರೀಕ್ಷಾ ಸಮೂಹವನ್ನು ಮರುಮಾದರಿಗೊಳಿಸದೆ ಇರಿಸಿ; ಅದರಲ್ಲಿ ನೈಸರ್ಗಿಕ ವರ್ಗ ವಿತರಣೆಯಿರುವ ಮೂಲ ಪಾಕವಿಧಾನಗಳು ಮಾತ್ರ ಇರಲಿ. ಮೌಲ್ಯಮಾಪನಕ್ಕೆ ಮಾಹಿತಿ ಸೋರಿಕೆಯಾಗುವುದನ್ನು ತಪ್ಪಿಸಲು, SMOTE ಅನ್ನು ವಿಭಜನೆಯ ನಂತರ ತರಬೇತಿ ದತ್ತಾಂಶದ ಮೇಲೆ ಮಾತ್ರ ಚಲಾಯಿಸಬೇಕು. ಕೆಳಗಿನ ಫಲಿತಾಂಶಗಳು ಉದಾಹರಣೆಗಳಾಗಿವೆ; ಲೈಬ್ರರಿ ಆವೃತ್ತಿಗಳು ಮತ್ತು ವರ್ಗೀಕರಣಕಾರರ ಯಾದೃಚ್ಛಿಕತೆಯ ಪ್ರಕಾರ ಅಂಕಗಳು ಬದಲಾಗಬಹುದು.

## Linear SVC ವರ್ಗೀಕರಣಕಾರ

ಸಪೋರ್ಟ್-ವೆಕ್ಟರ್ ಕ್ಲಸ್ಟರಿಂಗ್ (SVC) ಇದು ML ತಂತ್ರಗಳ Support-Vector machines ಕುಟುಂಬದ ಉಪವರ್ಗವಾಗಿದೆ (ಇವುಗಳ ಬಗ್ಗೆ ಕೆಳಗೆ ಇನ್ನಷ್ಟು ತಿಳಿಯಿರಿ). ಈ ವಿಧಾನದಲ್ಲಿ, ಲೇಬಲ್‌ಗಳನ್ನು ಹೇಗೆ ಕ್ಲಸ್ಟರ್ ಮಾಡಬೇಕೆಂದು ನಿರ್ಧರಿಸಲು ನೀವು 'kernel' ಆಯ್ಕೆ ಮಾಡಬಹುದು. 'C' ನಿಯತಾಂಕವು 'regularization' ಅನ್ನು ಸೂಚಿಸುತ್ತದೆ; ಇದು ನಿಯತಾಂಕಗಳ ಪ್ರಭಾವವನ್ನು ನಿಯಂತ್ರಿಸುತ್ತದೆ. kernel ಕೆಳಗಿನವುಗಳಲ್ಲಿ ಒಂದಾಗಿರಬಹುದು [ಹಲವು](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); ಇಲ್ಲಿ linear SVC ಬಳಸುವುದನ್ನು ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಲು ಅದನ್ನು 'linear' ಎಂದು ಹೊಂದಿಸಿದ್ದೇವೆ. Probability ಪೂರ್ವನಿಯೋಜಿತವಾಗಿ 'false' ಆಗಿರುತ್ತದೆ; ಸಂಭವನೀಯತೆಯ ಅಂದಾಜುಗಳನ್ನು ಸಂಗ್ರಹಿಸಲು ಇಲ್ಲಿ ಅದನ್ನು 'true' ಎಂದು ಹೊಂದಿಸಿದ್ದೇವೆ. ಸಂಭವನೀಯತೆಗಳನ್ನು ಪಡೆಯಲು ದತ್ತಾಂಶವನ್ನು ಕಲಕಲು random state ಅನ್ನು '0' ಎಂದು ಹೊಂದಿಸಿದ್ದೇವೆ.

### ಅಭ್ಯಾಸ - linear SVC ಅನ್ವಯಿಸಿ

ವರ್ಗೀಕರಣಕಾರರ ಸರಣಿಯನ್ನು ರಚಿಸುವುದರಿಂದ ಪ್ರಾರಂಭಿಸಿ. ಪರೀಕ್ಷಿಸುವಾಗ ಈ ಸರಣಿಗೆ ಕ್ರಮೇಣ ಸೇರಿಸುತ್ತೀರಿ. 

1. Linear SVC ನಿಂದ ಪ್ರಾರಂಭಿಸಿ:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC ಬಳಸಿ ನಿಮ್ಮ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿ, ವರದಿಯನ್ನು ಮುದ್ರಿಸಿ:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    ಫಲಿತಾಂಶ ಬಹಳ ಚೆನ್ನಾಗಿದೆ:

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

## K-Neighbors ವರ್ಗೀಕರಣಕಾರ

K-Neighbors ಎಂಬುದು ML ವಿಧಾನಗಳ "neighbors" ಕುಟುಂಬದ ಭಾಗವಾಗಿದ್ದು, ಮೇಲ್ವಿಚಾರಿತ ಮತ್ತು ಮೇಲ್ವಿಚಾರಣೆಯಿಲ್ಲದ ಕಲಿಕೆ ಎರಡಕ್ಕೂ ಬಳಸಬಹುದು. ಈ ವಿಧಾನದಲ್ಲಿ, ಪೂರ್ವನಿರ್ಧರಿತ ಸಂಖ್ಯೆಯ ಬಿಂದುಗಳನ್ನು ರಚಿಸಲಾಗುತ್ತದೆ ಮತ್ತು ಅವುಗಳ ಸುತ್ತಲೂ ದತ್ತಾಂಶವನ್ನು ಸಂಗ್ರಹಿಸಲಾಗುತ್ತದೆ; ಹೀಗೆ ದತ್ತಾಂಶಕ್ಕೆ ಸಾಮಾನ್ಯೀಕೃತ ಲೇಬಲ್‌ಗಳನ್ನು ಊಹಿಸಬಹುದು.

### ಅಭ್ಯಾಸ - K-Neighbors ವರ್ಗೀಕರಣಕಾರವನ್ನು ಅನ್ವಯಿಸಿ

ಹಿಂದಿನ ವರ್ಗೀಕರಣಕಾರ ಉತ್ತಮವಾಗಿತ್ತು ಮತ್ತು ದತ್ತಾಂಶದೊಂದಿಗೆ ಚೆನ್ನಾಗಿ ಕೆಲಸ ಮಾಡಿತು; ಆದರೆ ಇನ್ನೂ ಉತ್ತಮ ನಿಖರತೆ ಪಡೆಯಬಹುದೇನೋ. K-Neighbors ವರ್ಗೀಕರಣಕಾರವನ್ನು ಪ್ರಯತ್ನಿಸಿ.

1. ನಿಮ್ಮ ವರ್ಗೀಕರಣಕಾರರ ಸರಣಿಗೆ ಒಂದು ಸಾಲನ್ನು ಸೇರಿಸಿ (Linear SVC ಅಂಶದ ನಂತರ ಅಲ್ಪವಿರಾಮವನ್ನು ಸೇರಿಸಿ):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    ಫಲಿತಾಂಶ ಸ್ವಲ್ಪ ಕೆಟ್ಟದಾಗಿದೆ:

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

    ✅ ಇದರ ಬಗ್ಗೆ ತಿಳಿಯಿರಿ [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector ವರ್ಗೀಕರಣಕಾರರು [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ವರ್ಗೀಕರಣ ಮತ್ತು ರಿಗ್ರೆಷನ್ ಕಾರ್ಯಗಳಿಗೆ ಬಳಸುವ ML ವಿಧಾನಗಳ ಕುಟುಂಬದ ಭಾಗವಾಗಿದ್ದಾರೆ. SVMಗಳು "ತರಬೇತಿ ಉದಾಹರಣೆಗಳನ್ನು ಸ್ಥಳದಲ್ಲಿನ ಬಿಂದುಗಳಿಗೆ ನಕ್ಷೆಗೊಳಿಸಿ" ಎರಡು ವರ್ಗಗಳ ನಡುವಿನ ಅಂತರವನ್ನು ಗರಿಷ್ಠಗೊಳಿಸುತ್ತವೆ. ನಂತರದ ದತ್ತಾಂಶವನ್ನು ಈ ಸ್ಥಳಕ್ಕೆ ನಕ್ಷೆಗೊಳಿಸಿ, ಅದರ ವರ್ಗವನ್ನು ಊಹಿಸಬಹುದು.

### ಅಭ್ಯಾಸ - Support Vector Classifier ಅನ್ವಯಿಸಿ

Support Vector Classifier ಬಳಸಿ ಸ್ವಲ್ಪ ಉತ್ತಮ ನಿಖರತೆ ಪಡೆಯಲು ಪ್ರಯತ್ನಿಸೋಣ.

1. K-Neighbors ಅಂಶದ ನಂತರ ಅಲ್ಪವಿರಾಮವನ್ನು ಸೇರಿಸಿ, ನಂತರ ಈ ಸಾಲನ್ನು ಸೇರಿಸಿ:

    ```python
    'SVC': SVC(),
    ```

    ಫಲಿತಾಂಶ ಬಹಳ ಚೆನ್ನಾಗಿದೆ!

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

    ✅ ಇದರ ಬಗ್ಗೆ ತಿಳಿಯಿರಿ [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

ಹಿಂದಿನ ಪರೀಕ್ಷೆ ಬಹಳ ಚೆನ್ನಾಗಿದ್ದರೂ, ಕೊನೆಯವರೆಗೂ ಈ ಮಾರ್ಗವನ್ನು ಅನುಸರಿಸೋಣ. ಕೆಲವು 'Ensemble Classifiers', ವಿಶೇಷವಾಗಿ Random Forest ಮತ್ತು AdaBoost ಅನ್ನು ಪ್ರಯತ್ನಿಸೋಣ:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

ಅದೇ ಮೂಲ ಪರೀಕ್ಷಾ ಪಾಕವಿಧಾನಗಳ ಮೇಲೆ Random Forest ಮತ್ತು AdaBoost ಅನ್ನು ಹೋಲಿಸಲು ಫಲಿತಾಂಶಗಳು ಅವಕಾಶ ನೀಡುತ್ತವೆ:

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

✅ ಇದರ ಬಗ್ಗೆ ತಿಳಿಯಿರಿ [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

ಈ ಯಂತ್ರ ಕಲಿಕೆ ವಿಧಾನವು ಮಾದರಿಯ ಗುಣಮಟ್ಟವನ್ನು ಸುಧಾರಿಸಲು "ಹಲವು ಮೂಲ ಎಸ್ಟಿಮೇಟರ್‌ಗಳ ಊಹೆಗಳನ್ನು ಸಂಯೋಜಿಸುತ್ತದೆ". ನಮ್ಮ ಉದಾಹರಣೆಯಲ್ಲಿ, ನಾವು Random Trees ಮತ್ತು AdaBoost ಬಳಸಿದ್ದೇವೆ. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), ಸರಾಸರಿ ಲೆಕ್ಕಾಚಾರದ ವಿಧಾನವಾಗಿದ್ದು, ಓವರ್‌ಫಿಟ್ಟಿಂಗ್ ತಪ್ಪಿಸಲು ಯಾದೃಚ್ಛಿಕತೆಯನ್ನು ಸೇರಿಸಿದ 'decision trees'ಗಳ 'forest' ಅನ್ನು ನಿರ್ಮಿಸುತ್ತದೆ. ಇದರ n_estimators ನಿಯತಾಂಕವನ್ನು ಮರಗಳ ಸಂಖ್ಯೆಗೆ ಹೊಂದಿಸಲಾಗುತ್ತದೆ.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) ದತ್ತಾಂಶ ಸಮೂಹಕ್ಕೆ ವರ್ಗೀಕರಣಕಾರವನ್ನು ಹೊಂದಿಸಿ, ನಂತರ ಅದೇ ದತ್ತಾಂಶ ಸಮೂಹಕ್ಕೆ ಆ ವರ್ಗೀಕರಣಕಾರದ ಪ್ರತಿಗಳನ್ನು ಹೊಂದಿಸುತ್ತದೆ. ತಪ್ಪಾಗಿ ವರ್ಗೀಕರಿಸಲಾದ ಅಂಶಗಳ ತೂಕಗಳ ಮೇಲೆ ಇದು ಗಮನಹರಿಸಿ, ಮುಂದಿನ ವರ್ಗೀಕರಣಕಾರವು ಸರಿಪಡಿಸುವಂತೆ ಹೊಂದಾಣಿಕೆಯನ್ನು ಮಾಡುತ್ತದೆ.

---

## 🚀ಸವಾಲು

ಈ ಪ್ರತಿಯೊಂದು ತಂತ್ರದಲ್ಲೂ ನೀವು ಬದಲಾಯಿಸಬಹುದಾದ ಅನೇಕ ನಿಯತಾಂಕಗಳಿವೆ. ಪ್ರತಿಯೊಂದರ ಪೂರ್ವನಿಯೋಜಿತ ನಿಯತಾಂಕಗಳನ್ನು ಹುಡುಕಿ, ಅವುಗಳನ್ನು ಬದಲಾಯಿಸುವುದರಿಂದ ಮಾದರಿಯ ಗುಣಮಟ್ಟದ ಮೇಲೆ ಏನು ಪರಿಣಾಮವಾಗಬಹುದು ಎಂದು ಯೋಚಿಸಿ.

## [ಪಾಠಾನಂತರದ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## ಪುನರವಲೋಕನ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

ಈ ಪಾಠಗಳಲ್ಲಿ ಬಹಳಷ್ಟು ಪರಿಭಾಷೆಗಳಿವೆ; ಆದ್ದರಿಂದ ಸ್ವಲ್ಪ ಸಮಯ ತೆಗೆದುಕೊಂಡು ಪರಿಶೀಲಿಸಿ [ಈ ಪಟ್ಟಿಯನ್ನು](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ಉಪಯುಕ್ತ ಪರಿಭಾಷೆಗಳ!

## ಕಾರ್ಯಯೋಜನೆ 

[ನಿಯತಾಂಕಗಳ ಪ್ರಯೋಗ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->