# ਪਕਵਾਨ ਵਰਗੀਕਰਤਾ 2

ਇਸ ਦੂਜੇ ਵਰਗੀਕਰਨ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਅੰਕੀ ਡੇਟਾ ਨੂੰ ਵਰਗੀਕ੍ਰਿਤ ਕਰਨ ਦੇ ਹੋਰ ਤਰੀਕੇ ਜਾਣੋਗੇ। ਤੁਸੀਂ ਇਹ ਵੀ ਸਿੱਖੋਗੇ ਕਿ ਇੱਕ ਵਰਗੀਕਰਤਾ ਦੀ ਥਾਂ ਦੂਜਾ ਚੁਣਨ ਦੇ ਕੀ ਨਤੀਜੇ ਹੋ ਸਕਦੇ ਹਨ।

## [ਪਾਠ-ਪੂਰਵ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### ਪੂਰਵ-ਲੋੜ

ਅਸੀਂ ਮੰਨਦੇ ਹਾਂ ਕਿ ਤੁਸੀਂ ਪਿਛਲੇ ਪਾਠ ਪੂਰੇ ਕਰ ਲਏ ਹਨ ਅਤੇ ਤੁਹਾਡੇ ਕੋਲ ਸਾਫ਼ ਕੀਤਾ ਡੇਟਾਸੈੱਟ ਤੁਹਾਡੇ `data` ਨਾਂ ਦੇ _cleaned_cuisines.csv_ ਇਸ 4-ਪਾਠਾਂ ਵਾਲੇ ਫੋਲਡਰ ਦੀ ਰੂਟ ਡਾਇਰੈਕਟਰੀ ਵਿੱਚ ਹੈ।

### ਤਿਆਰੀ

ਅਸੀਂ ਤੁਹਾਡੀ _notebook.ipynb_ ਫ਼ਾਈਲ ਸਾਫ਼ ਕੀਤੇ ਡੇਟਾਸੈੱਟ ਨਾਲ ਲੋਡ ਕੀਤੀ ਹੈ ਅਤੇ ਇਸਨੂੰ X ਅਤੇ y ਡੇਟਾਫ੍ਰੇਮਾਂ ਵਿੱਚ ਵੰਡਿਆ ਹੈ, ਜੋ ਮਾਡਲ ਬਣਾਉਣ ਦੀ ਪ੍ਰਕਿਰਿਆ ਲਈ ਤਿਆਰ ਹਨ।

## ਵਰਗੀਕਰਨ ਦਾ ਨਕਸ਼ਾ

ਪਹਿਲਾਂ, ਤੁਸੀਂ Microsoft ਦੀ ਚੀਟ ਸ਼ੀਟ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਡੇਟਾ ਦਾ ਵਰਗੀਕਰਨ ਕਰਨ ਵੇਲੇ ਉਪਲਬਧ ਵੱਖ-ਵੱਖ ਵਿਕਲਪਾਂ ਬਾਰੇ ਸਿੱਖਿਆ ਸੀ। Scikit-learn ਇਸੇ ਤਰ੍ਹਾਂ ਦੀ, ਪਰ ਵਧੇਰੇ ਵਿਸਤ੍ਰਿਤ ਚੀਟ ਸ਼ੀਟ ਦਿੰਦਾ ਹੈ, ਜੋ ਤੁਹਾਡੇ ਅਨੁਮਾਨਕਾਂ ਦੀ ਚੋਣ ਨੂੰ ਹੋਰ ਸੀਮਤ ਕਰਨ ਵਿੱਚ ਮਦਦ ਕਰ ਸਕਦੀ ਹੈ (ਵਰਗੀਕਰਤਿਆਂ ਲਈ ਇੱਕ ਹੋਰ ਸ਼ਬਦ):

![Scikit-learn ਵੱਲੋਂ ML ਨਕਸ਼ਾ](../../../../translated_images/pa/map.e963a6a51349425a.webp)
> ਸੁਝਾਅ: [ਇਸ ਨਕਸ਼ੇ ਨੂੰ ਆਨਲਾਈਨ ਵੇਖੋ](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ਅਤੇ ਦਸਤਾਵੇਜ਼ ਪੜ੍ਹਨ ਲਈ ਰਸਤੇ ਉੱਤੇ ਅੱਗੇ ਵਧੋ।

### ਯੋਜਨਾ

ਜਦੋਂ ਤੁਹਾਨੂੰ ਆਪਣੇ ਡੇਟਾ ਦੀ ਸਪਸ਼ਟ ਸਮਝ ਹੋਵੇ, ਤਾਂ ਇਹ ਨਕਸ਼ਾ ਬਹੁਤ ਮਦਦਗਾਰ ਹੁੰਦਾ ਹੈ, ਕਿਉਂਕਿ ਤੁਸੀਂ ਫ਼ੈਸਲੇ ਤੱਕ ਪਹੁੰਚਣ ਲਈ ਇਸਦੇ ਰਸਤਿਆਂ ਉੱਤੇ 'ਚੱਲ' ਸਕਦੇ ਹੋ:

- ਸਾਡੇ ਕੋਲ >50 ਨਮੂਨੇ ਹਨ
- ਅਸੀਂ ਇੱਕ ਸ਼੍ਰੇਣੀ ਦੀ ਭਵਿੱਖਬਾਣੀ ਕਰਨੀ ਚਾਹੁੰਦੇ ਹਾਂ
- ਸਾਡੇ ਕੋਲ ਲੇਬਲ ਕੀਤਾ ਡੇਟਾ ਹੈ
- ਸਾਡੇ ਕੋਲ 100K ਤੋਂ ਘੱਟ ਨਮੂਨੇ ਹਨ
- ✨ ਅਸੀਂ Linear SVC ਚੁਣ ਸਕਦੇ ਹਾਂ
- ਜੇ ਇਹ ਕੰਮ ਨਾ ਕਰੇ, ਤਾਂ ਕਿਉਂਕਿ ਸਾਡੇ ਕੋਲ ਅੰਕੀ ਡੇਟਾ ਹੈ
    - ਅਸੀਂ ✨ KNeighbors Classifier ਅਜ਼ਮਾ ਸਕਦੇ ਹਾਂ 
      - ਜੇ ਇਹ ਕੰਮ ਨਾ ਕਰੇ, ਤਾਂ ✨ SVC ਅਤੇ ✨ Ensemble Classifiers ਅਜ਼ਮਾਓ

ਅਪਣਾਉਣ ਲਈ ਇਹ ਬਹੁਤ ਮਦਦਗਾਰ ਰਸਤਾ ਹੈ।

## ਅਭਿਆਸ - ਡੇਟਾ ਵੰਡੋ

ਇਸ ਰਸਤੇ ਉੱਤੇ ਚੱਲਦਿਆਂ, ਸਾਨੂੰ ਵਰਤਣ ਲਈ ਕੁਝ ਲਾਇਬ੍ਰੇਰੀਆਂ ਇੰਪੋਰਟ ਕਰਕੇ ਸ਼ੁਰੂਆਤ ਕਰਨੀ ਚਾਹੀਦੀ ਹੈ।

1. ਲੋੜੀਂਦੀਆਂ ਲਾਇਬ੍ਰੇਰੀਆਂ ਇੰਪੋਰਟ ਕਰੋ:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. ਆਪਣੇ ਟ੍ਰੇਨਿੰਗ ਅਤੇ ਟੈਸਟ ਡੇਟਾ ਨੂੰ ਵੰਡੋ:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

ਟੈਸਟ ਸੈੱਟ ਨੂੰ ਮੁੜ-ਨਮੂਨਾ ਨਾ ਬਣਾਓ, ਤਾਂ ਜੋ ਇਸ ਵਿੱਚ ਸਿਰਫ਼ ਕੁਦਰਤੀ ਸ਼੍ਰੇਣੀ-ਵੰਡ ਵਾਲੀਆਂ ਮੂਲ ਰੈਸਿਪੀਆਂ ਹੀ ਰਹਿਣ। ਮੁਲਾਂਕਣ ਵਿੱਚ ਜਾਣਕਾਰੀ ਲੀਕ ਹੋਣ ਤੋਂ ਬਚਣ ਲਈ, SMOTE ਨੂੰ ਵੰਡ ਤੋਂ ਬਾਅਦ ਸਿਰਫ਼ ਟ੍ਰੇਨਿੰਗ ਡੇਟਾ ਉੱਤੇ ਚਲਾਉਣਾ ਲਾਜ਼ਮੀ ਹੈ। ਹੇਠਾਂ ਦਿੱਤੇ ਨਤੀਜੇ ਉਦਾਹਰਨਾਂ ਹਨ; ਲਾਇਬ੍ਰੇਰੀ ਦੇ ਵਰਜਨਾਂ ਅਤੇ ਵਰਗੀਕਰਤਾ ਦੀ ਬੇਤਰਤੀਬੀ ਅਨੁਸਾਰ ਸਕੋਰ ਵੱਖਰੇ ਹੋ ਸਕਦੇ ਹਨ।

## Linear SVC ਵਰਗੀਕਰਤਾ

ਸਪੋਰਟ-ਵੈਕਟਰ ਕਲੱਸਟਰਿੰਗ (SVC) ML ਤਕਨੀਕਾਂ ਦੇ Support-Vector machines ਪਰਿਵਾਰ ਦਾ ਇੱਕ ਹਿੱਸਾ ਹੈ (ਇਨ੍ਹਾਂ ਬਾਰੇ ਹੋਰ ਜਾਣਕਾਰੀ ਹੇਠਾਂ ਲਵੋ)। ਇਸ ਵਿਧੀ ਵਿੱਚ, ਤੁਸੀਂ ਲੇਬਲਾਂ ਨੂੰ ਕਿਵੇਂ ਕਲੱਸਟਰ ਕਰਨਾ ਹੈ ਇਹ ਨਿਰਧਾਰਤ ਕਰਨ ਲਈ ਇੱਕ 'kernel' ਚੁਣ ਸਕਦੇ ਹੋ। 'C' ਪੈਰਾਮੀਟਰ 'regularization' ਨੂੰ ਦਰਸਾਉਂਦਾ ਹੈ, ਜੋ ਪੈਰਾਮੀਟਰਾਂ ਦੇ ਪ੍ਰਭਾਵ ਨੂੰ ਨਿਯੰਤਰਿਤ ਕਰਦਾ ਹੈ। ਕਰਨਲ ਇਹਨਾਂ ਵਿੱਚੋਂ ਇੱਕ ਹੋ ਸਕਦਾ ਹੈ [ਕਈ ਵਿਕਲਪਾਂ](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)ਵਿੱਚੋਂ; ਇੱਥੇ ਅਸੀਂ ਇਸਨੂੰ 'linear' ਸੈੱਟ ਕਰਦੇ ਹਾਂ, ਤਾਂ ਜੋ Linear SVC ਦਾ ਲਾਭ ਲਿਆ ਜਾ ਸਕੇ। Probability ਦਾ ਮੂਲ ਮੁੱਲ 'false' ਹੁੰਦਾ ਹੈ; ਇੱਥੇ ਅਸੀਂ ਸੰਭਾਵਨਾ ਦੇ ਅੰਦਾਜ਼ੇ ਹਾਸਲ ਕਰਨ ਲਈ ਇਸਨੂੰ 'true' ਸੈੱਟ ਕਰਦੇ ਹਾਂ। ਸੰਭਾਵਨਾਵਾਂ ਪ੍ਰਾਪਤ ਕਰਨ ਲਈ ਡੇਟਾ ਨੂੰ ਸ਼ਫ਼ਲ ਕਰਨ ਵਾਸਤੇ ਅਸੀਂ random state ਨੂੰ '0' ਸੈੱਟ ਕਰਦੇ ਹਾਂ।

### ਅਭਿਆਸ - linear SVC ਲਾਗੂ ਕਰੋ

ਵਰਗੀਕਰਤਿਆਂ ਦੀ ਇੱਕ ਐਰੇ ਬਣਾ ਕੇ ਸ਼ੁਰੂ ਕਰੋ। ਜਾਂਚ ਕਰਦੇ ਹੋਏ ਤੁਸੀਂ ਇਸ ਐਰੇ ਵਿੱਚ ਹੌਲੀ-ਹੌਲੀ ਹੋਰ ਵਰਗੀਕਰਤਾ ਜੋੜੋਗੇ। 

1. Linear SVC ਨਾਲ ਸ਼ੁਰੂ ਕਰੋ:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਆਪਣੇ ਮਾਡਲ ਨੂੰ ਟ੍ਰੇਨ ਕਰੋ ਅਤੇ ਰਿਪੋਰਟ ਪ੍ਰਿੰਟ ਕਰੋ:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    ਨਤੀਜਾ ਕਾਫ਼ੀ ਵਧੀਆ ਹੈ:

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

## K-Neighbors ਵਰਗੀਕਰਤਾ

K-Neighbors, ML ਵਿਧੀਆਂ ਦੇ "neighbors" ਪਰਿਵਾਰ ਦਾ ਹਿੱਸਾ ਹੈ, ਜਿਸਦੀ ਵਰਤੋਂ ਨਿਗਰਾਨੀ ਹੇਠ ਅਤੇ ਬਿਨਾਂ ਨਿਗਰਾਨੀ ਵਾਲੀ ਸਿੱਖਿਆ ਦੋਵਾਂ ਲਈ ਕੀਤੀ ਜਾ ਸਕਦੀ ਹੈ। ਇਸ ਵਿਧੀ ਵਿੱਚ, ਬਿੰਦੂਆਂ ਦੀ ਇੱਕ ਪਹਿਲਾਂ ਤੋਂ ਨਿਰਧਾਰਤ ਗਿਣਤੀ ਬਣਾਈ ਜਾਂਦੀ ਹੈ ਅਤੇ ਇਨ੍ਹਾਂ ਬਿੰਦੂਆਂ ਦੇ ਆਲੇ-ਦੁਆਲੇ ਡੇਟਾ ਇਕੱਠਾ ਕੀਤਾ ਜਾਂਦਾ ਹੈ, ਤਾਂ ਜੋ ਡੇਟਾ ਲਈ ਆਮਕ੍ਰਿਤ ਲੇਬਲਾਂ ਦੀ ਭਵਿੱਖਬਾਣੀ ਕੀਤੀ ਜਾ ਸਕੇ।

### ਅਭਿਆਸ - K-Neighbors ਵਰਗੀਕਰਤਾ ਲਾਗੂ ਕਰੋ

ਪਿਛਲਾ ਵਰਗੀਕਰਤਾ ਵਧੀਆ ਸੀ ਅਤੇ ਡੇਟਾ ਨਾਲ ਚੰਗੀ ਤਰ੍ਹਾਂ ਕੰਮ ਕਰਦਾ ਸੀ, ਪਰ ਸ਼ਾਇਦ ਅਸੀਂ ਹੋਰ ਚੰਗੀ ਸ਼ੁੱਧਤਾ ਹਾਸਲ ਕਰ ਸਕਦੇ ਹਾਂ। K-Neighbors ਵਰਗੀਕਰਤਾ ਅਜ਼ਮਾਓ।

1. ਆਪਣੀ ਵਰਗੀਕਰਤਾ ਐਰੇ ਵਿੱਚ ਇੱਕ ਲਾਈਨ ਜੋੜੋ (Linear SVC ਆਈਟਮ ਤੋਂ ਬਾਅਦ ਕੌਮਾ ਲਗਾਓ):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    ਨਤੀਜਾ ਥੋੜ੍ਹਾ ਮਾੜਾ ਹੈ:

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

    ✅ ਇਸ ਬਾਰੇ ਜਾਣੋ [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector ਵਰਗੀਕਰਤਾ

Support-Vector ਵਰਗੀਕਰਤਾ ਇਸ [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ਪਰਿਵਾਰ ਦੀਆਂ ML ਵਿਧੀਆਂ ਦਾ ਹਿੱਸਾ ਹਨ, ਜੋ ਵਰਗੀਕਰਨ ਅਤੇ ਰਿਗ੍ਰੈਸ਼ਨ ਦੇ ਕੰਮਾਂ ਲਈ ਵਰਤੀਆਂ ਜਾਂਦੀਆਂ ਹਨ। SVMs "ਟ੍ਰੇਨਿੰਗ ਉਦਾਹਰਨਾਂ ਨੂੰ ਸਪੇਸ ਵਿੱਚ ਬਿੰਦੂਆਂ ਵਜੋਂ ਦਰਸਾਉਂਦੇ ਹਨ", ਤਾਂ ਜੋ ਦੋ ਸ਼੍ਰੇਣੀਆਂ ਵਿਚਕਾਰ ਦੂਰੀ ਵੱਧ ਤੋਂ ਵੱਧ ਕੀਤੀ ਜਾ ਸਕੇ। ਇਸ ਤੋਂ ਬਾਅਦ ਆਉਣ ਵਾਲੇ ਡੇਟਾ ਨੂੰ ਇਸ ਸਪੇਸ ਵਿੱਚ ਦਰਸਾਇਆ ਜਾਂਦਾ ਹੈ, ਤਾਂ ਜੋ ਉਸਦੀ ਸ਼੍ਰੇਣੀ ਦੀ ਭਵਿੱਖਬਾਣੀ ਕੀਤੀ ਜਾ ਸਕੇ।

### ਅਭਿਆਸ - Support Vector ਵਰਗੀਕਰਤਾ ਲਾਗੂ ਕਰੋ

ਆਓ Support Vector ਵਰਗੀਕਰਤਾ ਨਾਲ ਥੋੜ੍ਹੀ ਹੋਰ ਚੰਗੀ ਸ਼ੁੱਧਤਾ ਹਾਸਲ ਕਰਨ ਦੀ ਕੋਸ਼ਿਸ਼ ਕਰੀਏ।

1. K-Neighbors ਆਈਟਮ ਤੋਂ ਬਾਅਦ ਕੌਮਾ ਲਗਾਓ, ਫਿਰ ਇਹ ਲਾਈਨ ਜੋੜੋ:

    ```python
    'SVC': SVC(),
    ```

    ਨਤੀਜਾ ਕਾਫ਼ੀ ਵਧੀਆ ਹੈ!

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

    ✅ ਇਸ ਬਾਰੇ ਜਾਣੋ [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble ਵਰਗੀਕਰਤਾ

ਆਓ ਪਿਛਲਾ ਟੈਸਟ ਕਾਫ਼ੀ ਵਧੀਆ ਹੋਣ ਦੇ ਬਾਵਜੂਦ, ਰਸਤੇ ਦੇ ਬਿਲਕੁਲ ਅੰਤ ਤੱਕ ਚੱਲੀਏ। ਆਓ ਕੁਝ 'Ensemble Classifiers' ਅਜ਼ਮਾਈਏ, ਖ਼ਾਸ ਤੌਰ 'ਤੇ Random Forest ਅਤੇ AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

ਨਤੀਜੇ ਸਾਨੂੰ ਇੱਕੋ ਮੂਲ ਟੈਸਟ ਰੈਸਿਪੀਆਂ ਉੱਤੇ Random Forest ਅਤੇ AdaBoost ਦੀ ਤੁਲਨਾ ਕਰਨ ਦਿੰਦੇ ਹਨ:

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

✅ ਇਸ ਬਾਰੇ ਜਾਣੋ [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦੀ ਇਹ ਵਿਧੀ ਮਾਡਲ ਦੀ ਗੁਣਵੱਤਾ ਸੁਧਾਰਨ ਲਈ "ਕਈ ਬੁਨਿਆਦੀ ਅਨੁਮਾਨਕਾਂ ਦੀਆਂ ਭਵਿੱਖਬਾਣੀਆਂ ਨੂੰ ਜੋੜਦੀ ਹੈ"। ਸਾਡੀ ਉਦਾਹਰਨ ਵਿੱਚ, ਅਸੀਂ Random Trees ਅਤੇ AdaBoost ਵਰਤੇ। 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), ਇੱਕ ਔਸਤ ਕੱਢਣ ਵਾਲੀ ਵਿਧੀ, ਓਵਰਫਿਟਿੰਗ ਤੋਂ ਬਚਣ ਲਈ ਬੇਤਰਤੀਬੀ ਵਾਲੇ 'ਫ਼ੈਸਲਾ ਰੁੱਖਾਂ' ਦਾ ਇੱਕ 'ਜੰਗਲ' ਬਣਾਉਂਦੀ ਹੈ। n_estimators ਪੈਰਾਮੀਟਰ ਰੁੱਖਾਂ ਦੀ ਗਿਣਤੀ ਉੱਤੇ ਸੈੱਟ ਕੀਤਾ ਜਾਂਦਾ ਹੈ।

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) ਇੱਕ ਵਰਗੀਕਰਤਾ ਨੂੰ ਡੇਟਾਸੈੱਟ ਉੱਤੇ ਫਿੱਟ ਕਰਦਾ ਹੈ ਅਤੇ ਫਿਰ ਉਸ ਵਰਗੀਕਰਤਾ ਦੀਆਂ ਨਕਲਾਂ ਨੂੰ ਉਸੇ ਡੇਟਾਸੈੱਟ ਉੱਤੇ ਫਿੱਟ ਕਰਦਾ ਹੈ। ਇਹ ਗਲਤ ਵਰਗੀਕ੍ਰਿਤ ਆਈਟਮਾਂ ਦੇ ਭਾਰ ਉੱਤੇ ਧਿਆਨ ਦਿੰਦਾ ਹੈ ਅਤੇ ਅਗਲੇ ਵਰਗੀਕਰਤਾ ਲਈ ਫਿਟ ਨੂੰ ਠੀਕ ਕਰਦਾ ਹੈ, ਤਾਂ ਜੋ ਗ਼ਲਤੀ ਸੁਧਾਰੀ ਜਾ ਸਕੇ।

---

## 🚀 ਚੁਣੌਤੀ

ਇਨ੍ਹਾਂ ਵਿੱਚੋਂ ਹਰ ਤਕਨੀਕ ਦੇ ਬਹੁਤ ਸਾਰੇ ਪੈਰਾਮੀਟਰ ਹਨ, ਜਿਨ੍ਹਾਂ ਨੂੰ ਤੁਸੀਂ ਬਦਲ ਕੇ ਦੇਖ ਸਕਦੇ ਹੋ। ਹਰ ਤਕਨੀਕ ਦੇ ਮੂਲ ਪੈਰਾਮੀਟਰਾਂ ਬਾਰੇ ਖੋਜ ਕਰੋ ਅਤੇ ਸੋਚੋ ਕਿ ਇਨ੍ਹਾਂ ਪੈਰਾਮੀਟਰਾਂ ਨੂੰ ਬਦਲਣ ਨਾਲ ਮਾਡਲ ਦੀ ਗੁਣਵੱਤਾ ਉੱਤੇ ਕੀ ਅਸਰ ਪਵੇਗਾ।

## [ਪਾਠ-ਉਪਰੰਤ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## ਦੁਹਰਾਈ ਅਤੇ ਸਵੈ-ਅਧਿਐਨ

ਇਨ੍ਹਾਂ ਪਾਠਾਂ ਵਿੱਚ ਬਹੁਤ ਸਾਰੇ ਤਕਨੀਕੀ ਸ਼ਬਦ ਹਨ, ਇਸ ਲਈ ਕੁਝ ਸਮਾਂ ਕੱਢ ਕੇ ਇਹਨਾਂ ਦੀ ਦੁਹਰਾਈ ਕਰੋ [ਇਸ ਸੂਚੀ](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ਵਿੱਚ ਦਿੱਤੇ ਲਾਭਦਾਇਕ ਸ਼ਬਦਾਂ ਦੀ!

## ਅਸਾਈਨਮੈਂਟ 

[ਪੈਰਾਮੀਟਰਾਂ ਨਾਲ ਪ੍ਰਯੋਗ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->