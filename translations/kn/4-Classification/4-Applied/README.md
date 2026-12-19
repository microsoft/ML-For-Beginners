# ಪಾಕವಿಧಾನ ಶಿಫಾರಸು ಮಾಡುವ ವೆಬ್ ಆಪ್ ನಿರ್ಮಿಸಿ

ಈ ಪಾಠದಲ್ಲಿ, ಹಿಂದಿನ ಪಾಠಗಳಲ್ಲಿ ನೀವು ಕಲಿತ ಕೆಲವು ತಂತ್ರಗಳನ್ನು ಮತ್ತು ಈ ಸರಣಿಯುದ್ದಕ್ಕೂ ಬಳಸಿದ ರುಚಿಕರವಾದ ಪಾಕಪದ್ಧತಿಗಳ ಡೇಟಾಸೆಟ್ ಅನ್ನು ಬಳಸಿಕೊಂಡು ವರ್ಗೀಕರಣ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸುತ್ತೀರಿ. ಜೊತೆಗೆ, ಉಳಿಸಿದ ಮಾದರಿಯನ್ನು ಬಳಸಲು Onnx‌ನ ವೆಬ್ ರನ್‌ಟೈಮ್‌ನ ಸಹಾಯದಿಂದ ಒಂದು ಚಿಕ್ಕ ವೆಬ್ ಆಪ್ ನಿರ್ಮಿಸುತ್ತೀರಿ.

ಯಂತ್ರ ಕಲಿಕೆಯ ಅತ್ಯಂತ ಉಪಯುಕ್ತ ಪ್ರಾಯೋಗಿಕ ಬಳಕೆಗಳಲ್ಲಿ ಒಂದು ಶಿಫಾರಸು ವ್ಯವಸ್ಥೆಗಳನ್ನು ನಿರ್ಮಿಸುವುದು; ಆ ದಿಕ್ಕಿನಲ್ಲಿ ನೀವು ಇಂದು ಮೊದಲ ಹೆಜ್ಜೆ ಇಡಬಹುದು!

[![ಈ ವೆಬ್ ಆಪ್ ಅನ್ನು ಪರಿಚಯಿಸುತ್ತಿದ್ದೇವೆ](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 ವೀಡಿಯೊ ನೋಡಲು ಮೇಲಿನ ಚಿತ್ರವನ್ನು ಕ್ಲಿಕ್ ಮಾಡಿ: Jen Looper ವರ್ಗೀಕರಿಸಿದ ಪಾಕಪದ್ಧತಿಯ ಡೇಟಾವನ್ನು ಬಳಸಿಕೊಂಡು ವೆಬ್ ಆಪ್ ನಿರ್ಮಿಸುತ್ತಾರೆ

## [ಪಾಠಪೂರ್ವ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/25)

ಈ ಪಾಠದಲ್ಲಿ ನೀವು ಕಲಿಯುವುದು:

- ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿ Onnx ಮಾದರಿಯಾಗಿ ಉಳಿಸುವುದು ಹೇಗೆ
- ಮಾದರಿಯನ್ನು ಪರಿಶೀಲಿಸಲು Netron ಅನ್ನು ಬಳಸುವುದು ಹೇಗೆ
- ಅನುಮಾನ ನಿರ್ಣಯಕ್ಕಾಗಿ ವೆಬ್ ಆಪ್‌ನಲ್ಲಿ ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ಬಳಸುವುದು ಹೇಗೆ

## ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿ

ನಿಮ್ಮ ವ್ಯವಹಾರ ವ್ಯವಸ್ಥೆಗಳಿಗೆ ಈ ತಂತ್ರಜ್ಞಾನಗಳನ್ನು ಬಳಸಿಕೊಳ್ಳುವಲ್ಲಿ ಅನ್ವಯಿಕ ML ವ್ಯವಸ್ಥೆಗಳನ್ನು ನಿರ್ಮಿಸುವುದು ಒಂದು ಪ್ರಮುಖ ಭಾಗವಾಗಿದೆ. ನಿಮ್ಮ ವೆಬ್ ಅಪ್ಲಿಕೇಶನ್‌ಗಳಲ್ಲಿ ಮಾದರಿಗಳನ್ನು ಬಳಸಬಹುದು (ಹೀಗಾಗಿ ಅಗತ್ಯವಿದ್ದರೆ ಅವುಗಳನ್ನು ಆಫ್‌ಲೈನ್ ಸಂದರ್ಭದಲ್ಲಿಯೂ ಬಳಸಬಹುದು) Onnx ಬಳಸುವ ಮೂಲಕ.

ಒಂದು [ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ](../../3-Web-App/1-Web-App/README.md), ನೀವು UFO ಕಾಣಿಸಿಕೊಂಡ ಘಟನೆಗಳ ಬಗ್ಗೆ Regression ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿ, ಅದನ್ನು "pickled" ಮಾಡಿ, Flask ಆಪ್‌ನಲ್ಲಿ ಬಳಸಿದ್ದೀರಿ. ಈ ವಾಸ್ತುಶಿಲ್ಪವನ್ನು ತಿಳಿದುಕೊಳ್ಳುವುದು ಬಹಳ ಉಪಯುಕ್ತವಾದರೂ, ಇದು ಪೂರ್ಣ-ಸ್ಟ್ಯಾಕ್ Python ಆಪ್ ಆಗಿದೆ; ನಿಮ್ಮ ಅಗತ್ಯಗಳಲ್ಲಿ JavaScript ಅಪ್ಲಿಕೇಶನ್ ಬಳಸುವುದೂ ಸೇರಿರಬಹುದು. 

ಈ ಪಾಠದಲ್ಲಿ, ಅನುಮಾನ ನಿರ್ಣಯಕ್ಕಾಗಿ ಮೂಲಭೂತ JavaScript-ಆಧಾರಿತ ವ್ಯವಸ್ಥೆಯನ್ನು ನಿರ್ಮಿಸಬಹುದು. ಆದರೆ ಮೊದಲು, ನೀವು ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿ Onnx‌ನೊಂದಿಗೆ ಬಳಸಲು ಅದನ್ನು ಪರಿವರ್ತಿಸಬೇಕು.

## ಅಭ್ಯಾಸ - ವರ್ಗೀಕರಣ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿ

ಮೊದಲು, ನಾವು ಬಳಸಿದ ಸ್ವಚ್ಛಗೊಳಿಸಿದ ಪಾಕಪದ್ಧತಿಗಳ ಡೇಟಾಸೆಟ್ ಬಳಸಿ ವರ್ಗೀಕರಣ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿ. 

1. ಉಪಯುಕ್ತ ಲೈಬ್ರರಿಗಳನ್ನು ಆಮದು ಮಾಡಿಕೊಳ್ಳುವುದರಿಂದ ಪ್ರಾರಂಭಿಸಿ:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    ನಿಮಗೆ '[skl2onnx](https://onnx.ai/sklearn-onnx/)' ಅಗತ್ಯವಿದೆ; ಇದು ನಿಮ್ಮ Scikit-learn ಮಾದರಿಯನ್ನು Onnx ಸ್ವರೂಪಕ್ಕೆ ಪರಿವರ್ತಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ.

1. ನಂತರ, ಹಿಂದಿನ ಪಾಠಗಳಲ್ಲಿ ಮಾಡಿದಂತೆಯೇ CSV ಫೈಲ್ ಓದಲು `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. ಮೊದಲ ಎರಡು ಅನಗತ್ಯ ಕಾಲಮ್‌ಗಳನ್ನು ತೆಗೆದುಹಾಕಿ, ಉಳಿದ ಡೇಟಾವನ್ನು 'X' ಆಗಿ ಉಳಿಸಿ:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. ಲೇಬಲ್‌ಗಳನ್ನು 'y' ಆಗಿ ಉಳಿಸಿ:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### ತರಬೇತಿ ಪ್ರಕ್ರಿಯೆಯನ್ನು ಪ್ರಾರಂಭಿಸಿ

ಉತ್ತಮ ನಿಖರತೆ ಹೊಂದಿರುವ 'SVC' ಲೈಬ್ರರಿಯನ್ನು ನಾವು ಬಳಸುತ್ತೇವೆ.

1. Scikit-learn‌ನಿಂದ ಸೂಕ್ತ ಲೈಬ್ರರಿಗಳನ್ನು ಆಮದು ಮಾಡಿಕೊಳ್ಳಿ:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. ವರ್ಗಗಳ ಅನುಪಾತವನ್ನು ಉಳಿಸಿಕೊಂಡು ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಸೆಟ್‌ಗಳನ್ನು ಪ್ರತ್ಯೇಕಿಸಿ; ನಂತರ ತರಬೇತಿ ಸೆಟ್ ಅನ್ನು ಮಾತ್ರ ಸಮತೋಲನಗೊಳಿಸಿ:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    ವಿಭಜಿಸುವ ಮೊದಲು SMOTE ಅನ್ವಯಿಸುವುದರಿಂದ ಮಾಹಿತಿ ಸೋರಿಕೆಯಾಗಬಹುದು ಮತ್ತು ಮೌಲ್ಯಮಾಪನದ ಅಂಕಗಳು ಹೆಚ್ಚಾಗಿ ತೋರಬಹುದು. ಪರೀಕ್ಷಾ ಸೆಟ್ ಅನ್ನು ಹಾಗೆಯೇ ಬಿಡಿ: ಅದರಲ್ಲಿ ಸಹಜ ವರ್ಗ ವಿತರಣೆಯಿರುವ ಮೂಲ ಪಾಕವಿಧಾನಗಳು ಮಾತ್ರ ಇರಬೇಕು.

1. ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ ಮಾಡಿದಂತೆಯೇ SVC ವರ್ಗೀಕರಣ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿ:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. ಈಗ, ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ಪರೀಕ್ಷಿಸಿ; ಇದನ್ನು ಕರೆ ಮಾಡಿ `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. ಮಾದರಿಯ ಗುಣಮಟ್ಟವನ್ನು ಪರಿಶೀಲಿಸಲು ವರ್ಗೀಕರಣ ವರದಿಯನ್ನು ಮುದ್ರಿಸಿ:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    ಮೂಲ ಪರೀಕ್ಷಾ ಪಾಕವಿಧಾನಗಳ ಕುರಿತ ವರದಿಯ ಉದಾಹರಣೆ ಇಲ್ಲಿದೆ (ಲೈಬ್ರರಿ ಆವೃತ್ತಿಗಳ ಆಧಾರದ ಮೇಲೆ ಫಲಿತಾಂಶಗಳು ಬದಲಾಗಬಹುದು):

    ```output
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

### ನಿಮ್ಮ ಮಾದರಿಯನ್ನು Onnx‌ಗೆ ಪರಿವರ್ತಿಸಿ

ಸರಿಯಾದ Tensor ಸಂಖ್ಯೆಯನ್ನು ಬಳಸಿ ಪರಿವರ್ತಿಸುವುದನ್ನು ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಿ. ಈ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ 380 ಪದಾರ್ಥಗಳನ್ನು ಪಟ್ಟಿ ಮಾಡಲಾಗಿದೆ; ಆದ್ದರಿಂದ ಆ ಸಂಖ್ಯೆಯನ್ನು ಇಲ್ಲಿ ಸೂಚಿಸಬೇಕು `FloatTensorType`:

1. 380 Tensor ಸಂಖ್ಯೆಯನ್ನು ಬಳಸಿ ಪರಿವರ್ತಿಸಿ.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx ಅನ್ನು ರಚಿಸಿ ಫೈಲ್ ಆಗಿ ಉಳಿಸಿ **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > ನೀವು [ಆಯ್ಕೆಗಳು](https://onnx.ai/sklearn-onnx/parameterized.html) ಅನ್ನು ನಿಮ್ಮ ಪರಿವರ್ತನೆ ಸ್ಕ್ರಿಪ್ಟ್‌ನಲ್ಲಿ ನೀಡಬಹುದು ಎಂಬುದನ್ನು ಗಮನಿಸಿ. ಈ ಸಂದರ್ಭದಲ್ಲಿ, 'nocl' ಅನ್ನು True ಆಗಿಯೂ 'zipmap' ಅನ್ನು False ಆಗಿಯೂ ನೀಡಿದ್ದೇವೆ. ಇದು ವರ್ಗೀಕರಣ ಮಾದರಿಯಾಗಿರುವುದರಿಂದ, ನಿಘಂಟುಗಳ ಪಟ್ಟಿಯನ್ನು ರಚಿಸುವ ZipMap ಅನ್ನು ತೆಗೆದುಹಾಕುವ ಆಯ್ಕೆ ನಿಮಗಿದೆ (ಅಗತ್ಯವಿಲ್ಲ). `nocl` ಮಾದರಿಯಲ್ಲಿ ವರ್ಗದ ಮಾಹಿತಿಯನ್ನು ಸೇರಿಸಿರುವುದನ್ನು ಸೂಚಿಸುತ್ತದೆ. ಇದನ್ನು ಹೊಂದಿಸುವ ಮೂಲಕ ನಿಮ್ಮ ಮಾದರಿಯ ಗಾತ್ರವನ್ನು ಕಡಿಮೆ ಮಾಡಿ `nocl` 'True' ಗೆ. 

ಈಗ ಇಡೀ ನೋಟ್‌ಬುಕ್ ಅನ್ನು ರನ್ ಮಾಡಿದರೆ Onnx ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿ ಈ ಫೋಲ್ಡರ್‌ನಲ್ಲಿ ಉಳಿಸುತ್ತದೆ.

## ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ವೀಕ್ಷಿಸಿ

Onnx ಮಾದರಿಗಳನ್ನು Visual Studio Code‌ನಲ್ಲಿ ಸ್ಪಷ್ಟವಾಗಿ ನೋಡಲು ಸಾಧ್ಯವಿಲ್ಲ; ಆದರೆ ಅನೇಕ ಸಂಶೋಧಕರು ಮಾದರಿಯನ್ನು ಸರಿಯಾಗಿ ನಿರ್ಮಿಸಲಾಗಿದೆಯೇ ಎಂದು ದೃಶ್ಯೀಕರಿಸಲು ಬಳಸುವ ಉತ್ತಮ ಉಚಿತ ಸಾಫ್ಟ್‌ವೇರ್ ಇದೆ. ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ [Netron](https://github.com/lutzroeder/Netron) ಮತ್ತು ನಿಮ್ಮ model.onnx ಫೈಲ್ ತೆರೆಯಿರಿ. 380 ಇನ್‌ಪುಟ್‌ಗಳು ಮತ್ತು ವರ್ಗೀಕರಣದೊಂದಿಗೆ ನಿಮ್ಮ ಸರಳ ಮಾದರಿಯನ್ನು ದೃಶ್ಯೀಕರಿಸಿ ನೋಡಬಹುದು:

![Netron ದೃಶ್ಯ](../../../../translated_images/kn/netron.a05f39410211915e.webp)

ನಿಮ್ಮ ಮಾದರಿಗಳನ್ನು ವೀಕ್ಷಿಸಲು Netron ಒಂದು ಸಹಾಯಕ ಸಾಧನವಾಗಿದೆ.

ಈಗ ಈ ಅಚ್ಚುಕಟ್ಟಾದ ಮಾದರಿಯನ್ನು ವೆಬ್ ಆಪ್‌ನಲ್ಲಿ ಬಳಸಲು ನೀವು ಸಿದ್ಧರಾಗಿದ್ದೀರಿ. ನಿಮ್ಮ ಫ್ರಿಜ್‌ನಲ್ಲಿರುವ ಪದಾರ್ಥಗಳನ್ನು ನೋಡಿದಾಗ, ಮಾದರಿಯು ನಿರ್ಧರಿಸಿದ ನಿರ್ದಿಷ್ಟ ಪಾಕಪದ್ಧತಿಯನ್ನು ಬೇಯಿಸಲು ಉಳಿದಿರುವ ಯಾವ ಪದಾರ್ಥಗಳ ಸಂಯೋಜನೆಯನ್ನು ಬಳಸಬಹುದು ಎಂದು ಕಂಡುಹಿಡಿಯಲು ಸಹಾಯವಾಗುವ ಆಪ್ ನಿರ್ಮಿಸೋಣ.

## ಶಿಫಾರಸು ಮಾಡುವ ವೆಬ್ ಅಪ್ಲಿಕೇಶನ್ ನಿರ್ಮಿಸಿ

ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ನೇರವಾಗಿ ವೆಬ್ ಆಪ್‌ನಲ್ಲಿ ಬಳಸಬಹುದು. ಈ ವಾಸ್ತುಶಿಲ್ಪವು ಅದನ್ನು ಸ್ಥಳೀಯವಾಗಿ ಮತ್ತು ಅಗತ್ಯವಿದ್ದರೆ ಆಫ್‌ಲೈನ್‌ನಲ್ಲಿಯೂ ಚಲಾಯಿಸಲು ಅನುವು ಮಾಡಿಕೊಡುತ್ತದೆ. ಮೊದಲು, ಒಂದು `index.html` ನಿಮ್ಮ `model.onnx` ಫೈಲ್ ಉಳಿಸಿದ ಅದೇ ಫೋಲ್ಡರ್‌ನಲ್ಲಿ ಫೈಲ್ ಅನ್ನು ರಚಿಸಿ.

1. ಈ ಫೈಲ್‌ನಲ್ಲಿ _index.html_, ಕೆಳಗಿನ ಮಾರ್ಕ್‌ಅಪ್ ಸೇರಿಸಿ:

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. ಈಗ, `body` ಟ್ಯಾಗ್‌ಗಳ ಒಳಗೆ ಕೆಲಸ ಮಾಡುತ್ತಾ, ಕೆಲವು ಪದಾರ್ಥಗಳನ್ನು ತೋರಿಸುವ ಚೆಕ್‌ಬಾಕ್ಸ್‌ಗಳ ಪಟ್ಟಿಗಾಗಿ ಸ್ವಲ್ಪ ಮಾರ್ಕ್‌ಅಪ್ ಸೇರಿಸಿ:

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    ಪ್ರತಿ ಚೆಕ್‌ಬಾಕ್ಸ್‌ಗೆ ಒಂದು ಮೌಲ್ಯ ನೀಡಿರುವುದನ್ನು ಗಮನಿಸಿ. ಇದು ಡೇಟಾಸೆಟ್ ಪ್ರಕಾರ ಆ ಪದಾರ್ಥ ಇರುವ ಸೂಚ್ಯಂಕವನ್ನು ಪ್ರತಿಬಿಂಬಿಸುತ್ತದೆ. ಉದಾಹರಣೆಗೆ, ಈ ವರ್ಣಮಾಲಾ ಪಟ್ಟಿಯಲ್ಲಿ Apple ಐದನೇ ಕಾಲಮ್‌ನಲ್ಲಿದೆ; ಆದ್ದರಿಂದ ಎಣಿಕೆಯನ್ನು 0ರಿಂದ ಪ್ರಾರಂಭಿಸುವುದರಿಂದ ಅದರ ಮೌಲ್ಯ '4' ಆಗಿದೆ. ನಿರ್ದಿಷ್ಟ ಪದಾರ್ಥದ ಸೂಚ್ಯಂಕವನ್ನು ಕಂಡುಹಿಡಿಯಲು ನೀವು [ಪದಾರ್ಥಗಳ ಸ್ಪ್ರೆಡ್‌ಶೀಟ್](../../../../4-Classification/data/ingredient_indexes.csv) ಅನ್ನು ಪರಿಶೀಲಿಸಬಹುದು.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. ಮೊದಲು, [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > ನಿಮ್ಮ Onnx ಮಾದರಿಗಳನ್ನು ವ್ಯಾಪಕ ಶ್ರೇಣಿಯ ಹಾರ್ಡ್‌ವೇರ್ ಪ್ಲಾಟ್‌ಫಾರ್ಮ್‌ಗಳಲ್ಲಿ ಚಲಾಯಿಸಲು, ಅವುಗಳ ಆಪ್ಟಿಮೈಸೇಶನ್‌ಗಳು ಮತ್ತು API ಸಹಿತ, Onnx Runtime ಅನ್ನು ಬಳಸಲಾಗುತ್ತದೆ.

1. Runtime ಸಿದ್ಧವಾದ ನಂತರ, ನೀವು ಅದನ್ನು ಹೀಗೆ ಕರೆಯಬಹುದು:

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

ಈ ಕೋಡ್‌ನಲ್ಲಿ ಹಲವಾರು ಸಂಗತಿಗಳು ನಡೆಯುತ್ತಿವೆ:

1. ನೀವು 380 ಸಂಭವನೀಯ ಮೌಲ್ಯಗಳ ಒಂದು ಅರೇ ರಚಿಸಿದ್ದೀರಿ (1 ಅಥವಾ 0) ಪದಾರ್ಥದ ಚೆಕ್‌ಬಾಕ್ಸ್ ಆಯ್ಕೆಯಾಗಿದೆಯೇ ಎಂಬುದರ ಆಧಾರದ ಮೇಲೆ, ಅನುಮಾನ ನಿರ್ಣಯಕ್ಕಾಗಿ ಮಾದರಿಗೆ ಹೊಂದಿಸಿ ಕಳುಹಿಸಲಾಗುತ್ತದೆ.
2. ನೀವು ಚೆಕ್‌ಬಾಕ್ಸ್‌ಗಳ ಒಂದು ಅರೇ ಮತ್ತು ಅವುಗಳನ್ನು ಆಯ್ಕೆ ಮಾಡಲಾಗಿದೆಯೇ ಎಂದು ನಿರ್ಧರಿಸುವ ವಿಧಾನವನ್ನು ರಚಿಸಿದ್ದೀರಿ; ಅದನ್ನು `init` ಅಪ್ಲಿಕೇಶನ್ ಪ್ರಾರಂಭವಾದಾಗ ಕರೆಯುವ ಫಂಕ್ಷನ್‌ನಲ್ಲಿ ಬಳಸಲಾಗುತ್ತದೆ. ಚೆಕ್‌ಬಾಕ್ಸ್ ಆಯ್ಕೆಯಾದಾಗ, `ingredients` ಆಯ್ಕೆ ಮಾಡಿದ ಪದಾರ್ಥವನ್ನು ಪ್ರತಿಬಿಂಬಿಸುವಂತೆ ಅರೇ ಬದಲಾಗುತ್ತದೆ.
3. ನೀವು ಒಂದು `testCheckboxes` ಯಾವುದಾದರೂ ಚೆಕ್‌ಬಾಕ್ಸ್ ಆಯ್ಕೆಯಾಗಿದೆಯೇ ಎಂದು ಪರಿಶೀಲಿಸುವ ಫಂಕ್ಷನ್ ಅನ್ನು ರಚಿಸಿದ್ದೀರಿ.
4. ನೀವು `startInference` ಬಟನ್ ಒತ್ತಿದಾಗ ಫಂಕ್ಷನ್ ಅನ್ನು ಬಳಸುತ್ತೀರಿ; ಯಾವುದೇ ಚೆಕ್‌ಬಾಕ್ಸ್ ಆಯ್ಕೆಯಾಗಿದ್ದರೆ, ಅನುಮಾನ ನಿರ್ಣಯವನ್ನು ಪ್ರಾರಂಭಿಸುತ್ತೀರಿ.
5. ಅನುಮಾನ ನಿರ್ಣಯ ಪ್ರಕ್ರಿಯೆಯಲ್ಲಿ ಇವು ಸೇರಿವೆ:
   1. ಮಾದರಿಯನ್ನು ಅಸಮಕಾಲಿಕವಾಗಿ ಲೋಡ್ ಮಾಡಲು ಸಿದ್ಧಪಡಿಸುವುದು
   2. ಮಾದರಿಗೆ ಕಳುಹಿಸಲು Tensor ರಚನೆಯನ್ನು ರಚಿಸುವುದು
   3. ನೀವು ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡುವಾಗ ರಚಿಸಿದ `float_input` ಇನ್‌ಪುಟ್ ಅನ್ನು ಪ್ರತಿಬಿಂಬಿಸುವ 'feeds' ರಚಿಸುವುದು (ಆ ಹೆಸರನ್ನು ಪರಿಶೀಲಿಸಲು Netron ಬಳಸಬಹುದು)
   4. ಈ 'feeds' ಅನ್ನು ಮಾದರಿಗೆ ಕಳುಹಿಸಿ ಪ್ರತಿಕ್ರಿಯೆಗಾಗಿ ಕಾಯುವುದು

## ನಿಮ್ಮ ಅಪ್ಲಿಕೇಶನ್ ಅನ್ನು ಪರೀಕ್ಷಿಸಿ

ನಿಮ್ಮ index.html ಫೈಲ್ ಇರುವ ಫೋಲ್ಡರ್‌ನಲ್ಲಿ Visual Studio Code‌ನಲ್ಲಿ ಟರ್ಮಿನಲ್ ಸೆಷನ್ ತೆರೆಯಿರಿ. ನೀವು [http-server](https://www.npmjs.com/package/http-server) ಜಾಗತಿಕವಾಗಿ ಸ್ಥಾಪಿಸಿರುವುದನ್ನು ಖಚಿತಪಡಿಸಿಕೊಂಡು, ಪ್ರಾಂಪ್ಟ್‌ನಲ್ಲಿ `http-server` ಎಂದು ಟೈಪ್ ಮಾಡಿ. localhost ತೆರೆಯುತ್ತದೆ; ಅಲ್ಲಿ ನಿಮ್ಮ ವೆಬ್ ಆಪ್ ಅನ್ನು ವೀಕ್ಷಿಸಬಹುದು. ವಿವಿಧ ಪದಾರ್ಥಗಳ ಆಧಾರದ ಮೇಲೆ ಯಾವ ಪಾಕಪದ್ಧತಿಯನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ ಎಂದು ಪರಿಶೀಲಿಸಿ:

![ಪದಾರ್ಥಗಳ ವೆಬ್ ಆಪ್](../../../../translated_images/kn/web-app.4c76450cabe20036.webp)

ಅಭಿನಂದನೆಗಳು, ಕೆಲವು ಕ್ಷೇತ್ರಗಳಿರುವ 'ಶಿಫಾರಸು' ವೆಬ್ ಆಪ್ ಅನ್ನು ನೀವು ನಿರ್ಮಿಸಿದ್ದೀರಿ. ಈ ವ್ಯವಸ್ಥೆಯನ್ನು ಇನ್ನಷ್ಟು ವಿಸ್ತರಿಸಲು ಸ್ವಲ್ಪ ಸಮಯ ತೆಗೆದುಕೊಳ್ಳಿ!
## 🚀ಸವಾಲು

ನಿಮ್ಮ ವೆಬ್ ಆಪ್ ತುಂಬಾ ಸರಳವಾಗಿದೆ; ಆದ್ದರಿಂದ [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) ಡೇಟಾದಲ್ಲಿರುವ ಪದಾರ್ಥಗಳು ಮತ್ತು ಅವುಗಳ ಸೂಚ್ಯಂಕಗಳನ್ನು ಬಳಸಿ ಅದನ್ನು ಇನ್ನಷ್ಟು ವಿಸ್ತರಿಸಿ. ನಿರ್ದಿಷ್ಟ ರಾಷ್ಟ್ರೀಯ ಖಾದ್ಯವನ್ನು ತಯಾರಿಸಲು ಯಾವ ರುಚಿಗಳ ಸಂಯೋಜನೆಗಳು ಸೂಕ್ತವಾಗುತ್ತವೆ?

## [ಪಾಠೋತ್ತರ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## ಪುನರಾವಲೋಕನ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

ಈ ಪಾಠವು ಆಹಾರ ಪದಾರ್ಥಗಳಿಗಾಗಿ ಶಿಫಾರಸು ವ್ಯವಸ್ಥೆ ನಿರ್ಮಿಸುವ ಉಪಯುಕ್ತತೆಯನ್ನು ಮಾತ್ರ ಪರಿಚಯಿಸಿದೆ; ಆದರೆ ML ಅಪ್ಲಿಕೇಶನ್‌ಗಳ ಈ ಕ್ಷೇತ್ರದಲ್ಲಿ ಅನೇಕ ಉದಾಹರಣೆಗಳಿವೆ. ಈ ವ್ಯವಸ್ಥೆಗಳನ್ನು ಹೇಗೆ ನಿರ್ಮಿಸುತ್ತಾರೆ ಎಂಬುದರ ಕುರಿತು ಇನ್ನಷ್ಟು ಓದಿ:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## ಕಾರ್ಯಯೋಜನೆ 

[ಹೊಸ ಶಿಫಾರಸು ವ್ಯವಸ್ಥೆಯನ್ನು ನಿರ್ಮಿಸಿ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->