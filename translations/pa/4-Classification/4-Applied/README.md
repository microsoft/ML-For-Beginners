# ਪਕਵਾਨਾਂ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕਰਨ ਵਾਲੀ ਵੈੱਬ ਐਪ ਬਣਾਓ

ਇਸ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਪਿਛਲੇ ਪਾਠਾਂ ਵਿੱਚ ਸਿੱਖੀਆਂ ਕੁਝ ਤਕਨੀਕਾਂ ਅਤੇ ਇਸ ਲੜੀ ਵਿੱਚ ਵਰਤੇ ਗਏ ਸੁਆਦੀ ਪਕਵਾਨਾਂ ਦੇ ਡੇਟਾਸੈੱਟ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਇੱਕ ਵਰਗੀਕਰਨ ਮਾਡਲ ਬਣਾਓਗੇ। ਇਸ ਤੋਂ ਇਲਾਵਾ, ਤੁਸੀਂ Onnx ਦੇ ਵੈੱਬ ਰਨਟਾਈਮ ਦੀ ਮਦਦ ਨਾਲ ਸੁਰੱਖਿਅਤ ਕੀਤੇ ਮਾਡਲ ਦੀ ਵਰਤੋਂ ਕਰਨ ਲਈ ਇੱਕ ਛੋਟੀ ਵੈੱਬ ਐਪ ਬਣਾਓਗੇ।

ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦੇ ਸਭ ਤੋਂ ਲਾਹੇਵੰਦ ਵਿਹਾਰਕ ਉਪਯੋਗਾਂ ਵਿੱਚੋਂ ਇੱਕ ਸਿਫ਼ਾਰਸ਼ ਪ੍ਰਣਾਲੀਆਂ ਬਣਾਉਣਾ ਹੈ, ਅਤੇ ਤੁਸੀਂ ਅੱਜ ਹੀ ਇਸ ਦਿਸ਼ਾ ਵਿੱਚ ਪਹਿਲਾ ਕਦਮ ਚੁੱਕ ਸਕਦੇ ਹੋ!

[![ਇਹ ਵੈੱਬ ਐਪ ਪੇਸ਼ ਹੈ](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 ਵੀਡੀਓ ਦੇਖਣ ਲਈ ਉੱਪਰ ਦਿੱਤੀ ਤਸਵੀਰ 'ਤੇ ਕਲਿੱਕ ਕਰੋ: Jen Looper ਵਰਗੀਕ੍ਰਿਤ ਪਕਵਾਨ ਡੇਟਾ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਇੱਕ ਵੈੱਬ ਐਪ ਬਣਾਉਂਦੀ ਹੈ

## [ਪਾਠ ਤੋਂ ਪਹਿਲਾਂ ਦੀ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/25)

ਇਸ ਪਾਠ ਵਿੱਚ ਤੁਸੀਂ ਸਿੱਖੋਗੇ:

- ਮਾਡਲ ਕਿਵੇਂ ਬਣਾਉਣਾ ਹੈ ਅਤੇ ਇਸਨੂੰ Onnx ਮਾਡਲ ਵਜੋਂ ਕਿਵੇਂ ਸੁਰੱਖਿਅਤ ਕਰਨਾ ਹੈ
- ਮਾਡਲ ਦੀ ਜਾਂਚ ਕਰਨ ਲਈ Netron ਦੀ ਵਰਤੋਂ ਕਿਵੇਂ ਕਰਨੀ ਹੈ
- ਅਨੁਮਾਨ ਲਗਾਉਣ ਲਈ ਵੈੱਬ ਐਪ ਵਿੱਚ ਆਪਣਾ ਮਾਡਲ ਕਿਵੇਂ ਵਰਤਣਾ ਹੈ

## ਆਪਣਾ ਮਾਡਲ ਬਣਾਓ

ਆਪਣੇ ਕਾਰੋਬਾਰੀ ਸਿਸਟਮਾਂ ਲਈ ਇਨ੍ਹਾਂ ਤਕਨਾਲੋਜੀਆਂ ਦਾ ਲਾਭ ਲੈਣ ਵਾਸਤੇ ਲਾਗੂ ML ਸਿਸਟਮ ਬਣਾਉਣਾ ਮਹੱਤਵਪੂਰਨ ਹੈ। ਤੁਸੀਂ ਆਪਣੇ ਵੈੱਬ ਐਪਲੀਕੇਸ਼ਨਾਂ ਵਿੱਚ ਮਾਡਲਾਂ ਦੀ ਵਰਤੋਂ ਕਰ ਸਕਦੇ ਹੋ (ਅਤੇ ਇਸ ਤਰ੍ਹਾਂ ਲੋੜ ਪੈਣ 'ਤੇ ਉਹਨਾਂ ਨੂੰ ਔਫਲਾਈਨ ਸੰਦਰਭ ਵਿੱਚ ਵਰਤ ਸਕਦੇ ਹੋ) Onnx ਦੀ ਵਰਤੋਂ ਕਰਕੇ।

ਇੱਕ [ਪਿਛਲੇ ਪਾਠ](../../3-Web-App/1-Web-App/README.md)ਵਿੱਚ, ਤੁਸੀਂ UFO ਦੇਖੇ ਜਾਣ ਬਾਰੇ ਇੱਕ Regression ਮਾਡਲ ਬਣਾਇਆ, ਇਸਨੂੰ "pickle" ਕੀਤਾ ਅਤੇ Flask ਐਪ ਵਿੱਚ ਵਰਤਿਆ। ਇਹ ਆਰਕੀਟੈਕਚਰ ਜਾਣਨਾ ਬਹੁਤ ਲਾਹੇਵੰਦ ਹੈ, ਪਰ ਇਹ ਇੱਕ ਪੂਰੀ-ਸਟੈਕ Python ਐਪ ਹੈ, ਅਤੇ ਤੁਹਾਡੀਆਂ ਲੋੜਾਂ ਵਿੱਚ JavaScript ਐਪਲੀਕੇਸ਼ਨ ਦੀ ਵਰਤੋਂ ਵੀ ਸ਼ਾਮਲ ਹੋ ਸਕਦੀ ਹੈ। 

ਇਸ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਅਨੁਮਾਨ ਲਗਾਉਣ ਲਈ JavaScript-ਆਧਾਰਿਤ ਇੱਕ ਬੁਨਿਆਦੀ ਸਿਸਟਮ ਬਣਾ ਸਕਦੇ ਹੋ। ਹਾਲਾਂਕਿ, ਪਹਿਲਾਂ ਤੁਹਾਨੂੰ ਇੱਕ ਮਾਡਲ ਨੂੰ ਟ੍ਰੇਨ ਕਰਕੇ Onnx ਨਾਲ ਵਰਤਣ ਲਈ ਇਸਦਾ ਰੂਪਾਂਤਰਨ ਕਰਨਾ ਪਵੇਗਾ।

## ਅਭਿਆਸ - ਵਰਗੀਕਰਨ ਮਾਡਲ ਨੂੰ ਟ੍ਰੇਨ ਕਰੋ

ਪਹਿਲਾਂ, ਸਾਫ਼ ਕੀਤੇ ਹੋਏ ਪਕਵਾਨਾਂ ਦੇ ਡੇਟਾਸੈੱਟ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਇੱਕ ਵਰਗੀਕਰਨ ਮਾਡਲ ਟ੍ਰੇਨ ਕਰੋ, ਜਿਸਦੀ ਵਰਤੋਂ ਅਸੀਂ ਕੀਤੀ ਸੀ। 

1. ਲਾਭਦਾਇਕ ਲਾਇਬ੍ਰੇਰੀਆਂ ਇੰਪੋਰਟ ਕਰਕੇ ਸ਼ੁਰੂ ਕਰੋ:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    ਤੁਹਾਨੂੰ '[skl2onnx](https://onnx.ai/sklearn-onnx/)' ਦੀ ਲੋੜ ਹੈ, ਜੋ ਤੁਹਾਡੇ Scikit-learn ਮਾਡਲ ਨੂੰ Onnx ਫਾਰਮੈਟ ਵਿੱਚ ਬਦਲਣ ਵਿੱਚ ਮਦਦ ਕਰੇਗਾ।

1. ਫਿਰ, ਆਪਣੇ ਡੇਟਾ ਨਾਲ ਉਸੇ ਤਰ੍ਹਾਂ ਕੰਮ ਕਰੋ ਜਿਵੇਂ ਤੁਸੀਂ ਪਿਛਲੇ ਪਾਠਾਂ ਵਿੱਚ ਕੀਤਾ ਸੀ— `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. CSV ਫ਼ਾਈਲ ਪੜ੍ਹ ਕੇ ਪਹਿਲੇ ਦੋ ਬੇਲੋੜੇ ਕਾਲਮ ਹਟਾਓ ਅਤੇ ਬਾਕੀ ਡੇਟਾ ਨੂੰ 'X' ਵਜੋਂ ਸੁਰੱਖਿਅਤ ਕਰੋ:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. ਲੇਬਲਾਂ ਨੂੰ 'y' ਵਜੋਂ ਸੁਰੱਖਿਅਤ ਕਰੋ:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### ਟ੍ਰੇਨਿੰਗ ਪ੍ਰਕਿਰਿਆ ਸ਼ੁਰੂ ਕਰੋ

ਅਸੀਂ 'SVC' ਲਾਇਬ੍ਰੇਰੀ ਵਰਤਾਂਗੇ, ਜਿਸਦੀ ਸ਼ੁੱਧਤਾ ਚੰਗੀ ਹੈ।

1. Scikit-learn ਤੋਂ ਢੁਕਵੀਆਂ ਲਾਇਬ੍ਰੇਰੀਆਂ ਇੰਪੋਰਟ ਕਰੋ:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. ਕਲਾਸਾਂ ਦੇ ਅਨੁਪਾਤ ਨੂੰ ਬਰਕਰਾਰ ਰੱਖਦਿਆਂ ਟ੍ਰੇਨਿੰਗ ਅਤੇ ਟੈਸਟ ਸੈੱਟ ਵੱਖ ਕਰੋ, ਫਿਰ ਸਿਰਫ਼ ਟ੍ਰੇਨਿੰਗ ਸੈੱਟ ਨੂੰ ਸੰਤੁਲਿਤ ਕਰੋ:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    ਵੰਡਣ ਤੋਂ ਪਹਿਲਾਂ SMOTE ਲਾਗੂ ਕਰਨ ਨਾਲ ਜਾਣਕਾਰੀ ਲੀਕ ਹੋ ਸਕਦੀ ਹੈ ਅਤੇ ਮੁਲਾਂਕਣ ਦੇ ਅੰਕ ਵਧਾ-ਚੜ੍ਹਾ ਕੇ ਦਿਖ ਸਕਦੇ ਹਨ। ਟੈਸਟ ਸੈੱਟ ਨੂੰ ਬਦਲਿਆ ਨਾ ਜਾਣ ਦਿਓ: ਇਸ ਵਿੱਚ ਸਿਰਫ਼ ਅਸਲ ਪਕਵਾਨ ਹੋਣੇ ਚਾਹੀਦੇ ਹਨ ਅਤੇ ਉਹਨਾਂ ਦੀ ਕੁਦਰਤੀ ਕਲਾਸ ਵੰਡ ਬਰਕਰਾਰ ਰਹਿਣੀ ਚਾਹੀਦੀ ਹੈ।

1. ਪਿਛਲੇ ਪਾਠ ਵਾਂਗ SVC ਵਰਗੀਕਰਨ ਮਾਡਲ ਬਣਾਓ:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. ਹੁਣ ਆਪਣੇ ਮਾਡਲ ਦੀ ਜਾਂਚ ਕਰੋ, `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. ਮਾਡਲ ਦੀ ਗੁਣਵੱਤਾ ਜਾਂਚਣ ਲਈ ਵਰਗੀਕਰਨ ਰਿਪੋਰਟ ਪ੍ਰਿੰਟ ਕਰੋ:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    ਅਸਲ ਟੈਸਟ ਪਕਵਾਨਾਂ ਦੀ ਇੱਕ ਨਮੂਨਾ ਰਿਪੋਰਟ ਇਹ ਹੈ (ਲਾਇਬ੍ਰੇਰੀ ਦੇ ਵਰਜਨਾਂ ਅਨੁਸਾਰ ਨਤੀਜੇ ਵੱਖਰੇ ਹੋ ਸਕਦੇ ਹਨ):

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

### ਆਪਣੇ ਮਾਡਲ ਨੂੰ Onnx ਵਿੱਚ ਬਦਲੋ

ਯਕੀਨੀ ਬਣਾਓ ਕਿ ਰੂਪਾਂਤਰਨ ਸਮੇਂ Tensor ਦੀ ਸਹੀ ਗਿਣਤੀ ਵਰਤੀ ਗਈ ਹੋਵੇ। ਇਸ ਡੇਟਾਸੈੱਟ ਵਿੱਚ 380 ਸਮੱਗਰੀਆਂ ਦਿੱਤੀਆਂ ਹਨ, ਇਸ ਲਈ ਤੁਹਾਨੂੰ ਇਹ ਗਿਣਤੀ ਦਰਜ ਕਰਨੀ ਪਵੇਗੀ `FloatTensorType`:

1. 380 ਦੀ Tensor ਗਿਣਤੀ ਵਰਤ ਕੇ ਰੂਪਾਂਤਰਨ ਕਰੋ।

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx ਬਣਾਓ ਅਤੇ ਇਸਨੂੰ ਇੱਕ ਫ਼ਾਈਲ ਵਜੋਂ ਸੁਰੱਖਿਅਤ ਕਰੋ **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > ਧਿਆਨ ਦਿਓ, ਤੁਸੀਂ [options](https://onnx.ai/sklearn-onnx/parameterized.html) ਆਪਣੀ ਰੂਪਾਂਤਰਨ ਸਕ੍ਰਿਪਟ ਵਿੱਚ ਦੇ ਸਕਦੇ ਹੋ। ਇਸ ਮਾਮਲੇ ਵਿੱਚ, ਅਸੀਂ 'nocl' ਨੂੰ True ਅਤੇ 'zipmap' ਨੂੰ False ਦਿੱਤਾ ਹੈ। ਕਿਉਂਕਿ ਇਹ ਇੱਕ ਵਰਗੀਕਰਨ ਮਾਡਲ ਹੈ, ਤੁਸੀਂ ZipMap ਨੂੰ ਹਟਾ ਸਕਦੇ ਹੋ, ਜੋ ਡਿਕਸ਼ਨਰੀਆਂ ਦੀ ਸੂਚੀ ਬਣਾਉਂਦਾ ਹੈ (ਇਸਦੀ ਲੋੜ ਨਹੀਂ). `nocl` ਦਾ ਮਤਲਬ ਹੈ ਕਿ ਮਾਡਲ ਵਿੱਚ ਕਲਾਸ ਦੀ ਜਾਣਕਾਰੀ ਸ਼ਾਮਲ ਕੀਤੀ ਜਾ ਰਹੀ ਹੈ। ਸੈੱਟ ਕਰਕੇ ਆਪਣੇ ਮਾਡਲ ਦਾ ਆਕਾਰ ਘਟਾਓ `nocl` 'True' ਲਈ। 

ਹੁਣ ਪੂਰੀ ਨੋਟਬੁੱਕ ਚਲਾਉਣ ਨਾਲ Onnx ਮਾਡਲ ਬਣੇਗਾ ਅਤੇ ਇਸ ਫੋਲਡਰ ਵਿੱਚ ਸੁਰੱਖਿਅਤ ਹੋ ਜਾਵੇਗਾ।

## ਆਪਣਾ ਮਾਡਲ ਵੇਖੋ

Onnx ਮਾਡਲ Visual Studio Code ਵਿੱਚ ਆਸਾਨੀ ਨਾਲ ਦਿਖਾਈ ਨਹੀਂ ਦਿੰਦੇ, ਪਰ ਇੱਕ ਬਹੁਤ ਵਧੀਆ ਮੁਫ਼ਤ ਸੌਫ਼ਟਵੇਅਰ ਹੈ ਜਿਸਦੀ ਵਰਤੋਂ ਕਈ ਖੋਜਕਰਤਾ ਮਾਡਲ ਨੂੰ ਵੇਖਣ ਅਤੇ ਇਹ ਯਕੀਨੀ ਬਣਾਉਣ ਲਈ ਕਰਦੇ ਹਨ ਕਿ ਇਹ ਸਹੀ ਤਰ੍ਹਾਂ ਬਣਿਆ ਹੈ। ਡਾਊਨਲੋਡ ਕਰੋ [Netron](https://github.com/lutzroeder/Netron) ਅਤੇ ਆਪਣੀ model.onnx ਫ਼ਾਈਲ ਖੋਲ੍ਹੋ। ਤੁਸੀਂ ਆਪਣੇ ਸਧਾਰਨ ਮਾਡਲ ਦਾ ਦ੍ਰਿਸ਼ ਦੇਖ ਸਕਦੇ ਹੋ, ਜਿਸ ਵਿੱਚ ਇਸਦੇ 380 ਇਨਪੁੱਟ ਅਤੇ ਵਰਗੀਕਰਤਾ ਦਿੱਤੇ ਹਨ:

![Netron ਦਾ ਦ੍ਰਿਸ਼](../../../../translated_images/pa/netron.a05f39410211915e.webp)

Netron ਤੁਹਾਡੇ ਮਾਡਲਾਂ ਨੂੰ ਵੇਖਣ ਲਈ ਇੱਕ ਲਾਹੇਵੰਦ ਟੂਲ ਹੈ।

ਹੁਣ ਤੁਸੀਂ ਇਸ ਵਧੀਆ ਮਾਡਲ ਨੂੰ ਵੈੱਬ ਐਪ ਵਿੱਚ ਵਰਤਣ ਲਈ ਤਿਆਰ ਹੋ। ਆਓ ਇੱਕ ਐਪ ਬਣਾਈਏ, ਜੋ ਫਰਿੱਜ ਖੋਲ੍ਹ ਕੇ ਇਹ ਸੋਚਣ ਵੇਲੇ ਕੰਮ ਆਵੇਗੀ ਕਿ ਬਚੀਆਂ ਹੋਈਆਂ ਸਮੱਗਰੀਆਂ ਦੇ ਕਿਹੜੇ ਜੋੜ ਨਾਲ ਤੁਸੀਂ ਕੋਈ ਖਾਸ ਪਕਵਾਨ ਬਣਾ ਸਕਦੇ ਹੋ—ਇਸਦਾ ਫ਼ੈਸਲਾ ਤੁਹਾਡਾ ਮਾਡਲ ਕਰੇਗਾ।

## ਸਿਫ਼ਾਰਸ਼ ਕਰਨ ਵਾਲੀ ਵੈੱਬ ਐਪਲੀਕੇਸ਼ਨ ਬਣਾਓ

ਤੁਸੀਂ ਆਪਣੇ ਮਾਡਲ ਨੂੰ ਸਿੱਧੇ ਵੈੱਬ ਐਪ ਵਿੱਚ ਵਰਤ ਸਕਦੇ ਹੋ। ਇਹ ਆਰਕੀਟੈਕਚਰ ਤੁਹਾਨੂੰ ਇਸਨੂੰ ਸਥਾਨਕ ਤੌਰ 'ਤੇ, ਅਤੇ ਲੋੜ ਪੈਣ 'ਤੇ ਔਫਲਾਈਨ ਵੀ ਚਲਾਉਣ ਦਿੰਦਾ ਹੈ। ਇੱਕ `index.html` ਫ਼ਾਈਲ ਬਣਾਕੇ ਸ਼ੁਰੂ ਕਰੋ, ਉਸੇ ਫੋਲਡਰ ਵਿੱਚ ਜਿੱਥੇ ਤੁਸੀਂ ਆਪਣੀ `model.onnx` ਫ਼ਾਈਲ ਸੁਰੱਖਿਅਤ ਕੀਤੀ ਸੀ।

1. ਇਸ ਫ਼ਾਈਲ ਵਿੱਚ _index.html_, ਹੇਠਾਂ ਦਿੱਤਾ ਮਾਰਕਅੱਪ ਸ਼ਾਮਲ ਕਰੋ:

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

1. ਹੁਣ, `body` ਟੈਗਾਂ ਦੇ ਅੰਦਰ, ਕੁਝ ਸਮੱਗਰੀਆਂ ਲਈ ਚੋਣ-ਖਾਨਿਆਂ ਦੀ ਸੂਚੀ ਦਿਖਾਉਣ ਵਾਸਤੇ ਥੋੜ੍ਹਾ ਜਿਹਾ ਮਾਰਕਅੱਪ ਸ਼ਾਮਲ ਕਰੋ:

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

    ਧਿਆਨ ਦਿਓ ਕਿ ਹਰ ਚੋਣ-ਖਾਨੇ ਨੂੰ ਇੱਕ ਮੁੱਲ ਦਿੱਤਾ ਗਿਆ ਹੈ। ਇਹ ਡੇਟਾਸੈੱਟ ਅਨੁਸਾਰ ਸਮੱਗਰੀ ਦੇ ਸੂਚਕਾਂਕ ਨੂੰ ਦਰਸਾਉਂਦਾ ਹੈ। ਮਿਸਾਲ ਲਈ, ਇਸ ਵਰਣਮਾਲਾ ਅਨੁਸਾਰ ਸੂਚੀ ਵਿੱਚ Apple ਪੰਜਵੇਂ ਕਾਲਮ ਵਿੱਚ ਹੈ, ਇਸ ਲਈ ਇਸਦਾ ਮੁੱਲ '4' ਹੈ ਕਿਉਂਕਿ ਅਸੀਂ ਗਿਣਤੀ 0 ਤੋਂ ਸ਼ੁਰੂ ਕਰਦੇ ਹਾਂ। ਤੁਸੀਂ [ਸਮੱਗਰੀਆਂ ਦੀ ਸਪ੍ਰੈਡਸ਼ੀਟ](../../../../4-Classification/data/ingredient_indexes.csv) ਵੇਖ ਕੇ ਕਿਸੇ ਸਮੱਗਰੀ ਦਾ ਸੂਚਕਾਂਕ ਪਤਾ ਕਰ ਸਕਦੇ ਹੋ।

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. ਪਹਿਲਾਂ, ਇੰਪੋਰਟ ਕਰੋ [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime ਦੀ ਵਰਤੋਂ ਤੁਹਾਡੇ Onnx ਮਾਡਲਾਂ ਨੂੰ ਕਈ ਤਰ੍ਹਾਂ ਦੇ ਹਾਰਡਵੇਅਰ ਪਲੇਟਫਾਰਮਾਂ 'ਤੇ ਚਲਾਉਣ ਲਈ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਇਸ ਵਿੱਚ ਅਨੁਕੂਲਤਾਵਾਂ ਅਤੇ ਵਰਤੋਂ ਲਈ ਇੱਕ API ਵੀ ਸ਼ਾਮਲ ਹੈ।

1. Runtime ਤਿਆਰ ਹੋਣ ਤੋਂ ਬਾਅਦ, ਤੁਸੀਂ ਇਸਨੂੰ ਕਾਲ ਕਰ ਸਕਦੇ ਹੋ:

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

ਇਸ ਕੋਡ ਵਿੱਚ ਕਈ ਕੰਮ ਹੋ ਰਹੇ ਹਨ:

1. ਤੁਸੀਂ 380 ਸੰਭਾਵਿਤ ਮੁੱਲਾਂ ਦੀ ਇੱਕ ਐਰੇ ਬਣਾਈ (1 ਜਾਂ 0) ਜੋ ਸਮੱਗਰੀ ਦੇ ਚੋਣ-ਖਾਨੇ ਦੇ ਚੁਣੇ ਹੋਣ ਜਾਂ ਨਾ ਹੋਣ ਦੇ ਆਧਾਰ 'ਤੇ, ਅਨੁਮਾਨ ਲਗਾਉਣ ਲਈ ਮਾਡਲ ਨੂੰ ਸੈੱਟ ਕਰਕੇ ਭੇਜੇ ਜਾਣਗੇ।
2. ਤੁਸੀਂ ਚੋਣ-ਖਾਨਿਆਂ ਦੀ ਇੱਕ ਐਰੇ ਬਣਾਈ ਅਤੇ ਇਹ ਪਤਾ ਕਰਨ ਦਾ ਤਰੀਕਾ ਬਣਾਇਆ ਕਿ ਉਹ ਚੁਣੇ ਗਏ ਹਨ ਜਾਂ ਨਹੀਂ; ਇਹ ਇੱਕ `init` ਫੰਕਸ਼ਨ ਵਿੱਚ ਹੈ ਜੋ ਐਪਲੀਕੇਸ਼ਨ ਸ਼ੁਰੂ ਹੋਣ ਵੇਲੇ ਕਾਲ ਹੁੰਦਾ ਹੈ। ਜਦੋਂ ਕੋਈ ਚੋਣ-ਖਾਨਾ ਚੁਣਿਆ ਜਾਂਦਾ ਹੈ, ਤਾਂ `ingredients` ਐਰੇ ਨੂੰ ਚੁਣੀ ਹੋਈ ਸਮੱਗਰੀ ਦਰਸਾਉਣ ਲਈ ਬਦਲਿਆ ਜਾਂਦਾ ਹੈ।
3. ਤੁਸੀਂ ਇੱਕ `testCheckboxes` ਫੰਕਸ਼ਨ ਬਣਾਇਆ ਜੋ ਜਾਂਚਦਾ ਹੈ ਕਿ ਕੋਈ ਚੋਣ-ਖਾਨਾ ਚੁਣਿਆ ਗਿਆ ਹੈ ਜਾਂ ਨਹੀਂ।
4. ਤੁਸੀਂ `startInference` ਫੰਕਸ਼ਨ ਦੀ ਵਰਤੋਂ ਬਟਨ ਦਬਾਉਣ 'ਤੇ ਕਰਦੇ ਹੋ ਅਤੇ, ਜੇ ਕੋਈ ਚੋਣ-ਖਾਨਾ ਚੁਣਿਆ ਗਿਆ ਹੋਵੇ, ਤਾਂ ਅਨੁਮਾਨ ਲਗਾਉਣਾ ਸ਼ੁਰੂ ਕਰਦੇ ਹੋ।
5. ਅਨੁਮਾਨ ਲਗਾਉਣ ਦੀ ਪ੍ਰਕਿਰਿਆ ਵਿੱਚ ਇਹ ਸ਼ਾਮਲ ਹੈ:
   1. ਮਾਡਲ ਨੂੰ ਅਸਿੰਕ੍ਰੋਨਸ ਤਰੀਕੇ ਨਾਲ ਲੋਡ ਕਰਨ ਦੀ ਤਿਆਰੀ
   2. ਮਾਡਲ ਨੂੰ ਭੇਜਣ ਲਈ Tensor ਬਣਤਰ ਤਿਆਰ ਕਰਨਾ
   3. 'feeds' ਬਣਾਉਣਾ, ਜੋ ਉਸ `float_input` ਇਨਪੁੱਟ ਨੂੰ ਦਰਸਾਉਂਦੇ ਹਨ ਜੋ ਤੁਸੀਂ ਆਪਣੇ ਮਾਡਲ ਨੂੰ ਟ੍ਰੇਨ ਕਰਦੇ ਸਮੇਂ ਬਣਾਇਆ ਸੀ (ਤੁਸੀਂ ਇਸ ਨਾਮ ਦੀ ਪੁਸ਼ਟੀ ਕਰਨ ਲਈ Netron ਵਰਤ ਸਕਦੇ ਹੋ)
   4. 'feeds' ਨੂੰ ਮਾਡਲ ਕੋਲ ਭੇਜਣਾ ਅਤੇ ਜਵਾਬ ਦੀ ਉਡੀਕ ਕਰਨਾ

## ਆਪਣੀ ਐਪਲੀਕੇਸ਼ਨ ਦੀ ਜਾਂਚ ਕਰੋ

Visual Studio Code ਵਿੱਚ ਉਸ ਫੋਲਡਰ ਅੰਦਰ ਟਰਮੀਨਲ ਸੈਸ਼ਨ ਖੋਲ੍ਹੋ ਜਿੱਥੇ ਤੁਹਾਡੀ index.html ਫ਼ਾਈਲ ਮੌਜੂਦ ਹੈ। ਯਕੀਨੀ ਬਣਾਓ ਕਿ [http-server](https://www.npmjs.com/package/http-server) ਵਿਸ਼ਵ ਪੱਧਰ 'ਤੇ ਇੰਸਟਾਲ ਹੈ, ਅਤੇ ਪ੍ਰਾਂਪਟ 'ਤੇ `http-server` ਟਾਈਪ ਕਰੋ। localhost ਖੁੱਲ੍ਹ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ ਅਤੇ ਤੁਸੀਂ ਆਪਣੀ ਵੈੱਬ ਐਪ ਵੇਖ ਸਕਦੇ ਹੋ। ਵੱਖ-ਵੱਖ ਸਮੱਗਰੀਆਂ ਦੇ ਆਧਾਰ 'ਤੇ ਸੁਝਾਇਆ ਗਿਆ ਪਕਵਾਨ ਵੇਖੋ:

![ਸਮੱਗਰੀਆਂ ਵਾਲੀ ਵੈੱਬ ਐਪ](../../../../translated_images/pa/web-app.4c76450cabe20036.webp)

ਵਧਾਈਆਂ, ਤੁਸੀਂ ਕੁਝ ਖੇਤਰਾਂ ਵਾਲੀ ਇੱਕ 'ਸਿਫ਼ਾਰਸ਼' ਵੈੱਬ ਐਪ ਬਣਾ ਲਈ ਹੈ। ਇਸ ਸਿਸਟਮ ਨੂੰ ਹੋਰ ਵਿਕਸਿਤ ਕਰਨ ਲਈ ਕੁਝ ਸਮਾਂ ਕੱਢੋ!
## 🚀ਚੁਣੌਤੀ

ਤੁਹਾਡੀ ਵੈੱਬ ਐਪ ਬਹੁਤ ਸਧਾਰਨ ਹੈ, ਇਸ ਲਈ [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) ਡੇਟਾ ਵਿੱਚ ਦਿੱਤੀਆਂ ਸਮੱਗਰੀਆਂ ਅਤੇ ਉਹਨਾਂ ਦੇ ਸੂਚਕਾਂਕ ਵਰਤ ਕੇ ਇਸਨੂੰ ਹੋਰ ਵਿਕਸਿਤ ਕਰੋ। ਕਿਸੇ ਖਾਸ ਕੌਮੀ ਪਕਵਾਨ ਨੂੰ ਬਣਾਉਣ ਲਈ ਸੁਆਦਾਂ ਦੇ ਕਿਹੜੇ ਜੋੜ ਕੰਮ ਕਰਦੇ ਹਨ?

## [ਪਾਠ ਤੋਂ ਬਾਅਦ ਦੀ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## ਦੁਹਰਾਈ ਅਤੇ ਸਵੈ-ਅਧਿਐਨ

ਇਸ ਪਾਠ ਵਿੱਚ ਖਾਣੇ ਦੀਆਂ ਸਮੱਗਰੀਆਂ ਲਈ ਸਿਫ਼ਾਰਸ਼ ਪ੍ਰਣਾਲੀ ਬਣਾਉਣ ਦੀ ਵਰਤੋਂ ਬਾਰੇ ਸਿਰਫ਼ ਥੋੜ੍ਹੀ ਜਿਹੀ ਜਾਣਕਾਰੀ ਦਿੱਤੀ ਗਈ ਹੈ, ਪਰ ML ਐਪਲੀਕੇਸ਼ਨਾਂ ਦਾ ਇਹ ਖੇਤਰ ਉਦਾਹਰਨਾਂ ਨਾਲ ਭਰਪੂਰ ਹੈ। ਇਹ ਜਾਣਨ ਲਈ ਹੋਰ ਪੜ੍ਹੋ ਕਿ ਇਹ ਪ੍ਰਣਾਲੀਆਂ ਕਿਵੇਂ ਬਣਾਈਆਂ ਜਾਂਦੀਆਂ ਹਨ:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## ਅਸਾਈਨਮੈਂਟ 

[ਨਵੀਂ ਸਿਫ਼ਾਰਸ਼ ਪ੍ਰਣਾਲੀ ਬਣਾਓ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->