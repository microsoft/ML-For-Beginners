# ML ਮਾਡਲ ਵਰਤਣ ਲਈ ਵੈੱਬ ਐਪ ਬਣਾਓ

ਇਸ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਇੱਕ ਅਜਿਹੇ ਡੇਟਾ ਸੈੱਟ ਉੱਤੇ ML ਮਾਡਲ ਨੂੰ ਟ੍ਰੇਨ ਕਰੋਗੇ ਜੋ ਇਸ ਦੁਨੀਆ ਤੋਂ ਬਾਹਰ ਦਾ ਹੈ: _ਪਿਛਲੀ ਸਦੀ ਦੌਰਾਨ UFO ਦੇਖੇ ਜਾਣ ਦੀਆਂ ਘਟਨਾਵਾਂ_, ਜੋ NUFORC ਦੇ ਡੇਟਾਬੇਸ ਤੋਂ ਲਿਆ ਗਿਆ ਹੈ।

ਤੁਸੀਂ ਸਿੱਖੋਗੇ:

- ਟ੍ਰੇਨ ਕੀਤੇ ਮਾਡਲ ਨੂੰ 'pickle' ਕਿਵੇਂ ਕਰਨਾ ਹੈ
- Flask ਐਪ ਵਿੱਚ ਉਸ ਮਾਡਲ ਨੂੰ ਕਿਵੇਂ ਵਰਤਣਾ ਹੈ

ਅਸੀਂ ਡੇਟਾ ਸਾਫ਼ ਕਰਨ ਅਤੇ ਆਪਣਾ ਮਾਡਲ ਟ੍ਰੇਨ ਕਰਨ ਲਈ ਨੋਟਬੁੱਕਾਂ ਦੀ ਵਰਤੋਂ ਜਾਰੀ ਰੱਖਾਂਗੇ, ਪਰ ਤੁਸੀਂ ਇਸ ਪ੍ਰਕਿਰਿਆ ਨੂੰ ਇੱਕ ਕਦਮ ਅੱਗੇ ਲੈ ਜਾ ਕੇ ਮਾਡਲ ਨੂੰ 'ਅਸਲ ਦੁਨੀਆ ਵਿੱਚ' ਵਰਤਣ ਦੀ ਪੜਚੋਲ ਕਰ ਸਕਦੇ ਹੋ—ਭਾਵ, ਇੱਕ ਵੈੱਬ ਐਪ ਵਿੱਚ।

ਇਹ ਕਰਨ ਲਈ, ਤੁਹਾਨੂੰ Flask ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਇੱਕ ਵੈੱਬ ਐਪ ਬਣਾਉਣੀ ਪਵੇਗੀ।

## [ਪਾਠ-ਪੂਰਵ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## ਐਪ ਬਣਾਉਣਾ

ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਮਾਡਲਾਂ ਦੀ ਵਰਤੋਂ ਕਰਨ ਵਾਲੀਆਂ ਵੈੱਬ ਐਪਾਂ ਬਣਾਉਣ ਦੇ ਕਈ ਤਰੀਕੇ ਹਨ। ਤੁਹਾਡੀ ਵੈੱਬ ਆਰਕੀਟੈਕਚਰ ਮਾਡਲ ਨੂੰ ਟ੍ਰੇਨ ਕਰਨ ਦੇ ਤਰੀਕੇ ਉੱਤੇ ਅਸਰ ਪਾ ਸਕਦੀ ਹੈ। ਕਲਪਨਾ ਕਰੋ ਕਿ ਤੁਸੀਂ ਕਿਸੇ ਅਜਿਹੇ ਕਾਰੋਬਾਰ ਵਿੱਚ ਕੰਮ ਕਰ ਰਹੇ ਹੋ ਜਿੱਥੇ ਡੇਟਾ ਸਾਇੰਸ ਟੀਮ ਨੇ ਇੱਕ ਮਾਡਲ ਟ੍ਰੇਨ ਕੀਤਾ ਹੈ ਜਿਸਨੂੰ ਉਹ ਚਾਹੁੰਦੇ ਹਨ ਕਿ ਤੁਸੀਂ ਇੱਕ ਐਪ ਵਿੱਚ ਵਰਤੋ।

### ਵਿਚਾਰਨਯੋਗ ਗੱਲਾਂ

ਤੁਹਾਨੂੰ ਕਈ ਸਵਾਲ ਪੁੱਛਣੇ ਪੈਣਗੇ:

- **ਕੀ ਇਹ ਵੈੱਬ ਐਪ ਹੈ ਜਾਂ ਮੋਬਾਈਲ ਐਪ?** ਜੇ ਤੁਸੀਂ ਮੋਬਾਈਲ ਐਪ ਬਣਾ ਰਹੇ ਹੋ ਜਾਂ IoT ਸੰਦਰਭ ਵਿੱਚ ਮਾਡਲ ਵਰਤਣਾ ਹੈ, ਤਾਂ ਤੁਸੀਂ [TensorFlow Lite](https://www.tensorflow.org/lite/) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਮਾਡਲ ਨੂੰ Android ਜਾਂ iOS ਐਪ ਵਿੱਚ ਵਰਤ ਸਕਦੇ ਹੋ।
- **ਮਾਡਲ ਕਿੱਥੇ ਮੌਜੂਦ ਹੋਵੇਗਾ?** ਕਲਾਊਡ ਵਿੱਚ ਜਾਂ ਸਥਾਨਕ ਤੌਰ 'ਤੇ?
- **ਆਫ਼ਲਾਈਨ ਸਹਾਇਤਾ.** ਕੀ ਐਪ ਨੂੰ ਆਫ਼ਲਾਈਨ ਕੰਮ ਕਰਨਾ ਲਾਜ਼ਮੀ ਹੈ?
- **ਮਾਡਲ ਨੂੰ ਟ੍ਰੇਨ ਕਰਨ ਲਈ ਕਿਹੜੀ ਤਕਨਾਲੋਜੀ ਵਰਤੀ ਗਈ ਸੀ?** ਚੁਣੀ ਗਈ ਤਕਨਾਲੋਜੀ ਤੁਹਾਡੇ ਵੱਲੋਂ ਵਰਤੇ ਜਾਣ ਵਾਲੇ ਟੂਲਾਂ ਨੂੰ ਪ੍ਰਭਾਵਿਤ ਕਰ ਸਕਦੀ ਹੈ।
    - **TensorFlow ਦੀ ਵਰਤੋਂ.** ਉਦਾਹਰਨ ਲਈ, ਜੇ ਤੁਸੀਂ TensorFlow ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਮਾਡਲ ਟ੍ਰੇਨ ਕਰ ਰਹੇ ਹੋ, ਤਾਂ ਉਸਦਾ ਈਕੋਸਿਸਟਮ TensorFlow ਮਾਡਲ ਨੂੰ ਵੈੱਬ ਐਪ ਵਿੱਚ ਵਰਤਣ ਲਈ ਬਦਲਣ ਦੀ ਸਹੂਲਤ ਦਿੰਦਾ ਹੈ, ਜਿਸ ਲਈ [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch ਦੀ ਵਰਤੋਂ.** ਜੇ ਤੁਸੀਂ ਕਿਸੇ ਅਜਿਹੀ ਲਾਇਬ੍ਰੇਰੀ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਮਾਡਲ ਬਣਾ ਰਹੇ ਹੋ, ਜਿਵੇਂ ਕਿ [PyTorch](https://pytorch.org/), ਤਾਂ ਤੁਹਾਡੇ ਕੋਲ ਇਸਨੂੰ [ONNX](https://onnx.ai/) (Open Neural Network Exchange) ਫਾਰਮੈਟ ਵਿੱਚ ਨਿਰਯਾਤ ਕਰਨ ਦਾ ਵਿਕਲਪ ਹੈ, ਤਾਂ ਜੋ ਇਸਨੂੰ JavaScript ਵੈੱਬ ਐਪਾਂ ਵਿੱਚ ਵਰਤਿਆ ਜਾ ਸਕੇ ਜੋ [Onnx Runtime](https://www.onnxruntime.ai/)ਦੀ ਵਰਤੋਂ ਕਰ ਸਕਦੀਆਂ ਹਨ। Scikit-learn ਨਾਲ ਟ੍ਰੇਨ ਕੀਤੇ ਮਾਡਲ ਲਈ ਇਸ ਵਿਕਲਪ ਦੀ ਪੜਚੋਲ ਭਵਿੱਖ ਦੇ ਪਾਠ ਵਿੱਚ ਕੀਤੀ ਜਾਵੇਗੀ।
    - **Lobe.ai ਜਾਂ Azure Custom Vision ਦੀ ਵਰਤੋਂ.** ਜੇ ਤੁਸੀਂ ਕਿਸੇ ML SaaS (ਸੇਵਾ ਵਜੋਂ ਸਾਫਟਵੇਅਰ) ਸਿਸਟਮ ਦੀ ਵਰਤੋਂ ਕਰ ਰਹੇ ਹੋ, ਜਿਵੇਂ ਕਿ [Lobe.ai](https://lobe.ai/) ਜਾਂ [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) ਨਾਲ ਮਾਡਲ ਟ੍ਰੇਨ ਕਰਨ ਲਈ, ਤਾਂ ਇਸ ਕਿਸਮ ਦਾ ਸਾਫਟਵੇਅਰ ਕਈ ਪਲੇਟਫਾਰਮਾਂ ਲਈ ਮਾਡਲ ਨਿਰਯਾਤ ਕਰਨ ਦੇ ਤਰੀਕੇ ਦਿੰਦਾ ਹੈ। ਇਸ ਵਿੱਚ ਇੱਕ ਖ਼ਾਸ API ਬਣਾਉਣਾ ਵੀ ਸ਼ਾਮਲ ਹੈ, ਜਿਸਨੂੰ ਤੁਹਾਡੀ ਔਨਲਾਈਨ ਐਪ ਕਲਾਊਡ ਵਿੱਚ ਪੁੱਛਗਿੱਛ ਲਈ ਵਰਤ ਸਕਦੀ ਹੈ।

ਤੁਸੀਂ ਇੱਕ ਪੂਰੀ Flask ਵੈੱਬ ਐਪ ਵੀ ਬਣਾ ਸਕਦੇ ਹੋ, ਜੋ ਵੈੱਬ ਬ੍ਰਾਊਜ਼ਰ ਵਿੱਚ ਹੀ ਮਾਡਲ ਨੂੰ ਟ੍ਰੇਨ ਕਰ ਸਕੇ। ਇਹ JavaScript ਸੰਦਰਭ ਵਿੱਚ TensorFlow.js ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਵੀ ਕੀਤਾ ਜਾ ਸਕਦਾ ਹੈ।

ਸਾਡੇ ਮਕਸਦ ਲਈ, ਕਿਉਂਕਿ ਅਸੀਂ Python-ਅਧਾਰਿਤ ਨੋਟਬੁੱਕਾਂ ਨਾਲ ਕੰਮ ਕਰ ਰਹੇ ਹਾਂ, ਆਓ ਉਹ ਕਦਮ ਵੇਖੀਏ ਜੋ ਟ੍ਰੇਨ ਕੀਤੇ ਮਾਡਲ ਨੂੰ ਅਜਿਹੇ ਨੋਟਬੁੱਕ ਤੋਂ Python ਨਾਲ ਬਣਾਈ ਵੈੱਬ ਐਪ ਵੱਲੋਂ ਪੜ੍ਹੇ ਜਾ ਸਕਣ ਵਾਲੇ ਫਾਰਮੈਟ ਵਿੱਚ ਨਿਰਯਾਤ ਕਰਨ ਲਈ ਲੋੜੀਂਦੇ ਹਨ।

## ਟੂਲ

ਇਸ ਕੰਮ ਲਈ ਤੁਹਾਨੂੰ ਦੋ ਟੂਲਾਂ ਦੀ ਲੋੜ ਹੈ: Flask ਅਤੇ Pickle। ਦੋਵੇਂ Python ਉੱਤੇ ਚੱਲਦੇ ਹਨ।

✅ ਕੀ ਹੈ [Flask](https://palletsprojects.com/p/flask/)? ਇਸਦੇ ਬਣਾਉਣ ਵਾਲਿਆਂ ਵੱਲੋਂ 'ਮਾਈਕ੍ਰੋ-ਫ੍ਰੇਮਵਰਕ' ਵਜੋਂ ਪਰਿਭਾਸ਼ਿਤ Flask, Python ਅਤੇ ਟੈਂਪਲੇਟਿੰਗ ਇੰਜਣ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਵੈੱਬ ਪੰਨੇ ਬਣਾਉਣ ਲਈ ਵੈੱਬ ਫ੍ਰੇਮਵਰਕਾਂ ਦੀਆਂ ਬੁਨਿਆਦੀ ਸਹੂਲਤਾਂ ਦਿੰਦਾ ਹੈ। ਵੇਖੋ [ਇਹ Learn ਮੋਡੀਊਲ](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) ਤਾਂ ਜੋ Flask ਨਾਲ ਬਣਾਉਣ ਦੀ ਅਭਿਆਸ ਕਰ ਸਕੋ।

✅ ਕੀ ਹੈ [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 ਇੱਕ Python ਮੋਡੀਊਲ ਹੈ ਜੋ Python ਆਬਜੈਕਟ ਦੀ ਬਣਤਰ ਨੂੰ ਸੀਰੀਅਲਾਈਜ਼ ਅਤੇ ਡੀਸੀਰੀਅਲਾਈਜ਼ ਕਰਦਾ ਹੈ। ਜਦੋਂ ਤੁਸੀਂ ਕਿਸੇ ਮਾਡਲ ਨੂੰ 'pickle' ਕਰਦੇ ਹੋ, ਤਾਂ ਤੁਸੀਂ ਵੈੱਬ ਉੱਤੇ ਵਰਤਣ ਲਈ ਇਸਦੀ ਬਣਤਰ ਨੂੰ ਸੀਰੀਅਲਾਈਜ਼ ਜਾਂ ਸਮਤਲ ਕਰਦੇ ਹੋ। ਸਾਵਧਾਨ ਰਹੋ: pickle ਆਪਣੇ ਆਪ ਵਿੱਚ ਸੁਰੱਖਿਅਤ ਨਹੀਂ ਹੈ, ਇਸ ਲਈ ਜੇ ਕਿਸੇ ਫ਼ਾਈਲ ਨੂੰ 'un-pickle' ਕਰਨ ਲਈ ਕਿਹਾ ਜਾਵੇ ਤਾਂ ਧਿਆਨ ਰੱਖੋ। Pickle ਕੀਤੀ ਫ਼ਾਈਲ ਦਾ ਪਿਛੇਤਰ `.pkl`.

## ਅਭਿਆਸ - ਆਪਣਾ ਡੇਟਾ ਸਾਫ਼ ਕਰੋ

ਇਸ ਪਾਠ ਵਿੱਚ ਤੁਸੀਂ 80,000 UFO ਦੇਖੇ ਜਾਣ ਦੀਆਂ ਘਟਨਾਵਾਂ ਦਾ ਡੇਟਾ ਵਰਤੋਗੇ, ਜੋ ਇਕੱਠਾ ਕੀਤਾ ਗਿਆ ਹੈ [NUFORC](https://nuforc.org) (ਨੈਸ਼ਨਲ UFO ਰਿਪੋਰਟਿੰਗ ਸੈਂਟਰ)ਤੋਂ। ਇਸ ਡੇਟਾ ਵਿੱਚ UFO ਦੇਖਣ ਦੀਆਂ ਕੁਝ ਦਿਲਚਸਪ ਵਰਣਨਾਵਾਂ ਹਨ, ਉਦਾਹਰਨ ਲਈ:

- **ਲੰਮਾ ਵਰਣਨ ਉਦਾਹਰਨ.** "ਰਾਤ ਨੂੰ ਘਾਹ ਵਾਲੇ ਮੈਦਾਨ ਉੱਤੇ ਪੈਣ ਵਾਲੀ ਰੌਸ਼ਨੀ ਦੀ ਕਿਰਨ ਵਿੱਚੋਂ ਇੱਕ ਆਦਮੀ ਨਿਕਲਦਾ ਹੈ ਅਤੇ ਟੈਕਸਸ ਇੰਸਟਰੂਮੈਂਟਸ ਦੀ ਪਾਰਕਿੰਗ ਵੱਲ ਦੌੜਦਾ ਹੈ।"
- **ਛੋਟਾ ਵਰਣਨ ਉਦਾਹਰਨ.** "ਰੌਸ਼ਨੀਆਂ ਨੇ ਸਾਡਾ ਪਿੱਛਾ ਕੀਤਾ।"

ਇਹ [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) ਸਪ੍ਰੈਡਸ਼ੀਟ ਵਿੱਚ ਇਹਨਾਂ ਬਾਰੇ ਕਾਲਮ ਸ਼ਾਮਲ ਹਨ: `city`, `state` ਅਤੇ `country` ਘਟਨਾ ਕਿੱਥੇ ਵਾਪਰੀ, ਵਸਤੂ ਦੀ `shape` ਅਤੇ ਇਸਦੀ `latitude` ਅਤੇ `longitude`.

ਖਾਲੀ [ਨੋਟਬੁੱਕ](notebook.ipynb) ਵਿੱਚ, ਜੋ ਇਸ ਪਾਠ ਵਿੱਚ ਸ਼ਾਮਲ ਹੈ:

1. ਇੰਪੋਰਟ ਕਰੋ `pandas`, `matplotlib`ਅਤੇ `numpy` ਜਿਵੇਂ ਤੁਸੀਂ ਪਿਛਲੇ ਪਾਠਾਂ ਵਿੱਚ ਕੀਤਾ ਸੀ, ਅਤੇ ufos ਸਪ੍ਰੈਡਸ਼ੀਟ ਇੰਪੋਰਟ ਕਰੋ। ਤੁਸੀਂ ਨਮੂਨਾ ਡੇਟਾ ਸੈੱਟ ਵੇਖ ਸਕਦੇ ਹੋ:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos ਡੇਟਾ ਨੂੰ ਨਵੇਂ ਸਿਰਲੇਖਾਂ ਵਾਲੇ ਇੱਕ ਛੋਟੇ ਡੇਟਾਫ੍ਰੇਮ ਵਿੱਚ ਬਦਲੋ। ਇਸ ਵਿੱਚ `Country` ਫੀਲਡ ਦੇ ਵਿਲੱਖਣ ਮੁੱਲ ਜਾਂਚੋ।

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. ਹੁਣ, ਤੁਸੀਂ null ਮੁੱਲਾਂ ਵਾਲੀਆਂ ਕਤਾਰਾਂ ਹਟਾ ਕੇ ਅਤੇ ਸਿਰਫ਼ 1-60 ਸਕਿੰਟਾਂ ਦੇ ਵਿਚਕਾਰ ਦੀਆਂ ਘਟਨਾਵਾਂ ਇੰਪੋਰਟ ਕਰਕੇ, ਪ੍ਰਕਿਰਿਆ ਕਰਨ ਲਈ ਲੋੜੀਂਦੇ ਡੇਟਾ ਦੀ ਮਾਤਰਾ ਘਟਾ ਸਕਦੇ ਹੋ:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn ਦੀ `LabelEncoder` ਲਾਇਬ੍ਰੇਰੀ ਇੰਪੋਰਟ ਕਰੋ, ਤਾਂ ਜੋ ਦੇਸ਼ਾਂ ਦੇ ਟੈਕਸਟ ਮੁੱਲਾਂ ਨੂੰ ਅੰਕ ਵਿੱਚ ਬਦਲਿਆ ਜਾ ਸਕੇ:

    ✅ LabelEncoder ਡੇਟਾ ਨੂੰ ਵਰਣਮਾਲਾ ਦੇ ਕ੍ਰਮ ਵਿੱਚ ਕੋਡ ਕਰਦਾ ਹੈ

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    ਤੁਹਾਡਾ ਡੇਟਾ ਇਸ ਤਰ੍ਹਾਂ ਦਿਸਣਾ ਚਾਹੀਦਾ ਹੈ:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## ਅਭਿਆਸ - ਆਪਣਾ ਮਾਡਲ ਬਣਾਓ

ਹੁਣ ਤੁਸੀਂ ਡੇਟਾ ਨੂੰ ਟ੍ਰੇਨਿੰਗ ਅਤੇ ਟੈਸਟਿੰਗ ਸਮੂਹਾਂ ਵਿੱਚ ਵੰਡ ਕੇ ਮਾਡਲ ਟ੍ਰੇਨ ਕਰਨ ਦੀ ਤਿਆਰੀ ਕਰ ਸਕਦੇ ਹੋ।

1. ਉਹ ਤਿੰਨ ਵਿਸ਼ੇਸ਼ਤਾਵਾਂ ਚੁਣੋ ਜਿਨ੍ਹਾਂ ਉੱਤੇ ਤੁਸੀਂ ਟ੍ਰੇਨ ਕਰਨਾ ਚਾਹੁੰਦੇ ਹੋ—ਇਹ ਤੁਹਾਡਾ X ਵੈਕਟਰ ਹੋਵੇਗਾ, ਅਤੇ y ਵੈਕਟਰ `Country`ਹੋਵੇਗਾ। ਤੁਸੀਂ ਇਨਪੁੱਟ ਦੇਣਾ ਚਾਹੁੰਦੇ ਹੋ `Seconds`, `Latitude` ਅਤੇ `Longitude` ਅਤੇ ਨਤੀਜੇ ਵਜੋਂ ਦੇਸ਼ ਦੀ ID ਪ੍ਰਾਪਤ ਕਰਨਾ ਚਾਹੁੰਦੇ ਹੋ।

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. ਲੌਜਿਸਟਿਕ ਰਿਗ੍ਰੈਸ਼ਨ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਆਪਣੇ ਮਾਡਲ ਨੂੰ ਟ੍ਰੇਨ ਕਰੋ:

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

ਸ਼ੁੱਧਤਾ ਮਾੜੀ ਨਹੀਂ ਹੈ **(ਲਗਭਗ 95%)**, ਜੋ ਹੈਰਾਨੀਜਨਕ ਨਹੀਂ, ਕਿਉਂਕਿ `Country` ਅਤੇ `Latitude/Longitude` ਆਪਸ ਵਿੱਚ ਸੰਬੰਧਿਤ ਹਨ।

ਤੁਹਾਡਾ ਬਣਾਇਆ ਮਾਡਲ ਕੋਈ ਬਹੁਤ ਕ੍ਰਾਂਤੀਕਾਰੀ ਨਹੀਂ ਹੈ, ਕਿਉਂਕਿ ਤੁਹਾਨੂੰ `Country` ਇਸਦੇ `Latitude` ਅਤੇ `Longitude`ਤੋਂ ਅੰਦਾਜ਼ਾ ਲਗਾ ਲੈਣਾ ਚਾਹੀਦਾ ਹੈ। ਫਿਰ ਵੀ, ਆਪਣੇ ਵੱਲੋਂ ਸਾਫ਼ ਕੀਤੇ ਅਤੇ ਨਿਰਯਾਤ ਕੀਤੇ ਕੱਚੇ ਡੇਟਾ ਤੋਂ ਮਾਡਲ ਟ੍ਰੇਨ ਕਰਨ ਅਤੇ ਫਿਰ ਉਸਨੂੰ ਵੈੱਬ ਐਪ ਵਿੱਚ ਵਰਤਣ ਦੀ ਇਹ ਚੰਗੀ ਕਸਰਤ ਹੈ।

## ਅਭਿਆਸ - ਆਪਣੇ ਮਾਡਲ ਨੂੰ 'pickle' ਕਰੋ

ਹੁਣ ਸਮਾਂ ਹੈ ਕਿ ਤੁਸੀਂ ਆਪਣੇ ਮਾਡਲ ਨੂੰ _pickle_ ਕਰੋ! ਤੁਸੀਂ ਇਹ ਕੋਡ ਦੀਆਂ ਕੁਝ ਲਾਈਨਾਂ ਨਾਲ ਕਰ ਸਕਦੇ ਹੋ। ਇੱਕ ਵਾਰ ਜਦੋਂ ਇਹ _pickle ਹੋ ਜਾਵੇ, ਤਾਂ_, ਆਪਣੇ pickle ਕੀਤੇ ਮਾਡਲ ਨੂੰ ਲੋਡ ਕਰੋ ਅਤੇ ਸਕਿੰਟਾਂ, ਅਕਸ਼ਾਂਸ਼ ਅਤੇ ਦੇਸ਼ਾਂਤਰ ਦੇ ਮੁੱਲਾਂ ਵਾਲੀ ਨਮੂਨਾ ਡੇਟਾ ਐਰੇ ਨਾਲ ਇਸਦੀ ਜਾਂਚ ਕਰੋ,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

ਮਾਡਲ ਨਤੀਜੇ ਵਜੋਂ ਦਿੰਦਾ ਹੈ **'3'**, ਜੋ UK ਦਾ ਦੇਸ਼ ਕੋਡ ਹੈ। ਵਾਹ! 👽! 👽

ਸਿਰਫ਼ ਉਹੀ pickle ਫ਼ਾਈਲ ਲੋਡ ਕਰੋ ਜੋ ਤੁਸੀਂ ਖ਼ੁਦ ਬਣਾਈ ਹੋਵੇ ਜਾਂ ਕਿਸੇ ਭਰੋਸੇਯੋਗ ਸਰੋਤ ਤੋਂ ਪ੍ਰਾਪਤ ਕੀਤੀ ਹੋਵੇ: pickle ਲੋਡ ਕਰਨ ਨਾਲ Python ਕੋਡ ਚੱਲ ਸਕਦਾ ਹੈ। ਮਾਡਲ ਨੂੰ ਉਸੇ Python ਵਾਤਾਵਰਣ ਵਿੱਚ ਟ੍ਰੇਨ ਅਤੇ ਸੇਵ ਕਰੋ ਜਿਸ ਵਿੱਚ ਤੁਸੀਂ Flask ਵਰਤਦੇ ਹੋ, ਤਾਂ ਜੋ ਲਾਇਬ੍ਰੇਰੀ ਦੇ ਵਰਜਨ ਮੇਲ ਖਾਣ।

> **ਇਸਨੂੰ ਸਥਾਨਕ ਸਿੱਖਣ ਵਾਲੇ ਡੈਮੋ ਤੱਕ ਹੀ ਰੱਖੋ.** ਐਪ `debug=False`ਸੈੱਟ ਕਰਦੀ ਹੈ, ਪਰ Flask ਦਾ ਬਿਲਟ-ਇਨ ਡਿਵੈਲਪਮੈਂਟ ਸਰਵਰ ਹਾਲੇ ਵੀ ਸਥਾਨਕ ਅਭਿਆਸ ਲਈ ਹੈ, ਉਤਪਾਦਨ ਲਈ ਨਹੀਂ। ਇਸਨੂੰ ਜਨਤਕ ਸੇਵਾ ਵਜੋਂ ਉਪਲਬਧ ਨਾ ਕਰੋ; ਡਿਪਲੌਇਮੈਂਟ ਲਈ, ਇਹਨਾਂ ਹਦਾਇਤਾਂ ਦੀ ਪਾਲਣਾ ਕਰੋ: [Flask ਉਤਪਾਦਨ ਸੰਬੰਧੀ ਹਦਾਇਤਾਂ](https://flask.palletsprojects.com/en/stable/deploying/).

## ਅਭਿਆਸ - Flask ਐਪ ਬਣਾਓ

ਹੁਣ ਤੁਸੀਂ ਆਪਣੇ ਮਾਡਲ ਨੂੰ ਕਾਲ ਕਰਨ ਅਤੇ ਮਿਲਦੇ-ਜੁਲਦੇ ਨਤੀਜੇ ਵਾਪਸ ਕਰਨ ਲਈ Flask ਐਪ ਬਣਾ ਸਕਦੇ ਹੋ, ਪਰ ਹੋਰ ਸੁੰਦਰ ਦਿੱਖ ਨਾਲ।

1. ਇੱਕ ਫੋਲਡਰ ਬਣਾਕੇ ਸ਼ੁਰੂ ਕਰੋ ਜਿਸਦਾ ਨਾਮ **web-app** ਹੋਵੇ ਅਤੇ ਇਸਨੂੰ ਉਸ _notebook.ipynb_ ਫ਼ਾਈਲ ਦੇ ਨਾਲ ਰੱਖੋ, ਜਿੱਥੇ ਤੁਹਾਡੀ _ufo-model.pkl_ ਫ਼ਾਈਲ ਮੌਜੂਦ ਹੈ।

1. ਉਸ ਫੋਲਡਰ ਵਿੱਚ ਤਿੰਨ ਹੋਰ ਫੋਲਡਰ ਬਣਾਓ: **static**, ਇਸਦੇ ਅੰਦਰ ਇੱਕ **css** ਫੋਲਡਰ, ਅਤੇ **templates**. ਹੁਣ ਤੁਹਾਡੇ ਕੋਲ ਹੇਠ ਲਿਖੀਆਂ ਫ਼ਾਈਲਾਂ ਅਤੇ ਡਾਇਰੈਕਟਰੀਆਂ ਹੋਣੀਆਂ ਚਾਹੀਦੀਆਂ ਹਨ:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ ਤਿਆਰ ਐਪ ਦੀ ਝਲਕ ਦੇਖਣ ਲਈ ਹੱਲ ਵਾਲੇ ਫੋਲਡਰ ਨੂੰ ਵੇਖੋ

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. ਵਿੱਚ ਬਣਾਈ ਜਾਣ ਵਾਲੀ ਪਹਿਲੀ ਫ਼ਾਈਲ _web-app_ ਫੋਲਡਰ ਵਿੱਚ **requirements.txt** ਫ਼ਾਈਲ ਹੈ। ਜਿਵੇਂ _package.json_ ਇੱਕ JavaScript ਐਪ ਵਿੱਚ ਹੁੰਦੀ ਹੈ, ਇਹ ਫ਼ਾਈਲ ਐਪ ਲਈ ਲੋੜੀਂਦੀਆਂ ਨਿਰਭਰਤਾਵਾਂ ਦੀ ਸੂਚੀ ਦਿੰਦੀ ਹੈ। **requirements.txt** ਵਿੱਚ ਇਹ ਲਾਈਨਾਂ ਸ਼ਾਮਲ ਕਰੋ:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. ਹੁਣ, ਇਸ ਫ਼ਾਈਲ ਨੂੰ ਚਲਾਉਣ ਲਈ _web-app_:

    ```bash
    cd web-app
    ```

1. ਡਾਇਰੈਕਟਰੀ ਵਿੱਚ ਜਾਓ ਅਤੇ ਆਪਣੇ ਟਰਮੀਨਲ ਵਿੱਚ ਲਿਖੋ `pip install`, ਤਾਂ ਜੋ _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. ਵਿੱਚ ਸੂਚੀਬੱਧ ਲਾਇਬ੍ਰੇਰੀਆਂ ਇੰਸਟਾਲ ਹੋ ਜਾਣ।

    1. ਹੁਣ, ਐਪ ਪੂਰੀ ਕਰਨ ਲਈ ਤਿੰਨ ਹੋਰ ਫ਼ਾਈਲਾਂ ਬਣਾਉਣ ਵਾਸਤੇ ਤੁਸੀਂ ਤਿਆਰ ਹੋ: **ਬਣਾਓ** ਰੂਟ ਵਿੱਚ।
    2. ਬਣਾਓ **ਇਸਨੂੰ** ਡਾਇਰੈਕਟਰੀ ਵਿੱਚ _templates_ ।
    3. ਬਣਾਓ **ਇਸਨੂੰ** ਡਾਇਰੈਕਟਰੀ ਵਿੱਚ _static/css_ ।

1. ਹੁਣ _styles.css_ ਫ਼ਾਈਲ ਵਿੱਚ ਕੁਝ ਸਟਾਈਲ ਜੋੜੋ:

    ```css
    body {
    	width: 100%;
    	height: 100%;
    	font-family: 'Helvetica';
    	background: black;
    	color: #fff;
    	text-align: center;
    	letter-spacing: 1.4px;
    	font-size: 30px;
    }
    
    input {
    	min-width: 150px;
    }
    
    .grid {
    	width: 300px;
    	border: 1px solid #2d2d2d;
    	display: grid;
    	justify-content: center;
    	margin: 20px auto;
    }
    
    .box {
    	color: #fff;
    	background: #2d2d2d;
    	padding: 12px;
    	display: inline-block;
    }
    ```

1. ਅੱਗੇ _index.html_ ਫ਼ਾਈਲ ਤਿਆਰ ਕਰੋ:

    ```html
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>🛸 UFO Appearance Prediction! 👽</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='css/styles.css') }}">
      </head>
    
      <body>
        <div class="grid">
    
          <div class="box">
    
            <p>According to the number of seconds, latitude and longitude, which country is likely to have reported seeing a UFO?</p>
    
            <form action="{{ url_for('predict')}}" method="post">
              <input type="number" name="seconds" placeholder="Seconds" required="required" min="1" max="60" step="any" />
              <input type="number" name="latitude" placeholder="Latitude" required="required" min="-90" max="90" step="any" />
              <input type="number" name="longitude" placeholder="Longitude" required="required" min="-180" max="180" step="any" />
              <button type="submit" class="btn">Predict country where the UFO is seen</button>
            </form>
    
            <p>{{ prediction_text }}</p>
    
          </div>
    
        </div>
    
      </body>
    </html>
    ```

    ਇਸ ਫ਼ਾਈਲ ਵਿੱਚ ਟੈਂਪਲੇਟਿੰਗ ਵੇਖੋ। ਧਿਆਨ ਦਿਓ ਕਿ ਐਪ ਵੱਲੋਂ ਦਿੱਤੇ ਜਾਣ ਵਾਲੇ ਵੇਰੀਏਬਲਾਂ—ਜਿਵੇਂ ਭਵਿੱਖਬਾਣੀ ਦੇ ਟੈਕਸਟ—ਦੇ ਆਲੇ-ਦੁਆਲੇ 'mustache' ਸਿੰਟੈਕਸ ਹੈ: `{{}}`. ਇੱਕ ਫਾਰਮ ਵੀ ਹੈ ਜੋ ਭਵਿੱਖਬਾਣੀ ਨੂੰ `/predict` ਰੂਟ ਉੱਤੇ ਭੇਜਦਾ ਹੈ।

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. ਵਿੱਚ `app.py` ਇਹ ਸ਼ਾਮਲ ਕਰੋ:

    ```python
    import math
    import pickle
    from pathlib import Path
    
    import pandas as pd
    from flask import Flask, request, render_template

    app = Flask(__name__)
    
    model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run notebook.ipynb in the directory "
            "above web-app to train and save your own model before starting the app."
        )
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    
    
    @app.route("/")
    def home():
        return render_template("index.html")
    
    
    @app.route("/predict", methods=["POST"])
    def predict():
        fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
        error = (
            "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
            "latitude (-90 to 90), and longitude (-180 to 180)."
        )
        if set(request.form) != set(fields) or any(
            len(request.form.getlist(field)) != 1 for field in fields
        ):
            return render_template("index.html", prediction_text=error), 400

        features = []
        for field, (minimum, maximum) in fields.items():
            try:
                value = float(request.form[field])
            except ValueError:
                return render_template("index.html", prediction_text=error), 400
            if not math.isfinite(value) or not minimum <= value <= maximum:
                return render_template("index.html", prediction_text=error), 400
            features.append(value)

        final_features = pd.DataFrame(
            [features], columns=["Seconds", "Latitude", "Longitude"]
        )
        prediction = model.predict(final_features)
    
        output = prediction[0]
    
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
        return render_template(
            "index.html", prediction_text="Likely country: {}".format(countries[output])
        )
    
    
    if __name__ == "__main__":
        app.run(debug=False)
    ```

    > 💡 ਸੁਝਾਅ: ਇਸ ਉਦਾਹਰਨ ਲਈ ਡੀਬੱਗ ਮੋਡ ਬੰਦ ਰੱਖੋ। Flask ਦਾ ਬਿਲਟ-ਇਨ ਸਰਵਰ ਸਥਾਨਕ ਸਿੱਖਣ ਲਈ ਹੈ, ਉਤਪਾਦਨ ਹੋਸਟਿੰਗ ਲਈ ਨਹੀਂ।

ਜੇ ਤੁਸੀਂ ਚਲਾਉਂਦੇ ਹੋ `python app.py` ਜਾਂ `python3 app.py` - ਤੁਹਾਡਾ ਵੈੱਬ ਸਰਵਰ ਸਥਾਨਕ ਤੌਰ 'ਤੇ ਸ਼ੁਰੂ ਹੋ ਜਾਂਦਾ ਹੈ, ਅਤੇ ਤੁਸੀਂ ਇਹ ਜਾਣਨ ਲਈ ਇੱਕ ਛੋਟਾ ਫਾਰਮ ਭਰ ਸਕਦੇ ਹੋ ਕਿ UFO ਕਿੱਥੇ ਦੇਖੇ ਗਏ ਹਨ!

ਇਹ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ, `app.py`:

1. ਦੇ ਹਿੱਸਿਆਂ ਉੱਤੇ ਇੱਕ ਨਜ਼ਰ ਮਾਰੋ। ਸਭ ਤੋਂ ਪਹਿਲਾਂ, ਨਿਰਭਰਤਾਵਾਂ ਲੋਡ ਹੁੰਦੀਆਂ ਹਨ ਅਤੇ ਐਪ ਸ਼ੁਰੂ ਹੁੰਦੀ ਹੈ।
1. ਫਿਰ, ਮਾਡਲ ਇੰਪੋਰਟ ਕੀਤਾ ਜਾਂਦਾ ਹੈ।
1. ਫਿਰ, ਹੋਮ ਰੂਟ ਉੱਤੇ index.html ਰੈਂਡਰ ਕੀਤਾ ਜਾਂਦਾ ਹੈ।

ਦੇ `/predict` ਰੂਟ ਉੱਤੇ, ਫਾਰਮ ਸਬਮਿਟ ਹੋਣ 'ਤੇ ਕਈ ਕੰਮ ਹੁੰਦੇ ਹਨ:

1. ਐਪ ਜਾਂਚਦੀ ਹੈ ਕਿ ਫਾਰਮ ਵਿੱਚ ਹਰ ਨਾਮਿਤ ਫੀਲਡ ਲਈ ਬਿਲਕੁਲ ਇੱਕ ਮੁੱਲ ਹੈ। ਸਕਿੰਟ 1 ਅਤੇ 60 ਦੇ ਵਿਚਕਾਰ ਹੋਣੇ ਚਾਹੀਦੇ ਹਨ, ਜੋ ਟ੍ਰੇਨਿੰਗ ਡੇਟਾ ਨਾਲ ਮੇਲ ਖਾਂਦਾ ਹੈ; ਅਕਸ਼ਾਂਸ਼ -90 ਅਤੇ 90 ਡਿਗਰੀ ਦੇ ਵਿਚਕਾਰ ਅਤੇ ਦੇਸ਼ਾਂਤਰ -180 ਅਤੇ 180 ਡਿਗਰੀ ਦੇ ਵਿਚਕਾਰ ਹੋਣਾ ਚਾਹੀਦਾ ਹੈ। ਦਸ਼ਮਲਵ ਮੁੱਲ ਸਵੀਕਾਰ ਕੀਤੇ ਜਾਂਦੇ ਹਨ। ਗੁੰਮ, ਵਾਧੂ, ਦੁਹਰਾਏ ਹੋਏ, ਗੈਰ-ਅੰਕੀ, ਗੈਰ-ਸੀਮਿਤ ਜਾਂ ਨਿਰਧਾਰਤ ਹੱਦ ਤੋਂ ਬਾਹਰਲੇ ਮੁੱਲਾਂ ਉੱਤੇ, ਵਿਆਖਿਆ ਅਤੇ HTTP ਸਥਿਤੀ ਸਮੇਤ ਫਾਰਮ ਵਾਪਸ ਭੇਜਿਆ ਜਾਂਦਾ ਹੈ `400` (ਗਲਤ ਬੇਨਤੀ).
1. ਵੈਧ ਮੁੱਲਾਂ ਨੂੰ ਟ੍ਰੇਨਿੰਗ ਡੇਟਾ ਵਾਲੇ ਕਾਲਮਾਂ ਦੇ ਉਹੀ ਨਾਮ ਅਤੇ ਕ੍ਰਮ ਵਰਤਦਿਆਂ, ਇੱਕ ਕਤਾਰ ਵਾਲੇ DataFrame ਵਿੱਚ ਰੱਖਿਆ ਜਾਂਦਾ ਹੈ: `Seconds`, `Latitude`, `Longitude`. ਸਬਮਿਟ ਕੀਤੇ ਫਾਰਮ ਦਾ ਕ੍ਰਮ ਵਿਸ਼ੇਸ਼ਤਾਵਾਂ ਦਾ ਅਰਥ ਨਹੀਂ ਬਦਲਦਾ।
2. ਦਿਖਾਉਣ ਲਈ ਚੁਣੇ ਦੇਸ਼ਾਂ ਨੂੰ ਉਹਨਾਂ ਦੇ ਭਵਿੱਖਬਾਣੀ ਕੀਤੇ ਦੇਸ਼ ਕੋਡ ਤੋਂ ਪੜ੍ਹਨਯੋਗ ਟੈਕਸਟ ਵਜੋਂ ਮੁੜ ਰੈਂਡਰ ਕੀਤਾ ਜਾਂਦਾ ਹੈ, ਅਤੇ ਉਹ ਮੁੱਲ index.html ਨੂੰ ਵਾਪਸ ਭੇਜਿਆ ਜਾਂਦਾ ਹੈ ਤਾਂ ਜੋ ਟੈਂਪਲੇਟ ਵਿੱਚ ਰੈਂਡਰ ਕੀਤਾ ਜਾ ਸਕੇ।

Flask ਅਤੇ pickle ਕੀਤੇ ਮਾਡਲ ਨਾਲ ਇਸ ਤਰ੍ਹਾਂ ਮਾਡਲ ਵਰਤਣਾ ਕਾਫ਼ੀ ਸਿੱਧਾ ਹੈ। ਸਭ ਤੋਂ ਔਖੀ ਗੱਲ ਇਹ ਸਮਝਣਾ ਹੈ ਕਿ ਭਵਿੱਖਬਾਣੀ ਪ੍ਰਾਪਤ ਕਰਨ ਲਈ ਮਾਡਲ ਨੂੰ ਭੇਜੇ ਜਾਣ ਵਾਲੇ ਡੇਟਾ ਦੀ ਬਣਤਰ ਕਿਹੋ ਜਿਹੀ ਹੋਣੀ ਚਾਹੀਦੀ ਹੈ। ਇਹ ਸਭ ਇਸ ਗੱਲ ਉੱਤੇ ਨਿਰਭਰ ਕਰਦਾ ਹੈ ਕਿ ਮਾਡਲ ਨੂੰ ਕਿਵੇਂ ਟ੍ਰੇਨ ਕੀਤਾ ਗਿਆ ਸੀ। ਇਸ ਮਾਡਲ ਤੋਂ ਭਵਿੱਖਬਾਣੀ ਲੈਣ ਲਈ ਤਿੰਨ ਡੇਟਾ ਪੁਆਇੰਟ ਇਨਪੁੱਟ ਕਰਨੇ ਪੈਂਦੇ ਹਨ।

ਤਿਆਰ ਉਦਾਹਰਨ ਦੀ ਜਾਂਚ ਕਰਨ ਲਈ, ਇਸਨੂੰ ਚਲਾਓ `python -m unittest discover -s solution/web-app -p test_app.py -v` ਇਸ ਪਾਠ ਦੀ ਡਾਇਰੈਕਟਰੀ ਤੋਂ। ਟੈਸਟ ਹੱਲ ਵਾਲੀ ਨੋਟਬੁੱਕ ਦੇ Python ਸੈੱਲਾਂ ਨੂੰ ਇੱਕ ਅਸਥਾਈ ਕਾਪੀ ਵਿੱਚ ਚਲਾਉਂਦੇ ਹਨ, ਆਪਣਾ ਮਾਡਲ ਬਣਾਉਂਦੇ ਹਨ ਅਤੇ ਵੈਧ ਭਵਿੱਖਬਾਣੀਆਂ, ਫੀਲਡਾਂ ਦਾ ਕ੍ਰਮ, ਅਵੈਧ ਇਨਪੁੱਟ, ਮਾਡਲ ਦੀ ਥਾਂ ਅਤੇ ਡੀਬੱਗ ਸੈਟਿੰਗ ਦੀ ਜਾਂਚ ਕਰਦੇ ਹਨ। ਇਹ ਤੁਹਾਡੇ ਮਾਡਲ ਜਾਂ ਨੋਟਬੁੱਕ ਨੂੰ ਓਵਰਰਾਈਟ ਨਹੀਂ ਕਰਦੇ।

ਪੇਸ਼ੇਵਰ ਸੰਦਰਭ ਵਿੱਚ ਤੁਸੀਂ ਵੇਖ ਸਕਦੇ ਹੋ ਕਿ ਮਾਡਲ ਟ੍ਰੇਨ ਕਰਨ ਵਾਲਿਆਂ ਅਤੇ ਵੈੱਬ ਜਾਂ ਮੋਬਾਈਲ ਐਪ ਵਿੱਚ ਇਸਦੀ ਵਰਤੋਂ ਕਰਨ ਵਾਲਿਆਂ ਵਿਚਕਾਰ ਚੰਗਾ ਸੰਚਾਰ ਕਿੰਨਾ ਜ਼ਰੂਰੀ ਹੈ। ਸਾਡੇ ਮਾਮਲੇ ਵਿੱਚ, ਇਹ ਸਿਰਫ਼ ਇੱਕ ਵਿਅਕਤੀ ਹੈ—ਤੁਸੀਂ!

---

## 🚀 ਚੁਣੌਤੀ

ਨੋਟਬੁੱਕ ਵਿੱਚ ਕੰਮ ਕਰਕੇ ਮਾਡਲ ਨੂੰ Flask ਐਪ ਵਿੱਚ ਇੰਪੋਰਟ ਕਰਨ ਦੀ ਬਜਾਏ, ਤੁਸੀਂ ਮਾਡਲ ਨੂੰ ਸਿੱਧਾ Flask ਐਪ ਦੇ ਅੰਦਰ ਹੀ ਟ੍ਰੇਨ ਕਰ ਸਕਦੇ ਹੋ! ਨੋਟਬੁੱਕ ਵਿੱਚ ਆਪਣੇ Python ਕੋਡ ਨੂੰ ਬਦਲ ਕੇ—ਸ਼ਾਇਦ ਆਪਣਾ ਡਾਟਾ ਸਾਫ਼ ਕਰਨ ਤੋਂ ਬਾਅਦ—ਐਪ ਦੇ ਅੰਦਰੋਂ ਮਾਡਲ ਨੂੰ ਟ੍ਰੇਨ ਕਰਨ ਦੀ ਕੋਸ਼ਿਸ਼ ਕਰੋ, ਇੱਕ ਅਜਿਹੇ ਰੂਟ ਉੱਤੇ ਜਿਸਦਾ ਨਾਮ ਹੈ `train`. ਇਸ ਵਿਧੀ ਨੂੰ ਅਪਣਾਉਣ ਦੇ ਕੀ ਫਾਇਦੇ ਅਤੇ ਨੁਕਸਾਨ ਹਨ?

## [ਲੈਕਚਰ ਤੋਂ ਬਾਅਦ ਦੀ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## ਸਮੀਖਿਆ ਅਤੇ ਸਵੈ-ਅਧਿਐਨ

ML ਮਾਡਲਾਂ ਦੀ ਵਰਤੋਂ ਕਰਨ ਵਾਲੀ ਵੈੱਬ ਐਪ ਬਣਾਉਣ ਦੇ ਕਈ ਤਰੀਕੇ ਹਨ। JavaScript ਜਾਂ Python ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਦਾ ਲਾਭ ਲੈਣ ਵਾਲੀ ਵੈੱਬ ਐਪ ਬਣਾਉਣ ਦੇ ਤਰੀਕਿਆਂ ਦੀ ਸੂਚੀ ਬਣਾਓ। ਆਰਕੀਟੈਕਚਰ ਬਾਰੇ ਵਿਚਾਰ ਕਰੋ: ਕੀ ਮਾਡਲ ਐਪ ਵਿੱਚ ਹੀ ਰਹਿਣਾ ਚਾਹੀਦਾ ਹੈ ਜਾਂ ਕਲਾਊਡ ਵਿੱਚ? ਜੇ ਕਲਾਊਡ ਵਿੱਚ, ਤਾਂ ਤੁਸੀਂ ਇਸ ਤੱਕ ਕਿਵੇਂ ਪਹੁੰਚ ਕਰੋਗੇ? ਐਪਲਾਈਡ ML ਵੈੱਬ ਹੱਲ ਲਈ ਇੱਕ ਆਰਕੀਟੈਕਚਰਲ ਮਾਡਲ ਦਾ ਖ਼ਾਕਾ ਬਣਾਓ।

## ਅਸਾਈਨਮੈਂਟ

[ਕੋਈ ਹੋਰ ਮਾਡਲ ਅਜ਼ਮਾਓ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->