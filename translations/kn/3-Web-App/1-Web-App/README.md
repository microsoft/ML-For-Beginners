# ML ಮಾದರಿಯನ್ನು ಬಳಸಲು ವೆಬ್ ಆ್ಯಪ್ ನಿರ್ಮಿಸಿ

ಈ ಪಾಠದಲ್ಲಿ, ಈ ಜಗತ್ತಿಗೇ ಸೇರದಂತೆ ಕಾಣುವ ದತ್ತಾಂಶ ಸಮೂಹದ ಮೇಲೆ ನೀವು ML ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡುತ್ತೀರಿ: _ಕಳೆದ ಶತಮಾನದ UFO ವೀಕ್ಷಣೆಗಳು_, NUFORC‌ನ ದತ್ತಸಂಚಯದಿಂದ ಪಡೆಯಲಾಗಿದೆ.

ನೀವು ಕಲಿಯುವ ವಿಷಯಗಳು:

- ತರಬೇತಿ ಪಡೆದ ಮಾದರಿಯನ್ನು ‘pickle’ ಮಾಡುವುದು ಹೇಗೆ
- Flask ಆ್ಯಪ್‌ನಲ್ಲಿ ಆ ಮಾದರಿಯನ್ನು ಬಳಸುವುದು ಹೇಗೆ

ದತ್ತಾಂಶವನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಲು ಮತ್ತು ನಮ್ಮ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಲು ನಾವು ನೋಟ್‌ಬುಕ್‌ಗಳ ಬಳಕೆಯನ್ನು ಮುಂದುವರಿಸುತ್ತೇವೆ. ಆದರೆ ‘ನೈಜ ಜಗತ್ತಿನಲ್ಲಿ’ ಮಾದರಿಯನ್ನು ಬಳಸುವುದನ್ನು ಅನ್ವೇಷಿಸುವ ಮೂಲಕ ಈ ಪ್ರಕ್ರಿಯೆಯನ್ನು ಇನ್ನೂ ಒಂದು ಹೆಜ್ಜೆ ಮುಂದೆ ಕೊಂಡೊಯ್ಯಬಹುದು: ಅಂದರೆ, ವೆಬ್ ಆ್ಯಪ್‌ನಲ್ಲಿ.

ಇದನ್ನು ಮಾಡಲು, Flask ಬಳಸಿ ವೆಬ್ ಆ್ಯಪ್ ನಿರ್ಮಿಸಬೇಕು.

## [ಪಾಠಪೂರ್ವ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## ಆ್ಯಪ್ ನಿರ್ಮಿಸುವುದು

ಮಷಿನ್ ಲರ್ನಿಂಗ್ ಮಾದರಿಗಳನ್ನು ಬಳಸುವ ವೆಬ್ ಆ್ಯಪ್‌ಗಳನ್ನು ನಿರ್ಮಿಸಲು ಹಲವು ಮಾರ್ಗಗಳಿವೆ. ನಿಮ್ಮ ವೆಬ್ ಆರ್ಕಿಟೆಕ್ಚರ್ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡುವ ವಿಧಾನವನ್ನು ಪ್ರಭಾವಿಸಬಹುದು. ದತ್ತಾಂಶ ವಿಜ್ಞಾನ ತಂಡವು ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿದ್ದು, ಅದನ್ನು ನೀವು ಆ್ಯಪ್‌ನಲ್ಲಿ ಬಳಸಬೇಕಾದ ವ್ಯವಹಾರದಲ್ಲಿ ಕೆಲಸ ಮಾಡುತ್ತಿದ್ದೀರಿ ಎಂದು ಊಹಿಸಿಕೊಳ್ಳಿ.

### ಪರಿಗಣಿಸಬೇಕಾದ ಅಂಶಗಳು

ನೀವು ಕೇಳಿಕೊಳ್ಳಬೇಕಾದ ಹಲವು ಪ್ರಶ್ನೆಗಳಿವೆ:

- **ಇದು ವೆಬ್ ಆ್ಯಪ್‌ವೇ ಅಥವಾ ಮೊಬೈಲ್ ಆ್ಯಪ್‌ವೇ?** ನೀವು ಮೊಬೈಲ್ ಆ್ಯಪ್ ನಿರ್ಮಿಸುತ್ತಿದ್ದರೆ ಅಥವಾ IoT ಸನ್ನಿವೇಶದಲ್ಲಿ ಮಾದರಿಯನ್ನು ಬಳಸಬೇಕಿದ್ದರೆ, ನೀವು [TensorFlow Lite](https://www.tensorflow.org/lite/) ಬಳಸಿ Android ಅಥವಾ iOS ಆ್ಯಪ್‌ನಲ್ಲಿ ಮಾದರಿಯನ್ನು ಬಳಸಬಹುದು.
- **ಮಾದರಿಯು ಎಲ್ಲಿರುತ್ತದೆ?** ಕ್ಲೌಡ್‌ನಲ್ಲೋ ಅಥವಾ ಸ್ಥಳೀಯವಾಗಿಯೋ?
- **ಆಫ್‌ಲೈನ್ ಬೆಂಬಲ.** ಆ್ಯಪ್ ಆಫ್‌ಲೈನ್‌ನಲ್ಲಿಯೂ ಕಾರ್ಯನಿರ್ವಹಿಸಬೇಕೇ?
- **ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಲು ಯಾವ ತಂತ್ರಜ್ಞಾನ ಬಳಸಲಾಗಿದೆ?** ಆಯ್ಕೆ ಮಾಡಿದ ತಂತ್ರಜ್ಞಾನವು ನೀವು ಬಳಸಬೇಕಾದ ಸಾಧನಗಳ ಮೇಲೆ ಪ್ರಭಾವ ಬೀರಬಹುದು.
    - **TensorFlow ಬಳಸುವುದು.** ಉದಾಹರಣೆಗೆ, ನೀವು TensorFlow ಬಳಸಿ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡುತ್ತಿದ್ದರೆ, ಅದರ ಪರಿಸರ ವ್ಯವಸ್ಥೆಯು TensorFlow ಮಾದರಿಯನ್ನು ವೆಬ್ ಆ್ಯಪ್‌ನಲ್ಲಿ ಬಳಸಲು ಪರಿವರ್ತಿಸುವ ಸೌಲಭ್ಯವನ್ನು ಒದಗಿಸುತ್ತದೆ; ಇದಕ್ಕಾಗಿ [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch ಬಳಸುವುದು.** ನೀವು ಈ ರೀತಿಯ ಲೈಬ್ರರಿಯನ್ನು ಬಳಸಿ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸುತ್ತಿದ್ದರೆ [PyTorch](https://pytorch.org/), ಅದನ್ನು ಈ ಸ್ವರೂಪದಲ್ಲಿ ರಫ್ತು ಮಾಡುವ ಆಯ್ಕೆ ನಿಮಗಿದೆ: [ONNX](https://onnx.ai/) (Open Neural Network Exchange) ಸ್ವರೂಪದಲ್ಲಿ. ಇದನ್ನು [Onnx Runtime](https://www.onnxruntime.ai/)ಬಳಸಬಹುದಾದ JavaScript ವೆಬ್ ಆ್ಯಪ್‌ಗಳಲ್ಲಿ ಬಳಸಬಹುದು. ಈ ಆಯ್ಕೆಯನ್ನು ಮುಂದಿನ ಪಾಠದಲ್ಲಿ Scikit-learn ಬಳಸಿ ತರಬೇತಿ ನೀಡಿದ ಮಾದರಿಗಾಗಿ ಪರಿಶೀಲಿಸಲಾಗುತ್ತದೆ.
    - **Lobe.ai ಅಥವಾ Azure Custom Vision ಬಳಸುವುದು.** ನೀವು ML SaaS (ಸಾಫ್ಟ್‌ವೇರ್ ಆಸ್ ಎ ಸರ್ವಿಸ್) ವ್ಯವಸ್ಥೆಯನ್ನು ಬಳಸುತ್ತಿದ್ದರೆ, ಉದಾಹರಣೆಗೆ [Lobe.ai](https://lobe.ai/) ಅಥವಾ [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) ಬಳಸಿ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿದಾಗ, ಈ ರೀತಿಯ ಸಾಫ್ಟ್‌ವೇರ್ ಹಲವು ವೇದಿಕೆಗಳಿಗೆ ಮಾದರಿಯನ್ನು ರಫ್ತು ಮಾಡುವ ವಿಧಾನಗಳನ್ನು ಒದಗಿಸುತ್ತದೆ. ಇದರಲ್ಲಿ ನಿಮ್ಮ ಆನ್‌ಲೈನ್ ಆ್ಯಪ್ ಕ್ಲೌಡ್‌ನಲ್ಲಿ ಪ್ರಶ್ನೆಗಳನ್ನು ಕಳುಹಿಸಬಹುದಾದ ಕಸ್ಟಮ್ API ನಿರ್ಮಿಸುವುದೂ ಸೇರಿದೆ.

ವೆಬ್ ಬ್ರೌಸರ್‌ನಲ್ಲಿಯೇ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಬಲ್ಲ ಸಂಪೂರ್ಣ Flask ವೆಬ್ ಆ್ಯಪ್ ನಿರ್ಮಿಸುವ ಅವಕಾಶವೂ ನಿಮಗಿದೆ. JavaScript ಪರಿಸರದಲ್ಲಿ TensorFlow.js ಬಳಸಿ ಇದನ್ನೂ ಮಾಡಬಹುದು.

ನಮ್ಮ ಉದ್ದೇಶಕ್ಕೆ, ನಾವು Python ಆಧಾರಿತ ನೋಟ್‌ಬುಕ್‌ಗಳಲ್ಲಿ ಕೆಲಸ ಮಾಡಿರುವುದರಿಂದ, ಅಂತಹ ನೋಟ್‌ಬುಕ್‌ನಿಂದ ತರಬೇತಿ ಪಡೆದ ಮಾದರಿಯನ್ನು Python‌ನಿಂದ ನಿರ್ಮಿಸಿದ ವೆಬ್ ಆ್ಯಪ್ ಓದಬಲ್ಲ ಸ್ವರೂಪಕ್ಕೆ ರಫ್ತು ಮಾಡುವ ಹಂತಗಳನ್ನು ಪರಿಶೀಲಿಸೋಣ.

## ಸಾಧನಗಳು

ಈ ಕಾರ್ಯಕ್ಕಾಗಿ ನಿಮಗೆ ಎರಡು ಸಾಧನಗಳು ಬೇಕು: Flask ಮತ್ತು Pickle. ಇವೆರಡೂ Python‌ನಲ್ಲಿ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತವೆ.

✅ ಏನು [Flask](https://palletsprojects.com/p/flask/)? ಇದರ ರಚನೆಕಾರರು ಇದನ್ನು ‘ಮೈಕ್ರೋ-ಫ್ರೇಮ್‌ವರ್ಕ್’ ಎಂದು ವಿವರಿಸುತ್ತಾರೆ. ವೆಬ್ ಪುಟಗಳನ್ನು ನಿರ್ಮಿಸಲು Flask, Python ಮತ್ತು ಟೆಂಪ್ಲೇಟಿಂಗ್ ಎಂಜಿನ್ ಬಳಸಿ ವೆಬ್ ಫ್ರೇಮ್‌ವರ್ಕ್‌ಗಳ ಮೂಲಭೂತ ವೈಶಿಷ್ಟ್ಯಗಳನ್ನು ಒದಗಿಸುತ್ತದೆ. ಇದನ್ನು ನೋಡಿ [ಈ Learn ಮಾಡ್ಯೂಲ್](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) Flask ಬಳಸಿ ನಿರ್ಮಿಸುವುದನ್ನು ಅಭ್ಯಾಸ ಮಾಡಲು.

✅ ಏನು [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 ಎಂಬುದು Python ಆಬ್ಜೆಕ್ಟ್ ರಚನೆಯನ್ನು ಸೀರಿಯಲೈಸ್ ಮತ್ತು ಡೀಸೀರಿಯಲೈಸ್ ಮಾಡುವ Python ಮಾಡ್ಯೂಲ್. ನೀವು ಮಾದರಿಯನ್ನು ‘pickle’ ಮಾಡಿದಾಗ, ವೆಬ್‌ನಲ್ಲಿ ಬಳಸಲು ಅದರ ರಚನೆಯನ್ನು ಸೀರಿಯಲೈಸ್ ಮಾಡುತ್ತೀರಿ ಅಥವಾ ಸರಳಗೊಳಿಸುತ್ತೀರಿ. ಎಚ್ಚರಿಕೆ: pickle ಸ್ವತಃ ಸುರಕ್ಷಿತವಲ್ಲ, ಆದ್ದರಿಂದ ಫೈಲ್ ಅನ್ನು ‘un-pickle’ ಮಾಡಲು ಕೇಳಿದರೆ ಜಾಗರೂಕರಾಗಿರಿ. pickle ಮಾಡಿದ ಫೈಲ್‌ಗೆ ಈ ಪ್ರತ್ಯಯ ಇರುತ್ತದೆ `.pkl`.

## ಅಭ್ಯಾಸ - ನಿಮ್ಮ ದತ್ತಾಂಶವನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಿ

ಈ ಪಾಠದಲ್ಲಿ, 80,000 UFO ವೀಕ್ಷಣೆಗಳ ದತ್ತಾಂಶವನ್ನು ಬಳಸುತ್ತೀರಿ. ಅದನ್ನು ಸಂಗ್ರಹಿಸಿದ್ದು [NUFORC](https://nuforc.org) (ರಾಷ್ಟ್ರೀಯ UFO ವರದಿ ಕೇಂದ್ರ). ಈ ದತ್ತಾಂಶದಲ್ಲಿ UFO ವೀಕ್ಷಣೆಗಳ ಕೆಲವು ಆಸಕ್ತಿದಾಯಕ ವಿವರಣೆಗಳಿವೆ. ಉದಾಹರಣೆಗೆ:

- **ದೀರ್ಘ ವಿವರಣೆಯ ಉದಾಹರಣೆ.** “ರಾತ್ರಿಯಲ್ಲಿ ಹುಲ್ಲುಗಾವಲಿನ ಮೇಲೆ ಬೆಳಕು ಚೆಲ್ಲುವ ಕಿರಣದಿಂದ ಒಬ್ಬ ವ್ಯಕ್ತಿ ಹೊರಬಂದು, ಟೆಕ್ಸಾಸ್ ಇನ್‌ಸ್ಟ್ರುಮೆಂಟ್ಸ್‌ನ ವಾಹನ ನಿಲುಗಡೆ ಸ್ಥಳದ ಕಡೆಗೆ ಓಡುತ್ತಾನೆ.”
- **ಚಿಕ್ಕ ವಿವರಣೆಯ ಉದಾಹರಣೆ.** “ಬೆಳಕುಗಳು ನಮ್ಮನ್ನು ಬೆನ್ನಟ್ಟಿದವು.”

ಈ [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) ಸ್ಪ್ರೆಡ್‌ಶೀಟ್‌ನಲ್ಲಿ ಇವುಗಳ ಕುರಿತ ಕಾಲಮ್‌ಗಳಿವೆ: `city`, `state` ಮತ್ತು `country` ವೀಕ್ಷಣೆ ನಡೆದ ಸ್ಥಳ, ವಸ್ತುವಿನ `shape` ಮತ್ತು ಅದರ `latitude` ಮತ್ತು `longitude`.

ಖಾಲಿ [ನೋಟ್‌ಬುಕ್‌ನಲ್ಲಿ](notebook.ipynb) ಈ ಪಾಠದೊಂದಿಗೆ ಒದಗಿಸಲಾಗಿದೆ:

1. ಆಮದುಮಾಡಿ `pandas`, `matplotlib`, ಮತ್ತು `numpy` ಹಿಂದಿನ ಪಾಠಗಳಲ್ಲಿ ಮಾಡಿದಂತೆ ufos ಸ್ಪ್ರೆಡ್‌ಶೀಟ್ ಅನ್ನು ಆಮದುಮಾಡಿ. ಮಾದರಿ ದತ್ತಾಂಶ ಸಮೂಹವನ್ನು ಇಲ್ಲಿ ನೋಡಬಹುದು:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos ದತ್ತಾಂಶವನ್ನು ಹೊಸ ಶೀರ್ಷಿಕೆಗಳಿರುವ ಸಣ್ಣ ಡೇಟಾಫ್ರೇಮ್‌ಗೆ ಪರಿವರ್ತಿಸಿ. ಇದರಲ್ಲಿನ ಅನನ್ಯ ಮೌಲ್ಯಗಳನ್ನು ಪರಿಶೀಲಿಸಿ `Country` ಕ್ಷೇತ್ರ.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. ಈಗ, ಯಾವುದೇ ಖಾಲಿ ಮೌಲ್ಯಗಳನ್ನು ತೆಗೆದುಹಾಕಿ ಮತ್ತು 1–60 ಸೆಕೆಂಡುಗಳ ನಡುವಿನ ವೀಕ್ಷಣೆಗಳನ್ನು ಮಾತ್ರ ಆಮದುಮಾಡುವ ಮೂಲಕ ನಿರ್ವಹಿಸಬೇಕಾದ ದತ್ತಾಂಶದ ಪ್ರಮಾಣವನ್ನು ಕಡಿಮೆ ಮಾಡಬಹುದು:

    ```python
    ufos.dropna(inplace=True)
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn‌ನ `LabelEncoder` ಲೈಬ್ರರಿಯನ್ನು ಆಮದುಮಾಡಿ. ಇದು ದೇಶಗಳ ಪಠ್ಯ ಮೌಲ್ಯಗಳನ್ನು ಸಂಖ್ಯೆಗಳಾಗಿ ಪರಿವರ್ತಿಸುತ್ತದೆ:

    ✅ LabelEncoder ದತ್ತಾಂಶವನ್ನು ವರ್ಣಮಾಲೆಯ ಕ್ರಮದಲ್ಲಿ ಸಂಕೇತಿಸುತ್ತದೆ

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    ನಿಮ್ಮ ದತ್ತಾಂಶ ಹೀಗಿರಬೇಕು:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## ಅಭ್ಯಾಸ - ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿ

ಈಗ, ದತ್ತಾಂಶವನ್ನು ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಗುಂಪುಗಳಾಗಿ ವಿಭಜಿಸಿ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಲು ಸಿದ್ಧರಾಗಬಹುದು.

1. ತರಬೇತಿ ನೀಡಲು ಬಯಸುವ ಮೂರು ವೈಶಿಷ್ಟ್ಯಗಳನ್ನು ನಿಮ್ಮ X ವೆಕ್ಟರ್ ಆಗಿ ಆಯ್ಕೆಮಾಡಿ; y ವೆಕ್ಟರ್ `Country`ಆಗಿರುತ್ತದೆ. ನೀವು ಇನ್‌ಪುಟ್ ಮಾಡಲು ಸಾಧ್ಯವಾಗಬೇಕು `Seconds`, `Latitude` ಮತ್ತು `Longitude` ದೇಶದ ID ಅನ್ನು ಫಲಿತಾಂಶವಾಗಿ ಪಡೆಯಬೇಕು.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಶನ್ ಬಳಸಿ ನಿಮ್ಮ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿ:

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

ನಿಖರತೆ ಕೆಟ್ಟದ್ದಲ್ಲ **(ಸುಮಾರು 95%)**, ಇದು ಆಶ್ಚರ್ಯಕರವಲ್ಲ, ಏಕೆಂದರೆ `Country` ಮತ್ತು `Latitude/Longitude` ಪರಸ್ಪರ ಸಂಬಂಧ ಹೊಂದಿವೆ.

ನೀವು ರಚಿಸಿದ ಮಾದರಿ ಬಹಳ ಕ್ರಾಂತಿಕಾರಕವಲ್ಲ; ಏಕೆಂದರೆ ನೀವು `Country` ಅನ್ನು ಅದರ `Latitude` ಮತ್ತು `Longitude`ಆಧರಿಸಿ ಊಹಿಸಬಹುದು. ಆದರೂ, ನೀವು ಸ್ವಚ್ಛಗೊಳಿಸಿ ರಫ್ತು ಮಾಡಿದ ಮೂಲ ದತ್ತಾಂಶದಿಂದಲೇ ತರಬೇತಿ ನೀಡಲು ಪ್ರಯತ್ನಿಸುವುದು ಮತ್ತು ನಂತರ ಆ ಮಾದರಿಯನ್ನು ವೆಬ್ ಆ್ಯಪ್‌ನಲ್ಲಿ ಬಳಸುವುದು ಉತ್ತಮ ಅಭ್ಯಾಸವಾಗಿದೆ.

## ಅಭ್ಯಾಸ - ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ‘pickle’ ಮಾಡಿ

ಈಗ, ನಿಮ್ಮ ಮಾದರಿಯನ್ನು _pickle_ ಮಾಡುವ ಸಮಯ! ಕೆಲವೇ ಸಾಲುಗಳ ಕೋಡ್‌ನಲ್ಲಿ ಇದನ್ನು ಮಾಡಬಹುದು. ಒಮ್ಮೆ ಅದನ್ನು _pickle_, ಮಾಡಿದ ನಂತರ, ನಿಮ್ಮ pickle ಮಾಡಿದ ಮಾದರಿಯನ್ನು ಲೋಡ್ ಮಾಡಿ, ಸೆಕೆಂಡುಗಳು, ಅಕ್ಷಾಂಶ ಮತ್ತು ರೇಖಾಂಶದ ಮೌಲ್ಯಗಳಿರುವ ಮಾದರಿ ದತ್ತಾಂಶ ಅರೇ ವಿರುದ್ಧ ಪರೀಕ್ಷಿಸಿ.

```python
import pickle
model_filename = 'ufo-model.pkl'
pickle.dump(model, open(model_filename,'wb'))

model = pickle.load(open('ufo-model.pkl','rb'))
print(model.predict([[50,44,-12]]))
```

ಮಾದರಿಯು ಹಿಂತಿರುಗಿಸುವುದು **'3'**, ಇದು UKಯ ದೇಶದ ಕೋಡ್. ಅಚ್ಚರಿ!! 👽

ನೀವೇ ರಚಿಸಿದ ಅಥವಾ ವಿಶ್ವಾಸಾರ್ಹ ಮೂಲದಿಂದ ಪಡೆದ pickle ಫೈಲ್‌ಗಳನ್ನು ಮಾತ್ರ ಲೋಡ್ ಮಾಡಿ: pickle ಫೈಲ್ ಲೋಡ್ ಮಾಡುವುದರಿಂದ Python ಕೋಡ್ ಕಾರ್ಯಗತಗೊಳ್ಳಬಹುದು. ಲೈಬ್ರರಿ ಆವೃತ್ತಿಗಳು ಹೊಂದಿಕೆಯಾಗುವಂತೆ, Flask‌ಗಾಗಿ ಬಳಸುವ ಅದೇ Python ಪರಿಸರದಲ್ಲಿ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿ ಮತ್ತು ಅದನ್ನು ಉಳಿಸಿ.

## ಅಭ್ಯಾಸ - Flask ಆ್ಯಪ್ ನಿರ್ಮಿಸಿ

ಈಗ, ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ಕರೆದು ಅದೇ ರೀತಿಯ ಫಲಿತಾಂಶಗಳನ್ನು ನೀಡುವ, ಆದರೆ ಹೆಚ್ಚು ದೃಷ್ಟಿಗೋಚರವಾಗಿ ಆಕರ್ಷಕವಾದ Flask ಆ್ಯಪ್ ನಿರ್ಮಿಸಬಹುದು.

1. ಮೊದಲು ಈ ಹೆಸರಿನ ಫೋಲ್ಡರ್ ರಚಿಸಿ **web-app** ಇದರ ಪಕ್ಕದಲ್ಲಿ _notebook.ipynb_ ನಿಮ್ಮ _ufo-model.pkl_ ಫೈಲ್ ಇರುವ ಫೈಲ್.

1. ಆ ಫೋಲ್ಡರ್‌ನಲ್ಲಿ ಇನ್ನೂ ಮೂರು ಫೋಲ್ಡರ್‌ಗಳನ್ನು ರಚಿಸಿ: **static**, ಅದರೊಳಗೆ **css** ಎಂಬ ಫೋಲ್ಡರ್ ಮತ್ತು **templates**. ಈಗ ನಿಮ್ಮ ಬಳಿ ಕೆಳಗಿನ ಫೈಲ್‌ಗಳು ಮತ್ತು ಡೈರೆಕ್ಟರಿಗಳು ಇರಬೇಕು:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ ಪೂರ್ಣಗೊಂಡ ಆ್ಯಪ್ ಹೇಗಿದೆ ಎಂದು ನೋಡಲು ಪರಿಹಾರ ಫೋಲ್ಡರ್ ಅನ್ನು ನೋಡಿ

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. ಇದರಲ್ಲಿ ರಚಿಸಬೇಕಾದ ಮೊದಲ ಫೈಲ್ _web-app_ ಫೋಲ್ಡರ್‌ನದ್ದು **requirements.txt** ಫೈಲ್. JavaScript ಆ್ಯಪ್‌ನಲ್ಲಿರುವ _package.json_ ಹಾಗೆಯೇ, ಈ ಫೈಲ್ ಆ್ಯಪ್‌ಗೆ ಅಗತ್ಯವಿರುವ ಅವಲಂಬನೆಗಳ ಪಟ್ಟಿಯನ್ನು ಹೊಂದಿರುತ್ತದೆ. ಇದರಲ್ಲಿ **requirements.txt** ಈ ಸಾಲುಗಳನ್ನು ಸೇರಿಸಿ:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. ಈಗ, ಇಲ್ಲಿಗೆ ಹೋಗಿ ಈ ಫೈಲ್ ಅನ್ನು ಚಲಾಯಿಸಿ _web-app_:

    ```bash
    cd web-app
    ```

1. ನಿಮ್ಮ ಟರ್ಮಿನಲ್‌ನಲ್ಲಿ ಟೈಪ್ ಮಾಡಿ `pip install`, ಇದರಿಂದ ಇಲ್ಲಿರುವ ಲೈಬ್ರರಿಗಳನ್ನು ಸ್ಥಾಪಿಸಬಹುದು _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. ಈಗ, ಆ್ಯಪ್ ಪೂರ್ಣಗೊಳಿಸಲು ಇನ್ನೂ ಮೂರು ಫೈಲ್‌ಗಳನ್ನು ರಚಿಸಲು ನೀವು ಸಿದ್ಧರಾಗಿದ್ದೀರಿ:

    1. ರಚಿಸಿ **app.py** ಮೂಲ ಫೋಲ್ಡರ್‌ನಲ್ಲಿ.
    2. ರಚಿಸಿ **index.html** ಇದರಲ್ಲಿ _templates_ ಡೈರೆಕ್ಟರಿ.
    3. ರಚಿಸಿ **styles.css** ಇದರಲ್ಲಿ _static/css_ ಡೈರೆಕ್ಟರಿ.

1. ಕೆಲವು ಶೈಲಿಗಳನ್ನು ಸೇರಿಸಿ _styles.css_ ಫೈಲ್‌ಗೆ:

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

1. ಮುಂದೆ, ಇದನ್ನು ರಚಿಸಿ _index.html_ ಫೈಲ್:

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

    ಈ ಫೈಲ್‌ನ ಟೆಂಪ್ಲೇಟಿಂಗ್ ಅನ್ನು ಗಮನಿಸಿ. ಆ್ಯಪ್ ಒದಗಿಸುವ ವೇರಿಯೇಬಲ್‌ಗಳ ಸುತ್ತಲಿನ ‘ಮೀಸೆ’ ಸಿಂಟ್ಯಾಕ್ಸ್ ಅನ್ನು ಗಮನಿಸಿ; ಉದಾಹರಣೆಗೆ, ಭವಿಷ್ಯವಾಣಿಯ ಪಠ್ಯ: `{{}}`. ಭವಿಷ್ಯವಾಣಿಯನ್ನು ಪೋಸ್ಟ್ ಮಾಡುವ ಫಾರ್ಮ್ ಕೂಡ ಇದೆ `/predict` ರೌಟ್.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. ಇದರಲ್ಲಿ `app.py` ಸೇರಿಸಿ:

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

    > 💡 ಸಲಹೆ: ಈ ಉದಾಹರಣೆಯಲ್ಲಿ ಡೀಬಗ್ ಮೋಡ್ ಅನ್ನು ಆಫ್‌ನಲ್ಲೇ ಇರಿಸಿ. Flask‌ನ ಅಂತರ್ನಿರ್ಮಿತ ಸರ್ವರ್ ಸ್ಥಳೀಯ ಕಲಿಕೆಗಾಗಿ, ಉತ್ಪಾದನಾ ಹೋಸ್ಟಿಂಗ್‌ಗಾಗಿ ಅಲ್ಲ.

ನೀವು ಚಲಾಯಿಸಿದರೆ `python app.py` ಅಥವಾ `python3 app.py` - ನಿಮ್ಮ ವೆಬ್ ಸರ್ವರ್ ಸ್ಥಳೀಯವಾಗಿ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ; UFOಗಳು ಎಲ್ಲಿ ಕಾಣಿಸಿಕೊಂಡಿವೆ ಎಂಬ ನಿಮ್ಮ ಕುತೂಹಲದ ಪ್ರಶ್ನೆಗೆ ಉತ್ತರ ಪಡೆಯಲು ಚಿಕ್ಕ ಫಾರ್ಮ್ ಅನ್ನು ಭರ್ತಿ ಮಾಡಬಹುದು!

ಅದನ್ನು ಮಾಡುವ ಮೊದಲು, ಇದರ ಭಾಗಗಳನ್ನು ನೋಡಿ `app.py`:

1. ಮೊದಲು, ಅವಲಂಬನೆಗಳನ್ನು ಲೋಡ್ ಮಾಡಿ ಆ್ಯಪ್ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ.
1. ನಂತರ, ಮಾದರಿಯನ್ನು ಆಮದುಮಾಡಲಾಗುತ್ತದೆ.
1. ನಂತರ, ಹೋಮ್ ರೌಟ್‌ನಲ್ಲಿ index.html ರೆಂಡರ್ ಆಗುತ್ತದೆ.

ಈ `/predict` ರೌಟ್‌ನಲ್ಲಿ, ಫಾರ್ಮ್ ಸಲ್ಲಿಸಿದಾಗ ಹಲವು ಸಂಗತಿಗಳು ನಡೆಯುತ್ತವೆ:

1. ಫಾರ್ಮ್‌ನಲ್ಲಿ ಹೆಸರಿಸಲಾದ ಪ್ರತಿಯೊಂದು ಕ್ಷೇತ್ರಕ್ಕೆ ನಿಖರವಾಗಿ ಒಂದು ಮೌಲ್ಯವಿದೆಯೇ ಎಂದು ಆ್ಯಪ್ ಪರಿಶೀಲಿಸುತ್ತದೆ. ಸೆಕೆಂಡುಗಳು 1 ಮತ್ತು 60ರ ನಡುವೆ ಇರಬೇಕು; ಇದು ತರಬೇತಿ ದತ್ತಾಂಶಕ್ಕೆ ಹೊಂದಿಕೆಯಾಗುತ್ತದೆ. ಅಕ್ಷಾಂಶವು -90 ಮತ್ತು 90 ಡಿಗ್ರಿಗಳ ನಡುವೆ ಇರಬೇಕು; ರೇಖಾಂಶವು -180 ಮತ್ತು 180 ಡಿಗ್ರಿಗಳ ನಡುವೆ ಇರಬೇಕು. ದಶಮಾಂಶ ಮೌಲ್ಯಗಳನ್ನು ಸ್ವೀಕರಿಸಲಾಗುತ್ತದೆ. ಮೌಲ್ಯಗಳು ಇಲ್ಲದಿದ್ದರೆ, ಹೆಚ್ಚುವರಿಯಾಗಿದ್ದರೆ, ಪುನರಾವರ್ತಿತವಾಗಿದ್ದರೆ, ಸಂಖ್ಯಾತ್ಮಕವಾಗಿಲ್ಲದಿದ್ದರೆ, ಸೀಮಿತವಾಗಿಲ್ಲದಿದ್ದರೆ ಅಥವಾ ನಿಗದಿತ ವ್ಯಾಪ್ತಿಯ ಹೊರಗಿದ್ದರೆ, ವಿವರಣೆಯೊಂದಿಗೆ ಫಾರ್ಮ್ ಅನ್ನು ಹಿಂತಿರುಗಿಸಲಾಗುತ್ತದೆ ಮತ್ತು HTTP ಸ್ಥಿತಿಯನ್ನು ನೀಡಲಾಗುತ್ತದೆ `400` (ಕೆಟ್ಟ ವಿನಂತಿ).
1. ಮಾನ್ಯ ಮೌಲ್ಯಗಳನ್ನು ತರಬೇತಿ ದತ್ತಾಂಶದಲ್ಲಿರುವ ಅದೇ ಕಾಲಮ್ ಹೆಸರುಗಳು ಮತ್ತು ಕ್ರಮದೊಂದಿಗೆ ಒಂದು ಸಾಲಿನ DataFrame‌ನಲ್ಲಿ ಇರಿಸಲಾಗುತ್ತದೆ: `Seconds`, `Latitude`, `Longitude`. ಸಲ್ಲಿಸಿದ ಫಾರ್ಮ್‌ನ ಕ್ರಮವು ವೈಶಿಷ್ಟ್ಯಗಳ ಅರ್ಥವನ್ನು ಬದಲಾಯಿಸುವುದಿಲ್ಲ.
2. ಪ್ರದರ್ಶಿಸಬೇಕಾದ ದೇಶಗಳನ್ನು, ಅವುಗಳ ಊಹಿಸಲಾದ ದೇಶದ ಕೋಡ್‌ನಿಂದ ಓದಬಹುದಾದ ಪಠ್ಯವಾಗಿ ಮರುರೂಪಿಸಲಾಗುತ್ತದೆ. ಆ ಮೌಲ್ಯವನ್ನು ಟೆಂಪ್ಲೇಟ್‌ನಲ್ಲಿ ರೆಂಡರ್ ಮಾಡಲು index.html‌ಗೆ ಹಿಂತಿರುಗಿಸಲಾಗುತ್ತದೆ.

Flask ಮತ್ತು pickle ಮಾಡಿದ ಮಾದರಿಯೊಂದಿಗೆ ಈ ರೀತಿ ಮಾದರಿಯನ್ನು ಬಳಸುವುದು ತುಲನಾತ್ಮಕವಾಗಿ ಸರಳವಾಗಿದೆ. ಭವಿಷ್ಯವಾಣಿ ಪಡೆಯಲು ಮಾದರಿಗೆ ಕಳುಹಿಸಬೇಕಾದ ದತ್ತಾಂಶದ ರಚನೆ ಹೇಗಿರಬೇಕು ಎಂಬುದನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳುವುದೇ ಅತ್ಯಂತ ಕಷ್ಟದ ಕೆಲಸ. ಅದು ಸಂಪೂರ್ಣವಾಗಿ ಮಾದರಿಗೆ ಹೇಗೆ ತರಬೇತಿ ನೀಡಲಾಗಿದೆ ಎಂಬುದರ ಮೇಲೆ ಅವಲಂಬಿತವಾಗಿದೆ. ಈ ಮಾದರಿಗೆ ಭವಿಷ್ಯವಾಣಿ ಪಡೆಯಲು ಮೂರು ದತ್ತಾಂಶ ಅಂಶಗಳನ್ನು ಕ್ರಮವಾಗಿ ಇನ್‌ಪುಟ್ ಮಾಡಬೇಕು.

ಪೂರ್ಣಗೊಂಡ ಉದಾಹರಣೆಯನ್ನು ಪರಿಶೀಲಿಸಲು, ಚಲಾಯಿಸಿ `python -m unittest discover -s solution/web-app -p test_app.py -v` ಈ ಪಾಠದ ಡೈರೆಕ್ಟರಿಯಿಂದ. ಪರೀಕ್ಷೆಗಳು ಪರಿಹಾರ ನೋಟ್‌ಬುಕ್‌ನ Python ಕೋಶಗಳನ್ನು ತಾತ್ಕಾಲಿಕ ಪ್ರತಿಯಲ್ಲಿ ಕಾರ್ಯಗತಗೊಳಿಸಿ, ತಮ್ಮದೇ ಮಾದರಿಯನ್ನು ರಚಿಸುತ್ತವೆ; ನಂತರ ಮಾನ್ಯ ಭವಿಷ್ಯವಾಣಿಗಳು, ಕ್ಷೇತ್ರಗಳ ಕ್ರಮ, ಅಮಾನ್ಯ ಇನ್‌ಪುಟ್‌ಗಳು, ಮಾದರಿಯ ಸ್ಥಳ ಮತ್ತು ಡೀಬಗ್ ಸೆಟ್ಟಿಂಗ್ ಅನ್ನು ಪರಿಶೀಲಿಸುತ್ತವೆ. ಅವು ನಿಮ್ಮ ಮಾದರಿ ಅಥವಾ ನೋಟ್‌ಬುಕ್ ಅನ್ನು ತಿದ್ದುವುದಿಲ್ಲ.

ವೃತ್ತಿಪರ ಪರಿಸರದಲ್ಲಿ, ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡುವವರು ಮತ್ತು ವೆಬ್ ಅಥವಾ ಮೊಬೈಲ್ ಆ್ಯಪ್‌ನಲ್ಲಿ ಅದನ್ನು ಬಳಸುವವರ ನಡುವೆ ಉತ್ತಮ ಸಂವಹನ ಎಷ್ಟು ಅಗತ್ಯವೆಂಬುದನ್ನು ನೀವು ಗಮನಿಸಬಹುದು. ನಮ್ಮ ಸಂದರ್ಭದಲ್ಲಿ, ಆ ವ್ಯಕ್ತಿ ಒಬ್ಬರೇ — ನೀವೇ!

---

## 🚀 ಸವಾಲು

ನೋಟ್‌ಬುಕ್‌ನಲ್ಲಿ ಕೆಲಸ ಮಾಡಿ ಮಾದರಿಯನ್ನು Flask ಆ್ಯಪ್‌ಗೆ ಆಮದುಮಾಡುವ ಬದಲು, ನೀವು ಮಾದರಿಗೆ Flask ಆ್ಯಪ್‌ನೊಳಗೇ ತರಬೇತಿ ನೀಡಬಹುದು! ನೋಟ್‌ಬುಕ್‌ನಲ್ಲಿರುವ ನಿಮ್ಮ Python ಕೋಡ್ ಅನ್ನು, ದತ್ತಾಂಶವನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಿದ ನಂತರ, ಬಹುಶಃ, ಪರಿವರ್ತಿಸಿ ಆ್ಯಪ್‌ನೊಳಗೆ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಲು ಪ್ರಯತ್ನಿಸಿ. ಅದಕ್ಕಾಗಿ ಎಂಬ ಹೆಸರಿನ ರೌಟ್ ಬಳಸಿ `train`. ಈ ವಿಧಾನವನ್ನು ಅನುಸರಿಸುವುದರ ಅನುಕೂಲಗಳು ಮತ್ತು ಅನಾನುಕೂಲಗಳು ಯಾವುವು?

## [ಪಾಠಾನಂತರದ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## ಪುನರವಲೋಕನ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

ML ಮಾದರಿಗಳನ್ನು ಬಳಸುವ ವೆಬ್ ಆಪ್ ನಿರ್ಮಿಸಲು ಹಲವು ಮಾರ್ಗಗಳಿವೆ. ಯಂತ್ರ ಕಲಿಕೆಯನ್ನು ಬಳಸಿಕೊಳ್ಳುವ ವೆಬ್ ಆಪ್ ನಿರ್ಮಿಸಲು JavaScript ಅಥವಾ Python ಅನ್ನು ಬಳಸಬಹುದಾದ ಮಾರ್ಗಗಳ ಪಟ್ಟಿಯನ್ನು ಮಾಡಿ. ವಿನ್ಯಾಸವನ್ನು ಪರಿಗಣಿಸಿ: ಮಾದರಿಯು ಆಪ್‌ನಲ್ಲೇ ಇರಬೇಕೇ ಅಥವಾ ಕ್ಲೌಡ್‌ನಲ್ಲಿ ಇರಬೇಕೇ? ಎರಡನೆಯದಾದರೆ, ಅದನ್ನು ಹೇಗೆ ಪ್ರವೇಶಿಸುತ್ತೀರಿ? ಅನ್ವಯಿಕ ML ವೆಬ್ ಪರಿಹಾರಕ್ಕಾಗಿ ವಿನ್ಯಾಸ ಮಾದರಿಯನ್ನು ರೂಪಿಸಿ.

## ಕಾರ್ಯಯೋಜನೆ

[ಬೇರೆ ಮಾದರಿಯನ್ನು ಪ್ರಯತ್ನಿಸಿ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->