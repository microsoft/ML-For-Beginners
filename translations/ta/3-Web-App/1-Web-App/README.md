# ML மாதிரியைப் பயன்படுத்த வலைப் பயன்பாட்டை உருவாக்குதல்

இந்தப் பாடத்தில், இந்த உலகுக்கு அப்பாற்பட்ட ஒரு தரவுத்தொகுப்பைப் பயன்படுத்தி ML மாதிரியைப் பயிற்றுவிப்பீர்கள்: _கடந்த நூற்றாண்டில் காணப்பட்ட UFO-க்கள்_, NUFORC தரவுத்தளத்திலிருந்து பெறப்பட்டது.

நீங்கள் கற்றுக்கொள்வது:

- பயிற்றுவிக்கப்பட்ட மாதிரியை 'pickle' செய்வது எப்படி
- Flask பயன்பாட்டில் அந்த மாதிரியைப் பயன்படுத்துவது எப்படி

தரவைச் சுத்தம் செய்யவும் மாதிரியைப் பயிற்றுவிக்கவும் நோட்புக்குகளைத் தொடர்ந்து பயன்படுத்துவோம். ஆனால், மாதிரியை 'நிஜ உலகில்'—அதாவது வலைப் பயன்பாட்டில்—பயன்படுத்துவதை ஆராய்வதன் மூலம் இந்தச் செயல்முறையை இன்னும் ஒரு படி முன்னெடுத்துச் செல்லலாம்.

இதைச் செய்ய, Flask-ஐப் பயன்படுத்தி வலைப் பயன்பாட்டை உருவாக்க வேண்டும்.

## [பாடத்திற்கு முந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## பயன்பாட்டை உருவாக்குதல்

இயந்திரக் கற்றல் மாதிரிகளைப் பயன்படுத்தும் வலைப் பயன்பாடுகளை உருவாக்கப் பல வழிகள் உள்ளன. உங்கள் வலைக் கட்டமைப்பு, உங்கள் மாதிரி பயிற்றுவிக்கப்படும் முறையைப் பாதிக்கக்கூடும். தரவு அறிவியல் குழு ஒரு மாதிரியைப் பயிற்றுவித்துள்ள நிறுவனத்தில் நீங்கள் பணிபுரிகிறீர்கள் என்றும், அதை ஒரு பயன்பாட்டில் பயன்படுத்துமாறு அவர்கள் உங்களிடம் கூறுகிறார்கள் என்றும் கற்பனை செய்யுங்கள்.

### கருத்தில் கொள்ள வேண்டியவை

நீங்கள் கேட்க வேண்டிய பல கேள்விகள் உள்ளன:

- **இது வலைப் பயன்பாடா அல்லது மொபைல் பயன்பாடா?** நீங்கள் மொபைல் பயன்பாட்டை உருவாக்கினால் அல்லது IoT சூழலில் மாதிரியைப் பயன்படுத்த வேண்டுமெனில், இதைப் பயன்படுத்தலாம் [TensorFlow Lite](https://www.tensorflow.org/lite/) மேலும் Android அல்லது iOS பயன்பாட்டில் மாதிரியைப் பயன்படுத்தலாம்.
- **மாதிரி எங்கே இருக்கும்?** மேகக்கணியிலா அல்லது உள்ளூரிலா?
- **இணையமில்லா ஆதரவு.** பயன்பாடு இணையமில்லாமலும் செயல்பட வேண்டுமா?
- **மாதிரியைப் பயிற்றுவிக்க எந்தத் தொழில்நுட்பம் பயன்படுத்தப்பட்டது?** தேர்ந்தெடுக்கப்பட்ட தொழில்நுட்பம், நீங்கள் பயன்படுத்த வேண்டிய கருவிகளைப் பாதிக்கக்கூடும்.
    - **TensorFlow-ஐப் பயன்படுத்துதல்.** எடுத்துக்காட்டாக, TensorFlow-ஐப் பயன்படுத்தி மாதிரியைப் பயிற்றுவித்தால், அந்தச் சூழலமைப்பு TensorFlow மாதிரியை வலைப் பயன்பாட்டில் பயன்படுத்துவதற்காக மாற்றும் வசதியை வழங்குகிறது; இதற்குப் பயன்படுத்துவது [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch-ஐப் பயன்படுத்துதல்.** போன்ற நூலகத்தைப் பயன்படுத்தி மாதிரியை உருவாக்கினால் [PyTorch](https://pytorch.org/), அதை ஏற்றுமதி செய்யும் விருப்பம் உங்களுக்கு உள்ளது [ONNX](https://onnx.ai/) (Open Neural Network Exchange) வடிவத்தில், அதைப் பயன்படுத்தக்கூடிய JavaScript வலைப் பயன்பாடுகளுக்காக [Onnx Runtime](https://www.onnxruntime.ai/). இந்த விருப்பம், Scikit-learn மூலம் பயிற்றுவிக்கப்பட்ட மாதிரிக்கான எதிர்காலப் பாடத்தில் ஆராயப்படும்.
    - **Lobe.ai அல்லது Azure Custom Vision-ஐப் பயன்படுத்துதல்.** நீங்கள் ML SaaS (சேவையாக மென்பொருள்) போன்ற அமைப்பைப் [Lobe.ai](https://lobe.ai/) அல்லது [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) போன்றவற்றைப் பயன்படுத்தி மாதிரியைப் பயிற்றுவித்தால், இந்த வகை மென்பொருள் பல தளங்களுக்காக மாதிரியை ஏற்றுமதி செய்யும் வழிகளை வழங்குகிறது. உங்கள் இணையப் பயன்பாடு மேகக்கணியில் வினவக்கூடிய தனிப்பயன் API-ஐ உருவாக்குவதும் இதில் அடங்கும்.

மாதிரியையே வலை உலாவியில் பயிற்றுவிக்கக்கூடிய முழுமையான Flask வலைப் பயன்பாட்டையும் உருவாக்கலாம். JavaScript சூழலில் TensorFlow.js-ஐப் பயன்படுத்தியும் இதைச் செய்யலாம்.

நமது நோக்கத்திற்காக, Python-அடிப்படையிலான நோட்புக்குகளைப் பயன்படுத்தி வந்துள்ளதால், அத்தகைய நோட்புக்கிலிருந்து பயிற்றுவிக்கப்பட்ட மாதிரியை Python-இல் உருவாக்கப்பட்ட வலைப் பயன்பாடு வாசிக்கக்கூடிய வடிவத்திற்கு ஏற்றுமதி செய்ய வேண்டிய படிகளை ஆராய்வோம்.

## கருவி

இந்தப் பணிக்கு, Python-இல் இயங்கும் Flask மற்றும் Pickle ஆகிய இரண்டு கருவிகள் தேவை.

✅ என்ன [Flask](https://palletsprojects.com/p/flask/)? இதை உருவாக்கியவர்கள் 'மைக்ரோ-ஃபிரேம்வொர்க்' என்று வரையறுக்கும் Flask, Python மற்றும் டெம்ப்ளேட்டிங் இயந்திரத்தைப் பயன்படுத்தி வலைப்பக்கங்களை உருவாக்குவதற்கான அடிப்படை வலைக் கட்டமைப்பு அம்சங்களை வழங்குகிறது. Flask மூலம் உருவாக்கிப் பழக, இதைப் பாருங்கள் [இந்த Learn தொகுதி](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) .

✅ என்ன [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 என்பது Python பொருள் கட்டமைப்பைத் தொடர் வடிவமாகவும், தொடர் வடிவத்திலிருந்து மீண்டும் பொருளாகவும் மாற்றும் Python தொகுதி. ஒரு மாதிரியை 'pickle' செய்யும்போது, அதை வலையில் பயன்படுத்த அதன் கட்டமைப்பைத் தொடர் வடிவமாக மாற்றுகிறீர்கள் அல்லது எளிமைப்படுத்துகிறீர்கள். கவனம்: pickle இயல்பிலேயே பாதுகாப்பானதல்ல. எனவே ஒரு கோப்பை 'un-pickle' செய்யுமாறு கேட்டால் கவனமாக இருங்கள். pickle செய்யப்பட்ட கோப்பின் பின்னொட்டு `.pkl`.

## பயிற்சி - உங்கள் தரவைச் சுத்தம் செய்யுங்கள்

இந்தப் பாடத்தில், சேகரிக்கப்பட்ட 80,000 UFO பார்வைத் தரவுகளைப் பயன்படுத்துவீர்கள்; அவை பெறப்பட்டவை [NUFORC](https://nuforc.org) (தேசிய UFO தகவல் மையம்)இலிருந்து. இந்தத் தரவில் UFO பார்வைகள் குறித்த சுவாரஸ்யமான விளக்கங்கள் உள்ளன. எடுத்துக்காட்டாக:

- **நீண்ட விளக்க எடுத்துக்காட்டு.** "இரவில் புல்வெளியில் ஒளிக்கற்றை ஒன்று பிரகாசிக்கிறது; அதிலிருந்து ஒருவர் தோன்றி, Texas Instruments வாகன நிறுத்துமிடத்தை நோக்கி ஓடுகிறார்".
- **குறுகிய விளக்க எடுத்துக்காட்டு.** "விளக்குகள் எங்களைத் துரத்தின".

இந்த [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) விரிதாளில் பின்வருவன தொடர்பான நெடுவரிசைகள் உள்ளன: `city`, `state` மற்றும் `country` பார்வை நிகழ்ந்த இடம், பொருளின் `shape` மற்றும் அதன் `latitude` மற்றும் `longitude`.

இந்தப் பாடத்தில் உள்ள வெற்றிடமான [நோட்புக்கில்](notebook.ipynb) சேர்க்கப்பட்டுள்ளது:

1. இறக்குமதி செய்யுங்கள் `pandas`, `matplotlib`, மேலும் `numpy` முந்தைய பாடங்களில் செய்ததைப் போலவே, ufos விரிதாளை இறக்குமதி செய்யுங்கள். மாதிரித் தரவுத்தொகுப்பைப் பார்க்கலாம்:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos தரவைப் புதிய தலைப்புகளுடன் ஒரு சிறிய DataFrame-ஆக மாற்றுங்கள். இதில் உள்ள தனித்துவமான மதிப்புகளைப் பாருங்கள் `Country` புலம்.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. இப்போது, விடுபட்ட மதிப்புகள் உள்ள வரிசைகளை நீக்கி, 1 முதல் 60 வினாடிகளுக்குள் நிகழ்ந்த பார்வைகளை மட்டுமே இறக்குமதி செய்வதன் மூலம் கையாள வேண்டிய தரவின் அளவைக் குறைக்கலாம்:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn-இன் `LabelEncoder` நூலகத்தை இறக்குமதி செய்து, நாடுகளுக்கான உரை மதிப்புகளை எண்களாக மாற்றுங்கள்:

    ✅ LabelEncoder தரவை அகரவரிசைப்படி குறியீடாக்குகிறது

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    உங்கள் தரவு இவ்வாறு இருக்க வேண்டும்:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## பயிற்சி - உங்கள் மாதிரியை உருவாக்குங்கள்

இப்போது, தரவைப் பயிற்சி மற்றும் சோதனைக் குழுக்களாகப் பிரித்து மாதிரியைப் பயிற்றுவிக்கத் தயாராகலாம்.

1. பயிற்றுவிக்க விரும்பும் மூன்று அம்சங்களை X வெக்டராகத் தேர்ந்தெடுங்கள்; y வெக்டராக இருப்பது `Country`. உள்ளீடாக வழங்கி `Seconds`, `Latitude` மற்றும் `Longitude` ஒரு நாட்டின் ID-ஐப் பெற முடியும் வகையில் இருக்க வேண்டும்.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. லாஜிஸ்டிக் பின்னடைவைப் பயன்படுத்தி உங்கள் மாதிரியைப் பயிற்றுவியுங்கள்:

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

துல்லியம் மோசமாக இல்லை **(சுமார் 95%)**, எதிர்பார்த்தபடியே, ஏனெனில் `Country` மற்றும் `Latitude/Longitude` ஒன்றுடன் ஒன்று தொடர்புடையவை.

நீங்கள் உருவாக்கிய மாதிரி மிகவும் புதுமையானதல்ல; ஏனெனில், இதிலிருந்து ஒரு `Country` ஐ அதன் `Latitude` மற்றும் `Longitude`ஆகியவற்றைப் பயன்படுத்தி ஊகிக்க முடியும். இருப்பினும், நீங்களே சுத்தம் செய்து ஏற்றுமதி செய்த மூலத் தரவிலிருந்து மாதிரியைப் பயிற்றுவித்து, பின்னர் அந்த மாதிரியை வலைப் பயன்பாட்டில் பயன்படுத்திப் பார்ப்பது நல்ல பயிற்சியாகும்.

## பயிற்சி - உங்கள் மாதிரியை 'pickle' செய்யுங்கள்

இப்போது உங்கள் மாதிரியை _pickle_ செய்யும் நேரம்! சில வரிக் குறியீட்டில் இதைச் செய்யலாம். அது _pickle செய்யப்பட்டதும்,_, pickle செய்யப்பட்ட உங்கள் மாதிரியை ஏற்றி, வினாடிகள், அட்சரேகை மற்றும் தீர்க்கரேகைக்கான மதிப்புகளைக் கொண்ட மாதிரித் தரவு வரிசையுடன் சோதித்துப் பாருங்கள்

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

மாதிரி திருப்பித் தருவது **'3'**, இது UK-க்கான நாட்டுக் குறியீடு. ஆச்சரியம்! 👽! 👽

நீங்களே உருவாக்கிய அல்லது நம்பகமான மூலத்திலிருந்து பெற்ற pickle கோப்பை மட்டுமே ஏற்றுங்கள்: pickle கோப்பை ஏற்றுவது Python குறியீட்டை இயக்கக்கூடும். நூலகப் பதிப்புகள் பொருந்துவதற்காக, Flask-க்குப் பயன்படுத்தும் அதே Python சூழலில் மாதிரியைப் பயிற்றுவித்து சேமியுங்கள்.

> **உள்ளூரில் கற்றுக்கொள்வதற்கான எடுத்துக்காட்டாக மட்டுமே இதைப் பயன்படுத்துங்கள்.** பயன்பாடு அமைக்கிறது `debug=False`, ஆனால் Flask-இன் உள்ளமைந்த மேம்பாட்டுச் சேவையகம் உள்ளூர்ப் பயிற்சிக்காக மட்டுமே வடிவமைக்கப்பட்டது; உற்பத்திப் பயன்பாட்டிற்காக அல்ல. இதை ஒரு பொது சேவையாக வெளிப்படுத்தாதீர்கள். பயன்பாட்டை வெளியிடுவதற்கு, பின்வரும் வழிகாட்டுதலைப் பின்பற்றுங்கள் [Flask-இன் உற்பத்திப் பயன்பாட்டு வழிகாட்டுதல்](https://flask.palletsprojects.com/en/stable/deploying/).

## பயிற்சி - Flask பயன்பாட்டை உருவாக்குங்கள்

இப்போது உங்கள் மாதிரியை அழைத்து ஒத்த முடிவுகளைத் தரும் Flask பயன்பாட்டை உருவாக்கலாம்; ஆனால் அதை இன்னும் பார்வைக்கு அழகான முறையில் செய்யலாம்.

1. முதலில், இந்தப் பெயரில் ஒரு கோப்புறையை உருவாக்குங்கள் **web-app** இந்தக் கோப்புக்கு அருகில் _notebook.ipynb_ உங்கள் _ufo-model.pkl_ கோப்பு இருக்கும்

1. அந்தக் கோப்புறையில் மேலும் மூன்று கோப்புறைகளை உருவாக்குங்கள்: **static**, இதனுள் ஒரு கோப்புறை **css** இருக்கும்; மேலும் **templates**. இப்போது பின்வரும் கோப்புகளும் கோப்பகங்களும் இருக்க வேண்டும்:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ முடிக்கப்பட்ட பயன்பாட்டைப் பார்க்க தீர்வுக் கோப்புறையைப் பாருங்கள்

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. உருவாக்க வேண்டிய முதல் கோப்பு _web-app_ கோப்புறையில் **requirements.txt** கோப்பு. JavaScript பயன்பாட்டில் உள்ள _package.json_ கோப்பைப் போலவே, பயன்பாட்டிற்குத் தேவையான சார்புகளை இந்தக் கோப்பு பட்டியலிடுகிறது. இதில் **requirements.txt** பின்வரும் வரிகளைச் சேருங்கள்:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. இப்போது, இந்தக் கோப்பை இயக்க _web-app_:

    ```bash
    cd web-app
    ```

1. கோப்புறைக்குச் சென்று, முனையத்தில் தட்டச்சு செய்யுங்கள் `pip install`, இதில் பட்டியலிடப்பட்டுள்ள நூலகங்களை நிறுவ _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. இப்போது, பயன்பாட்டை முடிக்க மேலும் மூன்று கோப்புகளை உருவாக்கத் தயாராகிவிட்டீர்கள்:

    1. உருவாக்குங்கள் **app.py** மூலக் கோப்புறையில்.
    2. உருவாக்குங்கள் **index.html** இந்த _templates_ கோப்பகத்தில்.
    3. உருவாக்குங்கள் **styles.css** இந்த _static/css_ கோப்பகத்தில்.

1. சில பாணிகளைச் சேர்த்து _styles.css_ கோப்பை உருவாக்குங்கள்:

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

1. அடுத்து, _index.html_ கோப்பை உருவாக்குங்கள்:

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

    இந்தக் கோப்பிலுள்ள டெம்ப்ளேட்டிங்கைப் பாருங்கள். கணிப்பு உரை போன்ற, பயன்பாடு வழங்கும் மாறிகளுக்கான 'மீசை' தொடரியலைக் கவனியுங்கள்: `{{}}`. மேலும், கணிப்பை `/predict` வழித்தடத்திற்கு அனுப்பும் படிவமும் உள்ளது.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. இதில் `app.py` சேர்க்கவும்:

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

    > 💡 குறிப்பு: இந்த எடுத்துக்காட்டில் பிழைத்திருத்தப் பயன்முறையை முடக்கி வைத்திருங்கள். Flask-இன் உள்ளமைந்த சேவையகம் உள்ளூரில் கற்றுக்கொள்வதற்கானது; உற்பத்திப் பயன்பாட்டை வழங்குவதற்கானதல்ல.

நீங்கள் இயக்கினால் `python app.py` அல்லது `python3 app.py` - உங்கள் வலைச் சேவையகம் உள்ளூரில் தொடங்கும். பின்னர், UFO-க்கள் எங்கெல்லாம் காணப்பட்டன என்ற உங்கள் முக்கியமான கேள்விக்கான பதிலைப் பெற ஒரு சிறிய படிவத்தை நிரப்பலாம்!

அதைச் செய்வதற்கு முன், இதன் பகுதிகளைப் பாருங்கள் `app.py`:

1. முதலில், சார்புகள் ஏற்றப்பட்டு பயன்பாடு தொடங்குகிறது.
1. பிறகு, மாதிரி இறக்குமதி செய்யப்படுகிறது.
1. அதன்பின், முகப்புப் பக்க வழித்தடத்தில் index.html வழங்கப்படுகிறது.

இந்த `/predict` வழித்தடத்தில் படிவம் அனுப்பப்படும்போது பல செயல்கள் நடைபெறுகின்றன:

1. ஒவ்வொரு பெயரிடப்பட்ட புலத்திற்கும் படிவத்தில் சரியாக ஒரு மதிப்பு உள்ளதா என்பதை பயன்பாடு சரிபார்க்கிறது. பயிற்சித் தரவுடன் பொருந்துமாறு வினாடிகள் 1 முதல் 60 வரை இருக்க வேண்டும்; அட்சரேகை -90 முதல் 90 டிகிரி வரையிலும், தீர்க்கரேகை -180 முதல் 180 டிகிரி வரையிலும் இருக்க வேண்டும். தசம மதிப்புகளும் ஏற்கப்படும். விடுபட்ட, கூடுதல், மீண்டும் இடம்பெறும், எண் அல்லாத, வரையறுக்கப்படாத அல்லது வரம்புக்கு வெளியேயுள்ள மதிப்புகள் இருந்தால், விளக்கத்துடன் படிவம் திருப்பி அனுப்பப்பட்டு HTTP நிலை `400` (தவறான கோரிக்கை).
1. சரியான மதிப்புகள், பயிற்சித் தரவிலுள்ள அதே நெடுவரிசைப் பெயர்களையும் வரிசையையும் கொண்ட ஒற்றை வரி DataFrame-இல் வைக்கப்படுகின்றன: `Seconds`, `Latitude`, `Longitude`. படிவத்தில் சமர்ப்பிக்கப்பட்ட வரிசை, அம்சங்களின் பொருளை மாற்றாது.
2. நாம் காட்ட விரும்பும் நாடுகளின் கணிக்கப்பட்ட நாட்டுக் குறியீடுகள் மீண்டும் வாசிக்கக்கூடிய உரையாக மாற்றப்பட்டு, டெம்ப்ளேட்டில் வழங்குவதற்காக index.html-க்கு அனுப்பப்படுகின்றன.

Flask மற்றும் pickle செய்யப்பட்ட மாதிரியைப் பயன்படுத்தும் இந்த முறை ஒப்பீட்டளவில் எளிமையானது. கணிப்பைப் பெற மாதிரிக்கு அனுப்ப வேண்டிய தரவின் வடிவம் என்ன என்பதைப் புரிந்துகொள்வதே கடினமான பகுதி. அது மாதிரி எவ்வாறு பயிற்றுவிக்கப்பட்டது என்பதைப் பொறுத்தது. இந்த மாதிரியில், கணிப்பைப் பெற மூன்று தரவுப் புள்ளிகளை உள்ளீடாக வழங்க வேண்டும்.

முடிக்கப்பட்ட எடுத்துக்காட்டைச் சோதிக்க, இந்தப் பாடக் கோப்பகத்திலிருந்து இயக்குங்கள் `python -m unittest discover -s solution/web-app -p test_app.py -v` சோதனைகள், தீர்வு நோட்புக்கின் Python செல்களைத் தற்காலிக நகலில் இயக்கி, அதற்கென ஒரு மாதிரியை உருவாக்குகின்றன. மேலும், சரியான கணிப்புகள், புல வரிசை, தவறான உள்ளீடுகள், மாதிரியின் இருப்பிடம் மற்றும் பிழைத்திருத்த அமைப்பு ஆகியவற்றைச் சரிபார்க்கின்றன. அவை உங்கள் மாதிரியையோ நோட்புக்கையோ மேலெழுதாது.

தொழில்முறைச் சூழலில், மாதிரியைப் பயிற்றுவிப்பவர்களுக்கும் அதை வலை அல்லது மொபைல் பயன்பாட்டில் பயன்படுத்துபவர்களுக்கும் இடையே நல்ல தகவல்தொடர்பு எவ்வளவு அவசியம் என்பதைப் புரிந்துகொள்ளலாம். நமது நிகழ்வில், அந்த ஒரே நபர் நீங்கள்தான்!

---

## 🚀 சவால்

நோட்புக்கில் பணிபுரிந்து, பின்னர் மாதிரியை Flask செயலியில் இறக்குமதி செய்வதற்குப் பதிலாக, மாதிரியை நேரடியாக Flask செயலிக்குள்ளேயே பயிற்றுவிக்கலாம்! உங்கள் தரவு சுத்தப்படுத்தப்பட்ட பிறகு, செயலிக்குள்ளிருந்தே மாதிரியைப் பயிற்றுவிக்க, நோட்புக்கில் உள்ள Python குறியீட்டை மாற்றி, எனப்படும் வழித்தடத்தில் இயக்கிப் பாருங்கள் `train`. இந்த முறையைப் பின்பற்றுவதன் நன்மைகள் மற்றும் தீமைகள் என்ன?

## [விரிவுரைக்குப் பிந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## மறுபார்வை மற்றும் சுயபயிற்சி

ML மாதிரிகளைப் பயன்படுத்தும் வலைச் செயலியை உருவாக்கப் பல வழிகள் உள்ளன. இயந்திரக் கற்றலைப் பயன்படுத்தும் வலைச் செயலியை உருவாக்க JavaScript அல்லது Python-ஐ எவ்வாறு பயன்படுத்தலாம் என்பதைப் பட்டியலிடுங்கள். கட்டமைப்பைப் பற்றிச் சிந்தியுங்கள்: மாதிரி செயலியிலேயே இருக்க வேண்டுமா அல்லது கிளவுடில் இருக்க வேண்டுமா? கிளவுடில் இருந்தால், அதை எவ்வாறு அணுகுவீர்கள்? இயந்திரக் கற்றலைப் பயன்படுத்தும் வலைத் தீர்வுக்கான கட்டமைப்பு மாதிரியை வரைந்து காட்டுங்கள்.

## பணி

[வேறொரு மாதிரியை முயற்சிக்கவும்](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**மறுப்பு**:
இந்த ஆவணம் AI மொழிபெயர்ப்பு சேவை [Co-op Translator](https://github.com/Azure/co-op-translator) பயன்படுத்தி மொழிபெயர்க்கப்பட்டுள்ளது. நாங்கள் துல்லியத்திற்காக முயற்சி செய்துள்ளோம், ஆனால் தானாக செய்யப்படும் மொழிபெயர்ப்புகளில் பிழைகள் அல்லது தவறுகள் இருக்கலாம் என்பதை கவனத்தில் கொள்ளவும். அசல் ஆவணம் அதன் தாய்மொழியில் அதிகாரப்பூர்வ ஆதாரமாக கருதப்பட வேண்டும். முக்கியமான தகவல்களுக்கு, தொழில்நுட்பமான மனித மொழிபெயர்ப்பு பரிந்துரைக்கப்படுகிறது. இந்த மொழிபெயர்ப்பைப் பயன்படுத்துவதால் ஏற்படும் எந்த தவறான புரிதல்கள் அல்லது தவறான விளக்கத்திற்கும் நாங்கள் பொறுப்பில்வில்லை.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->