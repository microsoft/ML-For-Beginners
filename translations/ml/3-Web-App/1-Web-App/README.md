# ഒരു ML മോഡൽ ഉപയോഗിക്കാൻ വെബ് ആപ്പ് നിർമ്മിക്കുക

ഈ പാഠത്തിൽ, മറ്റൊരു ലോകത്തുനിന്നുള്ള ഒരു ഡാറ്റാ സെറ്റിൽ നിങ്ങൾ ML മോഡൽ പരിശീലിപ്പിക്കും: _കഴിഞ്ഞ ഒരു നൂറ്റാണ്ടിലെ UFO ദർശനങ്ങൾ_, NUFORC-ന്റെ ഡാറ്റാബേസിൽ നിന്ന് ശേഖരിച്ചത്.

നിങ്ങൾ പഠിക്കുക:

- പരിശീലിപ്പിച്ച ഒരു മോഡലിനെ എങ്ങനെ 'pickle' ചെയ്യാം
- Flask ആപ്പിൽ ആ മോഡൽ എങ്ങനെ ഉപയോഗിക്കാം

ഡാറ്റ വൃത്തിയാക്കാനും മോഡൽ പരിശീലിപ്പിക്കാനും നോട്ട്ബുക്കുകൾ ഉപയോഗിക്കുന്നത് തുടരും. എന്നാൽ ഒരു മോഡലിനെ വെബ് ആപ്പിൽ ഉപയോഗിക്കുന്നതുപോലെ, യഥാർഥ സാഹചര്യത്തിൽ ഉപയോഗിക്കുന്നതിനെക്കുറിച്ച് അന്വേഷിച്ച് ഈ പ്രക്രിയ ഒരു പടി കൂടി മുന്നോട്ടുകൊണ്ടുപോകാം.

ഇതിനായി Flask ഉപയോഗിച്ച് ഒരു വെബ് ആപ്പ് നിർമ്മിക്കണം.

## [പാഠത്തിനു മുമ്പുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## ഒരു ആപ്പ് നിർമ്മിക്കൽ

മെഷീൻ ലേണിങ് മോഡലുകൾ ഉപയോഗിക്കുന്ന വെബ് ആപ്പുകൾ നിർമ്മിക്കാൻ പല മാർഗങ്ങളുണ്ട്. നിങ്ങളുടെ വെബ് ആർക്കിടെക്ചർ മോഡൽ പരിശീലിപ്പിക്കുന്ന രീതിയെ സ്വാധീനിച്ചേക്കാം. ഒരു ബിസിനസിൽ ഡാറ്റാ സയൻസ് സംഘം പരിശീലിപ്പിച്ച മോഡൽ ഒരു ആപ്പിൽ ഉപയോഗിക്കാൻ നിങ്ങൾക്ക് നൽകുന്നു എന്ന് കരുതുക.

### പരിഗണിക്കേണ്ട കാര്യങ്ങൾ

നിങ്ങൾ ചോദിക്കേണ്ട നിരവധി ചോദ്യങ്ങളുണ്ട്:

- **ഇത് വെബ് ആപ്പാണോ മൊബൈൽ ആപ്പാണോ?** നിങ്ങൾ ഒരു മൊബൈൽ ആപ്പ് നിർമ്മിക്കുകയാണെങ്കിൽ, അല്ലെങ്കിൽ IoT സാഹചര്യത്തിൽ മോഡൽ ഉപയോഗിക്കേണ്ടതുണ്ടെങ്കിൽ, നിങ്ങൾക്ക് [TensorFlow Lite](https://www.tensorflow.org/lite/) ഉപയോഗിച്ച് Android അല്ലെങ്കിൽ iOS ആപ്പിൽ മോഡൽ ഉപയോഗിക്കാം.
- **മോഡൽ എവിടെയായിരിക്കും?** ക്ലൗഡിലോ പ്രാദേശികമായോ?
- **ഓഫ്‌ലൈൻ പിന്തുണ.** ആപ്പ് ഓഫ്‌ലൈനിലും പ്രവർത്തിക്കേണ്ടതുണ്ടോ?
- **മോഡൽ പരിശീലിപ്പിക്കാൻ ഏത് സാങ്കേതികവിദ്യയാണ് ഉപയോഗിച്ചത്?** തിരഞ്ഞെടുത്ത സാങ്കേതികവിദ്യ നിങ്ങൾ ഉപയോഗിക്കേണ്ട ഉപകരണങ്ങളെ സ്വാധീനിച്ചേക്കാം.
    - **TensorFlow ഉപയോഗിക്കൽ.** ഉദാഹരണത്തിന്, TensorFlow ഉപയോഗിച്ച് ഒരു മോഡൽ പരിശീലിപ്പിക്കുകയാണെങ്കിൽ, വെബ് ആപ്പിൽ ഉപയോഗിക്കുന്നതിനായി TensorFlow മോഡലിനെ പരിവർത്തനം ചെയ്യാനുള്ള സൗകര്യം ആ ഇക്കോസിസ്റ്റം നൽകുന്നു. ഇതിനായി [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch ഉപയോഗിക്കൽ.** പോലുള്ള ഒരു ലൈബ്രറി ഉപയോഗിച്ച് മോഡൽ നിർമ്മിക്കുകയാണെങ്കിൽ [PyTorch](https://pytorch.org/)ഉപയോഗിച്ച്, അത് [ONNX](https://onnx.ai/) (Open Neural Network Exchange) ഫോർമാറ്റിലേക്ക് കയറ്റുമതി ചെയ്ത്, [Onnx Runtime](https://www.onnxruntime.ai/)ഉപയോഗിക്കാനാകുന്ന JavaScript വെബ് ആപ്പുകളിൽ ഉപയോഗിക്കാം. Scikit-learn ഉപയോഗിച്ച് പരിശീലിപ്പിച്ച മോഡലിനായി ഈ മാർഗം ഭാവിയിലെ ഒരു പാഠത്തിൽ പരിശോധിക്കും.
    - **Lobe.ai അല്ലെങ്കിൽ Azure Custom Vision ഉപയോഗിക്കൽ.** നിങ്ങൾ ഒരു ML SaaS (സേവനമെന്ന നിലയിൽ സോഫ്റ്റ്‌വെയർ) സംവിധാനം ഉപയോഗിക്കുന്നുണ്ടെങ്കിൽ, ഉദാഹരണത്തിന് [Lobe.ai](https://lobe.ai/) അല്ലെങ്കിൽ [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) ഉപയോഗിച്ച് മോഡൽ പരിശീലിപ്പിക്കുമ്പോൾ, ഈ തരത്തിലുള്ള സോഫ്റ്റ്‌വെയർ പല പ്ലാറ്റ്‌ഫോമുകൾക്കായി മോഡൽ കയറ്റുമതി ചെയ്യാനുള്ള മാർഗങ്ങൾ നൽകുന്നു. നിങ്ങളുടെ ഓൺലൈൻ ആപ്പിന് ക്ലൗഡിൽ ചോദ്യം ചെയ്യാവുന്ന പ്രത്യേക API നിർമ്മിക്കുന്നതും ഇതിൽ ഉൾപ്പെടുന്നു.

വെബ് ബ്രൗസറിൽ തന്നെ മോഡൽ പരിശീലിപ്പിക്കാൻ കഴിയുന്ന ഒരു പൂർണ Flask വെബ് ആപ്പും നിങ്ങൾക്ക് നിർമ്മിക്കാം. JavaScript സാഹചര്യത്തിൽ TensorFlow.js ഉപയോഗിച്ചും ഇത് ചെയ്യാം.

നമ്മൾ Python അധിഷ്ഠിത നോട്ട്ബുക്കുകളിൽ പ്രവർത്തിച്ചിട്ടുള്ളതിനാൽ, അത്തരം നോട്ട്ബുക്കിൽ നിന്ന് പരിശീലിപ്പിച്ച മോഡൽ Python ഉപയോഗിച്ച് നിർമ്മിച്ച വെബ് ആപ്പിന് വായിക്കാവുന്ന ഫോർമാറ്റിലേക്ക് കയറ്റുമതി ചെയ്യാനുള്ള ഘട്ടങ്ങൾ പരിശോധിക്കാം.

## ഉപകരണങ്ങൾ

ഈ പ്രവർത്തനത്തിന് Python-ൽ പ്രവർത്തിക്കുന്ന Flask, Pickle എന്നീ രണ്ട് ഉപകരണങ്ങൾ ആവശ്യമാണ്.

✅ എന്താണ് [Flask](https://palletsprojects.com/p/flask/)? ഇതിന്റെ സ്രഷ്ടാക്കൾ 'മൈക്രോ-ഫ്രെയിംവർക്ക്' എന്ന് വിശേഷിപ്പിക്കുന്ന Flask, Python-ഉം ഒരു ടെംപ്ലേറ്റിങ് എഞ്ചിനും ഉപയോഗിച്ച് വെബ് പേജുകൾ നിർമ്മിക്കാനുള്ള വെബ് ഫ്രെയിംവർക്കുകളുടെ അടിസ്ഥാന സവിശേഷതകൾ നൽകുന്നു. പരിശോധിക്കുക [ഈ Learn മൊഡ്യൂൾ](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) Flask ഉപയോഗിച്ച് നിർമ്മിക്കുന്നത് പരിശീലിക്കാൻ.

✅ എന്താണ് [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 എന്നത് Python ഒബ്‌ജക്റ്റ് ഘടനയെ സീരിയലൈസ് ചെയ്യാനും ഡി-സീരിയലൈസ് ചെയ്യാനും ഉപയോഗിക്കുന്ന Python മൊഡ്യൂളാണ്. ഒരു മോഡലിനെ 'pickle' ചെയ്യുമ്പോൾ, വെബിൽ ഉപയോഗിക്കുന്നതിനായി അതിന്റെ ഘടന സീരിയലൈസ് ചെയ്യുകയോ പരത്തുകയോ ചെയ്യുന്നു. ശ്രദ്ധിക്കുക: pickle സ്വതവേ സുരക്ഷിതമല്ല; അതിനാൽ ഒരു ഫയൽ 'un-pickle' ചെയ്യാൻ ആവശ്യപ്പെട്ടാൽ ജാഗ്രത പാലിക്കുക. pickle ചെയ്ത ഫയലിന്റെ വിപുലീകരണം `.pkl`.

## വ്യായാമം - നിങ്ങളുടെ ഡാറ്റ വൃത്തിയാക്കുക

ഈ പാഠത്തിൽ, ശേഖരിച്ചത് 80,000 UFO ദർശനങ്ങളിൽ നിന്നുള്ള ഡാറ്റയാണ്. അവ റിപ്പോർട്ട് ചെയ്തത് [NUFORC](https://nuforc.org) (നാഷണൽ UFO റിപ്പോർട്ടിങ് സെന്റർ)ൽ നിന്നാണ്. ഈ ഡാറ്റയിൽ UFO ദർശനങ്ങളെക്കുറിച്ചുള്ള രസകരമായ വിവരണങ്ങളുണ്ട്. ഉദാഹരണത്തിന്:

- **നീളമുള്ള വിവരണത്തിന്റെ ഉദാഹരണം.** "രാത്രിയിൽ പുല്ലുനിറഞ്ഞ ഒരു മൈതാനത്ത് പ്രകാശകിരണത്തിൽ നിന്ന് ഒരാൾ പുറത്തുവരുന്നു; അയാൾ ടെക്സസ് ഇൻസ്ട്രുമെന്റ്സിന്റെ പാർക്കിങ് ലോട്ടിലേക്ക് ഓടുന്നു".
- **ചെറിയ വിവരണത്തിന്റെ ഉദാഹരണം.** "വെളിച്ചങ്ങൾ ഞങ്ങളെ പിന്തുടർന്നു".

ഈ [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) സ്‌പ്രെഡ്ഷീറ്റിൽ ഇതിനെക്കുറിച്ചുള്ള കോളങ്ങളുണ്ട്: `city`, `state` കൂടാതെ `country` ദർശനം നടന്ന സ്ഥലം, വസ്തുവിന്റെ `shape` അതിന്റെ `latitude` കൂടാതെ `longitude`.

ശൂന്യമായ [നോട്ട്ബുക്കിൽ](notebook.ipynb) ഈ പാഠത്തിൽ ഉൾപ്പെടുത്തിയിരിക്കുന്നത്:

1. import `pandas`, `matplotlib`കൂടാതെ `numpy` മുൻ പാഠങ്ങളിലെന്നപോലെ, ufos സ്‌പ്രെഡ്ഷീറ്റ് ഇറക്കുമതി ചെയ്യുക. ഒരു മാതൃകാ ഡാറ്റാ സെറ്റ് ഇവിടെ പരിശോധിക്കാം:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos ഡാറ്റയെ പുതുതായി പേരിട്ട കോളങ്ങളുള്ള ഒരു ചെറിയ ഡാറ്റാഫ്രെയിമാക്കി മാറ്റുക. ഇതിലെ തനതായ മൂല്യങ്ങൾ പരിശോധിക്കുക: `Country` ഫീൽഡ്.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. ഇനി, ശൂന്യമായ മൂല്യങ്ങളുള്ള വരികൾ നീക്കി, 1–60 സെക്കൻഡ് ദൈർഘ്യമുള്ള ദർശനങ്ങൾ മാത്രം ഇറക്കുമതി ചെയ്ത് കൈകാര്യം ചെയ്യേണ്ട ഡാറ്റയുടെ അളവ് കുറയ്ക്കാം:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn-ന്റെ `LabelEncoder` ലൈബ്രറി ഇറക്കുമതി ചെയ്ത് രാജ്യങ്ങളുടെ ടെക്സ്റ്റ് മൂല്യങ്ങളെ സംഖ്യകളാക്കി മാറ്റുക:

    ✅ LabelEncoder ഡാറ്റയെ അക്ഷരമാലാക്രമത്തിൽ എൻകോഡ് ചെയ്യുന്നു

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    നിങ്ങളുടെ ഡാറ്റ ഇങ്ങനെയായിരിക്കണം:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## വ്യായാമം - നിങ്ങളുടെ മോഡൽ നിർമ്മിക്കുക

ഡാറ്റയെ പരിശീലന-പരിശോധനാ വിഭാഗങ്ങളായി തിരിച്ച് മോഡൽ പരിശീലിപ്പിക്കാൻ ഇനി നിങ്ങൾക്ക് തയ്യാറെടുക്കാം.

1. പരിശീലനത്തിന് ഉപയോഗിക്കേണ്ട മൂന്ന് സവിശേഷതകൾ X വെക്ടറായി തിരഞ്ഞെടുക്കുക; y വെക്ടർ ഇതായിരിക്കും `Country`. ഇൻപുട്ടായി നൽകാൻ കഴിയേണ്ടത് `Seconds`, `Latitude` കൂടാതെ `Longitude` ആണ്; അങ്ങനെ തിരിച്ചുനൽകാൻ ഒരു രാജ്യത്തിന്റെ ID ലഭിക്കും.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. ലോജിസ്റ്റിക് റിഗ്രഷൻ ഉപയോഗിച്ച് നിങ്ങളുടെ മോഡൽ പരിശീലിപ്പിക്കുക:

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

കൃത്യത മോശമല്ല **(ഏകദേശം 95%)**, അതിശയിക്കാനില്ല, കാരണം `Country` കൂടാതെ `Latitude/Longitude` പരസ്പരം ബന്ധപ്പെട്ടിരിക്കുന്നു.

നിങ്ങൾ സൃഷ്ടിച്ച മോഡൽ വളരെ വിപ്ലവകരമല്ല; കാരണം നിങ്ങൾക്ക് ഒരു `Country` അതിന്റെ `Latitude` കൂടാതെ `Longitude`എന്നിവയിൽ നിന്ന് തന്നെ അനുമാനിക്കാനാകണം. എന്നിരുന്നാലും, നിങ്ങൾ വൃത്തിയാക്കി കയറ്റുമതി ചെയ്ത അസംസ്കൃത ഡാറ്റയിൽ നിന്ന് മോഡൽ പരിശീലിപ്പിച്ച്, തുടർന്ന് ആ മോഡൽ വെബ് ആപ്പിൽ ഉപയോഗിക്കുന്നത് പരിശീലിക്കാൻ ഇത് നല്ലൊരു വ്യായാമമാണ്.

## വ്യായാമം - നിങ്ങളുടെ മോഡലിനെ 'pickle' ചെയ്യുക

ഇനി സമയമായി _pickle_ നിങ്ങളുടെ മോഡലിനെ! ചില വരി കോഡുകൾ ഉപയോഗിച്ച് ഇത് ചെയ്യാം. അത് _pickle_, ചെയ്തുകഴിഞ്ഞാൽ, pickle ചെയ്ത മോഡൽ ലോഡ് ചെയ്ത് സെക്കൻഡുകൾ, അക്ഷാംശം, രേഖാംശം എന്നിവയുടെ മൂല്യങ്ങളുള്ള ഒരു മാതൃകാ ഡാറ്റാ അറേ ഉപയോഗിച്ച് പരിശോധിക്കുക.

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

മോഡൽ നൽകുന്ന ഫലം **'3'**, ഇത് UK-യുടെ രാജ്യ കോഡാണ്. വാവാ!! 👽

നിങ്ങൾ സ്വയം സൃഷ്ടിച്ചതോ വിശ്വസനീയമായ ഉറവിടത്തിൽ നിന്ന് ലഭിച്ചതോ ആയ pickle ഫയൽ മാത്രം ലോഡ് ചെയ്യുക: pickle ലോഡ് ചെയ്യുന്നത് Python കോഡ് പ്രവർത്തിപ്പിച്ചേക്കാം. ലൈബ്രറി പതിപ്പുകൾ പൊരുത്തപ്പെടുന്നതിനായി Flask-നായി ഉപയോഗിക്കുന്ന അതേ Python പരിതസ്ഥിതിയിൽ മോഡൽ പരിശീലിപ്പിച്ച് സേവ് ചെയ്യുക.

> **ഇത് പ്രാദേശിക പഠന ഡെമോ ആയി മാത്രം ഉപയോഗിക്കുക.** ആപ്പ് സജ്ജീകരിക്കുന്നത് `debug=False`ആണ്. എന്നാൽ Flask-യുടെ അന്തർനിർമ്മിത ഡെവലപ്‌മെന്റ് സെർവർ പ്രാദേശിക പരിശീലനത്തിനുള്ളതാണ്, പ്രൊഡക്ഷനുള്ളതല്ല. ഇത് പൊതുസേവനമായി തുറന്നുവെക്കരുത്; വിന്യസിക്കുമ്പോൾ [Flask-ന്റെ പ്രൊഡക്ഷൻ മാർഗനിർദേശം](https://flask.palletsprojects.com/en/stable/deploying/).

## വ്യായാമം - Flask ആപ്പ് നിർമ്മിക്കുക

ഇനി നിങ്ങളുടെ മോഡലിനെ വിളിച്ച് സമാന ഫലങ്ങൾ കൂടുതൽ കാഴ്ചയ്ക്ക് ആകർഷകമായ രീതിയിൽ നൽകുന്ന Flask ആപ്പ് നിർമ്മിക്കാം.

1. എന്ന പേരിൽ ഒരു ഫോൾഡർ സൃഷ്ടിച്ചുകൊണ്ട് തുടങ്ങുക **web-app** ഇതിന് അടുത്തായി _notebook.ipynb_ നിങ്ങളുടെ _ufo-model.pkl_ ഫയൽ ഉള്ള ഫയൽ.

1. ആ ഫോൾഡറിൽ മൂന്ന് ഫോൾഡറുകൾ കൂടി സൃഷ്ടിക്കുക: **static**, ഒരു ഫോൾഡറോടുകൂടി **css** അതിന്റെ ഉള്ളിൽ, കൂടാതെ **templates**. ഇപ്പോൾ നിങ്ങൾക്ക് ഇനിപ്പറയുന്ന ഫയലുകളും ഡയറക്ടറികളും ഉണ്ടായിരിക്കണം:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ പൂർത്തിയായ ആപ്പിന്റെ രൂപം കാണാൻ പരിഹാര ഫോൾഡർ പരിശോധിക്കുക

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. ഇതിൽ സൃഷ്ടിക്കേണ്ട ആദ്യ ഫയൽ _web-app_ ഫോൾഡറിലെ ഫയൽ **requirements.txt** ആണ്. ഒരു JavaScript ആപ്പിലെ _package.json_ പോലെ, ആപ്പിന് ആവശ്യമായ ആശ്രിതത്വങ്ങൾ ഈ ഫയലിൽ പട്ടികപ്പെടുത്തുന്നു. ഇതിൽ **requirements.txt** വരികൾ ചേർക്കുക:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. ഇനി, ഇതിലേക്ക് പോയി ഈ ഫയൽ പ്രവർത്തിപ്പിക്കുക _web-app_:

    ```bash
    cd web-app
    ```

1. നിങ്ങളുടെ ടെർമിനലിൽ ടൈപ്പ് ചെയ്യുക `pip install`, ഇതിൽ പട്ടികപ്പെടുത്തിയിട്ടുള്ള ലൈബ്രറികൾ ഇൻസ്റ്റാൾ ചെയ്യാൻ _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. ഇനി ആപ്പ് പൂർത്തിയാക്കാൻ മൂന്ന് ഫയലുകൾ കൂടി സൃഷ്ടിക്കാം:

    1. സൃഷ്ടിക്കുക **app.py** റൂട്ട് ഡയറക്ടറിയിൽ.
    2. സൃഷ്ടിക്കുക **index.html** ഇതിൽ _templates_ ഡയറക്ടറിയിൽ.
    3. സൃഷ്ടിക്കുക **styles.css** ഇതിൽ _static/css_ ഡയറക്ടറിയിൽ.

1. ഇതിൽ കുറച്ച് ശൈലികൾ ചേർക്കുക _styles.css_ ഫയലിൽ:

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

1. അടുത്തതായി, ഇത് നിർമ്മിക്കുക _index.html_ ഫയൽ:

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

    ഈ ഫയലിലെ ടെംപ്ലേറ്റിങ് പരിശോധിക്കുക. പ്രവചിച്ച വാചകം പോലുള്ള ആപ്പ് നൽകുന്ന വേരിയബിളുകൾക്ക് ചുറ്റുമുള്ള 'mustache' സിന്റാക്സ് ശ്രദ്ധിക്കുക: `{{}}`. പ്രവചനം പോസ്റ്റ് ചെയ്യുന്ന ഒരു ഫോമും ഇതിലുണ്ട് `/predict` റൂട്ടിലേക്ക്.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. ഇതിൽ `app.py` ചേർക്കുക:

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

    > 💡 സൂചന: ഈ ഉദാഹരണത്തിൽ ഡീബഗ് മോഡ് ഓഫാക്കിവെക്കുക. Flask-യുടെ അന്തർനിർമ്മിത സെർവർ പ്രാദേശിക പഠനത്തിനുള്ളതാണ്, പ്രൊഡക്ഷൻ ഹോസ്റ്റിങ്ങിനല്ല.

നിങ്ങൾ പ്രവർത്തിപ്പിക്കുകയാണെങ്കിൽ `python app.py` അല്ലെങ്കിൽ `python3 app.py` - നിങ്ങളുടെ വെബ് സെർവർ പ്രാദേശികമായി ആരംഭിക്കും; UFO-കൾ എവിടെയാണ് കണ്ടതെന്ന നിങ്ങളുടെ ആകാംക്ഷയുള്ള ചോദ്യത്തിന് മറുപടി ലഭിക്കാൻ ഒരു ചെറിയ ഫോം പൂരിപ്പിക്കാം!

അങ്ങനെ ചെയ്യുന്നതിന് മുമ്പ്, ഇതിലെ ഭാഗങ്ങൾ പരിശോധിക്കുക `app.py`:

1. ആദ്യം, ആശ്രിതത്വങ്ങൾ ലോഡ് ചെയ്യുകയും ആപ്പ് ആരംഭിക്കുകയും ചെയ്യുന്നു.
1. തുടർന്ന്, മോഡൽ ഇറക്കുമതി ചെയ്യുന്നു.
1. അതിനുശേഷം, ഹോം റൂട്ടിൽ index.html റെൻഡർ ചെയ്യുന്നു.

ഈ `/predict` റൂട്ടിൽ, ഫോം സമർപ്പിക്കുമ്പോൾ പല കാര്യങ്ങളും സംഭവിക്കുന്നു:

1. ഫോമിൽ പേരുള്ള ഓരോ ഫീൽഡിനും കൃത്യമായി ഒരു മൂല്യമുണ്ടോ എന്ന് ആപ്പ് പരിശോധിക്കുന്നു. പരിശീലന ഡാറ്റയുമായി പൊരുത്തപ്പെടാൻ സെക്കൻഡുകൾ 1 മുതൽ 60 വരെയായിരിക്കണം; അക്ഷാംശം -90 മുതൽ 90 ഡിഗ്രി വരെയും രേഖാംശം -180 മുതൽ 180 ഡിഗ്രി വരെയും ആയിരിക്കണം. ദശാംശ മൂല്യങ്ങളും സ്വീകരിക്കും. മൂല്യം ഇല്ലാതിരിക്കുകയോ, അധികമോ, ആവർത്തിച്ചതോ, സംഖ്യയല്ലാത്തതോ, പരിധിയില്ലാത്തതോ, അനുവദനീയ പരിധിക്ക് പുറത്തുള്ളതോ ആണെങ്കിൽ, വിശദീകരണത്തോടെയും HTTP നിലയോടെയും ഫോം തിരിച്ചുനൽകും: `400` (മോശം അഭ്യർത്ഥന).
1. സാധുവായ മൂല്യങ്ങൾ പരിശീലന ഡാറ്റയിലെ അതേ കോളം പേരുകളും ക്രമവുമുള്ള ഒറ്റവരി DataFrame-ൽ ചേർക്കുന്നു: `Seconds`, `Latitude`, `Longitude`. സമർപ്പിച്ച ഫോമിലെ ക്രമം സവിശേഷതകളുടെ അർത്ഥം മാറ്റില്ല.
2. പ്രദർശിപ്പിക്കേണ്ട രാജ്യങ്ങളുടെ പേരുകൾ അവയുടെ പ്രവചിച്ച രാജ്യ കോഡിൽ നിന്ന് വായിക്കാവുന്ന ടെക്സ്റ്റായി വീണ്ടും റെൻഡർ ചെയ്യുന്നു; തുടർന്ന് ആ മൂല്യം ടെംപ്ലേറ്റിൽ റെൻഡർ ചെയ്യാനായി index.html-ലേക്ക് തിരിച്ചയക്കുന്നു.

Flask-ഉം pickle ചെയ്ത മോഡലും ഉപയോഗിച്ച് ഇങ്ങനെ ഒരു മോഡൽ ഉപയോഗിക്കുന്നത് താരതമ്യേന എളുപ്പമാണ്. പ്രവചനം ലഭിക്കാൻ മോഡലിലേക്ക് നൽകേണ്ട ഡാറ്റയുടെ രൂപം മനസ്സിലാക്കുന്നതാണ് ഏറ്റവും പ്രയാസമുള്ള കാര്യം. അത് മോഡൽ എങ്ങനെ പരിശീലിപ്പിച്ചു എന്നതിനെ ആശ്രയിച്ചിരിക്കുന്നു. ഈ മോഡലിൽ പ്രവചനം ലഭിക്കാൻ ക്രമത്തിൽ മൂന്ന് ഡാറ്റാ പോയിന്റുകൾ നൽകണം.

പൂർത്തിയായ ഉദാഹരണം പരിശോധിക്കാൻ, പ്രവർത്തിപ്പിക്കുക `python -m unittest discover -s solution/web-app -p test_app.py -v` ഈ പാഠത്തിന്റെ ഡയറക്ടറിയിൽ നിന്ന്. പരിശോധനകൾ പരിഹാര നോട്ട്ബുക്കിലെ Python സെല്ലുകൾ താൽക്കാലിക പകർപ്പിൽ പ്രവർത്തിപ്പിക്കുകയും അവയ്ക്കായി ഒരു മോഡൽ സൃഷ്ടിക്കുകയും സാധുവായ പ്രവചനങ്ങൾ, ഫീൽഡുകളുടെ ക്രമം, അസാധുവായ ഇൻപുട്ടുകൾ, മോഡലിന്റെ സ്ഥാനം, ഡീബഗ് ക്രമീകരണം എന്നിവ പരിശോധിക്കുകയും ചെയ്യുന്നു. അവ നിങ്ങളുടെ മോഡലിനെയോ നോട്ട്ബുക്കിനെയോ മാറ്റിയെഴുതില്ല.

പ്രൊഫഷണൽ സാഹചര്യത്തിൽ, മോഡൽ പരിശീലിപ്പിക്കുന്നവരും വെബ് അല്ലെങ്കിൽ മൊബൈൽ ആപ്പിൽ അത് ഉപയോഗിക്കുന്നവരും തമ്മിലുള്ള നല്ല ആശയവിനിമയം എത്ര ആവശ്യമാണെന്ന് നിങ്ങൾക്ക് മനസ്സിലാകും. നമ്മുടെ കാര്യത്തിൽ ആ വ്യക്തി ഒരാൾ മാത്രമാണ്: നിങ്ങൾ!

---

## 🚀 വെല്ലുവിളി

നോട്ട്‌ബുക്കിൽ പ്രവർത്തിച്ച് മോഡൽ Flask ആപ്പിലേക്ക് ഇറക്കുമതി ചെയ്യുന്നതിനുപകരം, Flask ആപ്പിനുള്ളിൽത്തന്നെ നിങ്ങൾക്ക് മോഡൽ പരിശീലിപ്പിക്കാം! നിങ്ങളുടെ ഡാറ്റ വൃത്തിയാക്കിയതിന് ശേഷം, ആപ്പിനുള്ളിൽ നിന്ന് മോഡൽ പരിശീലിപ്പിക്കുന്നതിനായി വിളിക്കപ്പെടുന്ന ഒരു റൂട്ടിൽ നിങ്ങളുടെ നോട്ട്‌ബുക്കിലെ Python കോഡ് മാറ്റാൻ ശ്രമിക്കുക `train`. ഈ രീതി പിന്തുടരുന്നതിന്റെ ഗുണങ്ങളും ദോഷങ്ങളും എന്തൊക്കെയാണ്?

## [പ്രഭാഷണാനന്തര ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## ആവർത്തനവും സ്വയംപഠനവും

ML മോഡലുകൾ ഉപയോഗിക്കുന്ന ഒരു വെബ് ആപ്പ് നിർമ്മിക്കാൻ നിരവധി മാർഗങ്ങളുണ്ട്. മെഷീൻ ലേണിംഗ് പ്രയോജനപ്പെടുത്തുന്ന ഒരു വെബ് ആപ്പ് നിർമ്മിക്കാൻ JavaScript അല്ലെങ്കിൽ Python ഉപയോഗിക്കാവുന്ന മാർഗങ്ങളുടെ ഒരു പട്ടിക തയ്യാറാക്കുക. ആർക്കിടെക്ചർ പരിഗണിക്കുക: മോഡൽ ആപ്പിൽത്തന്നെ തുടരണമോ, അതോ ക്ലൗഡിൽ പ്രവർത്തിക്കണമോ? രണ്ടാമത്തേതാണെങ്കിൽ, അത് എങ്ങനെ ആക്സസ് ചെയ്യും? പ്രായോഗിക ML വെബ് പരിഹാരത്തിനായുള്ള ഒരു ആർക്കിടെക്ചർ മാതൃക വരയ്ക്കുക.

## അസൈൻമെന്റ്

[മറ്റൊരു മോഡൽ പരീക്ഷിക്കുക](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->