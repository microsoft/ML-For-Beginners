# ML మోడల్‌ను ఉపయోగించడానికి వెబ్ యాప్‌ను రూపొందించండి

ఈ పాఠంలో, మీరు ఈ లోకానికి చెందనట్టున్న డేటా సెట్‌పై ML మోడల్‌కు శిక్షణ ఇస్తారు: _గత శతాబ్దంలో నమోదైన UFO దర్శనాలు_, NUFORC డేటాబేస్ నుంచి సేకరించినవి.

మీరు నేర్చుకునేవి:

- శిక్షణ పొందిన మోడల్‌ను 'పికిల్' చేయడం ఎలా
- Flask యాప్‌లో ఆ మోడల్‌ను ఎలా ఉపయోగించాలి

డేటాను శుభ్రం చేయడానికి, మన మోడల్‌కు శిక్షణ ఇవ్వడానికి నోట్‌బుక్‌లను ఉపయోగించడం కొనసాగిస్తాం. అయితే, 'వాస్తవ ప్రపంచంలో'—అంటే వెబ్ యాప్‌లో—మోడల్‌ను ఉపయోగించడం ద్వారా ఈ ప్రక్రియను మరో అడుగు ముందుకు తీసుకెళ్లవచ్చు.

ఇది చేయడానికి, Flask ఉపయోగించి వెబ్ యాప్‌ను రూపొందించాలి.

## [పాఠానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## యాప్‌ను రూపొందించడం

మెషీన్ లెర్నింగ్ మోడళ్లను ఉపయోగించే వెబ్ యాప్‌లను రూపొందించడానికి అనేక మార్గాలు ఉన్నాయి. మీ వెబ్ ఆర్కిటెక్చర్, మీ మోడల్‌కు శిక్షణ ఇచ్చే విధానాన్ని ప్రభావితం చేయవచ్చు. డేటా సైన్స్ బృందం ఒక మోడల్‌కు శిక్షణ ఇచ్చి, దాన్ని మీరు యాప్‌లో ఉపయోగించాలని కోరుకునే వ్యాపార సంస్థలో మీరు పనిచేస్తున్నారని ఊహించండి.

### పరిగణించాల్సిన అంశాలు

మీరు అడగాల్సిన ప్రశ్నలు చాలా ఉన్నాయి:

- **ఇది వెబ్ యాప్‌నా, మొబైల్ యాప్‌నా?** మీరు మొబైల్ యాప్‌ను రూపొందిస్తున్నా లేదా IoT సందర్భంలో మోడల్‌ను ఉపయోగించాల్సి వచ్చినా, మీరు [TensorFlow Lite](https://www.tensorflow.org/lite/) ను ఉపయోగించి, Android లేదా iOS యాప్‌లో మోడల్‌ను ఉపయోగించవచ్చు.
- **మోడల్ ఎక్కడ ఉంటుంది?** క్లౌడ్‌లోనా, స్థానికంగానా?
- **ఆఫ్‌లైన్ మద్దతు.** యాప్ ఆఫ్‌లైన్‌లో పనిచేయాలా?
- **మోడల్‌కు శిక్షణ ఇవ్వడానికి ఏ సాంకేతికతను ఉపయోగించారు?** ఎంచుకున్న సాంకేతికత, మీరు ఉపయోగించాల్సిన సాధనాలను ప్రభావితం చేయవచ్చు.
    - **TensorFlow ఉపయోగించడం.** ఉదాహరణకు, మీరు TensorFlow ఉపయోగించి మోడల్‌కు శిక్షణ ఇస్తుంటే, వెబ్ యాప్‌లో ఉపయోగించడానికి TensorFlow మోడల్‌ను ఇలా మార్చుకునే సామర్థ్యాన్ని ఆ ఎకోసిస్టమ్ అందిస్తుంది: [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch ఉపయోగించడం.** మీరు ఇలాంటి లైబ్రరీని ఉపయోగించి మోడల్‌ను రూపొందిస్తుంటే [PyTorch](https://pytorch.org/), దాన్ని ఈ ఫార్మాట్‌లో ఎగుమతి చేసుకోవచ్చు: [ONNX](https://onnx.ai/) (ఓపెన్ న్యూరల్ నెట్‌వర్క్ ఎక్స్చేంజ్) JavaScript వెబ్ యాప్‌లలో ఉపయోగించడానికి, ఈ ఫార్మాట్‌లో. ఆ యాప్‌లు [Onnx Runtime](https://www.onnxruntime.ai/)ను ఉపయోగించవచ్చు. Scikit-learn‌తో శిక్షణ పొందిన మోడల్ కోసం ఈ ఎంపికను భవిష్యత్తు పాఠంలో పరిశీలిస్తాం.
    - **Lobe.ai లేదా Azure Custom Vision ఉపయోగించడం.** మీరు ML SaaS (సాఫ్ట్‌వేర్ యాజ్ ఎ సర్వీస్) లాంటి [Lobe.ai](https://lobe.ai/) లేదా [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) వ్యవస్థను ఉపయోగించి మోడల్‌కు శిక్షణ ఇస్తే, ఈ తరహా సాఫ్ట్‌వేర్ అనేక ప్లాట్‌ఫారమ్‌ల కోసం మోడల్‌ను ఎగుమతి చేసే మార్గాలను అందిస్తుంది. ఇందులో మీ ఆన్‌లైన్ అప్లికేషన్ క్లౌడ్‌లో ప్రశ్నించగల ప్రత్యేక APIని రూపొందించడం కూడా ఉంటుంది.

వెబ్ బ్రౌజర్‌లోనే మోడల్‌కు శిక్షణ ఇవ్వగల పూర్తి Flask వెబ్ యాప్‌ను రూపొందించే అవకాశం కూడా మీకు ఉంది. JavaScript సందర్భంలో TensorFlow.js ఉపయోగించి కూడా దీన్ని చేయవచ్చు.

మన ప్రయోజనం కోసం, ఇప్పటివరకు Python-ఆధారిత నోట్‌బుక్‌లతో పనిచేసినందున, అటువంటి నోట్‌బుక్‌లో శిక్షణ పొందిన మోడల్‌ను Python‌తో రూపొందించిన వెబ్ యాప్ చదవగల ఫార్మాట్‌లోకి ఎగుమతి చేయడానికి అవసరమైన దశలను పరిశీలిద్దాం.

## సాధనాలు

ఈ పని కోసం మీకు రెండు సాధనాలు అవసరం: Flask, Pickle. రెండూ Pythonలో పనిచేస్తాయి.

✅ ఏమిటి [Flask](https://palletsprojects.com/p/flask/)? దీని సృష్టికర్తలు దీన్ని 'మైక్రో-ఫ్రేమ్‌వర్క్'గా పేర్కొన్నారు. వెబ్ పేజీలను రూపొందించడానికి Python, టెంప్లేటింగ్ ఇంజిన్‌ను ఉపయోగిస్తూ, వెబ్ ఫ్రేమ్‌వర్క్‌ల ప్రాథమిక లక్షణాలను Flask అందిస్తుంది. పరిశీలించండి [ఈ Learn మాడ్యూల్‌ను](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) Flaskతో రూపొందించడం సాధన చేయడానికి.

✅ ఏమిటి [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 అనేది Python ఆబ్జెక్ట్ నిర్మాణాన్ని సీరియలైజ్, డీ-సీరియలైజ్ చేసే Python మాడ్యూల్. మోడల్‌ను 'పికిల్' చేసినప్పుడు, వెబ్‌లో ఉపయోగించడానికి దాని నిర్మాణాన్ని సీరియలైజ్ చేస్తారు లేదా సరళీకరిస్తారు. జాగ్రత్త: pickle సహజంగానే సురక్షితమైనది కాదు, కాబట్టి ఫైల్‌ను 'అన్‌పికిల్' చేయమని అడిగినప్పుడు జాగ్రత్తగా ఉండండి. పికిల్ చేసిన ఫైల్‌కు ఈ పొడిగింపు ఉంటుంది `.pkl`.

## వ్యాయామం - మీ డేటాను శుభ్రం చేయండి

ఈ పాఠంలో, మీరు 80,000 UFO దర్శనాల డేటాను ఉపయోగిస్తారు. ఈ డేటాను సేకరించింది [NUFORC](https://nuforc.org) (నేషనల్ UFO రిపోర్టింగ్ సెంటర్). ఈ డేటాలో UFO దర్శనాల గురించి కొన్ని ఆసక్తికరమైన వివరణలు ఉన్నాయి. ఉదాహరణకు:

- **పొడవైన వివరణ ఉదాహరణ.** "రాత్రివేళ గడ్డిమైదానంపై కాంతి కిరణం ప్రకాశిస్తుండగా, ఆ కాంతి నుంచి ఒక వ్యక్తి బయటకు వచ్చి, టెక్సాస్ ఇన్‌స్ట్రుమెంట్స్ పార్కింగ్ స్థలం వైపు పరుగెత్తాడు".
- **చిన్న వివరణ ఉదాహరణ.** "ఆ లైట్లు మమ్మల్ని వెంటాడాయి".

ఈ [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) స్ప్రెడ్‌షీట్‌లో వీటికి సంబంధించిన నిలువు వరుసలు ఉన్నాయి: `city`, `state` మరియు `country` దర్శనం జరిగిన ప్రదేశం, వస్తువు `shape` మరియు దాని `latitude` మరియు `longitude`.

ఖాళీగా ఉన్న [నోట్‌బుక్‌లో](notebook.ipynb) ఈ పాఠంలో చేర్చినది:

1. దిగుమతి చేయండి `pandas`, `matplotlib`, మరియు `numpy` మునుపటి పాఠాల్లో చేసినట్లుగా, ufos స్ప్రెడ్‌షీట్‌ను దిగుమతి చేయండి. నమూనా డేటా సెట్‌ను ఇక్కడ చూడవచ్చు:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos డేటాను కొత్త శీర్షికలతో చిన్న డేటాఫ్రేమ్‌గా మార్చండి. ఈ ఫీల్డ్‌లోని ప్రత్యేక విలువలను తనిఖీ చేయండి: `Country` ఫీల్డ్.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. ఇప్పుడు, శూన్య విలువలన్నింటినీ తొలగించి, 1–60 సెకన్ల మధ్య జరిగిన దర్శనాలను మాత్రమే దిగుమతి చేసుకోవడం ద్వారా మనం నిర్వహించాల్సిన డేటా మొత్తాన్ని తగ్గించవచ్చు:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn యొక్క `LabelEncoder` లైబ్రరీని దిగుమతి చేసుకుని, దేశాల టెక్స్ట్ విలువలను సంఖ్యలుగా మార్చండి:

    ✅ LabelEncoder డేటాను అక్షర క్రమంలో ఎన్‌కోడ్ చేస్తుంది

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    మీ డేటా ఇలా కనిపించాలి:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## వ్యాయామం - మీ మోడల్‌ను రూపొందించండి

ఇప్పుడు, డేటాను శిక్షణ, పరీక్ష సమూహాలుగా విభజించి మోడల్‌కు శిక్షణ ఇవ్వడానికి సిద్ధం కావచ్చు.

1. శిక్షణ కోసం మీకు కావలసిన మూడు లక్షణాలను X వెక్టర్‌గా ఎంచుకోండి. y వెక్టర్ `Country`గా ఉంటుంది. మీరు ఇన్‌పుట్ చేయగలగాలి `Seconds`, `Latitude` మరియు `Longitude` దేశం IDని ఫలితంగా పొందాలి.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. లాజిస్టిక్ రిగ్రెషన్ ఉపయోగించి మీ మోడల్‌కు శిక్షణ ఇవ్వండి:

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

ఖచ్చితత్వం చెడ్డగా లేదు **(దాదాపు 95%)**, ఆశ్చర్యం కలిగించని విధంగా, ఎందుకంటే `Country` మరియు `Latitude/Longitude` పరస్పరం సంబంధం కలిగి ఉన్నాయి.

మీరు రూపొందించిన మోడల్ అంత విప్లవాత్మకమైనది కాదు; ఎందుకంటే మీరు ఒక `Country` ను దాని `Latitude` మరియు `Longitude`నుంచి ఊహించగలరు. అయినప్పటికీ, మీరు శుభ్రం చేసి, ఎగుమతి చేసిన ముడి డేటాతో శిక్షణ ఇవ్వడానికి ప్రయత్నించడం, ఆ మోడల్‌ను వెబ్ యాప్‌లో ఉపయోగించడం మంచి సాధన.

## వ్యాయామం - మీ మోడల్‌ను 'పికిల్' చేయండి

ఇప్పుడు, మీ మోడల్‌ను _పికిల్_ చేసే సమయం వచ్చింది! కొన్ని కోడ్ పంక్తులతో దీన్ని చేయవచ్చు. ఒకసారి అది _పికిల్ చేయబడిన తర్వాత,_, మీ పికిల్ చేసిన మోడల్‌ను లోడ్ చేసి, సెకన్లు, అక్షాంశం, రేఖాంశం విలువలున్న నమూనా డేటా శ్రేణితో పరీక్షించండి.

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

మోడల్ ఈ ఫలితాన్ని ఇస్తుంది **'3'**, ఇది UK దేశ కోడ్. ఆశ్చర్యకరం! 👽

మీరు స్వయంగా సృష్టించిన లేదా విశ్వసనీయ మూలం నుంచి పొందిన pickle ఫైల్‌ను మాత్రమే లోడ్ చేయండి: pickle ఫైల్‌ను లోడ్ చేయడం ద్వారా Python కోడ్ అమలవవచ్చు. లైబ్రరీ సంస్కరణలు సరిపోలేలా, Flask కోసం ఉపయోగించే అదే Python వాతావరణంలో మోడల్‌కు శిక్షణ ఇచ్చి, దాన్ని సేవ్ చేయండి.

> **దీన్ని స్థానిక అభ్యాస డెమోగా మాత్రమే ఉంచండి.** యాప్‌లో `debug=False`అని సెట్ చేసినప్పటికీ, Flaskలోని అంతర్నిర్మిత డెవలప్‌మెంట్ సర్వర్ స్థానిక అభ్యాసం కోసం మాత్రమే, ప్రొడక్షన్ కోసం కాదు. దీన్ని పబ్లిక్ సర్వీస్‌గా అందుబాటులో ఉంచవద్దు; డిప్లాయ్ చేయడానికి [Flask ప్రొడక్షన్ మార్గదర్శకాలను](https://flask.palletsprojects.com/en/stable/deploying/).

## వ్యాయామం - Flask యాప్‌ను రూపొందించండి

ఇప్పుడు మీరు మీ మోడల్‌ను పిలిచి, ఇలాంటి ఫలితాలను మరింత ఆకర్షణీయమైన రూపంలో చూపించే Flask యాప్‌ను రూపొందించవచ్చు.

1. ముందుగా, ఈ పేరుతో ఒక ఫోల్డర్‌ను సృష్టించండి: **web-app** దీనికి పక్కన _notebook.ipynb_ మీ _ufo-model.pkl_ ఫైల్ ఉన్న ఫైల్.

1. ఆ ఫోల్డర్‌లో మరో మూడు ఫోల్డర్‌లను సృష్టించండి: **static**, దానిలో **css** అనే ఫోల్డర్‌తో, అలాగే **templates**. ఇప్పుడు మీ వద్ద కింది ఫైళ్లు, డైరెక్టరీలు ఉండాలి:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ పూర్తయిన యాప్ ఎలా ఉంటుందో చూడటానికి పరిష్కార ఫోల్డర్‌ను చూడండి

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. లో సృష్టించాల్సిన మొదటి ఫైల్ _web-app_ ఫోల్డర్‌లో **requirements.txt** ఫైల్. JavaScript యాప్‌లోని _package.json_ లాగే, ఈ ఫైల్ యాప్‌కు అవసరమైన డిపెండెన్సీలను జాబితా చేస్తుంది. ఇందులో **requirements.txt** ఈ పంక్తులను చేర్చండి:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. ఇప్పుడు, ఈ ఫైల్ ఉన్న ప్రదేశానికి వెళ్లి దీన్ని అమలు చేయండి: _web-app_:

    ```bash
    cd web-app
    ```

1. మీ టెర్మినల్‌లో టైప్ చేయండి `pip install`, దీనిలో జాబితా చేసిన లైబ్రరీలను ఇన్‌స్టాల్ చేయడానికి _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. ఇప్పుడు, యాప్‌ను పూర్తి చేయడానికి మరో మూడు ఫైళ్లను సృష్టించడానికి సిద్ధంగా ఉన్నారు:

    1. సృష్టించండి **app.py** రూట్ ఫోల్డర్‌లో.
    2. సృష్టించండి **index.html** లో _templates_ డైరెక్టరీ.
    3. సృష్టించండి **styles.css** లో _static/css_ డైరెక్టరీ.

1. ఈ ఫైల్‌లో _styles.css_ కొన్ని స్టైల్స్‌ను జోడించండి:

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

1. తర్వాత, ఈ ఫైల్‌ను రూపొందించండి _index.html_ :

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

    ఈ ఫైల్‌లోని టెంప్లేటింగ్‌ను పరిశీలించండి. అంచనా వచనం వంటి యాప్ అందించే వేరియబుల్స్ చుట్టూ ఉన్న 'మీసాచే' సింటాక్స్‌ను గమనించండి: `{{}}`. అలాగే, అంచనాను పోస్ట్ చేసే ఫారం కూడా ఉంది `/predict` రూట్‌కు.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. లో `app.py` ఇవి జోడించండి:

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

    > 💡 చిట్కా: ఈ ఉదాహరణలో డీబగ్ మోడ్‌ను ఆఫ్‌లో ఉంచండి. Flask అంతర్నిర్మిత సర్వర్ స్థానిక అభ్యాసం కోసం మాత్రమే, ప్రొడక్షన్ హోస్టింగ్ కోసం కాదు.

మీరు అమలు చేస్తే `python app.py` లేదా `python3 app.py` - మీ వెబ్ సర్వర్ స్థానికంగా ప్రారంభమవుతుంది. అప్పుడు ఒక చిన్న ఫారమ్‌ను పూరించి, UFOలు ఎక్కడ కనిపించాయో అనే మీ ఆసక్తికరమైన ప్రశ్నకు సమాధానం పొందవచ్చు!

అలా చేయడానికి ముందు, వీటిలోని భాగాలను పరిశీలించండి `app.py`:

1. ముందుగా, డిపెండెన్సీలు లోడ్ అవుతాయి, యాప్ ప్రారంభమవుతుంది.
1. తర్వాత, మోడల్ దిగుమతి అవుతుంది.
1. ఆపై, హోమ్ రూట్‌లో index.html రెండర్ అవుతుంది.

ఈ `/predict` రూట్‌లో, ఫారం సమర్పించినప్పుడు అనేక చర్యలు జరుగుతాయి:

1. పేరున్న ప్రతి ఫీల్డ్‌కు ఫారంలో సరిగ్గా ఒక విలువ ఉందో లేదో యాప్ తనిఖీ చేస్తుంది. శిక్షణ డేటాకు అనుగుణంగా, సెకన్లు 1 నుంచి 60 మధ్య ఉండాలి; అక్షాంశం -90 నుంచి 90 డిగ్రీల మధ్య, రేఖాంశం -180 నుంచి 180 డిగ్రీల మధ్య ఉండాలి. దశాంశ విలువలను అంగీకరిస్తుంది. విలువలు లేకపోయినా, అదనపు లేదా పునరావృత విలువలు ఉన్నా, సంఖ్యేతరమైనవి లేదా పరిమిత విలువలు కానివి ఇచ్చినా, లేదా అనుమతించిన పరిధికి వెలుపల ఉన్నా, వివరణతో పాటు HTTP స్థితి కోడ్‌ను చూపుతూ ఫారాన్ని తిరిగి అందిస్తుంది: `400` (చెల్లని అభ్యర్థన).
1. చెల్లుబాటు అయ్యే విలువలను శిక్షణ డేటాలోని అదే నిలువు వరుస పేర్లు, క్రమం ఉన్న ఒక వరుస DataFrameలో ఉంచుతుంది: `Seconds`, `Latitude`, `Longitude`. సమర్పించిన ఫారంలోని క్రమం లక్షణాల అర్థాన్ని మార్చదు.
2. ప్రదర్శించాల్సిన దేశాల పేర్లను అంచనా వేసిన దేశ కోడ్ నుంచి చదవగలిగే వచనంగా మార్చి, ఆ విలువను టెంప్లేట్‌లో రెండర్ చేయడానికి index.htmlకు తిరిగి పంపుతుంది.

Flask, పికిల్ చేసిన మోడల్‌తో ఈ విధంగా మోడల్‌ను ఉపయోగించడం సాపేక్షంగా సులభం. అంచనా పొందడానికి మోడల్‌కు పంపాల్సిన డేటా ఏ రూపంలో ఉండాలో అర్థం చేసుకోవడమే అత్యంత కష్టమైన పని. అది మోడల్‌కు శిక్షణ ఇచ్చిన విధానంపై ఆధారపడి ఉంటుంది. ఈ మోడల్‌లో, అంచనా పొందడానికి మూడు డేటా విలువలను క్రమంగా ఇన్‌పుట్ చేయాలి.

పూర్తయిన ఉదాహరణను తనిఖీ చేయడానికి, అమలు చేయండి `python -m unittest discover -s solution/web-app -p test_app.py -v` ఈ పాఠం డైరెక్టరీ నుంచి. పరీక్షలు పరిష్కార నోట్‌బుక్‌లోని Python సెల్‌లను తాత్కాలిక కాపీలో అమలు చేసి, తమ మోడల్‌ను రూపొందిస్తాయి; అలాగే చెల్లుబాటు అయ్యే అంచనాలు, ఫీల్డ్ క్రమం, చెల్లని ఇన్‌పుట్‌లు, మోడల్ స్థానం, డీబగ్ సెట్టింగ్‌ను తనిఖీ చేస్తాయి. అవి మీ మోడల్‌ను లేదా నోట్‌బుక్‌ను భర్తీ చేయవు.

వృత్తిపరమైన సందర్భంలో, మోడల్‌కు శిక్షణ ఇచ్చేవారికి, వెబ్ లేదా మొబైల్ యాప్‌లో దాన్ని ఉపయోగించేవారికి మధ్య మంచి సమాచార మార్పిడి ఎంత అవసరమో మీరు గమనించవచ్చు. మన సందర్భంలో, ఆ వ్యక్తి ఒక్కరే—మీరే!

---

## 🚀 సవాలు

నోట్‌బుక్‌లో పని చేసి, మోడల్‌ను Flask యాప్‌లోకి దిగుమతి చేసుకోవడానికి బదులుగా, మీరు మోడల్‌ను నేరుగా Flask యాప్‌లోనే శిక్షణ ఇవ్వవచ్చు! మీ డేటాను శుభ్రపరిచిన తర్వాత, యాప్‌లోని ఒక రూట్‌కు ఈ పేరు పెట్టి, దాని నుంచే మోడల్‌కు శిక్షణ ఇవ్వడానికి నోట్‌బుక్‌లోని మీ Python కోడ్‌ను మార్చి ప్రయత్నించండి `train`. ఈ పద్ధతిని అనుసరించడం వల్ల కలిగే ప్రయోజనాలు, ప్రతికూలతలు ఏమిటి?

## [ఉపన్యాసానంతర క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## పునశ్చరణ & స్వీయ అధ్యయనం

ML మోడళ్లను ఉపయోగించే వెబ్ యాప్‌ను రూపొందించడానికి అనేక మార్గాలు ఉన్నాయి. మెషిన్ లెర్నింగ్‌ను ఉపయోగించుకునే వెబ్ యాప్‌ను రూపొందించడానికి JavaScript లేదా Python‌ను ఉపయోగించే మార్గాల జాబితాను తయారు చేయండి. నిర్మాణాన్ని పరిగణించండి: మోడల్ యాప్‌లోనే ఉండాలా లేదా క్లౌడ్‌లో ఉండాలా? రెండోది అయితే, దాన్ని ఎలా యాక్సెస్ చేస్తారు? అనువర్తిత ML వెబ్ పరిష్కారం కోసం ఒక నిర్మాణ నమూనాను గీయండి.

## అసైన్‌మెంట్

[వేరొక మోడల్‌ను ప్రయత్నించండి](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->