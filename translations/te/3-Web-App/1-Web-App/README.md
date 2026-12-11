# ML మోడల్‌ను ఉపయోగించడానికి వెబ్ యాప్‌ను రూపొందించండి

ఈ పాఠంలో, ఈ ప్రపంచానికి సంబంధం లేని డేటా సెట్‌పై మీరు ఒక ML మోడల్‌కు శిక్షణ ఇస్తారు: _గత శతాబ్దంలో UFOలు కనిపించిన సంఘటనలు_, NUFORC డేటాబేస్‌ నుంచి సేకరించినవి.

మీరు నేర్చుకునేవి:

- శిక్షణ పొందిన మోడల్‌ను 'పికిల్' చేయడం ఎలా
- Flask యాప్‌లో ఆ మోడల్‌ను ఎలా ఉపయోగించాలి

డేటాను శుభ్రం చేయడానికి, మోడల్‌కు శిక్షణ ఇవ్వడానికి మనం నోట్‌బుక్‌లను ఉపయోగించడం కొనసాగిస్తాం. అయితే, ఒక మోడల్‌ను 'బయటి ప్రపంచంలో'—అంటే, వెబ్ యాప్‌లో—ఉపయోగించే విధానాన్ని అన్వేషించడం ద్వారా ఈ ప్రక్రియను మరో అడుగు ముందుకు తీసుకెళ్లవచ్చు.

దీన్ని చేయడానికి, Flask ఉపయోగించి వెబ్ యాప్‌ను రూపొందించాలి.

## [పాఠానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## యాప్‌ను రూపొందించడం

మెషిన్ లెర్నింగ్ మోడల్‌లను ఉపయోగించే వెబ్ యాప్‌లను రూపొందించడానికి అనేక మార్గాలు ఉన్నాయి. మీ వెబ్ ఆర్కిటెక్చర్ మోడల్‌కు శిక్షణ ఇచ్చే విధానాన్ని ప్రభావితం చేయవచ్చు. డేటా సైన్స్ బృందం ఒక మోడల్‌కు శిక్షణ ఇచ్చి, దాన్ని యాప్‌లో ఉపయోగించమని మిమ్మల్ని కోరే సంస్థలో మీరు పనిచేస్తున్నారని ఊహించండి.

### పరిగణించాల్సిన అంశాలు

మీరు అడగాల్సిన ప్రశ్నలు చాలా ఉన్నాయి:

- **ఇది వెబ్ యాప్‌నా, మొబైల్ యాప్‌నా?** మీరు మొబైల్ యాప్‌ను రూపొందిస్తున్నా లేదా IoT సందర్భంలో మోడల్‌ను ఉపయోగించాల్సి వచ్చినా, [TensorFlow Lite](https://www.tensorflow.org/lite/) ఉపయోగించి, ఆ మోడల్‌ను Android లేదా iOS యాప్‌లో వినియోగించవచ్చు.
- **మోడల్ ఎక్కడ ఉంటుంది?** క్లౌడ్‌లోనా, స్థానికంగా నా?
- **ఆఫ్‌లైన్ మద్దతు.** యాప్ ఆఫ్‌లైన్‌లో పనిచేయాలా?
- **మోడల్‌కు శిక్షణ ఇవ్వడానికి ఏ సాంకేతికతను ఉపయోగించారు?** ఎంచుకున్న సాంకేతికత, మీరు ఉపయోగించాల్సిన టూలింగ్‌ను ప్రభావితం చేయవచ్చు.
    - **TensorFlow ఉపయోగించడం.** ఉదాహరణకు, మీరు TensorFlow ఉపయోగించి మోడల్‌కు శిక్షణ ఇస్తుంటే, ఆ ఎకోసిస్టమ్ TensorFlow మోడల్‌ను వెబ్ యాప్‌లో ఉపయోగించేందుకు మార్చే సామర్థ్యాన్ని అందిస్తుంది. ఇందుకు [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch ఉపయోగించడం.** మీరు వంటి లైబ్రరీని ఉపయోగించి మోడల్‌ను రూపొందిస్తుంటే [PyTorch](https://pytorch.org/), దాన్ని ఎగుమతి చేసే అవకాశం ఉంది [ONNX](https://onnx.ai/) (Open Neural Network Exchange) ఫార్మాట్‌లోకి. దీన్ని [Onnx Runtime](https://www.onnxruntime.ai/)ఉపయోగించగల JavaScript వెబ్ యాప్‌లలో వాడవచ్చు. Scikit-learnతో శిక్షణ పొందిన మోడల్ కోసం ఈ ఎంపికను భవిష్యత్తు పాఠంలో పరిశీలిస్తాం.
    - **Lobe.ai లేదా Azure Custom Vision ఉపయోగించడం.** మీరు ML SaaS (సాఫ్ట్‌వేర్‌ను సేవగా అందించే) వంటి [Lobe.ai](https://lobe.ai/) లేదా [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) సిస్టమ్‌ను ఉపయోగించి మోడల్‌కు శిక్షణ ఇస్తుంటే, ఈ రకమైన సాఫ్ట్‌వేర్ అనేక ప్లాట్‌ఫారమ్‌ల కోసం మోడల్‌ను ఎగుమతి చేసే మార్గాలను అందిస్తుంది. వాటిలో మీ ఆన్‌లైన్ అప్లికేషన్ క్లౌడ్‌లో ప్రశ్నలు పంపగల ప్రత్యేక APIని రూపొందించడం కూడా ఉంది.

వెబ్ బ్రౌజర్‌లోనే మోడల్‌కు శిక్షణ ఇవ్వగల పూర్తి Flask వెబ్ యాప్‌ను రూపొందించే అవకాశమూ మీకు ఉంది. JavaScript సందర్భంలో TensorFlow.js ఉపయోగించి కూడా దీన్ని చేయవచ్చు.

మన అవసరాల కోసం, Python ఆధారిత నోట్‌బుక్‌లతో పనిచేస్తున్నందున, శిక్షణ పొందిన మోడల్‌ను అటువంటి నోట్‌బుక్ నుంచి Pythonతో నిర్మించిన వెబ్ యాప్ చదవగల ఫార్మాట్‌కు ఎగుమతి చేయడానికి అవసరమైన దశలను పరిశీలిద్దాం.

## టూల్స్

ఈ పని కోసం మీకు రెండు టూల్స్ అవసరం: Flask, Pickle. రెండూ Pythonపై పనిచేస్తాయి.

✅ ఏమిటి [Flask](https://palletsprojects.com/p/flask/)? దీన్ని సృష్టించినవారు 'మైక్రో-ఫ్రేమ్‌వర్క్'గా అభివర్ణించిన Flask, Python మరియు టెంప్లేటింగ్ ఇంజిన్‌ను ఉపయోగించి వెబ్ పేజీలను రూపొందించడానికి వెబ్ ఫ్రేమ్‌వర్క్‌ల ప్రాథమిక లక్షణాలను అందిస్తుంది. Flaskతో యాప్‌లను రూపొందించడం సాధన చేయడానికి [ఈ Learn మాడ్యూల్‌ను](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) చూడండి.

✅ ఏమిటి [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 అనేది Python ఆబ్జెక్ట్ నిర్మాణాన్ని సీరియలైజ్ చేయడానికి, డీసీరియలైజ్ చేయడానికి ఉపయోగించే Python మాడ్యూల్. మీరు మోడల్‌ను 'పికిల్' చేసినప్పుడు, వెబ్‌లో ఉపయోగించేందుకు దాని నిర్మాణాన్ని సీరియలైజ్ చేస్తారు లేదా సరళీకరిస్తారు. జాగ్రత్త: pickle స్వతహాగా సురక్షితమైనది కాదు. ఫైల్‌ను 'అన్‌పికిల్' చేయమని అడిగినప్పుడు జాగ్రత్తగా ఉండండి. పికిల్ చేసిన ఫైల్‌కు ఈ పొడిగింపు ఉంటుంది `.pkl`.

## వ్యాయామం - మీ డేటాను శుభ్రం చేయండి

ఈ పాఠంలో, మీరు 80,000 UFO దర్శనాల నుంచి సేకరించిన డేటాను ఉపయోగిస్తారు. దీన్ని సేకరించింది [NUFORC](https://nuforc.org) (నేషనల్ UFO రిపోర్టింగ్ సెంటర్). ఈ డేటాలో UFO దర్శనాల గురించి కొన్ని ఆసక్తికరమైన వివరణలు ఉన్నాయి. ఉదాహరణకు:

- **దీర్ఘ వివరణ ఉదాహరణ.** "రాత్రివేళ గడ్డి మైదానంపై ప్రకాశించే కాంతి కిరణం నుంచి ఒక వ్యక్తి బయటకు వచ్చి, టెక్సాస్ ఇన్‌స్ట్రుమెంట్స్ పార్కింగ్ స్థలం వైపు పరుగెత్తాడు".
- **చిన్న వివరణ ఉదాహరణ.** "ఆ వెలుగులు మమ్మల్ని వెంటాడాయి".

ఈ [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) స్ప్రెడ్‌షీట్‌లో వీటి గురించి కాలమ్‌లు ఉన్నాయి: `city`, `state` మరియు `country` ఆ దర్శనం ఎక్కడ జరిగిందో, ఆ వస్తువు యొక్క `shape` మరియు దాని `latitude` మరియు `longitude`.

ఖాళీగా ఉన్న [నోట్‌బుక్‌లో](notebook.ipynb) ఈ పాఠంతో పాటు అందించినది:

1. దిగుమతి చేయండి `pandas`, `matplotlib`, అలాగే `numpy` మునుపటి పాఠాల్లో చేసినట్లుగా, ufos స్ప్రెడ్‌షీట్‌ను దిగుమతి చేసుకోండి. నమూనా డేటా సెట్‌ను కూడా చూడవచ్చు:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos డేటాను కొత్త శీర్షికలతో చిన్న డేటాఫ్రేమ్‌గా మార్చండి. ఈ `Country` ఫీల్డ్‌లోని ప్రత్యేక విలువలను తనిఖీ చేయండి.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. ఇప్పుడు, ఖాళీ విలువలు ఉన్న వరుసలను తొలగించి, 1-60 సెకన్ల మధ్య జరిగిన దర్శనాలను మాత్రమే దిగుమతి చేసుకోవడం ద్వారా మనం నిర్వహించాల్సిన డేటా పరిమాణాన్ని తగ్గించవచ్చు:

    ```python
    ufos.dropna(inplace=True)
    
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

ఇప్పుడు, డేటాను శిక్షణ మరియు పరీక్ష సమూహాలుగా విభజించి, మోడల్‌కు శిక్షణ ఇవ్వడానికి సిద్ధం కావచ్చు.

1. మీ X వెక్టర్‌గా శిక్షణ కోసం ఉపయోగించాలనుకునే మూడు ఫీచర్‌లను ఎంచుకోండి. y వెక్టర్ `Country`గా ఉంటుంది. మీరు ఇన్‌పుట్ చేయగలగాలి `Seconds`, `Latitude` మరియు `Longitude` దేశ ఐడీని ఫలితంగా పొందాలి.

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
    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

ఖచ్చితత్వం చెడ్డది కాదు **(సుమారు 95%)**, ఆశ్చర్యం కలిగించదు, ఎందుకంటే `Country` మరియు `Latitude/Longitude` పరస్పరం సంబంధం కలిగి ఉన్నాయి.

మీరు రూపొందించిన మోడల్ విప్లవాత్మకమైనది కాదు. ఎందుకంటే మీరు `Country` ను దాని `Latitude` మరియు `Longitude`నుంచి ఊహించగలరు. అయినప్పటికీ, మీరు శుభ్రం చేసి ఎగుమతి చేసిన ముడి డేటా నుంచి మోడల్‌కు శిక్షణ ఇచ్చి, ఆపై దాన్ని వెబ్ యాప్‌లో ఉపయోగించడం మంచి సాధన.

## వ్యాయామం - మీ మోడల్‌ను 'పికిల్' చేయండి

ఇప్పుడు, మీ మోడల్‌ను _పికిల్_ చేయాల్సిన సమయం వచ్చింది! కొన్ని కోడ్ పంక్తులతో దీన్ని చేయవచ్చు. అది _పికిల్ చేయబడిన తర్వాత,_, మీ పికిల్ చేసిన మోడల్‌ను లోడ్ చేసి, సెకన్లు, అక్షాంశం, రేఖాంశం విలువలతో కూడిన నమూనా డేటా శ్రేణిపై పరీక్షించండి.

```python
import pickle
model_filename = 'ufo-model.pkl'
pickle.dump(model, open(model_filename,'wb'))

model = pickle.load(open('ufo-model.pkl','rb'))
print(model.predict([[50,44,-12]]))
```

మోడల్ ఫలితంగా **'3'**, ఇస్తుంది. ఇది UK దేశ కోడ్. అద్భుతం! 👽

మీరు స్వయంగా సృష్టించిన లేదా విశ్వసనీయ మూలం నుంచి పొందిన pickle ఫైల్‌ను మాత్రమే లోడ్ చేయండి: pickle ఫైల్‌ను లోడ్ చేయడం ద్వారా Python కోడ్ అమలు కావచ్చు. లైబ్రరీ సంస్కరణలు సరిపోలేలా, Flask కోసం ఉపయోగించే అదే Python వాతావరణంలో మోడల్‌కు శిక్షణ ఇచ్చి, దాన్ని సేవ్ చేయండి.

## వ్యాయామం - Flask యాప్‌ను రూపొందించండి

ఇప్పుడు, మీ మోడల్‌ను పిలిచి ఇలాంటి ఫలితాలను మరింత ఆకర్షణీయంగా చూపించే Flask యాప్‌ను రూపొందించవచ్చు.

1. పేరుతో ఒక ఫోల్డర్‌ను సృష్టించడం ద్వారా ప్రారంభించండి **web-app** మీ _notebook.ipynb_ ఫైల్ ఉన్న చోట, అక్కడే మీ _ufo-model.pkl_ ఫైల్ కూడా ఉంటుంది.

1. ఆ ఫోల్డర్‌లో మరో మూడు ఫోల్డర్‌లను సృష్టించండి: **static**, దాని లోపల **css** ఫోల్డర్, అలాగే **templates**. ఇప్పుడు మీ వద్ద ఈ క్రింది ఫైళ్లు, డైరెక్టరీలు ఉండాలి:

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

1. సృష్టించాల్సిన మొదటి ఫైల్ _web-app_ ఫోల్డర్‌లో **requirements.txt** ఫైల్. JavaScript యాప్‌లోని _package.json_ లాగే, ఈ ఫైల్ యాప్‌కు అవసరమైన డిపెండెన్సీలను జాబితా చేస్తుంది. ఇందులో **requirements.txt** ఈ పంక్తులను జోడించండి:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. ఇప్పుడు, ఈ ఫైల్ ఉన్న చోటుకు వెళ్లి _web-app_:

    ```bash
    cd web-app
    ```

1. మీ టెర్మినల్‌లో టైప్ చేయండి `pip install`, దీని ద్వారా _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. లో జాబితా చేసిన లైబ్రరీలు ఇన్‌స్టాల్ అవుతాయి.

    1. సృష్టించండి **app.py** రూట్‌లో.
    2. సృష్టించండి **index.html** లో _templates_ డైరెక్టరీ.
    3. సృష్టించండి **styles.css** లోని _static/css_ డైరెక్టరీలో.

1. కొన్ని స్టైల్‌లతో _styles.css_ ఫైల్‌ను రూపొందించండి:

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

1. తర్వాత, _index.html_ ఫైల్‌ను రూపొందించండి:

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

    ఈ ఫైల్‌లోని టెంప్లేటింగ్‌ను పరిశీలించండి. ప్రిడిక్షన్ టెక్స్ట్ వంటి యాప్ అందించే వేరియబుళ్ల చుట్టూ ఉన్న 'మస్టాష్' సింటాక్స్‌ను గమనించండి: `{{}}`. ప్రిడిక్షన్‌ను `/predict` రూట్‌కు పంపే ఫారమ్ కూడా ఉంది.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. లో `app.py` ఈ కోడ్‌ను జోడించండి:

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

    > 💡 సూచన: ఈ ఉదాహరణలో డీబగ్ మోడ్‌ను ఆఫ్‌లో ఉంచండి. Flask అంతర్నిర్మిత సర్వర్ స్థానికంగా నేర్చుకోవడానికి మాత్రమే; ప్రొడక్షన్ హోస్టింగ్ కోసం కాదు.

మీరు `python app.py` లేదా `python3 app.py` నడిపితే, మీ వెబ్ సర్వర్ స్థానికంగా ప్రారంభమవుతుంది. అప్పుడు, UFOలు ఎక్కడ కనిపించాయో అనే మీ ఆసక్తికరమైన ప్రశ్నకు సమాధానం పొందేందుకు చిన్న ఫారమ్‌ను పూరించవచ్చు!

అలా చేయడానికి ముందు, ఈ భాగాలను పరిశీలించండి `app.py`:

1. మొదట, డిపెండెన్సీలు లోడ్ అవుతాయి, యాప్ ప్రారంభమవుతుంది.
1. ఆ తర్వాత, మోడల్ దిగుమతి అవుతుంది.
1. తర్వాత, హోమ్ రూట్‌లో index.html రెండర్ అవుతుంది.

ఈ `/predict` రూట్‌లో, ఫారమ్ సమర్పించినప్పుడు అనేక పనులు జరుగుతాయి:

1. ఫారమ్‌లో పేరున్న ప్రతి ఫీల్డ్‌కు సరిగ్గా ఒక్కో విలువ ఉందో లేదో యాప్ తనిఖీ చేస్తుంది. శిక్షణ డేటాకు సరిపోయేలా సెకన్ల విలువ 1 నుంచి 60 మధ్య ఉండాలి; అక్షాంశం -90 నుంచి 90 డిగ్రీల మధ్య, రేఖాంశం -180 నుంచి 180 డిగ్రీల మధ్య ఉండాలి. దశాంశ విలువలు అనుమతించబడతాయి. లేని, అదనపు, పునరావృతమైన, సంఖ్య కాని, పరిమితి లేని లేదా అనుమతించిన పరిధికి వెలుపల ఉన్న విలువల విషయంలో వివరణతో పాటు ఫారమ్ తిరిగి చూపబడుతుంది, అలాగే HTTP స్థితి `400` (చెల్లని అభ్యర్థన).
1. చెల్లుబాటు అయ్యే విలువలను, శిక్షణ డేటాలో ఉన్న అదే కాలమ్ పేర్లు, క్రమంతో కూడిన ఒక వరుస DataFrameలో ఉంచుతారు: `Seconds`, `Latitude`, `Longitude`. సమర్పించిన ఫారమ్‌లోని క్రమం ఫీచర్‌ల అర్థాన్ని మార్చదు.
2. చూపించాల్సిన దేశాల కోడ్‌లను మళ్లీ చదవగలిగే టెక్స్ట్‌గా మార్చి, ఆ విలువను టెంప్లేట్‌లో రెండర్ చేయడానికి index.htmlకు పంపిస్తారు.

Flask, పికిల్ చేసిన మోడల్‌తో ఈ విధంగా మోడల్‌ను ఉపయోగించడం చాలా సులభం. ప్రిడిక్షన్ పొందడానికి మోడల్‌కు పంపాల్సిన డేటా ఆకృతి ఏమిటో అర్థం చేసుకోవడమే కష్టమైన భాగం. అది మోడల్‌కు ఎలా శిక్షణ ఇచ్చారనే దానిపై ఆధారపడి ఉంటుంది. ఈ మోడల్‌లో ప్రిడిక్షన్ పొందడానికి మూడు డేటా పాయింట్లను క్రమంగా ఇన్‌పుట్ చేయాలి.

పూర్తయిన ఉదాహరణను తనిఖీ చేయడానికి, ఈ పాఠం డైరెక్టరీ నుంచి `python -m unittest discover -s solution/web-app -p test_app.py -v` నడపండి. ఈ పరీక్షలు పరిష్కార నోట్‌బుక్‌లోని Python సెల్‌లను తాత్కాలిక కాపీలో అమలు చేసి, వాటి స్వంత మోడల్‌ను రూపొందిస్తాయి. అలాగే చెల్లుబాటు అయ్యే ప్రిడిక్షన్‌లు, ఫీల్డ్‌ల క్రమం, చెల్లని ఇన్‌పుట్‌లు, మోడల్ స్థానం, డీబగ్ సెట్టింగ్‌లను తనిఖీ చేస్తాయి. ఇవి మీ మోడల్‌ను లేదా నోట్‌బుక్‌ను భర్తీ చేయవు.

వృత్తిపరమైన సందర్భంలో, మోడల్‌కు శిక్షణ ఇచ్చేవారికి, వెబ్ లేదా మొబైల్ యాప్‌లో దాన్ని ఉపయోగించేవారికి మధ్య మంచి సమాచార మార్పిడి ఎంత అవసరమో మీరు అర్థం చేసుకోవచ్చు. మన సందర్భంలో ఆ వ్యక్తి ఒక్కరే—మీరు!

---

## 🚀 సవాలు

నోట్‌బుక్‌లో పని చేసి, మోడల్‌ను Flask యాప్‌లోకి దిగుమతి చేసుకునే బదులు, Flask యాప్‌లోనే మోడల్‌కు శిక్షణ ఇవ్వవచ్చు! నోట్‌బుక్‌లోని మీ Python కోడ్‌ను, బహుశా డేటాను శుభ్రం చేసిన తర్వాత, మార్చి, `train`అనే రూట్‌లో యాప్‌లోనే మోడల్‌కు శిక్షణ ఇవ్వడానికి ప్రయత్నించండి. ఈ పద్ధతిని అనుసరించడంలో లాభనష్టాలు ఏమిటి?

## [పాఠం తర్వాత క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## సమీక్ష & స్వీయ అధ్యయనం

ML మోడళ్లను ఉపయోగించే వెబ్ యాప్‌ను నిర్మించడానికి అనేక మార్గాలు ఉన్నాయి. మెషిన్ లెర్నింగ్‌ను ఉపయోగించుకునే వెబ్ యాప్‌ను నిర్మించడానికి JavaScript లేదా Python‌ను ఎలా ఉపయోగించవచ్చో మార్గాల జాబితాను రూపొందించండి. ఆర్కిటెక్చర్‌ను పరిగణించండి: మోడల్ యాప్‌లోనే ఉండాలా లేదా క్లౌడ్‌లో ఉండాలా? రెండోది అయితే, దాన్ని ఎలా యాక్సెస్ చేస్తారు? మెషిన్ లెర్నింగ్ ఆధారిత వెబ్ పరిష్కారానికి ఆర్కిటెక్చరల్ మోడల్‌ను గీయండి.

## అసైన్‌మెంట్

[వేరే మోడల్‌ను ప్రయత్నించండి](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->