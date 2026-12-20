# បង្កើតកម្មវិធីបណ្ដាញដើម្បីប្រើម៉ូដែល ML

ក្នុងមេរៀននេះ អ្នកនឹងបង្វឹកម៉ូដែល ML លើសំណុំទិន្នន័យមួយដែលប្លែកអស្ចារ្យ៖ _ការមើលឃើញ UFO ក្នុងរយៈពេលមួយសតវត្សរ៍កន្លងមក_, ដែលបានមកពីមូលដ្ឋានទិន្នន័យរបស់ NUFORC។

អ្នកនឹងរៀន៖

- របៀប «pickle» ម៉ូដែលដែលបានបង្វឹករួច
- របៀបប្រើម៉ូដែលនោះក្នុងកម្មវិធី Flask

យើងនឹងបន្តប្រើ notebook ដើម្បីសម្អាតទិន្នន័យ និងបង្វឹកម៉ូដែលរបស់យើង ប៉ុន្តែអ្នកអាចបន្តដំណើរការនេះមួយជំហានទៀត ដោយសាកល្បងប្រើម៉ូដែល «នៅក្នុងពិភពពិត» ឬនិយាយម្យ៉ាងទៀត គឺក្នុងកម្មវិធីបណ្ដាញ។

ដើម្បីធ្វើដូច្នេះ អ្នកត្រូវបង្កើតកម្មវិធីបណ្ដាញដោយប្រើ Flask។

## [សំណួរមុនមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## ការបង្កើតកម្មវិធី

មានវិធីជាច្រើនក្នុងការបង្កើតកម្មវិធីបណ្ដាញសម្រាប់ប្រើម៉ូដែលរៀនម៉ាស៊ីន។ ស្ថាបត្យកម្មបណ្ដាញរបស់អ្នកអាចជះឥទ្ធិពលដល់របៀបបង្វឹកម៉ូដែលរបស់អ្នក។ ស្រមៃថាអ្នកកំពុងធ្វើការនៅក្នុងអាជីវកម្មមួយដែលក្រុមវិទ្យាសាស្ត្រទិន្នន័យបានបង្វឹកម៉ូដែលមួយ ហើយពួកគេចង់ឱ្យអ្នកប្រើវាក្នុងកម្មវិធី។

### ចំណុចដែលត្រូវពិចារណា

មានសំណួរជាច្រើនដែលអ្នកត្រូវសួរ៖

- **តើវាជាកម្មវិធីបណ្ដាញ ឬកម្មវិធីទូរសព្ទ??** ប្រសិនបើអ្នកកំពុងបង្កើតកម្មវិធីទូរសព្ទ ឬត្រូវប្រើម៉ូដែលក្នុងបរិបទ IoT អ្នកអាចប្រើ [TensorFlow Lite](https://www.tensorflow.org/lite/) ហើយប្រើម៉ូដែលក្នុងកម្មវិធី Android ឬ iOS។
- **តើម៉ូដែលនឹងស្ថិតនៅទីណា??** នៅលើ cloud ឬក្នុងមូលដ្ឋាន?
- **ការគាំទ្រក្រៅបណ្ដាញ.** តើកម្មវិធីត្រូវតែដំណើរការក្រៅបណ្ដាញដែរឬទេ?
- **តើបច្ចេកវិទ្យាអ្វីត្រូវបានប្រើដើម្បីបង្វឹកម៉ូដែល??** បច្ចេកវិទ្យាដែលបានជ្រើសរើសអាចជះឥទ្ធិពលដល់ឧបករណ៍ដែលអ្នកត្រូវប្រើ។
    - **ការប្រើ TensorFlow.** ឧទាហរណ៍ ប្រសិនបើអ្នកកំពុងបង្វឹកម៉ូដែលដោយប្រើ TensorFlow ប្រព័ន្ធអេកូឡូស៊ីនោះផ្ដល់លទ្ធភាពបម្លែងម៉ូដែល TensorFlow សម្រាប់ប្រើក្នុងកម្មវិធីបណ្ដាញ ដោយប្រើ [TensorFlow.js](https://www.tensorflow.org/js/).
    - **ការប្រើ PyTorch.** ប្រសិនបើអ្នកកំពុងបង្កើតម៉ូដែលដោយប្រើបណ្ណាល័យដូចជា [PyTorch](https://pytorch.org/)អ្នកអាចនាំចេញវាជា [ONNX](https://onnx.ai/) (ទម្រង់ Open Neural Network Exchange) សម្រាប់ប្រើក្នុងកម្មវិធីបណ្ដាញ JavaScript ដែលអាចប្រើ [Onnx Runtime](https://www.onnxruntime.ai/)។ ជម្រើសនេះនឹងត្រូវសិក្សានៅក្នុងមេរៀននាពេលអនាគត សម្រាប់ម៉ូដែលដែលបានបង្វឹកដោយ Scikit-learn។
    - **ការប្រើ Lobe.ai ឬ Azure Custom Vision.** ប្រសិនបើអ្នកប្រើប្រព័ន្ធ ML SaaS (Software as a Service) ដូចជា [Lobe.ai](https://lobe.ai/) ឬ [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) ដើម្បីបង្វឹកម៉ូដែល កម្មវិធីប្រភេទនេះផ្ដល់វិធីនាំចេញម៉ូដែលសម្រាប់វេទិកាជាច្រើន រួមទាំងការបង្កើត API ផ្ទាល់ខ្លួនដែលកម្មវិធីអនឡាញរបស់អ្នកអាចហៅសួរតាម cloud បាន។

អ្នកក៏អាចបង្កើតកម្មវិធីបណ្ដាញ Flask ទាំងមូលដែលអាចបង្វឹកម៉ូដែលដោយផ្ទាល់ក្នុងកម្មវិធីរុករកបណ្ដាញបានដែរ។ វាក៏អាចធ្វើបានដោយប្រើ TensorFlow.js ក្នុងបរិបទ JavaScript ផងដែរ។

សម្រាប់គោលបំណងរបស់យើង ដោយសារយើងបានធ្វើការជាមួយ notebook ដែលផ្អែកលើ Python សូមស្វែងយល់ពីជំហានដែលអ្នកត្រូវធ្វើ ដើម្បីនាំចេញម៉ូដែលដែលបានបង្វឹកពី notebook បែបនេះ ទៅជាទម្រង់ដែលកម្មវិធីបណ្ដាញដែលបង្កើតដោយ Python អាចអានបាន។

## ឧបករណ៍

សម្រាប់កិច្ចការនេះ អ្នកត្រូវការឧបករណ៍ពីរ៖ Flask និង Pickle ដែលទាំងពីរដំណើរការលើ Python។

✅ តើអ្វីទៅជា [Flask](https://palletsprojects.com/p/flask/)? អ្នកបង្កើតរបស់វាកំណត់ Flask ថាជា «micro-framework»។ វាផ្ដល់មុខងារមូលដ្ឋានរបស់ web framework ដោយប្រើ Python និងម៉ាស៊ីនបង្កើតទំព័រតាមគំរូ ដើម្បីបង្កើតទំព័របណ្ដាញ។ សូមមើល [ម៉ូឌុល Learn នេះ](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) ដើម្បីអនុវត្តការបង្កើតកម្មវិធីដោយប្រើ Flask។

✅ តើអ្វីទៅជា [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 គឺជាម៉ូឌុល Python ដែលធ្វើសេរៀល និងបំប្លែងត្រឡប់មកវិញនូវរចនាសម្ព័ន្ធវត្ថុ Python។ នៅពេលអ្នក «pickle» ម៉ូដែល អ្នកធ្វើសេរៀល ឬបង្រួមរចនាសម្ព័ន្ធរបស់វា ដើម្បីប្រើលើបណ្ដាញ។ សូមប្រុងប្រយ័ត្ន៖ pickle មិនមានសុវត្ថិភាពពីកំណើតទេ ដូច្នេះត្រូវប្រុងប្រយ័ត្ន ប្រសិនបើត្រូវបានស្នើឱ្យ «un-pickle» ឯកសារមួយ។ ឯកសារ pickle មានបច្ច័យ `.pkl`.

## លំហាត់ - សម្អាតទិន្នន័យរបស់អ្នក

ក្នុងមេរៀននេះ អ្នកនឹងប្រើទិន្នន័យពីការមើលឃើញ UFO ចំនួន 80,000 លើក ដែលប្រមូលដោយ [NUFORC](https://nuforc.org) (មជ្ឈមណ្ឌលរាយការណ៍ UFO ជាតិ)។ ទិន្នន័យនេះមានការពិពណ៌នាគួរឱ្យចាប់អារម្មណ៍មួយចំនួនអំពីការមើលឃើញ UFO ឧទាហរណ៍៖

- **ការពិពណ៌នាឧទាហរណ៍វែង.** «បុរសម្នាក់ចេញមកពីកាំពន្លឺដែលចាំងលើវាលស្មៅនៅពេលយប់ ហើយគាត់រត់ទៅកាន់ចំណតរថយន្តរបស់ Texas Instruments»។
- **ការពិពណ៌នាឧទាហរណ៍ខ្លី.** «ពន្លឺទាំងនោះដេញតាមពួកយើង»។

ឯកសារ [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) រួមមានជួរឈរអំពី `city`, `state` និង `country` ទីតាំងដែលបានឃើញ និង `shape` របស់វត្ថុនោះ ព្រមទាំង `latitude` និង `longitude`.

ក្នុង [notebook](notebook.ipynb) ទទេដែលមានក្នុងមេរៀននេះ៖

1. នាំចូល `pandas`, `matplotlib`និង `numpy` ដូចដែលអ្នកបានធ្វើក្នុងមេរៀនមុនៗ ហើយនាំចូលសៀវភៅបញ្ជី ufos។ អ្នកអាចមើលសំណុំទិន្នន័យគំរូបាន៖

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. បម្លែងទិន្នន័យ ufos ទៅជា dataframe តូចមួយដែលមានចំណងជើងថ្មី។ ពិនិត្យតម្លៃផ្សេងៗគ្នានៅក្នុងវាល `Country` ។

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. ឥឡូវនេះ អ្នកអាចកាត់បន្ថយទិន្នន័យដែលយើងត្រូវដំណើរការ ដោយលុបតម្លៃ null ទាំងអស់ ហើយនាំចូលតែការមើលឃើញដែលមានរយៈពេលពី 1-60 វិនាទីប៉ុណ្ណោះ៖

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. នាំចូល `LabelEncoder` របស់ Scikit-learn ដើម្បីបម្លែងតម្លៃអត្ថបទរបស់ប្រទេសទៅជាលេខ៖

    ✅ LabelEncoder អ៊ិនកូដទិន្នន័យតាមលំដាប់អក្ខរក្រម

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    ទិន្នន័យរបស់អ្នកគួរតែមើលទៅដូចនេះ៖

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## លំហាត់ - បង្កើតម៉ូដែលរបស់អ្នក

ឥឡូវនេះ អ្នកអាចត្រៀមបង្វឹកម៉ូដែល ដោយបែងចែកទិន្នន័យជាក្រុមបង្វឹក និងក្រុមសាកល្បង។

1. ជ្រើសរើសលក្ខណៈពិសេសបីដែលអ្នកចង់ប្រើសម្រាប់បង្វឹកជា​វ៉ិចទ័រ X របស់អ្នក ហើយវ៉ិចទ័រ y នឹងជា `Country`។ អ្នកចង់អាចបញ្ចូល `Seconds`, `Latitude` និង `Longitude` ហើយទទួលបានលេខសម្គាល់ប្រទេសត្រឡប់មកវិញ។

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. បង្វឹកម៉ូដែលរបស់អ្នកដោយប្រើ logistic regression៖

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

ភាពត្រឹមត្រូវមិនអន់ទេ **(ប្រហែល 95%)**, ដែលមិនគួរឱ្យភ្ញាក់ផ្អើលទេ ព្រោះ `Country` និង `Latitude/Longitude` មានទំនាក់ទំនងគ្នា។

ម៉ូដែលដែលអ្នកបានបង្កើតមិនសូវមានអ្វីថ្មីទេ ព្រោះអ្នកគួរតែអាចទាយបានថា `Country` ពី `Latitude` និង `Longitude`របស់វា ប៉ុន្តែវាជាការអនុវត្តដ៏ល្អក្នុងការសាកល្បងបង្វឹកពីទិន្នន័យដើមដែលអ្នកបានសម្អាត នាំចេញ ហើយបន្ទាប់មកប្រើម៉ូដែលនេះក្នុងកម្មវិធីបណ្ដាញ។

## លំហាត់ - «pickle» ម៉ូដែលរបស់អ្នក

ឥឡូវនេះ ដល់ពេល _pickle_ ម៉ូដែលរបស់អ្នកហើយ! អ្នកអាចធ្វើដូច្នេះបានដោយប្រើកូដតែពីរបីបន្ទាត់។ នៅពេលវាត្រូវបាន _pickle រួច_, សូមផ្ទុកម៉ូដែល pickle របស់អ្នក ហើយសាកល្បងវាជាមួយអារេទិន្នន័យគំរូដែលមានតម្លៃសម្រាប់វិនាទី រយៈទទឹង និងរយៈបណ្ដោយ

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

ម៉ូដែលត្រឡប់មកវិញជា **'3'**, ដែលជាកូដប្រទេសរបស់ចក្រភពអង់គ្លេស។ ចម្លែកមែន! 👽! 👽

ផ្ទុកតែឯកសារ pickle ដែលអ្នកបានបង្កើតដោយខ្លួនឯង ឬទទួលបានពីប្រភពដែលទុកចិត្តបានប៉ុណ្ណោះ៖ ការផ្ទុក pickle អាចប្រតិបត្តិកូដ Python បាន។ បង្វឹក និងរក្សាទុកម៉ូដែលក្នុងបរិស្ថាន Python ដូចគ្នានឹងបរិស្ថានដែលអ្នកប្រើសម្រាប់ Flask ដើម្បីឱ្យកំណែបណ្ណាល័យត្រូវគ្នា។

> **ប្រើវាជាការបង្ហាញសិក្សាក្នុងមូលដ្ឋានប៉ុណ្ណោះ.** កម្មវិធីកំណត់ `debug=False`ប៉ុន្តែម៉ាស៊ីនមេអភិវឌ្ឍន៍ដែលមានស្រាប់ក្នុង Flask នៅតែមានគោលបំណងសម្រាប់ការអនុវត្តក្នុងមូលដ្ឋាន មិនមែនសម្រាប់ប្រើប្រាស់ក្នុងផលិតកម្មទេ។ កុំបង្ហាញវាជាសេវាសាធារណៈឡើយ។ សម្រាប់ការដាក់ឱ្យប្រើប្រាស់ សូមអនុវត្តតាមការណែនាំផលិតកម្មរបស់ [Flask](https://flask.palletsprojects.com/en/stable/deploying/).

## លំហាត់ - បង្កើតកម្មវិធី Flask

ឥឡូវនេះ អ្នកអាចបង្កើតកម្មវិធី Flask ដើម្បីហៅម៉ូដែលរបស់អ្នក និងត្រឡប់លទ្ធផលស្រដៀងគ្នា ប៉ុន្តែមានរូបរាងទាក់ទាញជាងមុន។

1. ចាប់ផ្ដើមដោយបង្កើតថតមួយឈ្មោះ **web-app** នៅជាប់នឹងឯកសារ _notebook.ipynb_ ដែលមានឯកសារ _ufo-model.pkl_ របស់អ្នក។

1. ក្នុងថតនោះ បង្កើតថតបន្ថែមបីទៀត៖ **static**, ដែលមានថតមួយឈ្មោះ **css** នៅក្នុងនោះ និង **templates**. ឥឡូវនេះ អ្នកគួរតែមានឯកសារ និងថតដូចខាងក្រោម៖

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ សូមមើលថត solution ដើម្បីឃើញកម្មវិធីដែលបានបញ្ចប់

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. ឯកសារដំបូងដែលត្រូវបង្កើតក្នុងថត _web-app_ គឺ **requirements.txt** ។ ដូចជា _package.json_ ក្នុងកម្មវិធី JavaScript ឯកសារនេះរាយបញ្ជី dependency ដែលកម្មវិធីត្រូវការ។ ក្នុង **requirements.txt** សូមបន្ថែមបន្ទាត់ទាំងនេះ៖

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. ឥឡូវនេះ ដំណើរការឯកសារនេះដោយចូលទៅកាន់ _web-app_:

    ```bash
    cd web-app
    ```

1. ក្នុង terminal របស់អ្នក វាយ `pip install`ដើម្បីដំឡើងបណ្ណាល័យដែលបានរាយក្នុង _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. ឥឡូវនេះ អ្នកត្រៀមបង្កើតឯកសារបន្ថែមបីទៀតដើម្បីបញ្ចប់កម្មវិធីហើយ៖

    1. បង្កើត **app.py** នៅក្នុងថត root។
    2. បង្កើត **index.html** ក្នុង _templates_ ។
    3. បង្កើត **styles.css** ក្នុង _static/css_ ។

1. សរសេរ _styles.css_ ដោយបន្ថែមរចនាប័ទ្មមួយចំនួន៖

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

1. បន្ទាប់មក សរសេរ _index.html_ ៖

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

    សូមមើលការប្រើ templating ក្នុងឯកសារនេះ។ សង្កេតមើលវាក្យសម្ពន្ធ «mustache» នៅជុំវិញអថេរដែលកម្មវិធីនឹងផ្ដល់ឱ្យ ដូចជាអត្ថបទព្យាករណ៍៖ `{{}}`។ ក៏មានទម្រង់មួយដែលផ្ញើការព្យាករណ៍ទៅកាន់ route `/predict` ។

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. ក្នុង `app.py` បន្ថែម៖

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

    > 💡 គន្លឹះ៖ សម្រាប់ឧទាហរណ៍នេះ សូមបិទ debug mode។ ម៉ាស៊ីនមេដែលមានស្រាប់ក្នុង Flask គឺសម្រាប់រៀនក្នុងមូលដ្ឋាន មិនមែនសម្រាប់បង្ហោះក្នុងផលិតកម្មទេ។

ប្រសិនបើអ្នកដំណើរការ `python app.py` ឬ `python3 app.py` ម៉ាស៊ីនមេបណ្ដាញរបស់អ្នកនឹងចាប់ផ្ដើមដំណើរការនៅក្នុងមូលដ្ឋាន ហើយអ្នកអាចបំពេញទម្រង់ខ្លីមួយ ដើម្បីទទួលបានចម្លើយចំពោះសំណួរដែលអ្នកចង់ដឹងអំពីទីតាំងដែលមានអ្នកប្រទះឃើញ UFO!

មុននឹងធ្វើដូច្នោះ សូមមើលផ្នែកនានានៃ `app.py`:

1. ដំបូង dependency ត្រូវបានផ្ទុក ហើយកម្មវិធីចាប់ផ្ដើមដំណើរការ។
1. បន្ទាប់មក ម៉ូដែលត្រូវបាននាំចូល។
1. បន្ទាប់មក index.html ត្រូវបានបង្ហាញនៅលើ home route។

នៅលើ route `/predict` មានរឿងជាច្រើនកើតឡើងនៅពេលបញ្ជូនទម្រង់៖

1. កម្មវិធីពិនិត្យថាទម្រង់មានតម្លៃតែមួយគត់សម្រាប់វាលដែលមានឈ្មោះនីមួយៗ។ ចំនួនវិនាទីត្រូវមានចន្លោះពី 1 ដល់ 60 ដូចទិន្នន័យបង្វឹក។ រយៈទទឹងត្រូវមានចន្លោះពី -90 ដល់ 90 ដឺក្រេ ហើយរយៈបណ្ដោយត្រូវមានចន្លោះពី -180 ដល់ 180 ដឺក្រេ។ អនុញ្ញាតតម្លៃទសភាគ។ តម្លៃដែលបាត់បង់ មានលើស មានស្ទួន មិនមែនជាលេខ មិនមែនជាចំនួនកំណត់ ឬនៅក្រៅចន្លោះ នឹងធ្វើឱ្យទម្រង់ត្រូវបានបង្ហាញឡើងវិញជាមួយការពន្យល់ និងស្ថានភាព HTTP `400` (សំណើមិនត្រឹមត្រូវ).
1. តម្លៃត្រឹមត្រូវត្រូវបានដាក់ក្នុង DataFrame មួយជួរ ដែលមានឈ្មោះជួរឈរ និងលំដាប់ដូចគ្នានឹងទិន្នន័យបង្វឹក៖ `Seconds`, `Latitude`, `Longitude`។ លំដាប់វាលដែលបានបញ្ជូនក្នុងទម្រង់មិនផ្លាស់ប្ដូរអត្ថន័យរបស់លក្ខណៈពិសេសទេ។
2. ឈ្មោះប្រទេសដែលយើងចង់បង្ហាញត្រូវបានបម្លែងជាអត្ថបទងាយអានឡើងវិញ ពីកូដប្រទេសដែលបានព្យាករណ៍ ហើយតម្លៃនោះត្រូវបានផ្ញើត្រឡប់ទៅ index.html ដើម្បីបង្ហាញក្នុង template។

ការប្រើម៉ូដែលតាមវិធីនេះ ដោយប្រើ Flask និងម៉ូដែលដែលបាន pickle គឺសាមញ្ញគួរសម។ ចំណុចដែលពិបាកបំផុតគឺការយល់ថាទិន្នន័យដែលត្រូវបញ្ជូនទៅម៉ូដែលដើម្បីទទួលបានការព្យាករណ៍មានទម្រង់យ៉ាងដូចម្ដេច។ វាអាស្រ័យទាំងស្រុងលើរបៀបដែលម៉ូដែលត្រូវបានបង្វឹក។ ម៉ូដែលនេះត្រូវការបញ្ចូលចំណុចទិន្នន័យបី ដើម្បីទទួលបានការព្យាករណ៍។

ដើម្បីពិនិត្យមើលឧទាហរណ៍ដែលបានបញ្ចប់ សូមដំណើរការ `python -m unittest discover -s solution/web-app -p test_app.py -v` ពីថតមេរៀននេះ។ ការសាកល្បងប្រតិបត្តិក្រឡា Python ក្នុង notebook ដំណោះស្រាយនៅក្នុងច្បាប់ចម្លងបណ្ដោះអាសន្ន បង្កើតម៉ូដែលដោយខ្លួនឯង ហើយពិនិត្យការព្យាករណ៍ត្រឹមត្រូវ លំដាប់វាល ធាតុបញ្ចូលមិនត្រឹមត្រូវ ទីតាំងម៉ូដែល និងការកំណត់ debug។ វាមិនសរសេរជាន់លើម៉ូដែល ឬ notebook របស់អ្នកទេ។

ក្នុងបរិយាកាសវិជ្ជាជីវៈ អ្នកអាចឃើញថាការទំនាក់ទំនងល្អមានសារៈសំខាន់យ៉ាងណា រវាងអ្នកបង្វឹកម៉ូដែល និងអ្នកប្រើប្រាស់វាក្នុងកម្មវិធីបណ្ដាញ ឬទូរសព្ទ។ ក្នុងករណីរបស់យើង មានតែមនុស្សម្នាក់ប៉ុណ្ណោះ គឺអ្នក!

---

## 🚀 ការប្រកួតប្រជែង

ជំនួសឱ្យការធ្វើការនៅក្នុង notebook ហើយនាំចូលម៉ូដែលទៅក្នុងកម្មវិធី Flask អ្នកអាចបណ្តុះបណ្តាលម៉ូដែលដោយផ្ទាល់នៅក្នុងកម្មវិធី Flask! សាកល្បងបម្លែងកូដ Python របស់អ្នកនៅក្នុង notebook ប្រហែលជាបន្ទាប់ពីសម្អាតទិន្នន័យរួច ដើម្បីបណ្តុះបណ្តាលម៉ូដែលពីក្នុងកម្មវិធី តាមរយៈ route មួយដែលមានឈ្មោះថា `train`។ តើការប្រើវិធីសាស្ត្រនេះមានគុណសម្បត្តិ និងគុណវិបត្តិអ្វីខ្លះ?

## [សំណួរសាកល្បងក្រោយការបង្រៀន](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## ពិនិត្យឡើងវិញ និងសិក្សាដោយខ្លួនឯង

មានវិធីជាច្រើនក្នុងការបង្កើតកម្មវិធី web ដើម្បីប្រើប្រាស់ម៉ូដែល ML។ ចូររាយបញ្ជីវិធីដែលអ្នកអាចប្រើ JavaScript ឬ Python ដើម្បីបង្កើតកម្មវិធី web ដែលប្រើប្រាស់ machine learning។ សូមពិចារណាអំពីស្ថាបត្យកម្ម៖ តើម៉ូដែលគួរតែស្ថិតនៅក្នុងកម្មវិធី ឬដំណើរការនៅលើ cloud? ប្រសិនបើជាជម្រើសទីពីរ តើអ្នកនឹងចូលប្រើវាដោយរបៀបណា? ចូរគូរគំរូស្ថាបត្យកម្មសម្រាប់ដំណោះស្រាយ web ដែលប្រើ ML ក្នុងការអនុវត្ត។

## កិច្ចការ

[សាកល្បងម៉ូដែលផ្សេងទៀត](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->