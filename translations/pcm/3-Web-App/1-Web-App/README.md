# Build Web App wey go use ML Model

For dis lesson, you go train ML model with dataset wey no be ordinary at all: _UFO sightings for di last one century_, wey dem source from NUFORC database.

You go learn:

- How to 'pickle' model wey don train
- How to use dat model inside Flask app

We go continue to use notebook take clean data and train our model, but you fit go one step further by trying to use model 'for real world', as dem talk am: inside web app.

To do dis, you need build web app with Flask.

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Building app

Different ways dey to build web apps wey go use machine learning models. Your web architecture fit affect how dem train your model. Imagine say you dey work for company wey data science team don train model wey dem want make you use for app.

### Things to consider

Plenty questions dey wey you need ask:

- **Na web app or mobile app??** If you dey build mobile app or you need use the model for IoT situation, you fit use [TensorFlow Lite](https://www.tensorflow.org/lite/) and use the model for Android or iOS app.
- **Where the model go dey??** For cloud or for local machine?
- **Offline support.** The app need work when internet no dey?
- **Which technology dem use train the model??** The technology wey dem choose fit affect the tools wey you need use.
    - **Using TensorFlow.** For example, if you dey train model with TensorFlow, dat ecosystem get option to convert TensorFlow model make web app fit use am with [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Using PyTorch.** If you dey build model with library like [PyTorch](https://pytorch.org/), you fit export am as [ONNX](https://onnx.ai/) (Open Neural Network Exchange) format wey JavaScript web apps fit use, wey fit use the [Onnx Runtime](https://www.onnxruntime.ai/). We go explore dis option for future lesson for model wey dem train with Scikit-learn.
    - **Using Lobe.ai or Azure Custom Vision.** If you dey use ML SaaS (Software as a Service) system like [Lobe.ai](https://lobe.ai/) or [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) to train model, dis kind software get ways to export the model for plenty platforms, including to build custom API wey your online app fit call for cloud.

You fit still build complete Flask web app wey go fit train the model by itself inside web browser. You fit do dis too with TensorFlow.js for JavaScript environment.

For wetin we wan do, since we don dey use Python-based notebooks, make we check the steps wey you need take to export trained model from notebook like dis to format wey web app wey dem build with Python fit read.

## Tools

For dis task, you need two tools: Flask and Pickle. Dem both dey work with Python.

✅ Wetin be [Flask](https://palletsprojects.com/p/flask/)? The people wey create am call am 'micro-framework'. Flask give you the basic features of web frameworks with Python and templating engine to build web pages. Check [dis Learn module](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) to practise how to build with Flask.

✅ Wetin be [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 na Python module wey dey serialize and de-serialize Python object structure. When you 'pickle' model, you dey serialize or flatten im structure so web fit use am. Take care: pickle no secure by itself, so be careful if dem ask you to 'un-pickle' file. Pickled file get suffix `.pkl`.

## Exercise - clean your data

For dis lesson, you go use data from 80,000 UFO sightings wey [NUFORC](https://nuforc.org) (The National UFO Reporting Center)gather. Some descriptions of UFO sightings for dis data dey interesting, for example:

- **Long example description.** "One man come out from beam of light wey shine for grassy field for night, then e run go Texas Instruments parking lot".
- **Short example description.** "the lights chase us".

The [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) spreadsheet get columns about the `city`, `state` and `country` where the sighting happen, the thing's `shape` and im `latitude` and `longitude`.

For the empty [notebook](notebook.ipynb) wey dey inside dis lesson:

1. import `pandas`, `matplotlib`, and `numpy` as you do for previous lessons, then import ufos spreadsheet. You fit check sample dataset:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Convert the ufos data to small dataframe with new titles. Check the unique values for the `Country` field.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Now you fit reduce the amount of data we need handle by removing any null values and importing only sightings wey last between 1 and 60 seconds:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Import Scikit-learn `LabelEncoder` library to convert country text values to number:

    ✅ LabelEncoder dey encode data in alphabetical order

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Your data suppose look like dis:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Exercise - build your model

Now you fit prepare to train model by dividing the data into training and testing groups.

1. Choose the three features wey you wan train with as your X vector, and y vector go be the `Country`. You wan fit input `Seconds`, `Latitude` and `Longitude` and get country ID back.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Train your model with logistic regression:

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

The accuracy no bad **(about 95%)**, as we expect, because `Country` and `Latitude/Longitude` dey correlate.

The model wey you create no really revolutionary, because you suppose fit work out a `Country` from im `Latitude` and `Longitude`, but e na good exercise to try train with raw data wey you clean and export, then use dis model for web app.

## Exercise - 'pickle' your model

Now, na time to _pickle_ your model! You fit do am with small number of code lines. Once e don _pickle_, load your pickled model and test am with sample data array wey get values for seconds, latitude and longitude,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

The model return **'3'**, wey na country code for UK. Wild! 👽

Load only pickle file wey you create yourself or get from source wey you trust: loading pickle fit run Python code. Train and save the model for the same Python environment wey you use for Flask, make the library versions match.

> **Keep dis as local learning demo.** The app set `debug=False`, but Flask built-in development server still dey meant for local practice, no be production. No expose am as public service; for deployment, follow the [Flask production guidance](https://flask.palletsprojects.com/en/stable/deploying/).

## Exercise - build Flask app

Now you fit build Flask app wey go call your model and return similar results, but in way wey look better.

1. Start by creating folder wey dem call **web-app** beside the _notebook.ipynb_ file wey your _ufo-model.pkl_ file dey inside.

1. Create three more folders inside dat folder: **static**, wey get folder **css** inside am, and **templates**. You suppose get dis files and directories now:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Check the solution folder to see how the finished app look

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. The first file to create inside _web-app_ folder na **requirements.txt** file. Like _package.json_ for JavaScript app, dis file list the dependencies wey app need. Inside **requirements.txt** add these lines:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Now, run dis file by going inside _web-app_:

    ```bash
    cd web-app
    ```

1. For your terminal, type `pip install`, to install the libraries wey dey listed inside _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Now, you don ready to create three more files to finish the app:

    1. Create **app.py** for the root folder.
    2. Create **index.html** inside _templates_ directory.
    3. Create **styles.css** inside _static/css_ directory.

1. Add some styles to the _styles.css_ file:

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

1. Next, add content to the _index.html_ file:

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

    Check the templating for dis file. Notice the 'mustache' syntax around variables wey the app go provide, like prediction text: `{{}}`. E get form too wey post prediction to the `/predict` route.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Inside `app.py` add dis:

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

    > 💡 Tip: leave debug mode off for dis example. Flask built-in server na for local learning, no be for production hosting.

If you run `python app.py` or `python3 app.py` - your web server go start up for your own machine, and you fit fill short form to get answer to your big question about where people don sight UFO!

Before you do dat, check the parts of `app.py`:

1. First, e load the dependencies and start the app.
1. Then, e import the model.
1. Then, e render index.html for the home route.

For the `/predict` route, some things happen when dem post the form:

1. The app check say the form get exactly one value for each named field. Seconds must dey between 1 and 60, same as the training data; latitude must dey between -90 and 90 degrees, and longitude between -180 and 180 degrees. Decimal values dey accepted. If value no dey, extra, repeated, no be number, no finite, or outside the range, the app return the form with explanation and HTTP status `400` (bad request).
1. Valid values go enter one-row DataFrame with the same column names and order as the training data: `Seconds`, `Latitude`, `Longitude`. The order wey the form values enter no change the meaning of the features.
2. The app go show the Countries wey we wan display as readable text from their predicted country code, and send dat value back to index.html to render inside the template.

To use model this way with Flask and pickled model no too hard. The hardest part na to understand the shape of the data wey you must send to the model to get prediction. E all depend on how dem train the model. Dis model need three data points as input to get prediction.

To check the finished example, run `python -m unittest discover -s solution/web-app -p test_app.py -v` from dis lesson directory. The tests run the Python cells from the solution notebook inside temporary copy, create their own model, and check valid predictions, field order, invalid inputs, model location, and debug setting. Dem no go overwrite your model or notebook.

For professional work, you fit see why good communication between the people wey train the model and people wey use am for web or mobile app matter. For our own case, na only one person dey involved: you!

---

## 🚀 Challenge

Instead make you work for notebook and import the model enter the Flask app, you fit train the model right inside the Flask app! Try convert your Python code for notebook, maybe after dem don clean your data, to train the model from inside the app for one route wey dem call `train`. Wetin be the advantages and disadvantages of using this method?

## [Quiz after lecture](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Review and Self-Study

Plenty ways dey to build web app wey go use ML models. Make list of the ways you fit use JavaScript or Python build web app to use machine learning. Think about the architecture: make the model remain inside the app or make e dey cloud? If na the second one, how you go access am? Draw one architecture model for an applied ML web solution.

## Assignment

[Try another model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->