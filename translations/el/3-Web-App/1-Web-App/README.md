# Δημιουργία διαδικτυακής εφαρμογής για χρήση μοντέλου ML

Σε αυτό το μάθημα, θα εκπαιδεύσετε ένα μοντέλο ML σε ένα σύνολο δεδομένων που είναι εξωπραγματικό: _παρατηρήσεις UFO τον τελευταίο αιώνα_, που προέρχονται από τη βάση δεδομένων της NUFORC.

Θα μάθετε:

- Πώς να «πακετάρετε» ένα εκπαιδευμένο μοντέλο με pickle
- Πώς να χρησιμοποιήσετε αυτό το μοντέλο σε μια εφαρμογή Flask

Θα συνεχίσουμε να χρησιμοποιούμε σημειωματάρια για τον καθαρισμό δεδομένων και την εκπαίδευση του μοντέλου μας, αλλά μπορείτε να προχωρήσετε τη διαδικασία ένα βήμα παραπέρα, εξερευνώντας τη χρήση ενός μοντέλου «στο πεδίο», τρόπον τινά: σε μια διαδικτυακή εφαρμογή.

Για να το κάνετε αυτό, πρέπει να δημιουργήσετε μια διαδικτυακή εφαρμογή με Flask.

## [Κουίζ πριν από το μάθημα](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Δημιουργία εφαρμογής

Υπάρχουν αρκετοί τρόποι για να δημιουργήσετε διαδικτυακές εφαρμογές που χρησιμοποιούν μοντέλα μηχανικής μάθησης. Η αρχιτεκτονική του ιστού σας μπορεί να επηρεάσει τον τρόπο με τον οποίο εκπαιδεύεται το μοντέλο σας. Φανταστείτε ότι εργάζεστε σε μια επιχείρηση όπου η ομάδα επιστήμης δεδομένων έχει εκπαιδεύσει ένα μοντέλο που θέλει να χρησιμοποιήσετε σε μια εφαρμογή.

### Παράγοντες που πρέπει να λάβετε υπόψη

Υπάρχουν πολλές ερωτήσεις που πρέπει να κάνετε:

- **Πρόκειται για διαδικτυακή εφαρμογή ή εφαρμογή για κινητά?** Αν δημιουργείτε εφαρμογή για κινητά ή χρειάζεται να χρησιμοποιήσετε το μοντέλο σε περιβάλλον IoT, θα μπορούσατε να χρησιμοποιήσετε το [TensorFlow Lite](https://www.tensorflow.org/lite/) και να χρησιμοποιήσετε το μοντέλο σε εφαρμογή Android ή iOS.
- **Πού θα βρίσκεται το μοντέλο?** Στο cloud ή τοπικά;
- **Υποστήριξη εκτός σύνδεσης.** Πρέπει η εφαρμογή να λειτουργεί εκτός σύνδεσης;
- **Ποια τεχνολογία χρησιμοποιήθηκε για την εκπαίδευση του μοντέλου?** Η επιλεγμένη τεχνολογία μπορεί να επηρεάσει τα εργαλεία που θα χρειαστεί να χρησιμοποιήσετε.
    - **Χρήση του TensorFlow.** Αν εκπαιδεύετε ένα μοντέλο με το TensorFlow, για παράδειγμα, αυτό το οικοσύστημα παρέχει τη δυνατότητα μετατροπής ενός μοντέλου TensorFlow για χρήση σε διαδικτυακή εφαρμογή με τη χρήση του [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Χρήση του PyTorch.** Αν δημιουργείτε ένα μοντέλο χρησιμοποιώντας μια βιβλιοθήκη όπως το [PyTorch](https://pytorch.org/), έχετε τη δυνατότητα να το εξαγάγετε σε μορφή [ONNX](https://onnx.ai/) (Open Neural Network Exchange) για χρήση σε διαδικτυακές εφαρμογές JavaScript που μπορούν να χρησιμοποιήσουν το [Onnx Runtime](https://www.onnxruntime.ai/). Αυτή η επιλογή θα εξεταστεί σε ένα μελλοντικό μάθημα για ένα μοντέλο που εκπαιδεύτηκε με Scikit-learn.
    - **Χρήση του Lobe.ai ή του Azure Custom Vision.** Αν χρησιμοποιείτε ένα ML SaaS (Λογισμικό ως Υπηρεσία) σύστημα όπως το [Lobe.ai](https://lobe.ai/) ή το [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) για την εκπαίδευση ενός μοντέλου, αυτός ο τύπος λογισμικού παρέχει τρόπους εξαγωγής του μοντέλου για πολλές πλατφόρμες, μεταξύ άλλων και τη δημιουργία ενός προσαρμοσμένου API, το οποίο μπορεί να καλεί η διαδικτυακή εφαρμογή σας μέσω cloud.

Μπορείτε επίσης να δημιουργήσετε μια ολόκληρη διαδικτυακή εφαρμογή Flask που θα μπορεί να εκπαιδεύει το μοντέλο απευθείας σε ένα πρόγραμμα περιήγησης ιστού. Αυτό μπορεί να γίνει και με το TensorFlow.js σε περιβάλλον JavaScript.

Για τους σκοπούς μας, αφού εργαζόμαστε με σημειωματάρια βασισμένα στην Python, ας εξετάσουμε τα βήματα που πρέπει να ακολουθήσετε για να εξαγάγετε ένα εκπαιδευμένο μοντέλο από ένα τέτοιο σημειωματάριο σε μορφή αναγνώσιμη από μια διαδικτυακή εφαρμογή που έχει δημιουργηθεί με Python.

## Εργαλεία

Για αυτή την εργασία χρειάζεστε δύο εργαλεία: τα Flask και Pickle, τα οποία εκτελούνται και τα δύο στην Python.

✅ Τι είναι το [Flask](https://palletsprojects.com/p/flask/)? Οι δημιουργοί του το χαρακτηρίζουν «micro-framework». Το Flask παρέχει τις βασικές λειτουργίες των πλαισίων διαδικτυακής ανάπτυξης, χρησιμοποιώντας Python και μια μηχανή προτύπων για τη δημιουργία ιστοσελίδων. Ρίξτε μια ματιά σε αυτή την ενότητα του Learn [αυτή την ενότητα του Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) για να εξασκηθείτε στη δημιουργία εφαρμογών με Flask.

✅ Τι είναι το [Pickle](https://docs.python.org/3/library/pickle.html)? Το Pickle 🥒 είναι μια ενότητα της Python που σειριοποιεί και αποσειριοποιεί τη δομή αντικειμένων της Python. Όταν «πακετάρετε» ένα μοντέλο με pickle, σειριοποιείτε ή ισοπεδώνετε τη δομή του για χρήση στον ιστό. Προσοχή: το pickle δεν είναι εγγενώς ασφαλές, γι' αυτό να είστε προσεκτικοί αν σας ζητηθεί να «αποπακετάρετε» ένα αρχείο. Ένα αρχείο που έχει υποστεί pickle έχει την κατάληξη `.pkl`.

## Άσκηση - καθαρισμός των δεδομένων σας

Σε αυτό το μάθημα θα χρησιμοποιήσετε δεδομένα από 80.000 παρατηρήσεις UFO, τα οποία συγκεντρώθηκαν από τη [NUFORC](https://nuforc.org) (Το Εθνικό Κέντρο Αναφορών για UFO). Αυτά τα δεδομένα περιλαμβάνουν μερικές ενδιαφέρουσες περιγραφές παρατηρήσεων UFO, για παράδειγμα:

- **Μεγάλο παράδειγμα περιγραφής.** «Ένας άνδρας εμφανίζεται μέσα από μια ακτίνα φωτός που φωτίζει ένα χορταριασμένο χωράφι τη νύχτα και τρέχει προς τον χώρο στάθμευσης της Texas Instruments».
- **Σύντομο παράδειγμα περιγραφής.** «τα φώτα μάς καταδίωξαν».

Το αρχείο [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) περιλαμβάνει στήλες σχετικά με `city`, `state` και `country` το σημείο όπου συνέβη η παρατήρηση, `shape` και `latitude` και `longitude`.

Στο κενό [σημειωματάριο](notebook.ipynb) που περιλαμβάνεται σε αυτό το μάθημα:

1. εισαγάγετε `pandas`, `matplotlib`, και `numpy` όπως κάνατε και σε προηγούμενα μαθήματα, και εισαγάγετε το υπολογιστικό φύλλο ufos. Μπορείτε να ρίξετε μια ματιά σε ένα δείγμα συνόλου δεδομένων:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Μετατρέψτε τα δεδομένα ufos σε ένα μικρό dataframe με νέες επικεφαλίδες. Ελέγξτε τις μοναδικές τιμές στο πεδίο `Country` πεδίο.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Τώρα μπορείτε να μειώσετε τον όγκο των δεδομένων που πρέπει να επεξεργαστούμε, αφαιρώντας τυχόν τιμές null και εισάγοντας μόνο παρατηρήσεις διάρκειας 1–60 δευτερολέπτων:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Εισαγάγετε τη βιβλιοθήκη `LabelEncoder` της Scikit-learn για να μετατρέψετε τις τιμές κειμένου για τις χώρες σε αριθμούς:

    ✅ Το LabelEncoder κωδικοποιεί τα δεδομένα αλφαβητικά

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Τα δεδομένα σας θα πρέπει να μοιάζουν ως εξής:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Άσκηση - δημιουργία του μοντέλου σας

Τώρα μπορείτε να προετοιμαστείτε για την εκπαίδευση ενός μοντέλου, χωρίζοντας τα δεδομένα σε σύνολα εκπαίδευσης και δοκιμής.

1. Επιλέξτε τα τρία χαρακτηριστικά στα οποία θέλετε να εκπαιδευτεί το μοντέλο ως διάνυσμα X, ενώ το διάνυσμα y θα είναι το `Country`. Θα πρέπει να μπορείτε να εισαγάγετε `Seconds`, `Latitude` και `Longitude` και να λάβετε ως αποτέλεσμα ένα αναγνωριστικό χώρας.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Εκπαιδεύστε το μοντέλο σας χρησιμοποιώντας λογιστική παλινδρόμηση:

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

Η ακρίβεια δεν είναι κακή **(περίπου 95%)**, πράγμα αναμενόμενο, καθώς τα `Country` και τα `Latitude/Longitude` συσχετίζονται.

Το μοντέλο που δημιουργήσατε δεν είναι ιδιαίτερα πρωτοποριακό, καθώς θα πρέπει να μπορείτε να συμπεράνετε μια `Country` από το `Latitude` και το `Longitude`, αλλά είναι μια καλή άσκηση για να δοκιμάσετε να εκπαιδεύσετε ένα μοντέλο με πρωτογενή δεδομένα που καθαρίσατε και εξαγάγατε και, στη συνέχεια, να το χρησιμοποιήσετε σε μια διαδικτυακή εφαρμογή.

## Άσκηση - «πακετάρισμα» του μοντέλου σας με pickle

Τώρα ήρθε η ώρα να _πακετάρετε με pickle_ το μοντέλο σας! Μπορείτε να το κάνετε αυτό με λίγες γραμμές κώδικα. Αφού _πακεταριστεί με pickle_, φορτώστε το μοντέλο σας που έχει υποστεί pickle και δοκιμάστε το με έναν πίνακα δειγματικών δεδομένων που περιέχει τιμές για τα δευτερόλεπτα, το γεωγραφικό πλάτος και το γεωγραφικό μήκος,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Το μοντέλο επιστρέφει **'3'**, που είναι ο κωδικός χώρας για το Ηνωμένο Βασίλειο. Εντυπωσιακό! 👽

Φορτώνετε μόνο αρχεία pickle που δημιουργήσατε εσείς ή προέρχονται από αξιόπιστη πηγή: η φόρτωση ενός αρχείου pickle μπορεί να εκτελέσει κώδικα Python. Εκπαιδεύστε και αποθηκεύστε το μοντέλο στο ίδιο περιβάλλον Python που χρησιμοποιείτε για το Flask, ώστε να ταιριάζουν οι εκδόσεις των βιβλιοθηκών.

> **Χρησιμοποιήστε το ως τοπική εκπαιδευτική επίδειξη.** Η εφαρμογή ορίζει το `debug=False`, αλλά ο ενσωματωμένος διακομιστής ανάπτυξης του Flask προορίζεται για τοπική εξάσκηση και όχι για παραγωγή. Μην τον εκθέτετε ως δημόσια υπηρεσία· για ανάπτυξη σε περιβάλλον παραγωγής, ακολουθήστε τις [οδηγίες παραγωγικής λειτουργίας του Flask](https://flask.palletsprojects.com/en/stable/deploying/).

## Άσκηση - δημιουργία εφαρμογής Flask

Τώρα μπορείτε να δημιουργήσετε μια εφαρμογή Flask που καλεί το μοντέλο σας και επιστρέφει παρόμοια αποτελέσματα, αλλά με πιο καλαίσθητη εμφάνιση.

1. Ξεκινήστε δημιουργώντας έναν φάκελο με το όνομα **web-app** δίπλα στο αρχείο _notebook.ipynb_ όπου βρίσκεται το αρχείο _ufo-model.pkl_ .

1. Μέσα σε αυτόν τον φάκελο δημιουργήστε τρεις ακόμη φακέλους: **static**, με έναν φάκελο **css** στο εσωτερικό του, καθώς και τον φάκελο **templates**. Τώρα θα πρέπει να έχετε τα ακόλουθα αρχεία και καταλόγους:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Ανατρέξτε στον φάκελο λύσεων για να δείτε την ολοκληρωμένη εφαρμογή

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Το πρώτο αρχείο που θα δημιουργήσετε στον φάκελο _web-app_ είναι το **requirements.txt** αρχείο. Όπως το _package.json_ σε μια εφαρμογή JavaScript, αυτό το αρχείο παραθέτει τις εξαρτήσεις που απαιτούνται από την εφαρμογή. Στο **requirements.txt** προσθέστε τις γραμμές:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Τώρα εκτελέστε αυτό το αρχείο μεταβαίνοντας στον φάκελο _web-app_:

    ```bash
    cd web-app
    ```

1. Στο τερματικό σας πληκτρολογήστε `pip install`, για να εγκαταστήσετε τις βιβλιοθήκες που παρατίθενται στο _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Τώρα είστε έτοιμοι να δημιουργήσετε τρία ακόμη αρχεία για να ολοκληρώσετε την εφαρμογή:

    1. Δημιουργήστε το **app.py** στον ριζικό φάκελο.
    2. Δημιουργήστε το **index.html** στον κατάλογο _templates_ .
    3. Δημιουργήστε το **styles.css** στον κατάλογο _static/css_ .

1. Συμπληρώστε το αρχείο _styles.css_ με μερικούς κανόνες μορφοποίησης:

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

1. Στη συνέχεια, συμπληρώστε το αρχείο _index.html_ :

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

    Ρίξτε μια ματιά στη χρήση προτύπων σε αυτό το αρχείο. Παρατηρήστε τη σύνταξη «μουστάκι» γύρω από τις μεταβλητές που θα παρέχει η εφαρμογή, όπως το κείμενο της πρόβλεψης: `{{}}`. Υπάρχει επίσης μια φόρμα που υποβάλλει μια πρόβλεψη στη διαδρομή `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Στο αρχείο `app.py` προσθέστε:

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

    > 💡 Συμβουλή: αφήστε τη λειτουργία εντοπισμού σφαλμάτων απενεργοποιημένη σε αυτό το παράδειγμα. Ο ενσωματωμένος διακομιστής του Flask προορίζεται για τοπική εκμάθηση, όχι για φιλοξενία σε περιβάλλον παραγωγής.

Αν εκτελέσετε το `python app.py` ή το `python3 app.py` - ο διακομιστής ιστού σας θα ξεκινήσει τοπικά και θα μπορείτε να συμπληρώσετε μια σύντομη φόρμα για να λάβετε απάντηση στο φλέγον ερώτημά σας σχετικά με τα μέρη όπου έχουν παρατηρηθεί UFO!

Πριν το κάνετε αυτό, ρίξτε μια ματιά στα μέρη του `app.py`:

1. Αρχικά φορτώνονται οι εξαρτήσεις και ξεκινά η εφαρμογή.
1. Έπειτα εισάγεται το μοντέλο.
1. Στη συνέχεια, αποδίδεται το index.html στη διαδρομή αρχικής σελίδας.

Στη διαδρομή `/predict` συμβαίνουν διάφορα πράγματα όταν υποβάλλεται η φόρμα:

1. Η εφαρμογή ελέγχει ότι η φόρμα περιέχει ακριβώς μία τιμή για κάθε ονομασμένο πεδίο. Τα δευτερόλεπτα πρέπει να είναι μεταξύ 1 και 60, σύμφωνα με τα δεδομένα εκπαίδευσης· το γεωγραφικό πλάτος πρέπει να είναι μεταξύ -90 και 90 μοιρών και το γεωγραφικό μήκος μεταξύ -180 και 180 μοιρών. Γίνονται δεκτές δεκαδικές τιμές. Αν λείπουν τιμές, υπάρχουν επιπλέον ή επαναλαμβανόμενες τιμές, ή τιμές μη αριθμητικές, μη πεπερασμένες ή εκτός ορίων, η φόρμα επιστρέφεται με επεξήγηση και κατάσταση HTTP `400` (bad request).
1. Οι έγκυρες τιμές τοποθετούνται σε ένα DataFrame μίας γραμμής, με τα ίδια ονόματα στηλών και την ίδια σειρά όπως στα δεδομένα εκπαίδευσης: `Seconds`, `Latitude`, `Longitude`. Η σειρά των πεδίων που υποβάλλονται στη φόρμα δεν αλλάζει τη σημασία των χαρακτηριστικών.
2. Οι χώρες που θέλουμε να εμφανίσουμε αποδίδονται ξανά ως ευανάγνωστο κείμενο από τον προβλεπόμενο κωδικό χώρας και αυτή η τιμή επιστρέφεται στο index.html, ώστε να αποδοθεί στο πρότυπο.

Η χρήση ενός μοντέλου με αυτόν τον τρόπο, με Flask και ένα μοντέλο πακεταρισμένο με pickle, είναι σχετικά απλή. Το δυσκολότερο είναι να κατανοήσετε τη μορφή που πρέπει να έχουν τα δεδομένα που στέλνονται στο μοντέλο για να παραχθεί μια πρόβλεψη. Αυτό εξαρτάται από τον τρόπο με τον οποίο εκπαιδεύτηκε το μοντέλο. Σε αυτό το παράδειγμα πρέπει να εισαχθούν τρία σημεία δεδομένων για να παραχθεί μια πρόβλεψη.

Για να ελέγξετε το ολοκληρωμένο παράδειγμα, εκτελέστε το `python -m unittest discover -s solution/web-app -p test_app.py -v` από τον κατάλογο αυτού του μαθήματος. Οι δοκιμές εκτελούν τα κελιά Python του σημειωματάριου λύσης σε ένα προσωρινό αντίγραφο, δημιουργούν το δικό τους μοντέλο και ελέγχουν τις έγκυρες προβλέψεις, τη σειρά των πεδίων, τις μη έγκυρες εισόδους, τη θέση του μοντέλου και τη ρύθμιση εντοπισμού σφαλμάτων. Δεν αντικαθιστούν το μοντέλο σας ούτε το σημειωματάριο.

Σε ένα επαγγελματικό περιβάλλον, μπορείτε να δείτε πόσο σημαντική είναι η καλή επικοινωνία μεταξύ των ανθρώπων που εκπαιδεύουν το μοντέλο και εκείνων που το χρησιμοποιούν σε μια διαδικτυακή εφαρμογή ή εφαρμογή για κινητά. Στη δική μας περίπτωση, πρόκειται μόνο για ένα άτομο: εσάς!

---

## 🚀 Πρόκληση

Αντί να εργάζεστε σε ένα notebook και να εισάγετε το μοντέλο στην εφαρμογή Flask, θα μπορούσατε να εκπαιδεύσετε το μοντέλο απευθείας μέσα στην εφαρμογή Flask! Δοκιμάστε να μετατρέψετε τον κώδικα Python στο notebook, ίσως αφού καθαρίσετε τα δεδομένα σας, ώστε να εκπαιδεύσετε το μοντέλο μέσα από την εφαρμογή, σε μια διαδρομή με όνομα `train`. Ποια είναι τα πλεονεκτήματα και τα μειονεκτήματα αυτής της προσέγγισης;

## [Κουίζ μετά τη διάλεξη](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Επανάληψη και αυτομελέτη

Υπάρχουν πολλοί τρόποι να δημιουργήσετε μια διαδικτυακή εφαρμογή που χρησιμοποιεί μοντέλα μηχανικής μάθησης. Καταγράψτε τους τρόπους με τους οποίους θα μπορούσατε να χρησιμοποιήσετε JavaScript ή Python για να δημιουργήσετε μια διαδικτυακή εφαρμογή αξιοποιώντας τη μηχανική μάθηση. Εξετάστε την αρχιτεκτονική: θα πρέπει το μοντέλο να παραμείνει στην εφαρμογή ή να φιλοξενείται στο cloud; Αν ισχύει το δεύτερο, πώς θα αποκτούσατε πρόσβαση σε αυτό; Σχεδιάστε ένα αρχιτεκτονικό μοντέλο για μια διαδικτυακή λύση εφαρμοσμένης μηχανικής μάθησης.

## Εργασία

[Δοκιμάστε ένα διαφορετικό μοντέλο](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Αποποίηση ευθυνών**:
Αυτό το έγγραφο έχει μεταφραστεί χρησιμοποιώντας την υπηρεσία μετάφρασης με τεχνητή νοημοσύνη [Co-op Translator](https://github.com/Azure/co-op-translator). Ενώ επιδιώκουμε την ακρίβεια, παρακαλούμε να έχετε υπόψη ότι οι αυτοματοποιημένες μεταφράσεις ενδέχεται να περιέχουν λάθη ή ανακρίβειες. Το πρωτότυπο έγγραφο στη μητρική του γλώσσα πρέπει να θεωρείται η αυθεντική πηγή. Για κρίσιμες πληροφορίες, συνιστάται επαγγελματική ανθρώπινη μετάφραση. Δεν φέρουμε ευθύνη για τυχόν παρεξηγήσεις ή λανθασμένες ερμηνείες που προκύπτουν από τη χρήση αυτής της μετάφρασης.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->