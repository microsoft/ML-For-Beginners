# בניית אפליקציית אינטרנט לשימוש במודל למידת מכונה

בשיעור הזה תאמן מודל למידת מכונה על מערך נתונים שהוא באמת יוצא דופן: _תצפיות על עב״מים במאה השנים האחרונות_, שמקורו במאגר הנתונים של NUFORC.

תלמדו:

- איך לבצע 'pickle' למודל שאומן
- איך להשתמש במודל הזה באפליקציית Flask

נמשיך להשתמש במחברות כדי לנקות נתונים ולאמן את המודל שלנו, אבל אפשר לקחת את התהליך צעד אחד קדימה ולחקור שימוש במודל "בעולם האמיתי", כביכול: באפליקציית אינטרנט.

כדי לעשות זאת, צריך לבנות אפליקציית אינטרנט באמצעות Flask.

## [בוחן לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## בניית אפליקציה

יש כמה דרכים לבנות אפליקציות אינטרנט שמשתמשות במודלים של למידת מכונה. ארכיטקטורת האינטרנט שלך עשויה להשפיע על אופן אימון המודל. דמיין שאתה עובד בעסק שבו קבוצת מדע הנתונים אימנה מודל שהיא רוצה שתשתמש בו באפליקציה.

### שיקולים

יש שאלות רבות שעליך לשאול:

- **האם מדובר באפליקציית אינטרנט או באפליקציה לנייד?** אם אתה בונה אפליקציה לנייד או צריך להשתמש במודל בהקשר של IoT, אפשר להשתמש ב- [TensorFlow Lite](https://www.tensorflow.org/lite/) ולהשתמש במודל באפליקציית Android או iOS.
- **היכן המודל יאוחסן?** בענן או באופן מקומי?
- **תמיכה במצב לא מקוון.** האם האפליקציה צריכה לפעול במצב לא מקוון?
- **באיזו טכנולוגיה השתמשו כדי לאמן את המודל?** הטכנולוגיה שנבחרה עשויה להשפיע על הכלים שתצטרך להשתמש בהם.
    - **שימוש ב-TensorFlow.** אם אתה מאמן מודל באמצעות TensorFlow, למשל, המערכת האקולוגית הזו מאפשרת להמיר מודל TensorFlow לשימוש באפליקציית אינטרנט באמצעות [TensorFlow.js](https://www.tensorflow.org/js/).
    - **שימוש ב-PyTorch.** אם אתה בונה מודל באמצעות ספרייה כמו [PyTorch](https://pytorch.org/), אפשר לייצא אותו בפורמט [ONNX](https://onnx.ai/) (Open Neural Network Exchange) לשימוש באפליקציות אינטרנט ב-JavaScript שיכולות להשתמש ב- [Onnx Runtime](https://www.onnxruntime.ai/). האפשרות הזאת תיבחן בשיעור עתידי עבור מודל שאומן באמצעות Scikit-learn.
    - **שימוש ב-Lobe.ai או ב-Azure Custom Vision.** אם אתה משתמש בשירות ML מסוג SaaS (תוכנה כשירות) כמו [Lobe.ai](https://lobe.ai/) או [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) כדי לאמן מודל, תוכנה מסוג זה מספקת דרכים לייצא את המודל לפלטפורמות רבות, כולל בניית API ייעודי שהיישום המקוון שלך יוכל לשלוח אליו שאילתות בענן.

יש לך גם אפשרות לבנות אפליקציית Flask שלמה שתוכל לאמן את המודל בעצמה בדפדפן אינטרנט. אפשר לעשות זאת גם באמצעות TensorFlow.js בסביבת JavaScript.

לצורך שלנו, מכיוון שעבדנו עם מחברות מבוססות Python, נבחן את השלבים הדרושים לייצוא מודל מאומן ממחברת כזו לפורמט שאפליקציית אינטרנט שנבנתה ב-Python תוכל לקרוא.

## כלים

למשימה הזאת דרושים שני כלים: Flask ו-Pickle, ושניהם פועלים ב-Python.

✅ מה זה [Flask](https://palletsprojects.com/p/flask/)? Flask, שהיוצרים שלה מגדירים אותה כ"מיקרו-מסגרת", מספקת את התכונות הבסיסיות של מסגרות אינטרנט באמצעות Python ומנוע תבניות לבניית דפי אינטרנט. כדאי לעיין ב- [מודול הלמידה הזה](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) כדי להתנסות בבנייה באמצעות Flask.

✅ מה זה [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 הוא מודול Python שמבצע סריאליזציה ודה-סריאליזציה של מבני אובייקטים של Python. כשמבצעים 'pickle' למודל, מבצעים סריאליזציה למבנה שלו או משטחים אותו כדי להשתמש בו באינטרנט. יש להיזהר: pickle אינו מאובטח מטבעו, לכן יש להיזהר אם מתבקשים לבצע 'un-pickle' לקובץ. לקובץ שעבר pickle יש סיומת `.pkl`.

## תרגיל — ניקוי הנתונים

בשיעור הזה תשתמש בנתונים על 80,000 תצפיות עב״מים, שנאספו על ידי [NUFORC](https://nuforc.org) (המרכז הלאומי לדיווח על עב״מים). יש בנתונים תיאורים מעניינים של תצפיות עב״מים, למשל:

- **תיאור ארוך לדוגמה.** "אדם יוצא מתוך אלומת אור המאירה על שדה עשב בלילה, והוא רץ לעבר מגרש החניה של Texas Instruments".
- **תיאור קצר לדוגמה.** "האורות רדפו אחרינו".

קובץ ה- [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) כולל עמודות המתארות את `city`, `state` ו- `country` המקום שבו התרחשה התצפית, את ה- `shape` ואת ה- `latitude` וכן את ה- `longitude`.

במחברת הריקה [notebook](notebook.ipynb) שמצורפת לשיעור הזה:

1. ייבאו `pandas`, `matplotlib`, ו- `numpy` כפי שעשית בשיעורים הקודמים, וייבאו את הגיליון ufos. אפשר לעיין במערך נתונים לדוגמה:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. המירו את נתוני ufos ל-DataFrame קטן עם כותרות חדשות. בדקו את הערכים הייחודיים בשדה `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. עכשיו אפשר לצמצם את כמות הנתונים שעלינו לטפל בהם על ידי הסרת ערכי null וייבוא תצפיות שאורכן בין 1 ל-60 שניות בלבד:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. ייבאו את הספרייה של Scikit-learn, `LabelEncoder` כדי להמיר את ערכי הטקסט של המדינות למספרים:

    ✅ LabelEncoder מקודד את הנתונים בסדר אלפביתי

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    כך הנתונים אמורים להיראות:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## תרגיל — בניית המודל

כעת אפשר להתכונן לאימון מודל באמצעות חלוקת הנתונים לקבוצת אימון ולקבוצת בדיקה.

1. בחרו את שלושת המאפיינים שעליהם תרצו לאמן בתור וקטור X, וקטור y יהיה ה- `Country`. תרצו להיות מסוגלים להזין `Seconds`, `Latitude` ו- `Longitude` ולקבל בחזרה מזהה של מדינה.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. אמנו את המודל באמצעות רגרסיה לוגיסטית:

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

הדיוק לא רע **(בסביבות 95%)**, וכצפוי, מכיוון ש- `Country` ו- `Latitude/Longitude` נמצאים במתאם.

המודל שיצרתם אינו מהפכני במיוחד, כי אפשר להסיק `Country` מה- `Latitude` שלו ומה- `Longitude`, אבל זהו תרגיל טוב באימון מודל מנתונים גולמיים שניקיתם וייצאתם, ואז בשימוש במודל הזה באפליקציית אינטרנט.

## תרגיל — ביצוע 'pickle' למודל

כעת הגיע הזמן לבצע _pickle_ למודל שלך! אפשר לעשות זאת בכמה שורות קוד. לאחר שהוא _נשמר באמצעות pickle_, טענו את המודל ששמרתם באמצעות pickle ובדקו אותו מול מערך נתונים לדוגמה שמכיל ערכים של שניות, קו רוחב וקו אורך,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

המודל מחזיר **'3'**, שהוא קוד המדינה של בריטניה. מגניב 👽! 👽

טענו רק קובץ pickle שיצרתם בעצמכם או שקיבלתם ממקור מהימן: טעינת קובץ pickle עלולה להריץ קוד Python. אמנו ושמרו את המודל באותה סביבת Python שבה אתם משתמשים עבור Flask, כדי שגרסאות הספריות יתאימו.

> **השאירו את זה כהדגמה מקומית ללמידה.** האפליקציה מגדירה את `debug=False`, אבל שרת הפיתוח המובנה של Flask עדיין מיועד לתרגול מקומי, ולא לשימוש בסביבת ייצור. אל תחשפו אותו כשירות ציבורי; לצורך פריסה, פעלו לפי [ההנחיות של Flask לשימוש בסביבת ייצור](https://flask.palletsprojects.com/en/stable/deploying/).

## תרגיל — בניית אפליקציית Flask

כעת אפשר לבנות אפליקציית Flask שתפעיל את המודל ותחזיר תוצאות דומות, אבל באופן נעים יותר לעין.

1. התחילו ביצירת תיקייה בשם **web-app** לצד הקובץ _notebook.ipynb_ שבו נמצא הקובץ _ufo-model.pkl_ .

1. בתוך התיקייה הזאת צרו עוד שלוש תיקיות: **static**, ובתוכה תיקייה בשם **css** ובתוכה **templates**. . כעת אמורים להיות לכם הקבצים והתיקיות הבאים:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ עיינו בתיקיית הפתרון כדי לראות איך נראית האפליקציה המוגמרת

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. הקובץ הראשון שיש ליצור בתיקיית _web-app_ הוא הקובץ **requirements.txt** . כמו _package.json_ באפליקציית JavaScript, הקובץ הזה מפרט את התלויות הדרושות לאפליקציה. בקובץ **requirements.txt** הוסיפו את השורות הבאות:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. כעת, הריצו את הקובץ הזה מתוך התיקייה _web-app_:

    ```bash
    cd web-app
    ```

1. הקלידו במסוף `pip install`, כדי להתקין את הספריות המפורטות בקובץ _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. כעת אפשר ליצור עוד שלושה קבצים כדי להשלים את האפליקציה:

    1. צרו את **app.py** בתיקיית השורש.
    2. צרו את **index.html** בתיקיית _templates_ .
    3. צרו את **styles.css** בתיקיית _static/css_ .

1. הוסיפו עיצוב לקובץ _styles.css_ באמצעות כמה כללי עיצוב:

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

1. לאחר מכן, בנו את הקובץ _index.html_ :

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

    עיינו בתבניות בקובץ הזה. שימו לב לתחביר ה'שפם' שמופיע סביב משתנים שהאפליקציה תספק, כמו טקסט התחזית: `{{}}`. יש גם טופס ששולח תחזית אל הנתיב `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. ב- `app.py` הוסיפו:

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

    > 💡 טיפ: השאירו את מצב ניפוי השגיאות כבוי בדוגמה הזאת. השרת המובנה של Flask מיועד ללמידה מקומית, ולא לאירוח בסביבת ייצור.

אם תריצו את `python app.py` או את `python3 app.py` — שרת האינטרנט יופעל באופן מקומי, ותוכלו למלא טופס קצר כדי לקבל תשובה לשאלה הבוערת שלכם: היכן נצפו עב״מים!

לפני שתעשו זאת, עיינו בחלקים של `app.py`:

1. ראשית, התלויות נטענות והאפליקציה מופעלת.
1. לאחר מכן, המודל מיובא.
1. לאחר מכן, index.html מעובד בנתיב הבית.

בנתיב `/predict` קורים כמה דברים כששולחים את הטופס:

1. האפליקציה בודקת שהטופס מכיל ערך אחד בדיוק עבור כל שדה בעל שם. מספר השניות חייב להיות בין 1 ל-60, בהתאם לנתוני האימון; קו הרוחב חייב להיות בין ‎-90 ל-90 מעלות, וקו האורך בין ‎-180 ל-180 מעלות. ניתן להזין ערכים עשרוניים. ערכים חסרים, נוספים, כפולים, שאינם מספריים, שאינם סופיים או מחוץ לטווח גורמים להצגת הטופס מחדש עם הסבר ועם סטטוס HTTP `400` (בקשה שגויה).
1. הערכים התקינים ממוקמים ב-DataFrame בעל שורה אחת, עם אותם שמות עמודות ובאותו סדר כמו בנתוני האימון: `Seconds`, `Latitude`, `Longitude`. הסדר של השדות שנשלחו בטופס אינו משנה את משמעות המאפיינים.
2. שמות המדינות שאנו רוצים להציג מעובדים מחדש לטקסט קריא מתוך קוד המדינה החזוי, והערך הזה נשלח בחזרה אל index.html כדי שיוצג בתבנית.

השימוש במודל בצורה הזאת, עם Flask ומודל שנשמר באמצעות pickle, פשוט למדי. החלק הקשה ביותר הוא להבין מהי צורת הנתונים שיש לשלוח למודל כדי לקבל תחזית. הדבר תלוי כולו באופן שבו המודל אומן. במקרה הזה, יש להזין שלוש נקודות נתונים כדי לקבל תחזית.

כדי לבדוק את הדוגמה המוגמרת, הריצו את `python -m unittest discover -s solution/web-app -p test_app.py -v` מתיקיית השיעור. הבדיקות מריצות את תאי ה-Python במחברת הפתרון בעותק זמני, יוצרות מודל משלהן ובודקות תחזיות תקינות, את סדר השדות, קלטים לא תקינים, את מיקום המודל ואת הגדרת ניפוי השגיאות. הן אינן מחליפות את המודל או את המחברת שלכם.

בסביבה מקצועית אפשר לראות עד כמה תקשורת טובה נחוצה בין מי שמאמנים את המודל לבין מי שמשתמשים בו באפליקציית אינטרנט או באפליקציה לנייד. במקרה שלנו מדובר באדם אחד בלבד — אתם!

---

## אתגר 🚀

במקום לעבוד במחברת ולייבא את המודל לאפליקציית Flask, אפשר לאמן את המודל ישירות בתוך אפליקציית Flask! נסו להמיר את קוד ה-Python שלכם במחברת, אולי לאחר ניקוי הנתונים, כדי לאמן את המודל מתוך האפליקציה בנתיב שנקרא `train`. מהם היתרונות והחסרונות של בחירה בשיטה זו?

## [בוחן לאחר ההרצאה](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## חזרה ולימוד עצמי

יש דרכים רבות לבנות אפליקציית אינטרנט המשתמשת במודלי ML. הכינו רשימה של הדרכים שבהן תוכלו להשתמש ב-JavaScript או ב-Python כדי לבנות אפליקציית אינטרנט המנצלת למידת מכונה. חשבו על הארכיטקטורה: האם המודל צריך להישאר באפליקציה או לפעול בענן? אם האפשרות השנייה, כיצד תוכלו לגשת אליו? שרטטו מודל ארכיטקטוני לפתרון אינטרנטי מבוסס ML.

## מטלה

[נסו מודל אחר](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->