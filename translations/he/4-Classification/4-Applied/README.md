# בנו יישום אינטרנט להמלצת מטבחים

בשיעור הזה תבנו מודל סיווג באמצעות כמה מהטכניקות שלמדתם בשיעורים הקודמים, ובאמצעות מערך הנתונים הטעים של מטבחים ששימש לאורך הסדרה. בנוסף, תבנו יישום אינטרנט קטן שישתמש במודל שמור, תוך מינוף סביבת הריצה לאינטרנט של Onnx.

אחד השימושים המעשיים והמועילים ביותר של למידת מכונה הוא בניית מערכות המלצה, והיום תוכלו לעשות את הצעד הראשון בכיוון הזה!

[![הצגת יישום האינטרנט הזה](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 לחצו על התמונה למעלה כדי לצפות בסרטון: Jen Looper בונה יישום אינטרנט באמצעות נתוני מטבחים שסווגו

## [בוחן לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/25)

בשיעור הזה תלמדו:

- כיצד לבנות מודל ולשמור אותו כמודל Onnx
- כיצד להשתמש ב-Netron כדי לבדוק את המודל
- כיצד להשתמש במודל שלכם ביישום אינטרנט לצורך הסקה

## בנו את המודל שלכם

בניית מערכות למידת מכונה יישומית היא חלק חשוב מהפקת תועלת מהטכנולוגיות האלה במערכות העסקיות שלכם. תוכלו להשתמש במודלים בתוך יישומי האינטרנט שלכם (וכך להשתמש בהם בהקשר לא מקוון במידת הצורך) באמצעות Onnx.

בשיעור [קודם](../../3-Web-App/1-Web-App/README.md), בניתם מודל רגרסיה בנושא תצפיות על עב״מים, ביצעתם לו "כבישה" והשתמשתם בו ביישום Flask. חשוב להכיר את הארכיטקטורה הזאת, אך זהו יישום Python מלא, והדרישות שלכם עשויות לכלול שימוש ביישום JavaScript. 

בשיעור הזה תוכלו לבנות מערכת בסיסית להסקה המבוססת על JavaScript. אבל קודם עליכם לאמן מודל ולהמיר אותו לשימוש עם Onnx.

## תרגיל - אימון מודל סיווג

תחילה, אמנו מודל סיווג באמצעות מערך הנתונים של המטבחים שניקינו ושבו השתמשנו. 

1. התחילו בייבוא ספריות שימושיות:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    אתם זקוקים ל-'[skl2onnx](https://onnx.ai/sklearn-onnx/)' כדי לסייע בהמרת מודל Scikit-learn שלכם לפורמט Onnx.

1. לאחר מכן, עבדו עם הנתונים שלכם באותו אופן שבו עבדתם בשיעורים הקודמים, על ידי קריאת קובץ CSV באמצעות `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. הסירו את שתי העמודות הראשונות שאינן נחוצות ושמרו את הנתונים הנותרים בתור 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. שמרו את התוויות בתור 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### התחילו את שגרת האימון

נשתמש בספריית 'SVC', שמספקת דיוק טוב.

1. ייבאו את הספריות המתאימות מ-Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. הפרידו בין קבוצות האימון והבדיקה תוך שמירה על פרופורציות המחלקות, ואז איזנו רק את קבוצת האימון:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    הפעלת SMOTE לפני הפיצול עלולה לגרום לדליפת מידע ולנפח את ציוני ההערכה. השאירו את קבוצת הבדיקה ללא שינוי: עליה להכיל רק מתכונים מקוריים, עם התפלגות המחלקות הטבעית שלהם.

1. בנו מודל סיווג SVC כפי שעשיתם בשיעור הקודם:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. כעת, בדקו את המודל שלכם באמצעות קריאה ל- `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. הדפיסו דוח סיווג כדי לבדוק את איכות המודל:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    הנה דוח לדוגמה על מתכוני הבדיקה המקוריים (התוצאות עשויות להשתנות בין גרסאות הספרייה):

    ```output
                    precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

### המירו את המודל שלכם ל-Onnx

הקפידו לבצע את ההמרה עם מספר Tensor מתאים. במערך הנתונים הזה מפורטים 380 מרכיבים, ולכן עליכם לציין את המספר הזה ב- `FloatTensorType`:

1. המירו באמצעות מספר Tensor של 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. צרו את onx ושמרו אותו כקובץ **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > שימו לב, אפשר להעביר [אפשרויות](https://onnx.ai/sklearn-onnx/parameterized.html) בסקריפט ההמרה שלכם. במקרה הזה העברנו את 'nocl' כ-True ואת 'zipmap' כ-False. מכיוון שזהו מודל סיווג, אפשר להסיר את ZipMap, שיוצר רשימה של מילונים (אין צורך). `nocl` מתייחס לכך שפרטי המחלקה נכללים במודל. הקטינו את גודל המודל על ידי הגדרת `nocl` ל-'True'. 

הפעלת המחברת כולה תבנה כעת מודל Onnx ותשמור אותו בתיקייה הזאת.

## הציגו את המודל שלכם

מודלי Onnx אינם מוצגים היטב ב-Visual Studio Code, אבל קיימת תוכנה חינמית מצוינת שבה חוקרים רבים משתמשים כדי להמחיש את המודל ולוודא שנבנה כראוי. הורידו את [Netron](https://github.com/lutzroeder/Netron) ופתחו את קובץ model.onnx. תוכלו לראות המחשה של המודל הפשוט שלכם, עם 380 הקלטים והמסווג שלו:

![הדמיה של Netron](../../../../translated_images/he/netron.a05f39410211915e.webp)

Netron הוא כלי שימושי לצפייה במודלים שלכם.

עכשיו אתם מוכנים להשתמש במודל הנאה הזה ביישום אינטרנט. בואו נבנה יישום שיהיה שימושי כשתפתחו את המקרר ותנסו להבין איזה שילוב של שאריות המרכיבים שלכם מתאים להכנת מטבח מסוים, כפי שהמודל שלכם קובע.

## בנו יישום אינטרנט להמלצות

תוכלו להשתמש במודל שלכם ישירות ביישום אינטרנט. הארכיטקטורה הזאת גם מאפשרת להפעיל אותו באופן מקומי, ואפילו לא מקוון במידת הצורך. התחילו ביצירת קובץ `index.html` באותה תיקייה שבה שמרתם את הקובץ `model.onnx` .

1. בקובץ הזה _index.html_, הוסיפו את הסימון הבא:

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. כעת, בתוך תגיות `body` הוסיפו מעט סימון להצגת רשימה של תיבות סימון המשקפות כמה מרכיבים:

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    שימו לב שלכל תיבת סימון מוקצה ערך. הערך הזה מציין את המיקום שבו המרכיב מופיע במערך הנתונים. לדוגמה, ברשימה האלפביתית הזאת Apple נמצאת בעמודה החמישית, ולכן הערך שלה הוא '4', כי הספירה מתחילה ב-0. תוכלו להיעזר ב- [גיליון המרכיבים](../../../../4-Classification/data/ingredient_indexes.csv) כדי למצוא את המיקום של מרכיב מסוים.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. תחילה, ייבאו את [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime מאפשר להפעיל את מודלי Onnx שלכם במגוון רחב של פלטפורמות חומרה, כולל אופטימיזציות וממשק API לשימוש בהם.

1. לאחר שסביבת הריצה מוכנה, תוכלו לקרוא לה:

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

בקוד הזה מתרחשים כמה דברים:

1. יצרתם מערך של 380 ערכים אפשריים (1 או 0) שיש להגדיר ולשלוח למודל לצורך הסקה, בהתאם לכך אם תיבת סימון של מרכיב מסומנת או לא.
2. יצרתם מערך של תיבות סימון ודרך לקבוע אם הן סומנו בפונקציית `init` שנקראת כשהיישום מתחיל. כשתיבת סימון מסומנת, המערך `ingredients` מתעדכן בהתאם למרכיב שנבחר.
3. יצרתם פונקציית `testCheckboxes` שבודקת אם תיבת סימון כלשהי סומנה.
4. אתם משתמשים בפונקציית `startInference` בעת לחיצה על הכפתור, ואם תיבת סימון כלשהי סומנה, מתחילים בהסקה.
5. שגרת ההסקה כוללת:
   1. הגדרת טעינה אסינכרונית של המודל
   2. יצירת מבנה Tensor לשליחה למודל
   3. יצירת 'feeds' שמשקפים את ה- `float_input` input שיצרתם בעת אימון המודל (אפשר להשתמש ב-Netron כדי לאמת את השם הזה)
   4. שליחת ה-'feeds' האלה למודל והמתנה לתשובה

## בדקו את היישום שלכם

פתחו מסוף ב-Visual Studio Code בתיקייה שבה נמצא קובץ index.html. ודאו ש- [http-server](https://www.npmjs.com/package/http-server) מותקן באופן גלובלי, והקלידו `http-server` בשורת הפקודה. אמור להיפתח שרת localhost ותוכלו לצפות ביישום האינטרנט שלכם. בדקו איזה מטבח מומלץ על סמך מרכיבים שונים:

![יישום אינטרנט למרכיבים](../../../../translated_images/he/web-app.4c76450cabe20036.webp)

ברכות, יצרתם יישום אינטרנט ל"המלצות" עם כמה שדות. הקדישו זמן להרחבת המערכת הזאת!
## 🚀אתגר

יישום האינטרנט שלכם בסיסי מאוד, אז המשיכו להרחיב אותו בעזרת מרכיבים והאינדקסים שלהם מתוך [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) הנתונים. אילו שילובי טעמים מתאימים ליצירת מאכל לאומי מסוים?

## [בוחן לאחר השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## חזרה ולימוד עצמי

בשיעור הזה נגענו רק בקצרה בתועלת שביצירת מערכת להמלצת מרכיבים למאכלים, אך תחום היישומים הזה של למידת מכונה עשיר מאוד בדוגמאות. קראו עוד על אופן בניית המערכות האלה:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## מטלה 

[בנו מערכת המלצות חדשה](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->