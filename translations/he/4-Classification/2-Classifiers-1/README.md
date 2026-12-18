# מסווגי מטבחים 1

בשיעור הזה תשתמשו בערכת הנתונים ששמרתם בשיעור הקודם, הכוללת נתונים נקיים ולא מאוזנים על מטבחים.

תשתמשו בערכת הנתונים הזו עם מגוון מסווגים כדי _לחזות את המטבח הלאומי של מנה נתונה על סמך קבוצת מרכיבים_. תוך כדי כך תלמדו עוד על כמה מהדרכים שבהן אפשר להשתמש באלגוריתמים למשימות סיווג.

## [בוחן לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# הכנה

בהנחה שהשלמתם את [שיעור 1](../1-Introduction/README.md), ודאו שקובץ _נקי בשם_cuisines.csv_ נמצא בתיקיית השורש של `/data` ארבעת השיעורים האלה.

## תרגיל — חיזוי מטבח לאומי

1. בתיקייה _notebook.ipynb_ של השיעור הזה, ייבאו את הקובץ הזה יחד עם ספריית Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    הנתונים נראים כך:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. כעת ייבאו כמה ספריות נוספות:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. חלקו את הקואורדינטות X ו־y לשתי מסגרות נתונים לצורך אימון. `cuisine` יכולה לשמש כמסגרת הנתונים של התוויות:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    כך זה ייראה:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. הסירו את `Unnamed: 0` העמודה ואת עמודת `cuisine` על ידי מתן השם `drop()`. שמרו את יתר הנתונים כמאפיינים לאימון:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    המאפיינים שלכם נראים כך:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

כעת אתם מוכנים לאמן את המודל!!

## בחירת המסווג

כעת, כשהנתונים שלכם נקיים ומוכנים לאימון, עליכם להחליט באיזה אלגוריתם להשתמש למשימה. 

Scikit-learn מקבצת את הסיווג תחת למידה מונחית, ובקטגוריה הזאת תמצאו דרכים רבות לסווג. [המגוון](https://scikit-learn.org/stable/supervised_learning.html) עשוי להיראות מבלבל למדי במבט ראשון. כל השיטות הבאות כוללות טכניקות סיווג:

- מודלים ליניאריים
- מכונות וקטורים תומכים
- ירידת גרדיאנט סטוכסטית
- השכנים הקרובים ביותר
- תהליכים גאוסיים
- עצי החלטה
- שיטות אנסמבל (מסווג הצבעה)
- אלגוריתמים רב־מחלקתיים ורב־פלטיים (סיווג רב־מחלקתי ורב־תוויות, סיווג רב־מחלקתי רב־פלטי)

> אפשר גם להשתמש ב [רשתות עצביות לסיווג נתונים](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), אך הנושא הזה חורג מתחום השיעור.

### באיזה מסווג לבחור?

אז באיזה מסווג כדאי לבחור? לעיתים קרובות, בדיקה של כמה מסווגים וחיפוש אחר תוצאה טובה היא דרך טובה לבחון את האפשרויות. Scikit-learn מציעה [השוואה זה לצד זה](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) על ערכת נתונים שנוצרה, ובה השוואה בין KNeighbors,‏ SVC בשתי דרכים,‏ GaussianProcessClassifier,‏ DecisionTreeClassifier,‏ RandomForestClassifier,‏ MLPClassifier,‏ AdaBoostClassifier,‏ GaussianNB ו־QuadraticDiscrinationAnalysis, כשהתוצאות מוצגות באופן חזותי: 

![השוואה בין מסווגים](../../../../translated_images/he/comparison.edfab56193a85e7f.webp)
> תרשימים שנוצרו על סמך התיעוד של Scikit-learn

> AutoML פותרת את הבעיה הזאת בקלות באמצעות הרצת ההשוואות בענן, ומאפשרת לכם לבחור את האלגוריתם המתאים ביותר לנתונים שלכם. נסו זאת [כאן](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### גישה טובה יותר

עם זאת, במקום לנחש באופן אקראי, עדיף לפעול לפי הרעיונות שבדף העזר להורדה הזה בנושא [דף עזר ללמידת מכונה](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). כאן נגלה שבבעיה הרב־מחלקתית שלנו יש כמה אפשרויות:

![דף עזר לבעיות רב־מחלקתיות](../../../../translated_images/he/cheatsheet.07a475ea444d2223.webp)
> קטע מדף העזר של Microsoft לאלגוריתמים, המציג אפשרויות לסיווג רב־מחלקתי

✅ הורידו את דף העזר הזה, הדפיסו אותו ותלו אותו על הקיר!

### שיקולים

בואו נבדוק אם נוכל לחשוב על הגישות השונות בהתאם למגבלות שלנו:

- **רשתות עצביות כבדות מדי**. בהתחשב בערכת הנתונים הנקייה אך המצומצמת שלנו, ובעובדה שאנחנו מאמנים את המודל מקומית באמצעות מחברות, רשתות עצביות כבדות מדי למשימה הזאת.
- **מסווג דו־מחלקתי דורש אסטרטגיה רב־מחלקתית**. נוכל להשתמש בשיטת אחד מול השאר כדי לאמן מסווג בינארי לכל מטבח מול כל המטבחים האחרים.
- **עץ החלטה או רגרסיה לוגיסטית עשויים להתאים**. עץ החלטה עשוי להתאים, או לחלופין רגרסיה לוגיסטית לנתונים רב־מחלקתיים. 
- **עצי החלטה מוגברים רב־מחלקתיים פותרים בעיה אחרת**. עץ החלטה מוגבר רב־מחלקתי מתאים במיוחד למשימות לא־פרמטריות, למשל משימות שנועדו ליצור דירוגים, ולכן הוא אינו שימושי עבורנו.

### שימוש ב־Scikit-learn 

נשתמש ב־Scikit-learn כדי לנתח את הנתונים שלנו. עם זאת, יש דרכים רבות להשתמש ברגרסיה לוגיסטית ב־Scikit-learn. עיינו ב [פרמטרים שיש להעביר](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

עלינו לבחור אסטרטגיה רב־מחלקתית ו `solver` כשנבקש מ־Scikit-learn לבצע רגרסיה לוגיסטית. הפותר קובע באיזה אלגוריתם משתמשים להתאמת המודל. הפרמטר `multi_class` הוצא משימוש ב־Scikit-learn 1.5 ומאז הוסר, ולכן נשתמש ב `OneVsRestClassifier` כדי לבחור במפורש באסטרטגיית אחד מול השאר.

לפי התיעוד, במקרה רב־מחלקתי, אלגוריתם האימון:

- **משתמש בשיטת אחד מול השאר (OvR) כאשר** נעטף בתוך `LogisticRegression` . כך מאמנים מסווג בינארי אחד לכל מחלקה, ומאפשרים לנו להשתמש ב [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)פותר, שתומך בסיווג בינארי בלבד. `liblinear` משתמש בפונקציית הפסד אנטרופיה צולבת מולטינומית
- **כאשר** נעשה שימוש ישיר בפותר שתומך בסיווג רב־מחלקתי, כגון `LogisticRegression` או `lbfgs`, `sag`, `saga`. `newton-cg`.

> 🎓 ה'שיטה' כאן יכולה להיות 'ovr' (אחד מול השאר) או 'multinomial'. מכיוון שרגרסיה לוגיסטית נועדה למעשה לתמוך בסיווג בינארי, השיטות האלה מאפשרות לה להתמודד טוב יותר עם משימות סיווג רב־מחלקתיות. [מקור](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'פותר' מוגדר כ"אלגוריתם שיש להשתמש בו בבעיית האופטימיזציה". [מקור](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn מציעה את הטבלה הזאת כדי להסביר כיצד הפותרים מתמודדים עם אתגרים שונים שמציבים סוגים שונים של מבני נתונים:

![פותרים](../../../../translated_images/he/solvers.5fc648618529e627.webp)

## תרגיל — פיצול הנתונים

אפשר להתמקד ברגרסיה לוגיסטית בניסיון האימון הראשון שלנו, מכיוון שלמדתם עליה לאחרונה בשיעור קודם.
פצלו את הנתונים לקבוצות אימון ובדיקה באמצעות `train_test_split()`, תוך שמירה על פרופורציות המחלקות באמצעות `stratify`. לאחר מכן הפעילו SMOTE על נתוני האימון בלבד:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

לעולם אל תבצעו דגימה מחדש של קבוצת הבדיקה: היא צריכה להכיל רק מתכונים מקוריים עם התפלגות המחלקות הטבעית שלהם. הפעלת SMOTE לפני הפיצול גורמת לדליפת מידע בין קבוצות האימון והבדיקה ועלולה לנפח את ציוני ההערכה.

## תרגיל — החלת רגרסיה לוגיסטית

מכיוון שאתם משתמשים במקרה רב־מחלקתי, עליכם לבחור באיזו _שיטה_ להשתמש ובאיזה _פותר_ להגדיר. עטפו את LogisticRegression בתוך OneVsRestClassifier והשתמשו בפותר **liblinear** כדי לאמן.

1. צרו רגרסיה לוגיסטית בשיטת אחד מול השאר, כשהפותר מוגדר ל־ `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ נסו פותר אחר, למשל `lbfgs`, שמוגדר לעיתים קרובות כברירת מחדל

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. אפשר לראות את המודל הזה בפעולה על ידי בדיקת שורת נתונים אחת (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    התוצאה מודפסת:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ נסו מספר שורה אחר ובדקו את התוצאות

1. כדי להעמיק, אפשר לבדוק את הדיוק של התחזית הזאת:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    התוצאה מודפסת — המטבח הקוריאני הוא הניחוש המוביל של המודל, בהסתברות גבוהה:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. אפשר לקבל פרטים נוספים על ידי הדפסת דוח סיווג, כפי שעשיתם בשיעורי הרגרסיה:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | דיוק | היזכרות | ציון F1 | תמיכה |
    | ------------ | --------- | ------ | -------- | ------- |
    | סיני      | 0.72      | 0.71   | 0.72     | 133     |
    | הודי       | 0.92      | 0.95   | 0.94     | 179     |
    | יפני     | 0.62      | 0.68   | 0.65     | 96      |
    | קוריאני       | 0.85      | 0.77   | 0.81     | 240     |
    | תאילנדי         | 0.70      | 0.77   | 0.73     | 87      |
    | דיוק     |           |        | 0.79     | 735     |
    | ממוצע מאקרו    | 0.76      | 0.78   | 0.77     | 735     |
    | ממוצע משוקלל | 0.80      | 0.79   | 0.79     | 735     |

## 🚀אתגר

בשיעור הזה השתמשתם בנתונים שניקיתם כדי לבנות מודל למידת מכונה שיכול לחזות מטבח לאומי על סמך סדרה של מרכיבים. הקדישו זמן לעיון באפשרויות הרבות ש-Scikit-learn מציעה לסיווג נתונים. העמיקו במושג 'solver' כדי להבין מה מתרחש מאחורי הקלעים.

## [בוחן לאחר ההרצאה](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## חזרה ולימוד עצמי

העמיקו מעט במתמטיקה שמאחורי רגרסיה לוגיסטית ב [שיעור הזה](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## מטלה 

[למדו על ה-solvers](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->