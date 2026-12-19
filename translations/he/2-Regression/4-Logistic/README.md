# רגרסיה לוגיסטית לחיזוי קטגוריות

![אינפוגרפיקה על רגרסיה לוגיסטית לעומת רגרסיה ליניארית](../../../../translated_images/he/linear-vs-logistic.ba180bf95e7ee667.webp)

## [חידון לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [השיעור הזה זמין ב-R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## מבוא

בשיעור האחרון הזה בנושא רגרסיה, נבחן את אחת משיטות _הקלאסיות_ בלמידת מכונה: רגרסיה לוגיסטית. משתמשים בשיטה הזו כדי לגלות דפוסים ולחזות קטגוריות בינאריות. האם הממתק הזה מכיל שוקולד או לא? האם המחלה הזו מדבקת או לא? האם הלקוח הזה יבחר במוצר הזה או לא? 

בשיעור הזה תלמדו:

- ספרייה חדשה להמחשת נתונים
- טכניקות לרגרסיה לוגיסטית

✅ העמיקו את הבנתכם בעבודה עם סוג זה של רגרסיה ב [מודול הלמידה הזה](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## דרישות קדם

לאחר שכבר עבדנו עם נתוני הדלעות, אנחנו מכירים אותם מספיק כדי להבין שיש קטגוריה בינארית אחת שאפשר לעבוד איתה: `Color`.

בואו נבנה מודל של רגרסיה לוגיסטית כדי לחזות, בהינתן משתנים מסוימים, _מה יהיה צבעה הסביר של דלעת מסוימת_ (כתום 🎃 או לבן 👻).

> למה אנחנו מדברים על סיווג בינארי בשיעור שעוסק ברגרסיה? מטעמי נוחות לשונית בלבד, כי רגרסיה לוגיסטית היא [למעשה שיטת סיווג](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), אם כי כזו המבוססת על מודל ליניארי. בשיעור הבא תלמדו על דרכים נוספות לסיווג נתונים.

## הגדירו את השאלה

לצורך העניין, ננסח זאת באופן בינארי: 'לבן' או 'לא לבן'. במערך הנתונים שלנו קיימת גם קטגוריה של 'מפוספס', אך יש בה רק מעט מופעים, ולכן לא נשתמש בה. ממילא היא נעלמת כשמסירים ערכי null ממערך הנתונים.

> 🎃 עובדה משעשעת: לפעמים אנחנו מכנים דלעות לבנות 'דלעות רפאים'. לא קל במיוחד לגלף אותן, ולכן הן אינן פופולריות כמו הכתומות, אבל הן נראות מגניב! אז אפשר גם לנסח מחדש את השאלה כך: 'רוח רפאים' או 'לא רוח רפאים'. 👻

## על רגרסיה לוגיסטית

רגרסיה לוגיסטית שונה מרגרסיה ליניארית, שעליה למדתם קודם, בכמה היבטים חשובים.

[![ML למתחילים - הבנת רגרסיה לוגיסטית לסיווג בלמידת מכונה](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 לחצו על התמונה למעלה כדי לצפות בסרטון קצר המציג את הרגרסיה הלוגיסטית.

### סיווג בינארי

רגרסיה לוגיסטית אינה מציעה את אותן תכונות כמו רגרסיה ליניארית. הראשונה מספקת תחזית לגבי קטגוריה בינארית ("לבן או לא לבן") ואילו השנייה מסוגלת לחזות ערכים רציפים; לדוגמה, בהינתן מקום הגידול של דלעת ומועד הקטיף, _בכמה יעלה מחירה_.

![מודל לסיווג דלעות](../../../../translated_images/he/pumpkin-classifier.562771f104ad5436.webp)
> אינפוגרפיקה מאת [Dasani Madipalli](https://twitter.com/dasani_decoded)

### סיווגים אחרים

יש סוגים נוספים של רגרסיה לוגיסטית, ובהם רגרסיה מולטינומית ורגרסיה אורדינלית:

- **מולטינומית**, שכוללת יותר מקטגוריה אחת — "כתום, לבן ומפוספס".
- **אורדינלית**, שכוללת קטגוריות מסודרות, ושימושית אם נרצה לסדר את התוצאות באופן הגיוני, כמו הדלעות שלנו שמסודרות לפי מספר סופי של גדלים (מיני, קטן, בינוני, גדול, גדול במיוחד, ענק).

![רגרסיה מולטינומית לעומת רגרסיה אורדינלית](../../../../translated_images/he/multinomial-vs-ordinal.36701b4850e37d86.webp)

### המשתנים לא חייבים להיות במתאם

זוכרים שרגרסיה ליניארית עבדה טוב יותר עם משתנים בעלי מתאם גבוה יותר? ברגרסיה לוגיסטית זה הפוך — המשתנים לא צריכים להיות קשורים זה לזה. זה מתאים לנתונים האלה, שבהם המתאמים חלשים למדי.

### דרושים נתונים נקיים רבים

רגרסיה לוגיסטית תניב תוצאות מדויקות יותר אם תשתמשו בנתונים רבים יותר. מערך הנתונים הקטן שלנו אינו מיטבי למשימה הזאת, ולכן חשוב לזכור זאת.

[![ML למתחילים - ניתוח נתונים והכנתם לרגרסיה לוגיסטית](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 לחצו על התמונה למעלה כדי לצפות בסרטון קצר המציג הכנת נתונים לרגרסיה ליניארית

✅ חשבו אילו סוגי נתונים מתאימים לרגרסיה לוגיסטית

## תרגיל — ארגון הנתונים

ראשית, ננקה מעט את הנתונים, נסיר ערכי null ונבחר רק חלק מהעמודות:

1. הוסיפו את הקוד הבא:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    תמיד אפשר להציץ ב-DataFrame החדש שלכם:

    ```python
    pumpkins.info
    ```

### המחשה — תרשים קטגוריאלי

כעת כבר טענתם את [מחברת ההתחלה](./notebook.ipynb) עם נתוני הדלעות פעם נוספת וניקיתם אותם כך שמערך הנתונים יכלול כמה משתנים, ובהם `Color`. בואו נמחיש את ה-DataFrame במחברת באמצעות ספרייה אחרת: [Seaborn](https://seaborn.pydata.org/index.html), שנבנתה על גבי Matplotlib שבה השתמשנו קודם. 

Seaborn מציעה כמה דרכים מוצלחות להמחשת הנתונים. לדוגמה, אפשר להשוות בין התפלגויות הנתונים עבור כל `Variety` ו- `Color` בתרשים קטגוריאלי.

1. צרו תרשים כזה באמצעות הפונקציה `catplot` , תוך שימוש בנתוני הדלעות שלנו `pumpkins`, וציינו מיפוי צבעים לכל קטגוריית דלעת (כתומה או לבנה):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![רשת של נתונים מומחשים](../../../../translated_images/he/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### עיבוד מקדים של נתונים: קידוד תכונות ותוויות
מערך נתוני הדלעות שלנו מכיל ערכי מחרוזת בכל העמודות. לבני אדם קל להבין נתונים קטגוריאליים, אך למכונות לא. אלגוריתמים של למידת מכונה עובדים היטב עם מספרים. לכן קידוד הוא שלב חשוב מאוד בעיבוד המקדים של הנתונים: הוא מאפשר לנו להמיר נתונים קטגוריאליים לנתונים מספריים בלי לאבד מידע. קידוד טוב מסייע לבנות מודל טוב.

יש שני סוגים עיקריים של מקודדים לקידוד תכונות:

1. מקודד אורדינלי: מתאים למשתנים אורדינליים, שהם משתנים קטגוריאליים שהנתונים בהם מסודרים באופן הגיוני, כמו העמודה `Item Size` במערך הנתונים שלנו. הוא יוצר מיפוי שבו כל קטגוריה מיוצגת באמצעות מספר, המציין את מיקומה בסדר הקטגוריות בעמודה.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. מקודד קטגוריאלי: מתאים למשתנים נומינליים, שהם משתנים קטגוריאליים שהנתונים בהם אינם מסודרים באופן הגיוני, כמו כל התכונות שאינן `Item Size` במערך הנתונים שלנו. זהו קידוד one-hot, כלומר כל קטגוריה מיוצגת באמצעות עמודה בינארית: ערך המשתנה המקודד הוא 1 אם הדלעת שייכת לאותו סוג, ו-0 אחרת.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
לאחר מכן, `ColumnTransformer` משמש לשילוב כמה מקודדים לצעד אחד ולהחלתם על העמודות המתאימות.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
מצד שני, כדי לקודד את התווית, נשתמש במחלקה `LabelEncoder` של scikit-learn, מחלקת עזר שמנרמלת תוויות כך שיכילו רק ערכים בין 0 ל- n_classes-1 (כאן, 0 ו-1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
לאחר שקידדנו את התכונות ואת התווית, נוכל למזג אותן ל-DataFrame חדש `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ מהם היתרונות של שימוש במקודד אורדינלי עבור העמודה `Item Size` ?

### ניתוח קשרים בין משתנים

כעת, לאחר שעיבדנו מראש את הנתונים, נוכל לנתח את הקשרים בין התכונות לתווית כדי לקבל מושג עד כמה המודל יצליח לחזות את התווית על סמך התכונות.
הדרך הטובה ביותר לבצע ניתוח כזה היא להציג את הנתונים בתרשים. נשתמש שוב בפונקציה של Seaborn `catplot` , כדי להמחיש את הקשרים בין `Item Size`,  `Variety` ו- `Color` בתרשים קטגוריאלי. כדי להציג את הנתונים בצורה טובה יותר נשתמש בעמודה המקודדת `Item Size` ובעמודה הלא מקודדת `Variety` .

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![תרשים catplot של נתונים מומחשים](../../../../translated_images/he/pumpkins_catplot_2.87a354447880b388.webp)

### השתמשו בתרשים נחיל

מכיוון ש-Color היא קטגוריה בינארית (לבן או לא), נדרשת לה ' [גישה ייעודית](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) להמחשה'. יש דרכים נוספות להמחשת הקשר בין הקטגוריה הזו למשתנים אחרים. 

אפשר להציג משתנים זה לצד זה באמצעות תרשימי Seaborn.

1. נסו תרשים 'נחיל' כדי להציג את התפלגות הערכים:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![נחיל של נתונים מומחשים](../../../../translated_images/he/swarm_2.efeacfca536c2b57.webp)

**שימו לב**: הקוד שלמעלה עשוי להציג אזהרה, מכיוון ש-Seaborn לא מצליחה להציג כמות כזו של נקודות נתונים בתרשים נחיל. פתרון אפשרי הוא להקטין את גודל הסמן באמצעות הפרמטר 'size'. עם זאת, שימו לב שהדבר משפיע על קריאות התרשים.


> **🧮 בואו נראה את המתמטיקה**
>
> רגרסיה לוגיסטית מבוססת על מושג 'נראות מרבית', תוך שימוש ב [פונקציות סיגמואידיות](https://wikipedia.org/wiki/Sigmoid_function). פונקציה סיגמואידית המוצגת בתרשים נראית כמו האות S. היא מקבלת ערך וממפה אותו לערך כלשהו בין 0 ל-1. העקומה שלה נקראת גם 'עקומה לוגיסטית'. הנוסחה שלה נראית כך:
>
> ![הפונקציה הלוגיסטית](../../../../translated_images/he/sigmoid.8b7ba9d095c789cf.webp)
>
> כאשר נקודת האמצע של הסיגמואיד נמצאת בנקודה x=0,‏ L הוא הערך המרבי של העקומה ו-k הוא מידת התלילות שלה. אם תוצאת הפונקציה גדולה מ-0.5, התווית הנדונה תקבל את המחלקה '1' בבחירה הבינארית. אחרת, היא תסווג כ-'0'.

## בניית המודל

בניית מודל לסיווג בינארי כזה פשוטה להפליא באמצעות Scikit-learn.

[![ML למתחילים - רגרסיה לוגיסטית לסיווג נתונים](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 לחצו על התמונה למעלה כדי לצפות בסרטון קצר המציג בניית מודל לרגרסיה ליניארית

1. בחרו את המשתנים שבהם תרצו להשתמש במודל הסיווג שלכם ופצלו את קבוצות האימון והבדיקה באמצעות קריאה ל `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. כעת תוכלו לאמן את המודל באמצעות קריאה ל `fit()` עם נתוני האימון שלכם ולהדפיס את התוצאה:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    בדקו את לוח התוצאות של המודל שלכם. התוצאה לא רעה, בהתחשב בכך שיש לכם רק כ-1,000 שורות נתונים:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## הבנה טובה יותר באמצעות מטריצת בלבול

אפשר להציג דוח תוצאות [מונחים](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) באמצעות הדפסת הפריטים שלמעלה, אך ייתכן שיהיה לכם קל יותר להבין את המודל באמצעות [מטריצת בלבול](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) שתעזור לנו להבין את ביצועי המודל.

> 🎓 '[מטריצת בלבול](https://wikipedia.org/wiki/Confusion_matrix)' (או 'מטריצת שגיאות') היא טבלה המציגה את החיוביים והשליליים האמיתיים והשגויים של המודל, וכך מאפשרת להעריך את דיוק התחזיות.

1. כדי להשתמש במדדי בלבול, קראו ל `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    בדקו את מטריצת הבלבול של המודל שלכם:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

ב-Scikit-learn, השורות במטריצות בלבול (ציר 0) הן תוויות בפועל, והעמודות (ציר 1) הן תוויות חזויות.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  שלילי אמיתי   |  חיובי שגוי   |
|   1   |  שלילי שגוי   |  חיובי אמיתי   |

מה קורה כאן? נניח שנתבקש המודל שלנו לסווג דלעות לאחת משתי קטגוריות בינאריות: 'לבן' ו'לא לבן'.

- אם המודל חוזה שדלעת אינה לבנה, ובפועל היא שייכת לקטגוריה 'לא לבן', זה נקרא שלילי אמיתי, ומיוצג במספר שבפינה השמאלית העליונה.
- אם המודל חוזה שדלעת לבנה, ובפועל היא שייכת לקטגוריה 'לא לבן', זה נקרא שלילי שגוי, ומיוצג במספר שבפינה השמאלית התחתונה. 
- אם המודל חוזה שדלעת אינה לבנה, ובפועל היא שייכת לקטגוריה 'לבן', זה נקרא חיובי שגוי, ומיוצג במספר שבפינה הימנית העליונה. 
- אם המודל חוזה שדלעת לבנה, ובפועל היא שייכת לקטגוריה 'לבן', זה נקרא חיובי אמיתי, ומיוצג במספר שבפינה הימנית התחתונה.

כפי שאפשר לשער, עדיף שיהיו יותר חיוביים אמיתיים ושליליים אמיתיים ופחות חיוביים שגויים ושליליים שגויים; הדבר מעיד על ביצועים טובים יותר של המודל.

איך מטריצת הבלבול קשורה לדיוק ולרגישות? זכרו שדוח הסיווג שהודפס למעלה הציג דיוק (0.85) ורגישות (0.67).

דיוק = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

רגישות = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ ש: לפי מטריצת הבלבול, איך המודל הצליח? ת: לא רע; יש מספר נאה של שליליים אמיתיים, אבל גם כמה שליליים כוזבים. 

נחזור למונחים שראינו קודם, בעזרת המיפוי של מטריצת הבלבול: TP/TN ו-FP/FN:

🎓 דיוק: TP/(TP + FP) החלק היחסי של המקרים הרלוונטיים מבין המקרים שאוחזרו (למשל, אילו תוויות סווגו נכון)

🎓 שחזור: TP/(TP + FN) החלק היחסי של המקרים הרלוונטיים שאוחזרו, בין שסווגו נכון ובין שלא

🎓 ציון f1: (2 * דיוק * שחזור)/(דיוק + שחזור) ממוצע משוקלל של הדיוק והשחזור, כשהציון הטוב ביותר הוא 1 והגרוע ביותר הוא 0

🎓 תמיכה: מספר ההופעות של כל תווית שאוחזרו

🎓 דיוק: (TP + TN)/(TP + TN + FP + FN) אחוז התוויות שנחזו במדויק עבור דגימה.

🎓 ממוצע מאקרו: חישוב מדדי הממוצע הלא־משוקלל עבור כל תווית, בלי להביא בחשבון את חוסר האיזון בין התוויות.

🎓 ממוצע משוקלל: חישוב מדדי הממוצע עבור כל תווית, תוך התחשבות בחוסר האיזון בין התוויות באמצעות שקלול לפי התמיכה שלהן (מספר המקרים האמיתיים של כל תווית).

✅ תוכלו לחשוב איזה מדד כדאי לעקוב אחריו אם תרצו שהמודל שלכם יפחית את מספר השליליים הכוזבים?

## המחשת עקומת ROC של המודל הזה

[![למידת מכונה למתחילים - ניתוח הביצועים של רגרסיה לוגיסטית באמצעות עקומות ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 לחצו על התמונה למעלה לסקירת וידאו קצרה של עקומות ROC

ניצור המחשה נוספת כדי לראות את מה שמכונה עקומת 'ROC':

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

בעזרת Matplotlib, שרטטו את ה- [מאפיין תפעול המקלט](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) או ROC. עקומות ROC משמשות לעיתים קרובות כדי לקבל תמונה של הפלט של מסווג במונחים של חיוביים אמיתיים לעומת חיוביים כוזבים. "עקומות ROC מציגות בדרך כלל את שיעור החיוביים האמיתיים בציר Y, ואת שיעור החיוביים הכוזבים בציר X." לכן, תלילות העקומה והמרווח שבין קו האמצע לעקומה חשובים: רוצים שהעקומה תעלה במהירות ותעבור מעל הקו. במקרה שלנו, יש חיוביים כוזבים בהתחלה, ואז הקו עולה ועובר מעליו כראוי:

![ROC](../../../../translated_images/he/ROC_2.777f20cdfc4988ca.webp)

לבסוף, השתמשו ב- [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) של Scikit-learn כדי לחשב את 'השטח מתחת לעקומה' בפועל (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
התוצאה היא `0.9749908725812341`. מכיוון שערך ה-AUC נע בין 0 ל-1, תרצו ציון גבוה, משום שלמודל שמדייק ב-100% מהתחזיות שלו יהיה AUC של 1; במקרה הזה, המודל _טוב למדי_. 

בשיעורים הבאים על סיווג תלמדו כיצד לבצע איטרציות כדי לשפר את ציוני המודל שלכם. אבל לעת עתה, כל הכבוד! השלמתם את שיעורי הרגרסיה האלה!

---
## 🚀אתגר

יש עוד הרבה מה ללמוד על רגרסיה לוגיסטית! אבל הדרך הטובה ביותר ללמוד היא להתנסות. מצאו מערך נתונים שמתאים לניתוח מסוג זה ובנו באמצעותו מודל. מה למדתם? טיפ: נסו את [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) כדי למצוא מערכי נתונים מעניינים.

## [בוחן לאחר ההרצאה](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## חזרה ולימוד עצמי

קראו את העמודים הראשונים של [המאמר הזה מסטנפורד](https://web.stanford.edu/~jurafsky/slp3/5.pdf) על כמה שימושים מעשיים ברגרסיה לוגיסטית. חשבו אילו משימות מתאימות יותר לאחד מסוגי משימות הרגרסיה או לאחר, מבין אלה שלמדנו עד כה. מה יעבוד הכי טוב?

## מטלה 

[ניסיון חוזר ברגרסיה הזו](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->