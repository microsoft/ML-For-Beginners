# בניית מודל רגרסיה באמצעות Scikit-learn: הכנת נתונים והצגתם באופן חזותי

![אינפוגרפיקה בנושא הצגת נתונים באופן חזותי](../../../../translated_images/he/data-visualization.54e56dded7c1a804.webp)

אינפוגרפיקה מאת [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [בוחן לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [השיעור הזה זמין ב-R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## מבוא

כעת, לאחר שהתקנתם את הכלים הדרושים כדי להתחיל לבנות מודלים של למידת מכונה באמצעות Scikit-learn, אתם מוכנים להתחיל לשאול שאלות על הנתונים שלכם. כשעובדים עם נתונים ומיישמים פתרונות של למידת מכונה, חשוב מאוד להבין כיצד לשאול את השאלה הנכונה כדי לחשוף כראוי את הפוטנציאל של מערך הנתונים שלכם.

בשיעור הזה תלמדו:

- כיצד להכין את הנתונים לבניית מודל.
- כיצד להשתמש ב-Matplotlib להצגת נתונים באופן חזותי.
- כיצד להשתמש ב-Seaborn להצגת נתונים באופן חזותי, עשיר יותר.

## לשאול את השאלה הנכונה על הנתונים שלכם

השאלה שאתם רוצים לקבל עליה תשובה תקבע באילו סוגים של אלגוריתמים ללמידת מכונה תשתמשו. איכות התשובה שתקבלו תהיה תלויה במידה רבה באופי הנתונים שלכם.

עיינו ב [נתונים](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) שסופקו לשיעור הזה. אפשר לפתוח את קובץ ה-.csv הזה ב-VS Code. מבט מהיר מראה מיד שיש בו תאים ריקים ושילוב של מחרוזות ונתונים מספריים. יש גם עמודה מוזרה בשם 'Package', שבה הנתונים כוללים שילוב של 'sacks',‏ 'bins' וערכים אחרים. למעשה, הנתונים קצת מבולגנים.

[![למידת מכונה למתחילים - איך לנתח ולנקות מערך נתונים](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 לחצו על התמונה למעלה כדי לצפות בסרטון קצר שמדגים את הכנת הנתונים לשיעור הזה.

למעשה, לא נפוץ לקבל מערך נתונים שמוכן לחלוטין לשימוש מיידי ביצירת מודל למידת מכונה. בשיעור הזה תלמדו כיצד להכין מערך נתונים גולמי באמצעות ספריות Python סטנדרטיות. תלמדו גם טכניקות שונות להצגת הנתונים באופן חזותי.

## מקרה בוחן: ״שוק הדלעות״

בתיקייה הזו תמצאו קובץ .csv בתיקיית השורש `data` שנקראת [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) שכולל 1757 שורות נתונים על שוק הדלעות, המקובצות לפי עיר. אלה נתונים גולמיים שחולצו מתוך [דוחות התקן של שווקי הטרמינל לגידולים מיוחדים](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) שהופצו על ידי משרד החקלאות של ארצות הברית.

### הכנת הנתונים

הנתונים האלה הם נחלת הכלל. אפשר להוריד אותם בקבצים נפרדים רבים, לפי עיר, מאתר USDA. כדי להימנע מריבוי קבצים נפרדים, חיברנו את הנתונים מכל הערים לגיליון אלקטרוני אחד, ולכן כבר _הכנו_ את הנתונים במידה מסוימת. עכשיו נבחן את הנתונים מקרוב.

### נתוני הדלעות – מסקנות ראשוניות

מה אתם שמים לב לגבי הנתונים האלה? כבר ראיתם שיש שילוב של מחרוזות, מספרים, תאים ריקים וערכים מוזרים שצריך להבין.

איזו שאלה אפשר לשאול על הנתונים האלה באמצעות טכניקת רגרסיה? למשל, ״לחזות את מחיר הדלעת שנמכרת בחודש מסוים״. אם נבחן שוב את הנתונים, נראה שיש כמה שינויים שצריך לבצע כדי ליצור את מבנה הנתונים הדרוש למשימה.
## תרגיל – ניתוח נתוני הדלעות

נשתמש ב- [Pandas](https://pandas.pydata.org/), (שפירוש השם שלה הוא `Python Data Analysis`) כלי שימושי מאוד לעיצוב נתונים, לניתוח נתוני הדלעות האלה ולהכנתם.

### ראשית, בדקו אם חסרים תאריכים

תחילה תצטרכו לנקוט צעדים כדי לבדוק אם חסרים תאריכים:

1. המירו את התאריכים לתבנית של חודש (אלה תאריכים אמריקאיים, ולכן התבנית היא `MM/DD/YYYY`).
2. חלצו את החודש לעמודה חדשה.

פתחו את הקובץ _notebook.ipynb_ ב-Visual Studio Code וייבאו את הגיליון האלקטרוני ל-dataframe חדש של Pandas.

1. השתמשו ב- `head()` פונקציה כדי להציג את חמש השורות הראשונות.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ באיזו פונקציה תשתמשו כדי להציג את חמש השורות האחרונות?

1. בדקו אם חסרים נתונים ב-dataframe הנוכחי:

    ```python
    pumpkins.isnull().sum()
    ```

    חסרים נתונים, אבל אולי זה לא ישפיע על המשימה הנוכחית.

1. כדי שיהיה קל יותר לעבוד עם ה-dataframe שלכם, בחרו רק את העמודות הדרושות לכם, באמצעות הפונקציה `loc` ששולפת מתוך ה-dataframe המקורי קבוצת שורות (שמועברת כפרמטר הראשון) ועמודות (שמועברות כפרמטר השני). הביטוי `:` בדוגמה שלהלן פירושו ״כל השורות״.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### שנית, חשבו את מחיר הדלעת הממוצע

חשבו כיצד לקבוע את המחיר הממוצע של דלעת בחודש מסוים. אילו עמודות תבחרו למשימה הזאת? רמז: תצטרכו 3 עמודות.

פתרון: חשבו את הממוצע של העמודות `Low Price` ו- `High Price` כדי לאכלס את העמודה החדשה Price, והמירו את עמודת Date כך שתציג את החודש בלבד. למרבה המזל, לפי הבדיקה שלמעלה, אין נתונים חסרים בתאריכים או במחירים.

1. כדי לחשב את הממוצע, הוסיפו את הקוד הבא:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ אתם מוזמנים להדפיס נתונים כלשהם שתרצו לבדוק באמצעות `print(month)`.

2. כעת העתיקו את הנתונים שהמרתם ל-dataframe חדש של Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    הדפסת ה-dataframe תציג מערך נתונים נקי ומסודר, שעליו תוכלו לבנות את מודל הרגרסיה החדש שלכם.

### אבל רגע! יש כאן משהו מוזר

אם תסתכלו בעמודה `Package` תראו שדלעות נמכרות במגוון יחידות שונות. חלקן נמכרות במידות של '1 1/9 bushel', וחלקן במידות של '1/2 bushel', חלקן לפי דלעת, חלקן לפי פאונד וחלקן בקופסאות גדולות ברוחבים שונים.

> נראה שקשה מאוד לשקול דלעות באופן עקבי

כשמעיינים בנתונים המקוריים, מעניין לגלות שכל ערך ש- `Unit of Sale` שווה ל-'EACH' או ל-'PER BIN' כולל גם את הסוג `Package` לפי אינץ', לפי סל או 'each'. נראה שקשה מאוד לשקול דלעות באופן עקבי, ולכן נסנן אותן ונבחר רק דלעות שבעמודת `Package` שלהן מופיעה המחרוזת 'bushel'.

1. הוסיפו מסנן בראש הקובץ, מתחת לייבוא הראשוני של קובץ ה-.csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    אם תדפיסו עכשיו את הנתונים, תוכלו לראות שמתקבלות רק כ-415 שורות נתונים שמכילות דלעות הנמדדות ב-bushel.

### אבל רגע! יש עוד דבר אחד לעשות

שמתם לב שכמות ה-bushel משתנה משורה לשורה? צריך לנרמל את המחירים כך שיוצגו לפי bushel, ולכן בצעו חישוב כדי לאחֵד אותם.

1. הוסיפו את השורות האלה אחרי הבלוק שיוצר את ה-dataframe new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ לפי [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), משקל bushel תלוי בסוג התוצרת, מכיוון שמדובר ביחידת נפח. ״Bushel של עגבניות, למשל, אמור לשקול 56 פאונד... עלים וירקות עליים תופסים יותר נפח ומשקלם נמוך יותר, ולכן bushel של תרד שוקל רק 20 פאונד.״ זה די מסובך! לא נטרח להמיר בין bushel לפאונד, ובמקום זאת נחשב את המחיר לפי bushel. עם זאת, כל העיסוק הזה ב-bushel של דלעות ממחיש עד כמה חשוב להבין את אופי הנתונים שלכם!

כעת תוכלו לנתח את המחיר ליחידה על סמך המדידה ב-bushel. אם תדפיסו את הנתונים פעם נוספת, תוכלו לראות שהם עברו תקנון.

✅ שמתם לב שדלעות הנמכרות בחצי bushel יקרות מאוד? תוכלו להבין למה? רמז: דלעות קטנות יקרות בהרבה מדלעות גדולות, כנראה משום שיש הרבה יותר מהן בכל bushel, בהתחשב במקום הלא מנוצל שתופסת דלעת פאי גדולה וחלולה.

## אסטרטגיות להמחשה חזותית

חלק מתפקידו של מדען נתונים הוא להמחיש את האיכות והאופי של הנתונים שבהם הוא עובד. לשם כך, הוא יוצר לעיתים קרובות המחשות מעניינות, כגון תרשימים, גרפים ודיאגרמות, שמציגים היבטים שונים של הנתונים. כך אפשר להציג באופן חזותי קשרים ופערים שקשה לזהות בדרכים אחרות.

[![למידת מכונה למתחילים – איך להציג נתונים באופן חזותי באמצעות Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 לחצו על התמונה למעלה כדי לצפות בסרטון קצר שמדגים כיצד להציג את נתוני השיעור הזה באופן חזותי.

המחשות חזותיות יכולות גם לעזור לקבוע איזו טכניקת למידת מכונה מתאימה ביותר לנתונים. למשל, תרשים פיזור שנראה כאילו הנקודות בו יוצרות קו מעיד שהנתונים מתאימים ליישום רגרסיה ליניארית.

ספרייה אחת להצגת נתונים באופן חזותי שפועלת היטב במחברות Jupyter היא [Matplotlib](https://matplotlib.org/) (שבה השתמשתם גם בשיעור הקודם).

> התנסו עוד בהצגת נתונים באופן חזותי באמצעות [המדריכים האלה](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## תרגיל – התנסות ב-Matplotlib

נסו ליצור כמה תרשימים בסיסיים שיציגו את ה-dataframe החדש שיצרתם. מה יציג תרשים קווי בסיסי?

1. ייבאו את Matplotlib בראש הקובץ, מתחת לייבוא של Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. הריצו מחדש את המחברת כולה כדי לרענן אותה.
1. הוסיפו תא בתחתית המחברת כדי לשרטט את הנתונים בתרשים קופסה:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![תרשים פיזור המציג את הקשר בין המחיר לחודש](../../../../translated_images/he/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### הפכו אותו למועיל

כדי שהתרשימים יציגו נתונים מועילים, בדרך כלל צריך לקבץ את הנתונים בדרך כלשהי. ננסה ליצור תרשים שבו הציר האנכי מציג את החודשים והנתונים מציגים את התפלגות הנתונים.

1. הוסיפו תא ליצירת תרשים עמודות מקובץ:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![תרשים עמודות המציג את הקשר בין המחיר לחודש](../../../../translated_images/he/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## תרגיל – התנסות ב-Seaborn

Matplotlib היא ספרייה רבת עוצמה, אבל לפעמים צריך לכתוב הרבה קוד כדי ליצור תרשים מלוטש. [Seaborn](https://seaborn.pydata.org/) היא ספרייה שנבנתה _על גבי_ Matplotlib ומיועדת להצגה חזותית של נתונים סטטיסטיים. היא פועלת ישירות עם dataframes של Pandas, מחילה סגנונות ברירת מחדל נאים ומאפשרת ליצור תרשימים אינפורמטיביים עם הרבה פחות קוד. מכיוון ש-Seaborn מחזירה אובייקטים של Matplotlib, עדיין תוכלו להשתמש בכל מה שאתם כבר יודעים על Matplotlib כדי לכוונן את התוצאה.

> אם Seaborn עדיין לא מותקנת אצלכם, התקינו אותה באמצעות `pip install seaborn`.

1. ייבאו את Seaborn בראש המחברת, מתחת לשאר הייבואים. מקובל לייבא אותה בשם `sns`:

    ```python
    import seaborn as sns
    ```

### תרשימי פיזור להצגת קשרים

חלק מרכזי בחקירת נתונים לפני בניית מודל הוא חיפוש אחר _קשרים_ בין משתנים. תרשים [פיזור](https://en.wikipedia.org/wiki/Scatter_plot) הוא אחד הכלים הטובים ביותר לכך: אם הנקודות נראות כאילו הן יוצרות קו, ייתכן שיש מתאם בין שני המשתנים, וזה סימן טוב לכך שמודל רגרסיה ליניארית עשוי להתאים.

1. צרו מחדש את תרשים הפיזור של המחיר לפי חודש מהדוגמה הקודמת, הפעם באמצעות פונקציית [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (תרשים הקשרים)של Seaborn, שפועלת ישירות עם עמודות ה-dataframe שלכם:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![תרשים פיזור של Seaborn המציג את הקשר בין המחיר לחודש](../../../../translated_images/he/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. אפשר לעבור לתרשים קווי על ידי העברת `kind="line"`. Seaborn אפילו מציירת רצועה מוצללת שמציגה את רווח הסמך סביב הקו:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![תרשים קווי של Seaborn המציג את הקשר בין המחיר לחודש](../../../../translated_images/he/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### תרשימי עמודות להצגת התפלגויות

קודם לכן קיבצתם את הנתונים ידנית כדי ליצור תרשים עמודות עם Matplotlib. הפונקציה של Seaborn, [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (תרשים קטגוריאלי) יכולה לבצע עבורכם את הקיבוץ והצבירה. כברירת מחדל, `kind="bar"` מציגה את הממוצע של כל קטגוריה, לצד קו שחור המציין את רווח הסמך.

1. צרו תרשים עמודות של המחיר הממוצע לפי חודש:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![תרשים עמודות של Seaborn המציג את התפלגות המחיר לפי חודש](../../../../translated_images/he/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### מפות חום להצגת מתאמים

תרשימי פיזור משווים בין שני משתנים בכל פעם. כשיש לכם כמה עמודות מספריות, [מפת חום](https://en.wikipedia.org/wiki/Heat_map) מאפשרת לראות את עוצמת הקשר בין _כל_ זוג עמודות בבת אחת. זו דרך נפוצה לזהות אילו תכונות נמצאות במתאם הגבוה ביותר לפני שבוחרים מה להזין למודל (ואותו סוג תרשים משמש בהמשך להצגת מטריצות בלבול בסיווג).

1. בנו מטריצת מתאם באמצעות Pandas, ואז ציירו אותה באמצעות הפונקציה של Seaborn, [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). האפשרות `annot=True` מדפיסה את ערכי המתאם בכל תא:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![מפת חום של Seaborn המציגה מתאמים בין העמודות המספריות](../../../../translated_images/he/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib או Seaborn?

כדאי להכיר את שתי הספריות:

- **Matplotlib** מספקת שליטה מדויקת בכל רכיב בתרשים, והיא הבסיס שעליו נבנות כמעט כל ספריות השרטוט האחרות של Python.
- **Seaborn** מספקת פונקציות ברמה גבוהה יותר וברירות מחדל אסתטיות לתרשימים סטטיסטיים, עובדת ישירות עם מסגרות נתונים, ולעיתים קרובות מאפשרת לבצע ניתוח נתונים חקרני במהירות רבה יותר.

תהליך עבודה נפוץ הוא להשתמש ב-Seaborn כדי לחקור במהירות את הנתונים, ואז לעבור ל-Matplotlib כשצריך להתאים אישית פרטים.

---

## 🚀אתגר

בדקו את סוגי ההדמיות השונים שמציעות Matplotlib ו-Seaborn. אילו סוגים מתאימים ביותר לבעיות רגרסיה?

## [בוחן לאחר ההרצאה](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## חזרה ולימוד עצמי

בדקו את הדרכים הרבות להמחשת נתונים. הכינו רשימה של הספריות השונות הזמינות וציינו אילו מהן מתאימות ביותר לסוגי משימות מסוימים, למשל הדמיות דו־ממדיות לעומת תלת־ממדיות. מה גיליתם?

## מטלה

[חקירת ההדמיה](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->