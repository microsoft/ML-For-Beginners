# ניתוח סנטימנט של ביקורות על בתי מלון – עיבוד הנתונים

בחלק זה תשתמשו בטכניקות מהשיעורים הקודמים כדי לבצע ניתוח נתונים חקרני של מערך נתונים גדול. לאחר שתבינו היטב את התועלת שבעמודות השונות, תלמדו: 

- כיצד להסיר עמודות מיותרות
- כיצד לחשב נתונים חדשים על סמך העמודות הקיימות
- כיצד לשמור את מערך הנתונים שהתקבל כדי להשתמש בו באתגר המסכם

## [חידון לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### מבוא

עד כה למדתם שנתוני טקסט שונים מאוד מנתונים מספריים. אם הטקסט נכתב או נאמר על ידי אדם, אפשר לנתח אותו כדי למצוא דפוסים ותדירויות, סנטימנט ומשמעות. בשיעור הזה תעבדו עם מערך נתונים אמיתי ועם אתגר אמיתי: **[נתוני 515K ביקורות על בתי מלון באירופה](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** וכוללים רישיון [CC0: נחלת הכלל](https://creativecommons.org/publicdomain/zero/1.0/). הנתונים נאספו מ-Booking.com ממקורות ציבוריים. יוצר מערך הנתונים הוא Jiashen Liu.

### הכנה

תצטרכו:

* יכולת להריץ מחברות ‎.ipynb‎ באמצעות Python 3
* pandas
* NLTK, [שאותה יש להתקין באופן מקומי](https://www.nltk.org/install.html)
* מערך הנתונים הזמין ב-Kaggle [נתוני 515K ביקורות על בתי מלון באירופה](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). גודלו כ-230 MB לאחר חילוץ. הורידו אותו לתיקיית השורש `/data` המשויכת לשיעורי ה-NLP האלה.

## ניתוח נתונים חקרני

באתגר הזה מניחים שאתם בונים בוט להמלצה על בתי מלון, תוך שימוש בניתוח סנטימנט ובציוני ביקורות של אורחים. מערך הנתונים שבו תשתמשו כולל ביקורות על 1493 בתי מלון שונים ב-6 ערים. 

באמצעות Python, מערך נתונים של ביקורות על בתי מלון וניתוח הסנטימנט של NLTK, תוכלו לגלות:

* אילו מילים וביטויים מופיעים בתדירות הגבוהה ביותר בביקורות?
* האם ה *תגיות* הרשמיות המתארות את המלון תואמות את ציוני הביקורות (למשל, האם הביקורות השליליות יותר על מלון מסוים נכתבו על ידי  *משפחות עם ילדים קטנים* ולא על ידי *מטיילים יחידים*, ואולי הדבר מצביע על כך שהוא מתאים יותר ל *מטיילים יחידים*?)
* האם ציוני הסנטימנט של NLTK "תואמים" לציון המספרי שנתן כותב הביקורת על המלון?

#### מערך הנתונים

בואו נחקור את מערך הנתונים שהורדתם ושמרתם באופן מקומי. פתחו את הקובץ בעורך כמו VS Code או אפילו Excel.

אלה הכותרות במערך הנתונים:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

הנה הן מקובצות באופן שעשוי להקל על העיון בהן: 
##### עמודות המלון

* `Hotel_Name`, `Hotel_Address`, `lat` (קו רוחב), `lng` (קו אורך)
  * באמצעות *lat* ו- *lng* אפשר ליצור ב-Python מפה המציגה את מיקומי בתי המלון (ולצבוע אותה, למשל, לפי ביקורות שליליות וחיוביות)
  * Hotel_Address לא נראה שימושי במיוחד עבורנו, וכנראה נחליף אותה במדינה כדי להקל על המיון והחיפוש

**עמודות מטא־ביקורת על המלון**

* `Average_Score`
  * לפי יוצר מערך הנתונים, העמודה הזאת היא *הציון הממוצע של המלון, שחושב על סמך התגובה האחרונה בשנה האחרונה*. נראה שזו דרך חריגה לחשב את הציון, אבל אלה הנתונים שנאספו, ולכן לעת עתה אפשר לקבל אותם כפשוטם. 
  
  ✅ על סמך העמודות האחרות בנתונים האלה, האם תוכלו לחשוב על דרך אחרת לחשב את הציון הממוצע?

* `Total_Number_of_Reviews`
  * המספר הכולל של הביקורות שהמלון קיבל — לא ברור (בלי לכתוב קוד כלשהו) אם הכוונה היא לביקורות שבמערך הנתונים.
* `Additional_Number_of_Scoring`
  * פירוש הדבר שניתן ציון לביקורת, אבל כותב הביקורת לא כתב ביקורת חיובית או שלילית

**עמודות הביקורות**

- `Reviewer_Score`
  - זהו ערך מספרי עם ספרה עשרונית אחת לכל היותר, בין הערכים המזערי והמֵרבי 2.5 ו-10
  - לא מוסבר מדוע 2.5 הוא הציון הנמוך ביותר האפשרי
- `Negative_Review`
  - אם כותב הביקורת לא כתב דבר, השדה הזה יכיל "**אין הערה שלילית**"
  - שימו לב שכותב ביקורת עשוי לכתוב ביקורת חיובית בעמודת הביקורת השלילית (למשל, "אין שום דבר רע במלון הזה")
- `Review_Total_Negative_Word_Counts`
  - מספר גבוה יותר של מילים שליליות מצביע על ציון נמוך יותר (בלי לבדוק את הסנטימנט)
- `Positive_Review`
  - אם כותב הביקורת לא כתב דבר, השדה הזה יכיל "**אין הערה חיובית**"
  - שימו לב שכותב ביקורת עשוי לכתוב ביקורת שלילית בעמודת הביקורת החיובית (למשל, "אין שום דבר טוב במלון הזה בכלל")
- `Review_Total_Positive_Word_Counts`
  - מספר גבוה יותר של מילים חיוביות מצביע על ציון גבוה יותר (בלי לבדוק את הסנטימנט)
- `Review_Date` ו- `days_since_review`
  - אפשר להחיל על ביקורת מדד של עדכניות או של התיישנות (ייתכן שביקורות ישנות אינן מדויקות כמו ביקורות חדשות, משום שהנהלת המלון התחלפה, בוצעו שיפוצים, נוספה בריכה וכדומה.)
- `Tags`
  - אלה תיאורים קצרים שכותב ביקורת יכול לבחור כדי לתאר את סוג האורח שהיה (למשל, אדם שטייל לבדו או משפחה), סוג החדר שבו שהה, משך השהייה ואופן שליחת הביקורת. 
  - למרבה הצער, השימוש בתגיות האלה בעייתי. עיינו בסעיף שלהלן, הדן בתועלת שלהן

**עמודות הכותבים**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - הנתון הזה עשוי להיות גורם במודל המלצות. למשל, אם תוכלו לקבוע שכותבי ביקורות פעילים יותר, עם מאות ביקורות, נוטים יותר לכתוב ביקורת שלילית מאשר חיובית. עם זאת, כותביהן של ביקורות מסוימות אינם מזוהים באמצעות קוד ייחודי, ולכן אי אפשר לקשר אותם לקבוצת ביקורות. יש 30 כותבי ביקורות שכתבו 100 ביקורות או יותר, אבל קשה להבין כיצד הדבר יכול לסייע למודל ההמלצות.
- `Reviewer_Nationality`
  - יש אנשים שעשויים לחשוב שבני לאומים מסוימים נוטים יותר לתת ביקורת חיובית או שלילית בגלל נטייה לאומית. היזהרו מהכנסת השקפות אנקדוטליות כאלה למודלים שלכם. אלה סטריאוטיפים לאומיים (ולעיתים גם גזעיים) , וכל כותב ביקורת היה אדם יחיד שכתב ביקורת על סמך ניסיונו. ייתכן שהחוויה שלו עברה דרך מסננים רבים, כגון שהיותיו הקודמות בבתי מלון, המרחק שנסע ומזגו האישי. קשה להצדיק את המחשבה שהלאום שלו הוא הסיבה לציון הביקורת.

##### דוגמאות

| ציון ממוצע | מספר הביקורות הכולל | ציון הכותב | ביקורת <br />שלילית                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | ביקורת חיובית                 | תגיות                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | זה כרגע לא מלון אלא אתר בנייה. הוטרדתי מרעש בנייה בלתי נסבל משעות הבוקר המוקדמות ולאורך כל היום, בזמן שנחתי אחרי נסיעה ארוכה ועבדתי בחדר. אנשים עבדו כל היום, למשל עם פטישי אוויר בחדרים הסמוכים. ביקשתי להחליף חדר, אבל לא היה חדר שקט פנוי. כדי להחמיר את המצב, חויבתי בסכום מופרז. יצאתי מהמלון בערב, כי הייתי צריך לצאת לטיסה מוקדמת מאוד, וקיבלתי חשבון מתאים. יום לאחר מכן המלון חייב אותי שוב, ללא הסכמתי, בסכום העולה על המחיר שהוזמן. זה מקום נורא. אל תענישו את עצמכם בהזמנת חדר כאן | שום דבר. מקום נורא, התרחקו ממנו | נסיעת עסקים                                זוג, חדר זוגי סטנדרטי                                שהייה של 2 לילות |

כפי שאפשר לראות, האורח הזה לא נהנה משהייתו במלון. הציון הממוצע של המלון טוב: 7.8 מתוך 10, ויש לו 1945 ביקורות, אבל כותב הביקורת הזה נתן לו 2.5 וכתב 115 מילים על החוויה השלילית שלו. אילו הוא לא היה כותב דבר בעמודת Positive_Review Positive_Review, אפשר היה להסיק שלא היה שום דבר חיובי, אבל למרבה הצער הוא כתב 7 מילות אזהרה. אם היינו סופרים רק מילים במקום להתייחס למשמעותן או לסנטימנט שלהן, היינו עלולים לקבל תמונה מעוותת של כוונת כותב הביקורת. באופן מוזר, הציון 2.5 מבלבל: אם השהייה במלון הייתה כל כך גרועה, למה לתת לו נקודות בכלל? בחינה מדוקדקת של מערך הנתונים תגלה שהציון הנמוך ביותר האפשרי הוא 2.5, ולא 0. הציון הגבוה ביותר האפשרי הוא 10.

##### תגיות

כפי שצוין לעיל, במבט ראשון, הרעיון להשתמש ב- `Tags` כדי לסווג את הנתונים נראה הגיוני. למרבה הצער, התגיות האלה אינן אחידות, ולכן במלון מסוים האפשרויות עשויות להיות *חדר ליחיד*, *חדר עם שתי מיטות יחיד*, ו- *חדר זוגי*, אבל במלון הבא הן עשויות להיות *חדר יחיד דלוקס*, *חדר קווין קלאסי*, ו- *חדר קינג אקזקיוטיב*. ייתכן שמדובר באותם דברים, אבל יש כל כך הרבה וריאציות שהאפשרויות הן:

1. לנסות לשנות את כל המונחים לתקן אחיד. זה קשה מאוד, כי לא ברור מה יהיה תהליך ההמרה בכל מקרה (למשל, *חדר יחיד קלאסי* ממופה ל- *חדר ליחיד* אבל *חדר קווין סופריור עם גן בחצר או נוף לעיר* קשה הרבה יותר למפות)

1. אפשר לנקוט בגישת NLP ולמדוד את התדירות של מונחים מסוימים, כגון *מטייל יחיד*, *נוסע עסקי*, או *משפחה עם ילדים קטנים* כפי שהם מופיעים עבור כל מלון, ולהביא זאת בחשבון בהמלצה  

בדרך כלל, תגיות הן (אך לא תמיד) שדה יחיד המכיל רשימה של 5 עד 6 ערכים מופרדים בפסיקים, המתאימים ל- *סוג הנסיעה*, *סוג האורחים*, *סוג החדר*, *מספר הלילות*, ו- *סוג המכשיר שממנו נשלחה הביקורת*. עם זאת, מכיוון שחלק מכותבי הביקורות אינם ממלאים כל שדה (ייתכן שהם משאירים שדה אחד ריק), הערכים אינם תמיד מופיעים באותו סדר.

כדוגמה, נבחן את *סוג הקבוצה*. בשדה הזה יש 1025 אפשרויות ייחודיות בעמודה `Tags` , ולמרבה הצער רק חלק מהן מתייחסות לקבוצה (חלקן מתייחסות לסוג החדר וכדומה.). אם מסננים רק את אלה שמזכירות משפחה, התוצאות כוללות הרבה *חדר משפחתי* תוצאות מסוג זה. אם כוללים את המונח *עם*, כלומר סופרים את הערכים *משפחה עם* , התוצאות טובות יותר: ביותר מ-80,000 מתוך 515,000 התוצאות מופיע הביטוי "משפחה עם ילדים קטנים" או "משפחה עם ילדים גדולים".

כלומר, עמודת התגיות אינה חסרת תועלת לחלוטין עבורנו, אבל נצטרך להשקיע עבודה כדי להפיק ממנה תועלת.

##### ציון ממוצע של המלון

יש כמה חריגות או אי-התאמות במערך הנתונים שאיני מצליח להבין, אך הן מוצגות כאן כדי שתהיו מודעים להן בעת בניית המודלים שלכם. אם תצליחו להבין אותן, ספרו לנו בבקשה באזור הדיון!

במערך הנתונים יש את העמודות הבאות הקשורות לציון הממוצע ולמספר הביקורות: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

המלון היחיד עם מספר הביקורות הגדול ביותר במערך הנתונים הזה הוא *Britannia International Hotel Canary Wharf* עם 4789 ביקורות מתוך 515,000. אבל אם נבחן את הערך של `Total_Number_of_Reviews` עבור המלון הזה, הוא 9086. אפשר לשער שיש ציונים רבים נוספים שלא צורפו אליהם ביקורות, ולכן אולי כדאי להוסיף את הערך שבעמודה `Additional_Number_of_Scoring` . ערכו הוא 2682, וחיבורו ל-4789 נותן 7,471 — עדיין חסרים 1615 כדי להגיע ל- `Total_Number_of_Reviews`. 

אם בוחנים את `Average_Score` העמודות, אפשר לשער שזהו הממוצע של הביקורות במערך הנתונים, אבל התיאור ב-Kaggle הוא "*הציון הממוצע של המלון, שחושב על סמך התגובה האחרונה בשנה האחרונה*". זה לא נראה מועיל במיוחד, אבל נוכל לחשב ממוצע משלנו על סמך ציוני הביקורות במערך הנתונים. אם נשתמש באותו מלון כדוגמה, ציון המלון הממוצע הוא 7.1, אבל הציון שחושב (הציון הממוצע שנתנו כותבי הביקורות *ב-* מערך הנתונים) הוא 6.8. זה קרוב, אך לא אותו ערך, ואפשר רק לנחש שהציונים שניתנו ב- `Additional_Number_of_Scoring` הביקורות העלו את הממוצע ל-7.1. למרבה הצער, מכיוון שאין דרך לבדוק או להוכיח את הטענה הזאת, קשה להשתמש בנתונים האלה או לסמוך עליהם `Average_Score`, `Additional_Number_of_Scoring` ו- `Total_Number_of_Reviews` כאשר הם מבוססים על נתונים שאין בידינו, או מתייחסים אליהם.

כדי לסבך את העניינים עוד יותר, למלון עם מספר הביקורות השני בגודלו יש ציון ממוצע מחושב של 8.12, ובמערך הנתונים הציון `Average_Score` הוא 8.1. האם הציון הנכון הזה הוא צירוף מקרים, או שמא יש אי-התאמה בנתונים של המלון הראשון? 

בהנחה שייתכן שהמלונות האלה הם חריגים, ושאולי רוב הערכים תואמים זה לזה (אך חלקם אינם תואמים, מסיבה כלשהי) נכתוב בהמשך תוכנית קצרה שתבחן את הערכים במערך הנתונים ותקבע כיצד נכון להשתמש בהם (או לא להשתמש בהם) .

> 🚨 הערת אזהרה
>
> בעת העבודה עם מערך הנתונים הזה תכתבו קוד שמחשב משהו מתוך הטקסט, בלי שתצטרכו לקרוא או לנתח את הטקסט בעצמכם. זוהי מהותה של עיבוד שפה טבעית (NLP): פירוש משמעות או רגש בלי שאדם יצטרך לעשות זאת. עם זאת, ייתכן שתקראו כמה מהביקורות השליליות. אני ממליץ שלא לעשות זאת, כי אין בכך צורך. חלק מהן טיפשיות או ביקורות שליליות לא רלוונטיות על מלונות, כגון „מזג האוויר לא היה נהדר” — דבר שאינו בשליטת המלון, ולמעשה אינו בשליטת איש. אבל יש גם צד אפל לכמה מהביקורות. לפעמים הביקורות השליליות הן גזעניות, סקסיסטיות או מפלות על רקע גיל. זה מצער, אך צפוי במערך נתונים שנאסף מאתר ציבורי. יש מבקרים שכותבים ביקורות שעלולות להיראות לכם דוחות, לא נוחות או מטרידות. עדיף לתת לקוד למדוד את הרגש מאשר לקרוא אותן בעצמכם ולהיפגע. עם זאת, רק מיעוט כותבים דברים כאלה, אך הם קיימים בכל זאת. 

## תרגיל - חקירת נתונים
### טעינת הנתונים

די לבחון את הנתונים באופן חזותי; עכשיו תכתבו קוד ותקבלו כמה תשובות! בקטע הזה משתמשים בספריית pandas. המשימה הראשונה שלכם היא לוודא שאתם יכולים לטעון ולקרוא את נתוני ה-CSV. לספריית pandas יש טוען CSV מהיר, והתוצאה ממוקמת במסגרת נתונים, כמו בשיעורים הקודמים. קובץ ה-CSV שאנו טוענים מכיל יותר מחצי מיליון שורות, אך רק 17 עמודות. ל-pandas יש דרכים רבות ועוצמתיות לעבודה עם מסגרת נתונים, ובהן היכולת לבצע פעולות בכל שורה. 

מכאן ואילך בשיעור הזה יופיעו קטעי קוד, הסברים על הקוד ודיון במשמעות התוצאות. השתמשו ב- _notebook.ipynb_ עבור הקוד שלכם.

נתחיל בטעינת קובץ הנתונים שבו תשתמשו:

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

כעת, לאחר שהנתונים נטענו, נוכל לבצע בהם פעולות. השאירו את הקוד הזה בראש התוכנית שלכם לקראת החלק הבא.

## חקירת הנתונים

במקרה הזה, הנתונים כבר *נקיים*, כלומר, הם מוכנים לעבודה ואינם מכילים תווים בשפות אחרות שעלולים לבלבל אלגוריתמים שמצפים לתווים באנגלית בלבד. 

✅ ייתכן שתצטרכו לעבוד עם נתונים שדורשים עיבוד ראשוני כדי לעצב אותם לפני יישום של טכניקות NLP, אבל לא הפעם. אילו הייתם צריכים לעשות זאת, איך הייתם מתמודדים עם תווים שאינם באנגלית?

עצרו לרגע וודאו שלאחר טעינת הנתונים אתם מסוגלים לחקור אותם באמצעות קוד. קל מאוד להתפתות ולהתמקד בעמודות ה- `Negative_Review` וגם `Positive_Review` . הן מכילות טקסט טבעי שאלגוריתמי ה-NLP שלכם יעבדו עליו. אבל רגע! לפני שתעברו ל-NLP ולניתוח הרגש, עליכם לפעול לפי הקוד שלהלן כדי לבדוק אם הערכים שבמערך הנתונים תואמים לערכים שאתם מחשבים באמצעות pandas.

## פעולות על מסגרת נתונים

המשימה הראשונה בשיעור הזה היא לבדוק אם הטענות הבאות נכונות, על ידי כתיבת קוד שבוחן את מסגרת הנתונים (מבלי לשנות אותה).

> כמו במשימות תכנות רבות, יש כמה דרכים לבצע זאת, אך כדאי לעשות זאת בדרך הפשוטה והקלה ביותר, במיוחד אם יהיה קל יותר להבין את הקוד כשתחזרו אליו בעתיד. למסגרות נתונים יש API מקיף, שלרוב כולל דרך יעילה לבצע את מה שאתם רוצים.

התייחסו לשאלות הבאות כאל משימות תכנות ונסו לענות עליהן בלי להסתכל בפתרון. 

1. הדפיסו את *הממדים* של מסגרת הנתונים שזה עתה טענתם (הממדים הם מספר השורות והעמודות)
2. חשבו את שכיחות הלאומים של כותבי הביקורות:
   1. כמה ערכים ייחודיים יש בעמודה `Reviewer_Nationality` ומהם?
   2. איזה לאום של כותבי ביקורות הוא הנפוץ ביותר במערך הנתונים (הדפיסו את המדינה ואת מספר הביקורות)?
   3. מהם עשרת הלאומים הבאים הנפוצים ביותר, ומהי שכיחותם?
3. איזה מלון זכה למספר הביקורות הגדול ביותר עבור כל אחד מעשרת הלאומים הנפוצים ביותר של כותבי הביקורות?
4. כמה ביקורות יש לכל מלון (שכיחות הביקורות על מלון) במערך הנתונים?
5. אף שיש `Average_Score` עמודה לכל מלון במערך הנתונים, אפשר גם לחשב ציון ממוצע (על ידי חישוב ממוצע הציונים שנתנו כל המבקרים במערך הנתונים לכל מלון). הוסיפו למסגרת הנתונים עמודה חדשה שכותרת העמודה שלה היא `Calc_Average_Score` ובה הערך הממוצע שחישבתם. 
6. האם יש מלונות שבהם אותו (מעוגל לספרה אחת אחרי הנקודה העשרונית) `Average_Score` וגם `Calc_Average_Score`?
   1. נסו לכתוב פונקציית Python שמקבלת Series (שורה) כארגומנט ומשווה בין הערכים, תוך הדפסת הודעה כשהערכים אינם שווים. לאחר מכן השתמשו בשיטת `.apply()` כדי לעבד כל שורה באמצעות הפונקציה.
7. חשבו והדפיסו כמה שורות מכילות בעמודה את הערך `Negative_Review` "No Negative" 
8. חשבו והדפיסו כמה שורות מכילות בעמודה את הערך `Positive_Review` "No Positive"
9. חשבו והדפיסו כמה שורות מכילות בעמודה את הערך `Positive_Review` "No Positive" **וגם** `Negative_Review` את הערך "No Negative"
### פתרונות הקוד

1. הדפיסו את *הממדים* של מסגרת הנתונים שזה עתה טענתם (הממדים הם מספר השורות והעמודות)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. חשבו את שכיחות הלאומים של כותבי הביקורות:

   1. כמה ערכים ייחודיים יש בעמודה `Reviewer_Nationality` ומהם?
   2. איזה לאום של כותבי ביקורות הוא הנפוץ ביותר במערך הנתונים (הדפיסו את המדינה ואת מספר הביקורות)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. מהם עשרת הלאומים הבאים הנפוצים ביותר, ומהי שכיחותם?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. איזה מלון זכה למספר הביקורות הגדול ביותר עבור כל אחד מעשרת הלאומים הנפוצים ביותר של כותבי הביקורות?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. כמה ביקורות יש לכל מלון (שכיחות הביקורות על מלון) במערך הנתונים?

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   ייתכן שתבחינו שמספר הביקורות ש- *נספרו במערך הנתונים* אינו תואם לערך שב- `Total_Number_of_Reviews`. לא ברור אם ערך זה במערך הנתונים מייצג את סך הביקורות שהיו למלון, אך לא כולן נאספו, או שמא מדובר בחישוב אחר. `Total_Number_of_Reviews` לא נעשה שימוש במודל בגלל חוסר הבהירות הזה.

5. אף שיש `Average_Score` עמודה לכל מלון במערך הנתונים, אפשר גם לחשב ציון ממוצע (על ידי חישוב ממוצע הציונים שנתנו כל המבקרים במערך הנתונים לכל מלון). הוסיפו למסגרת הנתונים עמודה חדשה שכותרת העמודה שלה היא `Calc_Average_Score` ובה הערך הממוצע שחישבתם. הדפיסו את העמודות `Hotel_Name`, `Average_Score`, וגם `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   ייתכן שתתהו גם לגבי הערך של `Average_Score` ולגבי הסיבה לכך שהוא שונה לפעמים מהציון הממוצע המחושב. מכיוון שאיננו יכולים לדעת מדוע חלק מהערכים תואמים, ואחרים שונים, במקרה הזה בטוח יותר להשתמש בציוני הביקורות שבידינו ולחשב בעצמנו את הממוצע. עם זאת, ההבדלים בדרך כלל קטנים מאוד. הנה המלונות שבהם הפער בין ממוצע מערך הנתונים לממוצע המחושב הוא הגדול ביותר:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   מכיוון שרק למלון אחד יש פער בציון שעולה על 1, כנראה שאפשר להתעלם מההבדל ולהשתמש בציון הממוצע המחושב.

6. חשבו והדפיסו כמה שורות מכילות בעמודה את הערך `Negative_Review` "No Negative" 

7. חשבו והדפיסו כמה שורות מכילות בעמודה את הערך `Positive_Review` "No Positive"

8. חשבו והדפיסו כמה שורות מכילות בעמודה את הערך `Positive_Review` "No Positive" **וגם** `Negative_Review` את הערך "No Negative"

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## דרך נוספת

דרך נוספת לספור פריטים ללא Lambdas היא להשתמש ב-sum כדי לספור את השורות:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   ייתכן ששמתם לב שיש 127 שורות שבהן מופיעים גם הערכים "No Negative" וגם "No Positive" בעמודות `Negative_Review` וגם `Positive_Review` בהתאמה. פירוש הדבר הוא שכותב הביקורת נתן למלון ציון מספרי, אך נמנע מכתיבת ביקורת חיובית או שלילית. למרבה המזל, מדובר במספר קטן של שורות (127 מתוך 515738, כלומר 0.02%), ולכן כנראה שלא תהיה לכך השפעה משמעותית על המודל או על התוצאות שלנו. ובכל זאת, אולי לא ציפיתם שמערך נתונים של ביקורות יכלול שורות ללא ביקורות, ולכן כדאי לחקור את הנתונים כדי לגלות שורות כאלה.

כעת, לאחר שחקרתם את מערך הנתונים, בשיעור הבא תסננו את הנתונים ותוסיפו ניתוח רגשות.

---
## 🚀אתגר

השיעור הזה מדגים, כפי שראינו בשיעורים הקודמים, עד כמה חשוב להבין את הנתונים ואת המגבלות שלהם לפני ביצוע פעולות עליהם. נתונים מבוססי טקסט, בפרט, דורשים בחינה זהירה. חקרו מגוון מערכי נתונים הכוללים הרבה טקסט, ובדקו אם תוכלו לגלות היבטים שעלולים להכניס הטיה או לעוות את הרגש במודל. 

## [בוחן לאחר ההרצאה](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## סקירה ולימוד עצמי

עברו על [מסלול הלמידה הזה בנושא NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) כדי לגלות כלים שכדאי לנסות בעת בניית מודלים המבוססים על דיבור ועל טקסט.

## מטלה 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->