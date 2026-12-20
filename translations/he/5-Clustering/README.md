# מודלים של אשכולות ללמידת מכונה

אשכולות הם משימה בלמידת מכונה, שמטרתה למצוא אובייקטים הדומים זה לזה ולקבץ אותם בקבוצות הנקראות אשכולות. ההבדל בין אשכולות לגישות אחרות בלמידת מכונה הוא שהתהליך מתבצע באופן אוטומטי; למעשה, אפשר לומר שהוא ההפך מלמידה מונחית.

## נושא אזורי: מודלים של אשכולות לטעם המוזיקלי של קהל בניגריה 🎧

לקהל המגוון של ניגריה יש טעמים מוזיקליים מגוונים. בעזרת נתונים שנאספו מ-Spotify (ובהשראת [מאמר זה](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), בואו נבחן מוזיקה פופולרית בניגריה. מערך הנתונים הזה כולל נתונים על ציון ה״ריקודיות״ של שירים שונים, ״אקוסטיות״, עוצמת קול, ״דיבוריות״, פופולריות ואנרגיה. יהיה מעניין לגלות דפוסים בנתונים האלה!

![פטיפון](../../../translated_images/he/turntable.f2b86b13c53302dc.webp)

> תמונה מאת <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> באתר <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
בסדרת השיעורים הזו תגלו דרכים חדשות לניתוח נתונים באמצעות טכניקות אשכולות. אשכולות שימושיים במיוחד כשמערך הנתונים שלכם אינו כולל תוויות. אם הוא כולל תוויות, טכניקות סיווג, כמו אלה שלמדתם בשיעורים קודמים, עשויות להיות מועילות יותר. אבל כשמטרתכם לקבץ נתונים ללא תוויות, אשכולות הם דרך מצוינת לגלות דפוסים.

> ישנם כלים שימושיים עם מעט קוד שיכולים לעזור לכם ללמוד על עבודה עם מודלים של אשכולות. נסו את [Azure ML למשימה הזו](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## שיעורים

1. [מבוא לאשכולות](1-Visualize/README.md)
2. [אשכולות בשיטת K-Means](2-K-Means/README.md)

## תודות

השיעורים האלה נכתבו עם 🎶 על ידי [Jen Looper](https://www.twitter.com/jenlooper) בליווי ביקורות מועילות מאת [Rishit Dagli](https://twitter.com/rishit_dagli) ו [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

מערך הנתונים של [שירים ניגריים](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) נלקח מ-Kaggle, לאחר שנאסף מ-Spotify.

דוגמאות שימושיות ל-K-Means שסייעו ביצירת השיעור הזה כוללות את [החקירה של Iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), ואת [מחברת המבוא](https://www.kaggle.com/prashant111/k-means-clustering-with-python), וכן דוגמה היפותטית של ארגון לא ממשלתי מאת משתמש Kaggle ankandash, שאינה זמינה עוד.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->