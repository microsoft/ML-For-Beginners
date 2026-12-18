# בנו יישום אינטרנט לשימוש במודל למידת המכונה שלכם

בחלק זה של תוכנית הלימודים תתוודעו לנושא יישומי בלמידת מכונה: כיצד לשמור את מודל Scikit-learn שלכם בקובץ שאפשר להשתמש בו כדי לבצע חיזויים בתוך יישום אינטרנט. לאחר שמירת המודל, תלמדו כיצד להשתמש בו ביישום אינטרנט שנבנה באמצעות Flask. תחילה תיצרו מודל באמצעות נתונים שעוסקים כולם בתצפיות עב״מים! לאחר מכן, תבנו יישום אינטרנט שיאפשר לכם להזין מספר שניות וערכי קו רוחב וקו אורך, כדי לחזות איזו מדינה דיווחה על תצפית בעב״ם.

![חניית עב״מים](../../../translated_images/he/ufo.9e787f5161da9d4d.webp)

צילום מאת <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">מייקל הרן</a> ב־ <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## שיעורים

1. [בניית יישום אינטרנט](1-Web-App/README.md)

## קרדיטים

״בניית יישום אינטרנט״ נכתב ♥️ על ידי [ג'ן לופר](https://twitter.com/jenlooper).

♥️ את החידונים כתב רוהאן ראג'.

מערך הנתונים מכיל דיווחים על תצפיות עב״מים שהועברו למרכז הלאומי לדיווח על עב״מים (NUFORC). הוא פורסם במקור ב־ [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (עותק בארכיון), והמאגר הזה כולל אותו בשם [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

הארכיטקטורה של יישום האינטרנט הוצעה בחלקה על ידי [עבודתו של אבינאב סאגר](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->