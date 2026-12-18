# חידונים

החידונים האלה הם חידוני טרום ההרצאה ואחריה עבור תוכנית הלימודים של ML בכתובת https://aka.ms/ml-beginners

## הגדרת הפרויקט

```
npm ci
```

השתמשו ב-Node.js בגרסה 22.12 ומעלה. האפליקציה משתמשת ב-Vue 3, ב-Vue Router 4 וב-Vue I18n 11,
וב-Vite. פלט הייצור שלה נשמר ב- `dist`.

### קומפילציה וטעינה חמה לצורכי פיתוח

```
npm run serve
```

### קומפילציה ומזעור לצורכי ייצור

```
npm run build
```

### בדיקת קבצים באמצעות Lint

```
npm run lint
```

השתמשו ב- `npm run lint -- --fix` כדי להחיל תיקונים אוטומטיים.

### בדיקת נתוני החידון וברירת המחדל של השפה

```
npm test
```

תהליך העבודה של GitHub Actions משתמש ב-Node 26.

### התאמה אישית של התצורה

עיינו ב- [מדריך העזר לתצורת Vite](https://vite.dev/config/). לפריסה
בתיקיית משנה, בצעו build באמצעות `npm run build -- --base=/your-path/` והגדירו את
השרת שלכם כך שיגיש את `index.html` עבור נתיבים בצד הלקוח, כגון `/quiz/1`.

תודות: תודה ליוצרים של הגרסה המקורית של אפליקציית החידונים הזו: https://github.com/arpan45/simple-quiz-vue

## פריסה ב-Azure

הנה מדריך שלב אחר שלב שיעזור לכם להתחיל:

1. צרו Fork למאגר GitHub
ודאו שקוד אפליקציית האינטרנט הסטטית שלכם נמצא במאגר GitHub. צרו Fork למאגר הזה.

2. יצירת אפליקציית אינטרנט סטטית ב-Azure
- צרו [חשבון Azure](https://azure.microsoft.com/)
- עברו אל [פורטל Azure](https://portal.azure.com) 
- לחצו על „יצירת משאב” וחפשו „אפליקציית אינטרנט סטטית”.
- לחצו על „יצירה”.

3. הגדרת אפליקציית האינטרנט הסטטית
- יסודות: מינוי: בחרו את מינוי Azure שלכם.
- קבוצת משאבים: צרו קבוצת משאבים חדשה או השתמשו בקבוצה קיימת.
- שם: ציינו שם לאפליקציית האינטרנט הסטטית שלכם.
- אזור: בחרו את האזור הקרוב ביותר למשתמשים שלכם.

- #### פרטי פריסה:
- מקור: בחרו „GitHub”.
- חשבון GitHub: העניקו ל-Azure הרשאה לגשת לחשבון GitHub שלכם.
- ארגון: בחרו את ארגון GitHub שלכם.
- מאגר: בחרו את המאגר שמכיל את אפליקציית האינטרנט הסטטית שלכם.
- ענף: בחרו את הענף שממנו ברצונכם לפרוס.

- #### פרטי Build:
- הגדרות קבועות מראש ל-Build: בחרו את המסגרת שבה נבנתה האפליקציה שלכם (למשל, React, Angular, Vue וכן הלאה.).
- מיקום האפליקציה: ציינו את התיקייה שמכילה את קוד האפליקציה שלכם (למשל, / אם היא נמצאת בתיקיית השורש).
- מיקום ה-API: אם יש לכם API, ציינו את מיקומו (אופציונלי).
- מיקום הפלט: ציינו את התיקייה שבה נוצר פלט ה-Build (למשל, build או dist).

4. סקירה ויצירה
בדקו את ההגדרות ולחצו על „יצירה”. Azure יגדיר את המשאבים הדרושים ויצור תהליך עבודה של GitHub Actions במאגר שלכם.

5. תהליך עבודה של GitHub Actions
Azure ייצור באופן אוטומטי קובץ של תהליך עבודה של GitHub Actions במאגר שלכם (.github/workflows/azure-static-web-apps-<name>.yml). תהליך העבודה הזה יטפל בתהליך ה-Build והפריסה.

6. מעקב אחר הפריסה
עברו לכרטיסייה „Actions” במאגר GitHub שלכם.
אמור להופיע תהליך עבודה שפועל. תהליך העבודה הזה יבנה ויפרוס את אפליקציית האינטרנט הסטטית שלכם ל-Azure.
לאחר שתהליך העבודה יסתיים, האפליקציה שלכם תהיה זמינה בכתובת ה-URL של Azure שסופקה.

### דוגמה לקובץ תהליך עבודה

הנה דוגמה לאופן שבו קובץ תהליך העבודה של GitHub Actions עשוי להיראות:
name: Azure Static Web Apps CI/CD
```
on:
  push:
    branches:
      - main
  pull_request:
    types: [opened, synchronize, reopened, closed]
    branches:
      - main

jobs:
  build_and_deploy_job:
    runs-on: ubuntu-latest
    name: Build and Deploy Job
    steps:
      - uses: actions/checkout@v2
      - name: Build And Deploy
        id: builddeploy
        uses: Azure/static-web-apps-deploy@v1
        with:
          azure_static_web_apps_api_token: ${{ secrets.AZURE_STATIC_WEB_APPS_API_TOKEN }}
          repo_token: ${{ secrets.GITHUB_TOKEN }}
          action: "upload"
          app_location: "/quiz-app" # App source code path
          api_location: ""API source code path optional
          output_location: "dist" #Built app content directory - optional
```

### משאבים נוספים
- [תיעוד של Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [תיעוד של GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->