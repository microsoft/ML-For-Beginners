# کوئز

یہ کوئز ML نصاب کے لیکچر سے پہلے اور بعد کے کوئز ہیں، جو دستیاب ہیں https://aka.ms/ml-beginners

## پروجیکٹ کی ترتیب

```
npm ci
```

Node.js 22.12 یا اس سے نیا ورژن استعمال کریں۔ ایپ Vue 3، Vue Router 4، Vue I18n 11 استعمال کرتی ہے،
اور Vite۔ اس کا پروڈکشن آؤٹ پٹ اسی میں رہتا ہے `dist`.

### ترقی کے لیے کمپائل کرتا ہے اور ہاٹ ری لوڈ کرتا ہے

```
npm run serve
```

### پروڈکشن کے لیے کمپائل کرتا ہے اور منیفائی کرتا ہے

```
npm run build
```

### فائلوں کی لنٹنگ کرتا ہے

```
npm run lint
```

استعمال کریں `npm run lint -- --fix` خودکار اصلاحات لاگو کرنے کے لیے۔

### کوئز ڈیٹا اور لوکیل فال بیک کی جانچ کرتا ہے

```
npm test
```

GitHub Actions ورک فلو Node 26 استعمال کرتا ہے۔

### کنفیگریشن حسبِ ضرورت بنائیں

دیکھیں [Vite کنفیگریشن کا حوالہ](https://vite.dev/config/)۔ کسی ذیلی ڈائریکٹری میں تعیناتی کے لیے
اس کے تحت بنائیں `npm run build -- --base=/your-path/` اور کنفیگر کریں
اپنے ہوسٹ کو پیش کرنے کے لیے `index.html` کلائنٹ سائیڈ روٹس، مثلاً `/quiz/1`.

کریڈٹس: اس کوئز ایپ کے اصل ورژن کا شکریہ: https://github.com/arpan45/simple-quiz-vue

## Azure پر تعیناتی

آغاز میں مدد کے لیے یہ مرحلہ وار رہنما ہے:

1. GitHub ریپوزٹری کو فورک کریں
یقینی بنائیں کہ آپ کی اسٹیٹک ویب ایپ کا کوڈ آپ کی GitHub ریپوزٹری میں موجود ہے۔ اس ریپوزٹری کو فورک کریں۔

2. Azure Static Web App بنائیں
- ایک [Azure اکاؤنٹ](https://azure.microsoft.com/)
- پر جائیں [Azure پورٹل](https://portal.azure.com) 
- “Create a resource” پر کلک کریں اور “Static Web App” تلاش کریں۔
- “Create” پر کلک کریں۔

3. Static Web App کنفیگر کریں
- بنیادی معلومات: سبسکرپشن: اپنی Azure سبسکرپشن منتخب کریں۔
- ریسورس گروپ: نیا ریسورس گروپ بنائیں یا موجودہ گروپ استعمال کریں۔
- نام: اپنی اسٹیٹک ویب ایپ کے لیے ایک نام درج کریں۔
- علاقہ: اپنے صارفین کے قریب ترین علاقہ منتخب کریں۔

- #### تعیناتی کی تفصیلات:
- ماخذ: “GitHub” منتخب کریں۔
- GitHub اکاؤنٹ: Azure کو اپنے GitHub اکاؤنٹ تک رسائی کی اجازت دیں۔
- تنظیم: اپنی GitHub تنظیم منتخب کریں۔
- ریپوزٹری: وہ ریپوزٹری منتخب کریں جس میں آپ کی اسٹیٹک ویب ایپ موجود ہے۔
- برانچ: وہ برانچ منتخب کریں جس سے آپ تعیناتی کرنا چاہتے ہیں۔

- #### بلڈ کی تفصیلات:
- بلڈ پری سیٹس: وہ فریم ورک منتخب کریں جس میں آپ کی ایپ بنائی گئی ہے (مثلاً React، Angular، Vue وغیرہ۔).
- ایپ کا مقام: وہ فولڈر بتائیں جس میں آپ کی ایپ کا کوڈ موجود ہے (مثلاً، / اگر یہ روٹ میں ہو).
- API کا مقام: اگر آپ کے پاس API ہے تو اس کا مقام بتائیں (اختیاری).
- آؤٹ پٹ کا مقام: وہ فولڈر بتائیں جہاں بلڈ آؤٹ پٹ تیار ہوتا ہے (مثلاً build یا dist).

4. جائزہ لیں اور بنائیں
اپنی ترتیبات کا جائزہ لیں اور “Create” پر کلک کریں۔ Azure ضروری وسائل ترتیب دے گا اور آپ کی ریپوزٹری میں GitHub Actions ورک فلو بنائے گا۔

5. GitHub Actions ورک فلو
Azure خودکار طور پر آپ کی ریپوزٹری میں GitHub Actions ورک فلو فائل بنائے گا (.github/workflows/azure-static-web-apps-<name>.yml)۔ یہ ورک فلو بلڈ اور تعیناتی کے عمل کو سنبھالے گا۔

6. تعیناتی کی نگرانی کریں
اپنی GitHub ریپوزٹری میں “Actions” ٹیب پر جائیں۔
آپ کو ایک چلتا ہوا ورک فلو نظر آنا چاہیے۔ یہ ورک فلو آپ کی اسٹیٹک ویب ایپ کو Azure پر بنائے گا اور تعینات کرے گا۔
ورک فلو مکمل ہونے کے بعد، آپ کی ایپ فراہم کردہ Azure URL پر براہِ راست دستیاب ہوگی۔

### ورک فلو کی مثال والی فائل

GitHub Actions ورک فلو فائل کی ایک مثال یہ ہو سکتی ہے:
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

### اضافی وسائل
- [Azure Static Web Apps کی دستاویزات](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions کی دستاویزات](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->