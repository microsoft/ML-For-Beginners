# الاختبارات

هذه الاختبارات هي اختبارات ما قبل المحاضرة وما بعدها لمنهج تعلّم الآلة في https://aka.ms/ml-beginners

## إعداد المشروع

```
npm ci
```

استخدم Node.js بالإصدار 22.12 أو أحدث. يستخدم التطبيق Vue 3 وVue Router 4 وVue I18n 11،
وVite. يظل ناتج الإنتاج في `dist`.

### الترجمة البرمجية وإعادة التحميل الفوري أثناء التطوير

```
npm run serve
```

### الترجمة البرمجية والتصغير للإنتاج

```
npm run build
```

### فحص الملفات

```
npm run lint
```

استخدم `npm run lint -- --fix` لتطبيق الإصلاحات التلقائية.

### التحقق من بيانات الاختبارات والرجوع إلى اللغة الافتراضية

```
npm test
```

يستخدم سير عمل GitHub Actions الإصدار 26 من Node.

### تخصيص الإعدادات

اطّلع على [مرجع إعدادات Vite](https://vite.dev/config/). لنشر التطبيق
ضمن دليل فرعي، أنشئ الإصدار باستخدام `npm run build -- --base=/your-path/` واضبط
مضيفك ليقدّم `index.html` لمسارات جهة العميل مثل `/quiz/1`.

شكر وتقدير: شكرًا للإصدار الأصلي من تطبيق الاختبارات هذا: https://github.com/arpan45/simple-quiz-vue

## النشر على Azure

إليك دليلًا خطوة بخطوة لمساعدتك على البدء:

1. أنشئ تفرّعًا لمستودع GitHub
تأكّد من وجود شفرة تطبيق الويب الثابت في مستودع GitHub لديك. أنشئ تفرّعًا لهذا المستودع.

2. إنشاء تطبيق ويب ثابت على Azure
- أنشئ [حساب Azure](https://azure.microsoft.com/)
- انتقل إلى [مدخل Azure](https://portal.azure.com) 
- انقر على «إنشاء مورد» وابحث عن «تطبيق ويب ثابت».
- انقر على «إنشاء».

3. إعداد تطبيق الويب الثابت
- الأساسيات: الاشتراك: حدّد اشتراك Azure الخاص بك.
- مجموعة الموارد: أنشئ مجموعة موارد جديدة أو استخدم مجموعة موجودة.
- الاسم: أدخل اسمًا لتطبيق الويب الثابت.
- المنطقة: اختر المنطقة الأقرب إلى المستخدمين.

- #### تفاصيل النشر:
- المصدر: اختر «GitHub».
- حساب GitHub: امنح Azure الإذن بالوصول إلى حساب GitHub الخاص بك.
- المؤسسة: اختر مؤسسة GitHub الخاصة بك.
- المستودع: اختر المستودع الذي يحتوي على تطبيق الويب الثابت.
- الفرع: اختر الفرع الذي تريد النشر منه.

- #### تفاصيل الإنشاء:
- إعدادات الإنشاء المسبقة: اختر إطار العمل الذي بُني به تطبيقك (مثل React أو Angular أو Vue وغيرها.).
- موقع التطبيق: حدّد المجلد الذي يحتوي على شفرة تطبيقك (مثل / إذا كان في الدليل الجذر).
- موقع API: إذا كان لديك API، فحدّد موقعه (اختياري).
- موقع الإخراج: حدّد المجلد الذي يُنشأ فيه ناتج الإنشاء (مثل build أو dist).

4. المراجعة والإنشاء
راجع إعداداتك وانقر على «إنشاء». سيُعدّ Azure الموارد اللازمة وينشئ سير عمل GitHub Actions في مستودعك.

5. سير عمل GitHub Actions
سينشئ Azure تلقائيًا ملف سير عمل GitHub Actions في مستودعك (.github/workflows/azure-static-web-apps-<name>.yml). سيتولى سير العمل هذا عملية الإنشاء والنشر.

6. مراقبة النشر
انتقل إلى علامة التبويب «Actions» في مستودع GitHub.
من المفترض أن ترى سير عمل قيد التشغيل. سينشئ سير العمل هذا تطبيق الويب الثابت وينشره على Azure.
بعد اكتمال سير العمل، سيصبح تطبيقك متاحًا على عنوان URL الخاص بـ Azure الذي تم توفيره.

### مثال على ملف سير العمل

إليك مثالًا لما قد يبدو عليه ملف سير عمل GitHub Actions:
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

### موارد إضافية
- [وثائق Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [وثائق GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->