# آزمون‌ها

این آزمون‌ها، آزمون‌های پیش و پس از جلسه برای برنامهٔ درسی یادگیری ماشین در https://aka.ms/ml-beginners

## راه‌اندازی پروژه

```
npm ci
```

از Node.js نسخهٔ 22.12 یا جدیدتر استفاده کنید. این برنامه از Vue 3، Vue Router 4 و Vue I18n 11 استفاده می‌کند،
و Vite. خروجی تولید آن همچنان در `dist`.

### کامپایل و بارگذاری مجدد فوری برای توسعه

```
npm run serve
```

### کامپایل و کوچک‌سازی برای انتشار

```
npm run build
```

### بررسی فایل‌ها از نظر خطاهای قالب‌بندی

```
npm run lint
```

از `npm run lint -- --fix` برای اعمال اصلاحات خودکار استفاده کنید.

### بررسی داده‌های آزمون و بازگشت به زبان پیش‌فرض

```
npm test
```

گردش‌کار GitHub Actions از Node 26 استفاده می‌کند.

### سفارشی‌سازی پیکربندی

به [مرجع پیکربندی Vite](https://vite.dev/config/)مراجعه کنید. برای استقرار
در یک زیرشاخه، با `npm run build -- --base=/your-path/` بسازید و
میزبان خود را طوری پیکربندی کنید که `index.html` برای مسیرهای سمت کاربر مانند `/quiz/1`.

قدردانی‌ها: از نسخهٔ اصلی این برنامهٔ آزمون سپاسگزاریم: https://github.com/arpan45/simple-quiz-vue

## استقرار در Azure

در ادامه، راهنمای گام‌به‌گامی برای شروع کار آمده است:

1. یک مخزن GitHub را فورک کنید
مطمئن شوید کد برنامهٔ وب ایستای شما در مخزن GitHub قرار دارد. این مخزن را فورک کنید.

2. یک برنامهٔ وب ایستا در Azure ایجاد کنید
- یک [حساب Azure](https://azure.microsoft.com/)
- به [پرتال Azure](https://portal.azure.com) 
- بروید، روی «Create a resource» کلیک کنید و عبارت «Static Web App» را جست‌وجو کنید.
- روی «Create» کلیک کنید.

3. برنامهٔ وب ایستا را پیکربندی کنید
- مبانی: اشتراک: اشتراک Azure خود را انتخاب کنید.
- گروه منابع: یک گروه منابع جدید ایجاد کنید یا از گروهی موجود استفاده کنید.
- نام: برای برنامهٔ وب ایستای خود نامی وارد کنید.
- منطقه: منطقه‌ای را انتخاب کنید که به کاربران شما نزدیک‌تر است.

- #### جزئیات استقرار:
- منبع: «GitHub» را انتخاب کنید.
- حساب GitHub: به Azure اجازه دهید به حساب GitHub شما دسترسی داشته باشد.
- سازمان: سازمان GitHub خود را انتخاب کنید.
- مخزن: مخزنی را که برنامهٔ وب ایستای شما در آن قرار دارد انتخاب کنید.
- شاخه: شاخه‌ای را که می‌خواهید از آن مستقر کنید انتخاب کنید.

- #### جزئیات ساخت:
- تنظیمات پیش‌فرض ساخت: چارچوبی را که برنامه‌تان با آن ساخته شده است انتخاب کنید (برای مثال، React، Angular، Vue و غیره.).
- مسیر برنامه: پوشه‌ای را که کد برنامه‌تان در آن قرار دارد مشخص کنید (برای مثال، / اگر در پوشهٔ اصلی باشد).
- مسیر API: اگر API دارید، محل آن را مشخص کنید (اختیاری).
- مسیر خروجی: پوشه‌ای را که خروجی ساخت در آن ایجاد می‌شود مشخص کنید (برای مثال، build یا dist).

4. بازبینی و ایجاد
تنظیمات خود را بازبینی کنید و روی «Create» کلیک کنید. Azure منابع لازم را راه‌اندازی می‌کند و یک گردش‌کار GitHub Actions در مخزن شما ایجاد می‌کند.

5. گردش‌کار GitHub Actions
Azure به‌طور خودکار یک فایل گردش‌کار GitHub Actions در مخزن شما ایجاد می‌کند (.github/workflows/azure-static-web-apps-<name>.yml). این گردش‌کار فرایند ساخت و استقرار را مدیریت می‌کند.

6. نظارت بر استقرار
به زبانهٔ «Actions» در مخزن GitHub خود بروید.
باید ببینید که یک گردش‌کار در حال اجراست. این گردش‌کار برنامهٔ وب ایستای شما را می‌سازد و در Azure مستقر می‌کند.
پس از پایان اجرای گردش‌کار، برنامه‌تان در نشانی Azure ارائه‌شده فعال خواهد شد.

### نمونهٔ فایل گردش‌کار

در ادامه نمونه‌ای از شکل احتمالی فایل گردش‌کار GitHub Actions آمده است:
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

### منابع بیشتر
- [مستندات Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [مستندات GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->