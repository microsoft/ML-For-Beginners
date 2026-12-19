# কুইজ

এগুলো হলো ML পাঠ্যক্রমের প্রাক্‌-লেকচার ও পরবর্তী লেকচারের কুইজ, যা রয়েছে https://aka.ms/ml-beginners

## প্রকল্প সেটআপ

```
npm ci
```

Node.js 22.12 বা তার পরের সংস্করণ ব্যবহার করুন। অ্যাপটি Vue 3, Vue Router 4, Vue I18n 11
এবং Vite ব্যবহার করে। এর প্রোডাকশন আউটপুট থাকে `dist`.

### ডেভেলপমেন্টের জন্য কম্পাইল ও হট-রিলোড করে

```
npm run serve
```

### প্রোডাকশনের জন্য কম্পাইল ও মিনিফাই করে

```
npm run build
```

### ফাইলগুলোর লিন্ট পরীক্ষা করে

```
npm run lint
```

ব্যবহার করুন `npm run lint -- --fix` স্বয়ংক্রিয় সংশোধন প্রয়োগ করতে।

### কুইজের ডেটা এবং লোকেল ফলব্যাক পরীক্ষা করে

```
npm test
```

GitHub Actions ওয়ার্কফ্লোতে Node 26 ব্যবহার করা হয়েছে।

### কনফিগারেশন কাস্টমাইজ করুন

দেখুন [Vite কনফিগারেশন রেফারেন্স](https://vite.dev/config/)। কোনো সাবডিরেক্টরিতে ডিপ্লয় করার জন্য
দিয়ে বিল্ড করুন `npm run build -- --base=/your-path/` এবং কনফিগার করুন
আপনার হোস্টকে পরিবেশন করার জন্য `index.html` এর মতো ক্লায়েন্ট-সাইড রুটের জন্য `/quiz/1`.

কৃতজ্ঞতা: এই কুইজ অ্যাপটির মূল সংস্করণের জন্য ধন্যবাদ: https://github.com/arpan45/simple-quiz-vue

## Azure-এ ডিপ্লয় করা

শুরু করতে সাহায্য করার জন্য এখানে ধাপে ধাপে একটি নির্দেশিকা দেওয়া হলো:

1. একটি GitHub রিপোজিটরি ফর্ক করুন
নিশ্চিত করুন যে আপনার স্ট্যাটিক ওয়েব অ্যাপের কোড GitHub রিপোজিটরিতে আছে। এই রিপোজিটরিটি ফর্ক করুন।

2. একটি Azure Static Web App তৈরি করুন
- তৈরি করুন [Azure অ্যাকাউন্ট](https://azure.microsoft.com/)
- যান [Azure পোর্টালে](https://portal.azure.com) 
- “Create a resource”-এ ক্লিক করুন এবং “Static Web App” খুঁজুন।
- “Create”-এ ক্লিক করুন।

3. Static Web App কনফিগার করুন
- মৌলিক তথ্য: Subscription: আপনার Azure সাবস্ক্রিপশন নির্বাচন করুন।
- Resource Group: একটি নতুন resource group তৈরি করুন অথবা আগে থেকে থাকা একটি ব্যবহার করুন।
- Name: আপনার স্ট্যাটিক ওয়েব অ্যাপের জন্য একটি নাম দিন।
- Region: আপনার ব্যবহারকারীদের সবচেয়ে কাছের অঞ্চলটি বেছে নিন।

- #### ডিপ্লয়মেন্টের বিবরণ:
- Source: “GitHub” নির্বাচন করুন।
- GitHub Account: আপনার GitHub অ্যাকাউন্টে প্রবেশাধিকার দেওয়ার জন্য Azure-কে অনুমোদন দিন।
- Organization: আপনার GitHub সংস্থা নির্বাচন করুন।
- Repository: আপনার স্ট্যাটিক ওয়েব অ্যাপ থাকা রিপোজিটরিটি বেছে নিন।
- Branch: যে ব্রাঞ্চ থেকে ডিপ্লয় করতে চান, সেটি নির্বাচন করুন।

- #### বিল্ডের বিবরণ:
- Build Presets: আপনার অ্যাপটি যে ফ্রেমওয়ার্ক দিয়ে তৈরি, সেটি বেছে নিন (যেমন, React, Angular, Vue ইত্যাদি।).
- App Location: আপনার অ্যাপের কোড থাকা ফোল্ডারটি নির্দিষ্ট করুন (যেমন, / যদি এটি রুটে থাকে).
- API Location: আপনার API থাকলে, এর অবস্থান নির্দিষ্ট করুন (ঐচ্ছিক).
- Output Location: বিল্ড আউটপুট তৈরি হওয়া ফোল্ডারটি নির্দিষ্ট করুন (যেমন, build বা dist).

4. পর্যালোচনা করে তৈরি করুন
আপনার সেটিংস পর্যালোচনা করে “Create”-এ ক্লিক করুন। Azure প্রয়োজনীয় রিসোর্স সেট আপ করবে এবং আপনার রিপোজিটরিতে একটি GitHub Actions ওয়ার্কফ্লো তৈরি করবে।

5. GitHub Actions ওয়ার্কফ্লো
Azure স্বয়ংক্রিয়ভাবে আপনার রিপোজিটরিতে একটি GitHub Actions ওয়ার্কফ্লো ফাইল তৈরি করবে (।github/workflows/azure-static-web-apps-<name>.yml)। এই ওয়ার্কফ্লো বিল্ড এবং ডিপ্লয়মেন্ট প্রক্রিয়া পরিচালনা করবে।

6. ডিপ্লয়মেন্ট পর্যবেক্ষণ করুন
আপনার GitHub রিপোজিটরির “Actions” ট্যাবে যান।
আপনার একটি ওয়ার্কফ্লো চলতে দেখা উচিত। এই ওয়ার্কফ্লো আপনার স্ট্যাটিক ওয়েব অ্যাপ বিল্ড করে Azure-এ ডিপ্লয় করবে।
ওয়ার্কফ্লো সম্পন্ন হলে, দেওয়া Azure URL-এ আপনার অ্যাপটি চালু হয়ে যাবে।

### ওয়ার্কফ্লো ফাইলের উদাহরণ

GitHub Actions ওয়ার্কফ্লো ফাইলটি কেমন হতে পারে, তার একটি উদাহরণ এখানে দেওয়া হলো:
নাম: Azure Static Web Apps CI/CD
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

### অতিরিক্ত রিসোর্স
- [Azure Static Web Apps-এর ডকুমেন্টেশন](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions-এর ডকুমেন্টেশন](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->