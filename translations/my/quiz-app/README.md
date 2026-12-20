# ဉာဏ်စမ်းမေးခွန်းများ

ဤဉာဏ်စမ်းများသည် ML သင်ရိုးညွှန်းတမ်းအတွက် ဟောပြောပွဲမတိုင်မီနှင့် ဟောပြောပွဲပြီးနောက် ဖြေဆိုရသော ဉာဏ်စမ်းများဖြစ်ပြီး၊ ဤနေရာတွင် https://aka.ms/ml-beginners

## ပရောဂျက် စတင်ပြင်ဆင်ခြင်း

```
npm ci
```

Node.js 22.12 သို့မဟုတ် ၎င်းထက်အသစ်ကို အသုံးပြုပါ။ ဤအက်ပ်တွင် Vue 3၊ Vue Router 4၊ Vue I18n 11၊
နှင့် Vite ကို အသုံးပြုထားသည်။ ထုတ်လုပ်မှုအတွက် တည်ဆောက်ထားသော ရလဒ်များကို `dist`.

### ဖွံ့ဖြိုးရေးအတွက် compile လုပ်ပြီး hot-reload လုပ်ပေးသည်

```
npm run serve
```

### ထုတ်လုပ်မှုအတွက် compile လုပ်ပြီး minify လုပ်ပေးသည်

```
npm run build
```

### ဖိုင်များကို lint စစ်ဆေးသည်

```
npm run lint
```

အလိုအလျောက် ပြင်ဆင်မှုများ ပြုလုပ်ရန် `npm run lint -- --fix` ကို အသုံးပြုပါ။

### ဉာဏ်စမ်းဒေတာနှင့် ဘာသာစကားအစားထိုးမှုကို စစ်ဆေးသည်

```
npm test
```

GitHub Actions workflow တွင် Node 26 ကို အသုံးပြုထားသည်။

### ဖွဲ့စည်းပုံကို စိတ်ကြိုက်ပြင်ဆင်ရန်

ကို ကြည့်ပါ [Vite ဖွဲ့စည်းပုံဆိုင်ရာ ကိုးကားချက်](https://vite.dev/config/). လမ်းညွှန်ခွဲတစ်ခုအောက်တွင် ဖြန့်ချိရန်
လမ်းညွှန်ခွဲတစ်ခုအောက်တွင် `npm run build -- --base=/your-path/` ကို အသုံးပြုပြီး
သင့် hosting ဝန်ဆောင်မှုကို `index.html` ကဲ့သို့ client-side လမ်းကြောင်းများအတွက် ပေးဆောင်ရန် `/quiz/1`.

အသိအမှတ်ပြုချက်များ- ဤဉာဏ်စမ်းအက်ပ်၏ မူရင်းဗားရှင်းအတွက် ကျေးဇူးတင်ပါသည်- https://github.com/arpan45/simple-quiz-vue

## Azure သို့ ဖြန့်ချိခြင်း

စတင်နိုင်ရန် ကူညီပေးမည့် အဆင့်ဆင့်လမ်းညွှန်ချက်မှာ အောက်ပါအတိုင်းဖြစ်သည်-

1. GitHub Repository ကို fork လုပ်ပါ
သင့် static web app ကုဒ်ကို သင့် GitHub repository တွင် ထည့်ထားကြောင်း သေချာပါစေ။ ဤ repository ကို fork လုပ်ပါ။

2. Azure Static Web App တစ်ခု ဖန်တီးပါ
- တစ်ခု ဖန်တီးပါ [Azure အကောင့်](https://azure.microsoft.com/)
- သို့ သွားပါ [Azure portal](https://portal.azure.com) 
- “Create a resource” ကိုနှိပ်ပြီး “Static Web App” ကို ရှာပါ။
- “Create” ကိုနှိပ်ပါ။

3. Static Web App ကို ပြင်ဆင်သတ်မှတ်ပါ
- အခြေခံအချက်များ- Subscription- သင့် Azure subscription ကို ရွေးပါ။
- Resource Group- resource group အသစ်တစ်ခု ဖန်တီးပါ၊ သို့မဟုတ် ရှိပြီးသားတစ်ခုကို အသုံးပြုပါ။
- အမည်- သင့် static web app အတွက် အမည်တစ်ခု ပေးပါ။
- ဒေသ- သင့်အသုံးပြုသူများနှင့် အနီးဆုံးဒေသကို ရွေးပါ။

- #### ဖြန့်ချိမှု အသေးစိတ်များ-
- ရင်းမြစ်- “GitHub” ကို ရွေးပါ။
- GitHub အကောင့်- သင့် GitHub အကောင့်ကို ဝင်ရောက်အသုံးပြုခွင့် Azure ကို ပေးပါ။
- အဖွဲ့အစည်း- သင့် GitHub အဖွဲ့အစည်းကို ရွေးပါ။
- Repository- သင့် static web app ပါဝင်သော repository ကို ရွေးပါ။
- Branch- ဖြန့်ချိလိုသည့် branch ကို ရွေးပါ။

- #### တည်ဆောက်မှု အသေးစိတ်များ-
- တည်ဆောက်မှု ကြိုတင်သတ်မှတ်ချက်များ- သင့်အက်ပ်ကို တည်ဆောက်ထားသည့် framework ကို ရွေးပါ (ဥပမာ React၊ Angular၊ Vue စသည်တို့။).
- အက်ပ်တည်နေရာ- သင့်အက်ပ်ကုဒ်ပါဝင်သော ဖိုင်တွဲကို သတ်မှတ်ပါ (ဥပမာ / ၎င်းသည် root ဖိုင်တွဲတွင် ရှိပါက).
- API တည်နေရာ- API ရှိပါက ၎င်း၏တည်နေရာကို သတ်မှတ်ပါ (ရွေးချယ်နိုင်သည်).
- ရလဒ်တည်နေရာ- တည်ဆောက်မှုရလဒ်ကို ထုတ်ပေးမည့် ဖိုင်တွဲကို သတ်မှတ်ပါ (ဥပမာ build သို့မဟုတ် dist).

4. ပြန်လည်စစ်ဆေးပြီး ဖန်တီးပါ
သင့်ဆက်တင်များကို ပြန်လည်စစ်ဆေးပြီး “Create” ကိုနှိပ်ပါ။ Azure သည် လိုအပ်သောရင်းမြစ်များကို ပြင်ဆင်ပေးပြီး သင့် repository တွင် GitHub Actions workflow တစ်ခုကို ဖန်တီးပေးပါမည်။

5. GitHub Actions Workflow
Azure သည် သင့် repository တွင် GitHub Actions workflow ဖိုင်တစ်ခုကို အလိုအလျောက် ဖန်တီးပေးမည် (.github/workflows/azure-static-web-apps-<name>.yml). ဤ workflow သည် တည်ဆောက်ခြင်းနှင့် ဖြန့်ချိခြင်းလုပ်ငန်းစဉ်ကို ဆောင်ရွက်ပေးမည်။

6. ဖြန့်ချိမှုကို စောင့်ကြည့်ပါ
သင့် GitHub repository ရှိ “Actions” တက်ဘ်သို့ သွားပါ။
လုပ်ဆောင်နေသော workflow တစ်ခုကို တွေ့ရပါမည်။ ဤ workflow သည် သင့် static web app ကို တည်ဆောက်ပြီး Azure သို့ ဖြန့်ချိပေးပါမည်။
workflow ပြီးဆုံးသွားသည်နှင့် သင့်အက်ပ်ကို ပေးထားသော Azure URL တွင် အသုံးပြုနိုင်ပါမည်။

### Workflow ဖိုင် နမူနာ

GitHub Actions workflow ဖိုင်၏ နမူနာပုံစံမှာ အောက်ပါအတိုင်း ဖြစ်နိုင်သည်-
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

### နောက်ထပ် ရင်းမြစ်များ
- [Azure Static Web Apps စာရွက်စာတမ်းများ](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions စာရွက်စာတမ်းများ](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ပြောကြားချက်**
ဤစာတမ်းကို AI ဘာသာပြန်ဝန်ဆောင်မှု [Co-op Translator](https://github.com/Azure/co-op-translator) အသုံးပြု၍ ဘာသာပြန်ထားပါသည်။ ကျွန်ုပ်တို့သည် တိကျမှန်ကန်မှုအတွက် ကြိုးပမ်းနေသော်လည်း၊ စက်ကိရိယာဘာသာပြန်ခြင်းများတွင် အမှားများ သို့မဟုတ် မှားယွင်းချက်များ ပါဝင်နိုင်ကြောင်း သတိပြုပါရန် လိုအပ်ပါသည်။ မူလစာတမ်းကို မူရင်းဘာသာဖြင့်သာ ယုံကြည်စိတ်ချရသော အချက်အလက်အဖြစ် သတ်မှတ်သင့်သည်။ အရေးကြီးသည့် သတင်းအချက်အလက်များအတွက် ပရော်ဖက်ရှင်နယ် လူသားဘာသာပြန်သူဝန်ဆောင်မှုကို အကြံပြုပါသည်။ ဤဘာသာပြန်ချက်ကို အသုံးပြုခြင်းမှ ဖြစ်ပေါ်လာသော နားလည်မှုကွာခြားမှုများ သို့မဟုတ် မမှန်ကန်သော အသုံးပြုမှုများအတွက် ကျွန်ုပ်တို့ တာဝန်မခံပါ။
<!-- CO-OP TRANSLATOR DISCLAIMER END -->