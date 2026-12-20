# ਕਵਿਜ਼

ਇਹ ਕਵਿਜ਼ ML ਪਾਠਕ੍ਰਮ ਦੇ ਲੈਕਚਰ ਤੋਂ ਪਹਿਲਾਂ ਅਤੇ ਬਾਅਦ ਵਾਲੇ ਕਵਿਜ਼ ਹਨ, ਜੋ https://aka.ms/ml-beginners

## ਪ੍ਰੋਜੈਕਟ ਸੈੱਟਅੱਪ

```
npm ci
```

Node.js 22.12 ਜਾਂ ਇਸ ਤੋਂ ਨਵਾਂ ਵਰਤੋ। ਐਪ Vue 3, Vue Router 4, Vue I18n 11 ਦੀ ਵਰਤੋਂ ਕਰਦੀ ਹੈ,
ਅਤੇ Vite ਦੀ। ਇਸਦਾ ਪ੍ਰੋਡਕਸ਼ਨ ਆਉਟਪੁੱਟ ਇੱਥੇ ਰਹਿੰਦਾ ਹੈ `dist`.

### ਵਿਕਾਸ ਲਈ ਕੰਪਾਇਲ ਕਰਦਾ ਹੈ ਅਤੇ ਹਾਟ ਰੀਲੋਡ ਕਰਦਾ ਹੈ

```
npm run serve
```

### ਪ੍ਰੋਡਕਸ਼ਨ ਲਈ ਕੰਪਾਇਲ ਕਰਦਾ ਹੈ ਅਤੇ ਮਿਨੀਫਾਈ ਕਰਦਾ ਹੈ

```
npm run build
```

### ਫ਼ਾਈਲਾਂ ਦੀ ਲਿੰਟ ਜਾਂਚ ਕਰਦਾ ਹੈ

```
npm run lint
```

ਵਰਤੋ `npm run lint -- --fix` ਆਟੋਮੈਟਿਕ ਸੁਧਾਰ ਲਾਗੂ ਕਰਨ ਲਈ।

### ਕਵਿਜ਼ ਡੇਟਾ ਅਤੇ ਲੋਕੈਲ ਫ਼ਾਲਬੈਕ ਦੀ ਜਾਂਚ ਕਰਦਾ ਹੈ

```
npm test
```

GitHub Actions ਵਰਕਫ਼ਲੋ Node 26 ਦੀ ਵਰਤੋਂ ਕਰਦਾ ਹੈ।

### ਕੌਂਫਿਗਰੇਸ਼ਨ ਨੂੰ ਅਨੁਕੂਲਿਤ ਕਰੋ

ਵੇਖੋ [Vite ਕੌਂਫਿਗਰੇਸ਼ਨ ਹਵਾਲਾ](https://vite.dev/config/)। ਸਬਡਾਇਰੈਕਟਰੀ ਹੇਠਾਂ ਡਿਪਲੌਇਮੈਂਟ ਲਈ
ਨਾਲ ਬਿਲਡ ਕਰੋ `npm run build -- --base=/your-path/` ਅਤੇ ਕੌਂਫਿਗਰ ਕਰੋ
ਆਪਣੇ ਹੋਸਟ ਨੂੰ ਸਰਵ ਕਰਨ ਲਈ `index.html` ਕਲਾਇੰਟ-ਸਾਈਡ ਰੂਟਾਂ ਲਈ, ਜਿਵੇਂ ਕਿ `/quiz/1`.

ਸ਼੍ਰੇਯ: ਇਸ ਕਵਿਜ਼ ਐਪ ਦੇ ਮੂਲ ਰੂਪ ਲਈ ਧੰਨਵਾਦ: https://github.com/arpan45/simple-quiz-vue

## Azure ਉੱਤੇ ਡਿਪਲੌਇ ਕਰਨਾ

ਸ਼ੁਰੂਆਤ ਕਰਨ ਲਈ ਇਹ ਕਦਮ-ਦਰ-ਕਦਮ ਗਾਈਡ ਹੈ:

1. GitHub ਰਿਪੋਜ਼ਟਰੀ ਨੂੰ ਫੋਰਕ ਕਰੋ
ਯਕੀਨੀ ਬਣਾਓ ਕਿ ਤੁਹਾਡੀ ਸਟੈਟਿਕ ਵੈੱਬ ਐਪ ਦਾ ਕੋਡ ਤੁਹਾਡੀ GitHub ਰਿਪੋਜ਼ਟਰੀ ਵਿੱਚ ਹੈ। ਇਸ ਰਿਪੋਜ਼ਟਰੀ ਨੂੰ ਫੋਰਕ ਕਰੋ।

2. Azure Static Web App ਬਣਾਓ
- ਇੱਕ [Azure ਖਾਤਾ](https://azure.microsoft.com/)
- 'ਤੇ ਜਾਓ [Azure ਪੋਰਟਲ](https://portal.azure.com) 
- “Create a resource” 'ਤੇ ਕਲਿੱਕ ਕਰੋ ਅਤੇ “Static Web App” ਖੋਜੋ।
- “Create” 'ਤੇ ਕਲਿੱਕ ਕਰੋ।

3. Static Web App ਨੂੰ ਕੌਂਫਿਗਰ ਕਰੋ
- ਮੁੱਢਲੀਆਂ ਸੈਟਿੰਗਾਂ: ਸਬਸਕ੍ਰਿਪਸ਼ਨ: ਆਪਣੀ Azure ਸਬਸਕ੍ਰਿਪਸ਼ਨ ਚੁਣੋ।
- ਸਰੋਤ ਸਮੂਹ: ਨਵਾਂ ਸਰੋਤ ਸਮੂਹ ਬਣਾਓ ਜਾਂ ਮੌਜੂਦਾ ਵਰਤੋ।
- ਨਾਮ: ਆਪਣੀ ਸਟੈਟਿਕ ਵੈੱਬ ਐਪ ਲਈ ਨਾਮ ਦਿਓ।
- ਖੇਤਰ: ਆਪਣੇ ਵਰਤੋਂਕਾਰਾਂ ਦੇ ਸਭ ਤੋਂ ਨੇੜਲਾ ਖੇਤਰ ਚੁਣੋ।

- #### ਡਿਪਲੌਇਮੈਂਟ ਵੇਰਵੇ:
- ਸਰੋਤ: “GitHub” ਚੁਣੋ।
- GitHub ਖਾਤਾ: Azure ਨੂੰ ਆਪਣੇ GitHub ਖਾਤੇ ਤੱਕ ਪਹੁੰਚ ਦੀ ਇਜਾਜ਼ਤ ਦਿਓ।
- ਸੰਸਥਾ: ਆਪਣੀ GitHub ਸੰਸਥਾ ਚੁਣੋ।
- ਰਿਪੋਜ਼ਟਰੀ: ਉਹ ਰਿਪੋਜ਼ਟਰੀ ਚੁਣੋ ਜਿਸ ਵਿੱਚ ਤੁਹਾਡੀ ਸਟੈਟਿਕ ਵੈੱਬ ਐਪ ਹੈ।
- ਬ੍ਰਾਂਚ: ਉਹ ਬ੍ਰਾਂਚ ਚੁਣੋ ਜਿਸ ਤੋਂ ਤੁਸੀਂ ਡਿਪਲੌਇ ਕਰਨਾ ਚਾਹੁੰਦੇ ਹੋ।

- #### ਬਿਲਡ ਵੇਰਵੇ:
- ਬਿਲਡ ਪ੍ਰੀਸੈੱਟ: ਉਹ ਫ਼ਰੇਮਵਰਕ ਚੁਣੋ ਜਿਸ ਨਾਲ ਤੁਹਾਡੀ ਐਪ ਬਣਾਈ ਗਈ ਹੈ (ਜਿਵੇਂ React, Angular, Vue ਆਦਿ।).
- ਐਪ ਟਿਕਾਣਾ: ਉਹ ਫੋਲਡਰ ਦੱਸੋ ਜਿਸ ਵਿੱਚ ਤੁਹਾਡਾ ਐਪ ਕੋਡ ਹੈ (ਜਿਵੇਂ ਕਿ / ਜੇ ਇਹ ਰੂਟ ਵਿੱਚ ਹੈ).
- API ਟਿਕਾਣਾ: ਜੇ ਤੁਹਾਡੇ ਕੋਲ API ਹੈ, ਤਾਂ ਇਸਦਾ ਟਿਕਾਣਾ ਦੱਸੋ (ਵਿਕਲਪਿਕ).
- ਆਉਟਪੁੱਟ ਟਿਕਾਣਾ: ਉਹ ਫੋਲਡਰ ਦੱਸੋ ਜਿੱਥੇ ਬਿਲਡ ਆਉਟਪੁੱਟ ਬਣਦੀ ਹੈ (ਜਿਵੇਂ build ਜਾਂ dist).

4. ਸਮੀਖਿਆ ਕਰੋ ਅਤੇ ਬਣਾਓ
ਆਪਣੀਆਂ ਸੈਟਿੰਗਾਂ ਦੀ ਸਮੀਖਿਆ ਕਰੋ ਅਤੇ “Create” 'ਤੇ ਕਲਿੱਕ ਕਰੋ। Azure ਲੋੜੀਂਦੇ ਸਰੋਤ ਸੈੱਟਅੱਪ ਕਰੇਗਾ ਅਤੇ ਤੁਹਾਡੀ ਰਿਪੋਜ਼ਟਰੀ ਵਿੱਚ GitHub Actions ਵਰਕਫ਼ਲੋ ਬਣਾਏਗਾ।

5. GitHub Actions ਵਰਕਫ਼ਲੋ
Azure ਤੁਹਾਡੀ ਰਿਪੋਜ਼ਟਰੀ ਵਿੱਚ ਆਪਣੇ ਆਪ GitHub Actions ਵਰਕਫ਼ਲੋ ਫ਼ਾਈਲ ਬਣਾਏਗਾ (.github/workflows/azure-static-web-apps-<name>.yml)। ਇਹ ਵਰਕਫ਼ਲੋ ਬਿਲਡ ਅਤੇ ਡਿਪਲੌਇਮੈਂਟ ਦੀ ਪ੍ਰਕਿਰਿਆ ਸੰਭਾਲੇਗਾ।

6. ਡਿਪਲੌਇਮੈਂਟ ਦੀ ਨਿਗਰਾਨੀ ਕਰੋ
ਆਪਣੀ GitHub ਰਿਪੋਜ਼ਟਰੀ ਵਿੱਚ “Actions” ਟੈਬ 'ਤੇ ਜਾਓ।
ਤੁਹਾਨੂੰ ਇੱਕ ਵਰਕਫ਼ਲੋ ਚੱਲਦਾ ਦਿਖਾਈ ਦੇਣਾ ਚਾਹੀਦਾ ਹੈ। ਇਹ ਵਰਕਫ਼ਲੋ ਤੁਹਾਡੀ ਸਟੈਟਿਕ ਵੈੱਬ ਐਪ ਨੂੰ ਬਿਲਡ ਕਰਕੇ Azure ਉੱਤੇ ਡਿਪਲੌਇ ਕਰੇਗਾ।
ਵਰਕਫ਼ਲੋ ਪੂਰਾ ਹੋਣ 'ਤੇ, ਤੁਹਾਡੀ ਐਪ ਦਿੱਤੇ ਗਏ Azure URL 'ਤੇ ਲਾਈਵ ਹੋ ਜਾਵੇਗੀ।

### ਵਰਕਫ਼ਲੋ ਫ਼ਾਈਲ ਦੀ ਉਦਾਹਰਨ

ਇੱਥੇ ਇੱਕ ਉਦਾਹਰਨ ਹੈ ਕਿ GitHub Actions ਵਰਕਫ਼ਲੋ ਫ਼ਾਈਲ ਕਿਹੋ ਜਿਹੀ ਲੱਗ ਸਕਦੀ ਹੈ:
ਨਾਮ: Azure Static Web Apps CI/CD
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

### ਵਾਧੂ ਸਰੋਤ
- [Azure Static Web Apps ਦਸਤਾਵੇਜ਼](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions ਦਸਤਾਵੇਜ਼](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->