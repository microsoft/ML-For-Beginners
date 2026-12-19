# Kwiz dem

Dis quiz dem na di quiz wey dem dey do before and after lecture for di ML curriculum for https://aka.ms/ml-beginners

## Set up project

```
npm ci
```

Use Node.js 22.12 or newer. Di app dey use Vue 3, Vue Router 4, Vue I18n 11,
and Vite. Di production output still dey inside `dist`.

### E dey compile and hot-reload for development

```
npm run serve
```

### E dey compile and minify for production

```
npm run build
```

### E dey lint files

```
npm run lint
```

Use `npm run lint -- --fix` to apply automatic fixes.

### E dey check quiz data and locale fallback

```
npm test
```

Di GitHub Actions workflow dey use Node 26.

### Customize configuration

Luk [Vite configuration reference](https://vite.dev/config/). Sapos dem wan deploy
under one subdirectory, build wit `npm run build -- --base=/your-path/` and configure
your host to serve `index.html` for client-side routes like `/quiz/1`.

Credits: Tank you to di original version of dis quiz app: https://github.com/arpan45/simple-quiz-vue

## Deploy to Azure

Na dis guide go show you step by step how you fit get started:

1. Fork one GitHub Repository
Make sure say di code for your static web app dey inside your GitHub repository. Fork dis repository.

2. Create Azure Static Web App
- Create one [Azure account](https://azure.microsoft.com/)
- Go to di [Azure portal](https://portal.azure.com) 
- Click “Create a resource” and search for “Static Web App”.
- Click “Create”.

3. Configure di Static Web App
- Basics: Subscription: Choose your Azure subscription.
- Resource Group: Create one new resource group or use one wey don dey already.
- Name: Give your static web app one name.
- Region: Choose di region wey dey closest to your users.

- #### Deployment Details:
- Source: Choose “GitHub”.
- GitHub Account: Give Azure permission to access your GitHub account.
- Organization: Choose your GitHub organization.
- Repository: Choose di repository wey get your static web app.
- Branch: Choose di branch wey you wan deploy from.

- #### Build Details:
- Build Presets: Choose di framework wey dem use build your app (for example, React, Angular, Vue, and others.).
- App Location: Show di folder wey get your app code (for example, / if e dey di root).
- API Location: If you get API, show where e dey (optional).
- Output Location: Show di folder wey dem generate di build output inside (for example, build or dist).

4. Review and Create
Check your settings and click “Create”. Azure go set up di resources wey you need and create GitHub Actions workflow inside your repository.

5. GitHub Actions Workflow
Azure go automatically create GitHub Actions workflow file inside your repository (.github/workflows/azure-static-web-apps-<name>.yml). Dis workflow go handle di build and deployment process.

6. Monitor di Deployment
Go to di “Actions” tab inside your GitHub repository.
You suppose see one workflow wey dey run. Dis workflow go build and deploy your static web app to Azure.
When di workflow finish, your app go dey live for di Azure URL wey dem give you.

### Example Workflow File

Na dis one be example of wetin di GitHub Actions workflow file fit look like:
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

### Extra Resources
- [Azure Static Web Apps Documentation](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions Documentation](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->