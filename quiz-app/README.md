# Quizzes

These quizzes are the pre- and post-lecture quizzes for the ML curriculum at https://aka.ms/ml-beginners

## Project setup

```
npm ci
```

Use Node.js 22.13 or newer in the 22.x series, or Node.js 24 or newer.
Node.js 23 is not supported by the lint tooling. These versions follow
[ESLint 10's runtime requirements](https://github.com/eslint/eslint/blob/v10.16.0/package.json).
The app uses Vue 3, Vue Router 4, Vue I18n 11, and Vite. Its production output
remains in `dist`.

### Compiles and hot-reloads for development

```
npm run serve
```

### Compiles and minifies for production

```
npm run build
```

### Lints files

```
npm run lint
```

Use `npm run lint -- --fix` to apply automatic fixes.

### Checks quiz data and locale fallback

```
npm test
```

The GitHub Actions workflow uses Node 26.

### How a quiz works

- The progress line shows which question the learner is on (`Question 1 of 3`).
- Picking an option locks that question: the correct option is marked, a wrong pick is
  flagged, and the correct answer is shown right away.
- After the last question a results view shows the score and lists the missed questions
  with the learner's answer and the correct one.
- From the results view the learner can retry only the missed questions or restart the
  whole quiz. The new quiz UI strings live next to `title`, `complete` and `error` in
  `src/assets/translations/en.json`; other locales fall back to English for them until
  they are translated.

### Customize configuration

See the [Vite configuration reference](https://vite.dev/config/). For a deployment
under a subdirectory, build with `npm run build -- --base=/your-path/` and configure
your host to serve `index.html` for client-side routes such as `/quiz/1`.

Credits: Thanks to the original version of this quiz app: https://github.com/arpan45/simple-quiz-vue

## Deploying to Azure

Here’s a step-by-step guide to help you get started:

1. Fork the a GitHub Repository
Ensure your static web app code is in your GitHub repository. Fork this repository.

2. Create an Azure Static Web App
- Create an [Azure account](https://azure.microsoft.com/)
- Go to the [Azure portal](https://portal.azure.com) 
- Click on “Create a resource” and search for “Static Web App”.
- Click “Create”.

3. Configure the Static Web App
- Basics: Subscription: Select your Azure subscription.
- Resource Group: Create a new resource group or use an existing one.
- Name: Provide a name for your static web app.
- Region: Choose the region closest to your users.

- #### Deployment Details:
- Source: Select “GitHub”.
- GitHub Account: Authorize Azure to access your GitHub account.
- Organization: Select your GitHub organization.
- Repository: Choose the repository containing your static web app.
- Branch: Select the branch you want to deploy from.

- #### Build Details:
- Build Presets: Choose the framework your app is built with (e.g., React, Angular, Vue, etc.).
- App Location: Specify the folder containing your app code (e.g., / if it’s in the root).
- API Location: If you have an API, specify its location (optional).
- Output Location: Specify the folder where the build output is generated (e.g., build or dist).

4. Review and Create
Review your settings and click “Create”. Azure will set up the necessary resources and create a GitHub Actions workflow in your repository.

5. GitHub Actions Workflow
Azure will automatically create a GitHub Actions workflow file in your repository (.github/workflows/azure-static-web-apps-<name>.yml). This workflow will handle the build and deployment process.

6. Monitor the Deployment
Go to the “Actions” tab in your GitHub repository.
You should see a workflow running. This workflow will build and deploy your static web app to Azure.
Once the workflow completes, your app will be live on the provided Azure URL.

### Example Workflow File

Here’s an example of what the GitHub Actions workflow file might look like:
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

### Additional Resources
- [Azure Static Web Apps Documentation](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions Documentation](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)
