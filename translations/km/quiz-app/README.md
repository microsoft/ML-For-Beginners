# សំណួរប្រឡង

សំណួរប្រឡងទាំងនេះគឺជាសំណួរមុន និងក្រោយការបង្រៀនសម្រាប់កម្មវិធីសិក្សា ML នៅ https://aka.ms/ml-beginners

## ការរៀបចំគម្រោង

```
npm ci
```

ប្រើ Node.js 22.12 ឬថ្មីជាងនេះ។ កម្មវិធីនេះប្រើ Vue 3, Vue Router 4, Vue I18n 11,
និង Vite។ លទ្ធផលសម្រាប់ការប្រើប្រាស់ជាក់ស្តែងរបស់វាស្ថិតនៅក្នុង `dist`.

### ចងក្រង និងផ្ទុកឡើងវិញភ្លាមៗសម្រាប់ការអភិវឌ្ឍ

```
npm run serve
```

### ចងក្រង និងបង្រួមទំហំសម្រាប់ការប្រើប្រាស់ជាក់ស្តែង

```
npm run build
```

### ពិនិត្យកំហុសក្នុងឯកសារ

```
npm run lint
```

ប្រើ `npm run lint -- --fix` ដើម្បីអនុវត្តការកែតម្រូវដោយស្វ័យប្រវត្តិ។

### ពិនិត្យទិន្នន័យសំណួរប្រឡង និងការប្រើភាសាតំបន់ជំនួស

```
npm test
```

លំហូរការងារ GitHub Actions ប្រើ Node 26។

### ប្ដូរការកំណត់តាមបំណង

សូមមើល [ឯកសារយោងអំពីការកំណត់រចនាសម្ព័ន្ធ Vite](https://vite.dev/config/). សម្រាប់ការដាក់ឱ្យប្រើប្រាស់
នៅក្នុងថតរង សូមបង្កើតដោយប្រើ `npm run build -- --base=/your-path/` ហើយកំណត់រចនាសម្ព័ន្ធ
ម៉ាស៊ីនបម្រើរបស់អ្នកឱ្យបម្រើ `index.html` សម្រាប់ផ្លូវដែលដំណើរការនៅផ្នែកម៉ាស៊ីនភ្ញៀវ ដូចជា `/quiz/1`.

ឥណទាន៖ សូមអរគុណចំពោះកំណែដើមនៃកម្មវិធីសំណួរប្រឡងនេះ៖ https://github.com/arpan45/simple-quiz-vue

## ដាក់ឱ្យប្រើប្រាស់នៅលើ Azure

នេះជាការណែនាំជាជំហានៗ ដើម្បីជួយអ្នកចាប់ផ្តើម៖

1. Fork ឃ្លាំង GitHub
ត្រូវប្រាកដថាកូដកម្មវិធីបណ្ដាញឋិតិវន្តរបស់អ្នកស្ថិតនៅក្នុងឃ្លាំង GitHub របស់អ្នក។ Fork ឃ្លាំងនេះ។

2. បង្កើត Azure Static Web App
- បង្កើត [គណនី Azure](https://azure.microsoft.com/)
- ចូលទៅកាន់ [វិបផតថល Azure](https://portal.azure.com) 
- ចុច “Create a resource” ហើយស្វែងរក “Static Web App”។
- ចុច “Create”។

3. កំណត់រចនាសម្ព័ន្ធ Static Web App
- មូលដ្ឋាន៖ ការជាវ៖ ជ្រើសរើសការជាវ Azure របស់អ្នក។
- ក្រុមធនធាន៖ បង្កើតក្រុមធនធានថ្មី ឬប្រើក្រុមដែលមានស្រាប់។
- ឈ្មោះ៖ ផ្ដល់ឈ្មោះឱ្យកម្មវិធីបណ្ដាញឋិតិវន្តរបស់អ្នក។
- តំបន់៖ ជ្រើសរើសតំបន់ដែលនៅជិតអ្នកប្រើប្រាស់របស់អ្នកបំផុត។

- #### ព័ត៌មានលម្អិតអំពីការដាក់ឱ្យប្រើប្រាស់៖
- ប្រភព៖ ជ្រើសរើស “GitHub”។
- គណនី GitHub៖ ផ្ដល់សិទ្ធិឱ្យ Azure ចូលប្រើគណនី GitHub របស់អ្នក។
- អង្គការ៖ ជ្រើសរើសអង្គការ GitHub របស់អ្នក។
- ឃ្លាំង៖ ជ្រើសរើសឃ្លាំងដែលមានកម្មវិធីបណ្ដាញឋិតិវន្តរបស់អ្នក។
- សាខា៖ ជ្រើសរើសសាខាដែលអ្នកចង់ដាក់ឱ្យប្រើប្រាស់។

- #### ព័ត៌មានលម្អិតអំពីការបង្កើត៖
- ការកំណត់ជាមុនសម្រាប់ការបង្កើត៖ ជ្រើសរើសក្របខណ្ឌដែលកម្មវិធីរបស់អ្នកបានបង្កើតឡើងដោយប្រើ (ឧ. React, Angular, Vue ជាដើម។).
- ទីតាំងកម្មវិធី៖ បញ្ជាក់ថតដែលមានកូដកម្មវិធីរបស់អ្នក (ឧ. / ប្រសិនបើវាស្ថិតនៅថតឫស).
- ទីតាំង API៖ ប្រសិនបើអ្នកមាន API សូមបញ្ជាក់ទីតាំងរបស់វា (ស្រេចចិត្ត).
- ទីតាំងលទ្ធផល៖ បញ្ជាក់ថតដែលលទ្ធផលនៃការបង្កើតត្រូវបានបង្កើតឡើង (ឧ. build ឬ dist).

4. ពិនិត្យ និងបង្កើត
ពិនិត្យមើលការកំណត់របស់អ្នក ហើយចុច “Create”។ Azure នឹងរៀបចំធនធានចាំបាច់ និងបង្កើតលំហូរការងារ GitHub Actions នៅក្នុងឃ្លាំងរបស់អ្នក។

5. លំហូរការងារ GitHub Actions
Azure នឹងបង្កើតឯកសារលំហូរការងារ GitHub Actions ដោយស្វ័យប្រវត្តិនៅក្នុងឃ្លាំងរបស់អ្នក (.github/workflows/azure-static-web-apps-<name>.yml). លំហូរការងារនេះនឹងគ្រប់គ្រងដំណើរការបង្កើត និងដាក់ឱ្យប្រើប្រាស់។

6. តាមដានការដាក់ឱ្យប្រើប្រាស់
ចូលទៅកាន់ផ្ទាំង “Actions” នៅក្នុងឃ្លាំង GitHub របស់អ្នក។
អ្នកគួរតែឃើញលំហូរការងារមួយកំពុងដំណើរការ។ លំហូរការងារនេះនឹងបង្កើត និងដាក់ឱ្យប្រើប្រាស់កម្មវិធីបណ្ដាញឋិតិវន្តរបស់អ្នកនៅលើ Azure។
នៅពេលលំហូរការងារបញ្ចប់ កម្មវិធីរបស់អ្នកនឹងដំណើរការផ្ទាល់នៅ URL របស់ Azure ដែលបានផ្ដល់ឱ្យ។

### ឧទាហរណ៍ឯកសារលំហូរការងារ

នេះជាឧទាហរណ៍អំពីរូបរាងដែលឯកសារលំហូរការងារ GitHub Actions អាចមាន៖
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

### ធនធានបន្ថែម
- [ឯកសារ Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [ឯកសារ GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->