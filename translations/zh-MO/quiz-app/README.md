# 測驗

這些測驗是 ML 課程的課前及課後測驗，課程位於 https://aka.ms/ml-beginners

## 專案設定

```
npm ci
```

請使用 Node.js 22.12 或更新版本。此應用程式使用 Vue 3、Vue Router 4、Vue I18n 11，
以及 Vite。其正式環境輸出仍位於 `dist`.

### 編譯並熱重載以供開發

```
npm run serve
```

### 編譯並壓縮以供正式環境使用

```
npm run build
```

### 檢查檔案

```
npm run lint
```

使用 `npm run lint -- --fix` 以套用自動修正。

### 檢查測驗資料及語言環境後備設定

```
npm test
```

GitHub Actions 工作流程使用 Node 26。

### 自訂設定

請參閱 [Vite 設定參考](https://vite.dev/config/)。如要部署
至子目錄，請使用以下設定進行建置： `npm run build -- --base=/your-path/` 並設定
您的主機以提供 `index.html` 供用戶端路由使用，例如 `/quiz/1`.

鳴謝：感謝此測驗應用程式的原始版本： https://github.com/arpan45/simple-quiz-vue

## 部署至 Azure

以下是助您開始使用的逐步指南：

1. 複製 GitHub 儲存庫
確保您的靜態 Web 應用程式程式碼位於 GitHub 儲存庫中。請複製此儲存庫。

2. 建立 Azure Static Web App
- 建立 [Azure 帳戶](https://azure.microsoft.com/)
- 前往 [Azure 入口網站](https://portal.azure.com) 
- 按一下「建立資源」，並搜尋「Static Web App」。
- 按一下「建立」。

3. 設定 Static Web App
- 基本資料：訂用帳戶：選擇您的 Azure 訂用帳戶。
- 資源群組：建立新的資源群組，或使用現有的資源群組。
- 名稱：為您的靜態 Web 應用程式提供名稱。
- 區域：選擇最接近用戶的區域。

- #### 部署詳細資料：
- 來源：選擇「GitHub」。
- GitHub 帳戶：授權 Azure 存取您的 GitHub 帳戶。
- 組織：選擇您的 GitHub 組織。
- 儲存庫：選擇包含您靜態 Web 應用程式的儲存庫。
- 分支：選擇要用於部署的分支。

- #### 建置詳細資料：
- 建置預設：選擇建置應用程式所使用的架構 (例如 React、Angular、Vue 等。).
- 應用程式位置：指定包含應用程式程式碼的資料夾 (例如， / 如果位於根目錄).
- API 位置：如果您有 API，請指定其位置 (可選).
- 輸出位置：指定產生建置輸出的資料夾 (例如 build 或 dist).

4. 檢閱並建立
檢閱設定，然後按一下「建立」。Azure 會設定所需的資源，並在您的儲存庫中建立 GitHub Actions 工作流程。

5. GitHub Actions 工作流程
Azure 會在您的儲存庫中自動建立 GitHub Actions 工作流程檔案 (.github/workflows/azure-static-web-apps-<name>.yml)。此工作流程會處理建置及部署程序。

6. 監察部署
前往 GitHub 儲存庫中的「Actions」索引標籤。
您應該會看到一個正在執行的工作流程。此工作流程會建置您的靜態 Web 應用程式，並將其部署至 Azure。
工作流程完成後，您的應用程式便會在提供的 Azure URL 上線。

### 工作流程範例檔案

以下是 GitHub Actions 工作流程檔案的範例：
名稱：Azure Static Web Apps CI/CD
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

### 其他資源
- [Azure Static Web Apps 文件](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions 文件](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->