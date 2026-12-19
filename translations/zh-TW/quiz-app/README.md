# 測驗

這些測驗是 ML 課程的課前與課後測驗，課程位於 https://aka.ms/ml-beginners

## 專案設定

```
npm ci
```

請使用 Node.js 22.12 或更新版本。此應用程式使用 Vue 3、Vue Router 4、Vue I18n 11，
以及 Vite。其正式環境建置輸出會保留在 `dist`.

### 編譯並為開發環境進行熱重載

```
npm run serve
```

### 編譯並縮小檔案以供正式環境使用

```
npm run build
```

### 檢查檔案的 Lint

```
npm run lint
```

使用 `npm run lint -- --fix` 套用自動修正。

### 檢查測驗資料與語系備援

```
npm test
```

GitHub Actions 工作流程使用 Node 26。

### 自訂設定

請參閱 [Vite 設定參考](https://vite.dev/config/)。若要部署
至子目錄，請使用 `npm run build -- --base=/your-path/` 進行建置，並設定
您的主機提供 `index.html` 供用戶端路由使用，例如 `/quiz/1`.

致謝：感謝此測驗應用程式的原始版本： https://github.com/arpan45/simple-quiz-vue

## 部署至 Azure

以下是協助您開始使用的逐步指南：

1. 複製 GitHub 存放庫
請確認靜態網頁應用程式程式碼位於您的 GitHub 存放庫中。請複製此存放庫。

2. 建立 Azure Static Web App
- 建立 [Azure 帳戶](https://azure.microsoft.com/)
- 前往 [Azure 入口網站](https://portal.azure.com) 
- 按一下「建立資源」，並搜尋「Static Web App」。
- 按一下「建立」。

3. 設定 Static Web App
- 基本資料：訂用帳戶：選取您的 Azure 訂用帳戶。
- 資源群組：建立新的資源群組，或使用現有群組。
- 名稱：為您的靜態網頁應用程式命名。
- 區域：選擇最接近使用者的區域。

- #### 部署詳細資料：
- 來源：選取「GitHub」。
- GitHub 帳戶：授權 Azure 存取您的 GitHub 帳戶。
- 組織：選取您的 GitHub 組織。
- 存放庫：選擇包含靜態網頁應用程式的存放庫。
- 分支：選取要用於部署的分支。

- #### 建置詳細資料：
- 建置預設值：選擇應用程式所使用的架構 (例如 React、Angular、Vue 等。).
- 應用程式位置：指定包含應用程式程式碼的資料夾 (例如 / 若位於根目錄).
- API 位置：如果有 API，請指定其位置 (選用).
- 輸出位置：指定產生建置輸出的資料夾 (例如 build 或 dist).

4. 檢閱並建立
檢閱您的設定，然後按一下「建立」。Azure 會設定必要資源，並在您的存放庫中建立 GitHub Actions 工作流程。

5. GitHub Actions 工作流程
Azure 會在您的存放庫中自動建立 GitHub Actions 工作流程檔案 (.github/workflows/azure-static-web-apps-<name>.yml)。此工作流程會處理建置與部署程序。

6. 監控部署
前往 GitHub 存放庫中的「Actions」索引標籤。
您應該會看到工作流程正在執行。此工作流程會建置靜態網頁應用程式，並將其部署至 Azure。
工作流程完成後，您的應用程式就會在提供的 Azure URL 上線。

### 工作流程檔案範例

以下是 GitHub Actions 工作流程檔案可能的範例：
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

### 其他資源
- [Azure Static Web Apps 文件](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions 文件](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->