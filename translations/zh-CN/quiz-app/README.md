# 测验

这些测验是 ML 课程的课前和课后测验，课程位于 https://aka.ms/ml-beginners

## 项目设置

```
npm ci
```

请使用 Node.js 22.12 或更高版本。此应用使用 Vue 3、Vue Router 4、Vue I18n 11，
以及 Vite。其生产构建输出仍位于 `dist`.

### 编译并热重载以供开发

```
npm run serve
```

### 编译并压缩以供生产环境使用

```
npm run build
```

### 检查文件

```
npm run lint
```

使用 `npm run lint -- --fix` 以自动应用修复。

### 检查测验数据和语言环境回退

```
npm test
```

GitHub Actions 工作流使用 Node 26。

### 自定义配置

请参阅 [Vite 配置参考](https://vite.dev/config/)。若要部署
到子目录下，请使用 `npm run build -- --base=/your-path/` 进行构建，并配置
你的主机为客户端路由提供服务，例如 `index.html` 。 `/quiz/1`.

鸣谢：感谢此测验应用的原始版本： https://github.com/arpan45/simple-quiz-vue

## 部署到 Azure

以下是帮助你入门的分步指南：

1. 复刻 GitHub 仓库
确保静态 Web 应用代码位于你的 GitHub 仓库中。请复刻此仓库。

2. 创建 Azure 静态 Web 应用
- 创建一个 [Azure 账户](https://azure.microsoft.com/)
- 前往 [Azure 门户](https://portal.azure.com) 
- 点击“创建资源”，并搜索“静态 Web 应用”。
- 点击“创建”。

3. 配置静态 Web 应用
- 基本信息：订阅：选择你的 Azure 订阅。
- 资源组：创建新的资源组或使用现有资源组。
- 名称：为静态 Web 应用指定一个名称。
- 区域：选择最靠近用户的区域。

- #### 部署详细信息：
- 源：选择“GitHub”。
- GitHub 账户：授权 Azure 访问你的 GitHub 账户。
- 组织：选择你的 GitHub 组织。
- 仓库：选择包含静态 Web 应用的仓库。
- 分支：选择要从中部署的分支。

- #### 生成详细信息：
- 生成预设：选择应用使用的框架 (例如 React、Angular、Vue 等。).
- 应用位置：指定包含应用代码的文件夹 (例如， / 如果它位于根目录).
- API 位置：如果你有 API，请指定其位置 (可选).
- 输出位置：指定生成构建输出的文件夹 (例如 build 或 dist).

4. 检查并创建
检查设置，然后点击“创建”。Azure 将设置所需资源，并在你的仓库中创建 GitHub Actions 工作流。

5. GitHub Actions 工作流
Azure 将自动在你的仓库中创建 GitHub Actions 工作流文件 (.github/workflows/azure-static-web-apps-<name>.yml)。此工作流将处理构建和部署过程。

6. 监控部署
前往 GitHub 仓库中的“Actions”选项卡。
你应该会看到一个正在运行的工作流。此工作流将构建静态 Web 应用并将其部署到 Azure。
工作流完成后，你的应用即可通过提供的 Azure URL 访问。

### 工作流文件示例

以下是 GitHub Actions 工作流文件可能的示例：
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

### 其他资源
- [Azure 静态 Web 应用文档](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions 文档](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->