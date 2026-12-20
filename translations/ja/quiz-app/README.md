# 小テスト

これらの小テストは、MLカリキュラムの講義前・講義後に実施する小テストです。 https://aka.ms/ml-beginners

## プロジェクトのセットアップ

```
npm ci
```

Node.js 22.12以降を使用してください。このアプリは Vue 3、Vue Router 4、Vue I18n 11 を使用し、
Viteを使用しています。本番用の出力は引き続き `dist`.

### 開発用にコンパイルし、ホットリロードを実行

```
npm run serve
```

### 本番用にコンパイルして縮小

```
npm run build
```

### ファイルをLint

```
npm run lint
```

次を使用して `npm run lint -- --fix` 自動修正を適用します。

### 小テストデータとロケールのフォールバックを確認

```
npm test
```

GitHub ActionsワークフローではNode 26を使用します。

### 設定のカスタマイズ

詳細については、 [Viteの設定リファレンス](https://vite.dev/config/)を参照してください。デプロイする場合は
サブディレクトリ配下に配置するには、次を指定してビルドし、 `npm run build -- --base=/your-path/` 次を設定してください
ホストで次を配信するように `index.html` などのクライアント側ルートに対応するため、 `/quiz/1`.

クレジット：このクイズアプリのオリジナル版をご提供いただいた方に感謝します： https://github.com/arpan45/simple-quiz-vue

## Azureへのデプロイ

始めるための手順を順を追って説明します。

1. GitHubリポジトリをフォークする
静的WebアプリのコードがGitHubリポジトリにあることを確認します。このリポジトリをフォークしてください。

2. Azure Static Web Appを作成する
- 次を作成します [Azureアカウント](https://azure.microsoft.com/)
- 次に移動します [Azureポータル](https://portal.azure.com) 
- 「リソースの作成」をクリックし、「Static Web App」を検索します。
- 「作成」をクリックします。

3. Static Web Appを構成する
- 基本：サブスクリプション：Azureサブスクリプションを選択します。
- リソースグループ：新しいリソースグループを作成するか、既存のものを使用します。
- 名前：静的Webアプリの名前を入力します。
- リージョン：ユーザーに最も近いリージョンを選択します。

- #### デプロイの詳細：
- ソース：「GitHub」を選択します。
- GitHubアカウント：AzureがGitHubアカウントにアクセスできるように承認します。
- 組織：GitHub組織を選択します。
- リポジトリ：静的Webアプリを含むリポジトリを選択します。
- ブランチ：デプロイ元のブランチを選択します。

- #### ビルドの詳細：
- ビルドプリセット：アプリの構築に使用しているフレームワークを選択します (例：React、Angular、Vueなど。).
- アプリの場所：アプリのコードを含むフォルダーを指定します (例： / ルートにある場合).
- APIの場所：APIがある場合は、その場所を指定します (任意).
- 出力先：ビルド出力が生成されるフォルダーを指定します (例：buildまたはdist).

4. 確認して作成
設定を確認し、「作成」をクリックします。Azureが必要なリソースをセットアップし、リポジトリにGitHub Actionsワークフローを作成します。

5. GitHub Actionsワークフロー
AzureはリポジトリにGitHub Actionsワークフローファイルを自動的に作成します (.github/workflows/azure-static-web-apps-<name>.yml)。このワークフローがビルドとデプロイのプロセスを処理します。

6. デプロイを監視する
GitHubリポジトリの「Actions」タブに移動します。
ワークフローが実行中のはずです。このワークフローによって静的Webアプリがビルドされ、Azureにデプロイされます。
ワークフローが完了すると、指定されたAzure URLでアプリを利用できるようになります。

### ワークフローファイルの例

GitHub Actionsワークフローファイルの例を以下に示します。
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

### その他のリソース
- [Azure Static Web Appsのドキュメント](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actionsのドキュメント](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->