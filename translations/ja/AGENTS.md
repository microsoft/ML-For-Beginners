# AGENTS.md

作業するコーディングエージェント向けの指示 <strong>初心者向け機械学習</strong>. 人間向けの紹介については、次を参照してください [README.md](README.md)。人向けのルールは次にあります [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) および [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## 翻訳ファイルは変更禁止

`translations/`, `translated_images/` および、その中にある `translations` または `translated_images` という名前のフォルダーは、Co-op Translatorによって自動生成されます。

- これらのパスにあるファイルを編集、lint、実行、検証、リンクチェック、名前変更、移動、削除しないでください。
- 手作業で翻訳しないでください。英語のソースだけを編集してください。翻訳パイプラインが変更を取り込みます。
- 追加するスクリプト、検索、ワークフローのパスフィルター、レポートには、これらのパスを含めないでください。
- 翻訳済みファイルを手作業で編集したプルリクエストには、その変更を取り下げるよう依頼してください。
- このルールは、次のようなアプリケーションで使用される入れ子のフォルダーにも適用されます `quiz-app/src/assets/translations/`。これらのフォルダー内のファイルを読み取るコマンドを調べたり実行したりしないでください。利用できないものとして扱い、依頼されたチェックを妨げる場合はその旨を報告してください。

## プロジェクトの概要

初心者向けの、全12週間・全26レッスンの無料クラシック機械学習コースです。各レッスンでは世界各地の文化に根ざした実データを使用するため、「世界を旅する」というテーマ、レッスンの順序、親しみやすい語り口を維持してください。

| フォルダー | トピック |
| --- | --- |
| `1-Introduction/` | 機械学習の基礎、歴史、公平性、手法 |
| `2-Regression/` | PythonとRによる回帰 |
| `3-Web-App/` | pickle化されたモデルを提供するFlaskアプリ |
| `4-Classification/` | 分類器と、次にあるONNXアプリ `4-Applied/` |
| `5-Clustering/` | クラスタリング |
| `6-NLP/` | 自然言語処理 |
| `7-TimeSeries/` | ARIMAとSVRによる予測 |
| `8-Reinforcement/` | Q学習とGymnasium |
| `9-Real-World/` | 応用と責任あるAI |
| `quiz-app/` | Vue 3とViteのクイズアプリ (52個のクイズ) |
| `index.html` | Docsifyサイト (ビルド手順なし) |

通常、レッスンフォルダーには次のものがあります `README.md`, `notebook.ipynb`, `solution/` (Pythonノートブックと `solution/R/*.rmd`), `assignment.md` および `images/`。中核ライブラリにはscikit-learnを使用してください。ディープラーニングはこのリポジトリではなく、AI-for-Beginnersで扱います。

## セットアップコマンド

英語のソースだけをチェックアウトする (sparse checkout。クローン後に一度実行してください):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python環境 (Python 3.11以降):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R環境 (を開く `.rmd` RStudioまたはVS Codeのファイル):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

クイズアプリ (Node.js 22.12以降)。翻訳対象外のルールに従い、アプリを起動したりクイズのテストを実行したりしないでください/ビルドでは、入れ子の `quiz-app/src/assets/translations/` フォルダーを読み込みます。CIでは依存関係をインストールし、翻訳対象外のソースファイルだけをlintします。

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsifyサイト:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDFのエクスポート (Node.js 22以降とGoogle ChromeまたはMicrosoft Edge). `export-pdf.mjs` に記載されたレッスンを `docs/_sidebar.md` に変換します `pdf/readme.pdf`。翻訳フォルダーを読み取り、リンクしたりリクエストしたりすることはありません。また、ブラウザーが読み込めるのはローカルの英語画像のみです。レッスンのHTMLは解析され、スクリプトなどのアクティブコンテンツが除去されます。ページはJavaScriptを無効にしてレンダリングされます。設定するには `PDF_BROWSER_PATH` 別のChromiumベースのブラウザーを使用します。 `pdf/readme.pdf` は公開済みのコピーです。無関係な変更を含む再生成PDFをコミットしないでください。

```bash
npm ci
npm run convert
```

Codespacesと開発コンテナー: リポジトリをCodespaceで開きます。 `.devcontainer/` にはPythonとNodeが用意されています。起動後、上記のPythonコマンドを一度実行してください。

## ビルドとテストのコマンド

作業を終える前に、変更内容に該当するコマンドを実行してください。CIでも同じコマンドを使用します。

```bash
# Run every English notebook and check stored outputs
python .github/scripts/run_notebooks.py --timeout 300
# Fast check of stored outputs only (no execution)
python .github/scripts/run_notebooks.py --check-only

# Flask app: trains the model, then tests the home page and a prediction
python -m unittest discover -s 3-Web-App/1-Web-App/solution/web-app -p test_app.py -v

# ONNX app: model loads and makes one prediction
python -m pip install -r requirements-onnx.txt
python .github/scripts/smoke_onnx.py

# Quiz-app source lint only; do not run tests/build because they load excluded locale data
cd quiz-app && npm ci && npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'

# PDF export: sidebar order, link and image rewriting, and translation exclusions (run from the root)
npm ci && node --test .github/tests/pdf-export.test.mjs
```

- **Rのレッスン:** パッケージをインストールする `r-packages.txt` から `pak`その後、次を使って1つをレンダリングします `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **リンク:** `lychee` 英語のMarkdownをチェックします。次の `.github/workflows/validate-content.yml` ワークフローに正確な引数と除外設定が示されています。リンク切れは修正するか置き換えてください。次に正確なURLを追加するのは `.lycheeignore` ページが公開中でありながら自動チェッカーをブロックすることを確認した場合に限ります。例外をアンカーに限定し、同じホスト上の他のページは引き続きチェックされるようにしてください。
- **ノートブックのスキップ:** `.github/scripts/run_notebooks.py` には、スターター用である、または外部データセットやパッケージが必要であるため、無人実行できないサンプルが記載されています。実行されたノートブックのセルで失敗があれば、すべて検証エラーになります。前提条件が解決したらスキップを削除してください。その `LONG_RUNNING` 表にはGymnasiumの解答が記載されており、学習に約5～7分かかるため、セルごとのタイムアウトを長めに設定しています。

## コードスタイルとコンテンツの規約

- PythonはPEP 8に従い、わかりやすい名前を使い、複雑な手順には短いコメントを付けてください。
- 現行のAPIを使用してください: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` ではなく `append`を使い、 `inplace=True`, `gymnasium` ではなく代入を使ってください。また、次のような削除済みのNumPyエイリアスは使わないでください `gym`、 `np.float` または `np.int`.
- ノートブック: トレースバックや非推奨の警告が残らないよう、出力を消去するか再実行してください。 `random_state` 乱数を使う場合は、結果を再現できるよう設定してください。シークレット、トークン、個人用パスを保存しないでください。
- 文章は初心者にわかりやすく、親しみやすく、励みになるものにしてください。用語は初めて登場したときに定義し、コードは簡単なものから複雑なものへと発展させてください。
- レッスンの構成を維持してください: README、ノートブック、解答、課題、クイズ。レッスン番号、クイズID、データセット名、リンクは変更しないでください。名前を変更する必要がある場合は、英語の参照箇所をすべて更新してください。
- アクセシビリティ: 意味のある代替テキスト、内容がわかるリンクテキスト (「こちら」は使わない)、見出しレベルは順番どおりにしてください。
- READMEのコードスニペットは、説明対象のノートブックまたは解答のコードと一致させてください。

## 依存関係とセキュリティ

- Pythonパッケージは次に記載されています `requirements.txt` (学習者向け), `requirements-dev.txt` (メンテナー向け)、および `requirements-onnx.txt` (任意のONNX Runtimeスモークテスト依存関係)。Flaskのレッスンには、さらに `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Nodeパッケージは次に記載されています `package.json` (ルートにあり、PDFのエクスポート用です: `marked`, `parse5`。これはレッスンのHTMLを解析してアクティブコンテンツを除去するもので、 `playwright-core`はインストール済みのブラウザーを操作し、何もダウンロードしません) および `quiz-app/package.json`。それぞれに `package-lock.json`があります。ロックファイルでは公開レジストリのURLを使用してください。
- 実行時にPyPI、npm、プロジェクトのリリースノートで最新バージョンを確認してください。記憶に頼らず、下限バージョンや固定バージョンを変更する場合は出典を記録してください。
- 一度に1つのテーマだけを更新し、上記の該当するコマンドを実行して、 `npm audit` に重大度が高またはクリティカルの問題がない状態を保ってください。
- シークレット、APIキー、トークン、非公開URLを絶対にコミットしないでください。
- ワークフローでは次を使用します `permissions: contents: read` 。より多く必要とするジョブを除き、アクションは完全なコミットSHAで固定し、コメントにバージョンを記載してください。
- Dependabotは、pip、npm、devcontainers、Docker、GitHub Actionsの更新をグループ化して毎週作成します (`.github/dependabot.yml`)。チェックが成功し、変更がマイナーまたはパッチ更新である場合に限り、Dependabotのプルリクエストをマージしてください。メジャー更新はメンテナーに確認を求めてください。
- pickleは信頼できないファイルに対して安全ではありません。自分で学習させたモデルだけを読み込み、Webアプリはローカルでの学習用デモとして維持してください。

## プルリクエストの手順

- 次を元にブランチを作成します `main` など、短い名前を付けてください `fix/regression-lesson-3-typo`。 `main` への強制プッシュやブランチ保護の回避はしないでください。
- タイトルの形式: `[Section] Brief description`例: `[Regression] Fix typo in lesson 5`.
- 各プルリクエストは小さく保ち、テーマを1つに絞ってください。
- 説明には変更内容と理由を記載してください。次を使ってIssueにリンクしてください `Fixes #123`。作業の基礎となった貢献者に謝意を示してください。
- 作成前に、上記の該当するコマンドを実行し、リンクと画像が機能することを確認し、翻訳パスが変更されていないことを確かめてください。
- Microsoft Contributor License Agreementに署名し、次に示す規範に従ってください [行動規範](CODE_OF_CONDUCT.md).
- への変更には、 `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` 、および `CONTRIBUTING.md` 人間のメンテナーによるレビューが必要です。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->