# AGENTS.md

面向在 **Machine Learning for Beginners**. 如需了解面向读者的介绍，请阅读 [README.md](README.md)。面向贡献者的规则见 [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) 和 [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## 请勿修改翻译文件

`translations/`, `translated_images/` 以及任何名为 `translations` 或 `translated_images` 的嵌套文件夹；这些内容由 Co-op Translator 自动生成。

- 切勿编辑、检查代码风格、执行、验证、检查链接、重命名、移动或删除这些路径中的文件。
- 切勿手动翻译内容。只编辑英文源文件；翻译流水线会处理后续工作。
- 在添加的任何脚本、搜索、工作流路径筛选器和报告中，都要排除这些路径。
- 对于手动修改了翻译文件的拉取请求，应要求提交者撤销这些修改。
- 此规则也适用于应用程序使用的嵌套文件夹，包括 `quiz-app/src/assets/translations/`。请勿检查或运行会读取这些文件夹中文件的命令；应将其视为不可用，并在因此无法完成所请求的检查时说明情况。

## 项目概览

这是一门面向初学者的免费经典机器学习课程，为期 12 周，共 26 节课。每节课都使用来自世界各地不同文化的真实数据，因此请保留“环游世界”的主题、课程顺序和友好的语气。

| 文件夹 | 主题 |
| --- | --- |
| `1-Introduction/` | 机器学习基础、历史、公平性、技术 |
| `2-Regression/` | 使用 Python 和 R 进行回归 |
| `3-Web-App/` | 用于提供已 pickle 序列化模型的 Flask 应用 |
| `4-Classification/` | 分类器，以及位于 `4-Applied/` |
| `5-Clustering/` | 聚类 |
| `6-NLP/` | 自然语言处理 |
| `7-TimeSeries/` | 使用 ARIMA 和 SVR 进行预测 |
| `8-Reinforcement/` | Q-learning 和 Gymnasium |
| `9-Real-World/` | 应用与负责任的 AI |
| `quiz-app/` | Vue 3 和 Vite 测验应用 (52 个测验) |
| `index.html` | Docsify 网站 (无需构建步骤) |

课程文件夹通常包含 `README.md`, `notebook.ipynb`, `solution/` (Python 笔记本和 `solution/R/*.rmd`), `assignment.md` 以及 `images/`。请将 scikit-learn 作为核心库。深度学习内容属于 AI-for-Beginners，不属于本项目。

## 设置命令

仅检出英文源文件 (稀疏检出；克隆后运行一次):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python 环境 (Python 3.11 或更高版本):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R 环境 (在 RStudio 或 VS Code 中打开 `.rmd` 文件):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

测验应用 (Node.js 22.12 或更高版本)。根据翻译排除规则，不要启动应用或运行测验/构建：它们会加载嵌套的 `quiz-app/src/assets/translations/` 文件夹。CI 会安装依赖，并且只检查非翻译源文件的代码风格。

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify 网站：

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF 导出 (Node.js 22 或更高版本，以及 Google Chrome 或 Microsoft Edge). `export-pdf.mjs` 将 `docs/_sidebar.md` 中列出的课程转换为 `pdf/readme.pdf`。它不会读取、链接到或请求翻译文件夹，浏览器也只会加载本地英文图片。系统会解析课程 HTML 并清除脚本和其他活动内容，页面则在禁用 JavaScript 的情况下呈现。设置 `PDF_BROWSER_PATH` 即可使用其他基于 Chromium 的浏览器。 `pdf/readme.pdf` 是已发布的副本，因此不要提交包含无关更改的重新生成 PDF。

```bash
npm ci
npm run convert
```

Codespaces 和开发容器：在 Codespace 中打开仓库。 `.devcontainer/` 提供 Python 和 Node。启动后运行上面的 Python 命令。

## 构建和测试命令

完成前，根据你的更改运行相应命令。CI 使用相同的命令。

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

- **R 课程:** 从 `r-packages.txt` 安装软件包，然后使用 `pak`渲染一个文件 `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **链接:** `lychee` 会检查英文 Markdown。 `.github/workflows/validate-content.yml` 中的工作流列出了确切的参数和排除项。修复或替换失效链接。只有在确认页面有效但会阻止自动检查器访问后，才将准确的 URL 添加到 `.lycheeignore` 。为每个例外添加锚点，以便继续检查同一主机上的其他页面。
- **跳过的笔记本:** `.github/scripts/run_notebooks.py` 列出了无法无人值守运行的示例，因为它们是起始模板，或需要外部数据集或软件包。任何已执行笔记本代码块中的失败都会导致验证失败；解决前置条件后，请移除相应的跳过项。其 `LONG_RUNNING` 表格列出了 Gymnasium 的解决方案；该方案训练约需 5 到 7 分钟，因此每个单元格需要更长的超时时间。

## 代码风格和内容约定

- Python 代码遵循 PEP 8，使用清晰的名称，并为复杂步骤添加简短注释。
- 使用当前 API：使用 `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` 代替 `append`，使用赋值而不是 `inplace=True`, `gymnasium` 代替 `gym`，并且不要使用已移除的 NumPy 别名，例如 `np.float` 或 `np.int`.
- 笔记本：清除输出或重新运行笔记本，确保没有回溯信息或弃用警告。对于任何随机操作，都设置 `random_state` 以便结果可重复。切勿存储机密、令牌或个人路径。
- 写作风格：适合初学者、亲切且鼓励人心。每个术语首次出现时都要给出定义，并让代码从简单逐步变复杂。
- 保持课程结构：README、笔记本、解决方案、作业和测验。保持课程编号、测验 ID、数据集名称和链接稳定。如果必须重命名某项内容，请更新所有英文引用。
- 无障碍性：提供有意义的替代文本和描述性链接文本， (切勿使用“这里”)，并按顺序使用标题级别。
- 确保 README 中的代码片段与其所描述的笔记本或解决方案代码完全一致。

## 依赖项和安全性

- Python 软件包位于 `requirements.txt` (学习者), `requirements-dev.txt` (维护者)，以及 `requirements-onnx.txt` (可选的 ONNX Runtime 冒烟测试依赖项)。Flask 课程还包含 `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node 软件包位于 `package.json` (根目录中，用于导出 PDF： `marked`, `parse5`，它会解析课程 HTML，以便移除活动内容；以及 `playwright-core`，它会驱动已安装的浏览器，且不会下载任何内容) 和 `quiz-app/package.json`，每个依赖项都必须有一个 `package-lock.json`。锁文件必须使用公共注册表 URL。
- 运行时，请在 PyPI、npm 和项目的发布说明中查询当前版本。不要依赖记忆中的版本；更改最低版本要求或固定版本时，请记录来源。
- 每次只升级一类依赖，运行上面相应的命令，并确保 `npm audit` 不含高危和严重问题。
- 切勿提交机密、API 密钥、令牌或私有 URL。
- 工作流使用 `permissions: contents: read` ，除非作业需要更高版本；并将操作固定到完整的提交 SHA，在注释中注明版本。
- Dependabot 每周会为 pip、npm、devcontainers、Docker 和 GitHub Actions 创建分组更新 (`.github/dependabot.yml`)。只有在检查通过且更改属于次要或补丁更新时，才合并 Dependabot 拉取请求。主要版本更新应标记给维护者处理。
- Pickle 不适用于不受信任的文件。只加载你自己训练的模型，并将 Web 应用作为本地学习演示使用。

## 拉取请求说明

- 从 `main` 创建分支，并使用简短名称，例如 `fix/regression-lesson-3-typo`。切勿对 `main` 强制推送，也不要绕过分支保护。
- 标题格式： `[Section] Brief description`，例如 `[Regression] Fix typo in lesson 5`.
- 每个拉取请求都应保持精简，并只涉及一类主题。
- 在描述中说明更改内容及原因。使用 `Fixes #123`关联问题。感谢你所基于的贡献者的工作。
- 提交前：运行上面相关的命令，检查链接和图片是否正常，并确认没有更改任何翻译路径。
- 签署 Microsoft Contributor License Agreement，并遵守 [行为准则](CODE_OF_CONDUCT.md).
- 对 `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` 和 `CONTRIBUTING.md` 的更改需要由人工维护者审核。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->