# AGENTS.md

다음에서 작업하는 코딩 에이전트를 위한 지침: **Machine Learning for Beginners**. 사람을 위한 소개는 [README.md](README.md)에서 확인하세요. 사람을 위한 규칙은 [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) 및 [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## 번역 파일은 수정하지 마세요

`translations/`, `translated_images/` 및 이름이 다음과 같은 모든 중첩 폴더의 파일도 수정하지 마세요: `translations` 또는 `translated_images` 는 Co-op Translator가 자동으로 생성합니다.

- 이 경로의 파일을 편집, 린트, 실행, 검증, 링크 검사, 이름 변경, 이동 또는 삭제하지 마세요.
- 콘텐츠를 직접 번역하지 마세요. 영어 원본만 편집하면 번역 파이프라인이 이를 반영합니다.
- 추가하는 모든 스크립트, 검색, 워크플로 경로 필터 및 보고서에서 이 경로를 제외하세요.
- 번역 파일을 직접 수정한 풀 리퀘스트가 있으면 해당 파일을 제외하도록 요청해야 합니다.
- 이 규칙은 애플리케이션에서 사용하는 중첩 폴더에도 적용됩니다. 예를 들면 `quiz-app/src/assets/translations/`. 이 폴더의 파일을 읽는 명령은 검사하거나 실행하지 마세요. 사용할 수 없는 것으로 간주하고, 이 때문에 요청된 검사를 수행할 수 없으면 알려주세요.

## 프로젝트 개요

초보자를 위한 무료 12주 과정으로, 26개의 고전적 머신 러닝 강의로 구성되어 있습니다. 각 강의는 전 세계 여러 문화권의 실제 데이터를 사용하므로, “세계를 여행하는” 주제와 강의 순서, 친근한 어조를 유지하세요.

| 폴더 | 주제 |
| --- | --- |
| `1-Introduction/` | 머신 러닝 기초, 역사, 공정성, 기법 |
| `2-Regression/` | Python 및 R을 이용한 회귀 |
| `3-Web-App/` | 피클로 직렬화된 모델을 제공하는 Flask 앱 |
| `4-Classification/` | 분류기 및 의 ONNX 앱 `4-Applied/` |
| `5-Clustering/` | 군집화 |
| `6-NLP/` | 자연어 처리 |
| `7-TimeSeries/` | ARIMA 및 SVR을 이용한 예측 |
| `8-Reinforcement/` | Q-learning 및 Gymnasium |
| `9-Real-World/` | 응용 및 책임 있는 AI |
| `quiz-app/` | Vue 3 및 Vite 퀴즈 앱 (퀴즈 52개) |
| `index.html` | Docsify 사이트 (빌드 단계 없음) |

강의 폴더에는 일반적으로 다음이 포함됩니다: `README.md`, `notebook.ipynb`, `solution/` (Python 노트북 및 `solution/R/*.rmd`), `assignment.md` 및 `images/`. 핵심 라이브러리는 scikit-learn으로 유지하세요. 딥러닝은 여기 아닌 AI-for-Beginners에서 다룹니다.

## 설정 명령

영어 원본만 체크아웃하기 (sparse checkout은 복제 후 한 번 실행):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python 환경 (Python 3.11 이상):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R 환경 (다음 `.rmd` 파일을 RStudio 또는 VS Code에서 여세요):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

퀴즈 앱 (Node.js 22.12 이상). 번역 제외 경로 규칙에 따라 앱을 시작하거나 퀴즈 테스트를 실행하지 마세요/빌드는 중첩된 `quiz-app/src/assets/translations/` 폴더를 불러옵니다. CI는 종속 항목을 설치하고 번역 파일이 아닌 원본 파일만 린트합니다.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify 사이트:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF 내보내기 (Node.js 22 이상 및 Google Chrome 또는 Microsoft Edge). `export-pdf.mjs` 다음에 나열된 강의를 `docs/_sidebar.md` 로 변환합니다 `pdf/readme.pdf`. 번역 폴더를 읽거나 링크하거나 요청하지 않으며, 브라우저는 로컬 영어 이미지에만 접근할 수 있습니다. 강의 HTML은 스크립트 및 기타 활성 콘텐츠를 제거하도록 파싱 및 정리되며, 페이지는 JavaScript를 비활성화한 상태로 렌더링됩니다. 다른 Chromium 기반 브라우저를 사용하려면 `PDF_BROWSER_PATH` 을 설정하세요. `pdf/readme.pdf` 은 게시된 사본이므로, 관련 없는 변경 사항이 포함된 재생성 PDF를 커밋하지 마세요.

```bash
npm ci
npm run convert
```

Codespaces 및 개발 컨테이너: Codespace에서 저장소를 여세요. `.devcontainer/` 는 Python과 Node를 제공합니다. 시작되면 위의 Python 명령을 한 번 실행하세요.

## 빌드 및 테스트 명령

마치기 전에 변경 사항에 맞는 검사를 실행하세요. CI에서도 같은 명령을 사용합니다.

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

- **R 강의:** 다음에서 패키지를 설치하고 `r-packages.txt` 를 사용해 `pak`그런 다음 다음 명령으로 하나를 렌더링하세요: `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **링크:** `lychee` 는 영어 Markdown을 검사합니다. 다음 위치의 워크플로에서 정확한 인수와 제외 항목을 확인할 수 있습니다: `.github/workflows/validate-content.yml` 끊어진 링크는 수정하거나 교체하세요. 페이지가 정상 작동하지만 자동 검사기를 차단하는 경우에만 정확한 URL을 다음에 추가하세요: `.lycheeignore` 같은 호스트의 다른 페이지도 계속 검사되도록 예외 항목에 앵커를 지정하세요.
- **노트북 실행 제외 항목:** `.github/scripts/run_notebooks.py` 스타터이거나 외부 데이터 세트 또는 패키지가 필요해 무인 실행할 수 없는 샘플을 나열합니다. 실행된 모든 노트북 블록의 실패는 검증 실패로 이어집니다. 선행 조건이 충족되면 제외 항목을 제거하세요. 해당 `LONG_RUNNING` 표에는 약 5~7분 동안 학습하는 Gymnasium 해법의 셀별 시간 제한이 더 길게 설정되어 있습니다.

## 코드 스타일 및 콘텐츠 규칙

- Python은 PEP 8을 따르고, 알아보기 쉬운 이름을 사용하며, 까다로운 단계에는 짧은 주석을 작성하세요.
- 최신 API를 사용하세요: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` 대신 `append`을 사용하고, `inplace=True`, `gymnasium` 대신 할당문을 사용하며 `gym`처럼 제거된 NumPy 별칭은 사용하지 마세요 `np.float` 또는 `np.int`.
- 노트북: 추적 결과나 지원 중단 경고가 남지 않도록 출력을 지우거나 다시 실행하세요. 난수를 사용하는 코드에는 `random_state` 을 설정해 결과를 재현할 수 있도록 하세요. 비밀 정보, 토큰 또는 개인 경로를 저장하지 마세요.
- 글쓰기: 초보자에게 친절하고, 따뜻하며, 격려하는 어조를 사용하세요. 각 용어는 처음 나올 때 정의하고, 코드는 간단한 것부터 복잡한 것으로 발전시켜 설명하세요.
- 강의 구조를 유지하세요: README, 노트북, 해법, 과제 및 퀴즈. 강의 번호, 퀴즈 ID, 데이터 세트 이름 및 링크는 그대로 유지하세요. 이름을 변경해야 한다면 모든 영어 참조도 업데이트하세요.
- 접근성: 의미 있는 대체 텍스트, 설명이 포함된 링크 텍스트 (절대 “여기”라고만 쓰지 말고)제목 수준을 순서대로 사용하세요.
- README의 코드 조각은 해당 코드가 설명하는 노트북 또는 해법의 코드와 동일하게 유지하세요.

## 종속 항목 및 보안

- Python 패키지는 다음에 있습니다: `requirements.txt` (학습자용), `requirements-dev.txt` (유지 관리자용), 그리고 `requirements-onnx.txt` (선택적 ONNX Runtime 스모크 테스트 종속 항목). Flask 강의에는 다음도 있습니다: `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node 패키지는 다음에 있습니다: `package.json` (PDF 내보내기용 루트 디렉터리: `marked`, `parse5`, 강의 HTML을 파싱하여 활성 콘텐츠를 제거하고 `playwright-core`, 설치된 브라우저를 구동하며 아무것도 다운로드하지 않습니다) 및 `quiz-app/package.json`, 각각 다음을 사용합니다: `package-lock.json`잠금 파일에는 공개 레지스트리 URL을 사용해야 합니다.
- 실행 시점에 PyPI, npm 및 프로젝트 릴리스 노트에서 최신 버전을 확인하세요. 기억에 의존해 버전을 정하지 말고, 최소 버전이나 고정 버전을 변경할 때는 출처를 기록하세요.
- 한 번에 한 가지 주제의 종속 항목만 업데이트하고, 위에서 해당하는 명령을 실행하며, `npm audit` 에 심각도 높음 및 치명적 수준의 발견 항목이 없도록 유지하세요.
- 비밀 정보, API 키, 토큰 또는 비공개 URL은 절대 커밋하지 마세요.
- 워크플로는 다음을 사용합니다: `permissions: contents: read` 작업에 더 높은 버전이 필요하지 않은 경우. 액션은 전체 커밋 SHA로 고정하고 주석에 버전을 표시하세요.
- Dependabot은 pip, npm, devcontainers, Docker 및 GitHub Actions의 업데이트를 매주 그룹으로 묶어 엽니다 (`.github/dependabot.yml`). 검사를 통과하고 변경 사항이 마이너 또는 패치 업데이트인 경우에만 Dependabot 풀 리퀘스트를 병합하세요. 메이저 업데이트는 유지 관리자에게 알리세요.
- 피클은 신뢰할 수 없는 파일에 안전하지 않습니다. 직접 학습시킨 모델만 불러오고, 웹 앱은 로컬 학습용 데모로 유지하세요.

## 풀 리퀘스트 안내

- 다음에서 브랜치를 만들고 `main` 처럼 짧은 이름을 사용하세요 `fix/regression-lesson-3-typo`. 절대로 `main` 에 강제 푸시하거나 브랜치 보호를 우회하지 마세요.
- 제목 형식: `[Section] Brief description`, 예: `[Regression] Fix typo in lesson 5`.
- 각 풀 리퀘스트는 작게 유지하고 한 가지 주제에 집중하세요.
- 설명에 변경 사항과 이유를 적으세요. 다음을 사용해 이슈를 연결하세요: `Fixes #123`. 작업을 기반으로 삼은 기여자에게 공을 돌리세요.
- 풀 리퀘스트를 열기 전에 위의 관련 명령을 실행하고, 링크와 이미지가 작동하는지 확인하며, 번역 경로가 변경되지 않았는지 확인하세요.
- Microsoft Contributor License Agreement에 서명하고 다음을 준수하세요: [행동 강령](CODE_OF_CONDUCT.md).
- 에 대한 변경 사항과 `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` 에 대한 변경 사항은 `CONTRIBUTING.md` 사람인 유지 관리자의 검토가 필요합니다.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->