# 퀴즈

이 퀴즈는 ML 커리큘럼의 강의 전·후 퀴즈입니다: https://aka.ms/ml-beginners

## 프로젝트 설정

```
npm ci
```

Node.js 22.12 이상을 사용하세요. 앱은 Vue 3, Vue Router 4, Vue I18n 11을 사용하며,
Vite도 사용합니다. 프로덕션 빌드 결과물은 다음 위치에 생성됩니다 `dist`.

### 개발용 컴파일 및 핫 리로드

```
npm run serve
```

### 프로덕션용 컴파일 및 최소화

```
npm run build
```

### 파일 린트

```
npm run lint
```

다음을 사용하여 `npm run lint -- --fix` 자동 수정을 적용하세요.

### 퀴즈 데이터 및 로캘 대체 동작 검사

```
npm test
```

GitHub Actions 워크플로는 Node 26을 사용합니다.

### 구성 사용자 지정

다음을 참조하세요: [Vite 구성 참조](https://vite.dev/config/). 하위 디렉터리에 배포하려면
다음 옵션을 사용해 빌드하고 `npm run build -- --base=/your-path/` 다음을 구성하세요
호스트에서 다음을 제공하도록 `index.html` 와 같은 클라이언트 측 경로를 위해 `/quiz/1`.

크레딧: 이 퀴즈 앱의 원본 버전에 감사드립니다: https://github.com/arpan45/simple-quiz-vue

## Azure에 배포하기

시작하는 데 도움이 될 단계별 안내입니다:

1. GitHub 저장소를 포크합니다
정적 웹 앱 코드가 GitHub 저장소에 있는지 확인하세요. 이 저장소를 포크하세요.

2. Azure Static Web App 만들기
- 다음을 만드세요 [Azure 계정](https://azure.microsoft.com/)
- 다음으로 이동하세요 [Azure 포털](https://portal.azure.com) 
- “리소스 만들기”를 클릭하고 “Static Web App”을 검색합니다.
- “만들기”를 클릭합니다.

3. Static Web App 구성
- 기본 사항: 구독: Azure 구독을 선택합니다.
- 리소스 그룹: 새 리소스 그룹을 만들거나 기존 그룹을 사용합니다.
- 이름: 정적 웹 앱의 이름을 입력합니다.
- 지역: 사용자와 가장 가까운 지역을 선택합니다.

- #### 배포 세부 정보:
- 소스: “GitHub”를 선택합니다.
- GitHub 계정: Azure가 GitHub 계정에 액세스하도록 권한을 부여합니다.
- 조직: GitHub 조직을 선택합니다.
- 저장소: 정적 웹 앱이 포함된 저장소를 선택합니다.
- 브랜치: 배포할 브랜치를 선택합니다.

- #### 빌드 세부 정보:
- 빌드 사전 설정: 앱을 빌드하는 데 사용한 프레임워크를 선택합니다 (예: React, Angular, Vue 등).
- 앱 위치: 앱 코드가 포함된 폴더를 지정합니다 (예: / 루트에 있는 경우).
- API 위치: API가 있는 경우 해당 위치를 지정합니다 (선택 사항).
- 출력 위치: 빌드 결과물이 생성되는 폴더를 지정합니다 (예: build 또는 dist).

4. 검토 및 만들기
설정을 검토하고 “만들기”를 클릭합니다. Azure가 필요한 리소스를 설정하고 저장소에 GitHub Actions 워크플로를 만듭니다.

5. GitHub Actions 워크플로
Azure가 저장소에 GitHub Actions 워크플로 파일을 자동으로 만듭니다 (.github/workflows/azure-static-web-apps-<name>.yml). 이 워크플로가 빌드 및 배포 프로세스를 처리합니다.

6. 배포 모니터링
GitHub 저장소의 “Actions” 탭으로 이동합니다.
실행 중인 워크플로가 표시됩니다. 이 워크플로가 정적 웹 앱을 빌드하여 Azure에 배포합니다.
워크플로가 완료되면 제공된 Azure URL에서 앱을 사용할 수 있습니다.

### 워크플로 파일 예시

GitHub Actions 워크플로 파일은 다음과 같은 형태일 수 있습니다:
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

### 추가 리소스
- [Azure Static Web Apps 설명서](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions 설명서](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->