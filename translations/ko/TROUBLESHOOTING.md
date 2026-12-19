# 문제 해결 가이드

이 가이드는 초보자를 위한 머신러닝 교육과정을 진행할 때 흔히 발생하는 문제를 해결하는 데 도움을 줍니다. 여기서 해결 방법을 찾을 수 없다면 [Discord 토론](https://aka.ms/foundry/discord) 또는 [문제 등록](https://github.com/microsoft/ML-For-Beginners/issues).

## 목차

- [설치 문제](#installation-issues)
- [Jupyter 노트북 문제](#jupyter-notebook-issues)
- [Python 패키지 문제](#python-package-issues)
- [R 환경 문제](#r-environment-issues)
- [퀴즈 애플리케이션 문제](#quiz-application-issues)
- [데이터 및 파일 경로 문제](#data-and-file-path-issues)
- [일반적인 오류 메시지](#common-error-messages)
- [성능 문제](#performance-issues)
- [환경 및 구성](#environment-and-configuration)

---

## 설치 문제

### Python 설치

<strong>문제</strong>: `python: command not found`

**해결 방법**:
1. 다음에서 Python 3.11 이상을 설치하세요: [python.org](https://www.python.org/downloads/)
2. 설치 확인: `python --version` 또는 `python3 --version`
3. macOS와/Linux에서는 `python3` 대신 사용해야 할 수도 있습니다 `python`

<strong>문제</strong>: 여러 Python 버전으로 인한 충돌

**해결 방법**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter 설치

<strong>문제</strong>: `jupyter: command not found`

**해결 방법**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

<strong>문제</strong>: Jupyter가 브라우저에서 실행되지 않음

**해결 방법**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R 설치

<strong>문제</strong>: R 패키지가 설치되지 않음

**해결 방법**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

<strong>문제</strong>: Jupyter에서 IRkernel을 사용할 수 없음

**해결 방법**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter 노트북 문제

### 커널 문제

<strong>문제</strong>: 커널이 계속 종료되거나 다시 시작됨

**해결 방법**:
1. 커널 다시 시작: `Kernel → Restart`
2. 출력을 지우고 다시 시작: `Kernel → Restart & Clear Output`
3. 메모리 문제 확인 (참조 [성능 문제](#performance-issues))
4. 문제가 있는 코드를 찾으려면 셀을 하나씩 실행해 보세요

<strong>문제</strong>: 잘못된 Python 커널이 선택됨

**해결 방법**:
1. 현재 커널 확인: `Kernel → Change Kernel`
2. 올바른 Python 버전을 선택하세요
3. 커널이 없으면 다음과 같이 만드세요:
```bash
python -m ipykernel install --user --name=ml-env
```

<strong>문제</strong>: 커널이 시작되지 않음

**해결 방법**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### 노트북 셀 문제

<strong>문제</strong>: 셀이 실행 중이지만 출력이 표시되지 않음

**해결 방법**:
1. 셀이 아직 실행 중인지 확인하세요 (표시기를 `[*]` 찾아보세요)
2. 커널을 다시 시작하고 모든 셀 실행: `Kernel → Restart & Run All`
3. 브라우저 콘솔에서 JavaScript 오류를 확인하세요 (F12)

<strong>문제</strong>: 셀을 실행할 수 없음 - "실행"을 눌러도 응답이 없음

**해결 방법**:
1. 터미널에서 Jupyter 서버가 여전히 실행 중인지 확인하세요
2. 브라우저 페이지 새로고침
3. 노트북을 닫았다가 다시 여세요
4. Jupyter 서버 다시 시작

---

## Python 패키지 문제

### 가져오기 오류

<strong>문제</strong>: `ModuleNotFoundError: No module named 'sklearn'`

**해결 방법**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

<strong>문제</strong>: `ImportError: cannot import name 'X' from 'sklearn'`

**해결 방법**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### 버전 충돌

<strong>문제</strong>: 패키지 버전 호환성 오류

**해결 방법**:
```bash
# Create a new virtual environment
python -m venv fresh-env
source fresh-env/bin/activate  # or fresh-env\Scripts\activate on Windows

# From the repository root, install the supported package ranges
python -m pip install -r requirements.txt

# For validation tools used by maintainers
python -m pip install -r requirements-dev.txt
# Only for the ONNX Runtime smoke test (not supported on every Python release)
python -m pip install -r requirements-onnx.txt
```

<strong>문제</strong>: `pip install` 권한 오류와 함께 실패함

**해결 방법**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### 데이터 로드 문제

<strong>문제</strong>: `FileNotFoundError` CSV 파일을 불러올 때

**해결 방법**:
```python
import os
# Check current working directory
print(os.getcwd())

# Use relative paths from notebook location
df = pd.read_csv('../../data/filename.csv')

# Or use absolute paths
df = pd.read_csv('/full/path/to/data/filename.csv')
```

---

## R 환경 문제

### 패키지 설치

<strong>문제</strong>: 패키지 설치 중 컴파일 오류가 발생함

**해결 방법**:
```r
# Install binary version (Windows/macOS)
install.packages("package-name", type = "binary")

# Update R to latest version if packages require it
# Check R version
R.version.string

# Install system dependencies (Linux)
# For Ubuntu/Debian, in terminal:
# sudo apt-get install r-base-dev
```

<strong>문제</strong>: `tidyverse` 설치되지 않음

**해결 방법**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown 문제

<strong>문제</strong>: RMarkdown이 렌더링되지 않음

**해결 방법**:
```r
# rmarkdown and knitr are installed from r-packages.txt

# RStudio includes Pandoc. For another editor, install it using:
# https://pandoc.org/installing.html
rmarkdown::pandoc_available()

# TinyTeX is only needed when rendering to PDF
install.packages("tinytex")
tinytex::install_tinytex()
```

---

## 퀴즈 애플리케이션 문제

### 빌드 및 설치

<strong>문제</strong>: `npm install` 실패함

**해결 방법**:
```bash
# Clear npm cache
npm cache clean --force

# Remove node_modules and package-lock.json
rm -rf node_modules package-lock.json

# Reinstall
npm install

# If still fails, try with legacy peer deps
npm install --legacy-peer-deps
```

<strong>문제</strong>: 포트 8080이 이미 사용 중임

**해결 방법**:
```bash
# Use different port
npm run serve -- --port 8081

# Or find and kill process using port 8080
# On Linux/macOS:
lsof -ti:8080 | xargs kill -9

# On Windows:
netstat -ano | findstr :8080
taskkill /PID <PID> /F
```

### 빌드 오류

<strong>문제</strong>: `npm run build` 실패함

**해결 방법**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

<strong>문제</strong>: 린트 오류로 인해 빌드가 차단됨

**해결 방법**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## 데이터 및 파일 경로 문제

### 경로 문제

<strong>문제</strong>: 노트북 실행 시 데이터 파일을 찾을 수 없음

**해결 방법**:
1. **항상 해당 노트북이 있는 디렉터리에서 노트북을 실행하세요**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **코드의 상대 경로를 확인하세요**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **필요한 경우 절대 경로를 사용하세요**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### 누락된 데이터 파일

<strong>문제</strong>: 데이터 세트 파일이 누락됨

**해결 방법**:
1. 데이터가 저장소에 포함되어야 하는지 확인하세요. 대부분의 데이터 세트는 포함되어 있습니다
2. 일부 강의에서는 데이터를 다운로드해야 할 수 있으니 강의 README를 확인하세요
3. 최신 변경 사항을 가져왔는지 확인하세요:
   ```bash
   git pull origin main
   ```

---

## 일반적인 오류 메시지

### 메모리 오류

<strong>오류</strong>: `MemoryError` 또는 데이터를 처리하는 도중 커널이 종료됨

**해결 방법**:
```python
# Load data in chunks
for chunk in pd.read_csv('large_file.csv', chunksize=10000):
    process(chunk)

# Or read only needed columns
df = pd.read_csv('file.csv', usecols=['col1', 'col2'])

# Free memory when done
del large_dataframe
import gc
gc.collect()
```

### 수렴 경고

<strong>경고</strong>: `ConvergenceWarning: Maximum number of iterations reached`

**해결 방법**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### 플로팅 문제

<strong>문제</strong>: Jupyter에서 플롯이 표시되지 않음

**해결 방법**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

<strong>문제</strong>: Seaborn 플롯이 다르게 보이거나 오류가 발생함

**해결 방법**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### 유니코드/인코딩 오류

<strong>문제</strong>: `UnicodeDecodeError` 파일을 읽을 때

**해결 방법**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## 성능 문제

### 노트북 실행 속도 저하

<strong>문제</strong>: 노트북 실행이 매우 느림

**해결 방법**:
1. **메모리를 확보하려면 커널을 다시 시작하세요**: `Kernel → Restart`
2. **사용하지 않는 노트북을 닫으세요** 리소스를 확보하려면
3. **테스트에는 더 작은 데이터 샘플을 사용하세요**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **코드 프로파일링** 병목 지점을 찾으려면:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### 메모리 사용량이 높음

<strong>문제</strong>: 시스템 메모리가 부족함

**해결 방법**:
```python
# Check memory usage
df.info(memory_usage='deep')

# Optimize data types
df['column'] = df['column'].astype('int32')  # Instead of int64

# Drop unnecessary columns
df = df[['col1', 'col2']]  # Keep only needed columns

# Process in batches
for batch in np.array_split(df, 10):
    process(batch)
```

---

## 환경 및 구성

### 가상 환경 문제

<strong>문제</strong>: 가상 환경이 활성화되지 않음

**해결 방법**:
```bash
# Windows
python -m venv venv
venv\Scripts\activate.bat

# macOS/Linux
python3 -m venv venv
source venv/bin/activate

# Check if activated (should show venv name in prompt)
which python  # Should point to venv python
```

<strong>문제</strong>: 패키지가 설치되었지만 노트북에서 찾을 수 없음

**해결 방법**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git 문제

<strong>문제</strong>: 최신 변경 사항을 가져올 수 없음 - 병합 충돌

**해결 방법**:
```bash
# Stash your changes
git stash

# Pull latest
git pull origin main

# Reapply your changes
git stash pop

# If conflicts, resolve manually or:
git checkout --theirs path/to/file  # Take remote version
git checkout --ours path/to/file    # Keep your version
```

### VS Code 통합

<strong>문제</strong>: VS Code에서 Jupyter 노트북이 열리지 않음

**해결 방법**:
1. VS Code에 Python 확장 설치
2. VS Code에 Jupyter 확장 설치
3. 올바른 Python 인터프리터 선택: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. VS Code 다시 시작

---

## 추가 자료

- **Discord 토론**: [다음에서 질문하고 해결 방법을 공유하세요: #ml-for-beginners 채널](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [초보자를 위한 머신러닝 모듈](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **동영상 튜토리얼**: [YouTube 재생목록](https://aka.ms/ml-beginners-videos)
- **이슈 트래커**: [버그 신고](https://github.com/microsoft/ML-For-Beginners/issues)

---

## 여전히 문제가 있나요?

위의 해결 방법을 시도했는데도 문제가 계속된다면:

1. **기존 이슈 검색**: [GitHub 이슈](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discord에서 토론 확인**: [Discord 토론](https://aka.ms/foundry/discord)
3. **새 이슈 등록**: 다음 정보를 포함하세요:
   - 운영 체제 및 버전
   - Python/R 버전
   - 오류 메시지 (전체 트레이스백)
   - 문제를 재현하는 단계
   - 이미 시도한 방법

도움을 드리겠습니다! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->