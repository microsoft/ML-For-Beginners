# 故障排除指南

本指南可帮助你解决使用面向初学者的机器学习课程时遇到的常见问题。如果在这里找不到解决方案，请查看我们的 [Discord 讨论区](https://aka.ms/foundry/discord) 或 [提交问题](https://github.com/microsoft/ML-For-Beginners/issues).

## 目录

- [安装问题](#installation-issues)
- [Jupyter Notebook 问题](#jupyter-notebook-issues)
- [Python 包问题](#python-package-issues)
- [R 环境问题](#r-environment-issues)
- [测验应用问题](#quiz-application-issues)
- [数据和文件路径问题](#data-and-file-path-issues)
- [常见错误消息](#common-error-messages)
- [性能问题](#performance-issues)
- [环境和配置](#environment-and-configuration)

---

## 安装问题

### Python 安装

<strong>问题</strong>: `python: command not found`

<strong>解决方案</strong>:
1. 从以下位置安装 Python 3.11 或更高版本： [python.org](https://www.python.org/downloads/)
2. 验证安装： `python --version` 或者 `python3 --version`
3. 在 macOS 上/在 Linux 上，你可能需要使用 `python3` 而不是 `python`

<strong>问题</strong>: 多个 Python 版本导致冲突

<strong>解决方案</strong>:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter 安装

<strong>问题</strong>: `jupyter: command not found`

<strong>解决方案</strong>:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

<strong>问题</strong>: Jupyter 无法在浏览器中启动

<strong>解决方案</strong>:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R 安装

<strong>问题</strong>: R 包无法安装

<strong>解决方案</strong>:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

<strong>问题</strong>: Jupyter 中没有可用的 IRkernel

<strong>解决方案</strong>:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook 问题

### 内核问题

<strong>问题</strong>: 内核不断崩溃或重启

<strong>解决方案</strong>:
1. 重启内核： `Kernel → Restart`
2. 清除输出并重启： `Kernel → Restart & Clear Output`
3. 检查是否存在内存问题 (请参阅 [性能问题](#performance-issues))
4. 尝试逐个运行单元格，以找出有问题的代码

<strong>问题</strong>: 选择了错误的 Python 内核

<strong>解决方案</strong>:
1. 检查当前内核： `Kernel → Change Kernel`
2. 选择正确的 Python 版本
3. 如果缺少内核，请创建一个：
```bash
python -m ipykernel install --user --name=ml-env
```

<strong>问题</strong>: 内核无法启动

<strong>解决方案</strong>:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### 笔记本单元格问题

<strong>问题</strong>: 单元格正在运行，但没有显示输出

<strong>解决方案</strong>:
1. 检查单元格是否仍在运行 (查找 `[*]` 指示符)
2. 重启内核并运行所有单元格： `Kernel → Restart & Run All`
3. 检查浏览器控制台中是否有 JavaScript 错误 (F12)

<strong>问题</strong>: 无法运行单元格——点击“运行”后没有响应

<strong>解决方案</strong>:
1. 检查 Jupyter 服务器是否仍在终端中运行
2. 刷新浏览器页面
3. 关闭并重新打开笔记本
4. 重启 Jupyter 服务器

---

## Python 包问题

### 导入错误

<strong>问题</strong>: `ModuleNotFoundError: No module named 'sklearn'`

<strong>解决方案</strong>:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

<strong>问题</strong>: `ImportError: cannot import name 'X' from 'sklearn'`

<strong>解决方案</strong>:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### 版本冲突

<strong>问题</strong>: 包版本不兼容错误

<strong>解决方案</strong>:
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

<strong>问题</strong>: `pip install` 因权限错误而失败

<strong>解决方案</strong>:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### 数据加载问题

<strong>问题</strong>: `FileNotFoundError` 加载 CSV 文件时

<strong>解决方案</strong>:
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

## R 环境问题

### 包安装

<strong>问题</strong>: 包安装因编译错误而失败

<strong>解决方案</strong>:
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

<strong>问题</strong>: `tidyverse` 无法安装

<strong>解决方案</strong>:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown 问题

<strong>问题</strong>: RMarkdown 无法渲染

<strong>解决方案</strong>:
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

## 测验应用问题

### 构建和安装

<strong>问题</strong>: `npm install` 失败

<strong>解决方案</strong>:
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

<strong>问题</strong>: 端口 8080 已被占用

<strong>解决方案</strong>:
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

### 构建错误

<strong>问题</strong>: `npm run build` 失败

<strong>解决方案</strong>:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

<strong>问题</strong>: Lint 错误导致构建失败

<strong>解决方案</strong>:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## 数据和文件路径问题

### 路径问题

<strong>问题</strong>: 运行笔记本时找不到数据文件

<strong>解决方案</strong>:
1. <strong>始终从笔记本所在目录运行笔记本</strong>
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. <strong>检查代码中的相对路径</strong>
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. <strong>必要时使用绝对路径</strong>
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### 缺少数据文件

<strong>问题</strong>: 缺少数据集文件

<strong>解决方案</strong>:
1. 检查数据是否应位于代码库中——大多数数据集都已包含在内
2. 有些课程可能需要下载数据——请查看课程 README
3. 确保已拉取最新更改：
   ```bash
   git pull origin main
   ```

---

## 常见错误消息

### 内存错误

<strong>错误</strong>: `MemoryError` 或在处理数据时内核崩溃

<strong>解决方案</strong>:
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

### 收敛警告

<strong>警告</strong>: `ConvergenceWarning: Maximum number of iterations reached`

<strong>解决方案</strong>:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### 绘图问题

<strong>问题</strong>: Jupyter 中未显示图表

<strong>解决方案</strong>:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

<strong>问题</strong>: Seaborn 图表显示异常或引发错误

<strong>解决方案</strong>:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/编码错误

<strong>问题</strong>: `UnicodeDecodeError` 读取文件时

<strong>解决方案</strong>:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## 性能问题

### 笔记本执行缓慢

<strong>问题</strong>: 笔记本运行非常缓慢

<strong>解决方案</strong>:
1. <strong>重启内核以释放内存</strong>: `Kernel → Restart`
2. <strong>关闭未使用的笔记本</strong> 以释放资源
3. <strong>测试时使用较小的数据样本</strong>:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. <strong>分析代码性能</strong> 以找出性能瓶颈：
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### 内存占用过高

<strong>问题</strong>: 系统内存不足

<strong>解决方案</strong>:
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

## 环境和配置

### 虚拟环境问题

<strong>问题</strong>: 虚拟环境无法激活

<strong>解决方案</strong>:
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

<strong>问题</strong>: 已安装包，但在笔记本中找不到

<strong>解决方案</strong>:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git 问题

<strong>问题</strong>: 无法拉取最新更改——存在合并冲突

<strong>解决方案</strong>:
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

### VS Code 集成

<strong>问题</strong>: 无法在 VS Code 中打开 Jupyter 笔记本

<strong>解决方案</strong>:
1. 在 VS Code 中安装 Python 扩展
2. 在 VS Code 中安装 Jupyter 扩展
3. 选择正确的 Python 解释器： `Ctrl+Shift+P` →“Python: Select Interpreter”
4. 重启 VS Code

---

## 其他资源

- **Discord 讨论区**: [在以下位置提问并分享解决方案： #ml-for-beginners 频道](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [面向初学者的机器学习模块](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- <strong>视频教程</strong>: [YouTube 播放列表](https://aka.ms/ml-beginners-videos)
- <strong>问题跟踪器</strong>: [报告错误](https://github.com/microsoft/ML-For-Beginners/issues)

---

## 仍有问题？

如果你尝试了上述解决方案，但问题仍未解决：

1. <strong>搜索现有问题</strong>: [GitHub 问题](https://github.com/microsoft/ML-For-Beginners/issues)
2. **查看 Discord 中的讨论**: [Discord 讨论区](https://aka.ms/foundry/discord)
3. <strong>提交新问题</strong>: 请包含以下信息：
   - 你的操作系统及版本
   - Python/R 版本
   - 错误消息 (完整的回溯信息)
   - 重现问题的步骤
   - 你已经尝试过的方法

我们随时为你提供帮助! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->