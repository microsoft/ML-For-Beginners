# Hướng dẫn khắc phục sự cố

Hướng dẫn này giúp bạn giải quyết các vấn đề thường gặp khi học chương trình Machine Learning for Beginners. Nếu không tìm thấy giải pháp tại đây, vui lòng xem [Thảo luận trên Discord](https://aka.ms/foundry/discord) hoặc [tạo issue](https://github.com/microsoft/ML-For-Beginners/issues).

## Mục lục

- [Sự cố cài đặt](#installation-issues)
- [Sự cố Jupyter Notebook](#jupyter-notebook-issues)
- [Sự cố gói Python](#python-package-issues)
- [Sự cố môi trường R](#r-environment-issues)
- [Sự cố ứng dụng bài kiểm tra](#quiz-application-issues)
- [Sự cố dữ liệu và đường dẫn tệp](#data-and-file-path-issues)
- [Thông báo lỗi thường gặp](#common-error-messages)
- [Sự cố hiệu năng](#performance-issues)
- [Môi trường và cấu hình](#environment-and-configuration)

---

## Sự cố cài đặt

### Cài đặt Python

**Sự cố**: `python: command not found`

**Giải pháp**:
1. Cài đặt Python 3.11 trở lên từ [python.org](https://www.python.org/downloads/)
2. Xác minh cài đặt: `python --version` hoặc `python3 --version`
3. Trên macOS/Linux, bạn có thể cần dùng `python3` thay cho `python`

**Sự cố**: Xung đột do có nhiều phiên bản Python

**Giải pháp**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Cài đặt Jupyter

**Sự cố**: `jupyter: command not found`

**Giải pháp**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Sự cố**: Jupyter không mở được trong trình duyệt

**Giải pháp**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Cài đặt R

**Sự cố**: Không cài đặt được các gói R

**Giải pháp**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Sự cố**: IRkernel không khả dụng trong Jupyter

**Giải pháp**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Sự cố Jupyter Notebook

### Sự cố kernel

**Sự cố**: Kernel liên tục bị dừng hoặc khởi động lại

**Giải pháp**:
1. Khởi động lại kernel: `Kernel → Restart`
2. Xóa đầu ra và khởi động lại: `Kernel → Restart & Clear Output`
3. Kiểm tra sự cố bộ nhớ (xem [Sự cố hiệu năng](#performance-issues))
4. Thử chạy từng ô một để xác định đoạn mã gây sự cố

**Sự cố**: Đã chọn nhầm kernel Python

**Giải pháp**:
1. Kiểm tra kernel hiện tại: `Kernel → Change Kernel`
2. Chọn đúng phiên bản Python
3. Nếu thiếu kernel, hãy tạo kernel:
```bash
python -m ipykernel install --user --name=ml-env
```

**Sự cố**: Kernel không khởi động được

**Giải pháp**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Sự cố với ô trong notebook

**Sự cố**: Các ô đang chạy nhưng không hiển thị đầu ra

**Giải pháp**:
1. Kiểm tra xem ô có còn đang chạy không (tìm `[*]` chỉ báo)
2. Khởi động lại kernel và chạy tất cả các ô: `Kernel → Restart & Run All`
3. Kiểm tra bảng điều khiển của trình duyệt để tìm lỗi JavaScript (F12)

**Sự cố**: Không chạy được ô — nhấp vào "Run" nhưng không có phản hồi

**Giải pháp**:
1. Kiểm tra xem máy chủ Jupyter có còn chạy trong terminal không
2. Tải lại trang trình duyệt
3. Đóng rồi mở lại notebook
4. Khởi động lại máy chủ Jupyter

---

## Sự cố gói Python

### Lỗi import

**Sự cố**: `ModuleNotFoundError: No module named 'sklearn'`

**Giải pháp**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Sự cố**: `ImportError: cannot import name 'X' from 'sklearn'`

**Giải pháp**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Xung đột phiên bản

**Sự cố**: Lỗi không tương thích phiên bản gói

**Giải pháp**:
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

**Sự cố**: `pip install` bị lỗi quyền truy cập

**Giải pháp**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Sự cố tải dữ liệu

**Sự cố**: `FileNotFoundError` khi tải tệp CSV

**Giải pháp**:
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

## Sự cố môi trường R

### Cài đặt gói

**Sự cố**: Cài đặt gói thất bại do lỗi biên dịch

**Giải pháp**:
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

**Sự cố**: `tidyverse` không cài đặt được

**Giải pháp**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Sự cố RMarkdown

**Sự cố**: RMarkdown không kết xuất được

**Giải pháp**:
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

## Sự cố ứng dụng bài kiểm tra

### Biên dịch và cài đặt

**Sự cố**: `npm install` bị lỗi

**Giải pháp**:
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

**Sự cố**: Cổng 8080 đã được sử dụng

**Giải pháp**:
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

### Lỗi biên dịch

**Sự cố**: `npm run build` bị lỗi

**Giải pháp**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Sự cố**: Lỗi lint khiến quá trình biên dịch thất bại

**Giải pháp**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Sự cố dữ liệu và đường dẫn tệp

### Sự cố đường dẫn

**Sự cố**: Không tìm thấy tệp dữ liệu khi chạy notebook

**Giải pháp**:
1. **Luôn chạy notebook từ thư mục chứa notebook đó**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Kiểm tra các đường dẫn tương đối trong mã**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Dùng đường dẫn tuyệt đối nếu cần**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Thiếu tệp dữ liệu

**Sự cố**: Thiếu các tệp bộ dữ liệu

**Giải pháp**:
1. Kiểm tra xem dữ liệu có trong kho lưu trữ hay không — hầu hết bộ dữ liệu đều có sẵn
2. Một số bài học có thể yêu cầu tải dữ liệu xuống — xem README của bài học
3. Đảm bảo bạn đã lấy các thay đổi mới nhất:
   ```bash
   git pull origin main
   ```

---

## Thông báo lỗi thường gặp

### Lỗi bộ nhớ

**Lỗi**: `MemoryError` hoặc kernel bị dừng khi xử lý dữ liệu

**Giải pháp**:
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

### Cảnh báo hội tụ

**Cảnh báo**: `ConvergenceWarning: Maximum number of iterations reached`

**Giải pháp**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Sự cố vẽ biểu đồ

**Sự cố**: Biểu đồ không hiển thị trong Jupyter

**Giải pháp**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Sự cố**: Biểu đồ Seaborn trông khác hoặc gây ra lỗi

**Giải pháp**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Lỗi mã hóa

**Sự cố**: `UnicodeDecodeError` khi đọc tệp

**Giải pháp**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Sự cố hiệu năng

### Notebook chạy chậm

**Sự cố**: Notebook chạy rất chậm

**Giải pháp**:
1. **Khởi động lại kernel để giải phóng bộ nhớ**: `Kernel → Restart`
2. **Đóng các notebook không dùng đến** để giải phóng tài nguyên
3. **Dùng các mẫu dữ liệu nhỏ hơn để kiểm thử**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Phân tích hiệu năng mã** để tìm điểm nghẽn:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Mức sử dụng bộ nhớ cao

**Sự cố**: Hệ thống sắp hết bộ nhớ

**Giải pháp**:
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

## Môi trường và cấu hình

### Sự cố môi trường ảo

**Sự cố**: Không kích hoạt được môi trường ảo

**Giải pháp**:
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

**Sự cố**: Đã cài đặt gói nhưng không tìm thấy trong notebook

**Giải pháp**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Sự cố Git

**Sự cố**: Không thể lấy các thay đổi mới nhất — xảy ra xung đột khi hợp nhất

**Giải pháp**:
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

### Tích hợp với VS Code

**Sự cố**: Không mở được notebook trong VS Code

**Giải pháp**:
1. Cài đặt phần mở rộng Python trong VS Code
2. Cài đặt phần mở rộng Jupyter trong VS Code
3. Chọn trình thông dịch Python phù hợp: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. Khởi động lại VS Code

---

## Tài nguyên bổ sung

- **Thảo luận trên Discord**: [Đặt câu hỏi và chia sẻ giải pháp trong kênh #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [các mô-đun ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Video hướng dẫn**: [Danh sách phát trên YouTube](https://aka.ms/ml-beginners-videos)
- **Trình theo dõi issue**: [Báo cáo lỗi](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Vẫn gặp sự cố?

Nếu bạn đã thử các giải pháp ở trên mà vẫn gặp vấn đề:

1. **Tìm kiếm các issue hiện có**: [GitHub Issues](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Xem các cuộc thảo luận trên Discord**: [Thảo luận trên Discord](https://aka.ms/foundry/discord)
3. **Mở issue mới**: Bao gồm các thông tin sau:
   - Hệ điều hành và phiên bản của bạn
   - Phiên bản Python/Phiên bản R
   - Thông báo lỗi (toàn bộ dấu vết ngăn xếp)
   - Các bước để tái hiện sự cố
   - Những cách bạn đã thử

Chúng tôi luôn sẵn sàng trợ giúp! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->