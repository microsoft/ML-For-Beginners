# समस्या समाधान मार्गदर्शिका

यो मार्गदर्शिकाले Machine Learning for Beginners पाठ्यक्रममा काम गर्दा आइपर्ने सामान्य समस्याहरू समाधान गर्न मद्दत गर्छ। यहाँ समाधान नभेटेमा, कृपया हाम्रो [Discord छलफलहरू](https://aka.ms/foundry/discord) वा [समस्या दर्ता गर्नुहोस्](https://github.com/microsoft/ML-For-Beginners/issues).

## विषयसूची

- [स्थापना समस्याहरू](#installation-issues)
- [Jupyter Notebook सम्बन्धी समस्याहरू](#jupyter-notebook-issues)
- [Python प्याकेजसम्बन्धी समस्याहरू](#python-package-issues)
- [R वातावरणसम्बन्धी समस्याहरू](#r-environment-issues)
- [प्रश्नोत्तरी एपसम्बन्धी समस्याहरू](#quiz-application-issues)
- [डेटा र फाइल पथसम्बन्धी समस्याहरू](#data-and-file-path-issues)
- [सामान्य त्रुटि सन्देशहरू](#common-error-messages)
- [कार्यसम्पादनसम्बन्धी समस्याहरू](#performance-issues)
- [वातावरण र कन्फिगरेसन](#environment-and-configuration)

---

## स्थापना समस्याहरू

### Python स्थापना

**समस्या**: `python: command not found`

**समाधान**:
1. Python 3.11 वा सोभन्दा माथिको संस्करण यहाँबाट स्थापना गर्नुहोस् [python.org](https://www.python.org/downloads/)
2. स्थापना प्रमाणित गर्नुहोस्: `python --version` वा `python3 --version`
3. macOS मा/Linux मा, तपाईंले यसको सट्टा `python3` प्रयोग गर्नुपर्ने हुन सक्छ `python`

**समस्या**: Python का धेरै संस्करणले द्वन्द्व निम्त्याइरहेका छन्

**समाधान**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter स्थापना

**समस्या**: `jupyter: command not found`

**समाधान**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**समस्या**: Jupyter ब्राउजरमा खुल्दैन

**समाधान**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R स्थापना

**समस्या**: R प्याकेजहरू स्थापना हुँदैनन्

**समाधान**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**समस्या**: Jupyter मा IRkernel उपलब्ध छैन

**समाधान**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook सम्बन्धी समस्याहरू

### कर्नेलसम्बन्धी समस्याहरू

**समस्या**: कर्नेल बारम्बार बन्द हुन्छ वा पुनः सुरु हुन्छ

**समाधान**:
1. कर्नेल पुनः सुरु गर्नुहोस्: `Kernel → Restart`
2. आउटपुट खाली गरेर पुनः सुरु गर्नुहोस्: `Kernel → Restart & Clear Output`
3. मेमोरीसम्बन्धी समस्या छ कि जाँच गर्नुहोस् (हेर्नुहोस् [कार्यसम्पादनसम्बन्धी समस्याहरू](#performance-issues))
4. समस्या निम्त्याउने कोड पहिचान गर्न सेलहरू एकएक गरी चलाउनुहोस्

**समस्या**: गलत Python कर्नेल चयन गरिएको छ

**समाधान**:
1. हालको कर्नेल जाँच गर्नुहोस्: `Kernel → Change Kernel`
2. सही Python संस्करण चयन गर्नुहोस्
3. कर्नेल सूचीमा छैन भने, यसलाई सिर्जना गर्नुहोस्:
```bash
python -m ipykernel install --user --name=ml-env
```

**समस्या**: कर्नेल सुरु हुँदैन

**समाधान**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook सेलसम्बन्धी समस्याहरू

**समस्या**: सेलहरू चलिरहेका छन् तर आउटपुट देखिँदैन

**समाधान**:
1. सेल अझै चलिरहेको छ कि जाँच गर्नुहोस् (हेर्नुहोस् `[*]` सूचक)
2. कर्नेल पुनः सुरु गरेर सबै सेल चलाउनुहोस्: `Kernel → Restart & Run All`
3. JavaScript त्रुटिहरूका लागि ब्राउजर कन्सोल जाँच गर्नुहोस् (F12)

**समस्या**: सेल चलाउन सकिँदैन — "Run" क्लिक गर्दा कुनै प्रतिक्रिया आउँदैन

**समाधान**:
1. टर्मिनलमा Jupyter सर्भर अझै चलिरहेको छ कि जाँच गर्नुहोस्
2. ब्राउजर पृष्ठ ताजा गर्नुहोस्
3. Notebook बन्द गरेर फेरि खोल्नुहोस्
4. Jupyter सर्भर पुनः सुरु गर्नुहोस्

---

## Python प्याकेजसम्बन्धी समस्याहरू

### आयातसम्बन्धी त्रुटिहरू

**समस्या**: `ModuleNotFoundError: No module named 'sklearn'`

**समाधान**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**समस्या**: `ImportError: cannot import name 'X' from 'sklearn'`

**समाधान**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### संस्करणहरूबीचको द्वन्द्व

**समस्या**: प्याकेज संस्करणहरू नमिलेको त्रुटि

**समाधान**:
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

**समस्या**: `pip install` अनुमतिसम्बन्धी त्रुटिका कारण असफल हुन्छ

**समाधान**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### डेटा लोडसम्बन्धी समस्याहरू

**समस्या**: `FileNotFoundError` CSV फाइलहरू लोड गर्दा

**समाधान**:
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

## R वातावरणसम्बन्धी समस्याहरू

### प्याकेज स्थापना

**समस्या**: कम्पाइलेसन त्रुटिका कारण प्याकेज स्थापना असफल हुन्छ

**समाधान**:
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

**समस्या**: `tidyverse` स्थापना हुँदैन

**समाधान**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown सम्बन्धी समस्याहरू

**समस्या**: RMarkdown रेन्डर हुँदैन

**समाधान**:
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

## प्रश्नोत्तरी एपसम्बन्धी समस्याहरू

### निर्माण र स्थापना

**समस्या**: `npm install` असफल हुन्छ

**समाधान**:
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

**समस्या**: पोर्ट 8080 पहिले नै प्रयोगमा छ

**समाधान**:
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

### निर्माणसम्बन्धी त्रुटिहरू

**समस्या**: `npm run build` असफल हुन्छ

**समाधान**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**समस्या**: Linting त्रुटिले निर्माण रोकिरहेको छ

**समाधान**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## डेटा र फाइल पथसम्बन्धी समस्याहरू

### पथसम्बन्धी समस्याहरू

**समस्या**: Notebook चलाउँदा डेटा फाइलहरू फेला पर्दैनन्

**समाधान**:
1. **Notebook सधैँ तिनको समावेशी डाइरेक्टरीबाट चलाउनुहोस्**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **कोडमा सापेक्ष पथहरू जाँच गर्नुहोस्**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **आवश्यक परेमा निरपेक्ष पथहरू प्रयोग गर्नुहोस्**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### डेटा फाइलहरू हराइरहेका छन्

**समस्या**: डेटासेट फाइलहरू हराइरहेका छन्

**समाधान**:
1. डेटा रिपोजिटरीमा हुनुपर्ने हो कि जाँच गर्नुहोस् — अधिकांश डेटासेट समावेश गरिएका हुन्छन्
2. केही पाठहरूमा डेटा डाउनलोड गर्नुपर्ने हुन सक्छ — पाठको README हेर्नुहोस्
3. तपाईंले पछिल्ला परिवर्तनहरू प्राप्त गर्नुभएको छ भन्ने सुनिश्चित गर्नुहोस्:
   ```bash
   git pull origin main
   ```

---

## सामान्य त्रुटि सन्देशहरू

### मेमोरी त्रुटिहरू

**त्रुटि**: `MemoryError` वा डेटा प्रशोधन गर्दा कर्नेल बन्द हुन्छ

**समाधान**:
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

### अभिसरणसम्बन्धी चेतावनीहरू

**चेतावनी**: `ConvergenceWarning: Maximum number of iterations reached`

**समाधान**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### प्लटसम्बन्धी समस्याहरू

**समस्या**: Jupyter मा प्लटहरू देखिँदैनन्

**समाधान**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**समस्या**: Seaborn प्लटहरू फरक देखिन्छन् वा त्रुटि दिन्छन्

**समाधान**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### युनिकोड/इन्कोडिङसम्बन्धी त्रुटिहरू

**समस्या**: `UnicodeDecodeError` फाइलहरू पढ्दा

**समाधान**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## कार्यसम्पादनसम्बन्धी समस्याहरू

### Notebook चलाउन ढिलो हुनु

**समस्या**: Notebook हरू चल्न धेरै ढिलो हुन्छन्

**समाधान**:
1. **मेमोरी खाली गर्न कर्नेल पुनः सुरु गर्नुहोस्**: `Kernel → Restart`
2. **प्रयोगमा नरहेका Notebook बन्द गर्नुहोस्** स्रोतसाधन खाली गर्न
3. **परीक्षणका लागि साना डेटा नमुना प्रयोग गर्नुहोस्**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **आफ्नो कोडको प्रोफाइल तयार गर्नुहोस्** अवरोधका ठाउँहरू पत्ता लगाउन:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### उच्च मेमोरी प्रयोग

**समस्या**: प्रणालीको मेमोरी सकिँदैछ

**समाधान**:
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

## वातावरण र कन्फिगरेसन

### भर्चुअल वातावरणसम्बन्धी समस्याहरू

**समस्या**: भर्चुअल वातावरण सक्रिय हुँदैन

**समाधान**:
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

**समस्या**: प्याकेजहरू स्थापना भएका छन् तर Notebook मा फेला पर्दैनन्

**समाधान**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git सम्बन्धी समस्याहरू

**समस्या**: पछिल्ला परिवर्तनहरू पुल गर्न सकिँदैन — मर्ज द्वन्द्वहरू

**समाधान**:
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

### VS Code एकीकरण

**समस्या**: VS Code मा Jupyter Notebook खुल्दैनन्

**समाधान**:
1. VS Code मा Python एक्सटेन्सन स्थापना गर्नुहोस्
2. VS Code मा Jupyter एक्सटेन्सन स्थापना गर्नुहोस्
3. सही Python इन्टरप्रिटर चयन गर्नुहोस्: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. VS Code पुनः सुरु गर्नुहोस्

---

## थप स्रोतसाधनहरू

- **Discord छलफलहरू**: [यहाँ प्रश्न सोध्नुहोस् र समाधानहरू साझा गर्नुहोस् #ml-for-beginners च्यानल](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners मोड्युलहरू](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **भिडियो ट्युटोरियलहरू**: [YouTube प्लेलिस्ट](https://aka.ms/ml-beginners-videos)
- **समस्या ट्र्याकर**: [बगहरू रिपोर्ट गर्नुहोस्](https://github.com/microsoft/ML-For-Beginners/issues)

---

## अझै समस्या आइरहेको छ?

माथिका समाधानहरू प्रयोग गरिसक्दा पनि समस्या भइरहेको छ भने:

1. **पहिलेदेखिका समस्याहरू खोज्नुहोस्**: [GitHub समस्याहरू](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discord मा छलफलहरू हेर्नुहोस्**: [Discord छलफलहरू](https://aka.ms/foundry/discord)
3. **नयाँ समस्या दर्ता गर्नुहोस्**: समावेश गर्नुहोस्:
   - तपाईंको अपरेटिङ सिस्टम र संस्करण
   - Python/R संस्करण
   - त्रुटि सन्देश (पूरा ट्रेसब्याक)
   - समस्या दोहोर्‍याउनका लागि चालिएका कदमहरू
   - तपाईंले पहिले नै प्रयास गरेका कुराहरू

हामी मद्दत गर्न यहाँ छौँ! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->