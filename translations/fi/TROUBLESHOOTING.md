# Vianmääritysopas

Tämä opas auttaa ratkaisemaan yleisiä ongelmia, joita voi ilmetä työskenneltäessä Machine Learning for Beginners -opetussuunnitelman parissa. Jos et löydä ratkaisua täältä, tarkista myös [Discord-keskustelut](https://aka.ms/foundry/discord) tai [ilmoita ongelmasta](https://github.com/microsoft/ML-For-Beginners/issues).

## Sisällysluettelo

- [Asennusongelmat](#installation-issues)
- [Jupyter Notebook -ongelmat](#jupyter-notebook-issues)
- [Python-pakettien ongelmat](#python-package-issues)
- [R-ympäristön ongelmat](#r-environment-issues)
- [Tietovisäsovelluksen ongelmat](#quiz-application-issues)
- [Data- ja tiedostopolkuongelmat](#data-and-file-path-issues)
- [Yleiset virheilmoitukset](#common-error-messages)
- [Suorituskykyongelmat](#performance-issues)
- [Ympäristö ja määritykset](#environment-and-configuration)

---

## Asennusongelmat

### Pythonin asennus

**Ongelma**: `python: command not found`

**Ratkaisu**:
1. Asenna Python 3.11 tai uudempi osoitteesta [python.org](https://www.python.org/downloads/)
2. Tarkista asennus: `python --version` tai `python3 --version`
3. macOS:ssä/Linuxissa saatat joutua käyttämään komentoa `python3` komennon sijaan `python`

**Ongelma**: Useat Python-versiot aiheuttavat ristiriitoja

**Ratkaisu**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyterin asennus

**Ongelma**: `jupyter: command not found`

**Ratkaisu**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Ongelma**: Jupyter ei käynnisty selaimessa

**Ratkaisu**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R:n asennus

**Ongelma**: R-pakettien asennus ei onnistu

**Ratkaisu**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Ongelma**: IRkernel ei ole käytettävissä Jupyterissä

**Ratkaisu**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook -ongelmat

### Ytimen ongelmat

**Ongelma**: Ydin kaatuu tai käynnistyy jatkuvasti uudelleen

**Ratkaisu**:
1. Käynnistä ydin uudelleen: `Kernel → Restart`
2. Tyhjennä tulosteet ja käynnistä uudelleen: `Kernel → Restart & Clear Output`
3. Tarkista muistiongelmat (katso [Suorituskykyongelmat](#performance-issues))
4. Kokeile suorittaa solut yksitellen ongelmallisen koodin löytämiseksi

**Ongelma**: Väärä Python-ydin on valittuna

**Ratkaisu**:
1. Tarkista nykyinen ydin: `Kernel → Change Kernel`
2. Valitse oikea Python-versio
3. Jos ydin puuttuu, luo se:
```bash
python -m ipykernel install --user --name=ml-env
```

**Ongelma**: Ydin ei käynnisty

**Ratkaisu**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Muistikirjan solujen ongelmat

**Ongelma**: Solut suoritetaan, mutta tulosteita ei näy

**Ratkaisu**:
1. Tarkista, onko solu yhä suorituksessa (etsi `[*]` ilmaisin)
2. Käynnistä ydin uudelleen ja suorita kaikki solut: `Kernel → Restart & Run All`
3. Tarkista selaimen konsolista JavaScript-virheet (F12)

**Ongelma**: Soluja ei voi suorittaa – "Suorita"-painikkeen napsauttaminen ei aiheuta mitään

**Ratkaisu**:
1. Tarkista, onko Jupyter-palvelin yhä käynnissä päätteessä
2. Päivitä selain
3. Sulje muistikirja ja avaa se uudelleen
4. Käynnistä Jupyter-palvelin uudelleen

---

## Python-pakettien ongelmat

### Tuontivirheet

**Ongelma**: `ModuleNotFoundError: No module named 'sklearn'`

**Ratkaisu**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Ongelma**: `ImportError: cannot import name 'X' from 'sklearn'`

**Ratkaisu**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Versioristiriidat

**Ongelma**: Pakettien versioiden yhteensopimattomuusvirheet

**Ratkaisu**:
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

**Ongelma**: `pip install` epäonnistuu käyttöoikeusvirheiden vuoksi

**Ratkaisu**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Datan lataamiseen liittyvät ongelmat

**Ongelma**: `FileNotFoundError` CSV-tiedostoja ladattaessa

**Ratkaisu**:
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

## R-ympäristön ongelmat

### Pakettien asennus

**Ongelma**: Paketin asennus epäonnistuu käännösvirheiden vuoksi

**Ratkaisu**:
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

**Ongelma**: `tidyverse` asennus ei onnistu

**Ratkaisu**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown-ongelmat

**Ongelma**: RMarkdown ei renderöidy

**Ratkaisu**:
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

## Tietovisäsovelluksen ongelmat

### Koonti ja asennus

**Ongelma**: `npm install` epäonnistuu

**Ratkaisu**:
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

**Ongelma**: Portti 8080 on jo käytössä

**Ratkaisu**:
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

### Koontivirheet

**Ongelma**: `npm run build` epäonnistuu

**Ratkaisu**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Ongelma**: Linttausvirheet estävät koonnin

**Ratkaisu**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Data- ja tiedostopolkuongelmat

### Polkuongelmat

**Ongelma**: Datatiedostoja ei löydy muistikirjoja suoritettaessa

**Ratkaisu**:
1. **Suorita muistikirjat aina niiden sisältävästä hakemistosta**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Tarkista koodin suhteelliset polut**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Käytä tarvittaessa absoluuttisia polkuja**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Puuttuvat datatiedostot

**Ongelma**: Aineistotiedostot puuttuvat

**Ratkaisu**:
1. Tarkista, pitäisikö datan olla repositoriossa – useimmat aineistot sisältyvät siihen
2. Joillakin oppitunneilla data on ladattava erikseen – tarkista oppitunnin README-tiedosto
3. Varmista, että olet hakenut uusimmat muutokset:
   ```bash
   git pull origin main
   ```

---

## Yleiset virheilmoitukset

### Muistivirheet

**Virhe**: `MemoryError` tai ydin kaatuu dataa käsiteltäessä

**Ratkaisu**:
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

### Konvergenssivaroitukset

**Varoitus**: `ConvergenceWarning: Maximum number of iterations reached`

**Ratkaisu**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Kaavioiden ongelmat

**Ongelma**: Kaaviot eivät näy Jupyterissä

**Ratkaisu**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Ongelma**: Seaborn-kaaviot näyttävät erilaisilta tai aiheuttavat virheitä

**Ratkaisu**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode-/koodausvirheet

**Ongelma**: `UnicodeDecodeError` tiedostoja luettaessa

**Ratkaisu**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Suorituskykyongelmat

### Muistikirjan suoritus on hidasta

**Ongelma**: Muistikirjojen suoritus on hyvin hidasta

**Ratkaisu**:
1. **Käynnistä ydin uudelleen vapauttaaksesi muistia**: `Kernel → Restart`
2. **Sulje muistikirjat, joita et käytä** resurssien vapauttamiseksi
3. **Käytä testauksessa pienempiä dataotoksia**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Profiloi koodisi** suorituskyvyn pullonkaulojen löytämiseksi:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Suuri muistinkulutus

**Ongelma**: Järjestelmän muisti on loppumassa

**Ratkaisu**:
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

## Ympäristö ja määritykset

### Virtuaaliympäristön ongelmat

**Ongelma**: Virtuaaliympäristö ei aktivoidu

**Ratkaisu**:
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

**Ongelma**: Paketit on asennettu, mutta niitä ei löydy muistikirjasta

**Ratkaisu**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git-ongelmat

**Ongelma**: Uusimpien muutosten haku ei onnistu – yhdistämisristiriitoja

**Ratkaisu**:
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

### VS Code -integraatio

**Ongelma**: Jupyter-muistikirjat eivät avaudu VS Codessa

**Ratkaisu**:
1. Asenna Python-laajennus VS Codeen
2. Asenna Jupyter-laajennus VS Codeen
3. Valitse oikea Python-tulkki: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. Käynnistä VS Code uudelleen

---

## Lisäresurssit

- **Discord-keskustelut**: [Esitä kysymyksiä ja jaa ratkaisuja kanavalla #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners -moduulit](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Video-opetusohjelmat**: [YouTube-soittolista](https://aka.ms/ml-beginners-videos)
- **Ongelmaseuranta**: [Ilmoita virheistä](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Onko ongelmia edelleen?

Jos olet kokeillut yllä olevia ratkaisuja ja ongelmia esiintyy yhä:

1. **Etsi aiemmin ilmoitettuja ongelmia**: [GitHub-ongelmat](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Tarkista Discord-keskustelut**: [Discord-keskustelut](https://aka.ms/foundry/discord)
3. **Avaa uusi ongelmailmoitus**: Sisällytä siihen:
   - Käyttöjärjestelmäsi ja sen versio
   - Python/R-versio
   - Virheilmoitus (koko virheen jäljitys)
   - Ongelman toistamiseen tarvittavat vaiheet
   - Mitä olet jo kokeillut

Autamme mielellämme! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->