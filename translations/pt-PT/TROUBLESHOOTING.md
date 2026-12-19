# Guia de resolução de problemas

Este guia ajuda a resolver problemas comuns ao trabalhar com o currículo Machine Learning for Beginners. Se não encontrar aqui uma solução, consulte as nossas [Discussões no Discord](https://aka.ms/foundry/discord) ou [abra uma issue](https://github.com/microsoft/ML-For-Beginners/issues).

## Índice

- [Problemas de instalação](#installation-issues)
- [Problemas com os notebooks Jupyter](#jupyter-notebook-issues)
- [Problemas com pacotes Python](#python-package-issues)
- [Problemas com o ambiente R](#r-environment-issues)
- [Problemas com a aplicação de questionários](#quiz-application-issues)
- [Problemas com dados e caminhos de ficheiros](#data-and-file-path-issues)
- [Mensagens de erro comuns](#common-error-messages)
- [Problemas de desempenho](#performance-issues)
- [Ambiente e configuração](#environment-and-configuration)

---

## Problemas de instalação

### Instalação do Python

**Problema**: `python: command not found`

**Solução**:
1. Instale o Python 3.11 ou superior a partir de [python.org](https://www.python.org/downloads/)
2. Verifique a instalação: `python --version` ou `python3 --version`
3. No macOS/No Linux, poderá ter de utilizar `python3` em vez de `python`

**Problema**: Várias versões do Python estão a causar conflitos

**Solução**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Instalação do Jupyter

**Problema**: `jupyter: command not found`

**Solução**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Problema**: O Jupyter não abre no browser

**Solução**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### Instalação do R

**Problema**: Não é possível instalar pacotes R

**Solução**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Problema**: O IRkernel não está disponível no Jupyter

**Solução**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Problemas com os notebooks Jupyter

### Problemas com kernels

**Problema**: O kernel está sempre a falhar ou a reiniciar

**Solução**:
1. Reinicie o kernel: `Kernel → Restart`
2. Limpe o resultado e reinicie: `Kernel → Restart & Clear Output`
3. Verifique se há problemas de memória (consulte [Problemas de desempenho](#performance-issues))
4. Experimente executar as células individualmente para identificar o código problemático

**Problema**: Foi selecionado o kernel Python errado

**Solução**:
1. Verifique o kernel atual: `Kernel → Change Kernel`
2. Selecione a versão correta do Python
3. Se o kernel não estiver disponível, crie-o:
```bash
python -m ipykernel install --user --name=ml-env
```

**Problema**: O kernel não inicia

**Solução**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Problemas com células do notebook

**Problema**: As células estão a ser executadas, mas não apresentam resultados

**Solução**:
1. Verifique se a célula ainda está em execução (procure o `[*]` indicador)
2. Reinicie o kernel e execute todas as células: `Kernel → Restart & Run All`
3. Verifique se há erros de JavaScript na consola do browser (F12)

**Problema**: Não é possível executar as células — não há resposta ao clicar em «Run»

**Solução**:
1. Verifique se o servidor Jupyter ainda está em execução no terminal
2. Atualize a página do browser
3. Feche e volte a abrir o notebook
4. Reinicie o servidor Jupyter

---

## Problemas com pacotes Python

### Erros de importação

**Problema**: `ModuleNotFoundError: No module named 'sklearn'`

**Solução**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Problema**: `ImportError: cannot import name 'X' from 'sklearn'`

**Solução**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Conflitos de versões

**Problema**: Erros de incompatibilidade entre versões de pacotes

**Solução**:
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

**Problema**: `pip install` falha com erros de permissões

**Solução**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Problemas ao carregar dados

**Problema**: `FileNotFoundError` ao carregar ficheiros CSV

**Solução**:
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

## Problemas com o ambiente R

### Instalação de pacotes

**Problema**: A instalação do pacote falha com erros de compilação

**Solução**:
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

**Problema**: `tidyverse` não instala

**Solução**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### Problemas com o RMarkdown

**Problema**: O RMarkdown não é renderizado

**Solução**:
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

## Problemas com a aplicação de questionários

### Compilação e instalação

**Problema**: `npm install` falha

**Solução**:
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

**Problema**: A porta 8080 já está a ser utilizada

**Solução**:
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

### Erros de compilação

**Problema**: `npm run build` falha

**Solução**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Problema**: Erros de linting que impedem a compilação

**Solução**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Problemas com dados e caminhos de ficheiros

### Problemas com caminhos

**Problema**: Não são encontrados ficheiros de dados ao executar notebooks

**Solução**:
1. **Execute sempre os notebooks a partir da respetiva pasta**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Verifique os caminhos relativos no código**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Se necessário, utilize caminhos absolutos**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Ficheiros de dados em falta

**Problema**: Faltam ficheiros do conjunto de dados

**Solução**:
1. Verifique se os dados devem estar no repositório — a maioria dos conjuntos de dados está incluída
2. Algumas lições podem exigir a transferência de dados — consulte o README da lição
3. Certifique-se de que obteve as alterações mais recentes:
   ```bash
   git pull origin main
   ```

---

## Mensagens de erro comuns

### Erros de memória

**Erro**: `MemoryError` ou o kernel falha ao processar dados

**Solução**:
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

### Avisos de convergência

**Aviso**: `ConvergenceWarning: Maximum number of iterations reached`

**Solução**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Problemas com gráficos

**Problema**: Os gráficos não são apresentados no Jupyter

**Solução**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Problema**: Os gráficos do Seaborn têm um aspeto diferente ou geram erros

**Solução**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Erros de codificação

**Problema**: `UnicodeDecodeError` ao ler ficheiros

**Solução**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Problemas de desempenho

### Execução lenta de notebooks

**Problema**: A execução dos notebooks é muito lenta

**Solução**:
1. **Reinicie o kernel para libertar memória**: `Kernel → Restart`
2. **Feche os notebooks que não estão a ser utilizados** para libertar recursos
3. **Utilize amostras de dados mais pequenas para testar**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Analise o desempenho do seu código** para encontrar estrangulamentos:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Utilização elevada de memória

**Problema**: O sistema está a ficar sem memória

**Solução**:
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

## Ambiente e configuração

### Problemas com ambientes virtuais

**Problema**: O ambiente virtual não é ativado

**Solução**:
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

**Problema**: Os pacotes estão instalados, mas não são encontrados no notebook

**Solução**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Problemas com o Git

**Problema**: Não é possível obter as alterações mais recentes — existem conflitos de integração

**Solução**:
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

### Integração com o VS Code

**Problema**: Os notebooks Jupyter não abrem no VS Code

**Solução**:
1. Instale a extensão Python no VS Code
2. Instale a extensão Jupyter no VS Code
3. Selecione o interpretador Python correto: `Ctrl+Shift+P` → «Python: Select Interpreter»
4. Reinicie o VS Code

---

## Recursos adicionais

- **Discussões no Discord**: [Faça perguntas e partilhe soluções no canal #ml-for-beginners](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Módulos ML for Beginners](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Tutoriais em vídeo**: [Lista de reprodução do YouTube](https://aka.ms/ml-beginners-videos)
- **Registo de issues**: [Comunique erros](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Continua a ter problemas?

Se já experimentou as soluções acima e continua a ter problemas:

1. **Pesquise issues existentes**: [Issues do GitHub](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Consulte as discussões no Discord**: [Discussões no Discord](https://aka.ms/foundry/discord)
3. **Abra uma nova issue**: Inclua:
   - O seu sistema operativo e a respetiva versão
   - Versão do Python/versão do R
   - Mensagem de erro (rastreamento completo da pilha)
   - Passos para reproduzir o problema
   - O que já experimentou

Estamos aqui para ajudar! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->