# AGENTS.md

Instrucțiuni pentru agenții de programare care lucrează în **Machine Learning for Beginners**. Pentru introducerea destinată oamenilor, citește [README.md](README.md). Regulile pentru oameni se găsesc în [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) și [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Traducerile nu se modifică

`translations/`, `translated_images/` și orice dosar imbricat numit `translations` sau `translated_images` sunt generate automat de Co-op Translator.

- Nu edita, nu verifica stilul, nu executa, nu valida, nu verifica linkuri, nu redenumi, nu muta și nu șterge niciodată fișiere din aceste căi.
- Nu traduce niciodată conținutul manual. Editează doar sursa în engleză; fluxul de traducere o preia.
- Exclude aceste căi din toate scripturile, căutările, filtrele de căi ale fluxurilor de lucru și rapoartele pe care le adaugi.
- Cere ca o solicitare de extragere care modifică manual fișiere traduse să le elimine.
- Această regulă se aplică și dosarelor imbricate folosite de aplicații, inclusiv `quiz-app/src/assets/translations/`. Nu inspecta și nu executa comenzi care citesc fișiere din aceste dosare; consideră-le indisponibile și menționează dacă acest lucru împiedică o verificare solicitată.

## Prezentarea proiectului

Un curs gratuit de 12 săptămâni, cu 26 de lecții, despre învățarea automată clasică, pentru începători. Fiecare lecție folosește date reale din culturi din întreaga lume, așadar păstrează tema „călătoriei în jurul lumii”, ordinea lecțiilor și tonul prietenos.

| Dosar | Subiect |
| --- | --- |
| `1-Introduction/` | Noțiuni de bază despre ML, istorie, echitate, tehnici |
| `2-Regression/` | Regresie cu Python și R |
| `3-Web-App/` | Aplicație Flask care servește un model serializat cu pickle |
| `4-Classification/` | Clasificatoare, plus aplicația ONNX din `4-Applied/` |
| `5-Clustering/` | Grupare |
| `6-NLP/` | Procesarea limbajului natural |
| `7-TimeSeries/` | Prognoză cu ARIMA și SVR |
| `8-Reinforcement/` | Învățare Q și Gymnasium |
| `9-Real-World/` | Aplicații și IA responsabilă |
| `quiz-app/` | Aplicație de chestionare cu Vue 3 și Vite (52 de chestionare) |
| `index.html` | Site Docsify (fără etapă de compilare) |

Un dosar de lecție conține de obicei `README.md`, `notebook.ipynb`, `solution/` (un notebook Python și `solution/R/*.rmd`), `assignment.md` și `images/`. Păstrează scikit-learn ca bibliotecă principală. Învățarea profundă aparține proiectului AI-for-Beginners, nu acestuia.

## Comenzi de configurare

Obține doar sursa în engleză (checkout parțial, execută o singură dată după clonare):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Mediu Python (Python 3.11 sau o versiune mai nouă):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Mediu R (deschide fișierele `.rmd` în RStudio sau VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Aplicația de chestionare (Node.js 22.12 sau o versiune mai nouă). Conform excluderii traducerilor, nu porni aplicația și nu executa testele chestionarelor/compilare: acestea încarcă dosarul imbricat `quiz-app/src/assets/translations/` . CI instalează dependențele și verifică stilul doar pentru fișierele sursă care nu țin de traduceri.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Site Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Export PDF (Node.js 22 sau o versiune mai nouă, plus Google Chrome sau Microsoft Edge). `export-pdf.mjs` transformă lecțiile enumerate în `docs/_sidebar.md` în `pdf/readme.pdf`. Nu citește, nu accesează prin linkuri și nu solicită niciodată dosare de traduceri, iar browserul poate încărca doar imagini locale în engleză. Codul HTML al lecțiilor este analizat și curățat de scripturi și alt conținut activ, iar pagina este redată cu JavaScript dezactivat. Setează `PDF_BROWSER_PATH` pentru a folosi un alt browser bazat pe Chromium. `pdf/readme.pdf` este copia publicată, așadar nu trimite un PDF regenerat cu modificări fără legătură.

```bash
npm ci
npm run convert
```

Codespaces și containere de dezvoltare: deschide depozitul într-un Codespace. `.devcontainer/` oferă Python și Node. Execută comenzile Python de mai sus după pornire.

## Comenzi de compilare și testare

Înainte de a termina, execută comenzile relevante pentru modificarea ta. CI folosește aceleași comenzi.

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

- **Lecții R:** instalează pachetele din `r-packages.txt` cu `pak`, apoi generează unul cu `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Linkuri:** `lychee` verifică Markdown-ul în engleză. Fluxul de lucru din `.github/workflows/validate-content.yml` afișează argumentele și excluderile exacte. Repară sau înlocuiește linkurile inactive. Adaugă un URL exact la `.lycheeignore` numai după ce confirmi că pagina este disponibilă, dar blochează verificatoarele automate. Adaugă un fragment de ancoră fiecărei excepții, astfel încât celelalte pagini de pe aceeași gazdă să fie în continuare verificate.
- **Excluderi pentru notebookuri:** `.github/scripts/run_notebooks.py` enumeră exemplele care nu pot fi executate fără intervenție, deoarece sunt puncte de pornire sau necesită seturi de date ori pachete externe. Erorile din orice bloc de notebook executat invalidează verificarea; elimină o excludere când cerința preliminară este îndeplinită. Tabelul său `LONG_RUNNING` indică soluția Gymnasium, care necesită aproximativ 5–7 minute de antrenare, un timeout mai lung pentru fiecare celulă.

## Convenții privind stilul codului și conținutul

- Scrie cod Python conform PEP 8, cu nume clare și comentarii scurte pentru pașii dificili.
- Folosește API-urile actuale: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` în loc de `append`, atribuire în loc de `inplace=True`, `gymnasium` în loc de `gym`, și fără aliasuri NumPy eliminate, precum `np.float` sau `np.int`.
- Notebookuri: șterge rezultatele sau execută din nou celulele, astfel încât să nu conțină urme de stivă ori avertismente de depreciere. Setează `random_state` pentru orice element aleatoriu, astfel încât rezultatele să poată fi reproduse. Nu stoca niciodată secrete, tokenuri sau căi personale.
- Scriere: prietenoasă și încurajatoare pentru începători. Definește fiecare termen la prima apariție și dezvoltă codul de la simplu la complex.
- Păstrează structura lecțiilor: README, notebook, soluție, temă și chestionare. Păstrează neschimbate numerele lecțiilor, ID-urile chestionarelor, numele seturilor de date și linkurile. Dacă trebuie să redenumești ceva, actualizează toate referințele în engleză.
- Accesibilitate: text alternativ relevant, text descriptiv pentru linkuri (niciodată „aici”), iar nivelurile titlurilor să fie în ordine.
- Păstrează fragmentele de cod din README identice cu codul din notebookul sau soluția pe care o descriu.

## Dependențe și securitate

- Pachetele Python se găsesc în `requirements.txt` (cursanți), `requirements-dev.txt` (responsabili cu întreținerea), și `requirements-onnx.txt` (dependența opțională ONNX Runtime pentru testul de funcționare). Lecția Flask mai are și `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Pachetele Node se găsesc în `package.json` (rădăcină, pentru exportul PDF: `marked`, `parse5`, care analizează HTML-ul lecțiilor pentru a permite eliminarea conținutului activ, și `playwright-core`, care controlează un browser instalat și nu descarcă niciun browser) și `quiz-app/package.json`, fiecare cu o `package-lock.json`. Fișierele de blocare trebuie să folosească URL-uri către registre publice.
- Verifică versiunile actuale pe PyPI, npm și în notele de lansare ale proiectului, la momentul respectiv. Nu te baza pe versiuni reținute din memorie și consemnează sursa atunci când modifici o versiune minimă sau fixată.
- Actualizează câte o temă pe rând, execută comenzile corespunzătoare de mai sus și menține `npm audit` fără constatări de severitate ridicată sau critică.
- Nu include niciodată în commit secrete, chei API, tokenuri sau URL-uri private.
- Fluxurile de lucru folosesc `permissions: contents: read` dacă o sarcină nu necesită mai mult și fixează acțiunile la un SHA complet de commit, menționând versiunea într-un comentariu.
- Dependabot deschide săptămânal actualizări grupate pentru pip, npm, devcontainers, Docker și GitHub Actions (`.github/dependabot.yml`). Integrează o solicitare de extragere Dependabot numai când verificările trec, iar modificarea este minoră sau de corecție. Semnalează actualizările majore unui responsabil cu întreținerea.
- Pickle nu este sigur pentru fișiere de încredere necunoscută. Încarcă numai modele pe care le-ai antrenat tu și păstrează aplicațiile web ca demonstrații locale de învățare.

## Instrucțiuni pentru solicitările de extragere

- Creează o ramură pornind de la `main` cu un nume scurt, precum `fix/regression-lesson-3-typo`. Nu forța niciodată trimiterea modificărilor către `main` și nu ocoli protecția ramurilor.
- Formatul titlului: `[Section] Brief description`, de exemplu `[Regression] Fix typo in lesson 5`.
- Păstrează fiecare solicitare de extragere restrânsă și concentrată pe o singură temă.
- În descriere, spune ce s-a modificat și de ce. Include linkuri către probleme folosind `Fixes #123`. Menționează contribuțiile autorilor pe a căror muncă te bazezi.
- Înainte de a o deschide: execută comenzile relevante de mai sus, verifică dacă linkurile și imaginile funcționează și confirmă că nicio cale de traducere nu s-a modificat.
- Semnează Microsoft Contributor License Agreement și respectă [Codul de conduită](CODE_OF_CONDUCT.md).
- Modificările aduse la `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` și `CONTRIBUTING.md` necesită examinarea unui responsabil uman cu rol de întreținere.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->