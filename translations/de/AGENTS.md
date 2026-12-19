# AGENTS.md

Anweisungen für Coding-Agenten, die an **Machine Learning for Beginners**. Die Einführung für Menschen finden Sie in [README.md](README.md). Regeln für Menschen finden Sie in [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) und [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Übersetzungen sind tabu

`translations/`, `translated_images/` und jeder verschachtelte Ordner mit dem Namen `translations` oder `translated_images` werden automatisch von Co-op Translator generiert.

- Dateien in diesen Pfaden niemals bearbeiten, linten, ausführen, validieren, auf Links prüfen, umbenennen, verschieben oder löschen.
- Inhalte niemals manuell übersetzen. Bearbeiten Sie nur die englische Quelle; die Übersetzungspipeline übernimmt sie.
- Diese Pfade aus allen Skripten, Suchvorgängen, Workflow-Pfadfiltern und Berichten heraushalten, die Sie hinzufügen.
- Bei einem Pull Request, der übersetzte Dateien manuell bearbeitet, darum bitten, diese Änderungen zu entfernen.
- Diese Regel gilt auch für verschachtelte Ordner, die von Anwendungen verwendet werden, darunter `quiz-app/src/assets/translations/`. Keine Dateien in diesen Ordnern inspizieren oder Befehle ausführen, die Dateien daraus lesen; diese Ordner als nicht verfügbar behandeln und melden, wenn dadurch eine angeforderte Prüfung verhindert wird.

## Projektübersicht

Ein kostenloser 12-wöchiger Kurs mit 26 Lektionen zu klassischem maschinellem Lernen für Anfänger. In jeder Lektion werden echte Daten aus Kulturen auf der ganzen Welt verwendet. Behalten Sie daher das Thema „Reise um die Welt“, die Reihenfolge der Lektionen und den freundlichen Ton bei.

| Ordner | Thema |
| --- | --- |
| `1-Introduction/` | ML-Grundlagen, Geschichte, Fairness, Techniken |
| `2-Regression/` | Regression mit Python und R |
| `3-Web-App/` | Flask-App, die ein serialisiertes Modell bereitstellt |
| `4-Classification/` | Klassifikatoren sowie die ONNX-App in `4-Applied/` |
| `5-Clustering/` | Clustering |
| `6-NLP/` | Verarbeitung natürlicher Sprache |
| `7-TimeSeries/` | Prognosen mit ARIMA und SVR |
| `8-Reinforcement/` | Q-Learning und Gymnasium |
| `9-Real-World/` | Anwendungen und verantwortungsvolle KI |
| `quiz-app/` | Quiz-App mit Vue 3 und Vite (52 Quizze) |
| `index.html` | Docsify-Website (kein Build-Schritt) |

Ein Unterrichtsordner enthält normalerweise `README.md`, `notebook.ipynb`, `solution/` (Python-Notebook und `solution/R/*.rmd`), `assignment.md` und `images/`. scikit-learn bleibt die zentrale Bibliothek. Deep Learning gehört zu AI-for-Beginners, nicht hierher.

## Einrichtungsbefehle

Nur die englische Quelle auschecken (Sparse-Checkout; nach dem Klonen einmal ausführen):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python-Umgebung (Python 3.11 oder neuer):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R-Umgebung (Öffnen Sie die `.rmd` Dateien in RStudio oder VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Quiz-App (Node.js 22.12 oder neuer). Gemäß dem Übersetzungsausschluss die App nicht starten und keine Quiztests ausführen/Build: `quiz-app/src/assets/translations/` Ordner. CI installiert Abhängigkeiten und lintet nur Quelldateien, die nicht zur Übersetzung gehören.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify-Website:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF-Export (Node.js 22 oder neuer sowie Google Chrome oder Microsoft Edge). `export-pdf.mjs` wandelt die in `docs/_sidebar.md` aufgeführten Lektionen um `pdf/readme.pdf`. Dabei werden Übersetzungsordner weder gelesen noch verlinkt oder angefordert, und der Browser lädt möglicherweise nur lokale englische Bilder. Das HTML der Lektionen wird geparst und von Skripten und anderen aktiven Inhalten bereinigt; die Seite wird mit deaktiviertem JavaScript gerendert. Legen Sie `PDF_BROWSER_PATH` fest, um einen anderen Chromium-basierten Browser zu verwenden. `pdf/readme.pdf` ist die veröffentlichte Kopie. Übertragen Sie daher keine neu generierte PDF-Datei mit nicht dazugehörigen Änderungen in das Repository.

```bash
npm ci
npm run convert
```

Codespaces und Dev-Container: Öffnen Sie das Repository in einem Codespace. `.devcontainer/` stellt Python und Node bereit. Führen Sie nach dem Start die obigen Python-Befehle aus.

## Build- und Testbefehle

Führen Sie vor Abschluss die für Ihre Änderung passenden Befehle aus. CI verwendet dieselben Befehle.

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

- **R-Lektionen:** Pakete aus `r-packages.txt` mit `pak`installieren und anschließend eine Lektion mit `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Links:** `lychee` prüft englische Markdown-Dateien. Der Workflow in `.github/workflows/validate-content.yml` zeigt die genauen Argumente und Ausschlüsse. Beheben oder ersetzen Sie ungültige Links. Fügen Sie eine exakte URL zu `.lycheeignore` erst hinzu, wenn Sie bestätigt haben, dass die Seite erreichbar ist, aber automatisierte Prüfungen blockiert. Verankern Sie jede Ausnahme, damit andere Seiten desselben Hosts weiterhin geprüft werden.
- **Ausgelassene Notebooks:** `.github/scripts/run_notebooks.py` führt Beispiele auf, die nicht unbeaufsichtigt ausgeführt werden können, weil sie als Ausgangspunkt dienen oder externe Datensätze oder Pakete benötigen. Fehler in jedem ausgeführten Notebook-Block lassen die Validierung fehlschlagen; entfernen Sie einen Auslassungseintrag, sobald die Voraussetzung erfüllt ist. Die `LONG_RUNNING` Tabelle enthält die Gymnasium-Lösung, deren Training etwa 5 bis 7 Minuten dauert, und legt ein längeres Timeout pro Zelle fest.

## Konventionen für Code-Stil und Inhalte

- Schreiben Sie Python gemäß PEP 8, mit aussagekräftigen Namen und kurzen Kommentaren zu kniffligen Schritten.
- Verwenden Sie aktuelle APIs: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` statt `append`, Zuweisung statt `inplace=True`, `gymnasium` statt `gym`und keine entfernten NumPy-Aliase wie `np.float` oder `np.int`.
- Notebooks: Löschen Sie Ausgaben oder führen Sie sie erneut aus, sodass sie keine Tracebacks oder Deprecation-Warnungen enthalten. Setzen Sie `random_state` für alle zufälligen Vorgänge, damit Ergebnisse reproduzierbar sind. Speichern Sie niemals Geheimnisse, Tokens oder persönliche Pfade.
- Schreiben Sie anfängerfreundlich, einladend und ermutigend. Erklären Sie jeden Begriff bei seinem ersten Auftreten und entwickeln Sie den Code schrittweise von einfach zu komplex.
- Behalten Sie die Struktur der Lektionen bei: README, Notebook, Lösung, Aufgabe und Quizze. Lektionnummern, Quiz-IDs, Datensatznamen und Links müssen unverändert bleiben. Wenn Sie etwas umbenennen müssen, aktualisieren Sie alle englischen Verweise.
- Barrierefreiheit: aussagekräftige Alternativtexte, beschreibende Linktexte (niemals „hier“)und Überschriftenebenen in der richtigen Reihenfolge.
- Halten Sie Codeausschnitte in der README mit dem beschriebenen Code im Notebook oder in der Lösung identisch.

## Abhängigkeiten und Sicherheit

- Python-Pakete befinden sich in `requirements.txt` (für Lernende), `requirements-dev.txt` (für Betreuende), und `requirements-onnx.txt` (die optionale Abhängigkeit für den ONNX-Runtime-Rauchtest). Die Flask-Lektion verfügt außerdem über `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node-Pakete befinden sich in `package.json` (im Stammverzeichnis für den PDF-Export: `marked`, `parse5`, das HTML der Lektionen parst, damit aktive Inhalte entfernt werden können, und `playwright-core`, das einen installierten Browser steuert und nichts herunterlädt) und `quiz-app/package.json`, jeweils mit einem `package-lock.json`. Sperrdateien müssen öffentliche Registry-URLs verwenden.
- Ermitteln Sie zur Laufzeit aktuelle Versionen auf PyPI, npm und in den Versionshinweisen des Projekts. Verlassen Sie sich nicht auf erinnerte Versionsnummern und geben Sie die Quelle an, wenn Sie eine Mindestversion oder feste Version ändern.
- Aktualisieren Sie jeweils nur ein Thema, führen Sie die passenden Befehle oben aus und halten Sie `npm audit` frei von schwerwiegenden und kritischen Befunden.
- Übertragen Sie niemals Geheimnisse, API-Schlüssel, Tokens oder private URLs in das Repository.
- Workflows verwenden `permissions: contents: read` sofern ein Job nicht mehr benötigt, und pinnen Aktionen auf eine vollständige Commit-SHA; geben Sie die Version in einem Kommentar an.
- Dependabot erstellt wöchentliche, gruppierte Updates für pip, npm, Dev-Container, Docker und GitHub Actions (`.github/dependabot.yml`). Führen Sie einen Dependabot-Pull-Request nur zusammen, wenn alle Prüfungen erfolgreich sind und es sich um ein Minor- oder Patch-Update handelt. Weisen Sie bei Major-Updates eine betreuende Person darauf hin.
- Pickle ist für nicht vertrauenswürdige Dateien nicht sicher. Laden Sie nur selbst trainierte Modelle und verwenden Sie die Web-Apps ausschließlich als lokale Lerndemos.

## Anweisungen für Pull Requests

- Erstellen Sie einen Branch aus `main` mit einem kurzen Namen wie `fix/regression-lesson-3-typo`. Führen Sie niemals einen Force-Push auf `main` aus und umgehen Sie keinen Branch-Schutz.
- Titelformat: `[Section] Brief description`, zum Beispiel `[Regression] Fix typo in lesson 5`.
- Halten Sie jeden Pull Request klein und auf ein Thema beschränkt.
- Geben Sie in der Beschreibung an, was geändert wurde und warum. Verlinken Sie Issues mit `Fixes #123`. Nennen Sie Mitwirkende, auf deren Arbeit Sie aufbauen.
- Vor dem Eröffnen: Führen Sie die relevanten Befehle oben aus, prüfen Sie, ob Links und Bilder funktionieren, und bestätigen Sie, dass keine Übersetzungspfade geändert wurden.
- Unterzeichnen Sie die Microsoft Contributor License Agreement und halten Sie sich an den [Verhaltenskodex](CODE_OF_CONDUCT.md).
- Änderungen an `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` und `CONTRIBUTING.md` müssen von einer betreuenden Person geprüft werden.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->