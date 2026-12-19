# AGENTS.md

Instrukcje dla agentów programistycznych pracujących w **Machine Learning for Beginners**. Wprowadzenie dla ludzi znajdziesz w [README.md](README.md). Zasady dla współpracowników opisano w [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) oraz [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Nie wolno modyfikować tłumaczeń

`translations/`, `translated_images/` ani żadnego zagnieżdżonego folderu o nazwie `translations` ani `translated_images` są automatycznie generowane przez Co-op Translator.

- Nigdy nie edytuj, nie sprawdzaj składni, nie uruchamiaj, nie weryfikuj, nie sprawdzaj linków, nie zmieniaj nazw, nie przenoś ani nie usuwaj plików w tych ścieżkach.
- Nigdy nie tłumacz treści ręcznie. Edytuj wyłącznie źródło angielskie; proces tłumaczenia zajmie się resztą.
- Nie uwzględniaj tych ścieżek w żadnym dodawanym skrypcie, wyszukiwaniu, filtrze ścieżek przepływu pracy ani raporcie.
- Należy poprosić o usunięcie ręcznie zmienionych plików tłumaczeń z pull requesta.
- Ta zasada dotyczy również zagnieżdżonych folderów używanych przez aplikacje, w tym `quiz-app/src/assets/translations/`. Nie sprawdzaj ani nie uruchamiaj poleceń odczytujących pliki w tych folderach; traktuj je jako niedostępne i zgłoś, jeśli uniemożliwia to wykonanie żądanej kontroli.

## Przegląd projektu

Bezpłatny, 12-tygodniowy kurs klasycznego uczenia maszynowego dla początkujących, obejmujący 26 lekcji. Każda lekcja wykorzystuje prawdziwe dane z kultur z całego świata, dlatego zachowaj motyw „podróży dookoła świata”, kolejność lekcji i przyjazny ton.

| Folder | Temat |
| --- | --- |
| `1-Introduction/` | Podstawy uczenia maszynowego, historia, sprawiedliwość, techniki |
| `2-Regression/` | Regresja w Pythonie i R |
| `3-Web-App/` | Aplikacja Flask udostępniająca model zapisany w formacie pickle |
| `4-Classification/` | Klasyfikatory oraz aplikacja ONNX w `4-Applied/` |
| `5-Clustering/` | Klastrowanie |
| `6-NLP/` | Przetwarzanie języka naturalnego |
| `7-TimeSeries/` | Prognozowanie za pomocą ARIMA i SVR |
| `8-Reinforcement/` | Q-learning i Gymnasium |
| `9-Real-World/` | Zastosowania i odpowiedzialna sztuczna inteligencja |
| `quiz-app/` | Aplikacja quizowa Vue 3 i Vite (52 quizy) |
| `index.html` | Witryna Docsify (bez etapu budowania) |

Folder lekcji zazwyczaj zawiera `README.md`, `notebook.ipynb`, `solution/` (notatnik Pythona i `solution/R/*.rmd`), `assignment.md` oraz `images/`. Zachowaj scikit-learn jako główną bibliotekę. Uczenie głębokie należy do AI-for-Beginners, a nie do tego projektu.

## Polecenia konfiguracji

Pobierz wyłącznie angielskie źródła (płytkie pobranie, uruchom raz po sklonowaniu):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Środowisko Pythona (Python 3.11 lub nowszy):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Środowisko R (otwórz pliki `.rmd` w RStudio lub VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Aplikacja quizowa (Node.js 22.12 lub nowszy). Zgodnie z wykluczeniem tłumaczeń nie uruchamiaj aplikacji ani testów quizu/budowania: ładują one zagnieżdżony folder `quiz-app/src/assets/translations/` . CI instaluje zależności i sprawdza składnię wyłącznie plików źródłowych niebędących tłumaczeniami.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Witryna Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Eksport do PDF (Node.js 22 lub nowszy oraz Google Chrome albo Microsoft Edge). `export-pdf.mjs` przekształca lekcje wymienione w `docs/_sidebar.md` w `pdf/readme.pdf`. Nigdy nie odczytuje, nie łączy ani nie żąda folderów z tłumaczeniami; przeglądarka może wczytywać wyłącznie lokalne obrazy angielskie. Kod HTML lekcji jest analizowany i oczyszczany ze skryptów oraz innej aktywnej zawartości, a strona jest renderowana z wyłączonym JavaScriptem. Ustaw `PDF_BROWSER_PATH` aby użyć innej przeglądarki opartej na Chromium. `pdf/readme.pdf` to opublikowana kopia, więc nie zatwierdzaj ponownie wygenerowanego pliku PDF zawierającego niezwiązane zmiany.

```bash
npm ci
npm run convert
```

Codespaces i kontenery deweloperskie: otwórz repozytorium w Codespace. `.devcontainer/` udostępnia Pythona i Node. Po uruchomieniu wykonaj powyższe polecenia dla Pythona.

## Polecenia budowania i testowania

Przed zakończeniem uruchom polecenia odpowiednie dla wprowadzonych zmian. CI używa tych samych poleceń.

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

- **Lekcje R:** zainstaluj pakiety z `r-packages.txt` za pomocą `pak`, a następnie wyrenderuj jeden z nich przy użyciu `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Linki:** `lychee` sprawdza angielskie pliki Markdown. Przepływ pracy w `.github/workflows/validate-content.yml` pokazuje dokładne argumenty i wykluczenia. Napraw lub zastąp niedziałające linki. Dodaj dokładny adres URL do `.lycheeignore` dopiero po potwierdzeniu, że strona działa, ale blokuje automatyczne sprawdzanie. Ogranicz każdy wyjątek do konkretnej strony, aby nadal sprawdzane były inne strony w tej samej domenie.
- **Pominięcia notatników:** `.github/scripts/run_notebooks.py` zawiera listę przykładów, których nie można uruchomić bez nadzoru, ponieważ są materiałami początkowymi albo wymagają zewnętrznych zbiorów danych lub pakietów. Błędy w każdym wykonanym bloku notatnika powodują niepowodzenie walidacji; usuń pominięcie, gdy spełniony zostanie wymagany warunek. Tabela `LONG_RUNNING` podaje rozwiązanie Gymnasium, którego trenowanie trwa około 5–7 minut, oraz dłuższy limit czasu dla każdej komórki.

## Konwencje dotyczące stylu kodu i treści

- Pisz kod Pythona zgodnie z PEP 8, używając czytelnych nazw i krótkich komentarzy przy trudniejszych krokach.
- Korzystaj z aktualnych interfejsów API: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` zamiast `append`, przypisanie zamiast `inplace=True`, `gymnasium` zamiast `gym`, a także unikaj usuniętych aliasów NumPy, takich jak `np.float` lub `np.int`.
- Notatniki: wyczyść lub ponownie wykonaj komórki wyjściowe, aby nie zawierały śladów stosu ani ostrzeżeń o wycofaniu z użycia. Ustaw `random_state` dla wszystkiego, co wykorzystuje element losowy, aby wyniki można było odtworzyć. Nigdy nie zapisuj sekretów, tokenów ani prywatnych ścieżek.
- Pisz w sposób przyjazny, zachęcający i zrozumiały dla początkujących. Wyjaśniaj każde pojęcie przy pierwszym użyciu, a kod rozwijaj od prostego do złożonego.
- Zachowaj strukturę lekcji: README, notatnik, rozwiązanie, zadanie i quizy. Nie zmieniaj numerów lekcji, identyfikatorów quizów, nazw zbiorów danych ani linków. Jeśli musisz coś zmienić, zaktualizuj wszystkie odwołania w języku angielskim.
- Dostępność: używaj znaczącego tekstu alternatywnego i opisowych tekstów linków (nigdy „tutaj”), a poziomy nagłówków stosuj po kolei.
- Fragmenty kodu w README muszą być identyczne z opisanym przez nie kodem w notatniku lub rozwiązaniu.

## Zależności i bezpieczeństwo

- Pakiety Pythona są w `requirements.txt` (dla osób uczących się), `requirements-dev.txt` (dla opiekunów), a także `requirements-onnx.txt` (opcjonalna zależność ONNX Runtime do testu dymnego). Lekcja Flask zawiera też `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Pakiety Node znajdują się w `package.json` (katalogu głównym i służą do eksportu PDF: `marked`, `parse5`, który analizuje kod HTML lekcji, aby można było usunąć aktywną zawartość, oraz `playwright-core`, który steruje zainstalowaną przeglądarką i niczego nie pobiera) oraz `quiz-app/package.json`, każdy z nich ma `package-lock.json`. Pliki blokad muszą używać publicznych adresów URL rejestrów.
- Sprawdzaj aktualne wersje w PyPI, npm i informacjach o wydaniach projektu w chwili pracy. Nie polegaj na wersjach zapamiętanych z przeszłości; przy zmianie minimalnej wersji lub przypiętej wersji podaj źródło.
- Aktualizuj po jednym motywie naraz, uruchamiaj odpowiednie powyższe polecenia i dbaj, by `npm audit` nie zawierał poważnych ani krytycznych problemów.
- Nigdy nie zatwierdzaj sekretów, kluczy API, tokenów ani prywatnych adresów URL.
- Przepływy pracy używają `permissions: contents: read` chyba że zadanie wymaga więcej; przypinaj akcje do pełnego SHA commita, podając wersję w komentarzu.
- Dependabot co tydzień otwiera zgrupowane aktualizacje dla pip, npm, devcontainers, Docker i GitHub Actions (`.github/dependabot.yml`). Scalaj pull request Dependabota tylko wtedy, gdy kontrole przechodzą pomyślnie, a zmiana jest aktualizacją podrzędną lub poprawkową. Główne aktualizacje zgłaszaj opiekunowi.
- Pickle nie jest bezpieczny w przypadku niezaufanych plików. Wczytuj wyłącznie modele wytrenowane samodzielnie, a aplikacje internetowe traktuj jako lokalne demonstracje edukacyjne.

## Instrukcje dotyczące pull requestów

- Utwórz gałąź na podstawie `main` i nadaj jej krótką nazwę, na przykład `fix/regression-lesson-3-typo`. Nigdy nie wymuszaj wypychania zmian do `main` ani nie omijaj ochrony gałęzi.
- Format tytułu: `[Section] Brief description`, na przykład `[Regression] Fix typo in lesson 5`.
- Każdy pull request powinien być niewielki i dotyczyć jednego zagadnienia.
- W opisie napisz, co i dlaczego zostało zmienione. Łącz zgłoszenia za pomocą `Fixes #123`. Wymień współtwórców, na których pracy się opierasz.
- Zanim otworzysz pull request: uruchom odpowiednie powyższe polecenia, sprawdź, czy linki i obrazy działają, i upewnij się, że nie zmieniono żadnej ścieżki tłumaczeń.
- Podpisz umowę Microsoft Contributor License Agreement i przestrzegaj [Kodeksu postępowania](CODE_OF_CONDUCT.md).
- Zmiany w `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` oraz `CONTRIBUTING.md` wymagają sprawdzenia przez opiekuna projektu.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->