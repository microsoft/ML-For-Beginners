# Wzmacnianie zabezpieczeń wygenerowanego HTML lekcji R

Pliki znajdujące się w repozytorium `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
i `lesson_12.html` osadzają Bootstrap 3.3.5 i jQuery UI 1.11.4 (lekcje 1–2) lub
1.13.2 (lekcje 4, 11–12). Są to lokalne, ukierunkowane poprawki dostawcy, a nie
aktualizacja biblioteki upstream. Zachowano istniejące informacje licencyjne.

Po wygenerowaniu dowolnego z powiązanych z nimi `.Rmd` plików `rmarkdown::render`, uruchom
następujące polecenia z katalogu głównego repozytorium (Node.js 18 lub nowszy):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Polecenie przetwarza pięć jawnie wskazanych ścieżek wymienionych w skrypcie. Zachowuje
znaki końca wiersza, zawartość lekcji, style, nawigację i osadzony ładunek pobierania
źródła. Wielokrotne uruchomienie nie powoduje zmian. Przed zapisem sprawdza każde wejście,
odrzuca nieoczekiwany kod Bootstrap lub brakujące/zduplikowane wzorce poprawek UI,
i kończy się błędem, zamiast po cichu pomijać zmieniony pakiet dostawcy.
Gdy narzędzia renderujące zmienią te pakiety, sprawdź nowy kod przed zaktualizowaniem
oczekiwanej sumy kontrolnej lub wzorców poprawek. Odcisk SHA-256 Bootstrap jest sprawdzany
po normalizacji CRLF do LF, więc działają zarówno końce wierszy renderowania, jak i kopii roboczej.

## Lokalna polityka poprawek

- Karty UI poprzedzają ukośniki odwrotne znakami ucieczki **przed** znakami interpunkcyjnymi. Grupowanie przycisków radiowych starszego UI
  porównuje nazwy DOM dosłownie, zamiast interpolować je do selektorów,
  zachowując dotychczasowy zakres z formularzem i bez formularza.
- Cele alert, carousel, collapse, dropdown, modal i tab Bootstrapa używają
  wyszukiwania wyłącznie selektorowego zamiast tworzenia ciągów jQuery obsługujących HTML.
  Karty nadal akceptują istniejące cele DOM/jQuery.
- Viewporty tooltipów/i popoverów oraz cele affix traktują ciągi znaków jako selektory, zachowując
  cele DOM, jQuery i domyślne window. Wywołania zwrotne viewportu nadal są wykonywane
  raz z pierwotnym kontekstem i argumentem; wyniki będące ciągami używają również
  wyszukiwania wyłącznie selektorowego.
- Starsze pozycjonowanie UI traktuje ciągi `of` jako selektory, zgodnie z nowszą dołączoną wersją UI. Obie wersje UI używają również wyszukiwania wyłącznie selektorowego dla
  ciągów
  kontenerów, zachowując elementy, window i document `within` kontenery. Starsze pozycjonowanie używa zerowych przesunięć dla kontenerów window
  i document/, unikając wywołania jQuery wymagającego elementu
  dla tych obiektów. `offset()` Tytuły tooltipów i tytuły popoverów
- oraz ich treść są/wyłącznie tekstem **także w przypadku wartości**, z atrybutów DOM lub funkcji zwrotnych, nawet gdy podano
  lub `html: true` . Znaczniki są wyświetlane dosłownie. Zachowano domyślne tworzenie szablonów tooltipów `data-html="true"`
  i popoverów/Bootstrapa; niestandardowe szablony nadal są zaufanym kodem.
  Są to zmiany wzmacniające ochronę w głąb, dotyczące siedmiu ustaleń o niepełnym escapowaniu i trzydziestu

ustaleń wysokiego stopnia ważności dotyczących obsługi DOM przez Bootstrap, a także dwunastu ustaleń średniego stopnia ważności
dotyczących viewportu, affix i starszego pozycjonowania. Zabezpieczono również powiązaną obsługę
kontenerów. Nie potwierdzono żadnej ścieżki wejścia kontrolowanej przez atakującego `within`
w tych statycznych stronach. Obsługa współczesnego UI, która była już zabezpieczona,
oraz `of` nawigacja lokalizacyjna oparta wyłącznie na fragmentach pozostają bez zmian; osiem alertów wydaje się
fałszywie dodatnich, a nie powodem do usuwania kodu ochronnego. Przejście tych kontroli
nie oznacza rozwiązania alertów CodeQL; uruchom ponownie CodeQL, aby potwierdzić
to osobno. To polecenie nie odrzuca żadnych alertów.
Walidacja

## Testy Node.js niewymagające zależności sprawdzają składnię rzeczywistego wbudowanego JavaScriptu, porównują

zawartość spoza dostawcy z Git
, a także sprawdzają ponowne zastosowanie i odrzucenie `HEAD`nieoczekiwanego wejścia. Przy zainstalowanej przeglądarce Chrome lub Edge uruchamiają również
rzeczywiste **osadzone skrypty dostawcy
w Chromium w trybie headless: niebezpieczne ciągi, dosłowne** selektory
nazw przycisków radiowych, zwykłą nawigację do celu, pływający spis treści,/politykę tekstową tooltipów
i popoverów, wywołania zwrotne viewportu, opcje affix, cele pozycjonowania/i
kontenery, ładunek nazwy pliku pobieranego źródła/. Testy wykrywają standardowe instalacje Chrome w systemie Windows/i Edge albo używają ścieżki pliku wykonywalnego

podanej w/. Testy przeglądarkowe są jawnie pomijane, jeśli nie znaleziono żadnej; pominięcie
nie jest walidacją w przeglądarce. Szkielety testowe przeglądarki i odizolowane profile są `R_HTML_BROWSER`tworzone w
i usuwane później. Program uruchamiający wymaga
ukończenia raportu przeglądarki w ciągu 40 sekund i kończy tylko procesy używające `.github\tests` jego odizolowanego profilu, dzięki czemu działające w tle procesy obsługi awarii przeglądarki
nie mogą powodować nieskończonego oczekiwania testu.
Ten zestaw nie uruchamia R, renderowania R Markdown ani CodeQL./Ten zestaw testów nie uruchamia
R, renderowania R Markdown ani CodeQL.
.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->