# Utwardzanie wygenerowanego HTML lekcji R

Pliki znajdujące się w repozytorium `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
oraz `lesson_12.html` zawierają Bootstrap 3.3.5 i jQuery UI 1.11.4 (lekcje 1–2) lub
1.13.2 (lekcje 4, 11–12). Są to lokalne, ukierunkowane poprawki dostawcy, a nie
aktualizacja biblioteki źródłowej. Zachowano istniejące informacje licencyjne.

Po wygenerowaniu dowolnego z powiązanych `.Rmd` plików za pomocą `rmarkdown::render`, uruchom
następujące polecenia z katalogu głównego repozytorium (Node.js w wersji 18 lub nowszej):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Polecenie przetwarza pięć jawnie wskazanych ścieżek wymienionych w skrypcie. Zachowuje
zakończenia wierszy, zawartość lekcji, style, nawigację i osadzony ładunek
źródła do pobrania. Ponowne zastosowanie nie wprowadza zmian. Polecenie sprawdza każde wejście przed
zapisem, odrzuca nieoczekiwany kod Bootstrap lub brakujące/zduplikowane wzorce poprawek UI,
i kończy się niepowodzeniem, zamiast po cichu pomijać zmieniony pakiet dostawcy.
Gdy narzędzia renderujące zmienią te pakiety, sprawdź ich nowy kod przed aktualizacją
oczekiwanego skrótu lub wzorców poprawek. Odcisk SHA-256 Bootstrap jest sprawdzany
po normalizacji CRLF do LF, więc działają zarówno zakończenia wierszy podczas renderowania, jak i w kopii roboczej.

## Zasady lokalnych poprawek

- Karty UI stosują znaki ucieczki dla ukośników odwrotnych **przed** znakami interpunkcyjnymi. Grupowanie radiowe w starszym UI
  porównuje nazwy DOM dosłownie, zamiast wstawiać je do selektorów,
  zachowując dotychczasowy zakres formularzy i elementów poza formularzami.
- Cele alertów, karuzeli, zwijania, menu rozwijanego, okna modalnego i kart Bootstrap wykorzystują
  wyszukiwanie wyłącznie za pomocą selektorów zamiast konstruowania ciągów jQuery interpretowanych jako HTML.
  Karty nadal akceptują istniejące cele DOM/jQuery.
- Podpowiedzi/i widoki popoverów oraz cele affix traktują ciągi znaków jako selektory, zachowując jednocześnie
  cele DOM, jQuery i domyślne cele window. Wywołania zwrotne widoku nadal uruchamiają się
  raz z pierwotnym kontekstem i argumentem; wyniki w postaci ciągów znaków są również wyszukiwane wyłącznie za pomocą selektorów
  — także w tym przypadku.
- Pozycjonowanie w starszym UI traktuje cele będące ciągami znaków `of` jako selektory, tak jak nowsza dołączona wersja UI. Obie wersje UI używają również wyszukiwania wyłącznie za pomocą selektorów dla
  kontenerów będących ciągami znaków, zachowując obsługę elementów, window i document
  kontenerów. Starsze pozycjonowanie używa zerowych przesunięć dla kontenerów window `within` i document
  kontenerów, unikając wywołania jQuery przeznaczonego wyłącznie dla elementów/na tych obiektach.
  wywołania dotyczącego tych obiektów. `offset()` na tych obiektach.
- Tytuły podpowiedzi i tytuły popoverów oraz ich/treść są **wyłącznie tekstem,**, w tym wartości
  z atrybutów DOM lub funkcji zwrotnych, nawet gdy podano `html: true` lub `data-html="true"`
  . Znaczniki są wyświetlane dosłownie. Zachowano domyślną konstrukcję szablonu podpowiedzi Bootstrap, a niestandardowe szablony nadal są zaufanym kodem./i popovera
  Konstrukcja szablonu pozostaje niezmieniona; niestandardowe szablony nadal są zaufanym kodem.

Są to zmiany zwiększające ochronę w głąb przed siedmioma przypadkami niepełnego escapowania i trzydziestoma
poważnymi lukami w obsłudze DOM przez Bootstrap, a także dwunastoma lukami o średnim poziomie powagi dotyczącymi
widoków, affix i starszego pozycjonowania. Zabezpieczono również ściśle powiązaną `within`
obsługę kontenerów. W tych statycznych stronach nie potwierdzono żadnej ścieżki wejściowej kontrolowanej przez atakującego.
Nie zmieniono obsługi nowoczesnego UI, która była już zabezpieczona, ani `of` nawigacji
wykorzystującej wyłącznie fragmenty adresu; osiem powiązanych alertów wygląda na
fałszywe alarmy, a nie powód do usuwania kodu ochronnego. Pomyślne przejście tych kontroli
nie potwierdza rozwiązania alertów CodeQL; uruchom ponownie CodeQL, aby zweryfikować to
osobno. To polecenie nie odrzuca żadnych alertów.

## Walidacja

Testy Node.js niewymagające zależności sprawdzają składnię rzeczywistego wbudowanego kodu JavaScript i porównują
zawartość spoza pakietów dostawcy z Git `HEAD`, a także sprawdzają ponowne zastosowanie i odrzucanie
nieoczekiwanych danych wejściowych. Jeśli zainstalowano Chrome lub Edge, uruchamiają również **rzeczywiste
osadzone skrypty dostawców** w bezgłowym Chromium: niebezpieczne ciągi, dosłowne nazwy
selektorów/dla przycisków radiowych, zwykłą nawigację do celu, pływający spis treści,
politykę tekstową podpowiedzi/i popoverów, wywołania zwrotne widoku, opcje affix, cele pozycjonowania,
kontenery/oraz nazwę pliku do pobrania źródła i jego/ładunek.

Testy wykrywają standardowe instalacje Chrome w systemie Windows/lub Edge albo korzystają ze ścieżki pliku wykonywalnego
w `R_HTML_BROWSER`. Testy w przeglądarce są jawnie pomijane, jeśli nie znaleziono żadnej z nich;
pominięcie nie oznacza walidacji w przeglądarce. Moduły testowe przeglądarki i odizolowane profile są
tworzone w `.github\tests` i usuwane po zakończeniu. Program uruchamiający wymaga
ukończonego raportu przeglądarki w ciągu 40 sekund i kończy tylko procesy korzystające z
jej odizolowanego profilu, dzięki czemu działające w tle procesy obsługi awarii przeglądarki/nie mogą sprawić, że
test będzie czekać bez końca. Ten zestaw nie uruchamia R, renderowania R Markdown ani
CodeQL.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->