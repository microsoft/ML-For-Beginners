# Przegląd kondycji repozytorium

Data przeglądu: **9 grudnia 2026**. Pierwotna baza: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Późniejsze poprawki i walidacje kandydatów oparto na osobno wskazanych gałęziach opisanych poniżej; nie jest to **jedna** czysta certyfikacja po poprawkach obejmująca każdy samouczek.

Przegląd przeprowadzono zgodnie z `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, oraz `TROUBLESHOOTING.md`. Sparse checkout wykluczył wygenerowane pliki `translations/` oraz `translated_images/`. Poprawki dotyczą wyłącznie angielskich źródeł; wygenerowane tłumaczenia programu nauczania trzeba ponownie zsynchronizować za pomocą Co-op Translator. Zachowano istniejących autorów, podziękowania, licencje i symbole zastępcze ćwiczeń dla uczących się.

## 1. Podsumowanie dla kierownictwa

**Ogólna kondycja: 5/10, wstępnie.** To ocena opiekuna repozytorium, a nie statystyczny wynik jakości. Wykonanie, poprawność techniczna, odnośniki, walidacja bezpieczeństwa i automatyzacja utrzymania otrzymują po 1/2: potwierdzono istotne usprawnienia, ale żaden z tych obszarów nie został w pełni zatwierdzony. Wyniku nie należy interpretować jako zgody na wydanie.

Początkowy rejestr wykonań obejmuje **51 notebooków: 20 zaliczyło, 22 nie zaliczyły, a 9 zablokowano z powodu braku R**. Spośród 42 notebooków Python początkowo ukończono 20; puste ćwiczenia uwzględniono w tych surowych liczbach. Późniejsze ukierunkowane ponowne uruchomienia potwierdziły naprawione rozwiązania, przywróconą strukturę materiałów startowych, rzeczywiste predykcje Flask, wnioskowanie ONNX, aplikację quizową i nawigację Docsify. Pomyślny test pustego materiału startowego to jedynie kontrola parsera/i test dymny wykonania, a nie ukończenie lekcji.

Utworzono dziewięć ukierunkowanych PR-ów z poprawkami. GitHub później zgłosił, że wszystkie dziewięć scalono; scalenia te miały miejsce poza poleceniami scalania z tej sesji. Wszystkie 25 wcześniej otwartych PR-ów otrzymały recenzje z kontrolą HEAD; po zakończeniu długich wykonań zaktualizowano dwie recenzje dotyczące działania. Siedem pierwotnych zgłoszeń nadal pozostaje otwartych; poniżej podano ich status i projekty komentarzy.

### 10 najważniejszych pozostałych ryzyk i decyzji

1. **Przeciek danych w ewaluacji:** dane klasyfikacyjne są nadpróbkowane przed podziałem na zbiory treningowy/i testowy w pierwotnym źródle. #1069 zawiera zasadniczą poprawkę; łączna walidacja w Pythonie wraz z #1070 zakończyła się powodzeniem, ale nadal wymaga przeglądu opiekuna repozytorium.
2. **Niepełna kwalifikacja międzyjęzykowa:** dziewięciu notebooków R i dziewięciu źródeł Rmd nie uruchomiono/ani nie wyrenderowano. Zgodności pakietów R i kodu HTML wygenerowanego przez R nie można potwierdzić na podstawie uruchomień Python.
3. **Przestarzałe API wzmacniania uczenia:** #Rozwiązanie Gymnasium z 1087 działa, ale migracja pozostaje otwartym PR-em dotyczącym funkcjonalności i wymaga przeglądu. Średnia nagroda w jednym stochastycznym uruchomieniu wyniosła 190.17; nie dowodzi to, że problem CartPole-v1 został rozwiązany.
4. **Nierozstrzygnięte zaległości w zakresie bezpieczeństwa:** w bazowym stanie było 26 alertów Dependabot i 60 alertów skanowania kodu. Lokalne audyty bez wykrytych problemów wybranych środowisk nie zamykają tych alertów ani nie potwierdzają bezpieczeństwa całego repozytorium.
5. **Wygenerowany kod HTML R:** 57 alertów skanowania kodu dotyczy wygenerowanego kodu HTML R/i zawartości dostawców. Wygeneruj ponownie przy użyciu obsługiwanego łańcucha narzędzi R i ponownie przeskanuj; nie edytuj ręcznie dołączonych/zminimalizowanych bibliotek.
6. **Wymagania wstępne dotyczące danych zewnętrznych:** Rozwiązania dotyczące recenzji hoteli wymagają osobno pobranego zbioru danych Kaggle i plików pochodnych. Nie pominięto wymagań dotyczących uwierzytelniania, licencji ani pobierania zbioru danych.
7. **Semantyka ARIMA:** godzinowa/zgodność tensorów została naprawiona, ale korekty osi horyzontu w README/z #1072 pozostają odrębną decyzją do rozpatrzenia. Nie scalaj dodatkowej tabeli celów w #1065.
8. **Pozostałe zaległości dotyczące odnośników:** 29 unikalnych zewnętrznych adresów docelowych początkowo zwracało 404/410, a 32 nie udało się zweryfikować. Zastąpiono jedenaście wycofanych adresów quizów R, ale pełnego skanowania odnośników nie powtórzono na jednej końcowej, scalonej rewizji.
9. **Niekompletne bramki automatyczne:** obecne przepływy pracy kompilacji nie kwalifikują wszystkich rozwiązań Python/i R, wymagań wstępnych dotyczących zbiorów danych ani odnośników w każdym PR. Automatyczne scalanie w repozytorium jest wyłączone; nie obchodzono tego ograniczenia.
10. **Pochodzenie artefaktów wydania nadal opiera się na artefaktach szablonowych:** połączenie wyjściowe SLSA zostało naprawione, ale przepływ pracy nadal tworzy artefakty zastępcze. Opiekun musi wybrać rzeczywiste elementy wydania albo wycofać nieużywany szablon.

### Środowisko i zakres testów

| Obszar | Zmierzony wynik |
|---|---|
| Python | Odizolowane środowisko Python 3.11.14; wykonywanie źródeł w tymczasowych kopiach |
| Główny testowany stos | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Inne testowane środowiska uruchomieniowe | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / kontener | `Rscript` niedostępny; silnik Linux Dockera niedostępny. Nie potwierdzono kompilacji R 4.x ani devcontainer |
| Integralność quizów | 52 angielskie identyfikatory quizów, 156 pytań, dokładnie jeden klucz odpowiedzi na pytanie |
| Inwentarz odnośników | 1409 wystąpień odnośników; 570 unikalnych zewnętrznych adresów URL: 509 działających, 29 z odpowiedzią HTTP 404/410, 32 zablokowane/niezweryfikowane; cztery rzeczywiście brakujące cele wewnętrzne |
| Docsify | Wyrenderowano wersję 4.13.1; pasek boczny strony głównej zawierał 19 odnośników; nawigacja lekcji regression-tools została wyrenderowana z 15 odnośnikami na pasku bocznym i identyfikatorami quizów 9/10 |
| Przegląd treści | Ukierunkowany przegląd techniczny błędów, API, kolejności ewaluacji, semantyki prognozowania i quizów; nie jest to wyczerpująca, niezależna weryfikacja każdego stwierdzenia w tekście, wykresu ani atrybucji autorstwa |

Zależności/inwentarz importów obejmuje pomocnicze moduły Python i komórki notebooków, plik manifestu wymagań Python, oba manifesty npm/oraz pliki blokad i deklaracje bibliotek R. Podane niżej liczby i przestarzałe API są bardziej wiarygodne niż założenie, że każda zadeklarowana zależność jest niezależnie przypięta lub przetestowana.

## 2. Wyniki dla poszczególnych lekcji

Tabela rozróżnia uruchomione rozwiązanie od materiału startowego zawierającego ćwiczenia. **R zablokowane** oznacza, że nie zakwalifikowano ani notebooka R, ani odpowiadającego mu pliku Rmd. **N/A** oznacza brak odpowiadającego notebooka w tej lekcji, a nie niezależną certyfikację jej treści.

Kolumna niedziałających odnośników zawiera liczbę unikalnych zewnętrznych adresów docelowych zwracających 404/410 w pierwotnym zrzucie w obrębie drzewa danej lekcji. Zero nie wyklucza zablokowanych żądań, stron z miękkim błędem 404, ogólnych odnośników do strony głównej quizu ani brakujących celów wewnętrznych. Wszystkie 26 ocenianych par quizów i plików README angielskich lekcji naprawiono i sprawdzono pod kątem zgodności z aktualnymi tytułami w #1097.

| Lekcja | Uruchomienia (Python/R) | Problemy z poprawnością / Ograniczenia | Przestarzałe API | Niedziałające odnośniki, stan bazowy | Działanie |
|---|---|---|---|---:|---|
| 1. Wprowadzenie do ML | N/A / N/A | Trzy zagadnienia z quizu wymagały precyzyjniejszego sformułowania; nie twierdzono, że całe ML naśladuje mózg | W ukierunkowanym przeglądzie treści nie ustalono żadnych | 0 | #1104 zmienia cztery angielskie ciągi znaków quizu |
| 2. Historia ML | N/A / N/A | Nie ustalono konkretnych usterek technicznych; twierdzenia historyczne nie zostały ponownie zweryfikowane w pełni na podstawie źródeł | N/A | 0 | Naprawiono odnośniki quizu; zachować dalszy przegląd treści |
| 3. Uczciwość | N/A / N/A | Zamienniki zasobów dotyczących odpowiedzialnej AI niezależnie rozwiązano | Wycofane miejsca docelowe zasobów | 0 | #1046 sprawdzono; automatyczne scalanie odrzucone zgodnie z polityką repozytorium |
| 4. Techniki ML | N/A / N/A | Nie ustalono konkretnych usterek; nie jest to pełna certyfikacja poprawności | N/A | 0 | Naprawiono odnośniki quizu |
| 5. Narzędzia regresji | Rozwiązanie zaliczyło; test dymny przywróconego materiału startowego zaliczony / R zablokowane | Pusty materiał startowy musi pozostać ćwiczeniem, a nie skopiowanym rozwiązaniem | Brak problemów blokujących rozwiązanie Python | 1 | #1096 scalono; nadal wymagana walidacja R |
| 6. Dane regresji | Materiał startowy Python/rozwiązanie zaliczyło / R zablokowane | Nie ustalono nowych błędów wykonania | Nie wykryto blokujących problemów z API Python | 0 | Zachować rozróżnienie między wynikiem rozwiązania a ćwiczeniem dla początkujących |
| 7. Regresja liniowa / wielomianowa | Python zaliczył / R zablokowane | Proponowany zamiennik w #1057 wskazuje na sekcję transformacji logarytmicznej | Odnośnik do zasobu, a nie API modelu | 3 | Zamieszczono sugestię dodania odnośnika do kotwicy wielomianowej; #1048 obejmuje kilka odnośników R/i obrazów |
| 8. Regresja logistyczna | Python zaliczył / R zablokowane | Nie ustalono nowych błędów wykonania | Usunięty cel dokumentacji pandas wymaga prawidłowo dopasowanego zamiennika | 1 | Zachować semantykę modelu; dokończyć kwalifikację R/i odnośników |
| 9. Aplikacja internetowa UFO | Rozwiązanie zaliczyło; test dymny materiału startowego zaliczony / N/A | Testy rzeczywistej predykcji/i kolejności cech zaliczone po poprawkach walidacji/i konfiguracji; bez twierdzeń o poprawności | W niezmienionym notebooku treningowym pozostają ostrzeżenia | 0 | #1096 i #1100 scalono |
| 10. Wprowadzenie do klasyfikacji | Rozwiązanie zaliczyło; ponownie uruchomiono je także z poprawkami kandydata / R zablokowane | SMOTE musi być zastosowane po podziale oryginalnych danych; stary zrównoważony plik CSV trzeba wygenerować ponownie | Korekta kolejności ewaluacji, a nie tylko składni | 2 | #1069 sprawdzono; cztery łączne uruchomienia rozwiązania Python zakończyły się powodzeniem |
| 11. Pierwsze klasyfikatory | Stan bazowy nie zaliczył; rozwiązanie kandydata zaliczyło / R zablokowane | Zachować jawny zamiar użycia OvR, usuwając przestarzały argument | Usunięto `multi_class` | 3 | #1070 + #Łączne uruchomienie 1069 zakończyło się powodzeniem; brak niezależnego CI dla gałęzi PR |
| 12. Więcej klasyfikatorów | Rozwiązanie zaliczyło; ponowne uruchomienie kandydata również zaliczone / R zablokowane | Dziedziczy problem klasyfikacji danych/z kolejnością ewaluacji | Nie ustalono osobnych blokujących problemów z API | 2 | #1069; R i odnośniki do źródeł nadal wymagają kwalifikacji |
| 13. Klasyfikacja stosowana | Rozwiązanie zaliczyło; natywne i przeglądarkowe wnioskowanie ONNX zaliczone / N/A | Ta sama obawa dotycząca przecieku danych; test dymny wnioskowania nie jest walidacją poprawności | Istniejące środowisko uruchomieniowe CDN w przeglądarce również załadowało model | 0 | #1069 sprawdzono; wektor sosu sojowego wygenerował wynik `japanese` w obu środowiskach uruchomieniowych |
| 14. Wizualizacja grupowania | Stan bazowy nie zaliczył; naprawione pełne rozwiązanie zaliczyło / R zablokowane | Ograniczyć korelację do cech liczbowych | `corr` typy mieszane; seaborn `FacetGrid(size=...)` | 3 | #1098 scalono; niezmienniki wykresu liczbowego/zaliczone |
| 15. K-średnich | Stan bazowy nie zaliczył; naprawione pełne rozwiązanie zaliczyło / R zablokowane | Notebook testera błędnie klasyfikuje cel ciągły; celowo nie przeprojektowano | Pozycyjne wywołanie seaborn `lineplot`; komórkę tekstową oznaczono jako Python | 2 | #1098 scalono; testy łokcia/i grupowania zaliczone; decyzja dotycząca modelowania testera nadal wymagana |
| 16. Wprowadzenie do NLP | N/A / N/A | Oprócz pakietów Python trzeba zainstalować zasoby NLTK | Korpus/wymagania wstępne dotyczące zasobów | 0 | Nie traktować instalacji pakietów jako instalacji korpusu |
| 17. Zadania NLP | N/A / N/A | Nie zgłoszono ukierunkowanej weryfikacji wykonania przykładów zawierających wyłącznie tekst | Wycofany zewnętrzny cel/zasobu korpusu | 1 | Opracować zamiennik zasobu |
| 18. Tłumaczenie / analiza nastrojów | W stanie bazowym brakowało lokalnego tekstu; wszystkie sześć komórek rozwiązania zaliczyło później po spełnieniu wymagań wstępnych / N/A | Książka z domeny publicznej + `punkt_tab` wymagane; zastępcza usługa tłumaczeniowa zwracała ograniczenie liczby żądań | Usunięto `TextBlob.translate()` z tekstu | 0 | #1071/#1062 sprawdzono; zatwierdzenie zależności nierozstrzygnięte poza repozytorium |
| 19. Recenzje hoteli 1 | Test dymny materiału startowego zaliczony; rozwiązanie zablokowane przez wymagania wstępne / N/A | Wymagany zbiór danych Kaggle; nie zakwalifikowano pełnego rozwiązania | Nie wyciągnięto wniosków dotyczących API poza blokadą związaną z danymi | 0 | #1096 scalono; uzyskać dozwolony zbiór danych i uruchomić ponownie |
| 20. Recenzje hoteli 2 | Test dymny materiału startowego zaliczony; trzy rozwiązania zablokowane przez wymagania wstępne / N/A | Źródłowe/wymagane przefiltrowane dane hoteli; poprawność wyników niezweryfikowana | Nie wyciągnięto wniosków dotyczących API poza blokadą związaną z danymi | 0 | #1096 scalono; wykonać wszystkie etapy po dozwolonym przygotowaniu danych |
| 21. Wprowadzenie do szeregów czasowych | Stan bazowy nie zaliczył; pełne naprawione rozwiązanie zaliczyło w 46.25 s / N/A | Zweryfikowano dokładne zachowanie 26 304 wierszy wejściowych | Wielka litera w częstotliwości godzinowej | 0 | #1101 scalono; uwzględniono wszystkie kopie funkcji pomocniczych |
| 22. ARIMA | Stan bazowy nie zaliczył; pełne rozwiązanie zapewniające zgodność zaliczyło w 581.67 s / N/A | Horyzont/tekstu/problem osi pozostaje odrębny; raportowany MAPE zależy od uruchomienia | `H` częstotliwość, usunięto `as_matrix` | 0 | #1101 scalono; #1072 sprawdzono, #1065 zmieniono na prośbę |
| 23. SVR | Stan bazowy nie zaliczył; rozwiązanie zaliczyło w 45.81 s / N/A | Notebook roboczy celowo kończy się na `x_train, y_train = None`; nie jest to błąd ukończonego rozwiązania | Usunięto `as_matrix`, domyślne ustawienia godzinowe | 0 | #1101 scalono; ostrzeżenie dotyczące nazw cech pozostaje |
| 24. Q-learning | Stan bazowy nie zaliczył; oba rozwiązania kandydata zaliczyły / N/A | Główne: 78.5 s, zadanie: 156.9 s; stochastyczne czasy i wyniki nie są gwarantowane jako deterministyczne | Usunięto `np.float`; wcięcia w README | 0 | #1088 sprawdzono na podstawie końcowych dowodów pełnego uruchomienia |
| 25. Gym | Stan bazowy nie zaliczył; pełne rozwiązanie kandydata zaliczyło w 1207.9 s / N/A | 100 000 epizodów treningowych; średnia nagroda w ewaluacji 190.17/100 epizodów, nie twierdzenie o rozwiązaniu zadania | Gym na Gymnasium; API reset/step/i render | 1 | #1087 sprawdzono; skonsolidować #1082; interfejs pulpitu niezweryfikowany |
| 26. Zastosowania w świecie rzeczywistym | N/A / N/A | Nie ustalono konkretnych usterek technicznych | Wycofane zasoby dotyczące wdrażania/i segmentacji | 2 | Naprawiono odnośniki quizu; selekcja zasobów nadal wymaga pracy |
| Dodatkowy dopisek dotyczący debugowania | N/A / N/A | Nie określono pary quizów angielskiej wersji; nie wymyślać ani nie używać ponownie niezwiązanych identyfikatorów oceny | N/A | 0 | Właściciel programu nauczania musi zdecydować, czy ma to być oceniana lekcja, czy nieoceniany dopisek |
| Dodatek: podstawy PyTorch | Pełny notebook zakończył się powodzeniem w 18,6 s / N/A | Wykonanie nie stanowi pełnego potwierdzenia jakości dydaktycznej/treści | W testowanym PyTorch nie znaleziono blokującego API | Zobacz główny wykaz | Zachowaj oddzielnie od 26 klasycznych zadań z uczenia maszynowego |

We wszystkich 27 plikach README/poscriptów lekcji znaleziono znaczniki/zadań/do wykonania, przeglądu lub sprawdzianu wiedzy. Ta kontrola strukturalna nie potwierdza jakości ani kompletności każdego ćwiczenia. Nawigacja główna wymienia 25 ponumerowanych lekcji i dwa postscripty, podczas gdy repozytorium opisuje 26 ocenianych lekcji; należy wyjaśnić tę prezentację, nie zmieniając autorstwa ani nie wymyślając zadań.

### Kontrole aplikacji

Naprawa aplikacji Flask obejmuje dziesięć ukierunkowanych testów wykorzystujących model wytrenowany na rzeczywistym notebooku z rozwiązaniem w tymczasowym drzewie danych. Testy obejmują poprawne/uporządkowane inaczej/cechy dziesiętne, dokładną kardynalność, brakujące/dodatkowe/zduplikowane/nienumeryczne/nieskończone/wartości spoza zakresu, granice włączne, lokalizację modelu przy uruchomieniu z innego katalogu roboczego, komunikat o braku modelu oraz bezpośrednie uruchomienie bez debugowania. Stary śledzony plik pickle nie został zastąpiony ani przedstawiony jako przenośny model.

Model ONNX klasyfikacji stosowanej załadował się w ONNX Runtime 1.32.0 i zwrócił `thai` dla testowego wejścia zerowego float32 o kształcie `(1, 380)`. Rzeczywista aplikacja przeglądarkowa również załadowała środowisko uruchomieniowe CDN/model: wybranie sosu sojowego dało wynik `japanese`, zgodny z natywną inferencją przy ustawionej cesze 327. Brak wyboru wywołał oczekiwany komunikat walidacyjny; nie zarejestrowano błędów inferencji. Są to kontrole dymne ładowania,/wejścia,/wyjścia i interfejsu użytkownika, a nie walidacja dokładności ani wszystkich kombinacji wejściowych.

## 3. Wstępna ocena zgłoszeń

Pobrano wszystkie siedem otwartych zgłoszeń za pomocą `gh issue list --state open --limit 500` oraz pól strukturalnych. Wszystkie siedem pozostaje aktualnych w odniesieniu do pierwotnej wersji bazowej; żadnego nie zamknięto po cichu jako nieaktualnego ani nie oznaczono jako naprawionego wyłącznie dlatego, że istnieje kandydacki PR.

Poniższe komentarze są szkicami i nie zostały opublikowane w zgłoszeniach. Etykiety to rekomendacje, a nie stwierdzenie, że zostały zastosowane. Te publiczne komentarze do zgłoszeń nie powinny zawierać informacji o lukach w zabezpieczeniach.

| # | Tytuł | Kategoria | Odtworzenie / status | Zalecane działanie |
|---|---|---|---|---|
| #1084 | Niedziałający link do zbioru danych zadania (Poetic license / Emily Dickinson) | Niedziałający link / Wymagane dane | Potwierdzone; zastępczy endpoint PoetryDB zwrócił 446 rekordów wierszy, a lokalny test dymny analizy nastrojów zakończył się powodzeniem | Link #1085; przegląd opiekuna, a następnie zamknąć po scaleniu/potwierdzone |
| #1081 | 8-Wzmocnienie/2-Gym nieaktualny | Błąd / zależność | Potwierdzona awaria starszego API; #kandydacki PR 1087 wykonuje się w całości | Skonsolidować #1087/#1082; nie scalać automatycznie migracji |
| #1063 | 7-Szeregi czasowe/2-Błędy ARIMA | Treść / poprawność prognozy | Potwierdzony problem z horyzontem/i wykresem, niezależny od naprawy zgodności z pandas | Przejrzeć #1072; preferować zamiast #1065; pozostawić otwarte do czasu weryfikacji poprawki semantycznej |
| #1061 | nie znaleziono funkcji translate w textblob | Błąd / usunięte API | Potwierdzone w bieżącej wersji TextBlob; proponowana zamiana napotkała ograniczenie częstotliwości żądań | Skonsolidować #1071/#1062; decyzja dotycząca zależności pozostaje niepubliczna |
| #1059 | multi_class użyte w samouczku, przestarzałe w sklearn 1.5 | Błąd / usunięte API | Bieżące rozwiązanie nie działało; kandydat z jawnym OvR przeszedł | Przejrzeć #1070 z #1069; preferować zamiast #1060 |
| #1056 | Nieaktualny link do przykładu regresji wielomianowej | Niedziałający link | Potwierdzone; proponowana nowa strona działa, ale prowadzi do niewłaściwej podsekcji | Zastosować sugestię w tekście w #1057; odpowiednie małe zadanie dokumentacyjne, ma już aktywny PR |
| #1055 | SMOTE przed train_test_split zanieczyszcza ewaluację | Treść / poprawność ewaluacji | Potwierdzone; próbki syntetyczne nie mogą trafiać do rozkładu testowego | Przejrzeć #1069, wygenerować ponownie dane i przejrzeć metryki; nie jest to zmiana modelowania odpowiednia dla good-first-issue |

**Szkic dla #1084:** „Dziękujemy za zgłoszenie. Link do korpusu w zadaniu wymaga zastąpienia. Sprawdziłem proponowany endpoint PoetryDB w #1085: JSON zawiera tytuły i wersy wierszy, a przykład analizy nastrojów TextBlob zapisany do pliku/działa. Prosimy o przejrzenie tej ukierunkowanej zamiany; zgłoszenie powinno pozostać otwarte do czasu scalenia i potwierdzenia aktualizacji zadania.”

**Szkic dla #1081:** „Potwierdzono w odniesieniu do bieżących zależności. Pełne rozwiązanie #1087 działa teraz z Gymnasium, łącznie ze 100 000 epizodów treningowych i zapisem GIF w środowisku bez interfejsu graficznego. Potwierdza to możliwość wykonania, a nie wynik rozwiązania zadania ani renderowanie na komputerze. Prosimy skonsolidować nakładające się zmiany z #1082 i zamknąć to zgłoszenie dopiero po sprawdzeniu i scaleniu migracji.”

**Szkic dla #1063:** „Potwierdzono. Naprawy zgodności w #1101 same w sobie nie rozwiązują problemów semantycznych dotyczących celu prognozy i wykresów opisanych w pliku README. #1072 odnosi się do tych kwestii; #1065 dodaje natomiast dodatkowy cel dla horyzontu trzyetapowego. Prosimy zweryfikować horyzonty 1 i 3 oraz zachować spójność pliku README z rozwiązaniem przed zamknięciem zgłoszenia.”

**Szkic dla #1061:** „Potwierdzono: bieżąca wersja TextBlob nie udostępnia już translate(). #1071 oferuje osobną zależność do tłumaczenia, natomiast #1062 sprawia, że stare wywołanie nie jest wykonywalne. Podczas przeglądu żądanie do działającego zamiennika zostało ograniczone, więc nie przedstawiamy go jako w pełni zakwalifikowanego. Prosimy ustalić obsługiwane podejście do opcjonalnej usługi przed zamknięciem zgłoszenia.”

**Szkic dla #1059:** „Potwierdzono w bieżącym środowisku scikit-learn. Po zastosowaniu #1070 oraz oddzielnej korekty kolejności ewaluacji w #1069 wszystkie cztery rozwiązania klasyfikacyjne w Pythonie wykonują się. To dowód z łącznej poprawki, a nie niezależne CI dla gałęzi każdego PR. Prosimy przejrzeć zmianę na jawną klasę OneVsRestClassifier zamiast zachowywać przestarzałe główne wywołanie.”

**Szkic dla #1056:** „Potwierdzono. Proponowana strona zastępcza w #1057 istnieje, ale wskazany fragment dotyczy transformacji logarytmicznej, a nie przykładów wielomianowych. Sugestia w tekście wskazuje teraz działającą sekcję przykładów regresji wielomianowej. Prosimy zastosować tę ukierunkowaną korektę i ponownie zsynchronizować wygenerowane tłumaczenia z wersją angielską.”

**Szkic dla #1055:** „Potwierdzono. Podział danych po nadpróbkowaniu narusza rozkład ewaluacyjny. #1069 przenosi nadpróbkowanie do danych treningowych; wszystkie cztery notebooki z rozwiązaniami w Pythonie wykonują się po zastosowaniu tej zmiany oraz #1070. Prosimy ponownie wygenerować oryginalny, niezbalansowany oczyszczony plik CSV zamiast używać wcześniej zbalansowanego artefaktu, a przed zamknięciem zgłoszenia przejrzeć uzyskane metryki dla zbioru wstrzymanego.”

## 4. Przegląd pull requestów

Pierwotny wykaz używał `gh pr list --state open --limit 200`. Przejrzano wszystkie 25 istniejących PR-ów pod kątem zakresu, rewizji gałęzi, kontroli, CLA, konfliktów,/stanu scalania, wygenerowanych tłumaczeń i wieku. Opinie publikowano dopiero po potwierdzeniu, że PR nadal jest otwarty w sprawdzanej rewizji; błędny odnośnik do przykładu wielomianowego otrzymał rzeczywistą sugestię GitHub w tekście.

Kolumna CI poniżej zawiera kontrole zgłoszone przez GitHub w zapisanej migawce. Zaliczenie kontroli CLA lub CodeQL nie oznacza wykonania notebooka. Pierwotne metadane scalania wskazywały, że można scalić, ale wymagano przeglądu;/późniejsze odpowiedzi listy czasami zwracały `UNKNOWN`, co nie dowodzi, że konflikt lub wymóg przeglądu zniknął.

Wiek i brak aktywności to różnice w dniach kalendarzowych UTC do 9 grudnia 2026 r., obliczone na podstawie czasów utworzenia/i aktualizacji zapisanych przed opublikowaniem tych opinii. Nie są to pomiary czasu w godzinach ani powód do automatycznego zamknięcia poprawki, która wciąż jest potrzebna.

<!-- PR_TABLE -->

| # | Tytuł | Wiek / dni bez aktywności | Migawka CI | Ryzyko | Decyzja / rzeczywista opinia |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Naprawienie usuniętego np.float i błędu wcięć w 1-QLearning | 8 / 8 | licencja/cla: SUCCESS | Zmiana funkcjonalna lekcji | Pełny kandydat przeszedł; przegląd człowieka; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migracja lekcji 2-Gym ze starszego Gym na Gymnasium | 8 / 8 | licencja/cla: SUCCESS | Migracja funkcjonalna; niedeterministyczne uczenie | Pełny kandydat przeszedł; skonsolidować z #1082; przegląd człowieka; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Naprawienie wczytywania danych godzinowych w pandas 3 | 8 / 8 | licencja/cla: SUCCESS | Częściowe pokrycie zgodności | Zalecane zamknięcie; zastąpione przez scalony #1101; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Przywrócenie możliwości pobrania korpusu poezji do zadania analizy nastrojów NLP | 13 / 13 | licencja/cla: SUCCESS | Niewielka zmiana dokumentacji zasobów danych | Endpoint/sprawdzono lokalną analizę nastrojów; decyzja opiekuna; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Aktualizacja kodu w pliku README dotyczącym grupowania | 19 / 19 | licencja/cla: SUCCESS | Niejednorodny zakres przepływu pracy; nieprawidłowy notebook | Zażądano zmian; podzielić/usunąć zastąpione zmiany; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migracja przykładów Gym na Gymnasium | 31 / 18 | licencja/cla: QUEUED | Nakładająca się migracja funkcjonalna | Skonsolidować z #1087; odrębna gałąź nie została uruchomiona; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | porządkowa(internacjonalizacja): synchronizacja tłumaczeń z najnowszymi zmianami źródłowymi | 33 / 32 | Analiza (działań): SUCCESS; analiza (javascript-typescript): SUCCESS; analiza (python): SUCCESS; licencja/cla: QUEUED; CodeQL: SUCCESS | Wygenerowane tłumaczenia; poza zakresem edycji | Przegląd tłumaczenia przez opiekuna; nie scalać automatycznie; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Poprawienie celów prognozy ARIMA i osi wykresów | 33 / 0 | Analiza (działań): SUCCESS; analiza (javascript-typescript): SUCCESS; analiza (python): SUCCESS; CodeQL: SUCCESS; licencja/cla: SUCCESS | Poprawność prognozy | Zalecana walidacja horyzontu/i wykresu; przegląd człowieka; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Zastąpienie usuniętego API tłumaczeń TextBlob | 33 / 0 | Analiza (działań): SUCCESS; analiza (javascript-typescript): SUCCESS; analiza (python): SUCCESS; CodeQL: SUCCESS; licencja/cla: SUCCESS | Nowa usługa/zależność; ograniczenie częstotliwości żądań w czasie działania | Zaproponowano zmiany; oczekuje na prywatną decyzję dotyczącą zależności; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Zastąpienie przestarzałego parametru LogisticRegression multi_class parametr | 33 / 0 | Analiza (działań): SUCCESS; analiza (javascript-typescript): SUCCESS; analiza (python): SUCCESS; CodeQL: SUCCESS; licencja/cla: SUCCESS | Usunięte API; zachować semantykę OvR | Łączne uruchomienia w Pythonie zakończone powodzeniem; przegląd człowieka; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Zastosowanie SMOTE dopiero po podziale danych treningowych i testowych | 33 / 0 | Analiza (działań): SUCCESS; analiza (javascript-typescript): SUCCESS; analiza (python): SUCCESS; CodeQL: SUCCESS; licencja/cla: SUCCESS | Przeciek informacji w ewaluacji / metryki | Łączne uruchomienia w Pythonie zakończone powodzeniem; przegląd człowieka/R [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Naprawienie tabeli wyników i wykresów w lekcji ARIMA | 33 / 33 | licencja/cla: SUCCESS | Nieprawidłowy czwarty cel | Zażądano zmian; preferować #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Naprawienie przykładu translate TextBlob w 3-Translation-Sentiment | 35 / 33 | licencja/cla: SUCCESS | Ćwiczenie nadal się nie wykonuje | Skonsolidować obsługiwane podejście z #1071; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Naprawa: multi_class błąd przestarzałego parametru | 38 / 32 | licencja/cla: SUCCESS | Zachowano przestarzałe główne wywołanie | Zażądano zmian; preferować #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Naprawienie niedziałającego linku do przykładów regresji wielomianowej (#1056) | 41 / 33 | licencja/cla: SUCCESS | Docelowa niewłaściwa podsekcja | Zażądano zmian; opublikowano zamianę w tekście; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licencja/cla: QUEUED | Niezintegrowany, niezwiązany projekt główny | Zalecane zamknięcie lub osobna, precyzyjnie określona propozycja; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Naprawienie pustego notebooka przez przywrócenie prawidłowej struktury JSON (#1010) | 62 / 33 | licencja/cla: QUEUED | Gotowe rozwiązanie zastępuje ćwiczenie dla ucznia | Zalecane zamknięcie; zastąpione przez #1096; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Naprawienie błędnych ścieżek obrazów i linków w notebookach z rozwiązaniami w R | 63 / 33 | licencja/cla: SUCCESS | Linki dokumentacyjne w źródłach R | Zalecono zmianę bazy; renderowanie R niedostępne; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Ustawienie linku STAT 501 Polynomial Regression Examples na aktualną stronę | 72 / 33 | licencja/cla: SUCCESS | Wygenerowane tłumaczenia; niewłaściwa podsekcja | Zażądano zmian; skonsolidować poprawkę angielską; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Zastąpienie wycofanego linku Microsoft Responsible AI | 72 / 26 | licencja/cla: SUCCESS | Błaha zmiana linku do zasobu | Odrzucono warunkowe automatyczne scalanie; decyzja opiekuna; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | naprawa przestarzałego pandas as_matrix użycia | 88 / 33 | licencja/cla: SUCCESS | Częściowa/zmiana zduplikowanej funkcji pomocniczej | Zalecane zamknięcie; zastąpione przez #1101; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Dodaj do README krótkie wprowadzenie do GitHub Codespaces i plan ścieżek programu nauczania | 88 / 33 | licencja/cla: SUKCES | Obszerne dodanie dotyczące konfiguracji/dodanie planu działania | Sugerowany podział/wyjaśnienie wymagań; weryfikacja właściciela; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | poprawka(dokumentacja): aktualizacja formatowania tekstu w notatniku 2-Regression tools | 90 / 33 | licencja/cla: W KOLEJCE | Przykład zastępuje szablon początkowy | Zalecam zamknięcie; zastąpione przez #1096; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Zastąp as_matrix() przez to_numpy() dla tablic | 121 / 33 | licencja/cla: SUKCES | Zduplikowana zmiana centralnego pomocnika | Zalecam zamknięcie; zastąpione przez #1101; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Zastąp as_matrix() przez to_numpy() dla zgodności | 121 / 33 | licencja/cla: SUKCES | Tylko jeden lokalny pomocnik | Zalecam zamknięcie; zastąpione przez #1101; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Działania związane z scalaniem

Jedyna próba scalenia była zabezpieczona `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, po sprawdzeniu jej wąskiego zakresu i miejsc docelowych zastąpienia. GitHub odrzucił ją, ponieważ automatyczne scalanie nie jest włączone w tym repozytorium. Nie podjęto natychmiastowej próby scalenia, nie użyto alternatywnego API scalania, nie wykonano wymuszonego pushowania ani nie ominięto zabezpieczeń.

Podczas tej sesji nie scalono automatycznie migracji głównej wersji, zmian przepływu pracy, wygenerowanego PR tłumaczenia ani istotnych zmian modelowania. Później GitHub poinformował o scaleniu nowo otwartych PR z poprawkami; ich aktualne stany podano poniżej, nie przypisując tych zewnętrznych działań scalania tej weryfikacji.

## 5. Ustalenia i ograniczenia dotyczące bezpieczeństwa

Poufne wyniki skanera i badania dotyczące zakresu zastosowania zachowano w prywatnych artefaktach sesji. Nie opublikowano szczegółów luk w publicznych zgłoszeniach. Prywatny projekt wstępnej analizy zgodny z podejściem MSRC **nie jest** zgłoszonym advisory i nie stwierdza, że wyniki skanera zostały zweryfikowane jako możliwe do wykorzystania luki.

W stanie bazowym było **26 otwartych alertów Dependabot** (3 krytyczne, 8 wysokich, 13 średnich, 2 niskie), **60 otwartych alertów skanowania kodu** (43 wysokie, 17 średnich), a w przechwyconej odpowiedzi API nie zwrócono żadnych rekordów alertów skanowania sekretów. Wyniki różnych skanerów częściowo się pokrywają i nie należy ich sumować, by uzyskać liczbę odrębnych luk możliwych do wykorzystania. Pusta odpowiedź skanowania sekretów nie dowodzi, że w historii nie ma żadnego sekretu.

| Poziom ważności | Obszar | Ustalenie / status dowodów | Poprawka lub dalsze działanie | PR |
|---|---|---|---|---|
| KRYTYCZNY / WYSOKI / ŚREDNI / NISKI, przypisany przez skaner | Alerty zależności | 26 alertów bazowych; nie ustalono, czy problem dotyczy całego repozytorium ani czy został usunięty | Ponownie przeskanować scalone grafy zależności; przeprowadzić poufną analizę pozostałych alertów dotyczących konkretnych manifestów | #1102 zastępuje graf quizu, a nie wszystkie zależności repozytorium |
| WYSOKI / ŚREDNI, przypisany przez skaner | Skanowanie kodu | 60 alertów bazowych; 57 dotyczy wygenerowanego kodu HTML R/zawartość dostawcy | Ponownie wygenerować przy użyciu obsługiwanego łańcucha narzędzi R i przeskanować; poufnie ocenić pozostałe rekordy dotyczące kodu własnego | Bez ogólnego odrzucania alertów ani ręcznego poprawiania zminifikowanej biblioteki |
| Ustalenie audytu zależności, a nie twierdzenie o możliwości wykorzystania luki | Graf npm quizu | Pierwotny audyt: 41 ustaleń; nowy graf zablokowanych zależności: zero zgłoszonych | Czysta instalacja, kompilacja, lint, ukierunkowane testy i pełny przegląd w przeglądarce zakończyły się powodzeniem | #1102 |
| Niskiego poziomu utwardzenie zabezpieczeń | Zakresy tokenów istniejącego przepływu pracy | Ograniczono/kompilacja SLSA nie określała jawnie minimalnych zakresów uprawnień | Zadanie blokady issue ograniczono do zapisu zgłoszeń; domyślne uprawnienia kompilacji ustawiono na tylko do odczytu; zachowano istniejące zakresy poświadczeń | #1103 |
| Niska poprawność / integralność | Wynik przepływu pracy poświadczeń | Krok obliczania skrótu zwracał inny klucz niż ten, którego używał odbiorca wyniku zadania | Połącz zwracany `digests` klucz i zweryfikuj rzeczywiste skróty plików | #1103; rzeczywiste artefakty wydania nadal wymagają decyzji |
| Utwardzenie zabezpieczeń, nie wykazano zdalnej możliwości wykorzystania luki | Lokalny samouczek Flask | Wejściowe/konfiguracja/zachowanie debugowania było podatne na błędy; zaobserwowano wyłącznie ładowanie zaufanego modelu lokalnego | Nazwane cechy o skończonym/zakresie, walidacja zakresu, jawne błędy, deterministyczna ścieżka modelu i uruchamianie bez trybu debugowania | #1100 |
| Niepotwierdzone zastosowanie | Opcjonalna zależność używana wyłącznie do walidacji | Otwarty zakres historycznego advisory wygenerował dodatkowy alert; nie ustalono, czy późniejsze wersje są złośliwe | Usunięto dodatek bez ukrywania advisory; przywrócony audyt środowiska nie wykazuje problemów; zachowano poufne działania następcze | W wyniku tego eksperymentu ta weryfikacja nie dodała żadnej nowej zależności |
| Niezweryfikowane | Narzędzia PDF w katalogu głównym | Audyt npm w katalogu głównym nie powiódł się z błędem „must provide string spec” zarówno przy próbach przez skonfigurowany rejestr, jak i bezpośrednio | Naprawić/odtworzyć audyt/graf narzędzi osobno; wynik nie jest czysty | Dalsze działania opiekuna repozytorium |

Wszystkie pięć sprawdzonych przepływów pracy używało już odwołań do akcji opartych na skrótach commitów. Nie stwierdzono `pull_request_target` użycia niezaufanych wyrażeń zdarzeń ani bezpośredniego wstawiania ich do poleceń powłoki w ramach ograniczonego przeglądu kodu źródłowego. Nie jest to kompleksowe zapewnienie dotyczące przyszłych zmian przepływów pracy ani wewnętrznego działania akcji innych firm.

Końcowe raporty `pip-audit` izolowanego środowiska wykazują zero znanych luk **po usunięciu opcjonalnej zależności używanej wyłącznie do walidacji**. Nie dowodzi to, że wcześniejsze wykonanie było bezpieczne, nie potwierdza pochodzenia artefaktów, nie obejmuje audytem wszystkich możliwych instalacji uczniowskich ani nie zastępuje analizy alertów GitHub. Przed dalszymi pracami z niezaufanymi zależnościami należy odtworzyć jednorazowe środowiska walidacyjne.

### Podsumowanie przeglądu bezpieczeństwa

Potwierdzona poniższa obserwacja dotycząca utwardzenia zabezpieczeń ma niski poziom ważności; nie jest to nowo wykazana luka możliwa do wykorzystania. Rekordy pochodzące wyłącznie ze skanera są oddzielone od tej obserwacji na poziomie kodu źródłowego.

| # | Poziom ważności | Plik | Wiersze | Luka | Pewność |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ NISKI | `.github/workflows/lock.yml` | 10–11, zakres naprawionej konfiguracji | Brak jawnego minimalnego zakresu tokenu; poprawiono | 10/10 w przypadku obserwacji dotyczącej konfiguracji |

Podczas przeglądu opiekun repozytorium wybrał opcję „Napraw wszystkie problemy”. Wprowadzono opisane, ograniczone poprawki; nierozstrzygnięte kwestie zakresu alertów, ponownego generowania R i kwalifikacji środowiska pozostają jawnie otwarte, zamiast być przedstawiane jako naprawione luki.

## 6. Otwarte PR z poprawkami

Każda poprawka korzysta z osobnej gałęzi/motyw i zachowuje pełny szablon PR tłumaczeń repozytorium z kontekstem N/Angielskie źródło quizu w sekcji `quiz-app/src/assets/translations/en.json` nie jest wygenerowanym tłumaczeniem głównym. Nie edytowano plików źródłowych quizów w innych językach.

Poniższe stany to aktualne migawki, a nie obietnice dotyczące przyszłego stanu. Pełne dowody i pozostałe ograniczenia opisano w treści każdego PR; raport należy aktualizować, zamiast po cichu traktować każdą późniejszą zmianę repozytorium jako część tej weryfikacji.

<!-- FIX_PR_TABLE -->

| PR | Motyw | Aktualny stan | Walidacja |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Przywrócenie czterech poprawnych, pustych notatników początkowych | SCALONE | Cztery kontrole poprawności nbformat/łącza/testy dymne nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Dodanie łączy do 26 par angielskich quizów w README | SCALONE | 52 aktualne tytuły/ID; dokładna lista dozwolonej zawartości |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Zgodność pandas/seaborn w klasteryzacji | SCALONE | Dwa pełne rozwiązania oraz wykres/niezmienniki klastrów |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Naprawa przestarzałych łączy do quizów w angielskich plikach źródłowych R | SCALONE | 14 plików / 22 zamiany; 11 aktualnych tytułów docelowych |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Dane wejściowe predykcji Flask i konfiguracja lokalna | SCALONE | 10 testów regresyjnych na rzeczywistym modelu |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Pomocnik szeregu/czasowego — zgodność modułu ładującego | SCALONE | Pięć pomocników, trzy ukierunkowane testy, trzy pełne rozwiązania |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Quiz Vue/środowisko uruchomieniowe/zgodność kompilacji | SCALONE | Czysta instalacja, audyt, testy/lint/kompilacja i pełny przegląd DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Zakresy przepływu pracy i wynik poświadczeń | SCALONE | Rzeczywisty potok skrótów Bash i niezmienniki/przypięcia YAML |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Poprawność angielskich quizów wprowadzających | SCALONE | Tylko cztery ciągi znaków; integralność quizu/lint/kompilacja |

Najważniejsze wyniki kontroli:

- Cztery pliki początkowe o zerowym rozmiarze zamieniono na poprawne, puste notatniki w formacie 4. Wszystkie cztery przeszły testy dymne nbformat i nbconvert; do ćwiczeń nie skopiowano ukończonych rozwiązań ani zewnętrznych zbiorów danych.
- Wszystkie 52 sprawdzone angielskie punkty końcowe quizów w README zwróciły HTTP 200 **i oczekiwany nagłówek H1 quizu**, a nie tylko stronę awaryjną aplikacji SPA. Dalsza poprawka źródeł R objęła 22 zamiany w 14 plikach i sprawdziła wszystkie 11 odrębnych tytułów docelowych; nie twierdzono, że kod R został uruchomiony.
- Oba rozwiązania klasteryzacji wykonano po naprawie obliczania korelacji numerycznych, obsługi nowszej wersji seaborn i typów komórek. Sprawdzono dziesięć nierosnących wartości metody łokciowej i kompletne przypisanie do trzech klastrów.
- Wszystkie pięć pomocników/modułów ładujących szeregi czasowe zachowało dokładne wartości godzinowe i niezmienniki tensorów, w tym wiele horyzontów. Trzy kompletne rozwiązania przeszły testy; ograniczenia istniejącego filtrowania ostrzeżeń dotyczących nazw cech i/kowariancji/odnotowano w #1101.
- Końcowy przegląd DOM środowiska produkcyjnego quizów objął wszystkie 52 quizy angielskie, 156 kliknięć poprawnych odpowiedzi, 52 kontrole informacji zwrotnej dla błędnych odpowiedzi, po jednym quizie w każdym z siedmiu języków, resetowanie tras, bezpośrednią inicjalizację języka francuskiego, używanie odziedziczonych kluczy jako rozwiązanie awaryjne i wyświetlanie nieznanych tras. Wdrożenie w podkatalogu również wyświetliło treść francuską z prawidłową bazą routera/i zasobów.
- Późniejsza poprawka poprawności quizów obejmująca cztery ciągi znaków przeszła testy integralności, lint i kompilację. Nie należy błędnie przedstawiać poprzedzającego ją przeglądu 52 quizów w przeglądarce jako wykonanego po tych późniejszych zmianach tekstu.

## 7. Decyzje i dalsze działania wymagające udziału opiekuna repozytorium

W ramach tego przeglądu nie zamknięto po cichu zgłoszeń, nie usunięto gałęzi innych współtwórców, nie zmieniono autorstwa/ani licencji oraz nie edytowano ręcznie wygenerowanych tłumaczeń. Pozostałe kwestie to rzeczywiste ograniczenia walidacji/i odpowiedzialności, a nie twierdzenia, że brakujący warunek wstępny musi oznaczać błąd kodu.

Następna kwalifikacja powinna korzystać z jednej wspólnej rewizji po wprowadzeniu sprawdzonych poprawek. Nie należy obliczać nowego wyniku, w którym wszystko przechodzi, przez sumowanie przebiegów z różnych gałęzi, środowisk, zbiorów danych i zasad wykonania.

| Decyzja / do | Wymagany rezultat |
|---|---|
| Modelowanie klasyfikacyjne | Przegląd #1069/#wraz z 1070, ponownie wygenerować niezrównoważony źródłowy plik CSV, ponownie uruchomić Python i R oraz ocenić metryki na zbiorze testowym |
| Semantyka ARIMA | Przegląd #1072 po #1101; przetestować horyzonty 1/i 3 oraz wykresy; zamknąć nieprawidłową alternatywę z dodatkowym celem dopiero po uzgodnieniu |
| Migracja uczenia ze wzmocnieniem | Skonsolidować #1087/#1082, sprawdzić wyświetlanie na komputerach stacjonarnych, udokumentować niedeterministyczne wyniki uczenia; rozważyć #1088 osobno |
| Ćwiczenie z tłumaczenia | Wybrać obsługiwaną usługę opcjonalną/zależność po poufnym przeglądzie zależności i obsłudze limitu zapytań; skonsolidować #1071/#1062 |
| Łańcuch narzędzi R | Udostępnić R 4.x, pakiety CRAN i jądro Jupyter dla R; uruchomić dziewięć notatników R i wyrenderować wszystkie dziewięć źródeł Rmd |
| Wygenerowany kod HTML R | Ponownie wygenerować i przeskanować; zachować poufnie dowody dotyczące zakresu alertów |
| Zbiory danych hotelowych | Pozyskać dane zgodnie z ich warunkami, wygenerować wymagane wstępnie przefiltrowane pliki, a następnie uruchomić wszystkie etapy analizy opinii o hotelach |
| Brakujące wewnętrzne/odnośniki do zasobów | Przegląd #1048, zastosować #korektę w tekście 1057 i wybrać pozostałe zasoby zewnętrzne wymienione w dodatku |
| Struktura oceniania | Zdecydować, czy oceniane jest debugowanie; uzgodnić 25 ponumerowanych lekcji i dodatki z prezentacją 26 ocen; celowo zsynchronizować zlokalizowane źródła quizów |
| Wydanie/Narzędzia PDF | Zastąpić zastępcze artefakty w SLSA rzeczywistymi artefaktami lub usunąć nieużywany szablon; odtworzyć kompilację PDF w katalogu głównym/audyt przed stwierdzeniem, że funkcja jest obsługiwana |
| Zasady scalania | Zachować obecny zakaz albo jawnie włączyć automatyczne scalanie zgodnie ze zwykłymi zasadami repozytorium; nigdy ich nie omijać |
| Kompletność treści | Dokończyć niezależne wykresy/treść/autor/przegląd dostępności Python-R; skanowanie znaczników strukturalnych i wykonanie kodu nie potwierdzają poprawności każdego wyjaśnienia |

### Sugerowane CI — niezaimplementowane ani niescalone

Zaproponować osobny PR/cotygodniowy przepływ kwalifikacyjny na `pull_request` i cotygodniowy harmonogram, z domyślnymi uprawnieniami tylko do odczytu, akcjami przypiętymi do SHA, ograniczoną współbieżnością/limitami czasu i przesyłanymi dowodami niepowodzeń. Powinien uruchamiać czystą instalację quizu/testy/lint/kompilację i kontrole wygenerowanych zasobów, kontrole łączy, ukończone rozwiązania Python za pomocą nbconvert oraz notatniki R/i Rmd w skonfigurowanym zadaniu R 4.x.

Oddzielić symbole zastępcze w szablonach początkowych od ukończonych rozwiązań. Jasno określić wymagania dotyczące zewnętrznych zbiorów danych i korzystać z dozwolonych buforowanych zestawów testowych lub dedykowanych zadań z dostępem do danych; nigdy nie tworzyć pozornie pomyślnego wyniku przez pomijanie nieudanych komórek kodu, globalne wyciszanie ostrzeżeń ani ciche użycie innego zbioru danych. Nie udostępniać danych uwierzytelniających ani ograniczonych zbiorów danych w ramach wykonywania PR z forków. Ten zbiorczy przepływ pracy jest jedynie propozycją; #1103 edytuje dwa istniejące przepływy pracy, a nie proponowaną nową bramkę.

## Dodatek: dowody i zależności

Dane maszynowe z dowodami zachowano w prywatnych artefaktach sesji: inwentarz bazowy, wyniki dla wszystkich 51 notatników/czasy/logi, wyodrębnione wyniki kontroli łączy, końcowe wyniki przeglądu w przeglądarce, przebiegi dla kandydatów PR, kontrole skrótów przepływów pracy, wersje zależności/nieaktualne wyniki i opublikowane identyfikatory przeglądów. Surowe dane JSON alertów bezpieczeństwa, prywatne notatki dotyczące advisory i pobrane dane korpusów **nie są** zatwierdzane wraz z tym raportem.

Wygenerowane sekcje poniżej ujawniają wyłącznie niewrażliwe dane o wykonaniu/zależnościach/i łączach. Zablokowana lub nieudana kontrola jest celowo zachowana, zamiast zastępować ją podsumowaniem sugerującym sukces.

<!-- GENERATED_EVIDENCE -->

### A. Inwentarz zależności i decyzje dotyczące wersji

Importy Python poniżej są przypisane do dystrybucji, jeśli ma to zastosowanie. Moduły biblioteki standardowej i lokalne moduły repozytorium są rozdzielone; inwentarz importów oparty na analizie leksykalnej nie wykryje każdej możliwej zależności ładowanej dynamicznie. Zainstalowane wersje opisują izolowane środowisko przeglądu, a nie uniwersalny plik blokady zatwierdzony w repozytorium.

Maszynowo czytelny [inwentarz zależności](../../REVIEW_DEPENDENCIES.json) zawiera mapowania importów według źródeł/i pakietów R, każdy wpis z obu plików blokady npm (bez poświadczeń rejestru/adresy URL), manifesty bezpośrednie, wymagania i izolowane środowisko walidacyjne. Wartości SHA-256 plików blokady wiążą ten inwentarz ze sprawdzonymi plikami.

| Zaimportowany element główny | Dystrybucja / zainstalowana wersja | Pliki źródłowe |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Biblioteka standardowa Pythona | 1 |
| `collections` | Biblioteka standardowa Pythona | 5 |
| `common` | moduł lokalny dla repozytorium | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Biblioteka standardowa Pythona | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Biblioteka standardowa Pythona | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Biblioteka standardowa Pythona | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Biblioteka standardowa Pythona | 2 |
| `random` | Biblioteka standardowa Pythona | 8 |
| `rlboard` | moduł lokalny dla repozytorium | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Biblioteka standardowa Pythona | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Biblioteka standardowa Pythona | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Biblioteka standardowa Pythona | 4 |
| `zipfile` | Biblioteka standardowa Pythona | 4 |

Jedyny znaleziony w zakresie plik wymagań Pythona śledzony przez system kontroli wersji to `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, bez przypiętych wersji. Inne lekcje opierają się na instrukcjach/importu, a nie na kompletnym wspólnym pliku blokady zależności.

**Bezpośredni wykaz pakietów R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Nie zweryfikowano wersji/ani ich przestarzałego statusu bez R; pakiety zależne instalowane przez te metapakiety nie są tutaj niezależnie przypięte.

| manifest npm | Bezpośrednia zależność | Zadeklarowany zakres |
|---|---|---|
| `package.json` (zależności deweloperskie) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (zależności) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (zależności) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (zależności) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (zależności deweloperskie) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (zależności deweloperskie) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (zależności deweloperskie) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (zależności deweloperskie) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (zależności deweloperskie) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (zależności deweloperskie) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (zależności deweloperskie) | `vue-eslint-parser` | `^10.0.0` |

Wykaz obejmuje pliki blokady w katalogu głównym i quizu. Manifest PDF w katalogu głównym deklaruje docsify-to-pdf 0.0.5; rejestr również wskazał 0.0.5 jako najnowszą wersję, co nie dowodzi, że jego zależności pośrednie ani generowanie PDF są bezpieczne. Problem z audytem pozostaje nierozwiązany.

| Zależność quizu zgłoszona przez npm outdated | Bieżąca | Oczekiwana | Najnowsza w rejestrze |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/kompilator 3.6 RC i Vue I18n 12 alpha nie zostały przyjęte. Router 5 i ESLint 10 to dodatkowe kandydatury do aktualizacji do głównej wersji, których nie zaktualizowano po cichu ani nie przedstawiono jako przetestowanych podczas walidacji z Routerem 4 / i ESLint 9. Wszystkie istniejące zadeklarowane zakresy były spełnione. Jedynym zainstalowanym pakietem Pythona zgłoszonym jako nieaktualny był mpmath 1.3.0 wobec 1.4.1; zainstalowany SymPy wymaga `mpmath>=1.1.0,<1.4`, więc bezrefleksyjna aktualizacja naruszyłaby to ograniczenie.

**Przestarzałe/odtworzone interfejsy:** sklearn `multi_class`godzinowe w pandas `H` i `as_matrix`w NumPy `np.float`typów mieszanych `corr`w seaborn `FacetGrid(size=...)` i pozycyjne `lineplot`w TextBlob `translate`starsze kontrakty reset/step/renderowania. W przejrzanych anglojęzycznych źródłach szeregów czasowych nie znaleziono wywołania `mean_squared_error(squared=...)` , dlatego nie wprowadzono spekulacyjnego zamiennika.

**Przeglądarkowe/zależności CDN:** Docsify 4.13.1 zaobserwowano w czasie działania. Plik HTML dotyczący kuchni odwołuje się do ONNX Runtime Web 1.9.0. Rzeczywista aplikacja przeglądarkowa załadowała ten/model środowiska uruchomieniowego, odrzuciła pusty wybór i zwróciła japanese dla sosu sojowego, zgodnie z natywną inferencją ONNX. Te testy dymne nie dowodzą poprawności wszystkich kombinacji, dokładności, integralności CDN ani obsługi przyszłych wersji przeglądarek.

### B. Rejestr wykonania oryginalnych notebooków

Są to wyniki pierwotnej wersji bazowej, a nie zaktualizowane sumy po niezależnych poprawkach. Czasy dotyczą procesów poszczególnych notebooków i nie sumują się do całkowitego czasu rzeczywistego.

| Notebook | Wynik bazowy | Sekundy |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | niepowodzenie | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | zablokowane — R niedostępne | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | powodzenie | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | powodzenie | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | zablokowane — R niedostępne | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | powodzenie | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | powodzenie | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | zablokowane — R niedostępne | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | powodzenie | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | powodzenie | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | zablokowane — R niedostępne | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | powodzenie | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | niepowodzenie | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | powodzenie | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | powodzenie | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | zablokowane — R niedostępne | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | powodzenie | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | powodzenie | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | zablokowane — R niedostępne | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | niepowodzenie | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | powodzenie | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | zablokowane — R niedostępne | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | powodzenie | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | powodzenie | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | powodzenie | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | powodzenie | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | zablokowane — R niedostępne | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | niepowodzenie | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | powodzenie | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | zablokowane — R niedostępne | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | niepowodzenie | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | niepowodzenie | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | niepowodzenie | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | niepowodzenie | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | niepowodzenie | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | niepowodzenie | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | niepowodzenie | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | niepowodzenie | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | niepowodzenie | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | niepowodzenie | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | powodzenie | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | niepowodzenie | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | powodzenie | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | niepowodzenie | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | niepowodzenie | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | niepowodzenie | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | niepowodzenie | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | niepowodzenie | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | niepowodzenie | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | niepowodzenie | 41.7 |
| `PyTorch_Fundamentals.ipynb` | powodzenie | 18.6 |

Dziewięć źródeł Rmd również ujęto w wykazie, ale ich nie renderowano. Surowe błędy, ostrzeżenia i wykonane kopie pozostają prywatne. Niektóre oryginalne notebooki wewnętrznie ukrywają ostrzeżenia, więc rejestrowanie ostrzeżeń nie jest wyczerpujące. Komunikaty/pętli zdarzeń Jupyter w systemie Windows oraz niekrytyczne ostrzeżenia modeli nie zostały błędnie oznaczone jako skuteczne usunięcie przestarzałych elementów.

### C. Zewnętrzne adresy zwracające 404/410 w wersji bazowej

Kod statusu HTTP to migawka, a nie dowód trwałego wycofania. Adresy URL pokazano jako kod, aby ten aneks z dowodami nie przedstawiał znanych błędnych miejsc docelowych jako polecanych odnośników do materiałów edukacyjnych. Jedenaście wycofanych adresów docelowych quizów R zastąpiono w #1099; pozostałe adresy z wersji bazowej nadal wymagają selekcji i ponownej weryfikacji./ponownej weryfikacji.

| Status | Oryginalny adres docelowy |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Cztery brakujące odwołania wewnętrzne obejmowały dwie ścieżki do obrazów w notebooku R dotyczącym regresji (`../images/slope.png`, `../images/calculation.png`) oraz brakujące odwołanie `https://` do adresu URL janitor w notebooku R i pliku Rmd. #obejmuje te ścieżki i powiązane ścieżki z wcześniejszych lekcji; nie uznano go za już scalony.

### D. Powtarzalne rodziny poleceń i ograniczenia

Zachowane skrypty sesji rejestrują dokładne argumenty i przygotowanie kopii tymczasowych. Poniżej przedstawiono rodziny poleceń, a nie twierdzenie, że każde opcjonalne wywołanie zakończyło się powodzeniem.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Polecenia quizu podane powyżej przeszły pomyślnie na nowym grafie; test zasobów produkcyjnych przeszedł dwukrotnie. Udokumentowana `/ml-test/` kompilacja z ustawioną ścieżką bazową oraz trasa w przeglądarce również przeszły pomyślnie. Stary, zamrożony zestaw testowy proxy PR-1089 nie jest ogólnym testem Vite i nie przedstawiano go jako testu, który przeszedł pomyślnie dla nowej aplikacji.

Klasyfikacja kandydatów/Uruchomienia związane z uczeniem ze wzmocnieniem wykonywano na kopiach tymczasowych. Polecenia instalacyjne pominięto, aby uniknąć modyfikowania współdzielonego środowiska walidacyjnego; mieszane komórki instalacyjne i/importowe zachowały swoje instrukcje importu. Pętli treningowych nie skrócono. Początkowy błąd Gym po pominięciu importu oraz przekroczenie limitu czasu przez Q-learning przy krótkim budżecie wynikały z nieprawidłowego budżetu zestawu testowego;/kwestie te skorygowano. Końcowe wyniki pełnych uruchomień odnotowano osobno, a nie pominięto.

Rozwiązanie analizy sentymentu przeszło później pomyślnie wszystkie sześć komórek po przygotowaniu lokalnej książki z domeny publicznej, Project Gutenberg, o numerze 1342, i zainstalowaniu zasobu `punkt_tab` NLTK. Ten lokalny zestaw testowy nie został zatwierdzony w repozytorium i różni się od pomyślnego żądania do zewnętrznej usługi tłumaczeniowej, które ograniczono z powodu limitu żądań.

Audyt npm w katalogu głównym zakończył się niepowodzeniem; renderowanie R,/uruchomienia jądra, kompilacja kontenera, pełne rozwiązania dotyczące recenzji hoteli oraz pojedyncze, zbiorcze ponowne uruchomienie wszystkich elementów po poprawkach pozostają nieukończone. Te braki uniemożliwiają ogólne stwierdzenie, że wszystko działa poprawnie lub że rozwiązano wszystkie problemy z bezpieczeństwem.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->