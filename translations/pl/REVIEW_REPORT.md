# Przegląd kondycji repozytorium

Data przeglądu: **9 grudnia 2026 r.**. Pierwotna wersja bazowa: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Późniejsze poprawki i walidacje kandydatów przeprowadzono na indywidualnie wskazanych gałęziach opisanych poniżej; nie jest to **jedna** kompletna certyfikacja wszystkich samouczków po poprawkach.

Przegląd przeprowadzono zgodnie z `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, oraz `TROUBLESHOOTING.md`. Płytkie klonowanie z wybranymi katalogami wykluczyło wygenerowane pliki `translations/` i `translated_images/`. Poprawki dotyczą wyłącznie źródeł angielskich; wygenerowane tłumaczenia programu nauczania trzeba ponownie zsynchronizować za pomocą Co-op Translator. Zachowano istniejących autorów, podziękowania, licencje oraz miejsca na ćwiczenia dla uczących się.

## 1. Podsumowanie dla kierownictwa

**Ogólna kondycja: 5/10, wstępnie.** To ocena opiekuna projektu, a nie statystyczny wynik jakości. Wykonanie, poprawność techniczna, odnośniki, walidacja bezpieczeństwa i automatyzacja utrzymania otrzymują po 1/2: potwierdzono istotne usprawnienia, ale żadna z tych dziedzin nie została w pełni zweryfikowana. Wyniku nie należy traktować jako zgody na wydanie.

Początkowy rejestr wykonania obejmuje **51 notatników: 20 zakończyło się powodzeniem, 22 niepowodzeniem, a 9 zostało zablokowanych z powodu braku R**. Spośród 42 notatników Pythona początkowo ukończono 20; puste ćwiczenia uwzględniono w tych surowych liczbach. Późniejsze, ukierunkowane ponowne uruchomienia zweryfikowały naprawione rozwiązania, przywróconą strukturę materiałów początkowych, rzeczywiste predykcje Flask, wnioskowanie ONNX, aplikację quizową i nawigację Docsify. Pomyślne sprawdzenie pustego materiału początkowego to jedynie test parsowania/i wykonania, a nie ukończenie lekcji.

Utworzono dziewięć ukierunkowanych PR-ów z poprawkami. GitHub później zgłosił, że wszystkie dziewięć scalono; scalenia nastąpiły poza poleceniami scalania tej sesji. Wszystkie 25 wcześniej otwartych PR-ów poddano przeglądowi z zabezpieczeniem przed zmianą gałęzi bazowej; dwa przeglądy dotyczące wykonania zaktualizowano po zakończeniu długotrwałych uruchomień. Siedem pierwotnych zgłoszeń nadal pozostaje otwartych; poniżej podano ich status i przygotowane komentarze.

### 10 najważniejszych pozostałych zagrożeń i decyzji

1. **Wyciek danych podczas ewaluacji:** Dane klasyfikacyjne są nadpróbkowane przed podziałem na zbiór treningowy/i testowy w pierwotnym źródle. #1069 zawiera zasadniczą poprawkę; łączna walidacja Pythona z #1070 zakończyła się powodzeniem, ale nadal wymaga przeglądu opiekuna.
2. **Niekompletna kwalifikacja międzyjęzykowa:** nie wykonano dziewięciu notatników R ani nie wyrenderowano dziewięciu źródeł Rmd/. Zgodności pakietów R ani kodu HTML wygenerowanego przez R nie można certyfikować na podstawie uruchomień Pythona.
3. **Przestarzałe API uczenia ze wzmocnieniem:** #Rozwiązanie Gymnasium z 1087 wykonuje się, ale migracja nadal wymaga przeglądu w ramach istniejącego PR-a dotyczącego funkcjonalności. Średnia nagroda z jednego stochastycznego uruchomienia wyniosła 190.17; nie dowodzi to, że rozwiązano CartPole-v1.
4. **Nierozstrzygnięte zaległości dotyczące bezpieczeństwa:** w wersji bazowej było 26 alertów Dependabot i 60 alertów skanowania kodu. Lokalne czyste audyty wybranych środowisk nie zamykają tych alertów ani nie potwierdzają bezpieczeństwa całego repozytorium.
5. **Wygenerowany kod HTML R:** 57 alertów skanowania kodu dotyczy wygenerowanego kodu HTML R/i zawartości dostawców. Wygeneruj ponownie przy użyciu obsługiwanego łańcucha narzędzi R i ponownie przeskanuj; nie edytuj ręcznie dołączonych/zminifikowanych bibliotek.
6. **Zewnętrzne wymagania dotyczące danych:** Rozwiązania dotyczące opinii o hotelach wymagają osobno pobranego zbioru danych Kaggle oraz plików pochodnych. Nie pominięto wymagań dotyczących uwierzytelniania, licencji ani pobierania zbioru danych.
7. **Semantyka ARIMA:** godzinowa/zgodność tensora została naprawiona, ale korekty osi horyzontu w pliku README/w #1072 pozostają osobną decyzją do przeglądu. Nie scalaj tabeli z dodatkowym celem w #1065.
8. **Pozostałe zaległości dotyczące odnośników:** 29 unikatowych celów zewnętrznych początkowo zwracało błędy 404/410, a 32 nie udało się zweryfikować. Zastąpiono jedenaście wycofanych adresów quizu R, ale pełnego skanowania odnośników nie powtórzono na jednej, końcowej, łącznej rewizji.
9. **Niekompletne bramki automatyczne:** bieżące przepływy pracy kompilacji nie kwalifikują wszystkich rozwiązań Pythona/i R, wymagań dotyczących zbiorów danych ani odnośników przy każdym PR-ze. Automatyczne scalanie w repozytorium jest wyłączone; nie obchodzono tego ograniczenia.
10. **Pochodzenie artefaktów wydania nadal opiera się na szablonach:** połączenie wyjściowe SLSA zostało naprawione, ale przepływ pracy nadal tworzy artefakty zastępcze. Opiekun musi wybrać rzeczywiste obiekty wydania albo wycofać nieużywany szablon.

### Środowisko i zakres

| Obszar | Zmierzony wynik |
|---|---|
| Python | Odizolowane środowisko Python 3.11.14; wykonanie źródeł w tymczasowych kopiach |
| Główny testowany stos | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Inne testowane środowiska uruchomieniowe | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / kontener | `Rscript` niedostępny; niedostępny silnik Linux Dockera. Nie deklarujemy kompilacji R 4.x ani devcontainera |
| Integralność quizów | 52 angielskie identyfikatory quizów, 156 pytań, dokładnie jeden klucz odpowiedzi na pytanie |
| Zestawienie odnośników | 1 409 wystąpień wyodrębnionych odnośników; 570 unikatowych zewnętrznych adresów URL: 509 działa, 29 zwraca HTTP 404/410, 32 zablokowane/nieweryfikowalne; cztery rzeczywiście brakujące cele wewnętrzne |
| Docsify | Wyrenderowano wersję 4.13.1; pasek boczny strony głównej zawierał 19 odnośników; nawigacja lekcji regression-tools została wyrenderowana z 15 odnośnikami paska bocznego i identyfikatorami quizów 9/10 |
| Przegląd treści | Ukierunkowany przegląd techniczny błędów, API, kolejności ewaluacji, semantyki prognoz i quizów; nie jest to wyczerpująca, niezależna weryfikacja każdego stwierdzenia, wykresu ani informacji o autorstwie |

Zależności/zestawienie importów obejmuje pomocnicze elementy Pythona i komórki notatników, manifest wymagań Pythona, oba manifesty npm/pliki blokad oraz deklaracje bibliotek R. Poniższe liczby i przestarzałe API są wiarygodniejsze niż założenie, że każda zadeklarowana zależność jest niezależnie przypięta lub przetestowana.

## 2. Wyniki dla poszczególnych lekcji

Tabela odróżnia wykonane rozwiązanie od materiału początkowego zawierającego ćwiczenia. **Zablokowane R** oznacza, że nie zakwalifikowano ani notatnika R, ani odpowiadającego mu pliku Rmd. **N/D** oznacza brak odpowiadającego notatnika dla tej lekcji, a nie niezależną certyfikację jej treści.

Kolumna uszkodzonych odnośników zlicza unikatowe cele zewnętrzne zwracające błędy 404/410 w pierwotnym zrzucie w obrębie drzewa danej lekcji. Zero nie wyklucza zablokowanych żądań, treści typu soft-404, ogólnych odnośników do strony głównej quizu ani brakujących celów wewnętrznych. Wszystkie 26 ocenianych par angielskich plików README z quizami naprawiono i sprawdzono pod kątem zgodności z aktualnymi tytułami w #1097.

| Lekcja | Uruchomienia (Python/R) | Problemy z poprawnością / ograniczenia | Przestarzałe API | Uszkodzone odnośniki, wersja bazowa | Działanie |
|---|---|---|---|---:|---|
| 1. Wprowadzenie do ML | N/D / N/D | Trzy zagadnienia w quizie wymagały precyzyjniejszego sformułowania; nie stwierdzono, że całe ML symuluje mózg | W ukierunkowanym przeglądzie treści nie ustalono żadnych | 0 | #1104 zmienia cztery angielskie ciągi quizu |
| 2. Historia ML | N/D / N/D | Nie ustalono żadnego ukierunkowanego defektu technicznego; twierdzenia historyczne nie zostały w pełni zweryfikowane na podstawie źródeł | N/D | 0 | Naprawiono odnośniki w quizie; pozostawić do dalszego przeglądu treści |
| 3. Sprawiedliwość | N/D / N/D | Zamienniki zasobów dotyczących odpowiedzialnej AI niezależnie rozwiązano | Wycofane adresy zasobów | 0 | #1046 poddano przeglądowi; automatyczne scalanie odrzucone zgodnie z zasadami repozytorium |
| 4. Techniki ML | N/D / N/D | Nie ustalono ukierunkowanego defektu; nie jest to pełna certyfikacja poprawności | N/D | 0 | Naprawiono odnośniki w quizie |
| 5. Narzędzia regresji | Rozwiązanie przeszło test; przywrócony test materiału początkowego również przeszedł / R zablokowane | Puste materiały początkowe muszą pozostać ćwiczeniem, a nie skopiowanym rozwiązaniem | Brak problemów blokujących rozwiązanie w Pythonie | 1 | #1096 scalono; nadal wymagana walidacja R |
| 6. Dane do regresji | Materiał początkowy Pythona/rozwiązanie przeszło test / R zablokowane | Nie ustalono nowego błędu wykonania | Nie znaleziono blokujących problemów API w Pythonie | 0 | Zachować rozróżnienie między wynikiem rozwiązania a ćwiczeniem dla początkujących |
| 7. Regresja / liniowa i wielomianowa | Python przeszedł test / R zablokowane | Proponowany zamiennik w #1057 wskazuje sekcję transformacji logarytmicznej | Odnośnik do zasobu, nie API modelu | 3 | Opublikowano sugestię kotwicy odnośnika do wielomianu w tekście; #1048 obejmuje kilka odnośników R/i obrazów |
| 8. Regresja logistyczna | Python przeszedł test / R zablokowane | Nie ustalono nowego błędu wykonania | Usunięty cel dokumentacji pandas wymaga właściwie dopasowanego zamiennika | 1 | Zachować semantykę modelu; dokończyć kwalifikację R/i odnośników |
| 9. Aplikacja internetowa UFO | Rozwiązanie przeszło test; test materiału początkowego również / N/D | Testy rzeczywistych predykcji/i kolejności cech przeszły po walidacji/oraz poprawkach konfiguracji; bez twierdzeń o poprawności | W niezmienionym notatniku treningowym nadal występują ostrzeżenia | 0 | #1096 i #1100 scalono |
| 10. Wprowadzenie do klasyfikacji | Rozwiązanie przeszło test; ponownie uruchomiono je też z proponowanymi poprawkami / R zablokowane | SMOTE należy stosować po podziale oryginalnych danych; stary zrównoważony plik CSV trzeba wygenerować ponownie | Korekta kolejności ewaluacji, a nie tylko składni | 2 | #1069 sprawdzono; cztery łączne uruchomienia rozwiązania w Pythonie zakończyły się powodzeniem |
| 11. Pierwsze klasyfikatory | Wersja bazowa nie przeszła testu; proponowane rozwiązanie przeszło / R zablokowane | Zachować jawny zamiar użycia OvR, usuwając przestarzały argument | Usunięto `multi_class` | 3 | #1070 + #Łączne uruchomienie 1069 zakończyło się powodzeniem; nie jest to niezależne CI gałęzi PR-a |
| 12. Więcej klasyfikatorów | Rozwiązanie przeszło test; ponowne uruchomienie proponowanej wersji również / R zablokowane | Dziedziczy problem z kolejnością ewaluacji/danych klasyfikacyjnych | Nie ustalono osobnego, blokującego problemu API | 2 | #1069; nadal wymagana kwalifikacja R i odnośników do źródeł |
| 13. Zastosowania klasyfikacji | Rozwiązanie przeszło test; wnioskowanie ONNX w trybie natywnym i przeglądarkowym również / N/D | To samo ryzyko wycieku danych; test wnioskowania nie jest walidacją poprawności | Istniejące środowisko CDN przeglądarki również wczytało model | 0 | #1069 sprawdzono; wektor sosu sojowego dał wynik `japanese` w obu środowiskach uruchomieniowych |
| 14. Wizualizacja grupowania | Wersja bazowa nie przeszła testu; naprawione pełne rozwiązanie przeszło / R zablokowane | Ograniczyć korelację do cech numerycznych | `corr` typy mieszane; seaborn `FacetGrid(size=...)` | 3 | #1098 scalono; niezmienniki wykresu/numerycznego przeszły test |
| 15. K-means | Wersja bazowa nie przeszła testu; naprawione pełne rozwiązanie przeszło / R zablokowane | Notatnik testera błędnie klasyfikuje ciągły cel; celowo go nie przeprojektowano | Pozycyjne argumenty seaborn `lineplot`; komórka tekstowa oznaczona jako Python | 2 | #1098 scalono; kontrole łokcia/i grup przeszły; decyzja dotycząca modelowania testera nadal jest wymagana |
| 16. Wprowadzenie do NLP | N/D / N/D | Oprócz pakietów Pythona trzeba zainstalować zasoby NLTK | Korpusu/wymagania dotyczące zasobów | 0 | Nie traktować instalacji pakietu jako instalacji korpusu |
| 17. Zadania NLP | N/D / N/D | Nie sformułowano ukierunkowanego twierdzenia o wykonaniu przykładów zawierających wyłącznie tekst | Wycofany zewnętrzny cel zasobu/korpusu | 1 | Opracować zamiennik zasobu |
| 18. Tłumaczenie / analiza sentymentu | W wersji bazowej brakowało lokalnego tekstu; wszystkie sześć komórek rozwiązania przeszło później test po spełnieniu wymagań wstępnych / N/D | Książka z domeny publicznej + `punkt_tab` wymagane; zastępcza usługa tłumaczeniowa ograniczyła liczbę żądań | Usunięto `TextBlob.translate()` z tekstu | 0 | #1071/#1062 sprawdzono; zgoda na zależność nierozstrzygnięta prywatnie |
| 19. Opinie o hotelach 1 | Test materiału początkowego przeszedł; rozwiązanie zablokowane przez wymagania wstępne / N/D | Wymagany zbiór danych Kaggle; pełne rozwiązanie niezakwalifikowane | Brak wniosków o API poza blokadą związaną z danymi | 0 | #1096 scalono; pozyskać dozwolony zbiór danych i ponownie uruchomić |
| 20. Opinie o hotelach 2 | Test materiału początkowego przeszedł; trzy rozwiązania zablokowane przez wymagania wstępne / N/D | Źródłowe/przefiltrowane dane hoteli są wymagane; poprawność wyników niezweryfikowana | Brak wniosków o API poza blokadą związaną z danymi | 0 | #1096 scalono; wykonać wszystkie etapy po przygotowaniu dozwolonych danych |
| 21. Wprowadzenie do szeregów czasowych | Wersja bazowa nie przeszła testu; pełne naprawione rozwiązanie przeszło w 46.25 s / N/D | Zweryfikowano dokładne zachowanie wejścia o rozmiarze 26 304 wierszy | Wielkie litery w oznaczeniu częstotliwości godzinowej | 0 | #1101 scalono; objęto wszystkie kopie funkcji pomocniczych |
| 22. ARIMA | Wersja bazowa nie przeszła testu; pełne rozwiązanie zgodności przeszło w 581.67 s / N/D | Kwestia horyzontu/w tekście/i osi pozostaje osobna; zgłoszony MAPE zależy od uruchomienia | `H` częstotliwości, usunięto `as_matrix` | 0 | #1101 scalono; #1072 sprawdzono, #zażądano zmian w 1065 |
| 23. SVR | Wersja bazowa nie przeszła testu; rozwiązanie przeszło w 45.81 s / N/D | Działający notatnik celowo kończy się na `x_train, y_train = None`; nie jest to defekt ukończonego rozwiązania | Usunięto `as_matrix`, domyślne ustawienia godzinowe | 0 | #1101 scalono; ostrzeżenie dotyczące nazw cech nadal występuje |
| 24. Q-learning | Wersja bazowa nie przeszła testu; oba proponowane rozwiązania przeszły / N/D | Główny przebieg 78.5 s, zadanie 156.9 s; stochastyczne czasy i wyniki nie są gwarantowane jako deterministyczne | Usunięto `np.float`; wcięcie w README | 0 | #1088 sprawdzono na podstawie końcowych dowodów pełnego uruchomienia |
| 25. Gym | Wersja bazowa nie przeszła testu; pełne proponowane rozwiązanie przeszło w 1,207.9 s / N/D | 100 000 epizodów treningowych; średnia nagroda ewaluacyjna 190.17/100 epizodów, nie twierdzenie o rozwiązaniu zadania | Gym na Gymnasium; API reset/step/render | 1 | #API #1087 sprawdzono; połączono |
| 1082; interfejs pulpitu niezweryfikowany | 26. Zastosowania w świecie rzeczywistym/N / D/N | D | Nie ustalono ukierunkowanego defektu technicznego/Wycofane zasoby dotyczące wdrożenia | 2 | i segmentacji |
| Naprawiono odnośniki do quizów; nadal trzeba wybrać zasób | Dodatkowy postscriptum dotyczący debugowania/N / D/N | D | Brak zdefiniowanej angielskiej pary quizów; nie należy wymyślać ani ponownie wykorzystywać niezwiązanych identyfikatorów oceniania/N | 0 | Właściciel programu nauczania musi zdecydować, czy to oceniana lekcja, czy nieoceniany dopisek |
| Dodatek: podstawy PyTorch | Pełny notebook przeszedł test w 18,6 s / N/A | Wykonanie nie stanowi pełnej certyfikacji treści dydaktycznej/treści | Brak blokującego API w testowanym PyTorch | Zobacz spis w katalogu głównym | Zachowaj osobno od 26 klasycznych ocen z uczenia maszynowego |

Wszystkie 27 plików/README z postscriptami lekcji zawierało oznaczenie zadania/wyzwania/albo sprawdzianu wiedzy. Ta kontrola strukturalna nie dowodzi jakości ani kompletności każdego ćwiczenia. Nawigacja główna wymienia 25 ponumerowanych lekcji i dwa postscripty, podczas gdy repozytorium opisuje 26 ocenianych lekcji; wyjaśnij tę prezentację bez zmieniania autorstwa ani wymyślania ocen.

### Kontrole aplikacji

Naprawa Flaska obejmuje dziesięć ukierunkowanych testów wykorzystujących model wytrenowany na podstawie właściwego notebooka z rozwiązaniem, w tymczasowym drzewie danych. Testy obejmują poprawne/przestawione/dziesiętne cechy, dokładną liczność, brakujące/nadmiarowe/zduplikowane/nienumeryczne/nieskończone/dane wejściowe poza zakresem, granice włącznie, lokalizację modelu przy uruchomieniu z innego katalogu roboczego, instrukcje dotyczące brakującego modelu oraz bezpośrednie uruchomienie bez trybu debugowania. Stary śledzony plik pickle nie został zastąpiony ani przedstawiony jako przenośny model.

Model ONNX do klasyfikacji z użyciem zastosowanego modelu załadował się w ONNX Runtime 1.32.0 i zwrócił `thai` dla testowego wejścia z wektorem zerowym typu float32 o kształcie `(1, 380)`. Prawdziwa aplikacja przeglądarkowa również załadowała środowisko uruchomieniowe CDN/model: wybranie sosu sojowego dało wynik `japanese`, zgodny z inferencją natywną przy ustawionej cesze 327. Pusty wybór wyświetlił oczekiwany komunikat walidacyjny; nie zarejestrowano błędów inferencji. Są to kontrole załadowania,/wejścia/wyjścia i działania interfejsu, a nie walidacja dokładności ani wszystkich kombinacji danych wejściowych.

## 3. Analiza zgłoszeń

Pobrano wszystkie siedem otwartych zgłoszeń za pomocą `gh issue list --state open --limit 500` oraz ustrukturyzowanych pól. Wszystkie siedem pozostaje aktualnych w odniesieniu do właściwej pierwotnej wersji bazowej; żadnego nie zamknięto po cichu jako nieaktualnego ani nie oznaczono jako naprawionego tylko dlatego, że istnieje potencjalne PR.

Poniższe komentarze to wersje robocze, a nie opublikowane komentarze do zgłoszeń. Etykiety są rekomendacjami, a nie stwierdzeniem, że zostały zastosowane. W publicznych komentarzach do zgłoszeń nie należy umieszczać informacji o podatnościach.

| # | Tytuł | Kategoria | Odtworzenie / stanu | Zalecane działanie |
|---|---|---|---|---|
| #1084 | Niedziałający link do zbioru danych z zadania (Licentia poetica / Emily Dickinson) | Niedziałający link / wymagane dane | Potwierdzono; zastępczy punkt końcowy PoetryDB zwrócił 446 rekordów wierszy, a lokalny test sentymentu zakończył się pomyślnie | Link #1085; przegląd opiekuna, następnie zamknąć po scaleniu/potwierdzono |
| #1081 | 8-Wzmocnienie/2-Gym nieaktualny | Błąd / zależność | Potwierdzono niezgodność ze starszym API; #potencjalne rozwiązanie 1087 wykonuje się w całości | Skonsolidować #1087/#1082; nie scalać migracji automatycznie |
| #1063 | 7-Szereg czasowy/2-Błędy ARIMA | Treść / poprawność prognoz | Potwierdzono problem z horyzontem/i wykresem, niezależny od naprawionej zgodności z pandas | Przejrzyj #1072; preferuj zamiast #1065; pozostaw otwarte do czasu zweryfikowania poprawki semantycznej |
| #1061 | nie znaleziono funkcji translate w textblob | Błąd / usunięte API | Potwierdzono w aktualnej wersji TextBlob; proponowana zamiana napotkała ograniczenie liczby żądań | Skonsolidować #1071/#1062; decyzja dotycząca zależności pozostaje niejawna |
| #1059 | multi_class używane w samouczku, przestarzałe w sklearn 1.5 | Błąd / usunięte API | Aktualne rozwiązanie nie działało; potencjalne rozwiązanie z jawnym OvR przeszło testy | Przejrzyj #1070 z #1069; preferuj zamiast #1060 |
| #1056 | Nieaktualny link w przykładzie regresji wielomianowej | Niedziałający link | Potwierdzono; proponowana nowa strona rozwiązuje problem, ale prowadzi do błędnej sekcji | Zastosuj sugestię w tekście w #1057; odpowiednie małe zadanie dokumentacyjne, ma już aktywne PR |
| #1055 | SMOTE przed train_test_split zniekształca ocenę | Treść / poprawność oceny | Potwierdzono; próbki syntetyczne nie mogą trafiać do rozkładu testowego | Przejrzyj #1069, ponownie wygeneruj dane i przejrzyj metryki; zmiana modelowania nieodpowiednia jako zadanie dla początkujących |

**Wersja robocza dla #1084:** „Dziękujemy za zgłoszenie. Link do korpusu w zadaniu wymaga zastąpienia. Sprawdziłem punkt końcowy PoetryDB zaproponowany w #1085: JSON udostępnia tytuły i wersy wierszy, a zapisany do pliku/przykład analizy sentymentu TextBlob działa. Prosimy o przejrzenie tej ukierunkowanej zamiany; zgłoszenie powinno pozostać otwarte, dopóki aktualizacja zadania nie zostanie scalona i potwierdzona”

**Wersja robocza dla #1081:** „Potwierdzono w aktualnych zależnościach. Pełne rozwiązanie #1087 działa teraz z Gymnasium, łącznie ze 100 000 epizodów treningowych i wyjściem GIF w środowisku bez interfejsu graficznego. Potwierdza to możliwość wykonania, a nie wynik rozwiązania zadania ani renderowanie na komputerze. Prosimy o skonsolidowanie nakładających się zmian z #1082 i zamknięcie tego zgłoszenia dopiero po sprawdzeniu i scaleniu migracji”

**Wersja robocza dla #1063:** „Potwierdzono. Poprawki zgodności w #1101 same w sobie nie rozwiązują problemów semantycznych dotyczących celu prognozy i wykresów w README. #1072 uwzględnia te kwestie; #1065 dodaje natomiast dodatkowy cel dla horyzontu trzyetapowego. Przed zamknięciem prosimy zweryfikować horyzonty 1 i 3 oraz zadbać o spójność README i rozwiązania”

**Wersja robocza dla #1061:** „Potwierdzono: aktualna wersja TextBlob nie udostępnia już translate(). #1071 oferuje osobną zależność do tłumaczenia, natomiast #1062 sprawia, że stare wywołanie nie działa. Podczas przeglądu żądanie do działającego zamiennika zostało ograniczone, dlatego nie przedstawiamy go jako w pełni zakwalifikowanego. Przed zamknięciem prosimy ustalić obsługiwane podejście do opcjonalnej usługi”

**Wersja robocza dla #1059:** „Potwierdzono w aktualnym środowisku scikit-learn. Po zastosowaniu #1070 oraz osobnej poprawki kolejności oceny w #1069 wszystkie cztery rozwiązania klasyfikacyjne w Pythonie wykonują się. To dowód uzyskany na podstawie łącznego zestawu poprawek, a nie CI niezależnie dla głównej rewizji PR. Prosimy przejrzeć zmianę na jawną klasę OneVsRestClassifier zamiast zachowywać przestarzałe podstawowe wywołanie”

**Wersja robocza dla #1056:** „Potwierdzono. Proponowana strona zastępcza w #1057 istnieje, ale wskazany fragment dotyczy transformacji logarytmicznej, a nie przykładów wielomianowych. Sugestia w tekście wskazuje teraz na aktualną sekcję dotyczącą przykładów regresji wielomianowej. Prosimy zastosować tę ukierunkowaną poprawkę i ponownie zsynchronizować wygenerowane tłumaczenia z wersją angielską”

**Wersja robocza dla #1055:** „Podział danych po resamplingu narusza rozkład danych do oceny. #1069 przenosi resampling do danych treningowych; wszystkie cztery notebooki z rozwiązaniami w Pythonie wykonują się z tą zmianą i #1070. Prosimy ponownie wygenerować pierwotny, niezbalansowany, oczyszczony plik CSV zamiast ponownie używać wcześniej zbalansowanego artefaktu oraz przejrzeć uzyskane metryki dla zbioru wstrzymanego przed zamknięciem tego zgłoszenia”

## 4. Przegląd pull requestów

Pierwotny spis wykorzystywał `gh pr list --state open --limit 200`. Przejrzano wszystkie 25 istniejących PR pod kątem zakresu, rewizji gałęzi head, kontroli, CLA, konfliktów,/stanu scalania, wygenerowanych tłumaczeń i wieku. Opinie wystawiano dopiero po potwierdzeniu, że PR nadal był otwarty przy sprawdzanej rewizji head; dla błędnego odnośnika do przykładów wielomianowych opublikowano rzeczywistą sugestię w tekście na GitHubie.

Kolumna CI poniżej zawiera kontrole zgłoszone przez GitHub w zarejestrowanym migawkowym stanie. Zaliczenie kontroli CLA lub CodeQL nie oznacza wykonania notebooka. Pierwotne metadane scalania wskazywały, że PR można scalić, ale blokowała go wymagana akceptacja/recenzenta; późniejsze odpowiedzi z listy czasami zwracały `UNKNOWN`, co nie dowodzi, że konflikt lub wymóg przeglądu przestał obowiązywać.

Wiek i brak aktywności to różnice w dniach kalendarzowych UTC do 9 grudnia 2026 r., obliczone na podstawie czasu utworzenia/i aktualizacji zarejestrowanych przed opublikowaniem tych recenzji. Nie są to pomiary w godzinach ani powód do automatycznego zamknięcia zasadnej poprawki.

<!-- PR_TABLE -->

| # | Tytuł | Wiek / dni bez aktywności | Migawka CI | Ryzyko | Decyzja / rzeczywista recenzja |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Naprawiono usunięcie np.float i błąd wcięcia w 1-QLearning | 8 / 8 | licencja/cla: SUKCES | Zmiana funkcjonalna lekcji | Pełny kandydat przeszedł testy; przegląd człowieka; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migracja lekcji 2-Gym ze starszego Gym do Gymnasium | 8 / 8 | licencja/cla: SUKCES | Migracja funkcjonalna; niedeterministyczne uczenie | Pełny kandydat przeszedł testy; skonsolidować #1082; przegląd człowieka; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Naprawiono godzinowe wczytywanie danych w pandas 3 | 8 / 8 | licencja/cla: SUKCES | Częściowe pokrycie zgodności | Zalecane zamknięcie; zastąpione przez scalone #1101; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Przywrócenie możliwości pobrania korpusu poezji do zadania analizy sentymentu NLP | 13 / 13 | licencja/cla: SUKCES | Niewielka zmiana dokumentacji zasobów danych | Punkt końcowy/sprawdzono lokalny sentyment; decyzja opiekuna; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Aktualizacja kodu w README dotyczącego klasteryzacji | 19 / 19 | licencja/cla: SUKCES | Mieszany zakres przepływu pracy; nieprawidłowy notebook | Wymagane zmiany; rozdzielić/usunąć zastąpione zmiany; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migracja przykładów Gym do Gymnasium | 31 / 18 | licencja/cla: OCZEKUJE | Nakładająca się migracja funkcjonalna | Skonsolidować z #1087; odrębna wersja head nie została uruchomiona; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | porządkowe(i18n): synchronizacja tłumaczeń z najnowszymi zmianami źródła | 33 / 32 | Analiza (actions): SUKCES; Analiza (javascript-typescript): SUKCES; Analiza (python): SUKCES; licencja/cla: OCZEKUJE; CodeQL: SUKCES | Wygenerowane tłumaczenia; poza zakresem edycji | Przegląd opiekuna tłumaczeń; bez automatycznego scalania; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Poprawiono cele prognozy ARIMA i osie wykresów | 33 / 0 | Analiza (actions): SUKCES; Analiza (javascript-typescript): SUKCES; Analiza (python): SUKCES; CodeQL: SUKCES; licencja/cla: SUKCES | Poprawność prognoz | Zasugerowano walidację/horyzontu i wykresu; przegląd człowieka; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Zastąpiono usunięte API tłumaczenia TextBlob | 33 / 0 | Analiza (actions): SUKCES; Analiza (javascript-typescript): SUKCES; Analiza (python): SUKCES; CodeQL: SUKCES; licencja/cla: SUKCES | Nowa usługa/zależność; ograniczenie liczby żądań w czasie działania | Zaproponowano zmiany; oczekuje decyzja dotycząca prywatnej zależności; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Zastąpiono przestarzały multi_class parametr LogisticRegression | 33 / 0 | Analiza (actions): SUKCES; Analiza (javascript-typescript): SUKCES; Analiza (python): SUKCES; CodeQL: SUKCES; licencja/cla: SUKCES | Usunięte API; zachować semantykę OvR | Łączne uruchomienia w Pythonie zakończone pomyślnie; przegląd człowieka; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Zastosuj SMOTE dopiero po podziale danych treningowych i testowych | 33 / 0 | Analiza (actions): SUKCES; Analiza (javascript-typescript): SUKCES; Analiza (python): SUKCES; CodeQL: SUKCES; licencja/cla: SUKCES | Wyciek danych z oceny / metryki | Łączne uruchomienia w Pythonie zakończone pomyślnie; recenzja/R człowieka; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Naprawiono tabelę wyników i wykresy w lekcji ARIMA | 33 / 33 | licencja/cla: SUKCES | Nieprawidłowy czwarty cel | Wymagane zmiany; preferować #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Naprawiono przykład TextBlob translate w 3-Translation-Sentiment | 35 / 33 | licencja/cla: SUKCES | Ćwiczenie nadal nie działa | Skonsolidować obsługiwane podejście z #1071; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Naprawa: multi_class błąd przestarzałego parametru | 38 / 32 | licencja/cla: SUKCES | Pozostawiono przestarzałe główne wywołanie | Wymagane zmiany; preferować #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Naprawiono niedziałający link do przykładów regresji wielomianowej (#1056) | 41 / 33 | licencja/cla: SUKCES | Błędny odnośnik do podsekcji | Wymagane zmiany; opublikowano zamianę w tekście; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licencja/cla: OCZEKUJE | Niezintegrowany, niezwiązany projekt główny | Zalecane zamknięcie lub osobna, wąsko określona propozycja; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Naprawiono pusty notebook, przywracając prawidłową strukturę JSON (#1010) | 62 / 33 | licencja/cla: OCZEKUJE | Działające rozwiązanie zastępuje ćwiczenie dla uczącego się | Zalecane zamknięcie; zastąpione przez #1096; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Naprawiono błędne ścieżki obrazów i linki w notebookach z rozwiązaniami w R | 63 / 33 | licencja/cla: SUKCES | Linki do dokumentacji w źródłach R | Zasugerowano ponowne bazowanie; renderowanie R niedostępne; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Zaktualizowano odnośnik do przykładów regresji wielomianowej STAT 501, wskazując bieżącą stronę | 72 / 33 | licencja/cla: SUKCES | Wygenerowane tłumaczenia; błędna podsekcja | Wymagane zmiany; skonsolidować poprawkę angielską; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Zastąpiono nieaktywny link Microsoft Responsible AI | 72 / 26 | licencja/cla: SUKCES | Trywialna zmiana odnośnika do zasobu | Odrzucono chronione automatyczne scalanie; decyzja opiekuna; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | naprawiono przestarzałe as_matrix użycie pandas | 88 / 33 | licencja/cla: SUKCES | Częściowa/zduplikowana zmiana funkcji pomocniczej | Zalecane zamknięcie; zastąpione przez #1101; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Dodaj do README krótkie wprowadzenie do GitHub Codespaces i plan ścieżek programowych | 88 / 33 | licencja/cla: SUCCESS | obszerne uzupełnienie konfiguracji/dodanie planu działania | sugerowany podział/doprecyzowanie wymagań; przegląd właściciela; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | poprawka(dokumentacji): aktualizacja formatowania tekstu w notatniku 2-Regression tools | 90 / 33 | licencja/cla: QUEUED | przykład zastępuje wersję początkową | zalecam zamknięcie; zastąpione przez #1096; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Zastąp as_matrix() za pomocą to_numpy() dla tablic | 121 / 33 | licencja/cla: SUCCESS | duplikat zmiany centralnego pomocnika | zalecam zamknięcie; zastąpione przez #1101; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Zastąp as_matrix() za pomocą to_numpy() dla zgodności | 121 / 33 | licencja/cla: SUCCESS | tylko jeden lokalny pomocnik | zalecam zamknięcie; zastąpione przez #1101; [KOMENTARZ](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Scalanie

Jedyna próba scalenia była zabezpieczona warunkiem `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, po sprawdzeniu jej wąskiego zakresu i miejsc docelowych zastąpienia. GitHub ją odrzucił, ponieważ automatyczne scalanie nie jest włączone w tym repozytorium. Nie podjęto następnie próby natychmiastowego scalenia, użycia alternatywnego API scalania, wymuszonego wypchnięcia ani obejścia zabezpieczeń.

Podczas tej sesji nie scalono automatycznie żadnej migracji głównej wersji, zmiany przepływu pracy, wygenerowanego PR-a z tłumaczeniami ani istotnej zmiany modelowania. Później GitHub zgłosił scalenia nowo otwartych PR-ów z poprawkami; ich bieżące stany podano poniżej, bez przypisywania tych zewnętrznych działań scalających temu przeglądowi.

## 5. Ustalenia i ograniczenia dotyczące bezpieczeństwa

Szczegóły poufnych wyników skanera i badania zakresu zastosowania zachowano w prywatnych artefaktach sesji. Nie opublikowano szczegółów podatności w publicznych zgłoszeniach. Prywatny projekt triage’u ukierunkowany na MSRC **nie jest** zgłoszonym ostrzeżeniem i nie twierdzi, że wyniki skanera zostały potwierdzone jako możliwe do wykorzystania podatności.

Stan bazowy obejmował **26 otwartych alertów Dependabot** (3 krytyczne, 8 o wysokim, 13 o średnim i 2 o niskim poziomie ważności), **60 otwartych alertów skanowania kodu** (43 o wysokim i 17 o średnim poziomie ważności), a w zapisanej odpowiedzi API nie zwrócono żadnych rekordów alertów skanowania sekretów. Wyniki różnych skanerów częściowo się pokrywają i nie należy ich sumować, by uzyskać liczbę odrębnych podatności możliwych do wykorzystania. Pusta odpowiedź skanowania sekretów nie dowodzi, że w historii nie ma żadnego sekretu.

| Poziom ważności | Obszar | Ustalenie / status dowodów | Poprawka lub następne działanie | PR |
|---|---|---|---|---|
| KRYTYCZNY / WYSOKI / ŚREDNI / NISKI, przypisany przez skaner | Alerty zależności | 26 alertów w stanie bazowym; nie ustalono, czy dotyczą całego repozytorium, ani czy zostały zamknięte | Ponownie zeskanować scalone grafy zależności; przeprowadzić prywatny triage pozostałych alertów dotyczących konkretnych manifestów | #1102 zastępuje graf zależności quizu, a nie wszystkie zależności repozytorium |
| WYSOKI / ŚREDNI, przypisany przez skaner | Skanowanie kodu | 60 alertów w stanie bazowym; 57 dotyczy wygenerowanego kodu HTML R/zawartości dostawców | Wygenerować ponownie przy użyciu obsługiwanego łańcucha narzędzi R i ponownie zeskanować; pozostałe rekordy dotyczące własnego kodu ocenić prywatnie | Bez zbiorczego odrzucania alertów ani ręcznego poprawiania zminifikowanych bibliotek |
| Ustalenie audytu zależności, a nie twierdzenie o możliwości wykorzystania podatności | Graf npm quizu | Pierwotny audyt: 41 ustaleń; nowy graf z blokadą wersji: zero zgłoszonych | Przeszły czysta instalacja, kompilacja, lint, testy ukierunkowane i pełny przegląd w przeglądarce | #1102 |
| UTWARDZENIE — NISKIE | Zakresy tokena w istniejącym przepływie pracy | Blokada/Kompilacja SLSA nie miała jawnie określonych minimalnych zakresów | Zadanie blokady zgłoszeń ograniczone do zapisu zgłoszeń; domyślne uprawnienia kompilacji ustawiono tylko do odczytu; zachowano istniejące zakresy poświadczeń pochodzenia | #1103 |
| POPRAWNOŚĆ — NISKA / integralność | Dane wyjściowe przepływu pracy pochodzenia | Krok haszowania wygenerował inny klucz niż ten odczytywany przez zadanie wykorzystujące dane wyjściowe | Połącz wygenerowany `digests` klucz i zweryfikuj rzeczywiste skróty plików | #1103; rzeczywiste artefakty wydania nadal wymagają decyzji |
| Utwardzenie; nie ustalono możliwości zdalnego wykorzystania | Lokalny samouczek Flask | Dane wejściowe/konfiguracja/zachowanie debugowania było niestabilne; zaobserwowano wyłącznie ładowanie zaufanego modelu lokalnego | Nazwane, skończone/cechy z kontrolą zakresu, jawne błędy, deterministyczna ścieżka modelu i uruchamianie bez debugowania | #1100 |
| Niepotwierdzony zakres zastosowania | Opcjonalna zależność używana wyłącznie do walidacji | Otwarty zakres historycznego ostrzeżenia spowodował dodatkowe oznaczenie; nie ustalono, że złośliwe działanie dotyczyło późniejszych wersji | Usunięto dodatek bez ukrywania ostrzeżenia; audyt odtworzonego środowiska zgłasza zero; zachowano prywatne działania następcze | W ramach tego przeglądu nie dodano żadnej nowej zależności w wyniku tego eksperymentu |
| Niezweryfikowane | Narzędzia PDF w katalogu głównym | Audyt npm w katalogu głównym nie powiódł się z komunikatem „must provide string spec” zarówno przy użyciu obu skonfigurowanych rejestrów, jak i bezpośrednich prób z rejestrem | Naprawić/odtworzyć audyt/grafu narzędzi osobno; wynik nie jest czysty | Działania następcze opiekuna repozytorium |

Wszystkie pięć sprawdzonych bieżących przepływów pracy używało już odwołań do akcji opartych na SHA commitu. Nie ustalono `pull_request_target` użycia niezaufanego zdarzenia ani bezpośredniego interpolowania jego wyrażeń do poleceń powłoki. Ograniczony przegląd kodu źródłowego nie stanowi kompleksowego zapewnienia dotyczącego przyszłych zmian przepływów pracy ani wewnętrznego kodu akcji innych firm.

Końcowy raport z odizolowanego środowiska `pip-audit` wskazuje zero znanych podatności **po usunięciu opcjonalnej zależności używanej wyłącznie do walidacji**. Nie dowodzi to, że wcześniejsze wykonanie było bezpieczne, nie potwierdza pochodzenia artefaktów, nie obejmuje audytem wszystkich możliwych instalacji użytkowników ani nie zastępuje triage’u alertów GitHub. Przed dalszymi pracami nad niezaufanymi zależnościami należy odtworzyć tymczasowe środowiska walidacyjne.

### Format podsumowania przeglądu bezpieczeństwa

Poniższa potwierdzona obserwacja dotycząca utwardzenia ma niski poziom ważności; nie jest to nowo wykazana podatność możliwa do wykorzystania. Rekordy pochodzące wyłącznie ze skanera pozostają oddzielone od tej obserwacji na poziomie kodu źródłowego.

| # | Poziom ważności | Plik | Wiersze | Podatność | Pewność |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ NISKI | `.github/workflows/lock.yml` | 10–11, poprawiony zakres | Brak jawnie określonego minimalnego zakresu tokena; poprawiono | 10/10 w przypadku obserwacji konfiguracji |

Podczas przeglądu opiekun repozytorium wybrał opcję „Napraw wszystkie problemy”. Wdrożono opisane wyżej poprawki o ograniczonym zakresie; nierozstrzygnięte kwestie dotyczące zakresu alertów, ponownego generowania R i kwalifikacji środowiska pozostają jawnie otwarte, zamiast być przedstawiane jako naprawione podatności.

## 6. Otwarte PR-y z poprawkami

Każda poprawka korzysta z osobnej gałęzi/i zachowuje pełny szablon PR-a tłumaczeniowego repozytorium, z kontekstem N/A. Angielski plik źródłowy quizu pod adresem `quiz-app/src/assets/translations/en.json` nie jest wygenerowanym tłumaczeniem w katalogu głównym. Nie edytowano źródłowych plików quizu w innych językach.

Poniższe stany to aktualne migawki, a nie obietnice dotyczące przyszłego stanu. Pełne dowody i pozostałe ograniczenia opisano w treści każdego PR-a; raport należy zaktualizować, a nie po cichu traktować każdą późniejszą zmianę repozytorium jako część tego przeglądu.

<!-- FIX_PR_TABLE -->

| PR | Temat | Bieżący stan | Walidacja |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Przywrócenie czterech poprawnych, pustych notatników początkowych | SCALONY | Cztery testy poprawności formatu nbformat/łącza/i testy dymne nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Dodanie łączy do 26 angielskich par quizów w README | SCALONY | 52 aktywne tytuły/ID; dokładna lista dozwolonej zawartości |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Zgodność bibliotek pandas i/seaborn w klasteryzacji | SCALONY | Dwa pełne rozwiązania i wykres/niezmienniki klastrów |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Naprawa nieaktualnych łączy do quizów w angielskich plikach źródłowych R | SCALONY | 14 plików / 22 zamiany; 11 aktywnych tytułów docelowych |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Dane wejściowe predykcji Flask i konfiguracja lokalna | SCALONY | 10 testów regresyjnych na rzeczywistym modelu |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Pomocnik szeregów czasowych/zgodność modułu ładującego | SCALONY | Pięć pomocników, trzy ukierunkowane testy, trzy pełne rozwiązania |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Środowisko uruchomieniowe Vue quizu/w czasie działania/dostosowanie kompilacji | SCALONY | Czysta instalacja, audyt, testy/lint/kompilacja i pełne sprawdzenie DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Zakresy przepływu pracy i dane wyjściowe pochodzenia | SCALONY | Rzeczywisty potok haszowania Bash i niezmienniki/przypięcia YAML |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Poprawność angielskich quizów wprowadzających | SCALONY | Tylko cztery ciągi; integralność quizu/lint/kompilacja |

Najważniejsze kontrole wyników:

- Cztery puste pliki początkowe stały się poprawnymi, pustymi notatnikami w formacie 4. Wszystkie cztery przeszły testy dymne nbformat i nbconvert; do ćwiczeń nie skopiowano ukończonych rozwiązań ani zewnętrznych zbiorów danych.
- Wszystkie 52 ocenione angielskie adresy docelowe quizów w README zwróciły HTTP 200 **i oczekiwany nagłówek H1 quizu**, a nie tylko stronę zastępczą aplikacji SPA. Dalsze prace nad źródłami R poprawiły 22 wystąpienia w 14 plikach i sprawdziły wszystkie 11 różnych tytułów docelowych; nie twierdzono, że kod R został uruchomiony.
- Oba rozwiązania klasteryzacji uruchomiono po poprawkach dotyczących korelacji numerycznych, nowoczesnego seaborn i typów komórek. Sprawdzono dziesięć nierosnących wartości metody łokcia oraz przypisanie wszystkich elementów do trzech klastrów.
- Wszystkie pięć pomocników/modułów ładujących szeregi czasowe zachowało dokładne wartości godzinowe i niezmienniki tensorów, w tym dla wielu horyzontów. Przeszły trzy pełne rozwiązania; istniejące ostrzeżenia dotyczące nazw cech i/kowariancji/oraz ograniczenia filtrów ostrzeżeń są opisane w #1101.
- Końcowe sprawdzenie produkcyjnego DOM quizów objęło wszystkie 52 angielskie quizy, 156 kliknięć poprawnych odpowiedzi, 52 kontrole informacji zwrotnej dla błędnych odpowiedzi, po jednym quizie w każdym z siedmiu języków, resetowanie tras, bezpośrednie inicjowanie języka francuskiego, rezerwowe użycie odziedziczonych kluczy językowych i wyświetlanie nieznanych tras. Wdrożenie w podkatalogu również wyświetliło francuską treść z prawidłową bazą zasobów routera/i zasobów.
- Późniejsza poprawka poprawności quizu obejmująca cztery ciągi przeszła testy integralności, lint i kompilację. Nie należy błędnie przedstawiać wcześniejszego przeglądu 52 quizów w przeglądarce jako przeprowadzonego po tych późniejszych zmianach tekstu.

## 7. Decyzje opiekuna repozytorium i dalsze działania

W ramach tego przeglądu nie zamknięto po cichu zgłoszeń, nie usunięto gałęzi innych współautorów, nie zmieniono autorstwa/ani licencji i nie edytowano ręcznie wygenerowanych tłumaczeń. Pozostałe kwestie wynikają z rzeczywistych ograniczeń walidacji/i odpowiedzialności, a nie z twierdzenia, że brakujący warunek wstępny musi oznaczać błąd kodu.

Następna kwalifikacja powinna opierać się na jednej wspólnej rewizji po wdrożeniu sprawdzonych poprawek. Nie należy obliczać nowego wyniku, w którym wszystko jest zaliczone, przez dodawanie przebiegów z różnych gałęzi, środowisk, zbiorów danych i zasad wykonania.

| Decyzja / do podjęcia | Wymagany rezultat |
|---|---|
| Modelowanie klasyfikacyjne | Przejrzeć #1069/#1070 łącznie, ponownie wygenerować niezrównoważony źródłowy plik CSV, ponownie uruchomić Python i R oraz ocenić metryki na zbiorze testowym |
| Semantyka ARIMA | Przejrzeć #1072 po #1101; przetestować horyzonty 1/i 3 oraz wykresy; zamknąć błędną alternatywę z dodatkowym celem dopiero po uzgodnieniu |
| Migracja uczenia przez wzmacnianie | Skonsolidować #1087/#1082, sprawdzić renderowanie na komputerze, udokumentować niedeterministyczne wyniki uczenia; rozważyć #1088 osobno |
| Ćwiczenie tłumaczeniowe | Wybrać obsługiwaną opcjonalną usługę/zależność po prywatnym przeglądzie zależności i obsługi limitu zapytań; skonsolidować #1071/#1062 |
| Łańcuch narzędzi R | Udostępnić R 4.x, pakiety CRAN i jądro R dla Jupyter; uruchomić dziewięć notatników R i wyrenderować wszystkie dziewięć źródeł Rmd |
| Wygenerowany kod HTML R | Wygenerować ponownie i zeskanować; prywatnie zachować dowody dotyczące zakresu zastosowania skanera |
| Zbiory danych hoteli | Uzyskać dane zgodnie z ich warunkami, wygenerować wymagane wstępnie przefiltrowane pliki, a następnie wykonać wszystkie etapy analizy opinii o hotelach |
| Brakujące wewnętrzne/łącza do zasobów | Przejrzeć #1048, zastosować #korektę w wierszu z 1057 i wybrać pozostałe zewnętrzne zasoby wymienione w dodatku |
| Struktura oceny | Zdecydować, czy debugowanie jest oceniane; uzgodnić 25 ponumerowanych lekcji wraz z postscriptami z prezentacją 26 ocen; celowo zsynchronizować zlokalizowane źródło quizu |
| Wydanie/Narzędzia PDF | Zastąpić przykładowe artefakty SLSA rzeczywistymi artefaktami albo usunąć nieużywany szablon; odtworzyć/audyt kompilacji PDF w katalogu głównym przed stwierdzeniem, że jest obsługiwana |
| Zasady scalania | Zachować obecny zakaz albo jawnie włączyć automatyczne scalanie zgodnie ze standardowymi zasadami repozytorium; nigdy go nie obchodzić |
| Kompletność treści | Ukończyć niezależny przegląd wykresów,/tekstu,/autorstwa/i dostępności Python/R; skanowanie struktury i wykonanie kodu nie poświadczają poprawności każdego wyjaśnienia |

### Sugerowany CI, niezaimplementowany ani niescalony

Zaproponować osobny PR/z cotygodniowym przepływem pracy kwalifikacyjnej na `pull_request` i harmonogramem tygodniowym, z domyślnymi uprawnieniami tylko do odczytu, akcjami przypiętymi do SHA, ograniczoną współbieżnością/limitami czasu i przesłanymi dowodami błędów. Powinien uruchamiać czystą instalację quizu,/testy,/lint,/kompilację i kontrole wygenerowanych zasobów, kontrole łączy, ukończone rozwiązania w Pythonie przez nbconvert oraz notatniki R/i Rmd w skonfigurowanym zadaniu R 4.x.

Należy odróżnić znaczniki zastępcze w plikach początkowych od ukończonych rozwiązań. Jawnie określić wymagania dotyczące zewnętrznych zbiorów danych i używać dozwolonych buforowanych zestawów testowych lub dedykowanych zadań z dostępem do danych; nigdy nie uzyskiwać pozornie pomyślnego wyniku przez pomijanie nieudanych komórek kodu, globalne wyciszanie ostrzeżeń ani niejawne użycie innego zbioru danych. Nie udostępniać danych logowania ani zbiorów danych z ograniczonym dostępem podczas wykonywania PR-ów z forków. Ten zbiorczy przepływ pracy jest wyłącznie propozycją; #1103 modyfikuje dwa istniejące przepływy pracy, a nie ten proponowany nowy mechanizm kontroli.

## Dodatek: dowody i zależności

Dane dowodowe w formacie czytelnym maszynowo zachowano w prywatnych artefaktach sesji: inwentaryzację stanu bazowego, wyniki dla wszystkich 51 notatników,/czasy/logi, wyodrębnione wyniki kontroli łączy, końcowe wyniki przeglądu w przeglądarce, przebiegi PR-ów z poprawkami, kontrole skrótów przepływów pracy, wersje zależności,/nieaktualne wyniki i opublikowane identyfikatory przeglądów. Surowe dane JSON alertów bezpieczeństwa, prywatne notatki dotyczące ostrzeżeń i pobrane dane korpusów **nie są** dołączone do tego raportu.

Wygenerowane sekcje poniżej ujawniają wyłącznie niewrażliwe dowody dotyczące wykonania,/zależności/i łączy. Zablokowana lub nieudana kontrola jest celowo zachowana, a nie zastąpiona podsumowaniem sugerującym sukces.

<!-- GENERATED_EVIDENCE -->

### A. Inwentaryzacja zależności i decyzje dotyczące wersji

Importy Pythona poniżej są przyporządkowane do dystrybucji, jeśli ma to zastosowanie. Moduły biblioteki standardowej i lokalne moduły repozytorium wymieniono osobno; leksykalna inwentaryzacja importów nie wykrywa wszystkich możliwych zależności ładowanych dynamicznie. Zainstalowane wersje dotyczą odizolowanego środowiska przeglądu, a nie uniwersalnego pliku blokady zatwierdzonego w repozytorium.

Czytelna maszynowo [inwentaryzacja zależności](../../REVIEW_DEPENDENCIES.json) zawiera mapowania importów dla każdego pliku źródłowego,/mapowania pakietów R oraz każdy wpis z obu plików blokady npm, (bez danych logowania do rejestru/i adresów URL), bezpośrednie manifesty, pliki requirements oraz odizolowane środowisko walidacyjne. Wartości SHA-256 plików blokady wiążą tę inwentaryzację ze sprawdzonymi plikami.

| Zaimportowany moduł główny | Dystrybucja / zainstalowana wersja | Pliki źródłowe |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | standardowa biblioteka Pythona | 1 |
| `collections` | standardowa biblioteka Pythona | 5 |
| `common` | moduł lokalny dla repozytorium | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | standardowa biblioteka Pythona | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | standardowa biblioteka Pythona | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | standardowa biblioteka Pythona | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | standardowa biblioteka Pythona | 2 |
| `random` | standardowa biblioteka Pythona | 8 |
| `rlboard` | moduł lokalny dla repozytorium | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | standardowa biblioteka Pythona | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | standardowa biblioteka Pythona | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | standardowa biblioteka Pythona | 4 |
| `zipfile` | standardowa biblioteka Pythona | 4 |

Jedyny znaleziony w zakresie śledzony plik wymagań Pythona to `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, bez przypiętych wersji. Pozostałe lekcje opierają się na instrukcjach/importu zamiast na kompletnym, wspólnym pliku blokady zależności.

**Bezpośredni wykaz pakietów R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Wersje/oraz ich nieaktualność nie zostały zweryfikowane bez R; zależności przechodnie instalowane przez te metapakiety nie są tutaj przypinane niezależnie.

| manifest npm | Bezpośrednia zależność | Zadeklarowany zakres |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Zebrano wykazy zarówno głównego pliku blokady, jak i pliku blokady quizu. Główny manifest PDF deklaruje docsify-to-pdf 0.0.5; rejestr również wskazał 0.0.5 jako najnowszą wersję, co nie dowodzi, że jego zależności przechodnie ani generowanie PDF są bezpieczne. Problem z audytem pozostaje nierozwiązany.

| Zależność quizu wskazana przez npm outdated | Bieżąca | Oczekiwana | Najnowsza w rejestrze |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Nie przyjęto kompilatora 3.6 RC ani Vue I18n 12 alpha. Router 5 i ESLint 10 to dodatkowe kandydatury do aktualizacji do głównej wersji, których nie zaktualizowano po cichu ani nie przedstawiono jako przetestowanych w ramach walidacji Router 4 / i ESLint 9. Wszystkie istniejące zadeklarowane zakresy były spełnione. Jedynym zainstalowanym pakietem Pythona zgłoszonym jako nieaktualny był mpmath 1.3.0, podczas gdy wersja 1.4.1 jest wymagana przez SymPy; `mpmath>=1.1.0,<1.4`, dlatego bezrefleksyjna aktualizacja naruszyłaby to ograniczenie.

**Wycofane/odtworzone usunięte interfejsy:** sklearn `multi_class`; godzinowe pandas `H` oraz `as_matrix`; NumPy `np.float`; mieszanych typów `corr`; seaborn `FacetGrid(size=...)` oraz pozycyjne `lineplot`; TextBlob `translate`; starsze kontrakty reset/step/render w Gym. W sprawdzonych anglojęzycznych źródłach szeregów czasowych nie znaleziono wywołania `mean_squared_error(squared=...)` , więc nie wprowadzono spekulatywnego zamiennika.

**Przeglądarkowe/zależności CDN:** Zaobserwowano Docsify 4.13.1 w czasie działania. Kod HTML aplikacji kulinarnej odwołuje się do ONNX Runtime Web 1.9.0. Rzeczywista aplikacja przeglądarkowa załadowała ten runtime/model, odrzuciła pusty wybór i zwróciła japanese dla sosu sojowego, zgodnie z natywną inferencją ONNX. Te testy dymne nie dowodzą poprawności wszystkich kombinacji ani dokładności, integralności CDN czy obsługi przyszłych wersji przeglądarek.

### B. Dziennik wykonania oryginalnych notatników

Są to wyniki oryginalnego punktu odniesienia, a nie zaktualizowane sumy po niezależnych poprawkach. Czasy są pomiarami dla procesów poszczególnych notatników, a nie łącznym czasem wykonania.

| Notatnik | Wynik bazowy | Sekundy |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | niepowodzenie | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | zablokowane — R niedostępny | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | zaliczone | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | zaliczone | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | zablokowane — R niedostępny | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | zaliczone | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | zaliczone | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | zablokowane — R niedostępny | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | zaliczone | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | zaliczone | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | zablokowane — R niedostępny | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | zaliczone | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | niepowodzenie | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | zaliczone | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | zaliczone | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | zablokowane — R niedostępny | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | zaliczone | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | zaliczone | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | zablokowane — R niedostępny | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | niepowodzenie | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | zaliczone | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | zablokowane — R niedostępny | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | zaliczone | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | zaliczone | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | zaliczone | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | zaliczone | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | zablokowane — R niedostępny | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | niepowodzenie | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | zaliczone | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | zablokowane — R niedostępny | - |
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
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | zaliczone | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | niepowodzenie | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | zaliczone | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | niepowodzenie | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | niepowodzenie | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | niepowodzenie | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | niepowodzenie | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | niepowodzenie | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | niepowodzenie | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | niepowodzenie | 41.7 |
| `PyTorch_Fundamentals.ipynb` | zaliczone | 18.6 |

Zebrano również wykaz dziewięciu źródeł Rmd, ale ich nie renderowano. Surowe błędy, ostrzeżenia i wykonane kopie pozostają niepubliczne. Niektóre oryginalne notatniki wewnętrznie pomijają ostrzeżenia, więc rejestrowanie ostrzeżeń nie jest wyczerpujące. Powiadomień/pętli zdarzeń Jupyter w systemie Windows ani niekrytycznych ostrzeżeń modeli nie oznaczono jako pomyślnego usunięcia przestarzałych elementów.

### C. Zewnętrzne adresy zwracające 404/410 w punkcie odniesienia

Kod stanu HTTP to migawka, a nie dowód trwałego wycofania. Adresy URL zapisano jako kod, aby ten dodatek z dowodami nie przedstawiał znanych błędnych miejsc docelowych jako polecanych odnośników edukacyjnych. Jedenaście wycofanych adresów quizów R zastąpiono w #1099; pozostałe adresy z punktu odniesienia nadal wymagają selekcji i/ponownej weryfikacji.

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

Czterema brakującymi odwołaniami wewnętrznymi były dwie ścieżki do obrazów w regresyjnych notatnikach R (`../images/slope.png`, `../images/calculation.png`) oraz brak `https://` w adresie URL janitor w notatniku R i pliku Rmd. #1048 obejmuje te ścieżki i powiązane ścieżki z wcześniejszych lekcji; nie uznano go za już scalony.

### D. Powtarzalne grupy poleceń i ograniczenia

Zachowane skrypty sesji rejestrują dokładne argumenty i przygotowanie kopii tymczasowych. Poniżej przedstawiono grupy poleceń, a nie twierdzenie, że każde opcjonalne wywołanie zakończyło się powodzeniem.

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

Powyższe polecenia quizu przeszły na nowym grafie; test zasobów produkcyjnych przeszedł dwukrotnie. Udokumentowane `/ml-test/` budowanie z base-path i trasa w przeglądarce również przeszły pomyślnie. Stary, zamrożony uprząż testowa proxy PR-1089 nie jest ogólnym testem Vite i nie przedstawiano go jako testu zakończonego powodzeniem dla nowej aplikacji.

Klasyfikacja kandydatów/uruchomienia wzmacniające wykonywano na kopiach tymczasowych. Pominięto polecenia instalacyjne, aby uniknąć modyfikowania współdzielonego środowiska walidacji; komórki łączące instalację/i import zachowały instrukcje importu. Pętle treningowe nie zostały skrócone. Początkowy błąd Gym wynikający z pominięcia importu oraz przekroczenie limitu czasu przez Q-learning przy krótkim budżecie były problemami z budżetem uprzęży testowej; końcowe wyniki pełnych uruchomień odnotowano osobno, a nie wymazano./problemami z budżetem; końcowe wyniki pełnych uruchomień odnotowano osobno, a nie wymazano.

Rozwiązanie dotyczące analizy sentymentu przeszło później wszystkie sześć komórek po przygotowaniu lokalnej książki 1342 z domeny publicznej Project Gutenberg i zainstalowaniu NLTK `punkt_tab` jako zasobu. Ta lokalna próbka nie została zatwierdzona w repozytorium i różni się od pomyślnego żądania do zewnętrznej usługi tłumaczeniowej, które zostało ograniczone z powodu limitu zapytań.

Audyt npm w katalogu głównym nie powiódł się; renderowanie R,/uruchomienia jądra, budowanie kontenera, kompletne rozwiązania dotyczące recenzji hoteli oraz jedno ujednolicone ponowne uruchomienie całej zawartości po poprawkach pozostają nieukończone. Te braki nie pozwalają stwierdzić, że wszystko jest bez zarzutu ani że naprawiono wszystkie problemy z bezpieczeństwem.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->