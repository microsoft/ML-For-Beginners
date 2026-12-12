# Quizy

Te quizy to quizy przed wykładem i po wykładzie w ramach programu nauczania ML dostępnego na https://aka.ms/ml-beginners

## Konfiguracja projektu

```
npm ci
```

Użyj Node.js w wersji 22.12 lub nowszej. Aplikacja korzysta z Vue 3, Vue Router 4, Vue I18n 11,
i Vite. Pliki wynikowe wersji produkcyjnej są zapisywane w `dist`.

### Kompiluje i automatycznie odświeża zmiany w środowisku programistycznym

```
npm run serve
```

### Kompiluje i minimalizuje pliki na potrzeby produkcji

```
npm run build
```

### Sprawdza pliki pod kątem błędów lintera

```
npm run lint
```

Użyj `npm run lint -- --fix` aby zastosować automatyczne poprawki.

### Sprawdza dane quizów i mechanizm awaryjnego wyboru lokalizacji

```
npm test
```

### Dostosuj konfigurację

Zobacz [dokumentację konfiguracji Vite](https://vite.dev/config/). Aby wdrożyć aplikację
w podkatalogu, wykonaj kompilację za pomocą `npm run build -- --base=/your-path/` i skonfiguruj
serwer hostujący tak, aby serwował `index.html` dla tras po stronie klienta, takich jak `/quiz/1`.

Podziękowania: dziękujemy twórcom pierwotnej wersji tej aplikacji quizowej: https://github.com/arpan45/simple-quiz-vue

## Wdrażanie w Azure

Oto instrukcja krok po kroku, która pomoże Ci rozpocząć:

1. Utwórz fork repozytorium GitHub
Upewnij się, że kod statycznej aplikacji internetowej znajduje się w Twoim repozytorium GitHub. Utwórz fork tego repozytorium.

2. Utwórz statyczną aplikację internetową Azure
- Utwórz [konto Azure](http://azure.microsoft.com)
- Przejdź do [portalu Azure](https://portal.azure.com) 
- Kliknij „Utwórz zasób” i wyszukaj „Static Web App”.
- Kliknij „Utwórz”.

3. Skonfiguruj statyczną aplikację internetową
- Podstawowe informacje: Subskrypcja: wybierz swoją subskrypcję Azure.
- Grupa zasobów: utwórz nową grupę zasobów lub użyj istniejącej.
- Nazwa: podaj nazwę statycznej aplikacji internetowej.
- Region: wybierz region położony najbliżej użytkowników.

- #### Szczegóły wdrożenia:
- Źródło: wybierz „GitHub”.
- Konto GitHub: autoryzuj Azure, aby uzyskać dostęp do Twojego konta GitHub.
- Organizacja: wybierz swoją organizację GitHub.
- Repozytorium: wybierz repozytorium zawierające kod statycznej aplikacji internetowej.
- Gałąź: wybierz gałąź, z której chcesz wdrażać aplikację.

- #### Szczegóły kompilacji:
- Ustawienia wstępne kompilacji: wybierz framework, w którym zbudowano aplikację (np. React, Angular, Vue itp.).
- Lokalizacja aplikacji: wskaż folder zawierający kod aplikacji (np. / jeśli znajduje się w katalogu głównym).
- Lokalizacja API: jeśli masz API, wskaż jego lokalizację (opcjonalnie).
- Lokalizacja plików wynikowych: wskaż folder, w którym są generowane pliki wynikowe kompilacji (np. build lub dist).

4. Sprawdź i utwórz
Sprawdź ustawienia i kliknij „Utwórz”. Azure skonfiguruje niezbędne zasoby i utworzy w Twoim repozytorium przepływ pracy GitHub Actions.

5. Przepływ pracy GitHub Actions
Azure automatycznie utworzy w Twoim repozytorium plik przepływu pracy GitHub Actions (.github/workflows/azure-static-web-apps-<name>.yml). Ten przepływ pracy będzie obsługiwał proces kompilacji i wdrażania.

6. Monitorowanie wdrożenia
Przejdź do karty „Actions” w swoim repozytorium GitHub.
Powinien być widoczny uruchomiony przepływ pracy. Skompiluje on statyczną aplikację internetową i wdroży ją w Azure.
Po zakończeniu przepływu pracy aplikacja będzie dostępna pod podanym adresem URL Azure.

### Przykładowy plik przepływu pracy

Oto przykład tego, jak może wyglądać plik przepływu pracy GitHub Actions:
name: Azure Static Web Apps CI/CD
```
on:
  push:
    branches:
      - main
  pull_request:
    types: [opened, synchronize, reopened, closed]
    branches:
      - main

jobs:
  build_and_deploy_job:
    runs-on: ubuntu-latest
    name: Build and Deploy Job
    steps:
      - uses: actions/checkout@v2
      - name: Build And Deploy
        id: builddeploy
        uses: Azure/static-web-apps-deploy@v1
        with:
          azure_static_web_apps_api_token: ${{ secrets.AZURE_STATIC_WEB_APPS_API_TOKEN }}
          repo_token: ${{ secrets.GITHUB_TOKEN }}
          action: "upload"
          app_location: "/quiz-app" # App source code path
          api_location: ""API source code path optional
          output_location: "dist" #Built app content directory - optional
```

### Dodatkowe materiały
- [Dokumentacja Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentacja GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->