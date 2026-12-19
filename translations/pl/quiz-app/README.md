# Quizy

Te quizy to quizy przed wykładem i po wykładzie dla programu nauczania ML dostępne pod adresem https://aka.ms/ml-beginners

## Konfiguracja projektu

```
npm ci
```

Użyj Node.js w wersji 22.12 lub nowszej. Aplikacja korzysta z Vue 3, Vue Router 4, Vue I18n 11,
oraz Vite. Wynik kompilacji produkcyjnej pozostaje w `dist`.

### Kompiluje i ponownie ładuje na gorąco na potrzeby programowania

```
npm run serve
```

### Kompiluje i minimalizuje na potrzeby produkcji

```
npm run build
```

### Sprawdza pliki pod kątem błędów

```
npm run lint
```

Użyj `npm run lint -- --fix` aby zastosować automatyczne poprawki.

### Sprawdza dane quizu i ustawienia rezerwowe lokalizacji

```
npm test
```

Przepływ pracy GitHub Actions korzysta z Node 26.

### Dostosowywanie konfiguracji

Zobacz [dokumentację konfiguracji Vite](https://vite.dev/config/). W przypadku wdrożenia
w podkatalogu kompiluj z użyciem `npm run build -- --base=/your-path/` i skonfiguruj
serwer tak, aby udostępniał `index.html` dla tras po stronie klienta, takich jak `/quiz/1`.

Podziękowania: dziękujemy autorom pierwotnej wersji tej aplikacji quizowej: https://github.com/arpan45/simple-quiz-vue

## Wdrażanie na platformie Azure

Oto przewodnik krok po kroku, który pomoże Ci zacząć:

1. Utwórz fork repozytorium GitHub
Upewnij się, że kod statycznej aplikacji internetowej znajduje się w Twoim repozytorium GitHub. Utwórz fork tego repozytorium.

2. Utwórz statyczną aplikację internetową na platformie Azure
- Utwórz [konto Azure](https://azure.microsoft.com/)
- Przejdź do [portalu Azure](https://portal.azure.com) 
- Kliknij „Utwórz zasób” i wyszukaj „Static Web App”.
- Kliknij „Utwórz”.

3. Skonfiguruj statyczną aplikację internetową
- Podstawowe informacje: Subskrypcja: wybierz swoją subskrypcję Azure.
- Grupa zasobów: utwórz nową grupę zasobów lub użyj istniejącej.
- Nazwa: podaj nazwę statycznej aplikacji internetowej.
- Region: wybierz region najbliższy Twoim użytkownikom.

- #### Szczegóły wdrożenia:
- Źródło: wybierz „GitHub”.
- Konto GitHub: zezwól platformie Azure na dostęp do swojego konta GitHub.
- Organizacja: wybierz swoją organizację GitHub.
- Repozytorium: wybierz repozytorium zawierające statyczną aplikację internetową.
- Gałąź: wybierz gałąź, z której chcesz wdrożyć aplikację.

- #### Szczegóły kompilacji:
- Gotowe ustawienia kompilacji: wybierz platformę, na której zbudowano aplikację (np. React, Angular, Vue itp.).
- Lokalizacja aplikacji: określ folder zawierający kod aplikacji (np. / jeśli znajduje się w katalogu głównym).
- Lokalizacja interfejsu API: jeśli masz interfejs API, określ jego lokalizację (opcjonalnie).
- Lokalizacja wyniku: określ folder, w którym generowany jest wynik kompilacji (np. build lub dist).

4. Sprawdź i utwórz
Sprawdź ustawienia i kliknij „Utwórz”. Platforma Azure skonfiguruje wymagane zasoby i utworzy przepływ pracy GitHub Actions w Twoim repozytorium.

5. Przepływ pracy GitHub Actions
Platforma Azure automatycznie utworzy plik przepływu pracy GitHub Actions w Twoim repozytorium (.github/workflows/azure-static-web-apps-<name>.yml). Ten przepływ pracy obsłuży proces kompilacji i wdrażania.

6. Monitorowanie wdrożenia
Przejdź do karty „Actions” w swoim repozytorium GitHub.
Powinien być widoczny uruchomiony przepływ pracy. Skompiluje on i wdroży Twoją statyczną aplikację internetową na platformie Azure.
Po zakończeniu przepływu pracy aplikacja będzie dostępna pod podanym adresem URL platformy Azure.

### Przykładowy plik przepływu pracy

Oto przykład pliku przepływu pracy GitHub Actions:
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