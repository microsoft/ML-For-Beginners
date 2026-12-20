# Quizze

Diese Quizze sind die Quizze vor und nach den Vorlesungen des ML-Lehrplans unter https://aka.ms/ml-beginners

## Projekteinrichtung

```
npm ci
```

Verwenden Sie Node.js 22.12 oder neuer. Die App verwendet Vue 3, Vue Router 4, Vue I18n 11,
und Vite. Die Produktionsausgabe bleibt in `dist`.

### Kompiliert und lädt während der Entwicklung automatisch neu

```
npm run serve
```

### Kompiliert und minimiert für die Produktion

```
npm run build
```

### Prüft Dateien auf Lint-Fehler

```
npm run lint
```

Verwenden Sie `npm run lint -- --fix` um automatische Korrekturen anzuwenden.

### Prüft Quizdaten und Locale-Fallback

```
npm test
```

Der GitHub-Actions-Workflow verwendet Node 26.

### Konfiguration anpassen

Siehe die [Referenz zur Vite-Konfiguration](https://vite.dev/config/). Für eine Bereitstellung
in einem Unterverzeichnis erstellen Sie den Build mit `npm run build -- --base=/your-path/` und konfigurieren
Ihren Host so, dass er `index.html` für clientseitige Routen wie `/quiz/1`.

Danksagung: Vielen Dank an die ursprüngliche Version dieser Quiz-App: https://github.com/arpan45/simple-quiz-vue

## Bereitstellung auf Azure

Hier finden Sie eine Schritt-für-Schritt-Anleitung für den Einstieg:

1. Forken Sie ein GitHub-Repository
Stellen Sie sicher, dass sich der Code Ihrer statischen Web-App in Ihrem GitHub-Repository befindet. Forken Sie dieses Repository.

2. Erstellen einer Azure Static Web App
- Erstellen Sie ein [Azure-Konto](https://azure.microsoft.com/)
- Rufen Sie das [Azure-Portal](https://portal.azure.com) 
- auf. Klicken Sie auf „Ressource erstellen“ und suchen Sie nach „Static Web App“.
- Klicken Sie auf „Erstellen“.

3. Konfigurieren der Static Web App
- Grundlagen: Abonnement: Wählen Sie Ihr Azure-Abonnement aus.
- Ressourcengruppe: Erstellen Sie eine neue Ressourcengruppe oder verwenden Sie eine vorhandene.
- Name: Geben Sie einen Namen für Ihre statische Web-App ein.
- Region: Wählen Sie die Region, die Ihren Benutzern am nächsten liegt.

- #### Bereitstellungsdetails:
- Quelle: Wählen Sie „GitHub“ aus.
- GitHub-Konto: Autorisieren Sie Azure für den Zugriff auf Ihr GitHub-Konto.
- Organisation: Wählen Sie Ihre GitHub-Organisation aus.
- Repository: Wählen Sie das Repository aus, das Ihre statische Web-App enthält.
- Branch: Wählen Sie den Branch aus, von dem aus Sie bereitstellen möchten.

- #### Builddetails:
- Buildvorgaben: Wählen Sie das Framework aus, mit dem Ihre App erstellt wurde (z. B. React, Angular, Vue usw.).
- App-Speicherort: Geben Sie den Ordner an, der Ihren App-Code enthält (z. B. / wenn er sich im Stammverzeichnis befindet).
- API-Speicherort: Wenn Sie eine API haben, geben Sie deren Speicherort an (optional).
- Ausgabespeicherort: Geben Sie den Ordner an, in dem die Build-Ausgabe erstellt wird (z. B. build oder dist).

4. Überprüfen und erstellen
Überprüfen Sie Ihre Einstellungen und klicken Sie auf „Erstellen“. Azure richtet die erforderlichen Ressourcen ein und erstellt einen GitHub-Actions-Workflow in Ihrem Repository.

5. GitHub-Actions-Workflow
Azure erstellt automatisch eine GitHub-Actions-Workflow-Datei in Ihrem Repository (.github/workflows/azure-static-web-apps-<name>.yml). Dieser Workflow übernimmt den Build- und Bereitstellungsprozess.

6. Überwachen der Bereitstellung
Wechseln Sie im GitHub-Repository zur Registerkarte „Actions“.
Sie sollten einen laufenden Workflow sehen. Dieser Workflow erstellt Ihre statische Web-App und stellt sie auf Azure bereit.
Sobald der Workflow abgeschlossen ist, ist Ihre App unter der angegebenen Azure-URL verfügbar.

### Beispiel für eine Workflow-Datei

Hier sehen Sie ein Beispiel dafür, wie die GitHub-Actions-Workflow-Datei aussehen könnte:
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

### Weitere Ressourcen
- [Dokumentation zu Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentation zu GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->