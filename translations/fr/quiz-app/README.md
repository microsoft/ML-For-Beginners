# Quiz

Ces quiz sont les quiz précédant et suivant les cours du programme ML à https://aka.ms/ml-beginners

## Configuration du projet

```
npm ci
```

Utilisez Node.js 22.12 ou une version ultérieure. L’application utilise Vue 3, Vue Router 4, Vue I18n 11,
et Vite. Sa sortie de production reste dans `dist`.

### Compilation et rechargement à chaud pour le développement

```
npm run serve
```

### Compilation et minification pour la production

```
npm run build
```

### Vérification des fichiers

```
npm run lint
```

Utilisez `npm run lint -- --fix` pour appliquer des corrections automatiques.

### Vérification des données des quiz et du recours à la langue de repli

```
npm test
```

### Personnalisation de la configuration

Consultez la [référence de configuration de Vite](https://vite.dev/config/). Pour un déploiement
dans un sous-répertoire, créez la version avec `npm run build -- --base=/your-path/` et configurez
votre hôte pour servir `index.html` pour les routes côté client telles que `/quiz/1`.

Remerciements : merci aux créateurs de la version originale de cette application de quiz : https://github.com/arpan45/simple-quiz-vue

## Déploiement sur Azure

Voici un guide étape par étape pour vous aider à démarrer :

1. Forker un dépôt GitHub
Assurez-vous que le code de votre application web statique se trouve dans votre dépôt GitHub. Forkez ce dépôt.

2. Créer une application web statique Azure
- Créez un [compte Azure](http://azure.microsoft.com)
- Accédez au [portail Azure](https://portal.azure.com) 
- Cliquez sur « Créer une ressource » et recherchez « Static Web App ».
- Cliquez sur « Créer ».

3. Configurer l’application web statique
- Informations de base : Abonnement : Sélectionnez votre abonnement Azure.
- Groupe de ressources : Créez un groupe de ressources ou utilisez-en un existant.
- Nom : Attribuez un nom à votre application web statique.
- Région : Choisissez la région la plus proche de vos utilisateurs.

- #### Détails du déploiement :
- Source : Sélectionnez « GitHub ».
- Compte GitHub : Autorisez Azure à accéder à votre compte GitHub.
- Organisation : Sélectionnez votre organisation GitHub.
- Dépôt : Choisissez le dépôt contenant votre application web statique.
- Branche : Sélectionnez la branche à partir de laquelle vous souhaitez effectuer le déploiement.

- #### Détails de la compilation :
- Préréglages de compilation : Choisissez le framework utilisé pour créer votre application (par exemple, React, Angular, Vue, etc.).
- Emplacement de l’application : Indiquez le dossier contenant le code de votre application (par exemple, / s’il se trouve à la racine).
- Emplacement de l’API : Si vous avez une API, indiquez son emplacement (facultatif).
- Emplacement de sortie : Indiquez le dossier dans lequel la sortie de compilation est générée (par exemple, build ou dist).

4. Vérifier et créer
Vérifiez vos paramètres et cliquez sur « Créer ». Azure configure les ressources nécessaires et crée un workflow GitHub Actions dans votre dépôt.

5. Workflow GitHub Actions
Azure crée automatiquement un fichier de workflow GitHub Actions dans votre dépôt (.github/workflows/azure-static-web-apps-<name>.yml). Ce workflow gère le processus de compilation et de déploiement.

6. Surveiller le déploiement
Accédez à l’onglet « Actions » de votre dépôt GitHub.
Vous devriez voir un workflow en cours d’exécution. Celui-ci compile et déploie votre application web statique sur Azure.
Une fois le workflow terminé, votre application sera accessible à l’URL Azure fournie.

### Exemple de fichier de workflow

Voici un exemple de ce à quoi pourrait ressembler le fichier de workflow GitHub Actions :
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

### Ressources supplémentaires
- [Documentation sur Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Documentation sur GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->