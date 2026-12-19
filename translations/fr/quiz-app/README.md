# Quiz

Ces quiz sont les quiz avant et après les cours du programme ML à https://aka.ms/ml-beginners

## Configuration du projet

```
npm ci
```

Utilisez Node.js 22.12 ou une version ultérieure. L’application utilise Vue 3, Vue Router 4, Vue I18n 11,
et Vite. La sortie de production reste dans `dist`.

### Compile et recharge à chaud pour le développement

```
npm run serve
```

### Compile et minifie pour la production

```
npm run build
```

### Vérifie les fichiers

```
npm run lint
```

Utilisez `npm run lint -- --fix` pour appliquer des corrections automatiques.

### Vérifie les données des quiz et le mécanisme de repli des paramètres régionaux

```
npm test
```

Le workflow GitHub Actions utilise Node 26.

### Personnaliser la configuration

Consultez la [documentation de référence sur la configuration de Vite](https://vite.dev/config/). Pour un déploiement
dans un sous-répertoire, effectuez la compilation avec `npm run build -- --base=/your-path/` et configurez
votre hébergeur pour qu’il serve `index.html` pour les routes côté client, telles que `/quiz/1`.

Remerciements : merci aux auteurs de la version originale de cette application de quiz : https://github.com/arpan45/simple-quiz-vue

## Déploiement sur Azure

Voici un guide étape par étape pour vous aider à démarrer :

1. Forkez un dépôt GitHub
Assurez-vous que le code de votre application web statique se trouve dans votre dépôt GitHub. Forkez ce dépôt.

2. Créer une application web statique Azure
- Créez un [compte Azure](https://azure.microsoft.com/)
- Accédez au [portail Azure](https://portal.azure.com) 
- Cliquez sur « Créer une ressource » et recherchez « Static Web App ».
- Cliquez sur « Créer ».

3. Configurer l’application web statique
- Paramètres de base : Abonnement : sélectionnez votre abonnement Azure.
- Groupe de ressources : créez un groupe de ressources ou utilisez-en un existant.
- Nom : donnez un nom à votre application web statique.
- Région : choisissez la région la plus proche de vos utilisateurs.

- #### Détails du déploiement :
- Source : sélectionnez « GitHub ».
- Compte GitHub : autorisez Azure à accéder à votre compte GitHub.
- Organisation : sélectionnez votre organisation GitHub.
- Dépôt : choisissez le dépôt contenant votre application web statique.
- Branche : sélectionnez la branche à partir de laquelle effectuer le déploiement.

- #### Détails de la compilation :
- Préréglages de compilation : choisissez le framework utilisé pour créer votre application (par exemple, React, Angular, Vue, etc.).
- Emplacement de l’application : indiquez le dossier contenant le code de votre application (par exemple, / si celui-ci se trouve à la racine).
- Emplacement de l’API : si vous disposez d’une API, indiquez son emplacement (facultatif).
- Emplacement de sortie : indiquez le dossier dans lequel la sortie de compilation est générée (par exemple, build ou dist).

4. Vérifier et créer
Vérifiez vos paramètres et cliquez sur « Créer ». Azure configurera les ressources nécessaires et créera un workflow GitHub Actions dans votre dépôt.

5. Workflow GitHub Actions
Azure créera automatiquement un fichier de workflow GitHub Actions dans votre dépôt (.github/workflows/azure-static-web-apps-<name>.yml). Ce workflow gérera le processus de compilation et de déploiement.

6. Surveiller le déploiement
Accédez à l’onglet « Actions » de votre dépôt GitHub.
Vous devriez voir un workflow en cours d’exécution. Ce workflow compilera et déploiera votre application web statique sur Azure.
Une fois le workflow terminé, votre application sera accessible à l’URL Azure fournie.

### Exemple de fichier de workflow

Voici à quoi pourrait ressembler le fichier de workflow GitHub Actions :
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