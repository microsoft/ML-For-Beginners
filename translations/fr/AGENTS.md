# AGENTS.md

Instructions destinées aux agents de programmation travaillant sur **Machine Learning pour débutants**. Pour l’introduction destinée aux humains, consultez [README.md](README.md). Les règles destinées aux contributeurs se trouvent dans [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) et [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Les traductions sont interdites de modification

`translations/`, `translated_images/` et tout dossier imbriqué nommé `translations` ou `translated_images` sont générés automatiquement par Co-op Translator.

- Ne modifiez, ne vérifiez avec un linter, n’exécutez, ne validez, ne vérifiez les liens, ne renommez, ne déplacez ni ne supprimez jamais de fichiers dans ces chemins.
- Ne traduisez jamais le contenu à la main. Modifiez uniquement la source anglaise ; le pipeline de traduction la prendra en charge.
- Excluez ces chemins de chaque script, recherche, filtre de chemins de workflow et rapport que vous ajoutez.
- Si une demande de tirage modifie manuellement des fichiers traduits, demandez à son auteur de les retirer.
- Cette règle s’applique également aux dossiers imbriqués utilisés par les applications, notamment `quiz-app/src/assets/translations/`. N’inspectez pas les fichiers de ces dossiers et n’exécutez aucune commande qui les lit ; considérez-les comme indisponibles et signalez-le si cela empêche une vérification demandée.

## Présentation du projet

Un cours gratuit de 12 semaines et 26 leçons sur l’apprentissage automatique classique, destiné aux débutants. Chaque leçon utilise des données réelles de cultures du monde entier : gardez donc le thème du « voyage autour du monde », l’ordre des leçons et le ton chaleureux.

| Dossier | Sujet |
| --- | --- |
| `1-Introduction/` | Notions de base de l’apprentissage automatique, histoire, équité, techniques |
| `2-Regression/` | Régression avec Python et R |
| `3-Web-App/` | Application Flask servant un modèle sérialisé avec pickle |
| `4-Classification/` | Classificateurs, ainsi que l’application ONNX dans `4-Applied/` |
| `5-Clustering/` | Regroupement |
| `6-NLP/` | Traitement du langage naturel |
| `7-TimeSeries/` | Prévisions avec ARIMA et SVR |
| `8-Reinforcement/` | Apprentissage par renforcement Q-learning et Gymnasium |
| `9-Real-World/` | Applications et IA responsable |
| `quiz-app/` | Application de quiz Vue 3 et Vite (52 quiz) |
| `index.html` | Site Docsify (aucune étape de compilation) |

Un dossier de leçon contient généralement `README.md`, `notebook.ipynb`, `solution/` (un notebook Python et `solution/R/*.rmd`), `assignment.md` et `images/`. Gardez scikit-learn comme bibliothèque principale. L’apprentissage profond relève d’AI-for-Beginners, pas de ce projet.

## Commandes de configuration

Récupérer uniquement la source anglaise (extraction partielle (sparse checkout), à exécuter une fois après le clonage):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Environnement Python (Python 3.11 ou version ultérieure):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Environnement R (ouvrez les `.rmd` fichiers dans RStudio ou VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Application de quiz (Node.js 22.12 ou version ultérieure). En vertu de l’exclusion des traductions, ne démarrez pas l’application et n’exécutez pas les tests du quiz/de compilation : ils chargent le dossier imbriqué `quiz-app/src/assets/translations/` . La CI installe les dépendances et exécute un linter uniquement sur les fichiers source non traduits.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Site Docsify :

```bash
npx docsify-cli serve              # http://localhost:3000
```

Exportation PDF (Node.js 22 ou version ultérieure, ainsi que Google Chrome ou Microsoft Edge). `export-pdf.mjs` convertit les leçons répertoriées dans `docs/_sidebar.md` en `pdf/readme.pdf`. Il ne lit, ne lie ni ne demande jamais les dossiers de traduction, et le navigateur peut charger uniquement des images locales en anglais. Le HTML des leçons est analysé et nettoyé de ses scripts et autres contenus actifs ; la page est rendue avec JavaScript désactivé. Définissez `PDF_BROWSER_PATH` pour utiliser un autre navigateur basé sur Chromium. `pdf/readme.pdf` est la version publiée ; ne validez donc pas un PDF régénéré contenant des modifications sans rapport.

```bash
npm ci
npm run convert
```

Codespaces et conteneurs de développement : ouvrez le dépôt dans un Codespace. `.devcontainer/` fournit Python et Node. Exécutez les commandes Python ci-dessus une fois le Codespace démarré.

## Commandes de compilation et de test

Avant de terminer, exécutez les commandes correspondant à vos modifications. La CI utilise les mêmes commandes.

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

- **Leçons R:** installez les paquets depuis `r-packages.txt` avec `pak`, puis générez-en une avec `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Liens:** `lychee` vérifie le Markdown anglais. Le workflow dans `.github/workflows/validate-content.yml` indique les arguments exacts et les exclusions. Corrigez ou remplacez les liens inactifs. N’ajoutez une URL exacte à `.lycheeignore` qu’après avoir confirmé que la page est en ligne, mais bloque les vérificateurs automatisés. Ancrez chaque exception afin que les autres pages du même hôte continuent d’être vérifiées.
- **Exceptions pour les notebooks:** `.github/scripts/run_notebooks.py` répertorie les exemples qui ne peuvent pas être exécutés sans intervention, car ils sont préliminaires ou nécessitent des jeux de données ou des paquets externes. Toute erreur dans un bloc de notebook exécuté fait échouer la validation ; supprimez une exception lorsque son prérequis est satisfait. Son `LONG_RUNNING` tableau indique la solution Gymnasium, qui nécessite environ 5 à 7 minutes d’entraînement, avec un délai d’expiration par cellule plus long.

## Conventions de style et de contenu du code

- Écrivez le code Python conformément à PEP 8, avec des noms explicites et des commentaires concis pour les étapes complexes.
- Utilisez les API actuelles : `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` à la place de `append`, l’affectation à la place de `inplace=True`, `gymnasium` à la place de `gym`, et aucun alias NumPy supprimé, tel que `np.float` ou `np.int`.
- Notebooks : effacez ou réexécutez les sorties afin qu’elles ne contiennent ni traceback ni avertissement de dépréciation. Définissez `random_state` pour tout élément aléatoire afin que les résultats soient reproductibles. Ne stockez jamais de secrets, de jetons ou de chemins personnels.
- Rédaction : privilégiez un ton accessible, accueillant et encourageant pour les débutants. Définissez chaque terme lors de sa première occurrence et faites évoluer le code du simple au complexe.
- Respectez la structure des leçons : README, notebook, solution, exercice et quiz. Gardez stables les numéros des leçons, les ID de quiz, les noms des jeux de données et les liens. Si vous devez renommer un élément, mettez à jour toutes les références en anglais.
- Accessibilité : texte alternatif pertinent, texte de lien descriptif (jamais « ici »), et niveaux de titre dans l’ordre.
- Gardez les extraits de code des README identiques au code des notebooks ou des solutions qu’ils décrivent.

## Dépendances et sécurité

- Les paquets Python se trouvent dans `requirements.txt` (les apprenants), `requirements-dev.txt` (les responsables de maintenance), et `requirements-onnx.txt` (la dépendance facultative de test rapide d’ONNX Runtime). La leçon Flask comporte également `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Les paquets Node se trouvent dans `package.json` (la racine, pour l’exportation PDF : `marked`, `parse5`, qui analyse le HTML des leçons afin de supprimer le contenu actif, et `playwright-core`, qui pilote un navigateur installé sans rien télécharger) et `quiz-app/package.json`, chacun avec une `package-lock.json`. Les fichiers de verrouillage doivent utiliser des URL de registres publics.
- Vérifiez les versions actuelles sur PyPI, npm et dans les notes de version du projet au moment de l’exécution. Ne vous fiez pas aux versions dont vous vous souvenez et indiquez la source lorsque vous modifiez une version minimale ou une version épinglée.
- Mettez à jour un thème à la fois, exécutez les commandes correspondantes ci-dessus et veillez à ce que `npm audit` ne présente aucune vulnérabilité de gravité élevée ou critique.
- Ne validez jamais de secrets, de clés API, de jetons ni d’URL privées.
- Les workflows utilisent `permissions: contents: read` sauf si un job en nécessite davantage, et épinglez les actions à un SHA de commit complet en indiquant la version dans un commentaire.
- Dependabot ouvre des mises à jour hebdomadaires groupées pour pip, npm, devcontainers, Docker et GitHub Actions (`.github/dependabot.yml`). Ne fusionnez une demande de tirage Dependabot que si les vérifications réussissent et qu’il s’agit d’une mise à jour mineure ou corrective. Signalez les mises à jour majeures à un responsable de maintenance.
- Les fichiers pickle ne sont pas sûrs lorsqu’ils proviennent de sources non fiables. Chargez uniquement les modèles que vous avez entraînés vous-même et gardez les applications web comme démonstrations pédagogiques locales.

## Instructions pour les demandes de tirage

- Créez une branche à partir de `main` avec un nom court, tel que `fix/regression-lesson-3-typo`. Ne forcez jamais l’envoi vers `main` et ne contournez pas la protection des branches.
- Format du titre : `[Section] Brief description`, par exemple `[Regression] Fix typo in lesson 5`.
- Limitez chaque demande de tirage à un sujet et gardez-la de petite taille.
- Dans la description, indiquez ce qui a changé et pourquoi. Ajoutez des liens vers les problèmes avec `Fixes #123`. Mentionnez les contributeurs dont vous reprenez le travail.
- Avant de l’ouvrir : exécutez les commandes pertinentes ci-dessus, vérifiez que les liens et les images fonctionnent et confirmez qu’aucun chemin de traduction n’a été modifié.
- Signez le contrat de licence de contributeur Microsoft et respectez le [Code de conduite](CODE_OF_CONDUCT.md).
- Les modifications apportées à `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` et `CONTRIBUTING.md` doivent être examinées par un responsable de maintenance humain.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->