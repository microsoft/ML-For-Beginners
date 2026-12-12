# Renforcement de la sécurité du HTML généré des leçons R

Les fichiers versionnés `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
et `lesson_12.html` intègrent Bootstrap 3.3.5 et jQuery UI 1.11.4 (leçons 1–2) ou
1.13.2 (leçons 4, 11–12). Il s’agit de correctifs locaux ciblés des dépendances, et non d’une
mise à niveau d’une bibliothèque en amont. Les mentions de licence existantes sont conservées.

Après avoir généré l’un des fichiers adjacents `.Rmd` avec `rmarkdown::render`, exécutez
ces commandes depuis la racine du dépôt (Node.js 18 ou version ultérieure):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

La commande traite les cinq chemins explicites répertoriés dans le script. Elle préserve
les fins de ligne, le contenu des leçons, les styles, la navigation et la charge utile de téléchargement de la source intégrée.
Une nouvelle application n’apporte aucune modification. La commande valide chaque entrée avant
l’écriture, rejette le code Bootstrap inattendu ou les motifs de correctif d’interface utilisateur manquants/ou en double,
et échoue plutôt que d’ignorer silencieusement un bundle de dépendance modifié.
Lorsque les outils de rendu modifient ces bundles, examinez leur nouveau code avant de mettre à jour
le hachage attendu ou les motifs de correctif. L’empreinte SHA-256 de Bootstrap est vérifiée
après normalisation de CRLF en LF, de sorte que les fins de ligne du rendu et du checkout fonctionnent toutes deux.

## Politique de correctifs locaux

- Les onglets UI échappent les barres obliques inverses **avant** la ponctuation. Le regroupement des boutons radio de l’ancienne UI
  compare littéralement les noms DOM au lieu de les interpoler dans des sélecteurs,
  en conservant les portées existantes avec ou sans formulaire.
- Les cibles d’alerte, de carrousel, de réduction, de menu déroulant, de fenêtre modale et d’onglet de Bootstrap utilisent
  des recherches limitées aux sélecteurs plutôt que des chaînes jQuery pouvant contenir du HTML.
  Les onglets acceptent toujours les cibles DOM/jQuery existantes.
- Les viewports des infobulles/et des fenêtres contextuelles, ainsi que les cibles d’affix, traitent les chaînes comme des sélecteurs tout en
  conservant les cibles DOM, jQuery et window par défaut. Les callbacks de viewport s’exécutent toujours
  une seule fois avec le contexte et l’argument d’origine ; les résultats de type chaîne utilisent également une
  recherche limitée aux sélecteurs.
- Le positionnement de l’ancienne UI traite les chaînes `of` comme des sélecteurs, conformément à la
  version d’UI plus récente intégrée. Les deux versions d’UI utilisent aussi une recherche limitée aux sélecteurs pour les
  chaînes `within` de conteneurs, tout en préservant les conteneurs élément, window et document.
  Le positionnement ancien utilise des décalages nuls pour les conteneurs window et/document,
  évitant un appel jQuery réservé aux éléments `offset()` sur ces objets.
- Les titres des infobulles et les titres/ainsi que le contenu des fenêtres contextuelles sont **uniquement du texte,**, y compris les valeurs
  provenant d’attributs DOM ou de callbacks, même lorsque `html: true` ou `data-html="true"`
  est fourni. Le balisage est affiché littéralement. La construction du modèle d’infobulle par défaut de Bootstrap/et de fenêtre contextuelle
  est conservée ; les modèles personnalisés restent du code fiable.

Il s’agit de modifications de défense en profondeur pour les sept constats de gravité élevée liés à l’échappement incomplet et les trente
constats de gravité élevée liés au traitement du DOM par Bootstrap, ainsi que douze constats de gravité moyenne liés au
viewport, à affix et au positionnement ancien. Le traitement étroitement lié des `within`
conteneurs est également renforcé. Aucun chemin d’entrée contrôlé par un attaquant n’a été
confirmé dans ces pages statiques. Le traitement de l’UI moderne déjà protégé `of` et la navigation par emplacement limitée aux fragments
ne changent pas ; leurs huit alertes semblent être
des faux positifs, et non des raisons de supprimer le code de protection. Le fait que ces vérifications réussissent
ne prouve pas que les alertes CodeQL sont résolues ; relancez CodeQL pour le confirmer
séparément. Cette commande n’ignore aucune alerte.

## Validation

Les tests Node sans dépendances vérifient la syntaxe du JavaScript intégré réel, comparent
le contenu non issu des dépendances avec Git `HEAD`, et vérifient la répétition de l’application ainsi que le rejet des
entrées inattendues. Lorsque Chrome ou Edge est installé, ils exécutent également les **véritables
scripts de dépendances intégrés** dans Chromium sans interface : chaînes dangereuses, noms de boutons radio littéraux servant de
sélecteurs,/navigation ordinaire vers les cibles, table des matières flottante,
politique de texte des infobulles/et des fenêtres contextuelles, callbacks de viewport, options d’affix, cibles de positionnement,
cibles/des conteneurs et charge utile du nom de fichier de téléchargement de la source/.

Les tests détectent les installations standard de Chrome sous Windows/et d’Edge, ou utilisent le chemin de l’exécutable
dans `R_HTML_BROWSER`. Les tests de navigateur sont explicitement ignorés si aucun navigateur n’est trouvé ;
un test ignoré ne constitue pas une validation dans le navigateur. Les bancs d’essai de navigateur et les profils isolés sont
créés sous `.github\tests` et supprimés ensuite. Le lanceur exige un rapport de navigateur
terminé dans les 40 secondes et ne met fin qu’aux processus utilisant
son profil isolé, de sorte que les processus d’arrière-plan du navigateur/de gestion des plantages ne peuvent pas faire attendre
le test indéfiniment. R, le rendu R Markdown et CodeQL ne sont
pas lancés par cette suite.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->