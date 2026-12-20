# Renforcement de la sécurité du HTML des leçons R généré

Les fichiers suivis dans le dépôt `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
et `lesson_12.html` intègrent Bootstrap 3.3.5 et jQuery UI 1.11.4 (les leçons 1–2) ou
1.13.2 (les leçons 4, 11–12). Il s’agit de correctifs locaux et ciblés des bibliothèques tierces, et non d’une
mise à niveau de la bibliothèque en amont. Les mentions de licence existantes sont conservées.

Après avoir généré l’un de leurs fichiers adjacents `.Rmd` avec `rmarkdown::render`, exécutez
ces commandes depuis la racine du dépôt (Node.js 18 ou version ultérieure):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

La commande traite les cinq chemins explicites répertoriés dans le script. Elle préserve
les fins de ligne, le contenu des leçons, les styles, la navigation et la charge utile intégrée de téléchargement de la source.
Les exécutions répétées n’apportent aucune modification. La commande valide chaque entrée avant
d’écrire, rejette tout code Bootstrap inattendu ou toute absence de/motifs de correctif d’interface utilisateur en double,
et échoue plutôt que d’ignorer silencieusement une modification du paquet de bibliothèque tierce.
Lorsque les outils de génération modifient ces paquets, examinez leur nouveau code avant de mettre à jour
l’empreinte ou les motifs de correctif attendus. L’empreinte SHA-256 de Bootstrap est vérifiée
après normalisation des fins de ligne CRLF en LF, afin que les fins de ligne de génération et de copie de travail soient prises en charge.

## Politique relative aux correctifs locaux

- Les onglets de l’interface utilisateur échappent les barres obliques inverses **avant** la ponctuation. Le regroupement des boutons radio de l’ancienne interface
  compare littéralement les noms DOM au lieu de les interpoler dans des sélecteurs,
  tout en conservant la portée existante avec ou sans formulaire.
- Les cibles des alertes, carrousels, volets réductibles, menus déroulants, fenêtres modales et onglets de Bootstrap utilisent
  des recherches limitées aux sélecteurs plutôt que la construction de chaînes jQuery pouvant contenir du HTML.
  Les onglets acceptent toujours les cibles DOM/jQuery existantes.
- Les fenêtres d’affichage des infobulles/et des fenêtres contextuelles, ainsi que les cibles d’affixation, traitent les chaînes comme des sélecteurs tout en
  conservant les cibles DOM, jQuery et window par défaut. Les fonctions de rappel des fenêtres d’affichage sont toujours exécutées
  une seule fois avec le contexte et l’argument d’origine ; les résultats sous forme de chaîne font eux aussi l’objet d’une
  recherche limitée aux sélecteurs.
- Le positionnement de l’ancienne interface traite les cibles sous forme de chaîne `of` comme des sélecteurs, à l’instar de la version plus récente de l’interface intégrée.
  Les deux versions de l’interface utilisent également une recherche limitée aux sélecteurs pour les
  chaînes `within` passées comme conteneurs, tout en préservant les conteneurs de type élément, window et document.
  Le positionnement de l’ancienne interface utilise des décalages nuls pour les conteneurs window/et document,
  évitant ainsi d’appeler une méthode jQuery réservée aux éléments `offset()` sur ces objets.
- Les titres des infobulles et des fenêtres contextuelles/leur contenu **sont uniquement du texte,**, y compris les valeurs
  issues des attributs DOM ou des fonctions de rappel, même lorsque `html: true` ou `data-html="true"`
  est fourni. Le balisage est affiché tel quel. La construction par défaut du modèle d’infobulle de Bootstrap/ou de fenêtre contextuelle
  est conservée ; les modèles personnalisés restent du code de confiance.

Il s’agit de modifications de défense en profondeur visant les sept problèmes d’échappement incomplet et les trente problèmes
graves de gestion du DOM de Bootstrap, ainsi que les douze problèmes de gravité moyenne liés aux fenêtres d’affichage, à l’affixation et au positionnement de l’ancienne interface. La gestion étroitement liée des
conteneurs `within`
est également renforcée. Aucun chemin d’entrée contrôlé par un attaquant n’a été confirmé dans ces pages statiques.
La gestion déjà protégée de l’interface moderne `of` et la navigation limitée aux fragments d’URL
restent inchangées ; leurs huit alertes semblent être des faux positifs, et non une raison de supprimer du code de protection. Réussir ces vérifications
ne permet pas d’établir que les alertes CodeQL sont résolues ; relancez CodeQL pour le confirmer
séparément. Aucune alerte n’est ignorée par cette commande.
Aucune alerte n’est ignorée par cette commande.

## Validation

Les tests Node.js sans dépendances vérifient la syntaxe du JavaScript intégré réel, comparent le contenu hors bibliothèques tierces avec Git
et `HEAD`, puis vérifient la répétition de l’application et le rejet des
entrées inattendues. Si Chrome ou Edge est installé, ils exécutent également les scripts réels **des
bibliothèques tierces intégrées** dans Chromium sans interface graphique : chaînes dangereuses, noms
de sélecteurs/des boutons radio, navigation ordinaire vers les cibles, table des matières flottante,
politique de texte des infobulles/et des fenêtres contextuelles, fonctions de rappel des fenêtres d’affichage, options d’affixation, cibles de positionnement
et/conteneurs, ainsi que la charge utile du nom de fichier de téléchargement de la source/.

Les tests détectent les installations standard de Chrome pour Windows/et d’Edge, ou utilisent le chemin de l’exécutable
indiqué dans `R_HTML_BROWSER`. Les tests de navigateur sont explicitement ignorés si aucun navigateur n’est trouvé ;
une telle omission ne constitue pas une validation dans le navigateur. Les environnements de test du navigateur et les profils isolés sont
créés dans `.github\tests` puis supprimés. Le lanceur exige un rapport de navigateur complet sous 40 secondes et ne termine que les processus utilisant
son profil isolé, afin que les processus d’arrière-plan du navigateur
chargés de gérer les plantages ne puissent pas prolonger/indéfiniment l’attente des tests. R, le rendu R Markdown et CodeQL ne sont pas
lancés par cette suite.
lancés par cette suite.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->