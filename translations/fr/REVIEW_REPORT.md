# Revue de santé du dépôt

Date de la revue : **9 décembre 2026**. Référence initiale : `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Les correctifs ultérieurs et les validations des candidats ont utilisé les branches identifiées individuellement ci-dessous ; il ne s’agit **pas** d’une certification unique et complète après correctifs de chaque tutoriel.

La revue a suivi `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md` et `TROUBLESHOOTING.md`. Le paiement partiel excluait les éléments générés `translations/` et `translated_images/`. Les correctifs concernent uniquement les sources anglaises ; les traductions générées du programme pédagogique doivent être resynchronisées via Co-op Translator. Les auteurs, remerciements, licences et espaces réservés aux exercices des apprenants existants ont été préservés.

## 1. Résumé exécutif

**État général : 5/10, provisoire.** Il s’agit du jugement d’un responsable de maintenance, pas d’un score de qualité statistique. L’exécution, l’exactitude technique, les liens, la validation de sécurité et l’automatisation de la maintenance reçoivent chacune 1/2 : des améliorations notables ont été vérifiées, mais aucun de ces domaines n’est entièrement validé. Ce score ne doit pas être interprété comme une approbation de mise en production.

Le registre initial d’exécution contient **51 notebooks : 20 réussis, 22 échoués et 9 bloqués faute de R**. Parmi les 42 notebooks Python, 20 se sont exécutés jusqu’au bout au départ ; les exercices vides sont inclus dans ces décomptes bruts. Des réexécutions ciblées ont ensuite vérifié les solutions réparées, la structure restaurée des notebooks de départ, les prédictions réelles de Flask, l’inférence ONNX, l’application de quiz et la navigation Docsify. La réussite d’un notebook de départ vide ne constitue qu’un test sommaire d’analyse syntaxique et d’exécution, pas l’achèvement de sa leçon.

Neuf PR de correctifs ciblés ont été ouvertes. GitHub a ensuite indiqué que les neuf avaient été fusionnées ; ces fusions ont eu lieu en dehors des commandes de fusion de cette session. Les 25 PR ouvertes préexistantes ont toutes fait l’objet de revues protégées par head ; deux revues d’exécution ont été mises à jour après la fin de leurs longues exécutions. Les sept problèmes d’origine restent ouverts, avec leurs dispositions et commentaires rédigés ci-dessous.

### Les 10 principaux risques et décisions restants

1. **Fuite de données dans l’évaluation :** les données de classification sont rééchantillonnées avant la séparation entraînement/test dans la source d’origine. #1069 est la correction de fond ; sa validation Python combinée avec #1070 a réussi, mais elle nécessite encore une revue par un responsable de maintenance.
2. **Qualification interlangue incomplète :** neuf notebooks R et neuf sources Rmd n’ont pas été exécutés/rendus. La compatibilité des paquets R et le HTML généré par R ne peuvent pas être certifiés à partir d’exécutions Python.
3. **API d’apprentissage par renforcement héritées :** la solution Gymnasium de #1087 s’exécute, mais la migration reste une PR fonctionnelle existante qui nécessite une revue. Une exécution stochastique a obtenu une récompense moyenne de 190.17 ; elle n’a pas établi que CartPole-v1 était résolu.
4. **Arriéré de sécurité non résolu :** la référence initiale contenait 26 alertes Dependabot et 60 alertes d’analyse du code. Les audits locaux propres d’environnements sélectionnés ne clôturent pas ces alertes et ne garantissent pas la sécurité de l’ensemble du dépôt.
5. **HTML R généré :** 57 alertes d’analyse du code concernent du HTML R généré/du contenu fournisseur. Régénérez-le avec une chaîne d’outils R prise en charge et relancez l’analyse ; ne modifiez pas manuellement les bibliothèques regroupées/minifiées.
6. **Prérequis de données externes :** les solutions d’avis sur les hôtels nécessitent le jeu de données Kaggle obtenu séparément et les fichiers dérivés. Aucun prérequis d’authentification, de licence ou de téléchargement du jeu de données n’a été contourné.
7. **Sémantique ARIMA :** la compatibilité horaire/tensorielle est corrigée, mais les corrections de l’horizon/des axes dans le README de #1072 restent une décision de revue distincte. Ne fusionnez pas le tableau de cibles supplémentaires de #1065.
8. **Dette de liens restante :** 29 cibles externes uniques ont initialement renvoyé une erreur 404/410 et 32 n’ont pas pu être vérifiées. Onze points de terminaison de quiz R retirés ont été remplacés, mais la vérification complète des liens n’a pas été relancée sur une seule révision combinée finale.
9. **Contrôles automatisés incomplets :** les workflows de build actuels ne qualifient pas toutes les solutions Python/R, les prérequis de jeux de données et les liens à chaque PR. La fusion automatique du dépôt est désactivée ; elle n’a pas été contournée.
10. **La provenance des versions utilise toujours des artefacts modèles :** la connexion de sortie SLSA est réparée, mais le workflow crée toujours des artefacts fictifs. Un responsable de maintenance doit choisir de vrais sujets de version ou retirer le modèle inutilisé.

### Environnement et couverture

| Domaine | Résultat mesuré |
|---|---|
| Python | Environnement Python 3.11.14 isolé ; exécution des sources dans des copies jetables |
| Pile principale testée | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Autres environnements d’exécution testés | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / conteneur | `Rscript` indisponible ; moteur Linux de Docker indisponible. Aucune affirmation concernant un build R 4.x ou devcontainer |
| Intégrité des quiz | 52 identifiants de quiz en anglais, 156 questions, exactement une clé de réponse par question |
| Inventaire des liens | 1 409 occurrences de liens extraites ; 570 URL externes uniques : 509 réussies, 29 erreurs HTTP 404/410, 32 bloquées/non vérifiées ; quatre cibles internes véritablement manquantes |
| Docsify | Version 4.13.1 rendue ; barre latérale racine avec 19 liens ; navigation de la leçon sur les outils de régression rendue avec 15 liens dans la barre latérale et les identifiants de quiz 9/10 |
| Revue du contenu | Revue technique ciblée des échecs, API, ordre d’évaluation, sémantique des prévisions et quiz ; pas une vérification indépendante exhaustive de chaque affirmation en prose, graphique ou attribution d’auteur |

L’inventaire des dépendances/importations comprend les fonctions auxiliaires Python et les cellules des notebooks, le manifeste des exigences Python, les deux manifestes/fichiers de verrouillage npm et les déclarations de bibliothèques R. Les décomptes et les API obsolètes ci-dessous sont plus fiables que de supposer que chaque dépendance déclarée est épinglée ou testée indépendamment.

## 2. Résultats leçon par leçon

Le tableau distingue une solution exécutée d’un notebook de départ contenant des exercices. **R bloqué** signifie que ni le notebook R ni le fichier Rmd correspondant n’ont été qualifiés. **S.O.** signifie qu’il n’y a pas de notebook correspondant dans cette leçon, et non que sa prose a été certifiée indépendamment.

La colonne des liens rompus compte les cibles externes uniques ayant renvoyé une erreur 404/410 dans l’instantané d’origine au sein de l’arborescence de cette leçon. Zéro n’exclut pas les requêtes bloquées, le contenu soft-404, les liens génériques vers la page d’accueil des quiz ou les cibles internes manquantes. Les paires README/quiz des 26 leçons en anglais évaluées ont toutes été corrigées et vérifiées par rapport aux titres en ligne dans #1097.

| Leçon | Exécutions (Py/R) | Problèmes d’exactitude / limites | API obsolètes | Liens rompus, référence initiale | Action |
|---|---|---|---:|---|
| 1. Introduction à l’apprentissage automatique | S.O. / S.O. | Trois notions du quiz nécessitaient une formulation plus précise ; aucune affirmation selon laquelle tout l’apprentissage automatique simule un cerveau | Aucune établie lors de la revue ciblée de la prose | 0 | #1104 modifie quatre chaînes du quiz en anglais |
| 2. Histoire de l’apprentissage automatique | S.O. / S.O. | Aucun défaut technique ciblé établi ; les affirmations historiques n’ont pas été entièrement vérifiées à l’aide de sources | S.O. | 0 | Liens des quiz corrigés ; conserver le suivi de la revue du contenu |
| 3. Équité | S.O. / S.O. | Les remplacements de ressources sur l’IA responsable ont été résolus indépendamment | Destinations de ressources retirées | 0 | #1046 revue ; fusion automatique rejetée par la politique du dépôt |
| 4. Techniques d’apprentissage automatique | S.O. / S.O. | Aucun défaut ciblé établi ; pas une certification complète de l’exactitude | S.O. | 0 | Liens des quiz corrigés |
| 5. Outils de régression | Solution réussie ; test sommaire du notebook de départ restauré réussi / R bloqué | Le notebook de départ vide doit rester un exercice, et non devenir une solution copiée | Aucune ne bloquant la solution Python | 1 | #1096 fusionnée ; validation R toujours nécessaire |
| 6. Données de régression | Notebook de départ/solution Python réussis / R bloqué | Aucun nouveau défaut d’exécution établi | Aucune API Python bloquante trouvée | 0 | Conserver la distinction entre la sortie de la solution et l’exercice pour débutants |
| 7. Régression linéaire / polynomiale | Python réussi / R bloqué | Le remplacement proposé dans #1057 pointe vers une section sur la transformation logarithmique | Lien vers une ressource, pas une API de modèle | 3 | Suggestion de lien d’ancrage pour le polynôme publiée dans un commentaire ; #1048 concerne plusieurs liens/images R |
| 8. Régression logistique | Python réussi / R bloqué | Aucun nouveau défaut d’exécution établi | La cible de documentation pandas supprimée nécessite un remplacement adéquat | 1 | Préserver la sémantique du modèle ; terminer la qualification R/des liens |
| 9. Application web UFO | Solution réussie ; test sommaire du notebook de départ réussi / S.O. | Les tests de prédiction réelle/ordre des caractéristiques ont réussi après les correctifs de validation/configuration ; aucune affirmation sur l’exactitude | Des avertissements subsistent dans le notebook d’entraînement inchangé | 0 | #1096 et #1100 fusionnées |
| 10. Introduction à la classification | Solution réussie ; également relancée avec des correctifs candidats / R bloqué | SMOTE doit être appliqué après la séparation des données d’origine ; l’ancien CSV équilibré doit être régénéré | Correction de l’ordre d’évaluation, pas seulement de la syntaxe | 2 | #1069 revue ; quatre exécutions combinées de la solution Python réussies |
| 11. Premiers classificateurs | Échec initial ; solution candidate réussie / R bloqué | Préserver l’intention explicite OvR tout en supprimant l’argument obsolète | `multi_class` supprimé | 3 | Exécution combinée de #1070 + #1069 réussie ; pas une CI indépendante de la tête de PR |
| 12. D’autres classificateurs | Solution réussie ; nouvelle exécution candidate réussie / R bloqué | Hérite du problème de données de classification/de l’ordre d’évaluation | Aucune API bloquante distincte établie | 2 | #1069 ; R et les liens des sources doivent encore être qualifiés |
| 13. Classification appliquée | Solution réussie ; inférence ONNX native et dans le navigateur réussie / S.O. | Même préoccupation de fuite de données ; le test sommaire d’inférence ne valide pas l’exactitude | L’environnement d’exécution CDN du navigateur existant a également chargé le modèle | 0 | #1069 revue ; le vecteur à la sauce soja a produit `japanese` dans les deux environnements d’exécution |
| 14. Visualiser le regroupement en grappes | Échec initial ; solution complète réparée réussie / R bloqué | Limiter la corrélation aux caractéristiques numériques | `corr` avec types mixtes ; seaborn `FacetGrid(size=...)` | 3 | #1098 fusionnée ; invariants numériques/graphiques validés |
| 15. K-moyennes | Échec initial ; solution complète réparée réussie / R bloqué | Le notebook du testeur classe à tort une cible continue ; il n’a volontairement pas été remanié | `lineplot` positionnel seaborn ; cellule de prose marquée comme Python | 2 | #1098 fusionnée ; vérifications des coudes/grappes réussies ; décision de modélisation nécessaire pour le testeur |
| 16. Introduction au TAL | S.O. / S.O. | Les ressources NLTK doivent être installées en plus des paquets Python | Prérequis de corpus/ressources | 0 | Ne pas confondre l’installation des paquets avec celle du corpus |
| 17. Tâches de TAL | S.O. / S.O. | Aucune affirmation d’exécution ciblée pour les exemples en prose uniquement | Cible de corpus/ressource externe retirée | 1 | Sélectionner un remplacement pour la ressource |
| 18. Traduction / analyse de sentiment | La référence initiale ne contenait pas de texte local ; les six cellules de la solution ont ensuite toutes réussi avec les prérequis / S.O. | Livre du domaine public + `punkt_tab` requis ; le service de traduction de remplacement a imposé une limitation du débit | `TextBlob.translate()` supprimé dans la prose | 0 | #1071/#1062 revues ; approbation de la dépendance non résolue en privé |
| 19. Avis sur les hôtels 1 | Test sommaire du notebook de départ réussi ; solution bloquée par un prérequis / S.O. | Jeu de données Kaggle requis ; solution complète non qualifiée | Aucune conclusion sur l’API au-delà du blocage lié aux données | 0 | #1096 fusionnée ; obtenir un jeu de données autorisé et relancer |
| 20. Avis sur les hôtels 2 | Test sommaire du notebook de départ réussi ; trois solutions bloquées par un prérequis / S.O. | Données d’origine/filtrées sur les hôtels requises ; exactitude de la sortie non vérifiée | Aucune conclusion sur l’API au-delà du blocage lié aux données | 0 | #1096 fusionnée ; exécuter toutes les étapes après la préparation autorisée des données |
| 21. Introduction aux séries temporelles | Échec initial ; solution complète réparée réussie en 46.25s / S.O. | Préservation exacte des 26,304 lignes d’entrée vérifiée | Fréquence horaire en majuscules | 0 | #1101 fusionnée ; toutes les copies des fonctions auxiliaires couvertes |
| 22. ARIMA | Échec initial ; solution complète de compatibilité réussie en 581.67s / S.O. | Le problème d’horizon/prose/axes persiste séparément ; le MAPE indiqué dépend de l’exécution | Fréquence `H`, `as_matrix` supprimé | 0 | #1101 fusionnée ; #1072 revue, modifications demandées pour #1065 |
| 23. SVR | Échec initial ; solution réussie en 45.81s / S.O. | Le notebook de travail s’arrête volontairement à `x_train, y_train = None` ; ce n’est pas un défaut de solution incomplète | `as_matrix` supprimé, valeurs horaires par défaut | 0 | #1101 fusionnée ; avertissement sur les noms des caractéristiques toujours présent |
| 24. Apprentissage par renforcement Q | Échec initial ; les deux solutions candidates ont réussi / S.O. | Principale : 78.5s, devoir : 156.9s ; durées et sorties stochastiques ne sont pas des garanties déterministes | `np.float` supprimé ; indentation du README | 0 | #1088 revue avec les preuves d’exécution complète finales |
| 25. Gym | Échec initial ; solution candidate complète réussie en 1,207.9s / S.O. | 100,000 épisodes d’entraînement ; récompense moyenne d’évaluation de 190.17/100 épisodes, sans affirmation que la tâche est résolue | Gym vers Gymnasium ; API reset/step/render | 1 | #1087 revue ; consolider #1082 ; interface de bureau non vérifiée |
| 26. Applications concrètes | S.O. / S.O. | Aucun défaut technique ciblé établi | Ressources de déploiement/segmentation retirées | 2 | Liens des quiz corrigés ; curation des ressources toujours nécessaire |
| Post-scriptum de débogage supplémentaire | S.O. / S.O. | Aucune paire de quiz en anglais définie ; ne pas inventer ni réutiliser des identifiants d’évaluation sans rapport | S.O. | 0 | Le responsable du programme pédagogique doit décider s’il s’agit d’une leçon évaluée ou d’un post-scriptum non évalué |
| Supplément : fondamentaux de PyTorch | Notebook complet exécuté en 18,6 s / N/A | L’exécution ne constitue pas une certification complète du contenu pédagogique/du contenu | Aucune API bloquante dans la version de PyTorch testée | Voir l’inventaire racine | À conserver à part des 26 évaluations classiques de machine learning |

Les fichiers README de postface des 27 leçons/comportaient des marqueurs de devoir/défi/à examiner ou de contrôle des connaissances. Cette vérification structurelle ne prouve pas la qualité ou l’exhaustivité de chaque exercice. La navigation racine répertorie 25 leçons numérotées et deux postfaces, tandis que le dépôt décrit 26 leçons évaluées ; clarifier cette présentation sans modifier les crédits des auteurs ni inventer d’évaluations.

### Vérifications de l’application

La réparation Flask comporte dix tests ciblés qui utilisent, dans une arborescence de données temporaire, un modèle entraîné à partir du notebook de solution réel. Ils couvrent les caractéristiques valides/réordonnées/décimales, la cardinalité exacte, les caractéristiques manquantes/supplémentaires/en double/non numériques/non finies/et hors limites, les limites inclusives, l’emplacement du modèle depuis un répertoire de travail différent, les indications en cas de modèle manquant et le démarrage direct sans mode débogage. L’ancien fichier pickle suivi n’a pas été remplacé ni présenté comme un modèle portable.

Le modèle ONNX de classification appliquée s’est chargé dans ONNX Runtime 1.32.0 et a renvoyé `thai` pour une entrée de test de fumée constituée d’un vecteur nul float32 de forme `(1, 380)`. L’application Web réelle a également chargé son environnement d’exécution CDN/modèle : la sélection de la sauce soja a produit `japanese`, conformément à l’inférence native lorsque la caractéristique 327 est activée. Une sélection vide a affiché le message de validation attendu, sans erreur d’inférence capturée. Il s’agit de vérifications sommaires du chargement/des entrées/des sorties et de l’interface, et non de la précision ou de toutes les combinaisons d’entrées.

## 3. Triage des problèmes

Les sept problèmes ouverts ont été récupérés avec `gh issue list --state open --limit 500` ainsi que leurs champs structurés. Les sept sont valides au regard de la version de référence d’origine ; aucun n’a été fermé discrètement comme obsolète ou déclaré corrigé au seul motif qu’une PR candidate existe.

Les commentaires suivants sont des brouillons et n’ont pas été publiés sur les problèmes. Les étiquettes sont des recommandations, et non l’affirmation qu’elles ont été appliquées. Aucune information sur les vulnérabilités ne doit figurer dans ces commentaires publics.

| # | Titre | Catégorie | Reproduction / état | Action recommandée |
|---|---|---|---|---|
| #1084 | Le lien vers le jeu de données du devoir ne fonctionne plus (Licence poétique / Emily Dickinson) | Lien cassé / prérequis de données | Valide ; le point de terminaison de remplacement de PoetryDB a renvoyé 446 poèmes et le test de fumée local de sentiment a réussi | Lien #1085 ; examen par le responsable, puis fermeture après fusion/confirmée |
| #1081 | 8-Renforcement/2-Gym obsolète | Bogues / dépendance | Échec valide de l’ancienne API ; #la candidate 1087 s’exécute entièrement | Regrouper avec #1087/#1082 ; ne pas fusionner automatiquement la migration |
| #1063 | 7-Séries temporelles/2-Bogues ARIMA | Contenu / exactitude des prévisions | Problème valide de l’horizon/et du graphique, indépendant de la compatibilité pandas réparée | Examiner #1072 ; à privilégier par rapport à #1065 ; laisser ouvert jusqu’à vérification de la correction sémantique |
| #1061 | fonction translate introuvable dans textblob | Bogues / API supprimée | Valide avec la version actuelle de TextBlob ; le remplacement proposé a été limité par le débit | Regrouper avec #1071/#1062 ; la décision concernant la dépendance reste privée |
| #1059 | multi_class utilisé dans le tutoriel est obsolète avec sklearn 1.5 | Bogues / API supprimée | La solution actuelle échouait ; la candidate explicite OvR a réussi | Examiner #1070 avec #1069 ; à privilégier par rapport à #1060 |
| #1056 | Le lien vers l’exemple de régression polynomiale est obsolète | Lien cassé | Valide ; la nouvelle page proposée résout le problème, mais la sous-section est incorrecte | Appliquer la suggestion en ligne sur #1057 ; petite tâche de documentation adaptée, avec une PR active déjà ouverte |
| #1055 | SMOTE avant train_test_split fausse l’évaluation | Contenu / exactitude de l’évaluation | Valide ; les échantillons synthétiques ne doivent pas faire partie de la distribution de test | Examiner #1069, régénérer les données et examiner les métriques ; ce n’est pas une modification de modélisation adaptée à une première contribution |

**Brouillon pour #1084:** « Merci d’avoir signalé ce problème. Le lien vers le corpus du devoir doit être remplacé. J’ai vérifié le point de terminaison PoetryDB proposé dans #1085 : le JSON expose les titres et les vers des poèmes, et l’exemple de sentiment TextBlob utilisant le fichier enregistré/s’exécute. Merci d’examiner ce remplacement ciblé ; ce problème doit rester ouvert jusqu’à ce que la mise à jour du devoir soit fusionnée et vérifiée. »

**Brouillon pour #1081:** « Confirmé avec les dépendances actuelles. La solution complète de #1087 fonctionne désormais avec Gymnasium, y compris ses 100 000 épisodes d’entraînement et la sortie GIF dans un environnement sans interface graphique. Cela valide l’exécution, pas la résolution de la tâche ni le rendu sur ordinateur. Merci de regrouper les modifications qui se chevauchent de #1082 et de ne fermer ce problème qu’après examen et fusion de la migration. »

**Brouillon pour #1063:** « Confirmé. Les réparations de compatibilité dans #1101 ne résolvent pas à elles seules les problèmes de sémantique de la cible des prévisions et des graphiques du README. #1072 traite ces problèmes ; #1065 ajoute plutôt une cible supplémentaire pour un horizon de trois pas. Merci de vérifier les horizons 1 et 3 et de veiller à la cohérence du README et de la solution avant de fermer ce problème. »

**Brouillon pour #1061:** « Confirmé : la version actuelle de TextBlob n’expose plus translate(). #1071 propose une dépendance de traduction distincte, tandis que #1062 rend l’ancien appel inexécutable. La requête au service de remplacement en direct a été limitée pendant l’examen ; elle n’est donc pas considérée comme entièrement qualifiée. Merci de choisir une approche prise en charge pour un service facultatif avant de fermer ce problème. »

**Brouillon pour #1059:** « Confirmé dans l’environnement scikit-learn actuel. Avec #1070 et la correction distincte de l’ordre d’évaluation dans #1069, les quatre solutions Python de classification s’exécutent. Il s’agit d’éléments probants issus de l’application conjointe des deux correctifs, et non d’une CI indépendante sur la tête de chaque PR. Merci d’examiner la modification explicite de OneVsRestClassifier plutôt que de conserver l’appel principal obsolète. »

**Brouillon pour #1056:** « Confirmé. La page de remplacement proposée dans #1057 existe, mais sa section renvoie à la transformation logarithmique plutôt qu’aux exemples polynomiaux. Une suggestion en ligne pointe désormais vers la section active des exemples de régression polynomiale. Merci d’appliquer cette correction ciblée et de resynchroniser les traductions générées à partir de l’anglais. »

**Brouillon pour #1055:** « Confirmé. Effectuer la séparation après le rééchantillonnage compromet la distribution d’évaluation. #1069 déplace le rééchantillonnage vers les données d’entraînement ; les quatre notebooks de solution Python s’exécutent avec ce changement et #1070. Merci de régénérer le fichier CSV nettoyé d’origine non équilibré plutôt que de réutiliser un artefact déjà équilibré, puis d’examiner les métriques obtenues sur les données mises de côté avant de fermer ce problème. »

## 4. Examen des demandes de fusion

L’inventaire d’origine utilisait `gh pr list --state open --limit 200`. Les 25 PR existantes ont été examinées selon leur portée, la révision de leur tête, les vérifications, la CLA, les conflits, l’état de fusion, les traductions générées et leur ancienneté. Les examens n’ont été publiés qu’après confirmation que la PR était toujours ouverte sur la tête inspectée ; l’ancre incorrecte de la section sur les polynômes a donné lieu à une véritable suggestion en ligne sur GitHub./La colonne CI ci-dessous contient les vérifications signalées par GitHub dans l’instantané capturé. La réussite d’une vérification CLA ou CodeQL ne signifie pas qu’un notebook a été exécuté. Les métadonnées de fusion d’origine indiquaient que la fusion était possible, mais bloquée par une révision requise ; les réponses ultérieures de la liste renvoyaient parfois

, ce qui ne prouve pas qu’un conflit ou qu’une exigence de révision ait disparu./et `UNKNOWN`ne constitue pas une preuve de la disparition d’un conflit ou d’une exigence de révision.

L’ancienneté et l’inactivité correspondent au nombre de jours calendaires UTC jusqu’au 9 décembre 2026, calculé à partir des dates de création/et de mise à jour capturées avant la publication de ces examens. Il ne s’agit pas de durées mesurées en heures, ni d’une raison de fermer automatiquement une correction pourtant valide.

<!-- PR_TABLE -->

| # | Titre | Ancienneté / jours d’inactivité | Instantané CI | Risque | Décision / examen réel |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Corriger np.float supprimé et une erreur d’indentation dans 1-QLearning | 8 / 8 | licence/cla: SUCCESS | Modification fonctionnelle de la leçon | La candidate complète a réussi ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrer la leçon 2-Gym de l’ancien Gym vers Gymnasium | 8 / 8 | licence/cla: SUCCESS | Migration fonctionnelle ; apprentissage non déterministe | La candidate complète a réussi ; regrouper avec #1082 ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Corriger le chargement des données horaires avec pandas 3 | 8 / 8 | licence/cla: SUCCESS | Couverture partielle de compatibilité | Recommander la fermeture ; remplacée par la version fusionnée #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Rétablir le téléchargement d’un corpus de poèmes pour le devoir d’analyse de sentiment en TAL | 13 / 13 | licence/cla: SUCCESS | Modification limitée de la documentation des ressources de données | Point de terminaison/sentiment local vérifié ; décision du responsable ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Mise à jour du code du README sur le clustering | 19 / 19 | licence/cla: SUCCESS | Portée du flux de travail mixte ; notebook invalide | Modifications demandées ; scinder et/supprimer les modifications remplacées ; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrer les exemples Gym vers Gymnasium | 31 / 18 | licence/cla: QUEUED | Migration fonctionnelle qui chevauche une autre | Regrouper avec #1087 ; tête distincte non exécutée ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | maintenance(i18n): synchroniser les traductions avec les dernières modifications de la source | 33 / 32 | Analyser (les actions): SUCCESS ; analyser (javascript-typescript): SUCCESS ; analyser (python): SUCCESS ; licence/cla: QUEUED ; CodeQL : SUCCESS | Traductions générées ; hors du périmètre de modification | Examen par le responsable des traductions ; pas de fusion automatique ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Corriger les cibles de prévision ARIMA et les axes des graphiques | 33 / 0 | Analyser (les actions): SUCCESS ; analyser (javascript-typescript): SUCCESS ; analyser (python): SUCCESS ; CodeQL : SUCCESS ; licence/cla: SUCCESS | Exactitude des prévisions | Validation suggérée de l’horizon/et des graphiques ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Remplacer l’API de traduction TextBlob supprimée | 33 / 0 | Analyser (les actions): SUCCESS ; analyser (javascript-typescript): SUCCESS ; analyser (python): SUCCESS ; CodeQL : SUCCESS ; licence/cla: SUCCESS | Nouveau service/dépendance ; limitation du débit à l’exécution | Modifications suggérées ; décision privée sur la dépendance en attente ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Remplacer le paramètre LogisticRegression obsolète multi_class paramètre | 33 / 0 | Analyser (les actions): SUCCESS ; analyser (javascript-typescript): SUCCESS ; analyser (python): SUCCESS ; CodeQL : SUCCESS ; licence/cla: SUCCESS | API supprimée ; préserver la sémantique OvR | Exécutions Python combinées réussies ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] N’appliquer SMOTE qu’après avoir séparé les données d’entraînement et de test | 33 / 0 | Analyser (les actions): SUCCESS ; analyser (javascript-typescript): SUCCESS ; analyser (python): SUCCESS ; CodeQL : SUCCESS ; licence/cla: SUCCESS | Fuite dans l’évaluation / métriques | Exécutions Python combinées réussies ; examen humain/de R ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Corriger le tableau de sortie et les graphiques de la leçon ARIMA | 33 / 33 | licence/cla: SUCCESS | Quatrième cible incorrecte | Modifications demandées ; privilégier #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Corriger l’exemple TextBlob translate dans 3-Translation-Sentiment | 35 / 33 | licence/cla: SUCCESS | L’exercice reste inexécutable | Regrouper l’approche prise en charge avec #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Corriger : multi_class bogue de paramètre obsolète | 38 / 32 | licence/cla: SUCCESS | Appel principal obsolète toujours présent | Modifications demandées ; privilégier #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Corriger le lien cassé vers les exemples de régression polynomiale (#1056) | 41 / 33 | licence/cla: SUCCESS | Destination vers la mauvaise sous-section | Modifications demandées ; remplacement en ligne publié ; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licence/cla: QUEUED | Projet racine sans rapport et non intégré | Recommander la fermeture ou une proposition distincte à portée définie ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Corriger le notebook vide en rétablissant une structure JSON valide (#1010) | 62 / 33 | licence/cla: QUEUED | La solution complète remplace l’exercice destiné à l’apprenant | Recommander la fermeture ; remplacée par #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Corriger les chemins d’images et les liens cassés dans les notebooks de solution R | 63 / 33 | licence/cla: SUCCESS | Liens de documentation dans les sources R | Rebase suggéré ; rendu R indisponible ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Faire pointer le lien STAT 501 Polynomial Regression Examples vers la page actuelle | 72 / 33 | licence/cla: SUCCESS | Traductions générées ; mauvaise sous-section | Modifications demandées ; regrouper avec la correction anglaise ; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Remplacer le lien retiré vers Microsoft Responsible AI | 72 / 26 | licence/cla: SUCCESS | Modification mineure de lien vers une ressource | Fusion automatique sous conditions refusée ; décision du responsable ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | corriger l’utilisation obsolète de pandas as_matrix utilisation | 88 / 33 | licence/cla: SUCCESS | Partiel/modification d’une fonction auxiliaire en double | Recommander la fermeture ; remplacée par #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Ajouter au README une feuille de route de démarrage rapide GitHub Codespaces et des parcours pédagogiques | 88 / 33 | license/cla: SUCCESS | Ajout substantiel de configuration/feuille de route | Clarifier le partage suggéré/les exigences ; examen du responsable ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | fix(docs): mettre à jour la mise en forme du texte dans le notebook 2-Regression tools | 90 / 33 | license/cla: QUEUED | L'exemple complet remplace le contenu de démarrage | Recommander la fermeture ; remplacée par #1096 ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Remplacer as_matrix() par to_numpy() pour les tableaux | 121 / 33 | license/cla: SUCCESS | Modification dupliquée de l'assistant central | Recommander la fermeture ; remplacée par #1101 ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Remplacer as_matrix() par to_numpy() pour assurer la compatibilité | 121 / 33 | license/cla: SUCCESS | Un seul assistant local concerné | Recommander la fermeture ; remplacée par #1101 ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Actions de fusion

La seule tentative de fusion était gardée par `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, après vérification de sa portée restreinte et des destinations de remplacement. GitHub l'a rejetée, car la fusion automatique n'est pas activée pour ce dépôt. Aucune fusion immédiate, autre API de fusion, poussée forcée ni contournement des protections n'a suivi.

Aucune migration de version majeure, modification de flux de travail, PR de traduction générée ni modification substantielle de modélisation n'a été fusionnée automatiquement par cette session. GitHub a ensuite signalé les fusions de PR de correction nouvellement ouvertes ; leur état actuel est indiqué ci-dessous sans attribuer ces actions de fusion externes à cet examen.

## 5. Résultats et limites de sécurité

Les enregistrements sensibles des scanners et les recherches sur l'applicabilité ont été conservés dans des artefacts de session privés. Aucun détail de vulnérabilité n'a été publié dans des issues publiques. Le brouillon privé de triage orienté MSRC n'est **pas** un avis soumis et ne prétend pas que les résultats des scanners ont été validés comme des vulnérabilités exploitables.

La référence comptait **26 alertes Dependabot ouvertes** (3 critiques, 8 élevées, 13 moyennes, 2 faibles), **60 alertes d'analyse de code ouvertes** (43 élevées, 17 moyennes), et aucun enregistrement d'alerte d'analyse des secrets dans la réponse d'API capturée. Les comptes des différents scanners se chevauchent et ne doivent pas être additionnés pour obtenir un nombre de vulnérabilités exploitables distinctes. Une réponse vide de l'analyse des secrets ne prouve pas qu'aucun secret n'existe dans l'historique.

| Gravité | Domaine | Résultat / état des preuves | Correctif ou prochaine action | PR |
|---|---|---|---|---|
| CRITICAL / HIGH / MEDIUM / LOW, attribuée par le scanner | Alertes de dépendances | 26 alertes de référence ; l'impact à l'échelle du dépôt et la résolution ne sont pas établis | Relancer l'analyse des graphes fusionnés ; trier en privé les alertes restantes propres aux manifestes | #1102 remplace le graphe du quiz, pas toutes les dépendances du dépôt |
| HIGH / MEDIUM, attribuée par le scanner | Analyse de code | 60 alertes de référence ; 57 concernent le HTML R généré/le contenu fournisseur | Régénérer avec une chaîne d'outils R prise en charge et relancer l'analyse ; évaluer en privé les enregistrements restants de première partie | Aucun rejet global ni correctif manuel de bibliothèque minifiée |
| Résultat d'audit de dépendances, sans prétention d'exploit | Graphe npm du quiz | Audit initial : 41 résultats ; nouveau graphe verrouillé : zéro résultat signalé | Installation propre, compilation, lint, tests ciblés et balayage complet du navigateur réussis | #1102 |
| Renforcement LOW | Portées des jetons des flux de travail existants | La compilation Lock/SLSA ne définissait pas explicitement les portées minimales | Portées du travail de verrouillage des issues limitées à l'écriture des issues ; droits par défaut de compilation passés en lecture seule ; portées de provenance existantes conservées | #1103 |
| Correction / intégrité LOW | Sortie du flux de travail de provenance | L'étape de hachage émettait une clé différente de celle attendue par le consommateur de sortie du travail | Relier la clé émise `digests` et vérifier les hachages réels des fichiers | #1103 ; les véritables sujets de publication nécessitent toujours une décision |
| Renforcement, aucun exploit distant établi | Tutoriel Flask local | Le comportement d'entrée/configuration/débogage était fragile ; seul le chargement local de modèles de confiance a été observé | Caractéristiques nommées avec validation finie/de plage, erreurs explicites, chemin de modèle déterministe et démarrage sans mode débogage | #1100 |
| Applicabilité non confirmée | Dépendance facultative réservée à la validation | La plage ouverte d'un avis historique a produit un signalement supplémentaire ; la présence d'un comportement malveillant dans les versions ultérieures n'a pas été établie | Ajout supprimé sans neutraliser l'avis ; l'audit de l'environnement restauré ne signale aucun résultat ; suivi privé conservé | Aucune nouvelle dépendance issue de cette expérience n'a été ajoutée dans le cadre de cet examen |
| Non vérifié | Outils PDF racine | L'audit npm racine a échoué avec « must provide string spec » via le registre configuré et les tentatives directes auprès du registre | Réparer/reproduire séparément le graphe d'audit/des outils ; résultat non concluant | Suivi par les responsables |

Les cinq flux de travail actuels inspectés utilisaient déjà des références d'action par SHA de commit. Aucun usage de `pull_request_target` ni aucune interpolation directe dans des commandes shell d'expressions d'événements non fiables n'a été établi par l'examen limité du code source. Cela ne constitue pas une garantie exhaustive pour les modifications futures des flux de travail ou les composants internes des actions tierces.

Le `pip-audit` final dans un environnement isolé ne signale aucune vulnérabilité connue **après la suppression de la dépendance facultative réservée à la validation**. Cela ne prouve pas que les exécutions antérieures étaient sûres, n'établit pas la provenance des artefacts, ne vérifie pas toutes les installations possibles des apprenants et ne remplace pas le triage des alertes GitHub. Recréer les environnements de validation jetables avant tout autre travail sur des dépendances non fiables.

### Format du résumé de l'examen de sécurité

L'observation de renforcement confirmée ci-dessous est de faible gravité ; il ne s'agit pas d'une nouvelle vulnérabilité exploitable démontrée. Les enregistrements provenant uniquement des scanners restent distincts de cette observation au niveau du code source.

| # | Gravité | Fichier | Lignes | Vulnérabilité | Confiance |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ LOW | `.github/workflows/lock.yml` | 10-11, portée corrigée | Portée minimale explicite du jeton manquante ; corrigée | 10/10 pour l'observation de configuration |

Le responsable a sélectionné « Fix all issues » pendant l'examen. Les correctifs de portée limitée ci-dessus ont été implémentés ; l'applicabilité des scanners non résolue, la régénération R et la qualification de l'environnement restent explicitement ouvertes au lieu d'être présentées comme des vulnérabilités corrigées.

## 6. PR de correction ouvertes

Chaque correctif utilise une branche/thématique distincte et conserve le modèle complet de PR de traduction du dépôt avec un contexte N/A. La source anglaise du quiz sous `quiz-app/src/assets/translations/en.json` n'est pas une traduction générée à la racine. Les fichiers sources des quiz non anglophones n'ont pas été modifiés.

Les états ci-dessous sont des instantanés en temps réel, pas des promesses d'état futur. Les preuves complètes et les limites restantes figurent dans le corps de chaque PR ; le rapport doit être mis à jour plutôt que de considérer tacitement toute modification ultérieure du dépôt comme faisant partie de cet examen.

<!-- FIX_PR_TABLE -->

| PR | Thème | État actuel | Validation |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Restaurer quatre notebooks de démarrage vides et valides | MERGED | Vérifications rapides nbformat/liens/nbconvert pour les quatre notebooks |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Lier les 26 paires de quiz du README anglais | MERGED | 52 titres/ID actifs ; liste d'autorisation exacte limitée au contenu |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilité pandas/seaborn du clustering | MERGED | Deux solutions complètes et invariants des graphiques/clusters |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Réparer les liens de quiz obsolètes dans les sources R anglaises | MERGED | 14 fichiers / 22 substitutions ; 11 titres d'endpoint actifs |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Entrées de prédiction Flask et configuration locale | MERGED | 10 tests de régression utilisant le modèle réel |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Compatibilité des assistants/chargeurs de séries temporelles | MERGED | Cinq assistants, trois tests ciblés, trois solutions complètes |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Alignement Vue/environnement d'exécution/compilation du quiz | MERGED | Installation propre, audit, tests/lint/compilation et balayage DOM complet |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Portées des flux de travail et sortie de provenance | MERGED | Pipeline de hachage Bash réel et invariants YAML/références |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Exactitude du quiz d'introduction en anglais | MERGED | Quatre chaînes seulement ; intégrité du quiz/lint/compilation |

Vérifications des principaux résultats :

- Quatre fichiers de démarrage de taille nulle sont devenus des notebooks vides valides au format 4. Les quatre ont passé les vérifications rapides nbformat et nbconvert ; aucune solution complétée ni aucun jeu de données externe n'a été copié dans les exercices.
- Les 52 endpoints de quiz du README anglais évalués ont tous renvoyé HTTP 200 **et le H1 de quiz attendu**, et pas seulement un repli SPA. Le suivi des sources R a corrigé 22 substitutions dans 14 fichiers et vérifié les 11 titres d'endpoint distincts ; il ne prétend pas que le code R a été exécuté.
- Les deux solutions de clustering ont été exécutées après les réparations de corrélation numérique, de seaborn moderne et de type de cellule. Dix valeurs d'inertie non croissantes et l'affectation complète à trois clusters ont été vérifiées.
- Les cinq chargeurs/assistants de séries temporelles ont conservé les valeurs horaires exactes et les invariants des tenseurs, notamment pour plusieurs horizons. Les trois solutions complètes ont réussi ; les limites existantes concernant les noms de caractéristiques, la covariance et les filtres d'avertissements sont consignées dans #1101.
- Le balayage DOM final de production du quiz a couvert les 52 quiz anglais, 156 clics sur les bonnes réponses, 52 vérifications du retour pour les mauvaises réponses, un quiz dans chacune des sept langues, les réinitialisations de routes, l'initialisation directe de la langue française, le repli de langue sur les clés héritées et le rendu des routes inconnues. Le déploiement dans un sous-répertoire a également affiché le contenu français avec la base de route/d'actifs correcte.
- La correction ultérieure de l'exactitude du quiz, portant sur quatre chaînes, a passé les tests d'intégrité, le lint et la compilation. Il ne faut pas laisser entendre que le balayage navigateur des 52 quiz a été effectué après ces modifications ultérieures de formulation.

## 7. Décisions et suivi par les responsables humains

Cet examen n'a pas fermé tacitement des issues, supprimé les branches d'autres contributeurs, modifié la paternité/la licence ni modifié manuellement des traductions générées. Les éléments restants correspondent à de véritables limites de validation/de responsabilité, et ne signifient pas qu'un prérequis manquant constitue nécessairement un défaut de code.

La prochaine qualification devrait utiliser une révision combinée après l'intégration des correctifs examinés. Ne calculez pas un nouveau total entièrement vert en additionnant des exécutions provenant de branches, d'environnements, de jeux de données et de politiques d'exécution différents.

| Décision / travail | Résultat requis |
|---|---|
| Modélisation de classification | Examiner #1069/#1070 ensemble, régénérer le CSV source déséquilibré, relancer Python et R, et évaluer les métriques sur les données réservées aux tests |
| Sémantique d'ARIMA | Examiner #1072 après #1101 ; tester les horizons 1/3 et les graphiques ; ne fermer l'alternative erronée à cible supplémentaire qu'après accord |
| Migration de l'apprentissage par renforcement | Consolider #1087/#1082, inspecter le rendu sur ordinateur, documenter les performances d'apprentissage non déterministes ; envisager #1088 séparément |
| Exercice de traduction | Choisir un service/une dépendance facultatif pris en charge après examen privé des dépendances et gestion des limites de débit ; consolider #1071/#1062 |
| Chaîne d'outils R | Fournir R 4.x, les paquets CRAN et un noyau Jupyter R ; exécuter neuf notebooks R et générer le rendu des neuf sources Rmd |
| HTML R généré | Régénérer et relancer l'analyse ; conserver en privé les preuves d'applicabilité des scanners |
| Jeux de données hôteliers | Obtenir les données conformément à leurs conditions, générer les fichiers filtrés prérequis, puis exécuter toutes les étapes d'analyse des avis d'hôtel |
| Liens internes/vers des ressources manquants | Examiner #1048, appliquer la correction intégrée de #1057 et sélectionner les ressources externes restantes répertoriées dans l'annexe |
| Structure des évaluations | Décider si le débogage est évalué ; concilier les 25 leçons numérotées + les post-scriptums avec la présentation des 26 évaluations ; synchroniser délibérément la source localisée du quiz |
| Outils de publication/PDF | Remplacer les sujets fictifs SLSA par de véritables artefacts ou supprimer le modèle inutilisé ; reproduire la compilation/l'audit PDF racine avant de déclarer la prise en charge |
| Politique de fusion | Maintenir l'interdiction actuelle ou activer explicitement la fusion automatique via la politique habituelle du dépôt ; ne jamais la contourner |
| Exhaustivité du contenu | Terminer l'examen indépendant des graphiques/du texte/des auteurs/de la disponibilité de Python et R ; les analyses des marqueurs structurels et l'exécution ne certifient pas chaque explication |

### CI suggérée, non implémentée ni fusionnée

Proposer une PR distincte/un flux de qualification hebdomadaire sur `pull_request` et une planification hebdomadaire, avec des permissions par défaut en lecture seule, des actions épinglées par SHA, une concurrence/des délais d'attente limités et le téléversement des preuves d'échec. Il devrait exécuter l'installation propre/les tests/le lint/la compilation du quiz et les vérifications des ressources générées, les vérifications des liens, les solutions Python complètes via nbconvert, ainsi que les notebooks R/Rmd dans un travail configuré avec R 4.x.

Classer séparément les espaces réservés des notebooks de démarrage et les solutions complètes. Indiquer explicitement les exigences concernant les jeux de données externes et utiliser des jeux de test en cache autorisés ou des travaux dédiés disposant des données ; ne jamais fabriquer un résultat vert en ignorant des cellules de code en échec, en désactivant globalement les avertissements ou en utilisant tacitement un jeu de données différent. Ne pas exposer les identifiants et les jeux de données à accès restreint lors de l'exécution de PR issues de forks. Ce flux de travail global est une proposition uniquement ; #1103 modifie deux flux de travail existants, pas cette nouvelle barrière proposée.

## Annexe sur les preuves et les dépendances

Les preuves lisibles par machine sont conservées dans des artefacts de session privés : inventaire de référence, résultats/temps d'exécution/journaux des 51 notebooks, résultats des liens extraits, résultats finaux du navigateur, exécutions des PR candidates, vérifications des hachages des flux de travail, versions des dépendances/résultats des mises à jour et identifiants des évaluations publiées. Le JSON brut des alertes de sécurité, les notes privées sur les avis et les données de corpus téléchargées ne sont **pas** inclus dans ce rapport.

Les sections générées ci-dessous présentent uniquement des preuves non sensibles d'exécution/de dépendances/de liens. Une vérification bloquée ou en échec est conservée intentionnellement, plutôt que remplacée par un résumé donnant artificiellement l'impression d'une réussite.

<!-- GENERATED_EVIDENCE -->

### A. Inventaire des dépendances et décisions de version

Les imports Python ci-dessous sont associés à des distributions, le cas échéant. Les modules de la bibliothèque standard et ceux du dépôt sont séparés ; un inventaire lexical des imports ne peut pas détecter toutes les dépendances éventuellement chargées dynamiquement. Les versions installées décrivent l'environnement isolé de l'examen, pas un fichier de verrouillage universel versionné.

L'[inventaire des dépendances](../../REVIEW_DEPENDENCIES.json) lisible par machine inclut les correspondances entre les imports/paquets R et chaque fichier source, toutes les entrées des deux fichiers de verrouillage npm (sans identifiants/URL de registre), les manifestes directs, les exigences et l'environnement de validation isolé. Les valeurs SHA-256 des fichiers de verrouillage lient cet inventaire aux fichiers inspectés.

| Import racine | Distribution / version installée | Fichiers sources |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | bibliothèque standard Python | 1 |
| `collections` | bibliothèque standard Python | 5 |
| `common` | module local au dépôt | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | bibliothèque standard Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | bibliothèque standard Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | bibliothèque standard Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | bibliothèque standard Python | 2 |
| `random` | bibliothèque standard Python | 8 |
| `rlboard` | module local au dépôt | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | bibliothèque standard Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | bibliothèque standard Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | bibliothèque standard Python | 4 |
| `zipfile` | bibliothèque standard Python | 4 |

Le seul fichier de dépendances Python suivi trouvé dans le périmètre est `3-Web-App/1-Web-App/solution/web-app/requirements.txt` : `scikit-learn`, `pandas`, `numpy`, `flask`, tous sans version épinglée. Les autres leçons s’appuient sur des instructions/imports plutôt que sur un fichier de verrouillage partagé complet.

**Inventaire des packages directs R :** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Les versions et l’état d’obsolescence n’ont pas été vérifiés, R n’étant pas disponible ; les packages transitifs installés par ces méta-packages ne sont pas épinglés individuellement ici.

| Manifeste npm | Dépendance directe | Plage déclarée |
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

Les fichiers de verrouillage racine et du quiz ont tous deux été recensés. Le manifeste PDF racine déclare docsify-to-pdf 0.0.5 ; le registre indiquait également 0.0.5 comme dernière version, ce qui ne permet pas d’établir que son graphe de dépendances transitives ou l’exécution PDF est sûr. L’échec de l’audit reste non résolu.

| Dépendance du quiz signalée par npm outdated | Actuelle | Souhaitée | Dernière version du registre |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC et Vue I18n 12 alpha n’ont pas été adoptés. Router 5 et ESLint 10 sont d’autres candidats à une mise à niveau majeure, et n’ont pas été mis à niveau discrètement ni présentés comme testés par la validation de Router 4 / ESLint 9. Toutes les plages déclarées existantes étaient satisfaites. Le seul package Python installé signalé comme obsolète était mpmath 1.3.0, comparé à 1.4.1 ; SymPy installé nécessite `mpmath>=1.1.0,<1.4`, aussi une mise à niveau aveugle enfreindrait cette contrainte.

**Interfaces obsolètes/supprimées reproduites :** sklearn `multi_class` ; pandas horaire `H` et `as_matrix` ; NumPy `np.float` ; `corr` à types mixtes ; seaborn `FacetGrid(size=...)` et `lineplot` positionnel ; TextBlob `translate` ; anciens contrats reset/step/render de Gym. Aucun appel à `mean_squared_error(squared=...)` n’existait dans les sources de séries temporelles en anglais inspectées, donc aucun remplacement spéculatif n’a été effectué.

**Dépendances navigateur/CDN :** Docsify 4.13.1 a été observé à l’exécution. Le HTML de cuisine fait référence à ONNX Runtime Web 1.9.0. L’application navigateur réelle a chargé ce runtime/modèle, rejeté une sélection vide et renvoyé japanese pour la sauce soja, comme l’inférence ONNX native. Ces tests sommaires ne prouvent ni la prise en charge de toutes les combinaisons, ni l’exactitude, ni l’intégrité du CDN, ni la prise en charge des futures versions de navigateur.

### B. Registre d’exécution des notebooks d’origine

Il s’agit des résultats de référence d’origine, et non de totaux actualisés après des correctifs indépendants. Les durées sont des mesures par processus de notebook, et non un temps total cumulatif.

| Notebook | Résultat de référence | Secondes |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | échec | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | bloqué-R-indisponible | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | réussi | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | réussi | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | bloqué-R-indisponible | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | réussi | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | réussi | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | bloqué-R-indisponible | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | réussi | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | réussi | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | bloqué-R-indisponible | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | réussi | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | échec | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | réussi | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | réussi | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | bloqué-R-indisponible | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | réussi | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | réussi | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | bloqué-R-indisponible | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | échec | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | réussi | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | bloqué-R-indisponible | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | réussi | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | réussi | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | réussi | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | réussi | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | bloqué-R-indisponible | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | échec | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | réussi | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | bloqué-R-indisponible | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | échec | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | échec | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | échec | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | échec | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | échec | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | échec | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | échec | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | échec | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | échec | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | échec | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | réussi | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | échec | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | réussi | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | échec | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | échec | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | échec | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | échec | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | échec | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | échec | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | échec | 41.7 |
| `PyTorch_Fundamentals.ipynb` | réussi | 18.6 |

Les neuf sources Rmd ont également été recensées, mais pas rendues. Les erreurs brutes, les avertissements et les copies exécutées restent privées. Certains notebooks d’origine suppriment les avertissements en interne, leur capture n’est donc pas exhaustive. Les avis de boucle d’événements Windows/Jupyter et les avertissements non fatals du modèle n’ont pas été requalifiés en résolution réussie de dépréciations.

### C. Cibles externes renvoyant des réponses 404/410 à la référence

Le code d’état HTTP est un instantané, et non une preuve d’abandon permanent. Les URL sont affichées comme du code afin que cette annexe de preuves ne présente pas des destinations connues comme défectueuses en tant que liens d’apprentissage recommandés. Onze cibles de quiz R retirées ont été remplacées dans #1099 ; les autres cibles de référence nécessitent toujours une curation et une nouvelle validation.

| État | Cible d’origine |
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

Quatre références internes manquantes correspondaient aux deux chemins d’images du notebook R de régression (`../images/slope.png`, `../images/calculation.png`) et à `https://` manquant sur l’URL de janitor dans le notebook R et le fichier Rmd. Le ticket #1048 couvre ces chemins et ceux des leçons antérieures associées ; il n’a pas été considéré comme déjà fusionné.

### D. Familles de commandes reproductibles et limites

Les scripts de session conservés consignent les arguments exacts et la préparation de copies jetables. Ce qui suit présente des familles de commandes, et ne signifie pas que chaque invocation facultative a réussi.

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

Les commandes du quiz ci-dessus ont réussi sur le nouveau graphe ; le test de l’asset de production a réussi deux fois. La compilation documentée avec le chemin de base `/ml-test/` et la route du navigateur ont également réussi. L’ancien banc d’essai proxy figé de PR-1089 n’est pas un test générique de Vite et n’a pas été présenté comme ayant réussi pour la nouvelle application.

Les exécutions de classification et de renforcement du modèle candidates ont utilisé des copies jetables. Les commandes d’installation ont été exclues pour éviter de modifier l’environnement de validation partagé ; les cellules combinant installation et import ont conservé leurs imports. Les boucles d’entraînement n’ont pas été raccourcies. L’échec initial de Gym dû à un import ignoré et le dépassement de délai du Q-learning avec un budget court étaient des problèmes de banc d’essai et de budget corrigés ; les résultats des exécutions complètes finales sont consignés séparément, et non effacés.

La solution d’analyse de sentiments a ensuite réussi les six cellules après la préparation du livre du domaine public Project Gutenberg 1342 en local et l’installation de la ressource NLTK `punkt_tab`. Ce jeu de données local n’a pas été validé dans le dépôt et est distinct d’une requête réussie auprès du service de traduction externe, qui a été limitée par le débit.

L’audit npm à la racine a échoué ; les rendus/exécutions du noyau R, la compilation du conteneur, les solutions complètes sur les avis d’hôtels et une exécution unique unifiée de l’ensemble du contenu après correction restent incomplets. Ces lacunes empêchent d’affirmer que tout est entièrement validé ou que tous les problèmes de sécurité sont résolus.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->