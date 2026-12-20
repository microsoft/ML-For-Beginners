# État de santé du dépôt

Date de l’examen : **9 décembre 2026**. Référence initiale : `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Les correctifs ultérieurs et les validations des candidats ont utilisé les branches identifiées individuellement ci-dessous ; il ne s’agit **pas** d’une certification unique et complète après correctifs pour chaque tutoriel.

L’examen a suivi `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, et `TROUBLESHOOTING.md`. L’extraction partielle excluait les éléments générés `translations/` et `translated_images/`. Les correctifs portent uniquement sur les sources anglaises ; les traductions générées du cursus doivent être resynchronisées via Co-op Translator. Les auteurs, remerciements, licences et espaces réservés aux exercices des apprenants existants ont été préservés.

## 1. Résumé

**État général : 5/10, provisoire.** Il s’agit d’un jugement de mainteneur, et non d’un score de qualité statistique. L’exécution, l’exactitude technique, les liens, la validation de sécurité et l’automatisation de la maintenance obtiennent chacun une note de 1/2 : des améliorations substantielles ont été vérifiées, mais aucun de ces domaines n’est entièrement validé. Le score ne doit pas être interprété comme une approbation de mise en production.

Le relevé d’exécution initial indique **51 notebooks : 20 réussis, 22 en échec et 9 bloqués en raison de l’indisponibilité de R**. Sur 42 notebooks Python, 20 se sont exécutés jusqu’au bout initialement ; les exercices vides sont inclus dans ces chiffres bruts. Des réexécutions ciblées ont ensuite vérifié les solutions corrigées, la structure de départ restaurée, les prédictions Flask réelles, l’inférence ONNX, l’application de quiz et la navigation Docsify. Un démarrage vide réussi n’est qu’un test d’exécution du parseur/et non la réalisation de la leçon.

Neuf PR de correctif ciblées ont été ouvertes. GitHub a ensuite indiqué que les neuf avaient été fusionnées ; ces fusions ont eu lieu hors des commandes de fusion de cette session. Les 25 PR ouvertes préexistantes ont toutes fait l’objet d’examens protégés par vérification de tête de branche ; deux examens d’exécution ont été mis à jour après la fin de leurs longues exécutions. Les sept problèmes initiaux restent ouverts, avec leurs décisions et des commentaires rédigés ci-dessous.

### Top 10 des risques et décisions en suspens

1. **Fuite de données dans l’évaluation:** les données de classification sont rééchantillonnées avant la séparation entre entraînement/et test dans la source initiale. #1069 est la correction substantielle ; sa validation Python combinée avec #1070 a réussi, mais elle doit encore être examinée par un mainteneur.
2. **Qualification multilingue incomplète:** neuf notebooks R et neuf sources Rmd n’ont pas été exécutés/ni rendus. La compatibilité des packages R et le HTML généré par R ne peuvent pas être certifiés à partir d’exécutions Python.
3. **API d’apprentissage par renforcement obsolètes:** #la solution Gymnasium de 1087 s’exécute, mais la migration reste une PR fonctionnelle existante à examiner. Une exécution stochastique a atteint une récompense moyenne de 190.17 ; cela ne prouve pas que CartPole-v1 a été résolu.
4. **Arriéré de sécurité non résolu:** la référence initiale comptait 26 alertes Dependabot et 60 alertes d’analyse de code. Des audits locaux propres d’environnements sélectionnés ne clôturent pas ces alertes et n’établissent pas la sécurité de l’ensemble du dépôt.
5. **HTML généré par R:** 57 alertes d’analyse de code concernent le contenu fournisseur du HTML généré par R/. Régénérez-le avec une chaîne d’outils R prise en charge et relancez l’analyse ; ne modifiez pas manuellement les bibliothèques groupées/minifiées.
6. **Prérequis de données externes:** les solutions d’avis sur les hôtels nécessitent le jeu de données Kaggle obtenu séparément et les fichiers dérivés. Aucun prérequis d’authentification, de licence ou de téléchargement du jeu de données n’a été contourné.
7. **Sémantique d’ARIMA:** la compatibilité du tenseur horaire/est corrigée, mais les axes de l’horizon dans le README/dans #1072 restent une décision d’examen distincte. Ne fusionnez pas le tableau de cibles supplémentaires dans #1065.
8. **Liens restant à traiter:** 29 cibles externes uniques renvoyaient initialement une erreur 404/410, et 32 n’ont pas pu être vérifiées. Onze anciens points de terminaison de quiz R ont été remplacés, mais l’analyse complète des liens n’a pas été relancée sur une seule révision finale combinée.
9. **Portes automatisées incomplètes:** les workflows de compilation actuels ne qualifient pas chaque solution Python/et R, prérequis de jeu de données et lien à chaque PR. La fusion automatique du dépôt est désactivée ; elle n’a pas été contournée.
10. **La provenance des versions utilise encore des artefacts modèles:** le lien de sortie SLSA est corrigé, mais le workflow crée toujours des artefacts factices. Un mainteneur doit choisir de vrais éléments de version ou retirer le modèle inutilisé.

### Environnement et couverture

| Domaine | Résultat mesuré |
|---|---|
| Python | Environnement Python 3.11.14 isolé ; exécution des sources dans des copies jetables |
| Pile principale testée | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Autres environnements d’exécution testés | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / conteneur | `Rscript` indisponible ; moteur Linux de Docker indisponible. Aucune affirmation de compilation avec R 4.x ou le devcontainer |
| Intégrité des quiz | 52 identifiants de quiz anglais, 156 questions, exactement une réponse correcte par question |
| Inventaire des liens | 1 409 occurrences de liens extraites ; 570 URL externes uniques : 509 réussies, 29 HTTP 404/410, 32 bloquées/non vérifiées ; quatre cibles internes réellement manquantes |
| Docsify | Version 4.13.1 rendue ; barre latérale racine avec 19 liens ; navigation de la leçon regression-tools rendue avec 15 liens de barre latérale et les identifiants de quiz 9/10 |
| Examen du contenu | Examen technique ciblé des échecs, API, ordre d’évaluation, sémantique des prévisions et quiz ; il ne s’agit pas d’une vérification indépendante exhaustive de chaque affirmation, graphique ou attribution d’auteur |

Les dépendances/de l’inventaire comprennent les assistants Python et les cellules des notebooks, le manifeste des exigences Python, les deux manifestes npm/les fichiers de verrouillage et les déclarations de bibliothèques R. Les chiffres et les API obsolètes ci-dessous sont plus fiables que l’hypothèse selon laquelle chaque dépendance déclarée est épinglée ou testée indépendamment.

## 2. Résultats leçon par leçon

Le tableau distingue une solution exécutée d’un démarrage contenant des exercices. **R bloqué** signifie que ni le notebook R ni le fichier Rmd correspondant n’ont été qualifiés. **N/A** signifie qu’il n’y a pas de notebook correspondant dans cette leçon, et non que son texte a été certifié indépendamment.

La colonne des liens brisés compte les cibles externes uniques renvoyant une erreur 404/410 dans l’instantané initial au sein de l’arborescence de cette leçon. Zéro n’exclut pas les requêtes bloquées, le contenu soft-404, les liens génériques vers l’accueil des quiz ni les cibles internes manquantes. Les 26 paires de quiz du README des leçons anglaises évaluées ont été corrigées et comparées aux titres en ligne dans #1097.

| Leçon | Exécutions (Python/R) | Problèmes d’exactitude / Limites | API obsolètes | Liens brisés, référence initiale | Action |
|---|---|---|---|---:|---|
| 1. Introduction au ML | N/A / N/A | Trois concepts du quiz nécessitaient une formulation plus précise ; aucune affirmation selon laquelle tout le ML simule un cerveau | Aucun élément établi lors de l’examen ciblé du texte | 0 | #1104 modifie quatre chaînes du quiz anglais |
| 2. Histoire du ML | N/A / N/A | Aucun défaut technique ciblé établi ; les affirmations historiques n’ont pas été entièrement vérifiées à nouveau dans les sources | N/A | 0 | Liens des quiz corrigés ; conserver le suivi de l’examen du contenu |
| 3. Équité | N/A / N/A | Les remplacements de ressources sur l’IA responsable ont été résolus de manière indépendante | Anciennes destinations de ressources | 0 | #1046 examiné ; fusion automatique rejetée par la politique du dépôt |
| 4. Techniques de ML | N/A / N/A | Aucun défaut ciblé établi ; il ne s’agit pas d’une certification complète de l’exactitude | N/A | 0 | Liens des quiz corrigés |
| 5. Outils de régression | La solution a réussi ; le test de démarrage restauré a réussi / R bloqué | Le démarrage vide doit rester un exercice, et non devenir une copie de la solution | Aucun élément bloquant pour la solution Python | 1 | #1096 fusionné ; validation R encore nécessaire |
| 6. Données de régression | Démarrage Python/solution réussie / R bloqué | Aucun nouveau défaut d’exécution établi | Aucune API Python bloquante trouvée | 0 | Conserver la distinction entre la sortie de la solution et l’exercice pour débutants |
| 7. Régression linéaire / polynomiale | Python réussi / R bloqué | Le remplacement proposé dans #1057 renvoie à une section sur la transformation logarithmique | Lien de ressource, pas API de modèle | 3 | Suggestion de lien interne vers le polynôme publiée ; #1048 couvre plusieurs liens R/images |
| 8. Régression logistique | Python réussi / R bloqué | Aucun nouveau défaut d’exécution établi | La cible de documentation pandas supprimée doit être remplacée par une cible appropriée | 1 | Préserver la sémantique du modèle ; terminer la qualification R/des liens |
| 9. Application Web sur les OVNI | La solution a réussi ; le test de démarrage a réussi / N/A | Les tests de prédiction réelle/et d’ordre des caractéristiques ont réussi après les correctifs de validation/et de configuration ; aucune affirmation sur l’exactitude | Des avertissements subsistent dans le notebook d’entraînement inchangé | 0 | #1096 et #1100 fusionnés |
| 10. Introduction à la classification | La solution a réussi ; également réexécutée avec les correctifs candidats / R bloqué | SMOTE doit être appliqué après la séparation des données d’origine ; l’ancien CSV équilibré doit être régénéré | Correction de l’ordre d’évaluation, pas seulement de la syntaxe | 2 | #1069 examiné ; quatre exécutions combinées de solutions Python ont réussi |
| 11. Premiers classifieurs | La référence initiale a échoué ; la solution candidate a réussi / R bloqué | Préserver l’intention explicite d’OvR tout en supprimant l’argument obsolète | Supprimé `multi_class` | 3 | #1070 + #L’exécution combinée de 1069 a réussi ; pas de CI indépendante sur la tête de PR |
| 12. Autres classifieurs | La solution a réussi ; la réexécution candidate a réussi / R bloqué | Hérite du problème d’ordre d’évaluation/des données de classification | Aucune API distincte bloquante établie | 2 | #1069 ; R et les liens des sources doivent encore être qualifiés |
| 13. Classification appliquée | La solution a réussi ; l’inférence ONNX native et dans le navigateur a réussi / N/A | Même problème de fuite de données ; le test d’inférence n’est pas une validation de l’exactitude | Le runtime CDN du navigateur existant a également chargé le modèle | 0 | #1069 examiné ; le vecteur sauce soja a produit des résultats `japanese` dans les deux environnements d’exécution |
| 14. Visualisation du clustering | La référence initiale a échoué ; la solution complète corrigée a réussi / R bloqué | Limiter la corrélation aux caractéristiques numériques | `corr` types mixtes ; seaborn `FacetGrid(size=...)` | 3 | #1098 fusionné ; invariants numériques/du graphique réussis |
| 15. K-means | La référence initiale a échoué ; la solution complète corrigée a réussi / R bloqué | Le notebook de test classe incorrectement une cible continue ; il n’a volontairement pas été remanié | seaborn positionnel `lineplot`; cellule de prose marquée comme Python | 2 | #1098 fusionné ; vérifications du coude/et des clusters réussies ; décision de modélisation requise pour le notebook de test |
| 16. Introduction au NLP | N/A / N/A | Les ressources NLTK doivent être installées en plus des packages Python | Corpus/prérequis de ressources | 0 | Ne pas confondre l’installation des packages avec celle du corpus |
| 17. Tâches NLP | N/A / N/A | Aucune affirmation ciblée sur l’exécution des exemples en prose | Ancienne ressource de corpus externe/cible de ressource | 1 | Sélectionner un remplacement pour la ressource |
| 18. Traduction / des sentiments | La référence initiale ne contenait pas de texte local ; les six cellules de solution ont ensuite toutes réussi avec les prérequis / N/A | Livre du domaine public + `punkt_tab` requis ; le service de traduction de remplacement a renvoyé une limitation de débit | Supprimé `TextBlob.translate()` dans la prose | 0 | #1071/#1062 examiné ; approbation de la dépendance non résolue en privé |
| 19. Avis sur les hôtels 1 | Le test de démarrage a réussi ; solution bloquée par un prérequis / N/A | Jeu de données Kaggle requis ; solution complète non qualifiée | Aucune conclusion sur l’API au-delà du blocage lié aux données | 0 | #1096 fusionné ; obtenir un jeu de données autorisé et réexécuter |
| 20. Avis sur les hôtels 2 | Le test de démarrage a réussi ; trois solutions bloquées par un prérequis / N/A | Les données d’hôtel filtrées de la source/sont requises ; exactitude de la sortie non vérifiée | Aucune conclusion sur l’API au-delà du blocage lié aux données | 0 | #1096 fusionné ; exécuter toutes les étapes après la préparation autorisée des données |
| 21. Introduction aux séries temporelles | La référence initiale a échoué ; la solution complète corrigée a réussi / N/A | La préservation exacte des 26 304 lignes d’entrée a été vérifiée | Fréquence horaire en majuscules | 0 | #1101 fusionné ; toutes les copies d’assistants couvertes |
| 22. ARIMA | La référence initiale a échoué ; la solution complète compatible a réussi en 581,67 s / N/A | Horizon/de prévision/le problème des axes reste distinct ; le MAPE rapporté dépend de l’exécution | `H` fréquence, supprimée `as_matrix` | 0 | #1101 fusionné ; #1072 examiné, #1065 changements demandés |
| 23. SVR | La référence initiale a échoué ; la solution a réussi en 45,81 s / N/A | Le notebook fonctionnel s’arrête volontairement à `x_train, y_train = None`; il ne s’agit pas d’un défaut de solution achevée | Supprimé `as_matrix`, valeurs horaires par défaut | 0 | #1101 fusionné ; l’avertissement sur les noms de caractéristiques subsiste |
| 24. Q-learning | La référence initiale a échoué ; les deux solutions candidates ont réussi / N/A | Principal : 78,5 s, devoir : 156,9 s ; les durées et sorties stochastiques ne sont pas des garanties déterministes | Supprimé `np.float`; indentation du README | 0 | #1088 examiné avec les preuves de l’exécution complète finale |
| 25. Gym | La référence initiale a échoué ; la solution candidate complète a réussi en 1 207,9 s / N/A | 100 000 épisodes d’entraînement ; récompense moyenne d’évaluation de 190,17/100 épisodes, sans prétendre que la tâche a été résolue | Gym vers Gymnasium ; API reset/step/et render | 1 | #1087 examiné ; consolider #1082 ; interface utilisateur de bureau non vérifiée |
| 26. Applications concrètes | N/A / N/A | Aucun défaut technique ciblé établi | Ressources de déploiement obsolètes/et de segmentation | 2 | Liens des quiz corrigés ; sélection des ressources toujours à faire |
| Post-scriptum de débogage supplémentaire | N/A / N/A | Aucune paire de quiz anglais définie ; ne pas inventer ni réutiliser des identifiants d’évaluation sans rapport | N/A | 0 | Le responsable du cursus doit décider s’il s’agit d’une leçon évaluée ou d’un post-scriptum non évalué |
| Complément : notions fondamentales de PyTorch | Notebook complet exécuté en 18,6 s / N/A | L’exécution ne constitue pas une certification complète du contenu/pédagogique | Aucune API bloquante dans PyTorch testé | Voir l’inventaire racine | À distinguer des 26 évaluations classiques de ML |

Les fichiers README de post-scriptum des 27 leçons/comportaient des marqueurs de devoir, de/défi/de revue ou de vérification des connaissances. Cette vérification structurelle ne prouve pas la qualité ni l’exhaustivité de chaque exercice. La navigation à la racine répertorie 25 leçons numérotées et deux post-scriptum, tandis que le dépôt décrit 26 leçons évaluées ; clarifier cette présentation sans modifier les crédits des auteurs ni inventer d’évaluations.

### Vérifications des applications

La réparation Flask comprend dix tests ciblés qui utilisent un modèle entraîné à partir du véritable notebook de solution dans une arborescence de données temporaire. Ils couvrent les caractéristiques valides/réordonnées/décimales, la cardinalité exacte, les entrées manquantes/supplémentaires/dupliquées/non numériques/non finies/hors plage, les limites inclusives, l’emplacement du modèle depuis un répertoire de travail différent, les indications en cas de modèle manquant et le démarrage direct sans mode débogage. Le fichier pickle suivi précédemment n’a pas été remplacé ni présenté comme un modèle portable.

Le modèle ONNX de classification appliquée s’est chargé avec ONNX Runtime 1.32.0 et a renvoyé `thai` pour un test rapide avec un vecteur nul float32 de forme `(1, 380)`. La véritable application navigateur a également chargé son runtime CDN/modèle : sélectionner la sauce soja a produit `japanese`, conformément à l’inférence native avec la caractéristique 327 activée. Une sélection vide a produit le message de validation attendu, sans erreur d’inférence enregistrée. Il s’agit de vérifications rapides du chargement, des entrées/et des sorties/et de l’interface, et non d’une validation de la précision ou de toutes les combinaisons d’entrées.

## 3. Triage des problèmes

Les sept problèmes ouverts ont été récupérés avec `gh issue list --state open --limit 500` ainsi que leurs champs structurés. Les sept sont valides par rapport à la référence initiale pertinente ; aucun n’a été silencieusement fermé comme obsolète ni déclaré corrigé simplement parce qu’une PR candidate existe.

Les commentaires suivants sont des brouillons, et non des commentaires publiés sur les problèmes. Les étiquettes sont des recommandations, pas l’affirmation qu’elles ont été appliquées. Aucune information sur des vulnérabilités ne doit figurer dans ces commentaires publics.

| # | Titre | Catégorie | Reproduction / état | Action recommandée |
|---|---|---|---|---|
| #1084 | Le lien vers les données du devoir est mort (Poetic license / Emily Dickinson) | Lien brisé / prérequis de données | Valide ; le point de terminaison de remplacement PoetryDB a renvoyé 446 poèmes et le test rapide de sentiment local a réussi | Lien #1085 ; examen par le responsable, puis fermeture après fusion/confirmée |
| #1081 | 8-Renforcement/2-Gym obsolète | Bog / dépendance | Échec valide de l’ancienne API ; #la candidate 1087 s’exécute entièrement | Consolider avec #1087/#1082 ; ne pas fusionner automatiquement la migration |
| #1063 | 7-TimeSeries/2-Bugs ARIMA | Contenu / exactitude des prévisions | Horizon valide/problème de graphique, indépendant de la compatibilité pandas réparée | Examiner #1072 ; préférer à #1065 ; laisser ouvert jusqu’à vérification de la correction sémantique |
| #1061 | fonction translate introuvable sur TextBlob | Bog / API supprimée | Valide avec la version actuelle de TextBlob ; la requête de remplacement proposée a été limitée | Consolider avec #1071/#1062 ; la décision concernant la dépendance reste privée |
| #1059 | multi_class utilisé dans le tutoriel, obsolète avec sklearn 1.5 | Bog / API supprimée | La solution actuelle échoue ; la candidate explicite OvR réussit | Examiner #1070 avec #1069 ; préférer à #1060 |
| #1056 | Lien vers l’exemple de régression polynomiale obsolète | Lien brisé | Valide ; la nouvelle page proposée résout le problème, mais sa sous-section est incorrecte | Appliquer la suggestion en ligne sur #1057 ; petite tâche de documentation appropriée, avec une PR déjà active |
| #1055 | SMOTE avant train_test_split fausse l’évaluation | Contenu / exactitude de l’évaluation | Valide ; les échantillons synthétiques ne doivent pas entrer dans la distribution de test | Examiner #1069, régénérer les données et examiner les métriques ; ce n’est pas une modification de modélisation adaptée à une première contribution |

**Brouillon pour #1084:** « Merci d’avoir signalé ce problème. Le lien vers le corpus du devoir doit être remplacé. J’ai vérifié le point de terminaison PoetryDB proposé dans #1085 : le JSON expose les titres et les vers des poèmes, et l’exemple d’analyse de sentiment TextBlob utilisant le fichier/enregistré fonctionne. Merci d’examiner ce remplacement ciblé ; ce problème doit rester ouvert jusqu’à ce que la mise à jour du devoir soit fusionnée et confirmée. »

**Brouillon pour #1081:** « Confirmé avec les dépendances actuelles. La solution complète #1087 fonctionne maintenant avec Gymnasium, y compris ses 100 000 épisodes d’entraînement et la sortie GIF dans un environnement sans interface graphique. Cela valide l’exécution, pas la réussite de la tâche ni le rendu sur ordinateur. Merci de consolider les modifications qui se chevauchent dans #1082 et de ne fermer ce problème qu’après examen et fusion de la migration. »

**Brouillon pour #1063:** « Confirmé. Les réparations de compatibilité dans #1101 ne règlent pas à elles seules la définition de la cible de prévision ni la sémantique des graphiques du README. #1072 répond à ces préoccupations ; #1065 ajoute plutôt une cible supplémentaire pour un horizon de trois étapes. Merci de vérifier les horizons 1 et 3 et de veiller à la cohérence du README et de la solution avant de fermer ce problème. »

**Brouillon pour #1061:** « Confirmé : la version actuelle de TextBlob n’expose plus translate(). #1071 propose une dépendance de traduction distincte, tandis que #1062 rend l’ancien appel inexécutable. La requête vers le service de remplacement en direct a été limitée pendant l’examen ; elle n’est donc pas considérée comme entièrement qualifiée. Merci de choisir une approche prise en charge pour ce service facultatif avant de fermer ce problème. »

**Brouillon pour #1059:** « Confirmé dans l’environnement scikit-learn actuel. Avec #1070 et la correction distincte de l’ordre d’évaluation dans #1069 appliqués ensemble, les quatre solutions Python s’exécutent. Il s’agit d’un résultat fondé sur un correctif combiné, et non sur la CI indépendante des têtes de PR. Merci d’examiner la modification explicite OneVsRestClassifier plutôt que de conserver l’appel principal obsolète. »

**Brouillon pour #1056:** « Confirmé. La page de remplacement proposée dans #1057 existe, mais son extrait pointe vers la transformation logarithmique plutôt que vers les exemples polynomiaux. Une suggestion en ligne pointe désormais vers la section active des exemples de régression polynomiale. Merci d’appliquer cette correction ciblée et de laisser les traductions générées se resynchroniser à partir de l’anglais. »

**Brouillon pour #1055:** « Confirmé. Effectuer la séparation après le rééchantillonnage compromet la distribution d’évaluation. #1069 déplace le rééchantillonnage vers les données d’entraînement ; les quatre notebooks de solution Python s’exécutent avec cette modification et #1070. Merci de régénérer le CSV nettoyé d’origine, non équilibré, plutôt que de réutiliser un artefact précédemment équilibré, et d’examiner les métriques sur les données retenues avant de fermer ce problème. »

## 4. Examen des demandes de tirage

L’inventaire d’origine utilisait `gh pr list --state open --limit 200`. Les 25 PR existantes ont été examinées selon leur portée, la révision de la branche source, les vérifications, l’accord de contribution (CLA), les conflits, l’état de fusion, les traductions générées et l’ancienneté. Les examens n’ont été publiés qu’après confirmation que la PR était toujours ouverte à la révision inspectée ; l’ancre incorrecte sur les polynômes a reçu une véritable suggestion en ligne sur GitHub./La colonne CI ci-dessous contient les vérifications signalées par GitHub dans l’instantané recueilli. La réussite d’une vérification CLA ou CodeQL ne signifie pas qu’un notebook a été exécuté. Les métadonnées de fusion d’origine indiquaient que la fusion était possible, mais bloquée en attente d’un examen ; les réponses ultérieures aux listes renvoyaient parfois

ce qui ne prouve pas qu’un conflit ou une exigence d’examen ait disparu./L’ancienneté et l’inactivité correspondent aux différences en jours calendaires UTC jusqu’au 9 décembre 2026, calculées à partir des dates de création `UNKNOWN`et de mise à jour relevées avant la publication de ces examens. Il ne s’agit pas de mesures en heures écoulées ni d’une raison de fermer automatiquement une correction par ailleurs valide.

Âge et inactivité : différences en jours calendaires UTC jusqu’au 9 décembre 2026, calculées à partir des heures de création et de mise à jour relevées avant la publication de ces examens. Il ne s’agit pas de mesures en heures écoulées ni d’une raison de fermer automatiquement une correction par ailleurs valide./avant la publication de ces examens. Il ne s’agit pas de mesures en heures écoulées ni d’une raison de fermer automatiquement une correction par ailleurs valide.

<!-- PR_TABLE -->

| # | Titre | Âge / jours d’inactivité | Instantané CI | Risque | Décision / examen réel |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Corriger np.float supprimé et l’erreur d’indentation dans 1-QLearning | 8 / 8 | licence/cla: SUCCESS | Modification fonctionnelle de la leçon | La candidate complète a réussi ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrer la leçon 2-Gym de l’ancien Gym vers Gymnasium | 8 / 8 | licence/cla: SUCCESS | Migration fonctionnelle ; apprentissage non déterministe | La candidate complète a réussi ; consolider avec #1082 ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Corriger le chargement des données horaires avec pandas 3 | 8 / 8 | licence/cla: SUCCESS | Couverture de compatibilité partielle | Recommander la fermeture ; supplantée par la PR fusionnée #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Rétablir un corpus de poèmes téléchargeable pour le devoir d’analyse de sentiment NLP | 13 / 13 | licence/cla: SUCCESS | Petite modification de documentation sur les ressources de données | Point de terminaison/analyse de sentiment locale vérifiée ; décision du responsable ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Mise à jour du code du README sur le clustering | 19 / 19 | licence/cla: SUCCESS | Portée du flux de travail mixte ; notebook invalide | Modifications demandées ; scinder et/supprimer les modifications remplacées ; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrer les exemples Gym vers Gymnasium | 31 / 18 | licence/cla: QUEUED | Migration fonctionnelle qui chevauche une autre | Consolider avec #1087 ; tête distincte non exécutée ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | chore(i18n): synchroniser les traductions avec les dernières modifications de la source | 33 / 32 | Analyser (actions): SUCCESS ; Analyser (javascript-typescript): SUCCESS ; Analyser (python): SUCCESS ; licence/cla: QUEUED ; CodeQL: SUCCESS | Traductions générées ; hors du périmètre des modifications | Examen par le responsable des traductions ; pas de fusion automatique ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Corriger les cibles de prévision ARIMA et les axes des graphiques | 33 / 0 | Analyser (actions): SUCCESS ; Analyser (javascript-typescript): SUCCESS ; Analyser (python): SUCCESS ; CodeQL: SUCCESS ; licence/cla: SUCCESS | Exactitude des prévisions | Validation de l’horizon suggéré/et des graphiques ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Remplacer l’API de traduction TextBlob supprimée | 33 / 0 | Analyser (actions): SUCCESS ; Analyser (javascript-typescript): SUCCESS ; Analyser (python): SUCCESS ; CodeQL: SUCCESS ; licence/cla: SUCCESS | Nouveau service/dépendance ; limitation de débit à l’exécution | Modifications suggérées ; décision privée sur la dépendance en attente ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Remplacer le paramètre LogisticRegression obsolète multi_class parameter | 33 / 0 | Analyser (actions): SUCCESS ; Analyser (javascript-typescript): SUCCESS ; Analyser (python): SUCCESS ; CodeQL: SUCCESS ; licence/cla: SUCCESS | API supprimée ; préserver la sémantique OvR | Exécutions Python combinées réussies ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Appliquer SMOTE uniquement après avoir séparé les données d’entraînement et de test | 33 / 0 | Analyser (actions): SUCCESS ; Analyser (javascript-typescript): SUCCESS ; Analyser (python): SUCCESS ; CodeQL: SUCCESS ; licence/cla: SUCCESS | Fuite de données dans l’évaluation / métriques | Exécutions Python combinées réussies ; examen humain/R [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Corriger le tableau de sortie et les graphiques de la leçon ARIMA | 33 / 33 | licence/cla: SUCCESS | Quatrième cible incorrecte | Modifications demandées ; préférer #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Corriger l’exemple TextBlob translate dans 3-Translation-Sentiment | 35 / 33 | licence/cla: SUCCESS | L’exercice reste inexécutable | Consolider l’approche prise en charge avec #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Correctif : multi_class problème de paramètre obsolète | 38 / 32 | licence/cla: SUCCESS | L’appel principal obsolète est conservé | Modifications demandées ; préférer #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Corriger le lien brisé vers les exemples de régression polynomiale (#1056) | 41 / 33 | licence/cla: SUCCESS | Destination de sous-section incorrecte | Modifications demandées ; remplacement en ligne publié ; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licence/cla: QUEUED | Projet racine sans lien d’intégration et sans rapport | Recommander la fermeture ou une proposition distincte à portée définie ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Corriger le notebook vide en rétablissant une structure JSON valide (#1010) | 62 / 33 | licence/cla: QUEUED | La solution complète remplace l’exercice destiné à l’apprenant | Recommander la fermeture ; supplantée par #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Corriger les chemins d’images et les liens brisés dans les notebooks de solution R | 63 / 33 | licence/cla: SUCCESS | Liens de documentation dans les sources R | Rebase suggéré ; rendu R indisponible ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Faire pointer le lien STAT 501 Polynomial Regression Examples vers la page actuelle | 72 / 33 | licence/cla: SUCCESS | Traductions générées ; sous-section incorrecte | Modifications demandées ; consolider la correction anglaise ; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Remplacer le lien Microsoft Responsible AI retiré | 72 / 26 | licence/cla: SUCCESS | Modification triviale d’un lien de ressource | Fusion automatique conditionnelle rejetée ; décision du responsable ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | corriger l’utilisation obsolète de pandas as_matrix usage | 88 / 33 | licence/cla: SUCCESS | Partielle/modification d’assistant en double | Recommander la fermeture ; supplantée par #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Ajouter au README une prise en main de GitHub Codespaces et une feuille de route des parcours pédagogiques | 88 / 33 | licence/cla : RÉUSSIE | Ajout substantiel de la configuration/à la feuille de route | Découpage suggéré/clarification des exigences ; examen par le responsable ; [COMMENTAIRE](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | corriger(la documentation): mettre à jour la mise en forme du texte dans le notebook 2-Regression tools | 90 / 33 | licence/cla : EN ATTENTE | L’exemple fonctionnel remplace le contenu de départ | Recommander la fermeture ; remplacée par #1096; [COMMENTAIRE](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Remplacer as_matrix() par to_numpy() pour les tableaux | 121 / 33 | licence/cla : RÉUSSIE | Modification en double de la fonction d’aide centrale | Recommander la fermeture ; remplacée par #1101; [COMMENTAIRE](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Remplacer as_matrix() par to_numpy() pour assurer la compatibilité | 121 / 33 | licence/cla : RÉUSSIE | Une seule fonction d’aide locale | Recommander la fermeture ; remplacée par #1101; [COMMENTAIRE](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Actions de fusion

La seule tentative de fusion était protégée par `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, après vérification de sa portée limitée et des destinations de remplacement. GitHub l’a rejetée, car la fusion automatique n’est pas activée pour ce dépôt. Aucune fusion immédiate, autre API de fusion, poussée forcée ou procédure de contournement des protections n’a suivi.

Aucune migration de version majeure, modification de flux de travail, PR de traduction générée ou modification substantielle de modélisation n’a été fusionnée automatiquement par cette session. GitHub a ensuite signalé la fusion de nouvelles PR de correction ; leur état actuel est indiqué ci-dessous, sans attribuer ces actions de fusion externes à cet examen.

## 5. Constatations et limites en matière de sécurité

Les enregistrements sensibles des outils d’analyse et les recherches sur l’applicabilité ont été conservés dans des artefacts de session privés. Aucun détail de vulnérabilité n’a été publié dans des tickets publics. Le brouillon privé de triage axé sur MSRC **n’est pas** un avis soumis et ne prétend pas que les résultats des outils d’analyse ont été validés comme des vulnérabilités exploitables.

La situation de référence comptait **26 alertes Dependabot ouvertes** (3 critiques, 8 élevées, 13 moyennes, 2 faibles), **60 alertes d’analyse de code ouvertes** (43 élevées, 17 moyennes), et aucun enregistrement d’alerte d’analyse des secrets dans la réponse API capturée. Les nombres issus de différents outils d’analyse se chevauchent et ne doivent pas être additionnés pour obtenir un nombre de vulnérabilités exploitables distinctes. Une réponse vide de l’analyse des secrets ne prouve pas qu’aucun secret ne figure dans l’historique.

| Gravité | Domaine | Constat / état des preuves | Correction ou prochaine étape | PR |
|---|---|---|---|---|
| CRITIQUE / ÉLEVÉE / MOYENNE / FAIBLE, attribuée par l’outil d’analyse | Alertes de dépendances | 26 alertes de référence ; l’exposition à l’échelle du dépôt et la résolution ne sont pas établies | Relancer l’analyse des graphes fusionnés ; trier en privé les alertes restantes propres aux manifestes | #1102 remplace le graphe du quiz, pas toutes les dépendances du dépôt |
| ÉLEVÉE / MOYENNE, attribuée par l’outil d’analyse | Analyse de code | 60 alertes de référence ; 57 concernent du contenu HTML R généré/contenu fournisseur | Régénérer avec une chaîne d’outils R prise en charge et relancer l’analyse ; évaluer en privé les enregistrements propriétaires restants | Aucun rejet général ni correctif manuel d’une bibliothèque minifiée |
| Constat d’audit de dépendances, pas une affirmation d’exploit | Graphe npm du quiz | Audit initial : 41 constatations ; nouveau graphe verrouillé : aucune signalée | Installation propre, compilation, lint, tests ciblés et vérification complète dans le navigateur réussis | #1102 |
| Renforcement FAIBLE | Portées des jetons du flux de travail existant | Verrouiller/La compilation SLSA ne définissait pas explicitement les portées minimales | Job de verrouillage des tickets limité à l’écriture des tickets ; permissions par défaut de la compilation passées en lecture seule ; portées de provenance existantes conservées | #1103 |
| Exactitude FAIBLE / intégrité | Sortie du flux de travail de provenance | L’étape de hachage émettait une clé différente de celle utilisée par le consommateur de la sortie du job | Relier la clé `digests` émise et vérifier les hachages réels des fichiers | #1103 ; les sujets réels des versions nécessitent toujours une décision |
| Renforcement ; aucun exploit distant établi | Tutoriel Flask local | Le comportement de saisie/de configuration/et de débogage était fragile ; seul le chargement de modèles locaux de confiance a été observé | Caractéristiques finies nommées/et vérifiées par plage, erreurs explicites, chemin déterministe du modèle et démarrage sans mode débogage | #1100 |
| Applicabilité non confirmée | Dépendance facultative de validation uniquement | Une plage ouverte dans un avis historique a entraîné un signalement supplémentaire ; la malveillance des versions ultérieures n’a pas été établie | Ajout supprimé sans masquer l’avis ; l’audit de l’environnement restauré ne signale rien ; suivi privé conservé | Aucune nouvelle dépendance issue de cette expérience n’a été ajoutée par cet examen |
| Non vérifié | Outils PDF racine | L’audit npm racine a échoué avec « must provide string spec » lors des tentatives via le registre configuré et en accès direct | Réparer/reproduire l’audit/du graphe d’outils séparément ; ce n’est pas un résultat propre | Suivi par les responsables |

Les cinq flux de travail actuels inspectés utilisaient déjà des références d’actions par SHA de commit. Aucune `pull_request_target` utilisation ni interpolation directe dans des commandes shell d’expressions d’événements non fiables n’a été établie par l’examen limité du code source. Cela ne constitue pas une garantie complète pour les futures modifications des flux de travail ni pour les composants internes d’actions tierces.

Les rapports finaux de l’environnement isolé `pip-audit` ne signalent aucune vulnérabilité connue **après la suppression de la dépendance facultative de validation uniquement**. Cela ne prouve pas que l’exécution antérieure était sûre, n’établit pas la provenance des artefacts, n’audite pas toutes les installations possibles par les apprenants et ne remplace pas le triage des alertes GitHub. Recréer des environnements de validation jetables avant tout nouveau travail sur des dépendances non fiables.

### Format récapitulatif de l’examen de sécurité

L’observation confirmée de renforcement ci-dessous est de faible gravité ; il ne s’agit pas d’une vulnérabilité exploitable nouvellement démontrée. Les enregistrements issus uniquement des outils d’analyse restent distincts de cette observation au niveau du code source.

| # | Gravité | Fichier | Lignes | Vulnérabilité | Confiance |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ FAIBLE | `.github/workflows/lock.yml` | 10-11, portée corrigée | Portée minimale du jeton non définie explicitement ; corrigée | 10/10 pour l’observation de configuration |

Le responsable a sélectionné « Corriger tous les problèmes » pendant l’examen. Les corrections ciblées ci-dessus ont été apportées ; l’applicabilité des alertes restantes, la régénération R et la qualification de l’environnement restent explicitement en suspens, plutôt que d’être présentées comme des vulnérabilités corrigées.

## 6. PR de correction ouvertes

Chaque correction utilise une branche distincte/et conserve le modèle complet de PR de traduction du dépôt avec le contexte N/A. La source anglaise du quiz dans `quiz-app/src/assets/translations/en.json` n’est pas une traduction racine générée. Les fichiers sources des quiz non anglais n’ont pas été modifiés.

Les états ci-dessous sont des instantanés actuels, pas des promesses quant à leur état futur. Les preuves complètes et les limites restantes figurent dans le texte de chaque PR ; le rapport doit être mis à jour, plutôt que de considérer silencieusement chaque changement ultérieur du dépôt comme faisant partie de cet examen.

<!-- FIX_PR_TABLE -->

| PR | Thème | État actuel | Validation |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Restaurer quatre notebooks de départ vides et valides | FUSIONNÉE | Quatre notebooks au format nbformat/vérifications/de fumée avec nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Lier les 26 paires de quiz du README anglais | FUSIONNÉE | 52 titres actifs/ID ; liste d’autorisation exacte limitée au contenu |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilité de pandas pour le clustering/et seaborn | FUSIONNÉE | Deux solutions complètes et invariants des graphiques/et des clusters |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Réparer les liens de quiz historiques dans les sources R anglaises | FUSIONNÉE | 14 fichiers / 22 substitutions ; 11 titres de destination actifs |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Saisies de prédiction Flask et configuration locale | FUSIONNÉE | 10 tests de régression avec le modèle réel |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Compatibilité du chargeur/de la fonction d’aide de séries temporelles | FUSIONNÉE | Cinq fonctions d’aide, trois tests ciblés, trois solutions complètes |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Alignement de l’exécution Vue/du quiz/et de la compilation | FUSIONNÉE | Installation propre, audit, tests/lint/compilation et vérification complète du DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Portées du flux de travail et sortie de provenance | FUSIONNÉE | Pipeline de hachage Bash réel et invariants YAML/de verrouillage |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Exactitude des quiz anglais d’introduction | FUSIONNÉE | Quatre chaînes uniquement ; intégrité du quiz/lint/compilation |

Principaux résultats des vérifications :

- Quatre fichiers de départ de taille nulle sont devenus des notebooks vides valides au format 4. Tous les quatre ont réussi les vérifications de fumée nbformat et nbconvert ; aucune solution complète ni aucun jeu de données externe n’a été copié dans les exercices.
- Les 52 destinations de quiz évaluées dans le README anglais ont toutes renvoyé HTTP 200 **et le titre H1 attendu du quiz**, et non un simple repli de l’application monopage. Le suivi des sources R a corrigé 22 substitutions dans 14 fichiers et vérifié les 11 titres de destination distincts ; il ne prétend pas que le code R a été exécuté.
- Les deux solutions de clustering se sont exécutées après les corrections de corrélation numérique, de compatibilité avec seaborn moderne et de type de cellule. Dix valeurs de coude non croissantes et l’affectation complète à trois clusters ont été vérifiées.
- Les cinq fonctions d’aide de chargement des séries temporelles/ont conservé les valeurs horaires exactes et les invariants des tenseurs, y compris pour plusieurs horizons. Les trois solutions complètes ont réussi ; les limites existantes du filtre d’avertissements pour les noms de caractéristiques et la/covariance/sont consignées dans #1101.
- La vérification finale du DOM de production des quiz a couvert les 52 quiz anglais, 156 clics sur la bonne réponse, 52 vérifications du retour pour mauvaise réponse, un quiz dans chacune des sept langues, les réinitialisations de route, l’initialisation directe de la langue française, le repli vers les clés de langue héritées et l’affichage des routes inconnues. Le déploiement dans un sous-répertoire a également affiché du contenu français avec la bonne base du routeur et des/ressources.
- La correction ultérieure de quatre chaînes pour l’exactitude du quiz a réussi les tests d’intégrité, le lint et la compilation. Il ne faut pas prétendre que la vérification précédente des 52 quiz dans le navigateur a été effectuée après ces modifications ultérieures du texte.

## 7. Décisions et suivi par les responsables humains

Cet examen n’a pas fermé silencieusement de tickets, supprimé les branches d’autres contributeurs, modifié la paternité/ni les licences, ni modifié manuellement les traductions générées. Les éléments restants correspondent à de véritables limites de validation/et de responsabilité, et ne signifient pas qu’un prérequis manquant constitue nécessairement un défaut de code.

La prochaine qualification devrait utiliser une révision combinée après l’intégration des corrections examinées. Ne pas calculer un nouveau bilan entièrement positif en additionnant des exécutions provenant de branches, d’environnements, de jeux de données et de politiques d’exécution différents.

| Décision / à prendre | Résultat requis |
|---|---|
| Modélisation de classification | Examiner #1069/#1070 ensemble, régénérer le CSV source déséquilibré, réexécuter Python et R, et évaluer les métriques sur les données réservées |
| Sémantique ARIMA | Examiner #1072 après #1101 ; tester les horizons 1/et 3 ainsi que les graphiques ; ne fermer l’alternative incorrecte de cible supplémentaire qu’après accord |
| Migration de l’apprentissage par renforcement | Consolider #1087/#1082, inspecter le rendu sur ordinateur, documenter les performances d’apprentissage non déterministes ; envisager #1088 séparément |
| Exercice de traduction | Choisir un service facultatif pris en charge/dépendance après examen privé des dépendances et gestion des limites de débit ; consolider #1071/#1062 |
| Chaîne d’outils R | Fournir R 4.x, les paquets CRAN et un noyau Jupyter R ; exécuter neuf notebooks R et générer les neuf sources Rmd |
| HTML R généré | Régénérer et relancer l’analyse ; conserver en privé les preuves d’applicabilité des alertes |
| Jeux de données hôteliers | Obtenir les données conformément à leurs conditions, générer les fichiers filtrés prérequis, puis exécuter toutes les étapes d’analyse des avis hôteliers |
| Liens vers des ressources/internes manquants | Examiner #1048, appliquer #la correction intégrée de 1057 et sélectionner les autres ressources externes répertoriées dans l’annexe |
| Structure de l’évaluation | Décider si le débogage fait partie de l’évaluation ; concilier les 25 leçons numérotées + les post-scriptum avec la présentation en 26 évaluations ; synchroniser délibérément les sources de quiz localisées |
| Version/Outils PDF | Remplacer les sujets fictifs SLSA par de véritables artefacts ou supprimer le modèle inutilisé ; reproduire l’audit de compilation PDF racine/avant d’affirmer que la prise en charge est assurée |
| Politique de fusion | Conserver l’interdiction actuelle ou activer explicitement la fusion automatique conformément à la politique habituelle du dépôt ; ne jamais la contourner |
| Exhaustivité du contenu | Terminer l’examen indépendant des graphiques/du texte/par les auteurs/et de la disponibilité de Python-R ; les analyses structurelles de marqueurs et l’exécution ne certifient pas chaque explication |

### CI suggérée, non mise en œuvre ni fusionnée

Proposer une PR distincte/pour un flux de qualification hebdomadaire sur `pull_request` et une planification hebdomadaire, avec des permissions par défaut en lecture seule, des actions épinglées par SHA, une concurrence limitée/des délais d’expiration et le téléversement des preuves d’échec. Il devrait exécuter l’installation propre du quiz/les tests/le lint/la compilation et les vérifications des ressources générées, les vérifications de liens, les solutions Python complètes avec nbconvert et les notebooks R/ainsi que les fichiers Rmd dans un job R 4.x configuré.

Classer séparément les espaces réservés des fichiers de départ et les solutions complètes. Expliciter les exigences relatives aux jeux de données externes et utiliser des jeux de test mis en cache autorisés ou des jobs dédiés avec accès aux données ; ne jamais fabriquer un résultat positif en ignorant des cellules de code en échec, en supprimant globalement les avertissements ou en utilisant silencieusement un autre jeu de données. Ne pas exposer les identifiants ni les jeux de données soumis à restriction lors de l’exécution des PR issues de forks. Ce flux de travail global n’est qu’une proposition ; #1103 modifie deux flux de travail existants, pas cette nouvelle vérification proposée.

## Annexe sur les preuves et les dépendances

Les preuves lisibles par machine sont conservées dans des artefacts de session privés : l’inventaire de référence, les résultats des 51 notebooks/les durées/les journaux, les résultats extraits des liens, les résultats finaux du navigateur, les exécutions des PR candidates, les vérifications des hachages des flux de travail, les versions des dépendances/les résultats obsolètes et les identifiants des examens publiés. Le JSON brut des alertes de sécurité, les notes d’avis privés et les données du corpus téléchargées ne sont **pas** intégrés à ce rapport.

Les sections générées ci-dessous présentent uniquement les preuves non sensibles d’exécution/de dépendances/et de liens. Une vérification bloquée ou échouée est conservée telle quelle, au lieu d’être remplacée par un résumé donnant l’apparence d’un succès.

<!-- GENERATED_EVIDENCE -->

### A. Inventaire des dépendances et décisions de version

Les imports Python ci-dessous sont associés aux distributions correspondantes, le cas échéant. Les modules de la bibliothèque standard et ceux propres au dépôt sont séparés ; un inventaire lexical des imports ne peut pas détecter toutes les dépendances chargées dynamiquement. Les versions installées décrivent l’environnement d’examen isolé, et non un fichier de verrouillage universel intégré au dépôt.

L’inventaire des dépendances [lisible par machine](../../REVIEW_DEPENDENCIES.json) comprend les imports par source/les correspondances avec les paquets R, chaque entrée des deux fichiers de verrouillage npm (sans identifiants de registre/URL), les manifestes directs, les exigences et l’environnement de validation isolé. Les valeurs SHA-256 des fichiers de verrouillage lient cet inventaire aux fichiers inspectés.

| Import racine | Distribution / version installée | Fichiers source |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | bibliothèque standard de Python | 1 |
| `collections` | bibliothèque standard de Python | 5 |
| `common` | module propre au dépôt | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | bibliothèque standard de Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | bibliothèque standard de Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | bibliothèque standard de Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | bibliothèque standard de Python | 2 |
| `random` | bibliothèque standard de Python | 8 |
| `rlboard` | module propre au dépôt | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | bibliothèque standard de Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | bibliothèque standard de Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | bibliothèque standard de Python | 4 |
| `zipfile` | bibliothèque standard de Python | 4 |

Le seul fichier d’exigences Python suivi trouvé dans le périmètre est `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, sans versions épinglées. Les autres leçons s’appuient sur des instructions/d’importation plutôt que sur un fichier de verrouillage partagé complet.

**Inventaire des packages R directs:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Les versions/et leur statut d’obsolescence n’ont pas été vérifiés sans R ; les packages transitifs installés par ces méta-packages ne sont pas épinglés individuellement ici.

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

Les fichiers de verrouillage racine et quiz ont tous deux été inventoriés. Le manifeste PDF racine déclare docsify-to-pdf 0.0.5 ; le registre indique également 0.0.5 comme dernière version, ce qui ne prouve pas que son graphe de dépendances transitives ni l’exécution PDF soient sûrs. L’échec de l’audit reste non résolu.

| Dépendance du quiz signalée par npm outdated | Actuelle | Souhaitée | Dernière version du registre |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Le compilateur 3.6 RC et Vue I18n 12 alpha n’ont pas été adoptés. Router 5 et ESLint 10 sont des candidats supplémentaires à une mise à niveau majeure, et n’ont pas été mis à niveau silencieusement ni présentés comme testés par la validation Router 4 / et ESLint 9. Toutes les plages déclarées existantes étaient satisfaites. Le seul package Python installé signalé comme obsolète était mpmath 1.3.0, contre 1.4.1 ; SymPy installé nécessite `mpmath>=1.1.0,<1.4`, donc une mise à niveau aveugle enfreindrait cette contrainte.

**Interfaces obsolètes/ou supprimées reproduites:** sklearn `multi_class`; fréquence horaire de pandas `H` et `as_matrix`; NumPy `np.float`; de type mixte `corr`; seaborn `FacetGrid(size=...)` et positionnels `lineplot`; TextBlob `translate`; contrats de réinitialisation de l’ancien Gym/d’étape/et de rendu. Aucun `mean_squared_error(squared=...)` appel n’existait dans les sources anglaises de séries chronologiques inspectées ; aucun remplacement spéculatif n’a donc été effectué.

**Navigateur/dépendances CDN:** Docsify 4.13.1 a été observé à l’exécution. Le code HTML de cuisine référence ONNX Runtime Web 1.9.0. L’application réelle dans le navigateur a chargé ce runtime/et le modèle, rejeté une sélection vide et renvoyé japanese pour la sauce soja, conformément à l’inférence ONNX native. Ces tests rapides ne prouvent pas la prise en charge de toutes les combinaisons, l’exactitude, l’intégrité du CDN ni la compatibilité avec les futures versions des navigateurs.

### B. Registre d’exécution des notebooks d’origine

Il s’agit des résultats de référence d’origine, et non de totaux recalculés après les corrections indépendantes. Les durées correspondent aux mesures de processus par notebook et ne s’additionnent pas pour obtenir le temps réel total.

| Notebook | Résultat de référence | Secondes |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | échec | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | bloqué — R indisponible | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | réussi | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | réussi | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | bloqué — R indisponible | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | réussi | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | réussi | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | bloqué — R indisponible | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | réussi | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | réussi | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | bloqué — R indisponible | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | réussi | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | échec | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | réussi | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | réussi | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | bloqué — R indisponible | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | réussi | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | réussi | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | bloqué — R indisponible | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | échec | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | réussi | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | bloqué — R indisponible | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | réussi | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | réussi | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | réussi | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | réussi | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | bloqué — R indisponible | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | échec | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | réussi | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | bloqué — R indisponible | - |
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

Les neuf sources Rmd ont également été inventoriées, mais pas rendues. Les erreurs brutes, avertissements et copies exécutées restent privés. Certains notebooks d’origine suppriment les avertissements en interne ; la collecte des avertissements n’est donc pas exhaustive. Les/notifications de boucle d’événements Jupyter sous Windows et les avertissements de modèle non bloquants n’ont pas été requalifiés en corrections réussies des dépréciations.

### C. Cibles externes renvoyant une erreur 404/410 à l’état initial

Le statut HTTP est un instantané, et ne prouve pas une désactivation permanente. Les URL sont présentées sous forme de code afin que cette annexe de preuves ne présente pas les destinations dont on sait qu’elles sont défectueuses comme des liens d’apprentissage recommandés. Onze cibles retirées de quiz R ont été remplacées dans #1099 ; les autres cibles de référence nécessitent encore une vérification éditoriale/et une nouvelle validation.

| Statut | Cible d’origine |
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

Quatre références internes manquantes correspondaient aux deux chemins d’accès aux images du notebook R de régression (`../images/slope.png`, `../images/calculation.png`) et à l’absence de `https://` sur l’URL de janitor dans le notebook R et le fichier Rmd. #Le numéro 1048 couvre ces éléments et les chemins associés aux leçons précédentes ; il n’a pas été considéré comme déjà fusionné.

### D. Familles de commandes reproductibles et limites

Les scripts de session conservés consignent les arguments exacts et la préparation de copies jetables. Les éléments suivants sont des familles de commandes, et non l’affirmation que chaque invocation facultative a réussi.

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

Les commandes de quiz ci-dessus ont réussi sur le nouveau graphe ; le test des ressources de production a réussi deux fois. La compilation documentée `/ml-test/` avec un chemin de base et la route du navigateur ont également réussi. L’ancien banc d’essai proxy figé de la PR-1089 n’est pas un test générique de Vite et n’a pas été présenté comme ayant réussi pour la nouvelle application.

Classification des candidats/Les exécutions d’apprentissage par renforcement ont utilisé des copies jetables. Les commandes d’installation ont été exclues pour éviter de modifier l’environnement de validation partagé ; les cellules d’importation mixtes/ont conservé leurs imports. Les boucles d’entraînement n’ont pas été raccourcies. L’échec initial de Gym dû au saut de l’importation et le dépassement de délai de Q-learning avec un budget court étaient des problèmes de budget du banc d’essai corrigés ; les résultats finaux des exécutions complètes sont consignés séparément, et non effacés./de budget ; les résultats finaux des exécutions complètes sont consignés séparément, et non effacés.

La solution d’analyse des sentiments a ensuite réussi les six cellules après la préparation du livre 1342 de Project Gutenberg, appartenant au domaine public, en local et l’installation de la ressource `punkt_tab` NLTK. Ce jeu de données local n’a pas été validé dans le dépôt et est distinct d’une demande réussie auprès d’un service de traduction externe, qui a été limitée par le débit.

L’audit npm à la racine a échoué ; le rendu R/les exécutions du noyau, la compilation du conteneur, les solutions complètes d’analyse des avis sur les hôtels et une seule nouvelle exécution unifiée de tout le contenu après correction restent inachevés. Ces lacunes empêchent d’affirmer sans réserve que tout est au vert ou que tous les problèmes de sécurité sont résolus.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->