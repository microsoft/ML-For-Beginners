# Examen de l’état du dépôt

Date de l’examen : **9 décembre 2026**. Référence initiale : `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Les correctifs ultérieurs et les validations des candidats ont utilisé les branches identifiées individuellement ci-dessous ; il s’agit **pas** d’une certification unique et complète après correctifs de tous les tutoriels.

L’examen a suivi `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, ainsi que `TROUBLESHOOTING.md`. L’extraction partielle excluait les éléments générés `translations/` et `translated_images/`. Les correctifs concernent uniquement les sources en anglais ; les traductions générées du cursus doivent être resynchronisées au moyen de Co-op Translator. Les auteurs, remerciements, licences et espaces réservés aux exercices des apprenants existants ont été conservés.

## 1. Résumé

**État général : 5/10, provisoire.** Il s’agit d’un jugement de responsable de maintenance, et non d’un score de qualité statistique. L’exécution, l’exactitude technique, les liens, la validation de sécurité et l’automatisation de la maintenance obtiennent chacun une note de 1/à 2 : des améliorations importantes sont vérifiées, mais aucun de ces domaines n’est entièrement validé. Le score ne doit pas être interprété comme une approbation de mise en production.

Le registre initial des exécutions comprend **51 notebooks : 20 réussis, 22 échoués et 9 bloqués parce que R était indisponible**. Sur 42 notebooks Python, 20 se sont exécutés jusqu’au bout initialement ; les exercices vides sont inclus dans ces chiffres bruts. Des réexécutions ciblées ont ensuite vérifié les solutions corrigées, la structure de départ restaurée, les prédictions Flask réelles, l’inférence ONNX, l’application de quiz et la navigation Docsify. Un exercice de départ vide qui réussit ne constitue qu’un test rapide d’exécution du parseur/et non l’accomplissement de sa leçon.

Neuf PR de correctif ciblées ont été ouvertes. GitHub a ensuite indiqué que les neuf avaient été fusionnées ; ces fusions ont eu lieu en dehors des commandes de fusion de cette session. Les 25 PR ouvertes préexistantes ont toutes fait l’objet d’examens protégés par une vérification de la tête de branche ; deux examens d’exécution ont été mis à jour une fois leurs longues exécutions terminées. Les sept problèmes initiaux restent ouverts, avec des décisions et des commentaires rédigés ci-dessous.

### Top 10 des risques et décisions en suspens

1. **Fuite de données dans l’évaluation:** les données de classification sont rééchantillonnées avant la séparation entre entraînement et/test dans la source initiale. #1069 apporte la correction de fond ; sa validation Python combinée avec #1070 a réussi, mais elle nécessite encore l’examen d’un responsable de maintenance.
2. **Qualification interlangue incomplète:** neuf notebooks R et neuf sources Rmd n’ont pas été exécutés/ni rendus. La compatibilité des paquets R et le HTML généré par R ne peuvent pas être certifiés à partir d’exécutions Python.
3. **API obsolètes de renforcement:** #La solution Gymnasium de 1087 s’exécute, mais la migration reste une PR fonctionnelle existante qui doit être examinée. Une exécution stochastique a obtenu une récompense moyenne de 190.17 ; cela ne prouve pas que CartPole-v1 a été résolu.
4. **Arriéré de sécurité non résolu:** la référence initiale comportait 26 alertes Dependabot et 60 alertes d’analyse de code. Les audits locaux sans problème de certains environnements ne clôturent pas ces alertes et ne démontrent pas la sécurité du dépôt dans son ensemble.
5. **HTML R généré:** 57 alertes d’analyse de code concernent du HTML R généré/et du contenu fournisseur. Régénérez avec une chaîne d’outils R prise en charge et relancez l’analyse ; ne modifiez pas manuellement les bibliothèques/minifiées intégrées.
6. **Prérequis de données externes:** les solutions sur les avis d’hôtels nécessitent le jeu de données Kaggle obtenu séparément et les fichiers dérivés. Aucun prérequis d’authentification, de licence ou de téléchargement du jeu de données n’a été contourné.
7. **Sémantique d’ARIMA:** La compatibilité du tenseur/horaire est corrigée, mais les corrections des horizons dans le README/et des axes dans #1072 relèvent d’une décision d’examen distincte. Ne fusionnez pas le tableau supplémentaire de cibles dans #1065.
8. **Liens restant à traiter:** 29 URL externes uniques renvoyaient initialement une erreur 404/410, et 32 n’ont pas pu être vérifiées. Onze anciens points de terminaison de quiz R ont été remplacés, mais l’analyse complète des liens n’a pas été relancée sur une seule révision finale combinée.
9. **Portes automatisées incomplètes:** les workflows de compilation actuels ne qualifient pas toutes les solutions Python/et R, les prérequis de jeux de données et les liens à chaque PR. La fusion automatique du dépôt est désactivée ; elle n’a pas été contournée.
10. **La provenance des livraisons utilise toujours des artefacts modèles:** la connexion de sortie SLSA est réparée, mais le workflow crée toujours des artefacts factices. Un responsable de maintenance doit choisir de vrais éléments de livraison ou retirer le modèle inutilisé.

### Environnement et couverture

| Domaine | Résultat mesuré |
|---|---|
| Python | Environnement Python 3.11.14 isolé ; exécution des sources dans des copies jetables |
| Pile principale testée | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Autres environnements d’exécution testés | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / conteneur | `Rscript` indisponible ; moteur Linux de Docker indisponible. Aucune affirmation de compilation avec R 4.x ou devcontainer |
| Intégrité des quiz | 52 identifiants de quiz en anglais, 156 questions, exactement une réponse clé par question |
| Inventaire des liens | 1 409 occurrences de liens extraites ; 570 URL externes uniques : 509 fonctionnelles, 29 erreurs HTTP 404/410, 32 bloquées/non vérifiées ; quatre cibles internes réellement manquantes |
| Docsify | Version 4.13.1 rendue ; barre latérale principale avec 19 liens ; navigation de la leçon sur les outils de régression rendue avec 15 liens dans la barre latérale et les identifiants de quiz 9/10 |
| Examen du contenu | Examen technique ciblé des échecs, des API, de l’ordre de l’évaluation, de la sémantique des prévisions et des quiz ; il ne s’agit pas d’une vérification indépendante exhaustive de chaque énoncé, graphique ou attribution d’auteur |

Dépendances/L’inventaire des imports comprend les aides Python et les cellules des notebooks, le manifeste des prérequis Python, les deux manifestes npm/les fichiers de verrouillage et les déclarations de bibliothèques R. Les chiffres et API obsolètes ci-dessous sont plus fiables que l’hypothèse selon laquelle chaque dépendance déclarée est épinglée ou testée indépendamment.

## 2. Résultats par leçon

Le tableau fait la distinction entre une solution exécutée et un exercice de départ contenant des exercices. **R bloqué** signifie que ni le notebook R ni le fichier Rmd correspondant n’ont été qualifiés. **N/A** signifie qu’il n’y a pas de notebook correspondant dans cette leçon, et non que son texte a été certifié indépendamment.

La colonne des liens brisés compte les cibles externes uniques renvoyant les erreurs 404/410 dans l’instantané initial de l’arborescence de cette leçon. Zéro n’exclut pas les requêtes bloquées, les pages au contenu de type 404, les liens génériques vers l’accueil des quiz ou les cibles internes manquantes. Les 26 paires de quiz des fichiers README des leçons en anglais évaluées ont toutes été corrigées et vérifiées par rapport aux titres en ligne dans #1097.

| Leçon | Exécutions (Python/R) | Problèmes d’exactitude / Limites | API obsolètes | Liens brisés, référence initiale | Action |
|---|---|---|---|---:|---|
| 1. Introduction à l’apprentissage automatique | N/A / N/A | Trois notions du quiz nécessitaient une formulation plus précise ; aucune affirmation selon laquelle tout apprentissage automatique simule un cerveau | Aucun problème établi dans l’examen ciblé du texte | 0 | #1104 modifie quatre chaînes de quiz en anglais |
| 2. Histoire de l’apprentissage automatique | N/A / N/A | Aucun défaut technique ciblé établi ; les affirmations historiques n’ont pas été entièrement vérifiées à nouveau à partir des sources | N/A | 0 | Liens des quiz corrigés ; conserver le suivi de l’examen du contenu |
| 3. Équité | N/A / N/A | Les remplacements de ressources sur l’IA responsable ont été résolus indépendamment | Destinations de ressources retirées | 0 | #1046 examinée ; fusion automatique refusée par la politique du dépôt |
| 4. Techniques d’apprentissage automatique | N/A / N/A | Aucun défaut ciblé établi ; il ne s’agit pas d’une certification complète de l’exactitude | N/A | 0 | Liens des quiz corrigés |
| 5. Outils de régression | Solution réussie ; test rapide de l’exercice de départ restauré réussi / R bloqué | L’exercice de départ vide doit rester un exercice, et non être remplacé par une copie de la solution | Aucun élément ne bloque la solution Python | 1 | #1096 fusionnée ; validation R toujours nécessaire |
| 6. Données de régression | Exercice de départ Python/solution réussie / R bloqué | Aucun nouveau défaut d’exécution établi | Aucune API Python bloquante trouvée | 0 | Préserver la distinction entre la sortie de la solution et l’exercice destiné aux débutants |
| 7. Régression linéaire / polynomiale | Python réussi / R bloqué | Le remplacement proposé dans #1057 pointe vers une section sur la transformation logarithmique | Lien vers une ressource, pas vers une API de modèle | 3 | Suggestion de lien d’ancrage polynomiale publiée en ligne ; #1048 traite plusieurs liens R/images |
| 8. Régression logistique | Python réussi / R bloqué | Aucun nouveau défaut d’exécution établi | La cible de documentation pandas supprimée doit être remplacée par une cible appropriée | 1 | Préserver la sémantique du modèle ; terminer la qualification de R/et des liens |
| 9. Application Web sur les OVNI | Solution réussie ; test rapide de l’exercice de départ réussi / N/A | Prédiction réelle/tests d’ordre des caractéristiques réussis après les correctifs de validation/de configuration ; aucune affirmation de précision | Des avertissements persistent dans le notebook d’entraînement non modifié | 0 | #1096 et #1100 fusionnées |
| 10. Introduction à la classification | Solution réussie ; également relancée avec les correctifs candidats / R bloqué | SMOTE doit être appliqué après la séparation des données originales ; l’ancien fichier CSV équilibré doit être régénéré | Correction de l’ordre de l’évaluation, pas seulement de la syntaxe | 2 | #1069 examinée ; quatre exécutions combinées de la solution Python réussies |
| 11. Premiers classificateurs | Échec de la référence initiale ; solution candidate réussie / R bloqué | Préserver l’intention explicite d’OvR tout en supprimant l’argument obsolète | Supprimé `multi_class` | 3 | #1070 + #Exécution combinée avec 1069 réussie ; CI indépendante de la tête de PR non effectuée |
| 12. Autres classificateurs | Solution réussie ; nouvelle exécution candidate réussie / R bloqué | Hérite du problème d’ordre d’évaluation des/données de classification | Aucune autre API bloquante établie | 2 | #1069 ; R et les liens vers les sources doivent encore être qualifiés |
| 13. Classification appliquée | Solution réussie ; inférence ONNX native et dans le navigateur réussie / N/A | Même problème de fuite de données ; le test rapide d’inférence ne valide pas la précision | L’environnement d’exécution CDN du navigateur existant a également chargé le modèle | 0 | #1069 examinée ; le vecteur de sauce soja a produit des résultats `japanese` dans les deux environnements d’exécution |
| 14. Visualisation du regroupement | Échec de la référence initiale ; solution complète corrigée réussie / R bloqué | Limiter la corrélation aux caractéristiques numériques | `corr` types mixtes ; seaborn `FacetGrid(size=...)` | 3 | #1098 fusionnée ; invariants/du graphique numérique réussis |
| 15. K-means | Échec de la référence initiale ; solution complète corrigée réussie / R bloqué | Le notebook de test classe à tort une cible continue ; il n’a volontairement pas été remanié | seaborn positionnel `lineplot`; cellule de texte indiquée comme Python | 2 | #1098 fusionnée ; vérifications de la méthode du coude/et des groupes réussies ; une décision de modélisation reste à prendre pour le notebook de test |
| 16. Introduction au traitement automatique du langage naturel | N/A / N/A | Les ressources NLTK doivent être installées, en plus des paquets Python | Corpus/prérequis des ressources | 0 | Ne pas confondre l’installation des paquets et celle du corpus |
| 17. Tâches de traitement automatique du langage naturel | N/A / N/A | Aucune affirmation d’exécution ciblée pour les exemples présentés uniquement dans le texte | Ancien jeu de données externe du corpus/cible de ressource | 1 | Choisir avec soin le remplacement de la ressource |
| 18. Traduction et / analyse des sentiments | La référence initiale ne comportait pas de texte local ; les six cellules de solution ont ensuite toutes réussi avec les prérequis / N/A | Livre du domaine public + `punkt_tab` requis ; le service de traduction de remplacement a renvoyé une limitation de débit | Supprimé `TextBlob.translate()` dans le texte | 0 | #1071/#1062 examinée ; approbation de la dépendance non résolue en privé |
| 19. Avis sur les hôtels 1 | Test rapide de l’exercice de départ réussi ; solution bloquée par un prérequis / N/A | Jeu de données Kaggle requis ; solution complète non qualifiée | Aucune conclusion sur les API au-delà du blocage lié aux données | 0 | #1096 fusionnée ; obtenir le jeu de données autorisé et relancer |
| 20. Avis sur les hôtels 2 | Test rapide de l’exercice de départ réussi ; trois solutions bloquées par des prérequis / N/A | Source/jeu de données filtré sur les hôtels requis ; exactitude de la sortie non vérifiée | Aucune conclusion sur les API au-delà du blocage lié aux données | 0 | #1096 fusionnée ; exécuter toutes les étapes après la préparation autorisée des données |
| 21. Introduction aux séries temporelles | Échec de la référence initiale ; solution complète corrigée réussie en 46.25 s / N/A | Préservation exacte des 26 304 lignes d’entrée vérifiée | Fréquence horaire en majuscules | 0 | #1101 fusionnée ; toutes les copies des fonctions auxiliaires prises en compte |
| 22. ARIMA | Échec de la référence initiale ; solution complète compatible réussie en 581.67 s / N/A | Horizon/texte/le problème des axes reste distinct ; le MAPE indiqué dépend de l’exécution | `H` fréquence, supprimée `as_matrix` | 0 | #1101 fusionnée ; #1072 examinée, #1065 demande des modifications |
| 23. SVR | Échec de la référence initiale ; solution réussie en 45.81 s / N/A | Le notebook fonctionnel s’arrête volontairement à `x_train, y_train = None`; il ne s’agit pas d’un défaut d’une solution terminée | Supprimé `as_matrix`, valeurs horaires par défaut | 0 | #1101 fusionnée ; l’avertissement sur les noms des caractéristiques persiste |
| 24. Apprentissage Q | Échec de la référence initiale ; les deux solutions candidates ont réussi / N/A | 78.5 s pour le principal, 156.9 s pour le devoir ; durées et sorties stochastiques ne constituent pas des garanties déterministes | Supprimé `np.float`; indentation du README | 0 | #1088 examinée avec les résultats de l’exécution complète finale |
| 25. Gym | Échec de la référence initiale ; solution candidate complète réussie en 1 207.9 s / N/A | 100 000 épisodes d’entraînement ; récompense moyenne d’évaluation de 190.17/100 épisodes, sans prétendre que la tâche est résolue | De Gym à Gymnasium ; API de/step/et de rendu | 1 | #1087 examinée ; regrouper #1082 ; interface utilisateur de bureau non vérifiée |
| 26. Applications concrètes | N/A / N/A | Aucun défaut technique ciblé établi | Déploiement retiré/ressources de segmentation | 2 | Liens des quiz corrigés ; sélection des ressources toujours à faire |
| Post-scriptum de débogage supplémentaire | N/A / N/A | Aucune paire de quiz en anglais définie ; ne pas inventer ni réutiliser des identifiants d’évaluation sans rapport | N/A | 0 | Le responsable du cursus doit décider s’il s’agit d’une leçon évaluée ou d’un post-scriptum non évalué |
| Supplément : fondamentaux de PyTorch | Notebook complet exécuté avec succès en 18,6 s / N/A | L’exécution ne constitue pas une certification complète du contenu/pédagogique | Aucune API bloquante dans PyTorch testé | Voir l’inventaire racine | À conserver séparément des 26 évaluations classiques de ML |

Les 27 fichiers/README des post-scripts de leçon comportaient des marqueurs d’/exercice/à relever ou de vérification des connaissances. Cette vérification structurelle ne prouve ni la qualité ni l’exhaustivité de chaque exercice. La navigation à la racine répertorie 25 leçons numérotées et deux post-scripts, alors que le dépôt décrit 26 leçons évaluées ; clarifier cette présentation sans modifier les crédits des auteurs ni inventer des évaluations.

### Vérifications des applications

La correction Flask comprend dix tests ciblés utilisant un modèle entraîné à partir du véritable notebook de solution dans une arborescence de données temporaire. Ils couvrent les caractéristiques valides/réordonnées/décimales, la cardinalité exacte, les valeurs manquantes/supplémentaires/en double/non numériques/non finies/et hors limites, les limites inclusives, l’emplacement du modèle depuis un répertoire de travail différent, les instructions en cas de modèle manquant et le démarrage direct sans mode débogage. Le fichier pickle suivi précédemment n’a pas été remplacé ni présenté comme un modèle portable.

Le modèle ONNX de classification appliquée s’est chargé dans ONNX Runtime 1.32.0 et a renvoyé `thai` pour une entrée de test à vecteur nul float32 de forme `(1, 380)`. L’application Web réelle a également chargé son environnement d’exécution CDN/modèle : la sélection de la sauce soja a produit `japanese`, ce qui correspond à l’inférence native avec la caractéristique 327 activée. Une sélection vide a produit le message de validation attendu, sans erreur d’inférence enregistrée. Il s’agit de vérifications de chargement, d’/entrée/de sortie et de l’interface, et non d’une validation de la précision ou de toutes les combinaisons d’entrées.

## 3. Triage des problèmes

Les sept problèmes ouverts ont été récupérés avec `gh issue list --state open --limit 500` ainsi que leurs champs structurés. Les sept sont valides par rapport à la référence d’origine pertinente ; aucun n’a été fermé discrètement comme obsolète ni marqué comme corrigé au seul motif qu’une PR candidate existe.

Les commentaires suivants sont des brouillons et n’ont pas été publiés sur les problèmes. Les étiquettes sont des recommandations, et non l’affirmation qu’elles ont été appliquées. Aucune information sur les vulnérabilités ne doit figurer dans ces commentaires publics.

| # | Titre | Catégorie | Reproduction / état | Action recommandée |
|---|---|---|---|---|
| #1084 | Le lien vers le jeu de données du devoir est mort (Licence poétique / Emily Dickinson) | Lien brisé / prérequis de données | Valide ; le point de terminaison de remplacement PoetryDB a renvoyé 446 enregistrements de poèmes et le test local de sentiment a réussi | Lien #1085 ; examen par le responsable, puis clôture après fusion/confirmée |
| #1081 | 8-Renforcement/2-Gym obsolète | Anomalie / dépendance | Échec d’une ancienne API confirmé ; #la PR candidate 1087 s’exécute entièrement | Regrouper avec #1087/#1082 ; ne pas fusionner automatiquement la migration |
| #1063 | 7-TimeSeries/2-Anomalies ARIMA | Contenu / exactitude des prévisions | Problème valide de prévision sur l’horizon/et de graphique, indépendant de la compatibilité pandas corrigée | Examiner #1072 ; préférer à #1065 ; garder ouvert jusqu’à vérification de la correction sémantique |
| #1061 | fonction translate introuvable dans TextBlob | Anomalie / API supprimée | Valide avec la version actuelle de TextBlob ; la solution de remplacement proposée a été limitée par le débit | Regrouper avec #1071/#1062 ; la décision concernant la dépendance reste privée |
| #1059 | multi_class utilisée dans le tutoriel, obsolète avec sklearn 1.5 | Anomalie / API supprimée | La solution actuelle échoue ; la candidate explicite OvR a réussi | Examiner #1070 avec #1069 ; préférer à #1060 |
| #1056 | Lien vers l’exemple de régression polynomiale obsolète | Lien brisé | Valide ; la nouvelle page proposée convient, mais sa sous-section est incorrecte | Appliquer la suggestion en ligne sur #1057 ; petite tâche de documentation appropriée, avec une PR active |
| #1055 | SMOTE avant train_test_split fausse l’évaluation | Contenu / exactitude de l’évaluation | Valide ; les échantillons synthétiques ne doivent pas faire partie de la distribution de test | Examiner #1069, régénérer les données et examiner les métriques ; ne convient pas comme modification de modélisation pour une première contribution |

**Brouillon pour #1084:** « Merci d’avoir signalé ce problème. Le lien vers le corpus du devoir doit être remplacé. J’ai vérifié le point de terminaison PoetryDB proposé dans #1085 : le JSON expose les titres et les vers des poèmes, et l’exemple de sentiment TextBlob à partir du fichier/enregistré fonctionne. Veuillez examiner ce remplacement ciblé ; ce problème doit rester ouvert jusqu’à ce que la mise à jour du devoir soit fusionnée et confirmée. »

**Brouillon pour #1081:** « Confirmé avec les dépendances actuelles. La solution complète de #1087 fonctionne désormais avec Gymnasium, y compris ses 100 000 épisodes d’entraînement et la génération du GIF dans un environnement sans interface graphique. Cela valide l’exécution, pas la résolution de la tâche ni le rendu sur ordinateur. Veuillez regrouper les modifications qui se chevauchent de #1082 et ne fermer ce problème qu’après examen et fusion de la migration. »

**Brouillon pour #1063:** « Confirmé. Les corrections de compatibilité dans #1101 ne résolvent pas à elles seules les problèmes de sémantique de la cible de prévision et du graphique dans le README. #1072 répond à ces préoccupations ; #1065 ajoute plutôt une cible supplémentaire pour un horizon de trois étapes. Veuillez vérifier les horizons 1 et 3 et veiller à ce que le README et la solution soient cohérents avant de fermer ce problème. »

**Brouillon pour #1061:** « Confirmé : la version actuelle de TextBlob n’expose plus translate(). #1071 propose une dépendance de traduction distincte, tandis que #1062 rend l’ancien appel inexécutable. La demande de remplacement en direct a été limitée pendant l’examen ; elle n’est donc pas présentée comme entièrement qualifiée. Veuillez définir une approche prise en charge pour ce service facultatif avant de fermer ce problème. »

**Brouillon pour #1059:** « Confirmé dans l’environnement scikit-learn actuel. Avec #1070 et la correction distincte de l’ordre d’évaluation dans #1069 appliqués ensemble, les quatre solutions Python de classification s’exécutent. Il s’agit d’éléments probants provenant d’un correctif combiné, et non de CI indépendante sur les têtes des PR. Veuillez examiner la modification explicite de OneVsRestClassifier plutôt que de conserver l’appel principal obsolète. »

**Brouillon pour #1056:** « Confirmé. La page de remplacement proposée dans #1057 existe, mais son fragment mène à la transformation logarithmique plutôt qu’aux exemples polynomiaux. Une suggestion en ligne pointe désormais vers la section active des exemples de régression polynomiale. Veuillez appliquer cette correction ciblée et laisser les traductions générées se resynchroniser à partir de l’anglais. »

**Brouillon pour #1055:** « Confirmé. Effectuer la séparation après le rééchantillonnage compromet la distribution d’évaluation. #1069 déplace le rééchantillonnage vers les données d’entraînement ; les quatre notebooks de solution Python s’exécutent avec cette modification et #1070. Veuillez régénérer le fichier CSV nettoyé d’origine non équilibré plutôt que de réutiliser un artefact déjà équilibré, puis examiner les métriques obtenues sur les données retenues avant de fermer ce problème. »

## 4. Examen des demandes de tirage

L’inventaire d’origine utilisait `gh pr list --state open --limit 200`. Les 25 PR existantes ont été examinées quant à leur portée, leur révision de tête, leurs vérifications, leur CLA, leurs conflits, leur état de fusion, leurs traductions générées et leur ancienneté. Les avis n’ont été publiés qu’après confirmation que la PR était toujours ouverte sur la révision examinée ; l’ancre erronée de l’exemple polynomial a donné lieu à une véritable suggestion en ligne sur GitHub./La colonne CI ci-dessous contient les vérifications signalées par GitHub dans l’instantané capturé. La réussite d’une vérification CLA ou CodeQL ne signifie pas qu’un notebook a été exécuté. Les métadonnées de fusion d’origine indiquaient que la fusion était possible, mais bloquée en attente d’examen ; des réponses ultérieures des listes ont parfois renvoyé

, ce qui ne prouve pas qu’un conflit ou une exigence d’examen ait disparu./L’ancienneté et l’inactivité correspondent au nombre de jours calendaires UTC jusqu’au 9 décembre 2026, calculé à partir des dates de création `UNKNOWN`et de mise à jour capturées avant la publication de ces examens. Il ne s’agit pas de mesures en heures écoulées ni d’un motif pour fermer automatiquement une correction par ailleurs valide.

Âge et inactivité : écarts en jours calendaires UTC jusqu’au 9 décembre 2026, selon les dates de création/et de mise à jour capturées avant la publication de ces examens. Il ne s’agit pas de mesures en heures écoulées ni d’un motif pour fermer automatiquement une correction par ailleurs valide.

<!-- PR_TABLE -->

| # | Titre | Ancienneté / jours d’inactivité | Instantané CI | Risque | Décision / examen réel |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Corrige np.float supprimé et l’erreur d’indentation dans 1-QLearning | 8 / 8 | licence/cla: SUCCESS | Modification fonctionnelle de la leçon | La candidate complète a réussi ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrer la leçon 2-Gym de Gym historique vers Gymnasium | 8 / 8 | licence/cla: SUCCESS | Migration fonctionnelle ; apprentissage non déterministe | La candidate complète a réussi ; regrouper avec #1082 ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Corriger le chargement des données horaires avec pandas 3 | 8 / 8 | licence/cla: SUCCESS | Couverture partielle de compatibilité | Recommander la clôture ; remplacée par #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Rétablir un corpus de poésie téléchargeable pour le devoir d’analyse de sentiment en NLP | 13 / 13 | licence/cla: SUCCESS | Petite modification de documentation sur les ressources de données | Point de terminaison/sentiment local vérifié ; décision du responsable ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Mise à jour du code du README sur le clustering | 19 / 19 | licence/cla: SUCCESS | Portée du flux de travail mixte ; notebook invalide | Modifications demandées ; scinder et/supprimer les modifications remplacées ; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrer les exemples Gym vers Gymnasium | 31 / 18 | licence/cla: QUEUED | Migration fonctionnelle se chevauchant | Regrouper avec #1087 ; tête distincte non exécutée ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | entretien(i18n): synchroniser les traductions avec les dernières modifications de la source | 33 / 32 | Analyser (actions): SUCCESS ; Analyser (javascript-typescript): SUCCESS ; Analyser (python): SUCCESS ; licence/cla: QUEUED ; CodeQL : SUCCESS | Traductions générées ; hors du périmètre de modification | Examen par le responsable des traductions ; pas de fusion automatique ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Corriger les cibles de prévision ARIMA et les axes des graphiques | 33 / 0 | Analyser (actions): SUCCESS ; Analyser (javascript-typescript): SUCCESS ; Analyser (python): SUCCESS ; CodeQL : SUCCESS ; licence/cla: SUCCESS | Exactitude des prévisions | Validation suggérée de l’horizon/et du graphique ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Remplacer l’API de traduction supprimée de TextBlob | 33 / 0 | Analyser (actions): SUCCESS ; Analyser (javascript-typescript): SUCCESS ; Analyser (python): SUCCESS ; CodeQL : SUCCESS ; licence/cla: SUCCESS | Nouveau service/dépendance ; limitation du débit à l’exécution | Modifications suggérées ; décision privée concernant la dépendance en attente ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Remplacer le paramètre obsolète de LogisticRegression multi_class paramètre | 33 / 0 | Analyser (actions): SUCCESS ; Analyser (javascript-typescript): SUCCESS ; Analyser (python): SUCCESS ; CodeQL : SUCCESS ; licence/cla: SUCCESS | API supprimée ; préserver la sémantique OvR | Exécutions Python combinées réussies ; examen humain ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] N’appliquer SMOTE qu’après la séparation des données d’entraînement et de test | 33 / 0 | Analyser (actions): SUCCESS ; Analyser (javascript-typescript): SUCCESS ; Analyser (python): SUCCESS ; CodeQL : SUCCESS ; licence/cla: SUCCESS | Fuite de données dans l’évaluation / métriques | Exécutions Python combinées réussies ; examen humain/par R ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Corriger le tableau de résultats et le graphique de la leçon ARIMA | 33 / 33 | licence/cla: SUCCESS | Quatrième cible incorrecte | Modifications demandées ; préférer #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Corriger l’exemple TextBlob translate dans 3-Translation-Sentiment | 35 / 33 | licence/cla: SUCCESS | L’exercice reste inexécutable | Regrouper l’approche prise en charge avec #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Corriger le multi_class problème de paramètre obsolète | 38 / 32 | licence/cla: SUCCESS | L’appel principal obsolète est conservé | Modifications demandées ; préférer #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Corriger le lien brisé vers les exemples de régression polynomiale (#1056) | 41 / 33 | licence/cla: SUCCESS | Destination de sous-section incorrecte | Modifications demandées ; remplacement en ligne publié ; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licence/cla: QUEUED | Projet racine sans rapport et non intégré | Recommander la clôture ou une proposition distincte et ciblée ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Corriger le notebook vide en rétablissant une structure JSON valide (#1010) | 62 / 33 | licence/cla: QUEUED | La solution complète remplace l’exercice destiné à l’apprenant | Recommander la clôture ; remplacée par #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Corriger les chemins d’images et les liens brisés dans les notebooks de solution R | 63 / 33 | licence/cla: SUCCESS | Liens de documentation dans les sources R | Rebasage suggéré ; rendu R indisponible ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Faire pointer le lien vers les exemples de régression polynomiale de STAT 501 vers la page actuelle | 72 / 33 | licence/cla: SUCCESS | Traductions générées ; sous-section incorrecte | Modifications demandées ; regrouper la correction anglaise ; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Remplacer le lien retiré vers Microsoft Responsible AI | 72 / 26 | licence/cla: SUCCESS | Modification triviale d’un lien vers une ressource | Fusion automatique conditionnelle rejetée ; décision du responsable ; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | corriger l’utilisation obsolète de pandas as_matrix usage | 88 / 33 | licence/cla: SUCCESS | Partiel/modification d’assistant en double | Recommander la clôture ; remplacée par #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Ajouter au README une feuille de route pour une prise en main rapide de GitHub Codespaces et les parcours du programme | 88 / 33 | licence/cla : RÉUSSITE | Ajout substantiel de la configuration/à la feuille de route | Séparation suggérée/clarification des exigences ; examen par le responsable ; [COMMENTAIRE](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | corriger(la documentation): mettre à jour la mise en forme du texte dans le notebook 2-Regression tools | 90 / 33 | licence/cla : EN ATTENTE | Un exemple détaillé remplace le contenu de départ | Recommander la fermeture ; remplacé par #1096; [COMMENTAIRE](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Remplacer as_matrix() par to_numpy() pour les tableaux | 121 / 33 | licence/cla : RÉUSSITE | Modification du helper central en doublon | Recommander la fermeture ; remplacé par #1101; [COMMENTAIRE](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Remplacer as_matrix() par to_numpy() pour la compatibilité | 121 / 33 | licence/cla : RÉUSSITE | Un seul helper local | Recommander la fermeture ; remplacé par #1101; [COMMENTAIRE](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Actions de fusion

La seule tentative de fusion a été protégée `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, après vérification de sa portée limitée et des destinations de remplacement. GitHub l'a rejetée, car la fusion automatique n'est pas activée pour ce dépôt. Aucune fusion immédiate, autre API de fusion, poussée forcée ni contournement des protections n'a suivi.

Aucune migration de version majeure, modification de workflow, PR de traduction générée ni modification substantielle de modélisation n'a été fusionnée automatiquement au cours de cette session. GitHub a ensuite signalé la fusion de PR de correction nouvellement ouvertes ; leur état actuel est indiqué ci-dessous, sans attribuer ces fusions externes à cet examen.

## 5. Résultats et limites de sécurité

Les enregistrements sensibles des scanners et les recherches sur leur applicabilité ont été conservés dans des artefacts de session privés. Aucun détail de vulnérabilité n'a été publié dans des tickets publics. Le projet privé de triage orienté MSRC n'est **pas** un avis soumis et ne prétend pas que les résultats des scanners ont été validés comme des vulnérabilités exploitables.

La situation de référence comptait **26 alertes Dependabot ouvertes** (3 critiques, 8 élevées, 13 moyennes, 2 faibles), **60 alertes d'analyse de code ouvertes** (43 élevées, 17 moyennes), et aucun enregistrement d'alerte de détection de secrets n'a été renvoyé dans la réponse API capturée. Les nombres provenant de scanners différents se recoupent et ne doivent pas être additionnés pour obtenir un nombre de vulnérabilités exploitables distinctes. Une réponse vide de la détection de secrets ne prouve pas qu'aucun secret n'existe dans l'historique.

| Gravité | Domaine | Constat / état des éléments probants | Correction ou prochaine action | PR |
|---|---|---|---|---|
| CRITIQUE / ÉLEVÉE / MOYENNE / FAIBLE, attribuée par le scanner | Alertes de dépendances | 26 alertes de référence ; l'exposition à l'échelle du dépôt et la résolution ne sont pas établies | Relancer l'analyse des graphes fusionnés ; trier en privé les alertes restantes propres aux manifestes | #1102 remplace le graphe du quiz, pas toutes les dépendances du dépôt |
| ÉLEVÉE / MOYENNE, attribuée par le scanner | Analyse de code | 60 alertes de référence ; 57 concernent du contenu HTML R généré/contenu de fournisseur | Régénérer avec une chaîne d'outils R prise en charge et relancer l'analyse ; évaluer en privé les enregistrements restants de première partie | Aucun rejet global ni correctif manuel de bibliothèque minifiée |
| Résultat d'audit de dépendances, et non affirmation d'exploitabilité | Graphe npm du quiz | Audit d'origine : 41 résultats ; nouveau graphe verrouillé : aucun résultat signalé | Installation propre, compilation, lint, tests ciblés et vérification complète dans le navigateur réussis | #1102 |
| RENFORCEMENT FAIBLE | Portées des jetons de workflow existants | Verrouiller/La compilation SLSA ne définissait pas explicitement les portées minimales | Tâche de verrouillage des tickets limitée à l'écriture des tickets ; autorisations par défaut de la compilation passées en lecture seule ; portées de provenance existantes conservées | #1103 |
| CORRECTION FAIBLE / d'intégrité | Sortie du workflow de provenance | L'étape de hachage émettait une clé différente de celle utilisée par le consommateur de la sortie de la tâche | Relier la clé émise `digests` et vérifier les hachages réels des fichiers | #1103 ; les sujets réels de publication nécessitent toujours une décision |
| Renforcement, aucune exploitation distante établie | Tutoriel Flask local | Le comportement de saisie/configuration/était fragile ; seul le chargement local de modèles de confiance a été observé | Caractéristiques finies nommées/à plage vérifiée, erreurs explicites, chemin de modèle déterministe et démarrage sans mode débogage | #1100 |
| Applicabilité non confirmée | Dépendance facultative, réservée à la validation | La plage ouverte d'un avis historique a produit un indicateur supplémentaire ; le caractère malveillant des versions ultérieures n'a pas été établi | Ajout supprimé sans neutraliser l'avis ; l'audit de l'environnement rétabli ne signale aucun résultat ; suivi privé conservé | Aucune nouvelle dépendance issue de cette expérience n'a été ajoutée par cet examen |
| Non vérifié | Outils PDF à la racine | L'audit npm à la racine a échoué avec « must provide string spec » via les tentatives sur le registre configuré comme sur le registre direct | Réparer/reproduire séparément l'audit/du graphe d'outils ; ce n'est pas un résultat propre | Suivi par les responsables de maintenance |

Les cinq workflows actuels examinés utilisaient tous déjà des références d'actions épinglées sur des SHA de commit. Aucune `pull_request_target` utilisation ni interpolation directe dans des commandes shell d'expressions d'événements non fiables n'a été établie lors de l'examen limité du code source. Cela ne constitue pas une assurance complète pour les futures modifications de workflow ni pour les composants internes des actions tierces.

Les rapports finaux dans l'environnement isolé `pip-audit` indiquent zéro vulnérabilité connue **après suppression de la dépendance facultative réservée à la validation**. Cela ne prouve pas que l'exécution antérieure était sûre, n'établit pas la provenance des artefacts, ne vérifie pas toutes les installations possibles par les apprenants et ne remplace pas le triage des alertes GitHub. Recréer des environnements de validation jetables avant tout nouveau travail sur des dépendances non fiables.

### Format du résumé de l'examen de sécurité

L'observation de renforcement confirmée ci-dessous est de faible gravité ; il ne s'agit pas d'une vulnérabilité nouvellement démontrée comme exploitable. Les enregistrements issus uniquement des scanners restent distincts de cette observation au niveau du code source.

| # | Gravité | Fichier | Lignes | Vulnérabilité | Niveau de confiance |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ FAIBLE | `.github/workflows/lock.yml` | 10-11, portée corrigée | Portée minimale du jeton non définie explicitement ; corrigé | 10/10 pour l'observation de configuration |

Le responsable de maintenance a sélectionné « Tout corriger » pendant l'examen. Les corrections ciblées ci-dessus ont été mises en œuvre ; l'applicabilité des alertes non résolue, la régénération R et la qualification de l'environnement restent explicitement ouvertes, au lieu d'être présentées comme des vulnérabilités corrigées.

## 6. PR de correction ouvertes

Chaque correction utilise une branche distincte/thématique et conserve le modèle complet de PR de traduction du dépôt, avec le contexte N/A. La source anglaise du quiz sous `quiz-app/src/assets/translations/en.json` n'est pas une traduction générée à la racine. Les fichiers source des quiz non anglophones n'ont pas été modifiés.

Les états ci-dessous sont des instantanés actuels, et non des promesses quant à l'état futur. Les éléments probants complets et les limites restantes figurent dans le corps de chaque PR ; le rapport doit être mis à jour plutôt que de considérer silencieusement chaque modification ultérieure du dépôt comme faisant partie de cet examen.

<!-- FIX_PR_TABLE -->

| PR | Thème | État actuel | Validation |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Rétablir quatre notebooks de démarrage vides et valides | FUSIONNÉE | Quatre vérifications sommaires/nbformat/et nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Créer des liens pour les 26 paires de quiz du README anglais | FUSIONNÉE | 52 titres actuels/identifiants ; liste d'autorisation exacte limitée au contenu |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilité de pandas/et seaborn pour le clustering | FUSIONNÉE | Deux solutions complètes et un graphique/invariants des clusters |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Réparer les anciens liens de quiz dans les sources R anglaises | FUSIONNÉE | 14 fichiers / 22 substitutions ; 11 titres de destination actuels |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Entrées de prédiction Flask et configuration locale | FUSIONNÉE | 10 tests de régression sur le modèle réel |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Compatibilité du helper/de séries temporelles | FUSIONNÉE | Cinq helpers, trois tests ciblés, trois solutions complètes |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Alignement du runtime/Vue du quiz/et de la compilation | FUSIONNÉE | Installation propre, audit, tests/lint/compilation et vérification complète du DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Portées des workflows et sortie de provenance | FUSIONNÉE | Véritable pipeline Bash de hachage et invariants YAML/d'épinglage |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Exactitude du quiz d'anglais pour débutants | FUSIONNÉE | Quatre chaînes seulement ; intégrité du quiz/lint/compilation |

Vérifications clés des résultats :

- Quatre notebooks de démarrage de taille nulle sont devenus des notebooks vides valides au format 4. Les quatre ont réussi les vérifications sommaires de nbformat et nbconvert ; aucune solution terminée ni aucun jeu de données externe n'a été copié dans les exercices.
- Les 52 destinations de quiz évaluées dans le README anglais ont toutes renvoyé HTTP 200 **et le titre H1 attendu du quiz**, et non simplement une page de repli de SPA. Le suivi des sources R a corrigé 22 substitutions réparties sur 14 fichiers et vérifié les 11 titres de destination distincts ; il ne prétend pas que le code R a été exécuté.
- Les deux solutions de clustering se sont exécutées après correction des corrélations numériques, de seaborn moderne et des types de cellules. Dix valeurs d'elbow non croissantes et l'affectation complète aux trois clusters ont été vérifiées.
- Les cinq helpers de chargement de séries temporelles/ont conservé les valeurs horaires exactes et les invariants des tenseurs, y compris pour plusieurs horizons. Les trois solutions complètes ont réussi ; les limites du filtre d'avertissements existant pour les noms de caractéristiques/et la covariance/sont consignées dans #1101.
- La vérification finale du DOM de production des quiz a couvert les 52 quiz anglais, 156 clics sur la bonne réponse, 52 vérifications du retour sur les mauvaises réponses, un quiz dans chacune des sept langues, la réinitialisation des routes, l'initialisation directe de la langue française, le repli linguistique sur les clés héritées et l'affichage des routes inconnues. Le déploiement dans un sous-répertoire a également affiché le contenu français avec la base correcte du routeur/et des ressources statiques.
- La correction ultérieure de quatre chaînes portant sur l'exactitude du quiz a réussi les tests d'intégrité, le lint et la compilation. Il ne faut pas présenter à tort la vérification navigateur précédente des 52 quiz comme ayant été effectuée après ces modifications ultérieures du texte.

## 7. Décisions et suivi par les responsables de maintenance

Cet examen n'a pas silencieusement fermé de tickets, supprimé les branches d'autres contributeurs, modifié l'attribution/ni les licences, ou modifié manuellement les traductions générées. Les éléments restants sont de véritables limites de validation/et de responsabilité, et non des affirmations selon lesquelles un prérequis manquant constituerait nécessairement un défaut de code.

La prochaine qualification doit utiliser une révision combinée après intégration des corrections examinées. Ne pas calculer un nouveau total entièrement vert en additionnant des exécutions provenant de branches, d'environnements, de jeux de données et de politiques d'exécution différents.

| Décision / travail | Résultat requis |
|---|---|
| Modélisation de classification | Examiner #1069/#1070 ensemble, régénérer le CSV source déséquilibré, relancer Python et R, et évaluer les métriques sur des données retenues |
| Sémantique ARIMA | Examiner #1072 après #1101 ; tester les horizons 1/et 3 ainsi que les graphiques ; ne fermer l'alternative incorrecte avec cible supplémentaire qu'après accord |
| Migration par renforcement | Consolider #1087/#1082, examiner le rendu sur ordinateur, documenter les performances d'apprentissage non déterministes ; envisager #1088 séparément |
| Exercice de traduction | Choisir un service facultatif pris en charge/dépendance après examen privé des dépendances et gestion des limites de débit ; consolider #1071/#1062 |
| Chaîne d'outils R | Fournir R 4.x, les paquets CRAN et un noyau Jupyter R ; exécuter neuf notebooks R et générer les neuf sources Rmd |
| HTML R généré | Régénérer et relancer l'analyse ; conserver en privé les éléments probants d'applicabilité du scanner |
| Jeux de données hôteliers | Obtenir les données conformément à leurs conditions, générer les fichiers filtrés prérequis, puis exécuter toutes les étapes d'analyse des avis hôteliers |
| Liens vers les ressources/internes manquantes | Examiner #1048, appliquer #la correction en ligne de 1057 et sélectionner les ressources externes restantes répertoriées dans l'annexe |
| Structure de l'évaluation | Décider si le débogage fait partie de l'évaluation ; concilier les 25 leçons numérotées + postambules avec la présentation des 26 évaluations ; synchroniser délibérément les sources de quiz localisées |
| Publication/Outils PDF | Remplacer les sujets fictifs de SLSA par de vrais artefacts ou supprimer le modèle inutilisé ; reproduire la compilation PDF à la racine/auditer avant d'affirmer que la fonctionnalité est prise en charge |
| Politique de fusion | Maintenir l'interdiction actuelle ou activer explicitement la fusion automatique selon la politique normale du dépôt ; ne jamais la contourner |
| Exhaustivité du contenu | Terminer l'examen indépendant des graphiques/du texte/et de la disponibilité de Python et R par les auteurs ; l'analyse des marqueurs structurels et l'exécution ne certifient pas chaque explication/des auteurs |

### CI suggérée, non mise en œuvre ni fusionnée

Proposer une PR distincte/pour le workflow de qualification hebdomadaire sur `pull_request` et une planification hebdomadaire, avec des autorisations par défaut en lecture seule, des actions épinglées sur SHA et une concurrence limitée/des délais d'expiration et le téléversement des éléments probants d'échec. Il devrait exécuter l'installation propre du quiz/les tests/le lint/la compilation et les vérifications des ressources générées, les vérifications de liens, les solutions Python terminées via nbconvert et les notebooks R/ainsi que les Rmd dans une tâche configurée avec R 4.x.

Classer séparément les espaces réservés des notebooks de démarrage et les solutions terminées. Expliciter les exigences relatives aux jeux de données externes et utiliser des jeux de test mis en cache autorisés ou des tâches dédiées disposant des données ; ne jamais fabriquer un résultat vert en ignorant les cellules de code en échec, en supprimant globalement les avertissements ou en utilisant silencieusement un autre jeu de données. Ne pas exposer d'identifiants ni de jeux de données soumis à contrôle d'accès lors de l'exécution des PR de forks. Ce workflow global n'est qu'une proposition ; #1103 modifie deux workflows existants, pas cette nouvelle porte de contrôle proposée.

## Annexe sur les éléments probants et les dépendances

Les éléments probants lisibles par machine sont conservés dans des artefacts de session privés : inventaire de référence, résultats des 51 notebooks/durées/journaux, résultats de liens extraits, résultats finaux du navigateur, exécutions des PR candidates, vérifications des hachages de workflow, versions de dépendances/résultats obsolètes et identifiants des examens publiés. Les données JSON brutes des alertes de sécurité, les notes d'avis privées et les données de corpus téléchargées ne sont **pas** commis avec ce rapport.

Les sections générées ci-dessous exposent uniquement des éléments probants non sensibles relatifs à l'exécution/aux dépendances/et aux liens. Toute vérification bloquée ou échouée est volontairement conservée au lieu d'être remplacée par un résumé donnant une apparence de réussite.

<!-- GENERATED_EVIDENCE -->

### A. Inventaire des dépendances et décisions de versions

Les imports Python ci-dessous sont associés aux distributions correspondantes, le cas échéant. Les modules de la bibliothèque standard et ceux propres au dépôt sont séparés ; un inventaire lexical des imports ne peut pas détecter toutes les dépendances susceptibles d'être chargées dynamiquement. Les versions installées décrivent l'environnement isolé de l'examen, et non un fichier de verrouillage universel commité.

L'inventaire des dépendances [lisible par machine](../../REVIEW_DEPENDENCIES.json) comprend les imports par source/les correspondances des paquets R, chaque entrée des deux fichiers de verrouillage npm (sans identifiants d'accès au registre/ni URL)les manifestes directs, les fichiers requirements et l'environnement de validation isolé. Les sommes de contrôle SHA-256 des fichiers de verrouillage lient cet inventaire aux fichiers examinés.

| Import racine | Distribution / version installée | Fichiers source |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Bibliothèque standard Python | 1 |
| `collections` | Bibliothèque standard Python | 5 |
| `common` | module local au dépôt | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Bibliothèque standard Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Bibliothèque standard Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Bibliothèque standard Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Bibliothèque standard Python | 2 |
| `random` | Bibliothèque standard Python | 8 |
| `rlboard` | module local au dépôt | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Bibliothèque standard Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Bibliothèque standard Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Bibliothèque standard Python | 4 |
| `zipfile` | Bibliothèque standard Python | 4 |

Le seul fichier de dépendances Python suivi trouvé dans le périmètre est `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, sans contrainte de version. Les autres leçons s'appuient sur des instructions/d'importation plutôt que sur un fichier de verrouillage partagé complet.

**Inventaire direct des packages R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Les versions/et leur statut d'obsolescence n'ont pas été vérifiés sans R ; les packages transitifs installés par ces méta-packages ne sont pas épinglés individuellement ici.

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

Les fichiers de verrouillage de la racine et du quiz ont tous deux été inventoriés. Le manifeste PDF racine déclare docsify-to-pdf 0.0.5 ; le registre a également indiqué 0.0.5 comme dernière version, ce qui ne prouve pas que son graphe de dépendances transitives ni l'exécution PDF soient sûrs. L'échec de l'audit reste non résolu.

| Dépendance du quiz signalée par npm outdated | Actuelle | Souhaitée | Dernière version du registre |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Le compilateur 3.6 RC et Vue I18n 12 alpha n'ont pas été adoptés. Router 5 et ESLint 10 sont d'autres candidats à une mise à niveau majeure ; ils n'ont pas été mis à niveau silencieusement ni présentés comme testés par la validation Router 4 / ESLint 9. Toutes les plages déclarées existantes étaient satisfaites. Le seul package Python installé signalé comme obsolète était mpmath 1.3.0, contre 1.4.1 ; SymPy installé nécessite `mpmath>=1.1.0,<1.4`, donc une mise à niveau aveugle enfreindrait cette contrainte.

**Interfaces supprimées/reproduites comme dépréciées:** sklearn `multi_class`horaire de pandas `H` et `as_matrix`de NumPy `np.float`à types mixtes `corr`de seaborn `FacetGrid(size=...)` et positionnel `lineplot`de TextBlob `translate`de réinitialisation de Gym historique/d'étape/de rendu. Aucun appel à `mean_squared_error(squared=...)` n'existait dans les sources anglaises de séries temporelles examinées ; aucun remplacement spéculatif n'a donc été effectué.

**Navigateur/Dépendances CDN:** Docsify 4.13.1 a été observé à l'exécution. Le HTML de cuisine référence ONNX Runtime Web 1.9.0. L'application navigateur réelle a chargé ce runtime/et le modèle, a rejeté une sélection vide et a renvoyé japanese pour la sauce soja, conformément à l'inférence ONNX native. Ces tests sommaires ne prouvent ni la prise en charge de toutes les combinaisons, ni l'exactitude, ni l'intégrité du CDN, ni la compatibilité avec les futures versions du navigateur.

### B. Registre d'exécution des notebooks d'origine

Il s'agit des résultats de référence d'origine, et non de totaux actualisés après les corrections indépendantes. Les durées sont des mesures par processus de notebook, et non des temps d'exécution cumulés.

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

Les neuf sources Rmd ont également été inventoriées, mais pas rendues. Les erreurs brutes, avertissements et copies exécutées restent privés. Certains notebooks d'origine suppriment les avertissements en interne ; leur capture n'est donc pas exhaustive. Les avis de boucle d'événements Jupyter sous Windows/et les avertissements non bloquants des modèles n'ont pas été requalifiés en correction réussie des dépréciations.

### C. Cibles externes renvoyant une erreur 404/410 à l'état de référence

Le statut HTTP est un instantané, pas une preuve d'abandon définitif. Les URL sont affichées sous forme de code afin que cette annexe de preuves ne présente pas des destinations reconnues comme défectueuses comme des liens d'apprentissage recommandés. Onze cibles de quiz R retirées ont été remplacées dans #1099 ; les cibles restantes de l'état de référence nécessitent toujours une curation/et une nouvelle validation.

| Statut | Cible d'origine |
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

Quatre références internes manquantes correspondaient aux deux chemins d’image du notebook de régression R (`../images/slope.png`, `../images/calculation.png`) et à l’absence `https://` sur l’URL de janitor dans le notebook R et le fichier Rmd. #La PR 1048 couvre ces chemins et d’autres chemins de leçons précédentes connexes ; elle n’a pas été considérée comme déjà fusionnée.

### D. Familles de commandes reproductibles et limites

Les scripts de session conservés consignent les arguments exacts et la préparation de copies jetables. Les éléments suivants sont des familles de commandes, et ne prétendent pas que chaque invocation facultative a réussi.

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

Les commandes de quiz ci-dessus ont réussi sur le nouveau graphe ; le test des ressources de production a réussi deux fois. La compilation documentée `/ml-test/` avec base-path et la route du navigateur ont également réussi. L’ancien banc d’essai proxy figé de la PR 1089 n’est pas un test générique de Vite et n’a pas été présenté comme ayant réussi avec la nouvelle application.

Classification des candidats/les exécutions de renforcement ont utilisé des copies jetables. Les commandes d’installation ont été exclues afin d’éviter de modifier l’environnement de validation partagé ; les cellules mixtes d’installation/et d’importation ont conservé leurs imports. Les boucles d’entraînement n’ont pas été raccourcies. L’échec initial de Gym dû aux imports ignorés et le dépassement de délai de Q-learning avec un budget court étaient des problèmes de/budget du banc d’essai ; les résultats des exécutions complètes finales sont consignés séparément et n’ont pas été effacés.

La solution d’analyse des sentiments a ensuite réussi les six cellules après la préparation locale du livre 1342, du domaine public, de Project Gutenberg et l’installation de la ressource `punkt_tab` NLTK. Cette fixture locale n’a pas été commise et est distincte d’une requête réussie à un service de traduction externe, qui a été limitée en débit.

L’audit npm à la racine a échoué ; le rendu R/et les exécutions du noyau, la compilation du conteneur, les solutions complètes d’avis d’hôtels et une exécution unique et unifiée de tout le contenu après correction restent incomplets. Ces lacunes empêchent d’affirmer que tout est entièrement validé ou que tous les problèmes de sécurité sont résolus.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->