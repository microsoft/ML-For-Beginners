# Introduction à l’apprentissage automatique

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML pour les débutants - Introduction à l’apprentissage automatique pour les débutants](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML pour les débutants - Introduction à l’apprentissage automatique pour les débutants")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une courte vidéo qui présente cette leçon.

Bienvenue dans ce cours sur l’apprentissage automatique classique pour les débutants ! Que vous découvriez complètement ce sujet ou que vous soyez un praticien expérimenté du ML souhaitant rafraîchir vos connaissances dans un domaine, nous sommes ravis de vous accueillir ! Nous voulons créer un point de départ convivial pour votre apprentissage du ML et serions heureux d’évaluer vos [commentaires](https://github.com/microsoft/ML-For-Beginners/discussions), d’y répondre et d’en tenir compte.

[![Introduction au ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction au ML")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : John Guttag, du MIT, présente l’apprentissage automatique

---
## Premiers pas avec l’apprentissage automatique

Avant de commencer ce programme, vous devez configurer votre ordinateur pour pouvoir exécuter des notebooks localement.

- **Configurez votre ordinateur à l’aide de ces vidéos**. Utilisez les liens suivants pour apprendre [comment installer Python](https://youtu.be/CXZYvNRIAKM) sur votre système et [configurer un éditeur de texte](https://youtu.be/EU8eayHWoZg) pour le développement.
- **Apprenez Python**. Il est également recommandé d’avoir une compréhension de base de [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), un langage de programmation utile aux spécialistes des données que nous utilisons dans ce cours.
- **Apprenez Node.js et JavaScript**. Nous utilisons aussi JavaScript à quelques reprises dans ce cours pour créer des applications web ; vous devrez donc installer [node](https://nodejs.org) et [npm](https://www.npmjs.com/), et disposer de [Visual Studio Code](https://code.visualstudio.com/) pour développer en Python et en JavaScript.
- **Créez un compte GitHub**. Puisque vous nous avez trouvés ici sur [GitHub](https://github.com), vous avez peut-être déjà un compte ; sinon, créez-en un, puis faites un fork de ce programme pour l’utiliser vous-même. (N’hésitez pas aussi à nous attribuer une étoile 😊)
- **Découvrez Scikit-learn**. Familiarisez-vous avec [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), un ensemble de bibliothèques de ML auquel nous faisons référence dans ces leçons.

---
## Qu’est-ce que l’apprentissage automatique ?

Le terme « apprentissage automatique » est l’un des termes les plus populaires et les plus fréquemment employés aujourd’hui. Il est fort probable que vous ayez déjà entendu ce terme au moins une fois si vous connaissez un tant soit peu la technologie, quel que soit votre domaine d’activité. Pourtant, les mécanismes de l’apprentissage automatique restent mystérieux pour la plupart des gens. Pour les débutants, le sujet peut parfois sembler accablant. Il est donc important de comprendre ce qu’est réellement l’apprentissage automatique et de l’étudier étape par étape, à l’aide d’exemples pratiques.

---
## La courbe de l’engouement

![courbe de l’engouement pour le ML](../../../../translated_images/fr/hype.07183d711a17aafe.webp)

> Google Trends montre la récente « courbe de l’engouement » associée au terme « apprentissage automatique »

---
## Un univers mystérieux

Nous vivons dans un univers rempli de mystères fascinants. De grands scientifiques tels que Stephen Hawking, Albert Einstein et bien d’autres ont consacré leur vie à rechercher des informations pertinentes qui dévoilent les mystères du monde qui nous entoure. C’est là la condition humaine de l’apprentissage : un enfant découvre de nouvelles choses et met au jour la structure de son monde année après année, jusqu’à l’âge adulte.

---
## Le cerveau de l’enfant

Le cerveau et les sens d’un enfant perçoivent les faits qui l’entourent et apprennent progressivement les schémas cachés de la vie, ce qui l’aide à élaborer des règles logiques pour identifier les schémas appris. Le processus d’apprentissage du cerveau humain fait de l’être humain la créature vivante la plus sophistiquée de ce monde. Apprendre continuellement en découvrant des schémas cachés, puis en innovant à partir de ces schémas, nous permet de nous améliorer tout au long de notre vie. Cette capacité d’apprentissage et d’évolution est liée à un concept appelé [plasticité cérébrale](https://www.simplypsychology.org/brain-plasticity.html). De manière superficielle, nous pouvons établir quelques similitudes inspirantes entre le processus d’apprentissage du cerveau humain et les concepts de l’apprentissage automatique.

---
## Le cerveau humain

Le [cerveau humain](https://www.livescience.com/29365-human-brain.html) perçoit les éléments du monde réel, traite les informations perçues, prend des décisions rationnelles et effectue certaines actions en fonction des circonstances. C’est ce que nous appelons un comportement intelligent. Lorsque nous programmons une imitation du processus de comportement intelligent dans une machine, on parle d’intelligence artificielle (IA).

---
## Quelques termes

Bien que ces termes puissent prêter à confusion, l’apprentissage automatique (ML) est un sous-ensemble important de l’intelligence artificielle. **Le ML consiste à utiliser des algorithmes spécialisés pour extraire des informations pertinentes et découvrir des schémas cachés dans les données perçues afin d’étayer le processus de prise de décision rationnelle**.

---
## IA, ML, apprentissage profond

![IA, ML, apprentissage profond, science des données](../../../../translated_images/fr/ai-ml-ds.537ea441b124ebf6.webp)

> Un diagramme montrant les relations entre l’IA, le ML, l’apprentissage profond et la science des données. Infographie de [Jen Looper](https://twitter.com/jenlooper), inspirée de [ce graphique](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Concepts à aborder

Dans ce programme, nous allons aborder uniquement les concepts fondamentaux de l’apprentissage automatique que les débutants doivent connaître. Nous étudierons ce que nous appelons l’« apprentissage automatique classique », principalement à l’aide de Scikit-learn, une excellente bibliothèque que de nombreux étudiants utilisent pour apprendre les bases. Pour comprendre les concepts plus généraux de l’intelligence artificielle ou de l’apprentissage profond, il est indispensable de posséder de solides connaissances fondamentales en apprentissage automatique ; nous souhaitons donc vous les proposer ici.

---
## Dans ce cours, vous apprendrez :

- les concepts fondamentaux de l’apprentissage automatique
- l’histoire du ML
- le ML et l’équité
- les techniques de régression en ML
- les techniques de classification en ML
- les techniques de clustering en ML
- les techniques de traitement automatique du langage naturel en ML
- les techniques de prévision de séries temporelles en ML
- l’apprentissage par renforcement
- les applications concrètes du ML

---
## Ce que nous n’aborderons pas

- l’apprentissage profond
- les réseaux neuronaux
- l’IA

Pour vous offrir une meilleure expérience d’apprentissage, nous éviterons les complexités des réseaux neuronaux, de l’« apprentissage profond » — la création de modèles à plusieurs couches utilisant des réseaux neuronaux — et de l’IA, que nous aborderons dans un autre programme. Nous proposerons également prochainement un programme de science des données consacré à cet aspect de ce domaine plus vaste.

---
## Pourquoi étudier l’apprentissage automatique ?

Du point de vue des systèmes, l’apprentissage automatique se définit comme la création de systèmes automatisés capables d’apprendre des schémas cachés à partir de données afin de contribuer à la prise de décisions intelligentes.

Cette motivation s’inspire dans une certaine mesure de la façon dont le cerveau humain apprend certaines choses à partir des données qu’il perçoit dans le monde extérieur.

✅ Réfléchissez un instant aux raisons pour lesquelles une entreprise pourrait vouloir essayer des stratégies d’apprentissage automatique plutôt que de créer un moteur fondé sur des règles codées en dur.

---
## Pourquoi la qualité des données est importante

Des données de haute qualité améliorent les performances du modèle. Des données de mauvaise qualité ou bruitées peuvent entraîner des prédictions inexactes, même avec des algorithmes d’apprentissage automatique avancés.

---
## Applications de l’apprentissage automatique

Les applications de l’apprentissage automatique sont désormais présentes presque partout et sont aussi omniprésentes que les données qui circulent dans nos sociétés, générées par nos téléphones intelligents, nos appareils connectés et d’autres systèmes. Compte tenu de l’immense potentiel des algorithmes d’apprentissage automatique de pointe, les chercheurs ont exploré leur capacité à résoudre des problèmes concrets multidimensionnels et pluridisciplinaires, avec des résultats très positifs.

---
## Exemples d’applications du ML

**L’apprentissage automatique peut être utilisé de nombreuses façons** :

- Pour prédire la probabilité d’une maladie à partir des antécédents médicaux ou des rapports d’un patient.
- Pour exploiter les données météorologiques afin de prévoir les phénomènes météorologiques.
- Pour comprendre le sentiment exprimé dans un texte.
- Pour détecter les fausses nouvelles afin d’enrayer la propagation de la propagande.

La finance, l’économie, les sciences de la Terre, l’exploration spatiale, le génie biomédical, les sciences cognitives et même les sciences humaines ont adapté l’apprentissage automatique pour résoudre les problèmes complexes de leur domaine, exigeants en traitement de données.

---
## Conclusion

L’apprentissage automatique automatise la découverte de schémas en extrayant des informations pertinentes de données réelles ou générées. Il a prouvé sa grande valeur dans les domaines des affaires, de la santé et de la finance, entre autres.

Dans un avenir proche, comprendre les bases de l’apprentissage automatique sera indispensable aux personnes de tous les domaines, compte tenu de son adoption généralisée.

---
# 🚀 Défi

Dessinez, sur papier ou à l’aide d’une application en ligne comme [Excalidraw](https://excalidraw.com/), ce que vous avez compris des différences entre l’IA, le ML, l’apprentissage profond et la science des données. Ajoutez quelques exemples de problèmes que chacune de ces techniques permet de résoudre efficacement.

# [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Révision et étude autonome

Pour en savoir plus sur la façon d’utiliser les algorithmes de ML dans le cloud, suivez ce [parcours d’apprentissage](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Suivez un [parcours d’apprentissage](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) sur les bases du ML.

---
# Devoir

[Lancez-vous](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->