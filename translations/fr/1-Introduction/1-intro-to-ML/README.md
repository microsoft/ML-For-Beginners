# Introduction à l’apprentissage automatique

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![L’apprentissage automatique pour les débutants — Introduction à l’apprentissage automatique pour les débutants](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une courte vidéo qui présente cette leçon.

Bienvenue dans ce cours d’apprentissage automatique classique pour débutants! Que vous découvriez complètement ce sujet ou que vous soyez un praticien expérimenté de l’apprentissage automatique souhaitant revoir un domaine, nous sommes heureux de vous accueillir! Nous souhaitons créer un point de départ accueillant pour votre apprentissage de l’apprentissage automatique et serions ravis d’évaluer vos [commentaires, d’y répondre et d’en tenir compte](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Introduction à l’apprentissage automatique](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo dans laquelle John Guttag, du MIT, présente l’apprentissage automatique

---
## Pour commencer avec l’apprentissage automatique

Avant de commencer ce programme, vous devez configurer votre ordinateur afin qu’il puisse exécuter des notebooks localement.

- **Configurez votre ordinateur à l’aide de ces vidéos**. Utilisez les liens suivants pour apprendre [à installer Python](https://youtu.be/CXZYvNRIAKM) sur votre système et à [configurer un éditeur de texte](https://youtu.be/EU8eayHWoZg) pour le développement.
- **Apprendre Python**. Il est également recommandé d’avoir des connaissances de base en [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), un langage de programmation utile aux spécialistes des données, que nous utilisons dans ce cours.
- **Apprendre Node.js et JavaScript**. Nous utilisons également JavaScript à quelques reprises dans ce cours pour créer des applications Web ; vous devrez donc avoir [node](https://nodejs.org) et [npm](https://www.npmjs.com/) installés, ainsi que [Visual Studio Code](https://code.visualstudio.com/) pour le développement en Python et en JavaScript.
- **Créer un compte GitHub**. Puisque vous nous avez trouvés ici sur [GitHub](https://github.com), vous avez peut-être déjà un compte. Sinon, créez-en un, puis créez un fork de ce programme pour l’utiliser vous-même. (N’hésitez pas à nous attribuer une étoile également 😊)
- **Découvrir Scikit-learn**. Familiarisez-vous avec [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), un ensemble de bibliothèques d’apprentissage automatique que nous utilisons dans ces leçons.

---
## Qu’est-ce que l’apprentissage automatique ?

L’expression « apprentissage automatique » est l’une des plus populaires et des plus fréquemment utilisées aujourd’hui. Si vous connaissez un tant soit peu la technologie, quel que soit votre domaine de travail, il est fort probable que vous ayez déjà entendu cette expression. Cependant, les mécanismes de l’apprentissage automatique restent mystérieux pour la plupart des gens. Pour les débutants, le sujet peut parfois sembler accablant. Il est donc important de comprendre ce qu’est réellement l’apprentissage automatique et de l’étudier pas à pas, à l’aide d’exemples pratiques.

---
## La courbe de l’engouement

![courbe de l’engouement pour l’apprentissage automatique](../../../../translated_images/fr/hype.07183d711a17aafe.webp)

> Google Trends montre la récente « courbe de l’engouement » autour de l’expression « apprentissage automatique »

---
## Un univers mystérieux

Nous vivons dans un univers rempli de mystères fascinants. De grands scientifiques comme Stephen Hawking, Albert Einstein et bien d’autres ont consacré leur vie à la recherche d’informations pertinentes permettant de percer les mystères du monde qui nous entoure. L’apprentissage fait partie de la condition humaine : un enfant découvre de nouvelles choses et comprend la structure de son monde année après année, en grandissant jusqu’à l’âge adulte.

---
## Le cerveau de l’enfant

Le cerveau et les sens de l’enfant perçoivent les faits qui l’entourent et apprennent progressivement les schémas cachés de la vie, ce qui l’aide à élaborer des règles logiques pour reconnaître les schémas appris. Le processus d’apprentissage du cerveau humain fait de l’être humain l’espèce vivante la plus sophistiquée au monde. Apprendre continuellement en découvrant des schémas cachés, puis en innovant à partir de ces schémas, nous permet de nous améliorer tout au long de notre vie. Cette capacité d’apprentissage et d’évolution est liée à un concept appelé [plasticité cérébrale](https://www.simplypsychology.org/brain-plasticity.html). À première vue, on peut établir quelques analogies inspirantes entre le processus d’apprentissage du cerveau humain et les concepts de l’apprentissage automatique.

---
## Le cerveau humain

Le [cerveau humain](https://www.livescience.com/29365-human-brain.html) perçoit le monde réel, traite les informations perçues, prend des décisions rationnelles et effectue certaines actions en fonction des circonstances. C’est ce que nous appelons un comportement intelligent. Lorsqu’on programme dans une machine une imitation de ce processus de comportement intelligent, on parle d’intelligence artificielle (IA).

---
## Quelques termes

Bien que ces termes puissent prêter à confusion, l’apprentissage automatique ((AA)) est un sous-domaine important de l’intelligence artificielle. **L’apprentissage automatique consiste à utiliser des algorithmes spécialisés pour extraire des informations pertinentes et découvrir des schémas cachés à partir des données perçues, afin d’étayer le processus de prise de décision rationnelle**.

---
## IA, apprentissage automatique, apprentissage profond

![IA, apprentissage automatique, apprentissage profond, science des données](../../../../translated_images/fr/ai-ml-ds.537ea441b124ebf6.webp)

> Schéma illustrant les relations entre l’IA, l’apprentissage automatique, l’apprentissage profond et la science des données. Infographie de [Jen Looper](https://twitter.com/jenlooper) inspirée par [ce graphique](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Notions abordées

Dans ce programme, nous allons aborder uniquement les notions fondamentales de l’apprentissage automatique que tout débutant devrait connaître. Nous étudierons ce que nous appelons l’« apprentissage automatique classique », principalement à l’aide de Scikit-learn, une excellente bibliothèque dont de nombreux étudiants se servent pour en apprendre les bases. Pour comprendre les concepts plus larges de l’intelligence artificielle ou de l’apprentissage profond, il est indispensable de bien maîtriser les fondamentaux de l’apprentissage automatique ; nous souhaitons donc vous les présenter ici.

---
## Dans ce cours, vous apprendrez :

- les notions fondamentales de l’apprentissage automatique
- l’histoire de l’apprentissage automatique
- l’apprentissage automatique et l’équité
- les techniques d’apprentissage automatique pour la régression
- les techniques d’apprentissage automatique pour la classification
- les techniques d’apprentissage automatique pour le clustering
- les techniques d’apprentissage automatique pour le traitement automatique du langage naturel
- les techniques d’apprentissage automatique pour la prévision des séries temporelles
- l’apprentissage par renforcement
- les applications de l’apprentissage automatique dans le monde réel

---
## Ce que nous n’aborderons pas

- l’apprentissage profond
- les réseaux de neurones
- l’intelligence artificielle

Pour faciliter l’apprentissage, nous éviterons les complexités des réseaux de neurones, de l’« apprentissage profond » — la création de modèles à plusieurs couches à l’aide de réseaux de neurones — et de l’IA, que nous aborderons dans un autre programme. Nous proposerons également prochainement un programme de science des données consacré à cet aspect plus vaste du domaine.

---
## Pourquoi étudier l’apprentissage automatique ?

Du point de vue des systèmes, l’apprentissage automatique se définit comme la création de systèmes automatisés capables d’apprendre des schémas cachés à partir de données afin de faciliter la prise de décisions intelligentes.

Cette approche s’inspire en partie de la manière dont le cerveau humain apprend certaines choses à partir des données qu’il perçoit dans le monde extérieur.

✅ Réfléchissez un instant aux raisons pour lesquelles une entreprise pourrait vouloir utiliser des stratégies d’apprentissage automatique plutôt que de créer un moteur fondé sur des règles codées en dur.

---
## Pourquoi la qualité des données est importante

Des données de haute qualité améliorent les performances des modèles. Des données de mauvaise qualité ou bruitées peuvent entraîner des prédictions inexactes, même avec des algorithmes d’apprentissage automatique avancés.

---
## Applications de l’apprentissage automatique

Les applications de l’apprentissage automatique sont désormais presque partout et aussi omniprésentes que les données qui circulent dans nos sociétés, générées par nos téléphones intelligents, nos appareils connectés et d’autres systèmes. Compte tenu du potentiel immense des algorithmes d’apprentissage automatique les plus récents, les chercheurs étudient leur capacité à résoudre des problèmes réels multidimensionnels et interdisciplinaires, avec des résultats très positifs.

---
## Exemples d’applications de l’apprentissage automatique

**L’apprentissage automatique peut être utilisé de nombreuses façons**:

- Pour prédire la probabilité d’une maladie à partir des antécédents médicaux ou des dossiers d’un patient.
- Pour exploiter les données météorologiques afin de prévoir les phénomènes météorologiques.
- Pour comprendre le sentiment exprimé dans un texte.
- Pour détecter les fausses nouvelles et enrayer la propagation de la propagande.

La finance, l’économie, les sciences de la Terre, l’exploration spatiale, le génie biomédical, les sciences cognitives et même les sciences humaines ont adopté l’apprentissage automatique pour résoudre les problèmes complexes de leur domaine, qui nécessitent le traitement de grandes quantités de données.

---
## Conclusion

L’apprentissage automatique automatise la découverte de schémas en extrayant des informations pertinentes de données réelles ou générées. Il a démontré sa grande valeur dans les domaines des affaires, de la santé, de la finance et bien d’autres.

Dans un avenir proche, les bases de l’apprentissage automatique seront indispensables aux personnes de tous les domaines, compte tenu de son adoption généralisée.

---
# 🚀 Défi

Esquissez, sur papier ou à l’aide d’une application en ligne comme [Excalidraw](https://excalidraw.com/), votre compréhension des différences entre l’IA, l’apprentissage automatique, l’apprentissage profond et la science des données. Ajoutez quelques exemples de problèmes que chacune de ces techniques peut résoudre efficacement.

# [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Révision et étude autonome

Pour en savoir plus sur l’utilisation des algorithmes d’apprentissage automatique dans le cloud, suivez ce [parcours d’apprentissage](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Suivez un [parcours d’apprentissage](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) sur les principes fondamentaux de l’apprentissage automatique.

---
# Devoir

[Se lancer](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->