# Licence poétique

## Instructions

Utilisez [les poèmes d’Emily Dickinson de PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) pour explorer dans quelle mesure un score de sentiment saisit le ton d’un poème. La réponse contient le titre et les vers de chaque poème. Enregistrez le fichier JSON lié sous le nom `dickinson.json` à côté de votre notebook et chargez-le avec la bibliothèque standard de Python :

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Après ce téléchargement unique, vous pouvez effectuer les étapes numérotées ci-dessous hors ligne. TextBlob, installé avec les [dépendances du cours](../../../../requirements.txt), évalue les poèmes localement sans télécharger de données supplémentaires.

1. Choisissez trois poèmes. Avant de les évaluer, lisez chacun d’eux et indiquez si son ton vous paraît positif, négatif, mitigé ou neutre. Citez un vers qui justifie votre interprétation.
2. Réunissez les vers de chaque poème en une chaîne et utilisez le `TextBlob(text).sentiment` pour obtenir sa polarité et sa subjectivité. Notez ces deux scores à côté du titre et de votre interprétation.
3. Comparez vos interprétations aux scores. Quels mots pourraient expliquer un score ? Où le sens du poème dépend-il d’un contexte que le score ne prend pas en compte ?

Si vous avez accès à l’analyse des sentiments Azure, vous pouvez également lui soumettre les mêmes poèmes et comparer les étiquettes prédites avec vos interprétations et la polarité de TextBlob. Cette étape facultative envoie les poèmes à un service externe : ne soumettez donc que ces poèmes publiés, jamais de texte personnel, privé ou sensible.

## Barème

| Critères | Excellent                                                                  | Satisfaisant                                                | À améliorer        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Un notebook est présenté avec une analyse approfondie d’un exemple de sortie d’auteur | Le notebook est incomplet ou ne contient aucune analyse | Aucun notebook n’est présenté |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->