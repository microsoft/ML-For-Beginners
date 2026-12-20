# Créer une application web pour utiliser votre modèle de ML

Dans cette section du programme, vous découvrirez un sujet de ML appliqué : comment enregistrer votre modèle Scikit-learn dans un fichier pouvant être utilisé pour effectuer des prédictions dans une application web. Une fois le modèle enregistré, vous apprendrez à l’utiliser dans une application web créée avec Flask. Vous commencerez par créer un modèle à partir de données concernant les observations d’OVNI! Ensuite, vous créerez une application web qui vous permettra de saisir un nombre de secondes, une latitude et une longitude afin de prédire quel pays a signalé une observation d’OVNI.

![Stationnement d’OVNI](../../../translated_images/fr/ufo.9e787f5161da9d4d.webp)

Photo de <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> sur <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Leçons

1. [Créer une application web](1-Web-App/README.md)

## Crédits

« Créer une application web » a été écrit avec ♥️ par [Jen Looper](https://twitter.com/jenlooper).

♥️ Les quiz ont été rédigés par Rohan Raj.

L’ensemble de données contient des observations d’OVNI signalées au National UFO Reporting Center (NUFORC). Il a été publié à l’origine sur [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (copie archivée), et ce dépôt l’inclut sous le nom de [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

L’architecture de l’application web a été en partie proposée par [les travaux d’Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->