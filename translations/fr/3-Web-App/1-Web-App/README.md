# Créer une application Web pour utiliser un modèle de ML

Dans cette leçon, vous allez entraîner un modèle de ML sur un jeu de données venu d’un autre monde : _des observations d’OVNI au cours du siècle dernier_, provenant de la base de données du NUFORC.

Vous allez apprendre :

- Comment « sérialiser avec pickle » un modèle entraîné
- Comment utiliser ce modèle dans une application Flask

Nous allons continuer à utiliser des notebooks pour nettoyer les données et entraîner notre modèle, mais vous pouvez aller plus loin en explorant l’utilisation d’un modèle « en conditions réelles », pour ainsi dire : dans une application Web.

Pour cela, vous devez créer une application Web avec Flask.

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Créer une application

Il existe plusieurs façons de créer des applications Web qui utilisent des modèles d’apprentissage automatique. L’architecture de votre application Web peut influer sur la façon dont votre modèle est entraîné. Imaginez que vous travaillez dans une entreprise où l’équipe de science des données a entraîné un modèle qu’elle souhaite vous voir utiliser dans une application.

### Points à prendre en compte

Vous devez vous poser de nombreuses questions :

- **S’agit-il d’une application Web ou mobile?** Si vous créez une application mobile ou devez utiliser le modèle dans un contexte IoT, vous pouvez utiliser [TensorFlow Lite](https://www.tensorflow.org/lite/) et utiliser le modèle dans une application Android ou iOS.
- **Où le modèle sera-t-il hébergé?** Dans le cloud ou localement ?
- **Prise en charge hors ligne.** L’application doit-elle fonctionner hors ligne ?
- **Quelle technologie a été utilisée pour entraîner le modèle?** La technologie choisie peut influer sur les outils dont vous aurez besoin.
    - **Utiliser TensorFlow.** Si vous entraînez un modèle avec TensorFlow, par exemple, cet écosystème permet de convertir un modèle TensorFlow afin de l’utiliser dans une application Web avec [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Utiliser PyTorch.** Si vous créez un modèle avec une bibliothèque telle que [PyTorch](https://pytorch.org/), vous pouvez l’exporter au format [ONNX](https://onnx.ai/) (Open Neural Network Exchange) pour l’utiliser dans des applications Web JavaScript qui peuvent recourir à [Onnx Runtime](https://www.onnxruntime.ai/). Cette option sera explorée dans une prochaine leçon consacrée à un modèle entraîné avec Scikit-learn.
    - **Utiliser Lobe.ai ou Azure Custom Vision.** Si vous utilisez un service ML SaaS (Software as a Service) tel que [Lobe.ai](https://lobe.ai/) ou [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) pour entraîner un modèle, ce type de logiciel propose des moyens d’exporter le modèle vers de nombreuses plateformes, notamment de créer une API personnalisée que votre application en ligne pourra interroger dans le cloud.

Vous pouvez également créer une application Web Flask complète capable d’entraîner elle-même le modèle dans un navigateur Web. Cela peut aussi se faire avec TensorFlow.js dans un environnement JavaScript.

Pour ce qui nous concerne, puisque nous avons travaillé avec des notebooks basés sur Python, explorons les étapes nécessaires pour exporter un modèle entraîné depuis un tel notebook dans un format lisible par une application Web créée avec Python.

## Outils

Pour cette tâche, vous avez besoin de deux outils : Flask et Pickle, qui fonctionnent tous deux avec Python.

✅ Qu’est-ce que [Flask](https://palletsprojects.com/p/flask/)? Décrit par ses créateurs comme un « micro-framework », Flask fournit les fonctionnalités de base des frameworks Web avec Python et un moteur de modèles pour créer des pages Web. Consultez [ce module Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) pour vous entraîner à créer une application avec Flask.

✅ Qu’est-ce que [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 est un module Python qui sérialise et désérialise la structure d’un objet Python. Lorsque vous « sérialisez avec pickle » un modèle, vous sérialisez ou aplatissez sa structure pour l’utiliser sur le Web. Attention : pickle n’est pas intrinsèquement sécurisé ; soyez donc prudent si l’on vous demande de « désérialiser avec pickle » un fichier. Un fichier sérialisé avec pickle porte le suffixe `.pkl`.

## Exercice – nettoyer vos données

Dans cette leçon, vous utiliserez les données de 80 000 observations d’OVNI, recueillies par le [NUFORC](https://nuforc.org) (National UFO Reporting Center). Ces données contiennent des descriptions intéressantes d’observations d’OVNI, par exemple :

- **Description longue (exemple).** « Un homme émerge d’un faisceau lumineux qui éclaire un champ herbeux la nuit et court vers le parking de Texas Instruments ».
- **Description courte (exemple).** « les lumières nous ont poursuivis ».

Le fichier [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) contient des colonnes concernant les `city`, `state` et `country` le lieu de l’observation, l’ `shape` et les `latitude` et `longitude`.

Dans le [notebook](notebook.ipynb) vierge fourni avec cette leçon :

1. importez `pandas`, `matplotlib`et `numpy` comme dans les leçons précédentes, puis importez le fichier de données sur les OVNI. Vous pouvez examiner un échantillon du jeu de données :

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Convertissez les données sur les OVNI en un petit DataFrame avec de nouveaux noms de colonnes. Vérifiez les valeurs uniques du champ `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Vous pouvez maintenant réduire la quantité de données à traiter en supprimant les valeurs nulles et en n’important que les observations d’une durée comprise entre 1 et 60 secondes :

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importez la bibliothèque `LabelEncoder` de Scikit-learn pour convertir les valeurs textuelles des pays en nombres :

    ✅ LabelEncoder encode les données par ordre alphabétique

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Vos données devraient ressembler à ceci :

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Exercice – créer votre modèle

Vous pouvez maintenant vous préparer à entraîner un modèle en répartissant les données entre les groupes d’entraînement et de test.

1. Sélectionnez les trois caractéristiques sur lesquelles vous souhaitez entraîner le modèle pour former votre vecteur X ; le vecteur y sera `Country`. Vous devez pouvoir saisir `Seconds`, `Latitude` et `Longitude` pour obtenir l’identifiant d’un pays.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Entraînez votre modèle avec la régression logistique :

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

La précision n’est pas mauvaise **(environ 95 %)**, ce qui n’est pas surprenant, puisque `Country` et `Latitude/Longitude` sont corrélés.

Le modèle que vous avez créé n’est pas très révolutionnaire : vous devriez pouvoir déduire un `Country` à partir de son `Latitude` et de son `Longitude`, mais c’est un bon exercice pour essayer d’entraîner un modèle à partir de données brutes que vous avez nettoyées et exportées, puis d’utiliser ce modèle dans une application Web.

## Exercice – « sérialiser avec pickle » votre modèle

Maintenant, il est temps de _sérialiser avec pickle_ votre modèle! Cela se fait en quelques lignes de code. Une fois qu’il est _sérialisé avec pickle_, chargez votre modèle sérialisé avec pickle et testez-le avec un tableau de données d’exemple contenant des valeurs pour la durée en secondes, la latitude et la longitude,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Le modèle renvoie **'3'**, qui est le code pays du Royaume-Uni. Étonnant 👽! 👽

Ne chargez qu’un fichier pickle que vous avez créé vous-même ou obtenu d’une source fiable : le chargement d’un fichier pickle peut exécuter du code Python. Entraînez et enregistrez le modèle dans le même environnement Python que celui utilisé avec Flask, afin que les versions des bibliothèques correspondent.

> **Gardez ceci comme démonstration locale à des fins d’apprentissage.** L’application définit `debug=False`, mais le serveur de développement intégré de Flask est destiné à la pratique en local, et non à la production. Ne l’exposez pas comme service public ; pour le déploiement, suivez les [consignes de Flask pour la production](https://flask.palletsprojects.com/en/stable/deploying/).

## Exercice – créer une application Flask

Vous pouvez maintenant créer une application Flask qui appelle votre modèle et renvoie des résultats similaires, mais de façon plus agréable à regarder.

1. Commencez par créer un dossier nommé **web-app** à côté du fichier _notebook.ipynb_ où se trouve votre fichier _ufo-model.pkl_ .

1. Dans ce dossier, créez trois autres dossiers : **static**, avec un dossier **css** à l’intérieur, et **templates**. Vous devriez maintenant avoir les fichiers et répertoires suivants :

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Consultez le dossier de solution pour voir l’application terminée

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Le premier fichier à créer dans le dossier _web-app_ est le fichier **requirements.txt** . Comme _package.json_ dans une application JavaScript, ce fichier répertorie les dépendances nécessaires à l’application. Dans **requirements.txt** ajoutez les lignes suivantes :

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Exécutez maintenant ce fichier en accédant au dossier _web-app_:

    ```bash
    cd web-app
    ```

1. Dans votre terminal, saisissez `pip install`pour installer les bibliothèques répertoriées dans _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Vous êtes maintenant prêt à créer trois autres fichiers pour terminer l’application :

    1. Créez **app.py** à la racine.
    2. Créez **index.html** dans le répertoire _templates_ .
    3. Créez **styles.css** dans le répertoire _static/css_ .

1. Complétez le fichier _styles.css_ en ajoutant quelques styles :

    ```css
    body {
    	width: 100%;
    	height: 100%;
    	font-family: 'Helvetica';
    	background: black;
    	color: #fff;
    	text-align: center;
    	letter-spacing: 1.4px;
    	font-size: 30px;
    }
    
    input {
    	min-width: 150px;
    }
    
    .grid {
    	width: 300px;
    	border: 1px solid #2d2d2d;
    	display: grid;
    	justify-content: center;
    	margin: 20px auto;
    }
    
    .box {
    	color: #fff;
    	background: #2d2d2d;
    	padding: 12px;
    	display: inline-block;
    }
    ```

1. Ensuite, complétez le fichier _index.html_ :

    ```html
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>🛸 UFO Appearance Prediction! 👽</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='css/styles.css') }}">
      </head>
    
      <body>
        <div class="grid">
    
          <div class="box">
    
            <p>According to the number of seconds, latitude and longitude, which country is likely to have reported seeing a UFO?</p>
    
            <form action="{{ url_for('predict')}}" method="post">
              <input type="number" name="seconds" placeholder="Seconds" required="required" min="1" max="60" step="any" />
              <input type="number" name="latitude" placeholder="Latitude" required="required" min="-90" max="90" step="any" />
              <input type="number" name="longitude" placeholder="Longitude" required="required" min="-180" max="180" step="any" />
              <button type="submit" class="btn">Predict country where the UFO is seen</button>
            </form>
    
            <p>{{ prediction_text }}</p>
    
          </div>
    
        </div>
    
      </body>
    </html>
    ```

    Examinez le système de modèles dans ce fichier. Remarquez la syntaxe « moustache » autour des variables fournies par l’application, comme le texte de prédiction : `{{}}`. Il y a également un formulaire qui envoie une prédiction à la route `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Dans `app.py` ajoutez :

    ```python
    import math
    import pickle
    from pathlib import Path
    
    import pandas as pd
    from flask import Flask, request, render_template

    app = Flask(__name__)
    
    model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run notebook.ipynb in the directory "
            "above web-app to train and save your own model before starting the app."
        )
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    
    
    @app.route("/")
    def home():
        return render_template("index.html")
    
    
    @app.route("/predict", methods=["POST"])
    def predict():
        fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
        error = (
            "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
            "latitude (-90 to 90), and longitude (-180 to 180)."
        )
        if set(request.form) != set(fields) or any(
            len(request.form.getlist(field)) != 1 for field in fields
        ):
            return render_template("index.html", prediction_text=error), 400

        features = []
        for field, (minimum, maximum) in fields.items():
            try:
                value = float(request.form[field])
            except ValueError:
                return render_template("index.html", prediction_text=error), 400
            if not math.isfinite(value) or not minimum <= value <= maximum:
                return render_template("index.html", prediction_text=error), 400
            features.append(value)

        final_features = pd.DataFrame(
            [features], columns=["Seconds", "Latitude", "Longitude"]
        )
        prediction = model.predict(final_features)
    
        output = prediction[0]
    
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
        return render_template(
            "index.html", prediction_text="Likely country: {}".format(countries[output])
        )
    
    
    if __name__ == "__main__":
        app.run(debug=False)
    ```

    > 💡 Conseil : laissez le mode débogage désactivé pour cet exemple. Le serveur intégré de Flask est destiné à l’apprentissage en local, pas à l’hébergement en production.

Si vous exécutez `python app.py` ou `python3 app.py` – votre serveur Web démarre localement et vous pouvez remplir un court formulaire pour obtenir une réponse à votre question brûlante : où des OVNI ont-ils été observés ?!

Avant cela, examinez les différentes parties de `app.py`:

1. Tout d’abord, les dépendances sont chargées et l’application démarre.
1. Ensuite, le modèle est importé.
1. Puis, index.html est affiché sur la route d’accueil.

Sur la route `/predict` , plusieurs choses se produisent lorsque le formulaire est envoyé :

1. L’application vérifie que le formulaire contient exactement une valeur pour chaque champ nommé. La durée doit être comprise entre 1 et 60 secondes, comme dans les données d’entraînement ; la latitude doit être comprise entre -90 et 90 degrés, et la longitude entre -180 et 180 degrés. Les valeurs décimales sont acceptées. En cas de valeurs manquantes, supplémentaires, répétées, non numériques, non finies ou hors plage, le formulaire est renvoyé avec une explication et le statut HTTP `400` (requête incorrecte).
1. Les valeurs valides sont placées dans un DataFrame d’une seule ligne, avec les mêmes noms et le même ordre de colonnes que dans les données d’entraînement : `Seconds`, `Latitude`, `Longitude`. L’ordre des champs soumis dans le formulaire ne change pas la signification des caractéristiques.
2. Les pays que nous voulons afficher sont de nouveau convertis en texte lisible à partir du code de pays prédit, puis cette valeur est renvoyée à index.html pour être affichée dans le modèle.

Utiliser un modèle de cette façon, avec Flask et un modèle sérialisé avec pickle, est relativement simple. Le plus difficile est de comprendre la forme que doivent avoir les données envoyées au modèle pour obtenir une prédiction. Tout dépend de la façon dont le modèle a été entraîné. Pour celui-ci, il faut fournir trois points de données afin d’obtenir une prédiction.

Pour vérifier l’exemple terminé, exécutez `python -m unittest discover -s solution/web-app -p test_app.py -v` depuis le répertoire de cette leçon. Les tests exécutent les cellules Python du notebook de solution dans une copie temporaire, génèrent leur propre modèle et vérifient les prédictions valides, l’ordre des champs, les entrées non valides, l’emplacement du modèle et le paramètre de débogage. Ils n’écrasent ni votre modèle ni le notebook.

Dans un contexte professionnel, vous pouvez voir combien une bonne communication est nécessaire entre les personnes qui entraînent le modèle et celles qui l’utilisent dans une application Web ou mobile. Dans notre cas, il n’y a qu’une seule personne : vous!

---

## 🚀 Défi

Au lieu de travailler dans un notebook et d’importer le modèle dans l’application Flask, vous pourriez entraîner le modèle directement dans l’application Flask! Essayez de convertir votre code Python dans le notebook, peut-être après le nettoyage de vos données, afin d’entraîner le modèle depuis l’application sur une route appelée `train`. Quels sont les avantages et les inconvénients de cette méthode ?

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Révision et travail personnel

Il existe de nombreuses façons de créer une application web qui exploite des modèles de ML. Dressez une liste des façons dont vous pourriez utiliser JavaScript ou Python pour créer une application web tirant parti de l’apprentissage automatique. Réfléchissez à l’architecture : le modèle doit-il rester dans l’application ou être hébergé dans le cloud ? Dans ce dernier cas, comment y accéderiez-vous ? Élaborez un schéma architectural pour une solution web appliquée au ML.

## Devoir

[Essayez un autre modèle](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->