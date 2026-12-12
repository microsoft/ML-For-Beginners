# Créer une application Web de recommandation de cuisines

Dans cette leçon, vous allez créer un modèle de classification à l’aide de certaines techniques apprises dans les leçons précédentes et du délicieux jeu de données sur les cuisines utilisé tout au long de cette série. En outre, vous allez créer une petite application Web utilisant un modèle enregistré, grâce à l’environnement d’exécution Web d’Onnx.

L’une des applications pratiques les plus utiles de l’apprentissage automatique consiste à créer des systèmes de recommandation, et vous pouvez aujourd’hui faire un premier pas dans cette direction!

[![Présentation de cette application Web](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Cliquez sur l’image ci-dessus pour regarder une vidéo : Jen Looper crée une application Web à partir de données classées sur les cuisines

## [Quiz avant le cours](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Dans cette leçon, vous apprendrez :

- À créer un modèle et à l’enregistrer au format Onnx
- À utiliser Netron pour examiner le modèle
- À utiliser votre modèle dans une application Web pour effectuer des inférences

## Créer votre modèle

La création de systèmes d’apprentissage automatique appliqué est essentielle pour tirer parti de ces technologies dans les systèmes de votre entreprise. Vous pouvez utiliser des modèles dans vos applications Web (et ainsi les utiliser hors ligne si nécessaire) en utilisant Onnx.

Dans une [leçon précédente](../../3-Web-App/1-Web-App/README.md), vous avez créé un modèle de régression sur les observations d’OVNI, l’avez « sérialisé » et utilisé dans une application Flask. Cette architecture est très utile à connaître, mais il s’agit d’une application Python à pile complète, et vos besoins peuvent nécessiter l’utilisation d’une application JavaScript. 

Dans cette leçon, vous pouvez créer un système d’inférence de base fondé sur JavaScript. Toutefois, vous devez d’abord entraîner un modèle et le convertir pour pouvoir l’utiliser avec Onnx.

## Exercice : entraîner un modèle de classification

Tout d’abord, entraînez un modèle de classification à l’aide du jeu de données nettoyé sur les cuisines que nous avons utilisé. 

1. Commencez par importer les bibliothèques utiles :

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Vous avez besoin de '[skl2onnx](https://onnx.ai/sklearn-onnx/)' pour convertir votre modèle Scikit-learn au format Onnx.

1. Ensuite, traitez vos données comme dans les leçons précédentes, en lisant un fichier CSV à l’aide de `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Supprimez les deux premières colonnes inutiles et enregistrez les données restantes sous le nom « X » :

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Enregistrez les étiquettes sous le nom « y » :

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Lancer l’entraînement

Nous allons utiliser la bibliothèque « SVC », qui offre une bonne précision.

1. Importez les bibliothèques Scikit-learn appropriées :

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Séparez les jeux d’entraînement et de test en préservant les proportions des classes, puis équilibrez uniquement le jeu d’entraînement :

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Appliquer SMOTE avant la séparation peut entraîner une fuite d’informations et gonfler les scores d’évaluation. Laissez le jeu de test inchangé : il ne doit contenir que des recettes originales, avec leur répartition naturelle des classes.

1. Créez un modèle de classification SVC comme dans la leçon précédente :

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Maintenant, testez votre modèle en appelant `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Affichez un rapport de classification pour vérifier la qualité du modèle :

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Voici un exemple de rapport obtenu sur les recettes originales du jeu de test (les résultats peuvent varier selon les versions des bibliothèques):

    ```output
                    precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

### Convertir votre modèle au format Onnx

Veillez à effectuer la conversion avec le bon nombre de tenseurs. Ce jeu de données contient 380 ingrédients répertoriés, vous devez donc indiquer ce nombre dans `FloatTensorType`:

1. Effectuez la conversion en utilisant un nombre de tenseurs de 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Créez le fichier onx et enregistrez-le sous forme de fichier **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Notez que vous pouvez transmettre [des options](https://onnx.ai/sklearn-onnx/parameterized.html) dans votre script de conversion. Dans ce cas, nous avons défini « nocl » sur True et « zipmap » sur False. Comme il s’agit d’un modèle de classification, vous pouvez choisir de supprimer ZipMap, qui génère une liste de dictionnaires (ce n’est pas nécessaire). `nocl` indique que les informations sur les classes sont incluses dans le modèle. Réduisez la taille de votre modèle en définissant `nocl` sur « True ». 

L’exécution de l’ensemble du notebook va maintenant créer un modèle Onnx et l’enregistrer dans ce dossier.

## Afficher votre modèle

Les modèles Onnx ne sont pas très faciles à visualiser dans Visual Studio Code, mais il existe un excellent logiciel gratuit utilisé par de nombreux chercheurs pour visualiser le modèle et vérifier qu’il a été correctement créé. Téléchargez [Netron](https://github.com/lutzroeder/Netron) et ouvrez votre fichier model.onnx. Vous pouvez visualiser votre modèle simple, avec ses 380 entrées et son classificateur :

![Visualisation Netron](../../../../translated_images/fr/netron.a05f39410211915e.webp)

Netron est un outil pratique pour afficher vos modèles.

Vous êtes maintenant prêt à utiliser ce modèle pratique dans une application Web. Créons une application qui vous sera utile lorsque vous regarderez dans votre réfrigérateur et chercherez quelle combinaison d’ingrédients restants utiliser pour préparer une cuisine donnée, selon les indications de votre modèle.

## Créer une application Web de recommandation

Vous pouvez utiliser votre modèle directement dans une application Web. Cette architecture vous permet également de l’exécuter localement, et même hors ligne si nécessaire. Commencez par créer un `index.html` fichier dans le même dossier que celui où vous avez enregistré votre `model.onnx` fichier.

1. Dans ce fichier _index.html_, ajoutez le balisage suivant :

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. Ensuite, dans les `body` balises, ajoutez un peu de balisage pour afficher une liste de cases à cocher correspondant à certains ingrédients :

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    Notez que chaque case à cocher possède une valeur. Celle-ci correspond à l’index de l’ingrédient dans le jeu de données. Par exemple, dans cette liste alphabétique, la pomme occupe la cinquième colonne ; sa valeur est donc « 4 », puisque le comptage commence à 0. Vous pouvez consulter la [feuille de calcul des ingrédients](../../../../4-Classification/data/ingredient_indexes.csv) pour trouver l’index d’un ingrédient donné.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Tout d’abord, importez le [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime permet d’exécuter vos modèles Onnx sur une vaste gamme de plateformes matérielles, avec des optimisations et une API dédiée.

1. Une fois l’environnement d’exécution en place, vous pouvez l’appeler :

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

Ce code effectue plusieurs opérations :

1. Vous avez créé un tableau de 380 valeurs possibles (1 ou 0) à définir et à transmettre au modèle pour l’inférence, selon que la case correspondant à un ingrédient est cochée ou non.
2. Vous avez créé un tableau de cases à cocher ainsi qu’un moyen de déterminer si elles sont cochées dans une `init` fonction appelée au démarrage de l’application. Lorsqu’une case est cochée, le `ingredients` tableau est modifié pour refléter l’ingrédient sélectionné.
3. Vous avez créé une `testCheckboxes` fonction qui vérifie si une case est cochée.
4. Vous utilisez la `startInference` fonction lorsque l’on clique sur le bouton et, si une case est cochée, vous lancez l’inférence.
5. La procédure d’inférence comprend les étapes suivantes :
   1. Configurer le chargement asynchrone du modèle
   2. Créer une structure Tensor à transmettre au modèle
   3. Créer des « feeds » correspondant à l’ `float_input` entrée que vous avez définie lors de l’entraînement de votre modèle (vous pouvez utiliser Netron pour vérifier ce nom)
   4. Transmettre ces « feeds » au modèle et attendre une réponse

## Tester votre application

Ouvrez une session de terminal dans Visual Studio Code, dans le dossier où se trouve votre fichier index.html. Vérifiez que vous avez installé [http-server](https://www.npmjs.com/package/http-server) globalement, puis saisissez `http-server` à l’invite de commandes. Une page localhost devrait s’ouvrir et vous permettre de voir votre application Web. Vérifiez quelle cuisine est recommandée en fonction de différents ingrédients :

![Application Web pour les ingrédients](../../../../translated_images/fr/web-app.4c76450cabe20036.webp)

Félicitations, vous avez créé une application Web de « recommandation » avec quelques champs. Prenez le temps de développer ce système!
## 🚀Défi

Votre application Web est très sommaire ; continuez à la développer en utilisant les ingrédients et leurs index provenant des [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) données. Quelles combinaisons de saveurs permettent de créer un plat national donné ?

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Révision et autoformation

Cette leçon n’a fait qu’évoquer l’utilité de créer un système de recommandation d’ingrédients pour les plats, mais ce domaine des applications d’apprentissage automatique regorge d’exemples. Pour en savoir plus sur la création de ces systèmes, lisez les ressources suivantes :

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Devoir 

[Créer un nouveau système de recommandation](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->