# Build wan Cuisine Recommender Web App

For dis lesson, you go build classification model using some techniques wey you don learn for previous lessons and the tasty cuisine dataset wey we don use throughout dis series. Plus, you go build small web app wey go use saved model, with help from Onnx web runtime.

One of the most useful practical ways to use machine learning na to build recommendation systems, and today you fit take the first step for dat direction!

[![Here be dis web app](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Click the image wey dey up to watch video: Jen Looper dey build web app wey dey use classified cuisine data

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/25)

For dis lesson, you go learn:

- How to build model and save am as Onnx model
- How to use Netron to inspect the model
- How to use your model for web app to make inference

## Build your model

To build applied ML systems na important part of how to use these technologies for your business systems. You fit use models inside your web applications (and so use dem offline if you need) by using Onnx.

For one [previous lesson](../../3-Web-App/1-Web-App/README.md), you build Regression model about UFO sightings, "pickled" am, and use am for Flask app. Dis kind architecture dey useful to know well, but na full-stack Python app, and wetin you need fit include using JavaScript application. 

For dis lesson, you fit build basic system wey JavaScript dey power to make inference. But first, you need train model and convert am make e work with Onnx.

## Exercise - train classification model

First, train classification model using the cleaned cuisines dataset wey we use. 

1. Start by importing useful libraries:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    You need '[skl2onnx](https://onnx.ai/sklearn-onnx/)' to help convert your Scikit-learn model to Onnx format.

1. Next, work with your data the same way you do for previous lessons, by reading CSV file with `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Comot the first two columns wey you no need and save the rest of the data as 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Save the labels as 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Start the training process

We go use the 'SVC' library wey get good accuracy.

1. Import the correct libraries from Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Separate the training and test sets, keep the class proportions the same, then balance only the training set:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    If you apply SMOTE before splitting, information fit leak and make evaluation scores look higher than they be. Leave the test set as e be: e suppose get only original recipes with their natural class distribution.

1. Build SVC Classification model the same way you do for the previous lesson:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Now, test your model by calling `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Print classification report to check the model quality:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Na dis one example report for the original test recipes (results fit change depending on library versions):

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

### Convert your model to Onnx

Make sure say you do the conversion with the correct Tensor number. Dis dataset get 380 ingredients listed, so you need write that number inside `FloatTensorType`:

1. Convert am with Tensor number of 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Create the onx and save am as file **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Note, you fit pass [options](https://onnx.ai/sklearn-onnx/parameterized.html) inside your conversion script. For dis case, we set 'nocl' to True and 'zipmap' to False. Since dis na classification model, you fit remove ZipMap wey dey produce list of dictionaries (no need). `nocl` e mean say class information dey included inside the model. Make your model smaller by setting `nocl` to 'True'. 

If you run the whole notebook now, e go build Onnx model and save am for dis folder.

## View your model

Onnx models no dey show well inside Visual Studio Code, but one very good free software wey plenty researchers dey use fit show the model so dem fit make sure say dem build am well. Download [Netron](https://github.com/lutzroeder/Netron) and open your model.onnx file. You fit see your simple model for display, with the 380 inputs and classifier listed:

![Netron display](../../../../translated_images/pcm/netron.a05f39410211915e.webp)

Netron na useful tool to view your models.

Now you ready to use dis fine model for web app. Make we build app wey go help you when you check your fridge and try figure out which combination of your leftover ingredients you fit use cook one cuisine, as your model determine am.

## Build recommender web application

You fit use your model directly for web app. Dis architecture still allow you run am locally and even offline if you need. Start by creating one `index.html` file for the same folder where you save your `model.onnx` file.

1. Inside dis file _index.html_, add dis markup:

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

1. Now, as you dey work inside the `body` tags, add small markup to show list of checkboxes wey represent some ingredients:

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

    Notice say each checkbox get value. Dis value show the index wey the ingredient get according to the dataset. For example, Apple for dis alphabetic list dey the fifth column, so e get value '4' because we start counting from 0. You fit check the [ingredients spreadsheet](../../../../4-Classification/data/ingredient_indexes.csv) to find the index of any ingredient.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. First, import the [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime dey make am possible to run your Onnx models across plenty hardware platforms, with optimizations and API wey you fit use.

1. Once you don set up the Runtime, you fit call am:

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

For dis code, some things dey happen:

1. You create array of 380 possible values (1 or 0) wey go set and send to the model for inference, depending on whether person check ingredient checkbox.
2. You create array of checkboxes and way to know whether dem don check any inside an `init` function wey dey run when the application start. When dem check checkbox, the `ingredients` array dey change to show the ingredient wey dem choose.
3. You create one `testCheckboxes` function wey dey check whether person don check any checkbox.
4. You use `startInference` function when person press the button and, if dem don check any checkbox, you start inference.
5. The inference process include:
   1. Set up asynchronous loading of the model
   2. Create Tensor structure to send to the model
   3. Create 'feeds' wey show the `float_input` input wey you create when you train your model (you fit use Netron to confirm the name)
   4. Send these 'feeds' to the model and wait for response

## Test your application

Open terminal session for Visual Studio Code inside the folder wey get your index.html file. Make sure say you don [http-server](https://www.npmjs.com/package/http-server) install am globally, then type `http-server` for the prompt. Localhost suppose open and you go fit see your web app. Check which cuisine e recommend based on different ingredients:

![ingredient web app](../../../../translated_images/pcm/web-app.4c76450cabe20036.webp)

Congratulations, you don create 'recommendation' web app with small number of fields. Take time build out dis system!
## 🚀Challenge

Your web app still basic well-well, so continue to build am out using ingredients and their indexes from the [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) data. Which flavor combinations fit work to make one particular national dish?

## [Quiz after lesson](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Review and Self Study

Dis lesson only touch small on how useful e be to create recommendation system for food ingredients, but this area of ML applications get plenty examples. Read more about how people dey build these systems:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Assignment 

[Build new recommender](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->