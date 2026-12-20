# Направите веб-апликацију за препоручивање кухиња

У овој лекцији ћете направити класификациони модел користећи неке од техника које сте научили у претходним лекцијама и укусан скуп података о кухињама који се користи у читавој овој серији. Поред тога, направићете малу веб-апликацију која користи сачувани модел, ослањајући се на Onnx-ово веб-окружење за извршавање.

Једна од најкориснијих практичних примена машинског учења јесте прављење система за препоруке, а данас можете направити први корак у том правцу!

[![Представљамо ову веб-апликацију](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Кликните на слику изнад да бисте погледали видео: Џен Лупер прави веб-апликацију користећи класификоване податке о кухињама

## [Квиз пре лекције](https://ff-quizzes.netlify.app/en/ml/quiz/25)

У овој лекцији ћете научити:

- Како да направите модел и сачувате га као Onnx модел
- Како да користите Netron за преглед модела
- Како да користите модел у веб-апликацији за закључивање

## Направите свој модел

Прављење система машинског учења за практичну примену важан је део коришћења ових технологија у пословним системима. Можете користити моделе у својим веб-апликацијама (и тако их, по потреби, користити и ван мреже) помоћу Onnx-а.

У једној [претходној лекцији](../../3-Web-App/1-Web-App/README.md), направили сте регресиони модел о виђењима НЛО-а, „пикловали“ га и користили у Flask апликацији. Иако је корисно познавати ову архитектуру, реч је о апликацији са Python-ом у целом стеку, а ваши захтеви могу укључивати употребу JavaScript апликације. 

У овој лекцији можете направити основни систем за закључивање заснован на JavaScript-у. Међутим, најпре треба да обучите модел и конвертујете га за употребу са Onnx-ом.

## Вежба — обучите класификациони модел

Најпре обучите класификациони модел користећи очишћени скуп података о кухињама који смо користили. 

1. Почните увозом корисних библиотека:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Потребан вам је „[skl2onnx](https://onnx.ai/sklearn-onnx/)“ да бисте конвертовали Scikit-learn модел у Onnx формат.

1. Затим радите са подацима на исти начин као у претходним лекцијама, тако што ћете прочитати CSV датотеку користећи `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Уклоните прве две непотребне колоне и сачувајте преостале податке као „X“:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Сачувајте ознаке као „y“:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Започните поступак обучавања

Користићемо библиотеку „SVC“, која има добру прецизност.

1. Увезите одговарајуће библиотеке из Scikit-learn-а:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Раздвојте податке на скупове за обучавање и тестирање, уз очување пропорција класа, а затим уравнотежите само скуп за обучавање:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Примена SMOTE-а пре раздвајања може довести до цурења информација и вештачки повећати оцене евалуације. Оставите тестни скуп непромењеним: треба да садржи само оригиналне рецепте, са њиховом природном расподелом класа.

1. Направите SVC класификациони модел као у претходној лекцији:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Сада тестирајте модел, позивајући `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Одштампајте извештај о класификацији да бисте проверили квалитет модела:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Ево примера извештаја за оригиналне рецепте из тестног скупа (резултати се могу разликовати у зависности од верзија библиотека):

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

### Конвертујте модел у Onnx

Обавезно обавите конверзију са одговарајућим бројем елемената тензора. Овај скуп података садржи 380 наведених састојака, па тај број треба да наведете у `FloatTensorType`:

1. Конвертујте користећи број елемената тензора 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Направите onx и сачувајте га као датотеку **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Имајте на уму да можете проследити [опције](https://onnx.ai/sklearn-onnx/parameterized.html) у скрипти за конверзију. У овом случају проследили смо „nocl“ као True, а „zipmap“ као False. Пошто је ово класификациони модел, можете уклонити ZipMap, који прави листу речника (није потребно). `nocl` односи се на укључивање информација о класама у модел. Смањите величину модела тако што ћете поставити `nocl` на „True“. 

Покретањем целе бележнице сада ћете направити Onnx модел и сачувати га у овој фасцикли.

## Прегледајте свој модел

Onnx модели нису баш прегледни у Visual Studio Code-у, али постоји одличан бесплатан софтвер који многи истраживачи користе за визуелизацију модела и проверу да ли је правилно направљен. Преузмите [Netron](https://github.com/lutzroeder/Netron) и отворите датотеку model.onnx. Видећете визуелни приказ једноставног модела, са његових 380 улаза и наведеним класификатором:

![Netron-ов визуелни приказ](../../../../translated_images/sr/netron.a05f39410211915e.webp)

Netron је користан алат за преглед модела.

Сада сте спремни да употребите овај сјајни модел у веб-апликацији. Направимо апликацију која ће вам добро доћи када погледате шта имате у фрижидеру и покушате да утврдите коју комбинацију преосталих састојака можете употребити за припрему одређене кухиње, према предвиђању вашег модела.

## Направите веб-апликацију за препоруке

Можете директно да користите модел у веб-апликацији. Ова архитектура вам омогућава и да је покрећете локално, па чак и ван мреже ако је потребно. За почетак направите `index.html` датотеку у истој фасцикли у којој сте сачували датотеку `model.onnx` датотеку.

1. У овој датотеци _index.html_, додајте следећу ознаку:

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

1. Сада, унутар `body` ознака, додајте мало кода за приказ листе поља за потврду која представљају неке састојке:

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

    Приметите да свако поље за потврду има додељену вредност. Она представља индекс на ком се састојак налази у скупу података. На пример, јабука се у овом абецедном списку налази у петој колони, па је њена вредност „4“, јер бројање почињемо од 0. Можете погледати [табелу са састојцима](../../../../4-Classification/data/ingredient_indexes.csv) да бисте пронашли индекс одређеног састојка.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Најпре увезите [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime омогућава покретање Onnx модела на широком спектру хардверских платформи, уз оптимизације и API који можете да користите.

1. Када поставите Runtime, можете га позвати:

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

У овом коду се дешава неколико ствари:

1. Направили сте низ од 380 могућих вредности (1 или 0) које се постављају и шаљу моделу ради закључивања, у зависности од тога да ли је означено поље за потврду састојка.
2. Направили сте низ поља за потврду и начин да утврдите да ли су означена у `init` функцији која се позива када се апликација покрене. Када означите поље за потврду, `ingredients` низ се мења тако да одражава изабрани састојак.
3. Направили сте `testCheckboxes` функцију која проверава да ли је означено неко поље за потврду.
4. Користите `startInference` функцију када се притисне дугме и, ако је означено неко поље за потврду, покрећете закључивање.
5. Поступак закључивања обухвата:
   1. Подешавање асинхроног учитавања модела
   2. Прављење структуре Tensor-а која се шаље моделу
   3. Прављење „feeds“ који одражавају `float_input` улаз који сте направили током обучавања модела (можете користити Netron да проверите тај назив)
   4. Слање ових „feeds“ моделу и чекање на одговор

## Тестирајте апликацију

Отворите терминал у Visual Studio Code-у, у фасцикли у којој се налази датотека index.html. Проверите да ли имате [http-server](https://www.npmjs.com/package/http-server) глобално инсталиран, па унесите `http-server` у командну линију. Требало би да се отвори localhost, где можете да видите своју веб-апликацију. Проверите која се кухиња препоручује на основу различитих састојака:

![веб-апликација са састојцима](../../../../translated_images/sr/web-app.4c76450cabe20036.webp)

Честитамо, направили сте веб-апликацију за „препоруке“ са неколико поља. Одвојите мало времена да проширите овај систем!
## 🚀Изазов

Ваша веб-апликација је веома једноставна, па је проширите користећи састојке и њихове индексе из [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) података. Које комбинације укуса одговарају одређеном националном јелу?

## [Квиз после лекције](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Понављање и самостално учење

Иако се ова лекција само кратко осврнула на корисност прављења система за препоруку састојака за храну, ово је веома богато подручје примене машинског учења. Прочитајте још о томе како се ови системи праве:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Задатак 

[Направите нови систем за препоруке](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->