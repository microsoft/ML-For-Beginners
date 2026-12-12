# Zbuduj internetową aplikację rekomendującą dania

W tej lekcji zbudujesz model klasyfikacyjny, korzystając z technik poznanych na wcześniejszych lekcjach oraz pysznego zbioru danych o kuchniach, używanego w całej tej serii. Ponadto zbudujesz niewielką aplikację internetową korzystającą z zapisanego modelu przy użyciu środowiska uruchomieniowego Onnx dla przeglądarek.

Jednym z najbardziej przydatnych praktycznych zastosowań uczenia maszynowego jest tworzenie systemów rekomendacyjnych, a dziś możesz zrobić pierwszy krok w tym kierunku!

[![Prezentacja tej aplikacji internetowej](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: Jen Looper tworzy aplikację internetową na podstawie sklasyfikowanych danych o kuchniach

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Podczas tej lekcji dowiesz się:

- Jak zbudować model i zapisać go w formacie Onnx
- Jak używać Netron do sprawdzania modelu
- Jak używać modelu do wnioskowania w aplikacji internetowej

## Zbuduj swój model

Tworzenie systemów uczenia maszynowego do zastosowań praktycznych jest ważną częścią wykorzystywania tych technologii w systemach biznesowych. Możesz używać modeli w swoich aplikacjach internetowych (i dzięki temu, w razie potrzeby, korzystać z nich w trybie offline) za pomocą Onnx.

W [poprzedniej lekcji](../../3-Web-App/1-Web-App/README.md)zbudowałeś model regresji dotyczący obserwacji UFO, „zakonserwowałeś” go i użyłeś w aplikacji Flask. Ta architektura jest bardzo przydatna, ale wymaga stworzenia pełnej aplikacji w Pythonie, a Twoje wymagania mogą obejmować użycie aplikacji JavaScript. 

Podczas tej lekcji możesz zbudować prosty system wnioskowania oparty na JavaScript. Najpierw jednak musisz wytrenować model i przekonwertować go do użycia z Onnx.

## Ćwiczenie — trenowanie modelu klasyfikacyjnego

Najpierw wytrenuj model klasyfikacyjny, korzystając z oczyszczonego zbioru danych o kuchniach, którego używaliśmy wcześniej. 

1. Zacznij od zaimportowania przydatnych bibliotek:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Potrzebujesz '[skl2onnx](https://onnx.ai/sklearn-onnx/)' do konwersji modelu Scikit-learn do formatu Onnx.

1. Następnie przetwórz dane tak samo jak na wcześniejszych lekcjach, wczytując plik CSV za pomocą `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Usuń dwie pierwsze, niepotrzebne kolumny i zapisz pozostałe dane jako „X”:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Zapisz etykiety jako „y”:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Rozpocznij procedurę trenowania

Użyjemy biblioteki „SVC”, która zapewnia dobrą dokładność.

1. Zaimportuj odpowiednie biblioteki z Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Podziel dane na zbiory treningowy i testowy, zachowując proporcje klas, a następnie zrównoważ wyłącznie zbiór treningowy:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Zastosowanie SMOTE przed podziałem może spowodować wyciek informacji i zawyżyć wyniki oceny. Pozostaw zbiór testowy bez zmian: powinien zawierać wyłącznie oryginalne przepisy z ich naturalnym rozkładem klas.

1. Zbuduj model klasyfikacyjny SVC tak jak na poprzedniej lekcji:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Teraz przetestuj model, wywołując `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Wyświetl raport klasyfikacji, aby sprawdzić jakość modelu:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Oto przykładowy raport dotyczący oryginalnych przepisów ze zbioru testowego (wyniki mogą się różnić w zależności od wersji bibliotek):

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

### Przekonwertuj model do formatu Onnx

Pamiętaj o konwersji z użyciem odpowiedniego numeru tensora. Ten zbiór danych zawiera 380 składników, więc musisz podać tę liczbę w `FloatTensorType`:

1. Konwertuj, używając numeru tensora 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Utwórz plik onx i zapisz go jako **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Pamiętaj, że możesz przekazać [opcje](https://onnx.ai/sklearn-onnx/parameterized.html) w skrypcie konwersji. W tym przypadku ustawiliśmy „nocl” na True, a „zipmap” na False. Ponieważ jest to model klasyfikacyjny, możesz usunąć ZipMap, który tworzy listę słowników (co nie jest konieczne). `nocl` odnosi się do dołączenia informacji o klasie do modelu. Zmniejsz rozmiar modelu, ustawiając `nocl` na „True”. 

Uruchomienie całego notatnika utworzy teraz model Onnx i zapisze go w tym folderze.

## Wyświetl swój model

Modele Onnx nie są zbyt dobrze widoczne w Visual Studio Code, ale istnieje bardzo dobry, bezpłatny program, którego wielu badaczy używa do wizualizacji modeli i sprawdzania, czy zostały poprawnie utworzone. Pobierz [Netron](https://github.com/lutzroeder/Netron) i otwórz plik model.onnx. Zobaczysz wizualizację prostego modelu z 380 wejściami i klasyfikatorem:

![Wizualizacja w Netron](../../../../translated_images/pl/netron.a05f39410211915e.webp)

Netron to przydatne narzędzie do przeglądania modeli.

Teraz możesz użyć tego poręcznego modelu w aplikacji internetowej. Zbudujmy aplikację, która przyda się, gdy zajrzysz do lodówki i spróbujesz ustalić, jaką kuchnię możesz przyrządzić z pozostałych składników — zgodnie z przewidywaniem modelu.

## Zbuduj internetową aplikację rekomendującą

Możesz używać modelu bezpośrednio w aplikacji internetowej. Ta architektura pozwala również uruchamiać go lokalnie, a w razie potrzeby nawet w trybie offline. Zacznij od utworzenia `index.html` pliku w tym samym folderze, w którym zapisano `model.onnx` plik.

1. W tym pliku _index.html_, dodaj następujący kod znaczników:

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

1. Teraz, wewnątrz `body` tagów, dodaj niewielki fragment kodu znaczników, który wyświetli listę pól wyboru odpowiadających niektórym składnikom:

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

    Zwróć uwagę, że każdemu polu wyboru przypisano wartość. Odpowiada ona indeksowi składnika w zbiorze danych. Na przykład jabłko, które na tej alfabetycznej liście znajduje się w piątej kolumnie, ma wartość „4”, ponieważ liczenie zaczynamy od 0. Indeks danego składnika możesz sprawdzić w [arkuszu kalkulacyjnym ze składnikami](../../../../4-Classification/data/ingredient_indexes.csv) .

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Najpierw zaimportuj [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime umożliwia uruchamianie modeli Onnx na wielu platformach sprzętowych, zapewniając optymalizacje i interfejs API do ich obsługi.

1. Po skonfigurowaniu środowiska uruchomieniowego możesz je wywołać:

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

W tym kodzie dzieje się kilka rzeczy:

1. Utworzono tablicę 380 możliwych wartości (1 lub 0) do ustawienia i przekazania do modelu w celu wnioskowania, zależnie od tego, czy pole wyboru danego składnika jest zaznaczone.
2. Utworzono tablicę pól wyboru oraz sposób sprawdzania, czy zostały zaznaczone, za pomocą `init` funkcji wywoływanej podczas uruchamiania aplikacji. Gdy pole wyboru zostanie zaznaczone, tablica `ingredients` jest modyfikowana tak, aby uwzględniała wybrany składnik.
3. Utworzono `testCheckboxes` funkcję sprawdzającą, czy zaznaczono którekolwiek pole wyboru.
4. Używasz `startInference` funkcji po naciśnięciu przycisku; jeśli zaznaczono jakiekolwiek pole wyboru, rozpoczyna się wnioskowanie.
5. Procedura wnioskowania obejmuje:
   1. Asynchroniczne wczytanie modelu
   2. Utworzenie struktury Tensor do przekazania modelowi
   3. Utworzenie „feeds” odpowiadających `float_input` wejściu utworzonemu podczas trenowania modelu (możesz sprawdzić tę nazwę w Netron)
   4. Przekazanie tych „feeds” do modelu i oczekiwanie na odpowiedź

## Przetestuj aplikację

Otwórz terminal w Visual Studio Code w folderze, w którym znajduje się plik index.html. Upewnij się, że masz zainstalowany [http-server](https://www.npmjs.com/package/http-server) globalnie, i wpisz `http-server` w wierszu poleceń. Powinien otworzyć się adres localhost, pod którym możesz zobaczyć aplikację internetową. Sprawdź, jaka kuchnia jest rekomendowana dla różnych składników:

![Aplikacja internetowa do doboru składników](../../../../translated_images/pl/web-app.4c76450cabe20036.webp)

Gratulacje, udało Ci się utworzyć aplikację internetową do „rekomendacji” z kilkoma polami. Poświęć trochę czasu na rozbudowanie tego systemu!
## 🚀 Wyzwanie

Twoja aplikacja internetowa jest bardzo prosta, więc rozbuduj ją, dodając składniki i ich indeksy z [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) . Jakie połączenia smaków sprawdzają się w konkretnych daniach narodowych?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Powtórka i samodzielna nauka

Ta lekcja tylko pokrótce omawia przydatność systemów rekomendujących składniki potraw, ale ten obszar zastosowań uczenia maszynowego obfituje w przykłady. Przeczytaj więcej o tym, jak buduje się takie systemy:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Zadanie 

[Zbuduj nowy system rekomendacji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->