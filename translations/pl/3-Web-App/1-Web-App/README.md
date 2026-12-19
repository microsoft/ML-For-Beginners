# Zbuduj aplikację internetową korzystającą z modelu ML

W tej lekcji wytrenujesz model ML na zbiorze danych nie z tej ziemi: _obserwacjach UFO z ostatniego stulecia_, pochodzących z bazy danych NUFORC.

Dowiesz się:

- jak „spickle'ować” wytrenowany model
- jak użyć tego modelu w aplikacji Flask

Będziemy nadal korzystać z notatników do czyszczenia danych i trenowania modelu, ale możesz pójść o krok dalej i sprawdzić, jak używać modelu „w terenie”, czyli w aplikacji internetowej.

W tym celu musisz zbudować aplikację internetową z użyciem Flask.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Tworzenie aplikacji

Istnieje kilka sposobów tworzenia aplikacji internetowych korzystających z modeli uczenia maszynowego. Architektura Twojej aplikacji internetowej może mieć wpływ na sposób trenowania modelu. Wyobraź sobie, że pracujesz w firmie, w której zespół analityki danych wytrenował model, którego chcesz użyć w aplikacji.

### Kwestie do rozważenia

Musisz zadać sobie wiele pytań:

- **Czy jest to aplikacja internetowa, czy mobilna?** Jeśli tworzysz aplikację mobilną lub chcesz użyć modelu w kontekście IoT, możesz skorzystać z [TensorFlow Lite](https://www.tensorflow.org/lite/) i użyć modelu w aplikacji na Androida lub iOS.
- **Gdzie będzie się znajdować model?** W chmurze czy lokalnie?
- **Obsługa trybu offline.** Czy aplikacja musi działać w trybie offline?
- **Jakiej technologii użyto do trenowania modelu?** Wybrana technologia może mieć wpływ na potrzebne narzędzia.
    - **Używanie TensorFlow.** Jeśli na przykład trenujesz model za pomocą TensorFlow, ten ekosystem umożliwia konwersję modelu TensorFlow na potrzeby aplikacji internetowej za pomocą [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Używanie PyTorch.** Jeśli tworzysz model za pomocą biblioteki takiej jak [PyTorch](https://pytorch.org/), możesz wyeksportować go w formacie [ONNX](https://onnx.ai/) (Open Neural Network Exchange) do użycia w aplikacjach internetowych JavaScript korzystających z [Onnx Runtime](https://www.onnxruntime.ai/). Ta opcja zostanie omówiona w przyszłej lekcji dotyczącej modelu wytrenowanego za pomocą Scikit-learn.
    - **Używanie Lobe.ai lub Azure Custom Vision.** Jeśli korzystasz z usługi SaaS do uczenia maszynowego (Software as a Service) takiej jak [Lobe.ai](https://lobe.ai/) lub [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) do trenowania modelu, tego rodzaju oprogramowanie umożliwia eksportowanie modelu na wiele platform, w tym tworzenie niestandardowego interfejsu API, z którego aplikacja internetowa może korzystać w chmurze.

Możesz też zbudować kompletną aplikację internetową Flask, która będzie trenować model w przeglądarce. Można to również zrobić za pomocą TensorFlow.js w środowisku JavaScript.

Na potrzeby tej lekcji, ponieważ pracujemy z notatnikami opartymi na Pythonie, przyjrzyjmy się krokom niezbędnym do wyeksportowania wytrenowanego modelu z takiego notatnika do formatu, który może odczytać aplikacja internetowa napisana w Pythonie.

## Narzędzia

Do tego zadania potrzebujesz dwóch narzędzi: Flask i Pickle. Oba działają w Pythonie.

✅ Czym jest [Flask](https://palletsprojects.com/p/flask/)? Twórcy określają Flask jako „mikroframework”. Zapewnia on podstawowe funkcje frameworków internetowych, korzysta z Pythona i silnika szablonów do tworzenia stron internetowych. Zajrzyj do [tego modułu Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) i poćwicz tworzenie aplikacji za pomocą Flask.

✅ Czym jest [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 to moduł Pythona, który serializuje i deserializuje strukturę obiektów Pythona. Gdy „spickle'ujesz” model, serializujesz lub spłaszczasz jego strukturę, aby można go było użyć w internecie. Uważaj: pickle nie jest z natury bezpieczny, więc zachowaj ostrożność, gdy pojawi się prośba o „odpickle'owanie” pliku. Plik spickle'owany ma rozszerzenie `.pkl`.

## Ćwiczenie — wyczyść dane

W tej lekcji użyjesz danych z 80 000 obserwacji UFO zebranych przez [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Dane te zawierają interesujące opisy obserwacji UFO, na przykład:

- **Długi przykładowy opis.** „Mężczyzna wyłania się z promienia światła padającego na nocne, trawiaste pole i biegnie w stronę parkingu Texas Instruments”.
- **Krótki przykładowy opis.** „światła nas ścigały”.

Arkusz [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) zawiera kolumny dotyczące `city`, `state` oraz `country` miejsca obserwacji, `shape` obiektu `latitude` i `longitude`.

W pustym [notatniku](notebook.ipynb) dołączonym do tej lekcji:

1. zaimportuj `pandas`, `matplotlib`, a także `numpy` tak jak w poprzednich lekcjach, i zaimportuj arkusz kalkulacyjny ufos. Możesz obejrzeć przykładowy zbiór danych:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Przekształć dane ufos w niewielką ramkę danych z nowymi nazwami kolumn. Sprawdź unikatowe wartości w polu `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Teraz możesz ograniczyć ilość przetwarzanych danych, usuwając wartości null i importując tylko obserwacje trwające od 1 do 60 sekund:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Zaimportuj bibliotekę `LabelEncoder` Scikit-learn, aby przekształcić tekstowe wartości krajów na liczby:

    ✅ LabelEncoder koduje dane alfabetycznie

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Dane powinny wyglądać tak:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Ćwiczenie — zbuduj model

Teraz możesz przygotować się do trenowania modelu, dzieląc dane na zbiór treningowy i testowy.

1. Wybierz trzy cechy, na których chcesz trenować model, jako wektor X, a wektorem y będzie `Country`. Powinno być możliwe podanie `Seconds`, `Latitude` i `Longitude` oraz otrzymanie w odpowiedzi identyfikatora kraju.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Wytrenuj model za pomocą regresji logistycznej:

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

Dokładność jest całkiem dobra **(około 95%)**, co nie dziwi, ponieważ `Country` i `Latitude/Longitude` są ze sobą skorelowane.

Utworzony model nie jest szczególnie przełomowy, ponieważ powinno dać się wywnioskować `Country` na podstawie `Latitude` i `Longitude`, ale to dobre ćwiczenie: wytrenuj model na surowych danych, które zostały przez Ciebie wyczyszczone i wyeksportowane, a następnie użyj tego modelu w aplikacji internetowej.

## Ćwiczenie — „spickle'uj” model

Teraz czas _spickle'ować_ model.! Możesz to zrobić w kilku linijkach kodu. Gdy model zostanie _spickle'owany_, załaduj go i przetestuj na przykładowej tablicy danych zawierającej wartości czasu w sekundach, szerokości geograficznej i długości geograficznej,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Model zwraca **'3'**, czyli kod kraju dla Wielkiej Brytanii. Niesamowite! 👽

Ładuj wyłącznie pliki pickle utworzone przez siebie lub pochodzące z zaufanego źródła — załadowanie takiego pliku może uruchomić kod Pythona. Wytrenuj i zapisz model w tym samym środowisku Pythona, w którym używasz Flask, aby wersje bibliotek były zgodne.

> **Traktuj to jako lokalne ćwiczenie edukacyjne.** Aplikacja ustawia `debug=False`, ale wbudowany serwer deweloperski Flask nadal jest przeznaczony do lokalnych ćwiczeń, a nie do użytku produkcyjnego. Nie udostępniaj go jako usługi publicznej; przed wdrożeniem zapoznaj się z [zaleceniami Flask dotyczącymi środowiska produkcyjnego](https://flask.palletsprojects.com/en/stable/deploying/).

## Ćwiczenie — zbuduj aplikację Flask

Teraz możesz zbudować aplikację Flask, która wywoła model i zwróci podobne wyniki, ale w bardziej atrakcyjnej wizualnie formie.

1. Zacznij od utworzenia folderu o nazwie **web-app** obok pliku _notebook.ipynb_ zawierającego _ufo-model.pkl_ .

1. W tym folderze utwórz jeszcze trzy foldery: **static**, z folderem **css** w środku oraz **templates**. . Powinny teraz istnieć następujące pliki i katalogi:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Zajrzyj do folderu z rozwiązaniem, aby zobaczyć gotową aplikację

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Pierwszym plikiem, który należy utworzyć w folderze _web-app_ jest **requirements.txt** . Podobnie jak _package.json_ w aplikacji JavaScript, ten plik zawiera listę zależności wymaganych przez aplikację. W pliku **requirements.txt** dodaj następujące wiersze:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Teraz uruchom ten plik, przechodząc do katalogu _web-app_:

    ```bash
    cd web-app
    ```

1. W terminalu wpisz `pip install`, aby zainstalować biblioteki wymienione w pliku _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Teraz możesz utworzyć trzy kolejne pliki, aby dokończyć aplikację:

    1. Utwórz plik **app.py** w katalogu głównym.
    2. Utwórz plik **index.html** w katalogu _templates_ .
    3. Utwórz plik **styles.css** w katalogu _static/css_ .

1. Dodaj style do pliku _styles.css_ :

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

1. Następnie uzupełnij plik _index.html_ :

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

    Przyjrzyj się szablonowi w tym pliku. Zwróć uwagę na składnię „mustache” wokół zmiennych udostępnianych przez aplikację, takich jak tekst z przewidywaniem: `{{}}`. Jest tu również formularz, który wysyła przewidywanie do trasy `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. W pliku `app.py` dodaj:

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

    > 💡 Wskazówka: w tym przykładzie pozostaw tryb debugowania wyłączony. Wbudowany serwer Flask służy do lokalnej nauki, a nie do hostingu produkcyjnego.

Jeśli uruchomisz `python app.py` lub `python3 app.py` — serwer internetowy uruchomi się lokalnie i będzie można wypełnić krótki formularz, aby uzyskać odpowiedź na nurtujące pytanie o miejsca obserwacji UFO!

Zanim to zrobisz, przyjrzyj się poszczególnym elementom pliku `app.py`:

1. Najpierw wczytywane są zależności i uruchamiana jest aplikacja.
1. Następnie importowany jest model.
1. Potem na stronie głównej renderowany jest plik index.html.

Na trasie `/predict` po wysłaniu formularza dzieje się kilka rzeczy:

1. Aplikacja sprawdza, czy formularz zawiera dokładnie jedną wartość dla każdego nazwanego pola. Czas musi wynosić od 1 do 60 sekund, zgodnie z danymi treningowymi; szerokość geograficzna musi mieścić się w zakresie od -90 do 90 stopni, a długość geograficzna — od -180 do 180 stopni. Akceptowane są wartości dziesiętne. Brakujące, dodatkowe lub powtórzone wartości, a także wartości nienumeryczne, nieskończone lub wykraczające poza zakres powodują ponowne wyświetlenie formularza z wyjaśnieniem i statusem HTTP `400` (bad request).
1. Prawidłowe wartości umieszczane są w jednorzędowej ramce danych o tych samych nazwach kolumn i w tej samej kolejności co dane treningowe: `Seconds`, `Latitude`, `Longitude`. Kolejność pól w przesłanym formularzu nie zmienia znaczenia cech.
2. Nazwy krajów, które mają być wyświetlone, są ponownie renderowane jako czytelny tekst na podstawie przewidywanego kodu kraju, a następnie przekazywane z powrotem do pliku index.html w celu wyrenderowania w szablonie.

Używanie modelu w ten sposób, za pomocą Flask i spickle'owanego modelu, jest stosunkowo proste. Najtrudniejsze jest zrozumienie formatu danych, które trzeba przekazać do modelu, aby uzyskać przewidywanie. Wszystko zależy od sposobu wytrenowania modelu. W tym przypadku trzeba podać trzy punkty danych, aby uzyskać przewidywanie.

Aby sprawdzić gotowy przykład, uruchom `python -m unittest discover -s solution/web-app -p test_app.py -v` z katalogu tej lekcji. Testy wykonują komórki Pythona z notatnika zawierającego rozwiązanie w tymczasowej kopii, generują własny model i sprawdzają prawidłowe przewidywania, kolejność pól, nieprawidłowe dane wejściowe, lokalizację modelu oraz ustawienie debugowania. Nie nadpisują Twojego modelu ani notatnika.

W profesjonalnym środowisku widać, jak ważna jest dobra komunikacja między osobami trenującymi model a tymi, które korzystają z niego w aplikacji internetowej lub mobilnej. W naszym przypadku to jedna osoba — Ty!

---

## 🚀 Wyzwanie

Zamiast pracować w notatniku i importować model do aplikacji Flask, możesz wytrenować model bezpośrednio w aplikacji Flask! Spróbuj przekształcić kod Python z notatnika, być może po oczyszczeniu danych, tak aby trenować model w aplikacji na trasie o nazwie `train`. Jakie są zalety i wady takiego podejścia?

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Powtórka i samodzielna nauka

Istnieje wiele sposobów tworzenia aplikacji internetowej korzystającej z modeli ML. Sporządź listę sposobów, w jakie można wykorzystać JavaScript lub Python do zbudowania aplikacji internetowej wykorzystującej uczenie maszynowe. Zastanów się nad architekturą: czy model powinien pozostać w aplikacji, czy działać w chmurze? Jeśli to drugie, jak można uzyskać do niego dostęp? Narysuj model architektury rozwiązania internetowego wykorzystującego ML.

## Zadanie

[Wypróbuj inny model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->