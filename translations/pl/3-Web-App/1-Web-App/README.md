# Zbuduj aplikację internetową korzystającą z modelu uczenia maszynowego

W tej lekcji wytrenujesz model uczenia maszynowego na zbiorze danych nie z tej ziemi: _obserwacjach UFO z ostatniego stulecia_, pochodzących z bazy danych NUFORC.

Dowiesz się:

- jak „pickle’ować” wytrenowany model
- jak używać tego modelu w aplikacji Flask

Nadal będziemy korzystać z notesów do czyszczenia danych i trenowania modelu, ale możesz pójść o krok dalej i sprawdzić, jak używać modelu „w terenie”, czyli w aplikacji internetowej.

W tym celu musisz zbudować aplikację internetową z użyciem Flask.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Tworzenie aplikacji

Aplikacje internetowe korzystające z modeli uczenia maszynowego można budować na wiele sposobów. Architektura aplikacji internetowej może wpływać na sposób trenowania modelu. Wyobraź sobie, że pracujesz w firmie, w której zespół zajmujący się analizą danych wytrenował model, którego masz użyć w aplikacji.

### Kwestie do rozważenia

Musisz zadać sobie wiele pytań:

- **Czy będzie to aplikacja internetowa, czy mobilna?** Jeśli tworzysz aplikację mobilną lub potrzebujesz użyć modelu w kontekście IoT, możesz skorzystać z [TensorFlow Lite](https://www.tensorflow.org/lite/) i użyć modelu w aplikacji na Androida lub iOS.
- **Gdzie będzie znajdować się model?** W chmurze czy lokalnie?
- **Obsługa offline.** Czy aplikacja musi działać offline?
- **Jakiej technologii użyto do wytrenowania modelu?** Wybrana technologia może mieć wpływ na potrzebne narzędzia.
    - **Korzystanie z TensorFlow.** Jeśli na przykład trenujesz model przy użyciu TensorFlow, ten ekosystem umożliwia konwersję modelu TensorFlow na potrzeby aplikacji internetowej za pomocą [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Korzystanie z PyTorch.** Jeśli tworzysz model przy użyciu biblioteki takiej jak [PyTorch](https://pytorch.org/), możesz wyeksportować go w formacie [ONNX](https://onnx.ai/) (Open Neural Network Exchange) do użycia w aplikacjach internetowych JavaScript, które mogą korzystać z [Onnx Runtime](https://www.onnxruntime.ai/). Ta możliwość zostanie omówiona w przyszłej lekcji dotyczącej modelu wytrenowanego za pomocą Scikit-learn.
    - **Korzystanie z Lobe.ai lub Azure Custom Vision.** Jeśli korzystasz z usługi ML SaaS (Software as a Service) takiej jak [Lobe.ai](https://lobe.ai/) lub [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) do trenowania modelu, tego typu oprogramowanie umożliwia eksportowanie modelu na różne platformy, w tym tworzenie niestandardowego interfejsu API, z którego aplikacja internetowa może korzystać w chmurze.

Możesz też zbudować całą aplikację internetową Flask, która będzie trenować model bezpośrednio w przeglądarce. Można to również zrobić za pomocą TensorFlow.js w środowisku JavaScript.

Na potrzeby tej lekcji, ponieważ pracujemy z notesami opartymi na Pythonie, przyjrzyjmy się krokom eksportowania wytrenowanego modelu z takiego notesu do formatu, który może odczytać aplikacja internetowa napisana w Pythonie.

## Narzędzia

Do tego zadania potrzebujesz dwóch narzędzi: Flask i Pickle. Oba działają w Pythonie.

✅ Czym jest [Flask](https://palletsprojects.com/p/flask/)? Twórcy określają Flask jako „mikroframework”. Udostępnia on podstawowe funkcje frameworków internetowych w Pythonie oraz silnik szablonów do tworzenia stron internetowych. Zajrzyj do [tego modułu Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) i poćwicz tworzenie aplikacji we Flask.

✅ Czym jest [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 to moduł Pythona służący do serializacji i deserializacji struktury obiektu Pythona. Gdy „pickle’ujesz” model, serializujesz lub spłaszczasz jego strukturę, aby można było użyć go w sieci. Zachowaj ostrożność: pickle nie jest z natury bezpieczny, więc uważaj, gdy pojawi się prośba o „odpickle’owanie” pliku. Plik zapisany za pomocą pickle ma rozszerzenie `.pkl`.

## Ćwiczenie — oczyść dane

W tej lekcji wykorzystasz dane o 80 000 obserwacji UFO zebranych przez [NUFORC](https://nuforc.org) (National UFO Reporting Center). Dane zawierają ciekawe opisy obserwacji UFO, na przykład:

- **Długi przykładowy opis.** „Mężczyzna wyłania się z promienia światła padającego na trawiaste pole nocą i biegnie w stronę parkingu Texas Instruments”.
- **Krótki przykładowy opis.** „światła nas ścigały”.

Arkusz [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) zawiera kolumny dotyczące `city`, `state` oraz `country` miejsca obserwacji, `shape` oraz `latitude` i `longitude`.

W pustym [notesie](notebook.ipynb) dołączonym do tej lekcji:

1. zaimportuj `pandas`, `matplotlib`oraz `numpy` tak jak w poprzednich lekcjach, a następnie zaimportuj arkusz ufos. Możesz przyjrzeć się przykładowemu zbiorowi danych:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Przekształć dane ufos w małą ramkę danych z nowymi nazwami kolumn. Sprawdź unikatowe wartości w polu `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Teraz możesz ograniczyć ilość danych, z którymi musimy pracować, usuwając wartości null i importując tylko obserwacje trwające od 1 do 60 sekund:

    ```python
    ufos.dropna(inplace=True)
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Zaimportuj bibliotekę `LabelEncoder` Scikit-learn, aby zamienić tekstowe nazwy krajów na liczby:

    ✅ LabelEncoder koduje dane w kolejności alfabetycznej

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Twoje dane powinny wyglądać tak:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Ćwiczenie — zbuduj model

Możesz teraz przygotować się do trenowania modelu, dzieląc dane na grupę treningową i testową.

1. Wybierz trzy cechy do trenowania jako wektor X, a wektorem y będzie `Country`. Chcesz mieć możliwość podania `Seconds`, `Latitude` i `Longitude` oraz uzyskania w odpowiedzi identyfikatora kraju.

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
    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

Dokładność jest całkiem dobra **(około 95%)**, co nie dziwi, ponieważ `Country` i `Latitude/Longitude` są ze sobą skorelowane.

Utworzony model nie jest zbyt rewolucyjny, bo powinno dać się wywnioskować `Country` z `Latitude` i `Longitude`, ale to dobre ćwiczenie polegające na trenowaniu modelu na surowych danych, które zostały oczyszczone i wyeksportowane, a następnie użyciu tego modelu w aplikacji internetowej.

## Ćwiczenie — „pickle’uj” swój model

Teraz czas _pickle’ować_ swój model! Możesz to zrobić w kilku linijkach kodu. Gdy model zostanie _zapisany za pomocą pickle,_, wczytaj go i przetestuj na przykładowej tablicy danych zawierającej wartości sekund, szerokości i długości geograficznej,

```python
import pickle
model_filename = 'ufo-model.pkl'
pickle.dump(model, open(model_filename,'wb'))

model = pickle.load(open('ufo-model.pkl','rb'))
print(model.predict([[50,44,-12]]))
```

Model zwraca **'3'**, czyli kod kraju dla Wielkiej Brytanii. Ale jazda!! 👽

Wczytuj wyłącznie pliki pickle utworzone przez siebie lub uzyskane z zaufanego źródła: wczytanie pliku pickle może uruchomić kod Pythona. Trenuj i zapisuj model w tym samym środowisku Pythona, którego używasz do Flask, aby wersje bibliotek były zgodne.

## Ćwiczenie — zbuduj aplikację Flask

Możesz teraz zbudować aplikację Flask, która wywoła twój model i zwróci podobne wyniki, ale w przyjemniejszej dla oka formie.

1. Zacznij od utworzenia folderu o nazwie **web-app** obok pliku _notebook.ipynb_ zawierającego plik _ufo-model.pkl_ .

1. W tym folderze utwórz jeszcze trzy foldery: **static**, z folderem **css** w środku oraz folderem **templates**. Powinny teraz istnieć następujące pliki i katalogi:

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

1. Pierwszym plikiem, który utworzysz w folderze _web-app_ jest plik **requirements.txt** . Podobnie jak _package.json_ w aplikacji JavaScript, ten plik zawiera listę zależności wymaganych przez aplikację. W pliku **requirements.txt** dodaj następujące wiersze:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Teraz uruchom ten plik, przechodząc do folderu _web-app_:

    ```bash
    cd web-app
    ```

1. Wpisz w terminalu `pip install`, aby zainstalować biblioteki wymienione w pliku _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Możesz teraz utworzyć trzy kolejne pliki, aby dokończyć aplikację:

    1. Utwórz plik **app.py** w katalogu głównym.
    2. Utwórz plik **index.html** w katalogu _templates_ .
    3. Utwórz plik **styles.css** w katalogu _static/css_ .

1. Dodaj kilka stylów do pliku _styles.css_ :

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

    Przyjrzyj się szablonom w tym pliku. Zwróć uwagę na składnię „mustache” otaczającą zmienne udostępniane przez aplikację, takie jak tekst z przewidywaniem `{{}}`. Znajduje się tam również formularz, który wysyła przewidywanie do trasy `/predict` .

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

    > 💡 Wskazówka: w tym przykładzie wyłącz tryb debugowania. Wbudowany serwer Flask służy do lokalnej nauki, a nie do hostowania aplikacji produkcyjnych.

Jeśli uruchomisz `python app.py` lub `python3 app.py` — serwer internetowy uruchomi się lokalnie i będzie można wypełnić krótki formularz, aby uzyskać odpowiedź na nurtujące pytanie o miejsca obserwacji UFO!

Zanim to zrobisz, przyjrzyj się fragmentom `app.py`:

1. Najpierw wczytywane są zależności i uruchamiana jest aplikacja.
1. Następnie importowany jest model.
1. Potem plik index.html jest renderowany na trasie głównej.

Na `/predict` trasie dzieje się kilka rzeczy po wysłaniu formularza:

1. Aplikacja sprawdza, czy formularz zawiera dokładnie jedną wartość dla każdego nazwanego pola. Liczba sekund musi mieścić się w przedziale od 1 do 60, zgodnie z danymi treningowymi; szerokość geograficzna musi mieścić się w zakresie od -90 do 90 stopni, a długość geograficzna od -180 do 180 stopni. Akceptowane są wartości dziesiętne. Brakujące, dodatkowe, powtórzone, nienumeryczne, nieskończone lub wykraczające poza zakres wartości powodują ponowne wyświetlenie formularza z wyjaśnieniem i statusem HTTP `400` (bad request).
1. Poprawne wartości są umieszczane w jednowierszowej ramce danych o takich samych nazwach i kolejności kolumn jak dane treningowe: `Seconds`, `Latitude`, `Longitude`. Kolejność pól w przesłanym formularzu nie zmienia znaczenia cech.
2. Nazwy krajów, które chcemy wyświetlić, są ponownie renderowane jako czytelny tekst na podstawie przewidywanego kodu kraju, a ta wartość jest przekazywana z powrotem do index.html i renderowana w szablonie.

Używanie modelu w ten sposób, za pomocą Flask i modelu zapisanego przy użyciu pickle, jest stosunkowo proste. Najtrudniej zrozumieć, jaki kształt muszą mieć dane przekazywane do modelu, aby uzyskać przewidywanie. Wszystko zależy od sposobu wytrenowania modelu. W tym przypadku, aby uzyskać przewidywanie, trzeba podać trzy punkty danych.

Aby sprawdzić gotowy przykład, uruchom `python -m unittest discover -s solution/web-app -p test_app.py -v` z katalogu tej lekcji. Testy wykonują komórki Pythona z notesu z rozwiązaniem w tymczasowej kopii, generują własny model i sprawdzają poprawność przewidywań, kolejność pól, nieprawidłowe dane wejściowe, lokalizację modelu oraz ustawienie debugowania. Nie nadpisują twojego modelu ani notesu.

W profesjonalnym środowisku widać, jak ważna jest dobra komunikacja między osobami trenującymi model a tymi, które korzystają z niego w aplikacji internetowej lub mobilnej. W naszym przypadku to tylko jedna osoba — ty!

---

## 🚀 Wyzwanie

Zamiast pracować w notesie i importować model do aplikacji Flask, możesz wytrenować model bezpośrednio w aplikacji Flask! Spróbuj przekształcić kod Pythona z notesu — być może po oczyszczeniu danych — tak, aby trenował model wewnątrz aplikacji na trasie o nazwie `train`. Jakie są zalety i wady takiego podejścia?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Powtórka i samodzielna nauka

Istnieje wiele sposobów na zbudowanie aplikacji internetowej korzystającej z modeli ML. Sporządź listę sposobów wykorzystania JavaScriptu lub Pythona do zbudowania aplikacji internetowej wykorzystującej uczenie maszynowe. Zastanów się nad architekturą: czy model powinien pozostać w aplikacji, czy działać w chmurze? Jeśli to drugie, jak można uzyskać do niego dostęp? Narysuj schemat architektury rozwiązania internetowego wykorzystującego ML.

## Zadanie

[Wypróbuj inny model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->