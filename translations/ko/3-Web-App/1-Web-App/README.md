# ML 모델을 사용하는 웹 앱 만들기

이 강의에서는 세상 밖의 데이터 세트로 ML 모델을 학습합니다. _지난 한 세기 동안의 UFO 목격 사례_, NUFORC 데이터베이스에서 가져온 데이터입니다.

다음 내용을 배웁니다.

- 학습된 모델을 '피클'로 직렬화하는 방법
- Flask 앱에서 해당 모델을 사용하는 방법

노트북을 계속 사용해 데이터를 정리하고 모델을 학습하겠지만, 한 단계 더 나아가 모델을 실제 환경, 즉 웹 앱에서 사용하는 방법도 살펴볼 수 있습니다.

이를 위해 Flask를 사용해 웹 앱을 만들어야 합니다.

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## 앱 만들기

머신러닝 모델을 사용하는 웹 앱을 만드는 방법은 여러 가지입니다. 웹 아키텍처에 따라 모델을 학습하는 방식이 달라질 수도 있습니다. 데이터 과학 그룹이 모델을 학습했고 여러분이 그 모델을 앱에서 사용해야 하는 회사에서 일한다고 가정해 보세요.

### 고려 사항

다음과 같은 여러 질문을 해야 합니다.

- **웹 앱인가요, 모바일 앱인가요?** 모바일 앱을 만들거나 IoT 환경에서 모델을 사용해야 한다면 다음을 사용할 수 있습니다. [TensorFlow Lite](https://www.tensorflow.org/lite/) 그리고 Android 또는 iOS 앱에서 모델을 사용할 수 있습니다.
- **모델은 어디에 있나요?** 클라우드에 있나요, 아니면 로컬에 있나요?
- **오프라인 지원.** 앱이 오프라인에서도 작동해야 하나요?
- **모델을 학습하는 데 어떤 기술을 사용했나요?** 선택한 기술에 따라 사용해야 할 도구가 달라질 수 있습니다.
    - **TensorFlow 사용.** 예를 들어 TensorFlow를 사용해 모델을 학습하는 경우, 해당 생태계에서는 다음을 사용해 웹 앱에서 사용할 수 있도록 TensorFlow 모델을 변환할 수 있습니다. [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch 사용.** 다음과 같은 라이브러리로 모델을 만들고 있다면 [PyTorch](https://pytorch.org/)다음 형식으로 내보낼 수 있습니다. [ONNX](https://onnx.ai/) (Open Neural Network Exchange) 형식으로 내보내면 다음을 사용할 수 있는 JavaScript 웹 앱에서 활용할 수 있습니다. [Onnx Runtime](https://www.onnxruntime.ai/). 이 방법은 향후 강의에서 Scikit-learn으로 학습한 모델을 대상으로 살펴보겠습니다.
    - **Lobe.ai 또는 Azure Custom Vision 사용.** ML SaaS를 사용한다면 (서비스형 소프트웨어) 다음과 같은 [Lobe.ai](https://lobe.ai/) 또는 [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) 시스템으로 모델을 학습할 경우, 이러한 소프트웨어는 여러 플랫폼에서 모델을 내보내는 방법을 제공합니다. 여기에는 온라인 애플리케이션이 클라우드에서 요청할 수 있는 맞춤 API를 만드는 것도 포함됩니다.

모델 자체를 웹 브라우저에서 학습할 수 있는 Flask 웹 앱 전체를 만들 수도 있습니다. JavaScript 환경에서 TensorFlow.js를 사용해도 가능합니다.

이번에는 Python 기반 노트북을 사용해 왔으므로, 학습된 모델을 노트북에서 내보내 Python으로 만든 웹 앱이 읽을 수 있는 형식으로 저장하는 단계를 살펴보겠습니다.

## 도구

이 과제에는 Python에서 실행되는 Flask와 Pickle, 두 가지 도구가 필요합니다.

✅ 무엇이 [Flask](https://palletsprojects.com/p/flask/)일까요? 제작자들이 '마이크로 프레임워크'라고 부르는 Flask는 Python과 템플릿 엔진을 사용해 웹 페이지를 만들 수 있도록 웹 프레임워크의 기본 기능을 제공합니다. 다음을 살펴보세요. [이 Learn 모듈](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) 에서 Flask를 사용해 만드는 방법을 연습해 보세요.

✅ 무엇이 [Pickle](https://docs.python.org/3/library/pickle.html)일까요? Pickle 🥒은 Python 객체 구조를 직렬화하고 역직렬화하는 Python 모듈입니다. 모델을 '피클'로 만들면 웹에서 사용할 수 있도록 구조를 직렬화하거나 평탄화합니다. 주의하세요. Pickle은 본질적으로 안전하지 않으므로 파일을 '언피클'하라는 메시지가 표시되면 조심해야 합니다. 피클 파일의 확장자는 다음과 같습니다. `.pkl`.

## 연습 - 데이터 정리하기

이 강의에서는 [NUFORC](https://nuforc.org) (National UFO Reporting Center)에서 수집한 UFO 목격 사례 80,000건의 데이터를 사용합니다. 이 데이터에는 다음과 같은 흥미로운 UFO 목격 설명이 포함되어 있습니다.

- **긴 설명 예시.** "밤에 풀밭을 비추는 빛줄기에서 한 남자가 나타나 텍사스 인스트루먼츠 주차장 쪽으로 달려간다."
- **짧은 설명 예시.** "불빛이 우리를 쫓아왔다."

파일 [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) 스프레드시트에는 다음에 관한 열이 포함되어 있습니다. `city`, `state` 그리고 `country` 목격이 발생한 장소, 물체의 `shape` 그리고 그 `latitude` 그리고 `longitude`.

비어 있는 [노트북](notebook.ipynb) 이 강의에 포함된 파일에서 다음을 수행하세요.

1. 가져오기 `pandas`, `matplotlib`그리고 `numpy` 이전 강의에서 했던 것처럼 ufos 스프레드시트를 불러오세요. 샘플 데이터 세트를 확인할 수도 있습니다.

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos 데이터를 새 제목이 지정된 작은 데이터프레임으로 변환하세요. 다음 필드의 고유값을 확인하세요. `Country` 필드.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. 이제 결측값을 삭제하고 목격 지속 시간이 1~60초인 사례만 가져와 처리해야 할 데이터의 양을 줄일 수 있습니다.

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn의 `LabelEncoder` 라이브러리를 가져와 국가의 텍스트 값을 숫자로 변환하세요.

    ✅ LabelEncoder는 데이터를 알파벳순으로 인코딩합니다

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    데이터는 다음과 같은 형태여야 합니다.

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## 연습 - 모델 만들기

이제 데이터를 학습 그룹과 테스트 그룹으로 나누어 모델을 학습할 준비를 할 수 있습니다.

1. 학습에 사용할 세 가지 특성을 X 벡터로 선택하세요. y 벡터는 다음과 같습니다. `Country`. 입력할 수 있도록 하려는 값은 `Seconds`, `Latitude` 그리고 `Longitude` 국가 ID를 반환받는 것입니다.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. 로지스틱 회귀를 사용해 모델을 학습하세요.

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

정확도는 나쁘지 않습니다. **(약 95%)**, 예상대로입니다. 왜냐하면 `Country` 그리고 `Latitude/Longitude` 서로 상관관계가 있기 때문입니다.

만든 모델이 그다지 혁신적이지는 않습니다. 다음을 통해 `Country` 을 추론할 수 있기 때문입니다. `Latitude` 그리고 `Longitude`. 하지만 직접 정리하고 내보낸 원시 데이터로 모델을 학습한 다음, 그 모델을 웹 앱에서 사용해 보는 좋은 연습입니다.

## 연습 - 모델을 '피클'로 저장하기

이제 모델을 _피클로 저장할_ 차례입니다.! 몇 줄의 코드만으로 할 수 있습니다. 모델을 _피클로 저장한_, 후에는 피클로 저장한 모델을 불러와 초, 위도, 경도 값이 담긴 샘플 데이터 배열로 테스트하세요.

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

모델은 **'3'**, 을 반환합니다. 영국의 국가 코드입니다. 신기하죠! 👽

직접 만들었거나 신뢰할 수 있는 출처에서 받은 피클 파일만 불러오세요. 피클을 불러오면 Python 코드가 실행될 수 있습니다. Flask에서 사용할 Python 환경과 동일한 환경에서 모델을 학습하고 저장해 라이브러리 버전을 일치시키세요.

> **이 자료는 로컬 학습용 데모로만 사용하세요.** 앱은 `debug=False`을 설정하지만 Flask에 내장된 개발 서버는 여전히 로컬 연습용이지 프로덕션용이 아닙니다. 공개 서비스로 노출하지 마세요. 배포하려면 다음을 따르세요. [Flask 프로덕션 지침](https://flask.palletsprojects.com/en/stable/deploying/).

## 연습 - Flask 앱 만들기

이제 모델을 호출해 비슷한 결과를 반환하는 Flask 앱을 만들 수 있습니다. 다만 결과를 좀 더 보기 좋게 표시해 보겠습니다.

1. 먼저 다음 이름의 폴더를 만드세요. **web-app** 다음과 같은 위치에 둡니다. _notebook.ipynb_ 파일이 있고 _ufo-model.pkl_ 파일이 있는 폴더의 옆입니다.

1. 그 폴더 안에 폴더 세 개를 더 만드세요. **static**, 그리고 그 안에 **css** 라는 폴더를 만들고, **templates**. 그 안에 넣으세요. 이제 다음과 같은 파일과 디렉터리가 있어야 합니다.

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ 완성된 앱의 모습을 보려면 solution 폴더를 참고하세요

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. 먼저 만들 파일은 _web-app_ 폴더의 **requirements.txt** 파일입니다. JavaScript 앱의 _package.json_ 과 마찬가지로 이 파일에는 앱에 필요한 종속성이 나열됩니다. **requirements.txt** 에 다음 줄을 추가하세요.

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. 이제 다음 경로로 이동해 이 파일을 실행하세요. _web-app_:

    ```bash
    cd web-app
    ```

1. 터미널에 다음을 입력하세요. `pip install`. 그러면 _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. 에 나열된 라이브러리가 설치됩니다.

    1. 이제 앱을 완성하기 위해 파일 세 개를 더 만들면 됩니다. **app.py** 파일을 루트에 만드세요.
    2. 다음을 만드세요. **index.html** 파일을 _templates_ 디렉터리에 만드세요.
    3. 다음을 만드세요. **styles.css** 파일을 _static/css_ 디렉터리에 만드세요.

1. 다음 파일을 작성하세요. _styles.css_ 파일에 스타일을 몇 가지 추가하세요.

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

1. 그런 다음 다음 파일을 작성하세요. _index.html_ 파일을 작성하세요.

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

    이 파일의 템플릿 구문을 살펴보세요. 예측 텍스트처럼 앱에서 제공될 변수 주변에 있는 'mustache' 구문에 주목하세요. `{{}}`. 예측 결과를 전송하는 폼도 있습니다. `/predict` 경로로 전송합니다.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. 에서 `app.py` 다음을 추가하세요.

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

    > 💡 팁: 이 예시에서는 디버그 모드를 끄세요. Flask에 내장된 서버는 로컬 학습용이지 프로덕션 호스팅용이 아닙니다.

다음 중 하나를 실행하면 `python app.py` 또는 `python3 app.py` 웹 서버가 로컬에서 시작됩니다. 간단한 양식을 작성하면 UFO가 목격된 장소에 대한 궁금증의 답을 얻을 수 있습니다.!

실행하기 전에 다음 부분을 살펴보세요. `app.py`:

1. 먼저 종속성을 불러오고 앱을 시작합니다.
1. 그런 다음 모델을 가져옵니다.
1. 이후 홈 경로에서 index.html을 렌더링합니다.

경로에서는 `/predict` 양식이 제출될 때 몇 가지 작업이 수행됩니다.

1. 앱은 양식에 이름이 지정된 각 필드의 값이 정확히 하나씩 포함되어 있는지 확인합니다. 초는 학습 데이터와 일치하도록 1~60 사이여야 하며, 위도는 -90~90도, 경도는 -180~180도 사이여야 합니다. 소수 값을 사용할 수 있습니다. 값이 없거나, 초과되거나, 중복되거나, 숫자가 아니거나, 유한하지 않거나, 허용 범위를 벗어난 값이 있으면 설명과 HTTP 상태 코드와 함께 양식을 반환합니다. `400` (잘못된 요청).
1. 유효한 값은 학습 데이터와 동일한 열 이름과 순서를 사용하는 한 행짜리 DataFrame에 저장됩니다. `Seconds`, `Latitude`, `Longitude`. 제출된 양식의 필드 순서는 특성의 의미를 바꾸지 않습니다.
2. 표시할 국가 이름은 예측된 국가 코드에서 읽을 수 있는 텍스트로 다시 변환되며, 해당 값은 템플릿에서 렌더링하도록 index.html에 전달됩니다.

Flask와 피클로 저장한 모델을 사용하면 이처럼 모델을 사용하는 일은 비교적 간단합니다. 가장 어려운 점은 예측을 얻기 위해 모델에 전달해야 하는 데이터의 형태를 이해하는 것입니다. 이는 모두 모델을 학습한 방식에 따라 달라집니다. 이 모델은 예측을 얻으려면 데이터 포인트 세 개를 순서대로 입력해야 합니다.

완성된 예제를 확인하려면 다음을 실행하세요. `python -m unittest discover -s solution/web-app -p test_app.py -v` 이 강의 디렉터리에서 실행합니다. 테스트는 임시 복사본에서 solution 노트북의 Python 셀을 실행하고, 자체 모델을 생성한 다음 유효한 예측, 필드 순서, 잘못된 입력, 모델 위치, 디버그 설정을 확인합니다. 사용자의 모델이나 노트북을 덮어쓰지 않습니다.

전문적인 환경에서는 모델을 학습하는 사람들과 웹 또는 모바일 앱에서 모델을 사용하는 사람들 사이에 원활한 의사소통이 얼마나 중요한지 알 수 있습니다. 이 경우에는 한 사람뿐입니다. 바로 여러분이죠.!

---

## 🚀 도전 과제

노트북에서 작업한 뒤 모델을 Flask 앱으로 가져오는 대신, Flask 앱 내에서 바로 모델을 학습시킬 수도 있습니다! 노트북의 Python 코드를 변환해 보세요. 예를 들어 데이터를 정리한 뒤, 앱 내에서 모델을 학습하는 경로의 이름을 `train`으로 정해 이 방법을 택할 때의 장단점은 무엇인가요?

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## 복습 및 자기 학습

ML 모델을 사용하는 웹 앱을 만드는 방법은 여러 가지입니다. 머신러닝을 활용하는 웹 앱을 JavaScript 또는 Python으로 만드는 방법을 나열해 보세요. 아키텍처를 고려해 보세요. 모델은 앱에 두어야 할까요, 아니면 클라우드에서 실행해야 할까요? 후자라면 모델에 어떻게 접근할 수 있을까요? 응용 ML 웹 솔루션의 아키텍처 모델을 그려 보세요.

## 과제

[다른 모델을 시도해 보세요](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->