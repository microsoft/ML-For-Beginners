# 요리 추천 웹 앱 만들기

이번 강의에서는 이전 강의에서 배운 기법과 이 시리즈에서 계속 사용해 온 맛있는 요리 데이터 세트를 활용해 분류 모델을 만들겠습니다. 또한 Onnx의 웹 런타임을 활용해 저장된 모델을 사용하는 작은 웹 앱도 만들어 보겠습니다.

머신러닝을 실제로 활용하는 가장 유용한 방법 중 하나는 추천 시스템을 만드는 것입니다. 오늘 그 첫걸음을 내디뎌 보세요!

[![이 웹 앱 소개](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 위 이미지를 클릭하면 동영상을 볼 수 있습니다. Jen Looper가 분류된 요리 데이터를 사용해 웹 앱을 만듭니다

## [강의 전 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/25)

이번 강의에서 배울 내용:

- 모델을 만들고 Onnx 모델로 저장하는 방법
- Netron으로 모델을 검사하는 방법
- 추론을 위해 웹 앱에서 모델을 사용하는 방법

## 모델 만들기

응용 ML 시스템을 구축하는 것은 비즈니스 시스템에서 이러한 기술을 활용하는 중요한 방법입니다. 웹 애플리케이션에서 모델을 사용할 수 있으며 (필요한 경우 오프라인 환경에서도 사용할 수 있습니다) Onnx를 사용하면 됩니다.

이전 [강의](../../3-Web-App/1-Web-App/README.md)에서는 UFO 목격 사례를 다루는 회귀 모델을 만들고, 이를 "피클" 형식으로 저장한 뒤 Flask 앱에서 사용했습니다. 이런 아키텍처를 알아 두면 매우 유용하지만, 전체 스택이 Python으로 구성되어 있습니다. 요구 사항에 따라 JavaScript 애플리케이션을 사용해야 할 수도 있습니다. 

이번 강의에서는 추론을 위한 기본적인 JavaScript 기반 시스템을 만들 수 있습니다. 먼저 모델을 학습시키고 Onnx에서 사용할 수 있도록 변환해야 합니다.

## 실습 - 분류 모델 학습

먼저, 이전에 사용했던 정제된 요리 데이터 세트를 사용해 분류 모델을 학습시키세요. 

1. 유용한 라이브러리를 가져오는 것부터 시작하세요:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    다음을 사용해야 합니다: '[skl2onnx](https://onnx.ai/sklearn-onnx/)'는 Scikit-learn 모델을 Onnx 형식으로 변환하는 데 도움이 됩니다.

1. 그런 다음 이전 강의에서 했던 것처럼 CSV 파일을 읽어 데이터를 처리하세요. 이때 `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. 처음의 불필요한 열 두 개를 제거하고 나머지 데이터를 'X'로 저장하세요:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. 레이블을 'y'로 저장하세요:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### 학습 절차 시작하기

정확도가 높은 'SVC' 라이브러리를 사용하겠습니다.

1. Scikit-learn에서 적절한 라이브러리를 가져오세요:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. 클래스 비율을 유지하면서 학습 세트와 테스트 세트를 분리한 다음, 학습 세트만 균형을 맞추세요:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    분할하기 전에 SMOTE를 적용하면 정보가 누출되고 평가 점수가 부풀려질 수 있습니다. 테스트 세트는 변경하지 마세요. 테스트 세트에는 자연적인 클래스 분포를 따르는 원본 레시피만 포함되어야 합니다.

1. 이전 강의에서 했던 것처럼 SVC 분류 모델을 만드세요:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. 이제 모델을 테스트하고 다음을 호출하세요 `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. 모델의 품질을 확인할 수 있도록 분류 보고서를 출력하세요:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    다음은 원본 테스트 레시피에 대한 보고서 예시입니다 (라이브러리 버전에 따라 결과가 다를 수 있습니다):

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

### 모델을 Onnx로 변환하기

올바른 텐서 개수를 사용해 변환해야 합니다. 이 데이터 세트에는 재료가 380개 나열되어 있으므로 해당 개수를 다음에 지정해야 합니다 `FloatTensorType`:

1. 텐서 개수를 380으로 지정해 변환하세요.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx를 만들고 파일로 저장하세요 **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > 다음 옵션을 전달할 수 있습니다: [options](https://onnx.ai/sklearn-onnx/parameterized.html) 변환 스크립트에서 사용할 수 있습니다. 여기서는 'nocl'을 True로, 'zipmap'을 False로 전달했습니다. 이 모델은 분류 모델이므로 사전 목록을 생성하는 ZipMap을 제거할 수 있습니다 (필요하지 않음). `nocl` 은 모델에 클래스 정보가 포함된다는 뜻입니다. 다음을 설정해 모델 크기를 줄이세요 `nocl` 'True'로 설정합니다. 

이제 노트북 전체를 실행하면 Onnx 모델이 생성되어 이 폴더에 저장됩니다.

## 모델 보기

Onnx 모델은 Visual Studio Code에서 잘 보이지 않지만, 모델이 제대로 만들어졌는지 확인하기 위해 시각화할 때 많은 연구자가 사용하는 훌륭한 무료 소프트웨어가 있습니다. 다음을 다운로드하세요 [Netron](https://github.com/lutzroeder/Netron) 을 실행한 다음 model.onnx 파일을 여세요. 입력 380개와 분류기가 표시된 간단한 모델의 시각화를 확인할 수 있습니다:

![Netron 시각화](../../../../translated_images/ko/netron.a05f39410211915e.webp)

Netron은 모델을 확인하는 데 유용한 도구입니다.

이제 이 멋진 모델을 웹 앱에서 사용할 준비가 되었습니다. 냉장고를 열어 남은 재료들을 어떤 조합으로 사용하면 특정 요리를 만들 수 있을지 알아볼 때 유용한 앱을 만들어 보겠습니다. 어떤 요리를 만들 수 있는지는 모델이 판단합니다.

## 추천 웹 애플리케이션 만들기

모델을 웹 앱에서 직접 사용할 수 있습니다. 이 아키텍처를 사용하면 로컬에서, 필요한 경우 오프라인에서도 실행할 수 있습니다. 먼저 다음을 만드세요 `index.html` 파일을 모델을 저장한 폴더와 같은 폴더에 `model.onnx` 파일.

1. 이 파일에서 _index.html_, 다음 마크업을 추가하세요:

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

1. 이제 `body` 태그 안에 재료 목록을 나타내는 체크박스를 몇 개 추가하세요:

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

    각 체크박스에는 값이 지정되어 있습니다. 이 값은 데이터 세트에서 해당 재료가 위치한 인덱스를 나타냅니다. 예를 들어 이 알파벳순 목록에서 Apple은 다섯 번째 열을 차지하므로 값은 '4'입니다. 인덱스는 0부터 세기 때문입니다. 다음을 참고하면 [재료 스프레드시트](../../../../4-Classification/data/ingredient_indexes.csv) 에서 각 재료의 인덱스를 확인할 수 있습니다.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. 먼저 다음을 가져오세요 [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime은 최적화 및 사용 가능한 API와 함께 다양한 하드웨어 플랫폼에서 Onnx 모델을 실행할 수 있도록 합니다.

1. Runtime을 설정한 다음 이를 호출할 수 있습니다:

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

이 코드에서는 몇 가지 작업을 수행합니다:

1. 가능한 값 380개로 이루어진 배열을 만들었습니다 (1 또는 0) 을 설정해 모델에 보내 추론을 수행합니다. 재료 체크박스가 선택되었는지에 따라 값이 결정됩니다.
2. 체크박스 배열과 체크박스가 선택되었는지 확인하는 방법을 만들었습니다. 이는 애플리케이션이 시작될 때 호출되는 `init` 함수에서 수행됩니다. 체크박스가 선택되면 `ingredients` 배열이 선택한 재료를 반영하도록 변경됩니다.
3. 다음을 만들었습니다 `testCheckboxes` 체크박스가 하나라도 선택되었는지 확인하는 함수입니다.
4. 다음 함수를 사용합니다 `startInference` 버튼을 눌렀을 때 호출되는 함수이며, 체크박스가 하나라도 선택되어 있으면 추론을 시작합니다.
5. 추론 절차에는 다음 작업이 포함됩니다:
   1. 모델을 비동기적으로 로드하도록 설정
   2. 모델에 보낼 Tensor 구조 만들기
   3. 다음 항목을 반영하는 'feeds' 만들기 `float_input` 모델을 학습시킬 때 생성한 input (Netron에서 해당 이름을 확인할 수 있습니다)
   4. 이 'feeds'를 모델에 보내고 응답을 기다리기

## 애플리케이션 테스트하기

index.html 파일이 있는 폴더에서 Visual Studio Code의 터미널을 여세요. 다음이 설치되어 있는지 확인하세요 [http-server](https://www.npmjs.com/package/http-server) 가 전역으로 설치되어 있는지 확인하고 프롬프트에 입력하세요 `http-server` . 로컬호스트가 열리면 웹 앱을 볼 수 있습니다. 여러 재료를 선택해 어떤 요리가 추천되는지 확인하세요:

![재료 웹 앱](../../../../translated_images/ko/web-app.4c76450cabe20036.webp)

축하합니다. 몇 가지 입력란을 갖춘 '추천' 웹 앱을 만들었습니다. 시간을 들여 이 시스템을 더 발전시켜 보세요!
## 🚀도전 과제

웹 앱은 매우 기본적인 수준이므로 다음에서 재료와 해당 인덱스를 사용해 기능을 계속 확장해 보세요 [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) 데이터. 특정 국가의 요리를 만들려면 어떤 맛 조합이 좋을까요?

## [강의 후 퀴즈](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## 복습 및 자기 주도 학습

이번 강의에서는 식재료 추천 시스템을 만드는 유용성만 간단히 살펴보았지만, 이 분야의 ML 응용 사례는 매우 다양합니다. 이러한 시스템을 구축하는 방법을 더 읽어 보세요:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## 과제 

[새로운 추천 시스템 만들기](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->