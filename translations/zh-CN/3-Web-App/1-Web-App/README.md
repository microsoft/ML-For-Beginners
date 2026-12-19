# 构建一个使用机器学习模型的 Web 应用

在本课中，你将使用一个非常特别的数据集训练机器学习模型： _过去一个世纪的 UFO 目击事件_, 数据来源于 NUFORC 的数据库。

你将学到：

- 如何对训练好的模型进行“pickle”序列化
- 如何在 Flask 应用中使用该模型

我们将继续使用笔记本清理数据并训练模型，但你还可以更进一步，探索如何在实际环境中使用模型：例如在 Web 应用中使用。

为此，你需要使用 Flask 构建一个 Web 应用。

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## 构建应用

构建用于调用机器学习模型的 Web 应用有多种方式。你的 Web 架构可能会影响模型的训练方式。想象一下，你在一家公司工作，数据科学团队已经训练了一个模型，并希望你在应用中使用它。

### 需要考虑的事项

你需要考虑很多问题：

- **是 Web 应用还是移动应用?** 如果你正在构建移动应用，或者需要在物联网环境中使用该模型，可以使用 [TensorFlow Lite](https://www.tensorflow.org/lite/) 并在 Android 或 iOS 应用中使用该模型。
- **模型将存放在哪里?** 在云端还是本地？
- **离线支持.** 应用是否必须支持离线运行？
- **训练模型时使用了什么技术?** 所选技术可能会影响你需要使用的工具。
    - **使用 TensorFlow.** 例如，如果你使用 TensorFlow 训练模型，该生态系统提供了将 TensorFlow 模型转换为 Web 应用可用格式的功能，你可以使用 [TensorFlow.js](https://www.tensorflow.org/js/).
    - **使用 PyTorch.** 如果你使用诸如 [PyTorch](https://pytorch.org/)这样的库构建模型，可以选择将其导出为 [ONNX](https://onnx.ai/) (开放神经网络交换) 格式，以供能够使用 [Onnx Runtime](https://www.onnxruntime.ai/)的 JavaScript Web 应用使用。未来课程将介绍如何将使用 Scikit-learn 训练的模型转换为这种格式。
    - **使用 Lobe.ai 或 Azure Custom Vision.** 如果你使用机器学习 SaaS (软件即服务) 系统，例如 [Lobe.ai](https://lobe.ai/) 或 [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) 来训练模型，这类软件会提供将模型导出到多个平台的方式，包括构建专用 API，以便在线应用在云端调用。

你也可以构建一个完整的 Flask Web 应用，让它直接在 Web 浏览器中训练模型。在 JavaScript 环境中使用 TensorFlow.js 也能做到这一点。

就本课程而言，我们一直在使用基于 Python 的笔记本，因此接下来将探索如何从此类笔记本中导出训练好的模型，并将其转换为 Python Web 应用可读取的格式。

## 工具

完成此任务需要两个工具：Flask 和 Pickle，它们都运行在 Python 上。

✅ 什么是 [Flask](https://palletsprojects.com/p/flask/)？Flask 的创建者将其定义为“微框架”。它使用 Python 和模板引擎提供 Web 框架的基本功能，以构建网页。请查看 [这个 Learn 模块](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) 练习使用 Flask 构建应用。

✅ 什么是 [Pickle](https://docs.python.org/3/library/pickle.html)？Pickle 🥒 是一个 Python 模块，可对 Python 对象结构进行序列化和反序列化。对模型进行“pickle”处理，就是将其结构序列化或扁平化，以便在 Web 上使用。请注意：pickle 本身并不安全，因此，如果系统提示你对文件进行“un-pickle”反序列化，请务必小心。经过 pickle 处理的文件后缀为 `.pkl`.

## 练习 - 清理数据

在本课中，你将使用来自 80,000 条 UFO 目击记录的数据，这些数据由 [NUFORC](https://nuforc.org) (国家 UFO 报告中心)收集。例如，数据中包含一些有趣的 UFO 目击描述：

- **较长的示例描述.** “一个男人从夜间照亮草地的一束光中走出来，随后朝德州仪器公司的停车场跑去。”
- **较短的示例描述.** “那些灯光追着我们。”

这个 [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) 电子表格包含有关以下内容的列： `city`, `state` 以及 `country` 目击事件发生的地点、物体的 `shape` 及其 `latitude` 和 `longitude`.

在空白的 [笔记本](notebook.ipynb) 中，本课提供了以下内容：

1. 导入 `pandas`, `matplotlib`，以及 `numpy` 像前几课那样操作，并导入 ufos 电子表格。你可以查看一个示例数据集：

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. 将 ufos 数据转换为一个标题经过整理的小型数据框。检查其中的唯一值，查看 `Country` 字段。

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. 现在，你可以通过删除所有空值，并且只导入持续时间在 1 到 60 秒之间的目击记录，来减少需要处理的数据量：

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. 导入 Scikit-learn 的 `LabelEncoder` 库，将国家/地区文本值转换为数字：

    ✅ LabelEncoder 会按字母顺序对数据进行编码

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    你的数据应如下所示：

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## 练习 - 构建模型

现在可以准备训练模型了，先将数据划分为训练集和测试集。

1. 选择要用于训练的三个特征作为 X 向量，y 向量则是 `Country`。你希望能够输入 `Seconds`, `Latitude` 和 `Longitude` ，并返回一个国家/地区 ID。

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. 使用逻辑回归训练模型：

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

准确率还不错 **(大约为 95%)**, 这并不令人意外，因为 `Country` 和 `Latitude/Longitude` 存在相关性。

你创建的模型并没有多么突破性，因为你应该能够根据 `Country` 及其 `Latitude` 和 `Longitude`推断出

## 练习 - 对模型进行“pickle”序列化

现在，是时候 _pickle 序列化_ 你的模型了! 只需几行代码即可完成。模型一旦 _经过 pickle 序列化_, 后，加载序列化后的模型，并使用一个包含秒数、纬度和经度值的示例数据数组对其进行测试，

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

模型返回 **'3'**, 也就是英国的国家/地区代码。真奇妙！👽! 👽

只加载由你自己创建或从可信来源获取的 pickle 文件：加载 pickle 文件可能会执行 Python 代码。在用于 Flask 的同一 Python 环境中训练并保存模型，以确保库版本一致。

> **请将此应用仅作为本地学习演示.** 该应用设置了 `debug=False`，但 Flask 内置的开发服务器仍只适用于本地练习，不适用于生产环境。不要将其公开为服务；部署时请遵循 [Flask 生产环境指南](https://flask.palletsprojects.com/en/stable/deploying/).

## 练习 - 构建 Flask 应用

现在，你可以构建一个 Flask 应用来调用模型并返回类似的结果，同时让呈现方式更加美观。

1. 首先创建一个名为 **web-app** 的文件夹，并将它放在 _notebook.ipynb_ 文件所在位置的旁边；你的 _ufo-model.pkl_ 文件也位于该处。

1. 在该文件夹中再创建三个文件夹： **static**, 并在其中创建一个名为 **css** 的文件夹，以及一个名为 **templates**. 的文件夹。此时你应该有以下文件和目录：

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ 请查看 solution 文件夹，了解完成后的应用是什么样子

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. 要在 _web-app_ 文件夹中创建的第一个文件是 **requirements.txt** 文件。和 JavaScript 应用中的 _package.json_ 类似，此文件列出了应用所需的依赖项。在 **requirements.txt** 中添加以下几行：

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. 现在，进入 _web-app_:

    ```bash
    cd web-app
    ```

1. 目录并运行此文件。在终端中输入 `pip install`，以安装 _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. 中列出的库。

    1. 创建 **app.py** 并将其放在根目录中。
    2. 创建 **index.html** 并将其放在 _templates_ 目录中。
    3. 创建 **styles.css** 并将其放在 _static/目录下的_ css

1. 目录中。 _为_ styles.css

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

1. 文件添加一些样式： _接下来，完善_ index.html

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

    文件。看看此文件中的模板写法。注意，应用将提供的变量周围使用了“mustache”语法，例如预测文本： `{{}}`。此外还有一个表单，会将预测结果提交到 `/predict` 路由。

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. 在 `app.py` 中添加：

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

    > 💡 提示：本示例中请关闭调试模式。Flask 内置服务器用于本地学习，不适用于生产托管。

如果你运行 `python app.py` 或 `python3 app.py` ，Web 服务器就会在本地启动，你可以填写一个简短的表单，解答你迫切想知道的问题：UFO 曾在哪里被目击过？!

在开始之前，先看看 `app.py`:

1. 首先，加载依赖项并启动应用。
1. 然后，导入模型。
1. 接着，在主页路由中渲染 index.html。

在 `/predict` 路由中，表单提交时会发生以下几件事：

1. 应用会检查表单是否为每个命名字段都恰好包含一个值。秒数必须在 1 到 60 之间，与训练数据相符；纬度必须在 -90 到 90 度之间，经度必须在 -180 到 180 度之间。接受小数值。如果值缺失、多出、重复、非数字、非有限或超出范围，应用会返回表单并附上说明，同时使用 HTTP 状态码 `400` (错误请求).
1. 有效值会被放入一个单行 DataFrame 中，其列名和顺序与训练数据相同： `Seconds`, `Latitude`, `Longitude`。提交表单时字段的排列顺序不会改变特征的含义。
2. 我们希望显示的国家/地区名称会根据预测出的国家/地区代码重新转换为易读文本，然后将该值传回 index.html，以便在模板中渲染。

以这种方式使用模型，也就是通过 Flask 和 pickle 序列化后的模型来使用模型，相对简单。最难的是弄清楚需要向模型发送什么形状的数据才能获得预测结果。这完全取决于模型的训练方式。此模型需要按顺序输入三个数据点才能进行预测。

要检查完成后的示例，请运行 `python -m unittest discover -s solution/web-app -p test_app.py -v` （从本课目录运行）。测试会在临时副本中执行解决方案笔记本的 Python 单元格，生成自己的模型，并检查有效预测、字段顺序、无效输入、模型位置和调试设置。测试不会覆盖你的模型或笔记本。

在专业环境中，你会发现训练模型的人与在 Web 或移动应用中使用模型的人之间，进行良好沟通是多么重要。在本例中，这两个人其实只有一个，就是你!

---

## 🚀 挑战

与其在笔记本中进行操作，再将模型导入 Flask 应用，不如直接在 Flask 应用中训练模型! 尝试将笔记本中的 Python 代码（例如在清理完数据后）进行转换，使其能通过应用中一个名为 `train`的路由在应用内训练模型。采用这种方法有哪些优缺点？

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## 复习与自主学习

构建用于使用 ML 模型的 Web 应用有很多种方式。列出你可以如何使用 JavaScript 或 Python 构建 Web 应用来利用机器学习。考虑架构：模型应该留在应用中，还是部署在云端？如果部署在云端，你会如何访问它？为应用型 ML Web 解决方案绘制一个架构模型。

## 作业

[尝试使用不同的模型](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->