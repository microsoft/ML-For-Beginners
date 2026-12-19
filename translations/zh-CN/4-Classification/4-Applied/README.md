# 构建美食推荐 Web 应用

在本课中，你将使用之前课程中学到的一些技术，以及本系列课程中一直使用的美食数据集，构建一个分类模型。此外，你还将构建一个小型 Web 应用来使用保存的模型，并借助 Onnx 的 Web 运行时。

机器学习最实用的用途之一是构建推荐系统，而今天你就可以迈出这一步!

[![展示此 Web 应用](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 点击上方图片观看视频：Jen Looper 使用分类后的美食数据构建 Web 应用

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/25)

在本课中，你将学习：

- 如何构建模型并将其保存为 Onnx 模型
- 如何使用 Netron 检查模型
- 如何在 Web 应用中使用模型进行推理

## 构建模型

构建应用机器学习系统，是在业务系统中利用这些技术的重要组成部分。你可以在 Web 应用中使用模型 (因此，在需要时也可以在离线环境中使用) 方法是使用 Onnx。

在 [上一课](../../3-Web-App/1-Web-App/README.md)中，你构建了一个有关 UFO 目击事件的回归模型，将其“序列化”，并在 Flask 应用中使用。了解这种架构非常有用，但它是一个全栈 Python 应用，而你的需求可能包括使用 JavaScript 应用。 

在本课中，你可以构建一个基于 JavaScript 的基础推理系统。不过，首先需要训练一个模型，并将其转换为可供 Onnx 使用的格式。

## 练习 - 训练分类模型

首先，使用我们之前清理过的美食数据集训练一个分类模型。 

1. 先导入所需的库：

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    你需要“[skl2onnx](https://onnx.ai/sklearn-onnx/)”来帮助将 Scikit-learn 模型转换为 Onnx 格式。

1. 接下来，像之前的课程一样处理数据，使用 `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. 读取 CSV 文件。删除前两列不需要的列，并将其余数据保存为“X”：

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. 将标签保存为“y”：

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### 开始训练流程

我们将使用准确率较高的“SVC”库。

1. 从 Scikit-learn 导入相应的库：

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. 划分训练集和测试集，同时保持类别比例不变，然后仅平衡训练集：

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    在划分数据集之前应用 SMOTE 可能会导致信息泄漏并虚高评估分数。测试集应保持不变：只包含原始食谱，并保留其自然类别分布。

1. 像上一课那样构建一个 SVC 分类模型：

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. 现在，调用 `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. 来测试模型。

    ```python
    print(classification_report(y_test,y_pred))
    ```

    输出分类报告以检查模型质量： (以下是原始测试食谱的示例报告):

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

### 将模型转换为 Onnx

确保使用正确的 Tensor 数量进行转换。此数据集列出了 380 种食材，因此你需要在 `FloatTensorType`:

1. 中注明这个数字。使用 380 作为 Tensor 数量进行转换。

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. 创建 onx 并将其保存为文件 **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > 请注意，你可以在 [options](https://onnx.ai/sklearn-onnx/parameterized.html) 中传入选项。在本例中，我们将“nocl”设为 True，将“zipmap”设为 False。由于这是一个分类模型，你可以选择移除 ZipMap；它会生成一个字典列表 (但这并非必需). `nocl` 表示模型中包含类别信息。通过将 `nocl` 设为“True”，可以减小模型的大小。 

现在运行整个笔记本，即可构建一个 Onnx 模型并将其保存到此文件夹中。

## 查看模型

在 Visual Studio Code 中不太容易查看 Onnx 模型，但许多研究人员会使用一款非常优秀的免费软件来可视化模型，以确保模型构建正确。下载 [Netron](https://github.com/lutzroeder/Netron) 并打开 model.onnx 文件。你可以看到简单模型的可视化图，其中列出了 380 个输入和分类器：

![Netron 可视化效果](../../../../translated_images/zh-CN/netron.a05f39410211915e.webp)

Netron 是一款查看模型的实用工具。

现在，你已经可以在 Web 应用中使用这个巧妙的模型了。让我们构建一个实用的应用：当你查看冰箱、想弄清楚剩下的食材可以搭配烹制哪种菜系时，它就能根据模型给出建议。

## 构建推荐 Web 应用

你可以直接在 Web 应用中使用模型。这种架构还允许你在本地运行，必要时甚至可以离线运行。首先，在存放 `index.html` 的同一文件夹中创建一个 `model.onnx` 文件。

1. 在这个 _index.html_, 文件中添加以下标记：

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

1. 现在，在 `body` 标签内添加一些标记，用于显示一列代表不同食材的复选框：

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

    请注意，每个复选框都有一个值。这个值对应于数据集中该食材所在的索引。例如，在这个按字母顺序排列的列表中，Apple 位于第五列，因此它的值为“4”，因为我们从 0 开始计数。你可以查看 [食材电子表格](../../../../4-Classification/data/ingredient_indexes.csv) 来查找特定食材的索引。

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. 首先，导入 [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime 用于让你能够在各种硬件平台上运行 Onnx 模型，并提供优化功能和可供使用的 API。

1. 添加 Runtime 后，就可以调用它：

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

这段代码完成了几项工作：

1. 你创建了一个包含 380 个可能值的数组 (1 或 0) 并根据食材复选框是否被选中，将这些值设定后发送给模型进行推理。
2. 你创建了一个复选框数组，以及一种判断复选框是否被选中的方法，该方法位于 `init` 函数中，并会在应用启动时调用。选中某个复选框后， `ingredients` 数组会随之更新，以反映所选食材。
3. 你创建了一个 `testCheckboxes` 函数，用于检查是否有任何复选框被选中。
4. 你使用 `startInference` 函数；按下按钮时，如果有任何复选框被选中，就会开始推理。
5. 推理流程包括：
   1. 设置异步模型加载
   2. 创建要发送给模型的 Tensor 结构
   3. 创建与以下内容对应的“feeds” `float_input` 即训练模型时创建的输入 (你可以使用 Netron 验证这个名称)
   4. 将这些“feeds”发送给模型并等待响应

## 测试应用

在 Visual Studio Code 中打开一个终端会话，进入 index.html 文件所在的文件夹。确保已全局安装 [http-server](https://www.npmjs.com/package/http-server) ，然后在提示符下输入 `http-server` 。本地主机页面应该会打开，你就可以查看 Web 应用了。尝试使用各种食材，看看它会推荐哪种菜系：

![食材 Web 应用](../../../../translated_images/zh-CN/web-app.4c76450cabe20036.webp)

恭喜你，你已经创建了一个包含几个字段的“推荐”Web 应用。花些时间继续扩展这个系统!
## 🚀挑战

你的 Web 应用非常简陋，可以继续使用 [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) 数据中的食材及其索引来扩展它。哪些风味组合适合烹制特定的民族菜肴？

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## 复习与自学

本课只是简单介绍了为食材创建推荐系统的用途，而机器学习应用的这一领域有许多丰富的实例。继续阅读，了解这些系统是如何构建的：

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## 作业 

[构建一个新的推荐系统](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->