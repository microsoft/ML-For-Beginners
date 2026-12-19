# مصنّفات المطبخ 1

في هذا الدرس، ستستخدم مجموعة البيانات التي حفظتها من الدرس السابق، والتي تضم بيانات نظيفة وغير متوازنة عن المطابخ.

ستستخدم مجموعة البيانات هذه مع مجموعة متنوعة من المصنّفات من أجل _التنبؤ بمطبخ وطني محدد استنادًا إلى مجموعة من المكونات_. وأثناء ذلك، ستتعرف أكثر على بعض الطرق التي يمكن بها الاستفادة من الخوارزميات في مهام التصنيف.

## [اختبار ما قبل المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# التحضير

بافتراض أنك أكملت [الدرس 1](../1-Introduction/README.md)، فتأكد من وجود ملف _منقّى_cuisines.csv_ في المجلد الجذر `/data` لهذه الدروس الأربعة.

## تمرين - التنبؤ بمطبخ وطني

1. اعمل في مجلد _notebook.ipynb_ لهذا الدرس، واستورد ذلك الملف مع مكتبة Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    تبدو البيانات كما يلي:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. استورد الآن عدة مكتبات أخرى:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. قسّم إحداثيي X وy إلى إطاري بيانات للتدريب. `cuisine` يمكن أن يكون إطار بيانات التسميات:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    ستبدو النتيجة كما يلي:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. احذف `Unnamed: 0` عمود و `cuisine` عمود، وسمِّ `drop()`. احفظ بقية البيانات كميزات قابلة للتدريب:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    تبدو ميزاتك كما يلي:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

أنت الآن مستعد لتدريب نموذجك!

## اختيار المصنّف

بعد أن أصبحت بياناتك نظيفة وجاهزة للتدريب، عليك أن تقرر الخوارزمية التي ستستخدمها لهذه المهمة. 

يصنّف Scikit-learn مهام التصنيف ضمن التعلّم الخاضع للإشراف، وستجد في هذه الفئة طرقًا عديدة لإجراء التصنيف. [التنوع](https://scikit-learn.org/stable/supervised_learning.html) محير جدًا للوهلة الأولى. تتضمن الطرق التالية تقنيات تصنيف:

- النماذج الخطية
- آلات المتجهات الداعمة
- الانحدار المتدرج العشوائي
- أقرب الجيران
- العمليات الغاوسية
- أشجار القرار
- طرق التجميع (مصنّف التصويت)
- خوارزميات متعددة الفئات ومتعددة المخرجات (التصنيف متعدد الفئات ومتعدد التسميات، والتصنيف متعدد الفئات ومتعدد المخرجات)

> يمكنك أيضًا استخدام [الشبكات العصبية لتصنيف البيانات](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)، لكن ذلك خارج نطاق هذا الدرس.

### أي مصنّف تختار؟

إذًا، أي مصنّف ينبغي أن تختار؟ غالبًا ما تكون تجربة عدة مصنّفات والبحث عن نتيجة جيدة طريقةً لاختبار ذلك. يوفّر Scikit-learn [مقارنة جنبًا إلى جنب](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) على مجموعة بيانات مُنشأة، تقارن بين KNeighbors وSVC بطريقتين وGaussianProcessClassifier وDecisionTreeClassifier وRandomForestClassifier وMLPClassifier وAdaBoostClassifier وGaussianNB وQuadraticDiscrinationAnalysis، وتعرض النتائج بشكل مرئي: 

![مقارنة بين المصنّفات](../../../../translated_images/ar/comparison.edfab56193a85e7f.webp)
> رسوم بيانية أُنشئت من وثائق Scikit-learn

> تحل AutoML هذه المشكلة بسهولة من خلال إجراء هذه المقارنات في السحابة، ما يتيح لك اختيار أفضل خوارزمية لبياناتك. جرّبها [من هنا](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### نهج أفضل

لكن بدلًا من التخمين العشوائي، من الأفضل اتباع الأفكار الواردة في [ورقة غش تعلّم الآلة](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)القابلة للتنزيل. نكتشف هنا أن لدينا بعض الخيارات لمسألتنا متعددة الفئات:

![ورقة غش للمسائل متعددة الفئات](../../../../translated_images/ar/cheatsheet.07a475ea444d2223.webp)
> قسم من ورقة غش الخوارزميات من Microsoft، يوضّح خيارات التصنيف متعدد الفئات

✅ نزّل ورقة الغش هذه واطبعها وعلّقها على حائطك!

### الاستدلال

لنرَ إن كان بإمكاننا استنتاج النهج المناسب من بين الخيارات المختلفة، مع مراعاة القيود التي لدينا:

- **الشبكات العصبية ثقيلة جدًا**. نظرًا إلى أن مجموعة بياناتنا نظيفة لكنها صغيرة، وإلى أننا نجري التدريب محليًا باستخدام دفاتر الملاحظات، فإن الشبكات العصبية ثقيلة جدًا لهذه المهمة.
- **يتطلب المصنّف ثنائي الفئات استراتيجية متعددة الفئات**. يمكننا استخدام استراتيجية واحد مقابل البقية لتدريب مصنّف ثنائي لكل مطبخ في مقابل جميع المطابخ الأخرى.
- **قد تنجح شجرة القرار أو الانحدار اللوجستي**. قد تنجح شجرة القرار، أو الانحدار اللوجستي مع بيانات متعددة الفئات. 
- **تحل أشجار القرار المعززة متعددة الفئات مشكلة مختلفة**. تُعد شجرة القرار المعززة متعددة الفئات الأنسب للمهام غير المعلمية، مثل المهام المصممة لإنشاء التصنيفات الترتيبية، لذا فهي غير مفيدة لنا.

### استخدام Scikit-learn 

سنستخدم Scikit-learn لتحليل بياناتنا. لكن توجد طرق عديدة لاستخدام الانحدار اللوجستي في Scikit-learn. ألقِ نظرة على [المعلمات التي ينبغي تمريرها](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

علينا اختيار استراتيجية متعددة الفئات و `solver` عندما نطلب من Scikit-learn تنفيذ الانحدار اللوجستي. يحدد المحلِّل الخوارزمية المستخدمة لملاءمة النموذج. وقد أُهمل المعامل `multi_class` في Scikit-learn 1.5 وأُزيل منذ ذلك الحين، لذا نستخدم `OneVsRestClassifier` لاختيار استراتيجية واحد مقابل البقية صراحةً.

وفقًا للوثائق، في حالة تعدد الفئات، تقوم خوارزمية التدريب بما يلي:

- **تستخدم استراتيجية واحد مقابل البقية (OvR) عندما** يُغلّف داخل `LogisticRegression` . يدرّب ذلك مصنّفًا ثنائيًا واحدًا لكل فئة، ويتيح لنا استخدام المحلِّل [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)، الذي لا يدعم إلا التصنيف الثنائي. `liblinear` تستخدم خسارة الانتروبيا المتقاطعة متعددة الحدود
- **عندما** يُستخدم مباشرةً مع محلِّل يدعم التصنيف متعدد الفئات، مثل `LogisticRegression` أو `lbfgs`, `sag`, `saga`. `newton-cg`.

> 🎓 يمكن أن تكون «الاستراتيجية» هنا إما «ovr» (واحد مقابل البقية) أو «متعدد الحدود». نظرًا إلى أن الانحدار اللوجستي مصمم في الأساس لدعم التصنيف الثنائي، تتيح له هذه الاستراتيجيات التعامل بصورة أفضل مع مهام التصنيف متعدد الفئات. [المصدر](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 يُعرّف «المحلِّل» بأنه «الخوارزمية المستخدمة في مسألة التحسين». [المصدر](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

يوفّر Scikit-learn هذا الجدول لتوضيح كيفية تعامل المحلِّلات مع التحديات المختلفة التي تطرحها أنواع هياكل البيانات المتنوعة:

![المحلِّلات](../../../../translated_images/ar/solvers.5fc648618529e627.webp)

## تمرين - تقسيم البيانات

يمكننا التركيز على الانحدار اللوجستي في أول تجربة تدريب، إذ إنك تعلمت عنه مؤخرًا في درس سابق.
قسّم بياناتك إلى مجموعتي تدريب واختبار باستدعاء `train_test_split()`، مع الحفاظ على نسب الفئات باستخدام `stratify`. ثم طبّق SMOTE على بيانات التدريب فقط:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

لا تُعِد أخذ العينات من مجموعة الاختبار مطلقًا: ينبغي أن تحتوي على الوصفات الأصلية فقط، بتوزيع فئاتها الطبيعي. فتطبيق SMOTE قبل التقسيم يؤدي إلى تسرّب المعلومات بين مجموعتي التدريب والاختبار، وقد يرفع درجات التقييم بشكل مضلل.

## تمرين - تطبيق الانحدار اللوجستي

بما أنك تتعامل مع حالة متعددة الفئات، عليك اختيار أي _استراتيجية_ ستستخدم وأي _محلِّل_ ستضبطه. غلّف LogisticRegression داخل OneVsRestClassifier واستخدم محلِّل **liblinear** للتدريب.

1. أنشئ نموذج انحدار لوجستي واحد مقابل البقية، واضبط المحلِّل على `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ جرّب محلِّلًا مختلفًا مثل `lbfgs`، الذي يُضبط غالبًا كقيمة افتراضية

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. يمكنك مشاهدة هذا النموذج أثناء العمل من خلال اختبار صف واحد من البيانات (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    تُطبع النتيجة:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ جرّب رقم صف مختلفًا وتحقّق من النتائج

1. للتعمق أكثر، يمكنك التحقق من دقة هذا التنبؤ:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    تُطبع النتيجة — التخمين الأفضل هو المطبخ الكوري، باحتمالية مرتفعة:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. احصل على مزيد من التفاصيل بطباعة تقرير التصنيف، كما فعلت في دروس الانحدار:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | الدقة | الاستدعاء | درجة F1 | الدعم |
    | ------------ | --------- | ------ | -------- | ------- |
    | صيني      | 0.72      | 0.71   | 0.72     | 133     |
    | هندي       | 0.92      | 0.95   | 0.94     | 179     |
    | ياباني     | 0.62      | 0.68   | 0.65     | 96      |
    | كوري       | 0.85      | 0.77   | 0.81     | 240     |
    | تايلاندي         | 0.70      | 0.77   | 0.73     | 87      |
    | الدقة     |           |        | 0.79     | 735     |
    | المتوسط الكلي    | 0.76      | 0.78   | 0.77     | 735     |
    | المتوسط المرجّح | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 تحدٍّ

في هذا الدرس، استخدمت بياناتك المنظّفة لبناء نموذج تعلّم آلي يمكنه التنبؤ بالمطبخ الوطني استنادًا إلى مجموعة من المكونات. خذ بعض الوقت للاطلاع على الخيارات العديدة التي توفرها Scikit-learn لتصنيف البيانات. تعمّق في مفهوم 'solver' لفهم ما يحدث خلف الكواليس.

## [اختبار ما بعد المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## مراجعة ودراسة ذاتية

تعمّق قليلًا في الرياضيات وراء الانحدار اللوجستي في [هذا الدرس](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## الواجب 

[ادرس خوارزميات solver](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->