# مقدمة إلى التصنيف

في هذه الدروس الأربعة، ستستكشف محورًا أساسيًا من محاور تعلّم الآلة التقليدي، وهو _التصنيف_. سنشرح كيفية استخدام خوارزميات تصنيف متنوعة على مجموعة بيانات تضم أطباقًا شهية من آسيا والهند. نأمل أن تكون جائعًا!

![رشة صغيرة!](../../../../translated_images/ar/pinch.1b035ec9ba7e0d40.webp)

> احتفِ بالمأكولات الآسيوية المتنوعة في هذه الدروس! الصورة من [جين لوبر](https://twitter.com/jenlooper)

التصنيف هو شكل من أشكال [التعلّم الخاضع للإشراف](https://wikipedia.org/wiki/Supervised_learning) الذي يشترك كثيرًا مع تقنيات الانحدار. إذا كان تعلّم الآلة يدور حول التنبؤ بقيم أو أسماء للأشياء باستخدام مجموعات البيانات، فإن التصنيف ينقسم عمومًا إلى مجموعتين: _التصنيف الثنائي_ و _التصنيف متعدد الفئات_.

[![مقدمة إلى التصنيف](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 انقر على الصورة أعلاه لمشاهدة فيديو: يقدّم جون غوتاغ من MIT التصنيف

تذكّر:

- **ساعدك الانحدار الخطي** على التنبؤ بالعلاقات بين المتغيرات وإجراء تنبؤات دقيقة حول الموضع الذي ستقع فيه نقطة بيانات جديدة بالنسبة إلى ذلك الخط. لذا، يمكنك مثلًا التنبؤ _بسعر اليقطينة في سبتمبر مقارنةً بديسمبر_, على سبيل المثال.
- **ساعدك الانحدار اللوجستي** على اكتشاف «الفئات الثنائية»: عند هذا السعر، _هل هذه اليقطينة برتقالية أم غير برتقالية_?

يستخدم التصنيف خوارزميات متنوعة لتحديد طرق أخرى لمعرفة تسمية نقطة بيانات أو فئتها. لنعمل على بيانات المأكولات هذه ونرى ما إذا كان بإمكاننا، من خلال ملاحظة مجموعة من المكونات، تحديد المطبخ الذي تنتمي إليه.

## [اختبار ما قبل الدرس](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [هذا الدرس متاح بلغة R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### مقدمة

يُعدّ التصنيف أحد الأنشطة الأساسية التي يقوم بها باحث تعلّم الآلة وعالم البيانات. فمن التصنيف الأساسي لقيمة ثنائية («هل هذا البريد الإلكتروني غير مرغوب فيه أم لا؟»)إلى تصنيف الصور وتقسيمها المعقد باستخدام الرؤية الحاسوبية، من المفيد دائمًا أن تكون قادرًا على فرز البيانات إلى فئات وطرح الأسئلة بشأنها.

ولصياغة العملية بطريقة علمية أكثر، تنشئ طريقة التصنيف نموذجًا تنبؤيًا يمكّنك من تحديد العلاقة بين متغيرات الإدخال ومتغيرات الإخراج.

![التصنيف الثنائي مقابل التصنيف متعدد الفئات](../../../../translated_images/ar/binary-multiclass.b56d0c86c81105a6.webp)

> مشكلات التصنيف الثنائي ومتعدد الفئات التي تتعامل معها خوارزميات التصنيف. الرسم المعلوماتي من [جين لوبر](https://twitter.com/jenlooper)

قبل أن نبدأ بتنظيف بياناتنا وتصويرها وإعدادها لمهام تعلّم الآلة، لنتعرّف قليلًا على الطرق المختلفة التي يمكن بها الاستفادة من تعلّم الآلة لتصنيف البيانات.

مشتق من [الإحصاء](https://wikipedia.org/wiki/Statistical_classification)يستخدم التصنيف بتعلّم الآلة التقليدي خصائص مثل `smoker`, `weight`، و `age` لتحديد _احتمالية الإصابة بالمرض X_. وباعتبارها تقنية تعلّم خاضعًا للإشراف، تشبه تمارين الانحدار التي أجريتها سابقًا، تكون بياناتك موسومة، وتستخدم خوارزميات تعلّم الآلة هذه التسميات لتصنيف الفئات والتنبؤ بها (أو «الخصائص») في مجموعة بيانات وإسنادها إلى مجموعة أو نتيجة.

✅ خصّص لحظة لتخيّل مجموعة بيانات عن المأكولات. ما الأسئلة التي يمكن لنموذج متعدد الفئات الإجابة عنها؟ وما الأسئلة التي يمكن لنموذج ثنائي الإجابة عنها؟ ماذا لو أردت تحديد ما إذا كان من المرجح أن يستخدم مطبخ معيّن الحلبة؟ وماذا لو أردت معرفة ما إذا كان بإمكانك، عند إعطائك كيسًا من البقالة مليئًا باليانسون النجمي والخرشوف والقرنبيط والفجل الحار، إعداد طبق هندي نموذجي؟

[![سلال الألغاز الغريبة](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 انقر على الصورة أعلاه لمشاهدة فيديو. تتمحور فكرة برنامج «Chopped» حول «سلة المكونات الغامضة»، حيث يتعين على الطهاة إعداد طبق من اختيار عشوائي للمكونات. لا شك أن نموذجًا لتعلّم الآلة كان سيساعد!

## مرحبًا أيها «المُصنِّف»

السؤال الذي نريد طرحه بشأن مجموعة بيانات المأكولات هذه هو في الواقع سؤال **متعدد الفئات**, لأن لدينا عدة مطابخ وطنية محتملة للعمل عليها. عند إعطاء مجموعة من المكونات، إلى أيٍّ من هذه الفئات العديدة ستنتمي البيانات؟

توفّر Scikit-learn عدة خوارزميات مختلفة لتصنيف البيانات، بحسب نوع المشكلة التي تريد حلها. في الدرسين التاليين، ستتعرّف على بعض هذه الخوارزميات.

## تمرين - تنظيف بياناتك وموازنتها

المهمة الأولى قبل بدء هذا المشروع هي تنظيف بياناتك واستكشاف كيفية **موازنتها** ابدأ بالملف الفارغ _notebook.ipynb_ الموجود في جذر هذا المجلد.

أول ما عليك تثبيته هو [imblearn](https://imbalanced-learn.org/stable/). وهي حزمة من Scikit-learn تتيح لك موازنة البيانات على نحو أفضل (ستتعلّم المزيد عن هذه المهمة بعد قليل).

1. لتثبيت `imblearn`شغّل `pip install`على النحو التالي:

    ```python
    pip install imblearn
    ```

1. استورد الحزم اللازمة لاستيراد بياناتك وتصويرها، واستورد أيضًا `SMOTE` from `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    أصبحت الآن جاهزًا لاستيراد البيانات وقراءتها في الخطوة التالية.

1. المهمة التالية هي استيراد البيانات:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   باستخدام `read_csv()` ستقرأ محتوى ملف CSV _cusines.csv_ وتضعه في المتغير `df`.

1. تحقّق من أبعاد البيانات:

    ```python
    df.head()
    ```

   تبدو الصفوف الخمسة الأولى كما يلي:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. احصل على معلومات عن هذه البيانات باستدعاء `info()`:

    ```python
    df.info()
    ```

    تبدو مخرجاتك كما يلي:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## تمرين - التعرّف على المأكولات

الآن يصبح العمل أكثر تشويقًا. لنتعرّف على توزيع البيانات بحسب نوع المأكولات 

1. ارسم البيانات على شكل أعمدة باستدعاء `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![توزيع بيانات المأكولات](../../../../translated_images/ar/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. اكتشف مقدار البيانات المتاحة لكل نوع من المأكولات واطبعها:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    تبدو المخرجات كما يلي:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## اكتشاف المكونات

يمكنك الآن التعمق في البيانات والتعرّف على المكونات المعتادة لكل مطبخ. ينبغي إزالة البيانات المتكررة التي تسبب الالتباس بين المطابخ، لذا لنتعرّف على هذه المشكلة.

1. أنشئ دالة `create_ingredient()` في Python لإنشاء إطار بيانات للمكونات. ستبدأ هذه الدالة بإسقاط عمود غير مفيد، ثم ترتّب المكونات بحسب عدد مرات ظهورها:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   يمكنك الآن استخدام هذه الدالة لمعرفة أكثر عشرة مكونات شيوعًا بحسب المطبخ.

1. استدعِ `create_ingredient()` وارسمها باستدعاء `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![التايلاندية](../../../../translated_images/ar/thai.0269dbab2e78bd38.webp)

1. افعل الشيء نفسه مع البيانات اليابانية:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![اليابانية](../../../../translated_images/ar/japanese.30260486f2a05c46.webp)

1. والآن مكونات المطبخ الصيني:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![الصينية](../../../../translated_images/ar/chinese.e62cafa5309f111a.webp)

1. ارسم المكونات الهندية:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![الهندية](../../../../translated_images/ar/indian.2c4292002af1a1f9.webp)

1. وأخيرًا، ارسم المكونات الكورية:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![الكورية](../../../../translated_images/ar/korean.4a4f0274f3d9805a.webp)

1. والآن، أسقط المكونات الأكثر شيوعًا التي تسبب الالتباس بين المطابخ المختلفة، وذلك باستدعاء `drop()`: 

   الجميع يحب الأرز والثوم والزنجبيل!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## موازنة مجموعة البيانات

بعد أن نظّفت البيانات، استخدم [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) ، أي «تقنية توليد عينات الأقلية الاصطناعية»، لموازنتها.

هذا للعرض التوضيحي فقط: سنحفظ البيانات الأصلية المنظّفة، وليس هذه العينات الاصطناعية. في الدروس التالية، قسّم البيانات أولًا وطبّق SMOTE على مجموعة التدريب فقط. تؤدي إعادة أخذ العينات قبل التقسيم إلى تسرب المعلومات بين عينات التدريب والاختبار، وقد ترفع درجات التقييم. ينبغي أن تحتوي مجموعة الاختبار على عينات أصلية فقط، بتوزيع الفئات الطبيعي. وللتحقق المتقاطع، استخدم `imblearn` مسار عمل بحيث لا يعمل SMOTE إلا ضمن كل طية تدريب.

1. استدعِ `fit_resample()`، إذ تولّد هذه الاستراتيجية عينات جديدة عن طريق الاستيفاء.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    ستحصل على نتائج أفضل عند تصنيف بياناتك إذا وازنتها. فكّر في التصنيف الثنائي. إذا كانت معظم بياناتك تنتمي إلى فئة واحدة، فسيتنبأ نموذج تعلّم الآلة بهذه الفئة بوتيرة أكبر لمجرد أن بياناتها أكثر. تساعد موازنة البيانات على معالجة أي انحراف وإزالة هذا الاختلال. 

1. يمكنك الآن التحقق من أعداد التسميات لكل مكوّن:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    تبدو مخرجاتك كما يلي:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    أصبحت البيانات نظيفة ومتوازنة وشهية للغاية! 

1. الخطوة الأخيرة هي دمج التسميات الأصلية والخصائص المنظّفة، مع الاحتفاظ بالبيانات غير المتوازنة لاستخدامها في الدروس المستقبلية:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. يمكنك إلقاء نظرة أخرى على البيانات باستخدام `cleaned_df.head()` و `cleaned_df.info()`. احفظ نسخة من هذه البيانات لاستخدامها في الدروس المستقبلية:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    يمكنك الآن العثور على ملف CSV الجديد هذا في مجلد البيانات الجذر.

---

## 🚀تحدٍّ

يحتوي هذا المنهج على عدة مجموعات بيانات مثيرة للاهتمام. استكشف `data` المجلدات، وتحقّق مما إذا كان بعضها يحتوي على مجموعات بيانات مناسبة للتصنيف الثنائي أو متعدد الفئات. ما الأسئلة التي ستطرحها بشأن مجموعة البيانات هذه؟

## [اختبار ما بعد الدرس](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## مراجعة ودراسة ذاتية

استكشف واجهة برمجة التطبيقات الخاصة بـSMOTE. ما حالات الاستخدام الأنسب لها؟ وما المشكلات التي تحلها؟

## واجب 

[استكشف أساليب التصنيف](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->