# إنشاء نموذج انحدار باستخدام Scikit-learn: إعداد البيانات وتمثيلها بصريًا

![رسم معلوماتي عن تصور البيانات](../../../../translated_images/ar/data-visualization.54e56dded7c1a804.webp)

رسم معلوماتي من إعداد [داساني ماديبالي](https://twitter.com/dasani_decoded)

## [اختبار ما قبل الدرس](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [هذا الدرس متاح بلغة R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## مقدمة

بعد أن أصبحت الآن مستعدًا باستخدام الأدوات اللازمة للبدء في إنشاء نماذج التعلم الآلي باستخدام Scikit-learn، يمكنك البدء في طرح الأسئلة على بياناتك. من المهم جدًا، أثناء العمل على البيانات وتطبيق حلول التعلم الآلي، أن تفهم كيفية طرح السؤال المناسب للكشف عن إمكانات مجموعة بياناتك.

ستتعلم في هذا الدرس ما يلي:

- كيفية إعداد بياناتك لإنشاء النماذج.
- كيفية استخدام Matplotlib لتمثيل البيانات بصريًا.
- كيفية استخدام Seaborn لتمثيل البيانات بصريًا بطريقة أكثر تعبيرًا.

## طرح السؤال المناسب على بياناتك

يحدد السؤال الذي تريد الإجابة عنه نوع خوارزميات التعلم الآلي التي ستستخدمها. وتعتمد جودة الإجابة التي تحصل عليها بدرجة كبيرة على طبيعة بياناتك.

ألقِ نظرة على [البيانات](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) المقدمة لهذا الدرس. يمكنك فتح ملف .csv هذا في VS Code. تكفي نظرة سريعة لتلاحظ وجود خلايا فارغة ومزيج من البيانات النصية والرقمية. وهناك أيضًا عمود غريب يُسمى 'Package'، تتنوع بياناته بين 'sacks' و'bins' وقيم أخرى. في الواقع، البيانات فوضوية بعض الشيء.

[![التعلم الآلي للمبتدئين - كيفية تحليل مجموعة بيانات وتنظيفها](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 انقر على الصورة أعلاه لمشاهدة فيديو قصير يشرح إعداد البيانات لهذا الدرس.

في الواقع، ليس من الشائع أن تحصل على مجموعة بيانات جاهزة تمامًا للاستخدام الفوري في إنشاء نموذج تعلم آلي. ستتعلم في هذا الدرس كيفية إعداد مجموعة بيانات خام باستخدام مكتبات Python القياسية. وستتعلم أيضًا تقنيات متنوعة لتمثيل البيانات بصريًا.

## دراسة حالة: «سوق اليقطين»

ستجد في هذا المجلد ملف .csv في المجلد الجذر `data` يُسمى [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) الذي يتضمن 1757 سطرًا من البيانات حول سوق اليقطين، مصنفة في مجموعات بحسب المدينة. هذه بيانات خام مستخرجة من [التقارير القياسية لأسواق المحطات الطرفية للمحاصيل المتخصصة](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) التي توزعها وزارة الزراعة الأمريكية.

### إعداد البيانات

هذه البيانات متاحة للعموم. ويمكن تنزيلها في ملفات منفصلة عديدة، ملف لكل مدينة، من موقع USDA. ولتجنب التعامل مع عدد كبير من الملفات المنفصلة، جمعنا بيانات جميع المدن في جدول بيانات واحد، ولذلك فقد سبق أن _أعددنا_ البيانات قليلًا. والآن، دعونا نلقي نظرة فاحصة عليها.

### بيانات اليقطين - استنتاجات أولية

ما الذي تلاحظه في هذه البيانات؟ لقد رأيت بالفعل أنها تتضمن مزيجًا من النصوص والأرقام والخلايا الفارغة والقيم الغريبة التي تحتاج إلى فهمها.

ما السؤال الذي يمكنك طرحه على هذه البيانات باستخدام تقنية الانحدار؟ ما رأيك في «توقّع سعر اليقطين المعروض للبيع خلال شهر معين»؟ عند النظر إلى البيانات مجددًا، ستلاحظ بعض التغييرات التي تحتاج إلى إجرائها لإنشاء بنية البيانات اللازمة لهذه المهمة.
## تمرين - تحليل بيانات اليقطين

لنستخدم [Pandas](https://pandas.pydata.org/), (وهو اختصار لاسم `Python Data Analysis`) أداة مفيدة جدًا لتشكيل البيانات وتحليل بيانات اليقطين هذه وإعدادها.

### أولًا، تحقق من التواريخ المفقودة

عليك أولًا اتخاذ خطوات للتحقق من وجود تواريخ مفقودة:

1. حوّل التواريخ إلى تنسيق الشهر (هذه تواريخ أمريكية، لذا يكون تنسيقها `MM/DD/YYYY`).
2. استخرج الشهر إلى عمود جديد.

افتح الملف _notebook.ipynb_ في Visual Studio Code واستورد جدول البيانات إلى إطار بيانات Pandas جديد.

1. استخدم الدالة `head()` لعرض الصفوف الخمسة الأولى.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ ما الدالة التي ستستخدمها لعرض الصفوف الخمسة الأخيرة؟

1. تحقق من وجود بيانات مفقودة في إطار البيانات الحالي:

    ```python
    pumpkins.isnull().sum()
    ```

    توجد بيانات مفقودة، لكن ربما لا تؤثر في المهمة التي نعمل عليها.

1. لتسهيل التعامل مع إطار البيانات، اختر الأعمدة التي تحتاج إليها فقط باستخدام الدالة `loc` التي تستخرج مجموعة من الصفوف من إطار البيانات الأصلي (الممررة بوصفها المعلمة الأولى) والأعمدة (الممررة بوصفها المعلمة الثانية). ويعني التعبير `:` في المثال أدناه «كل الصفوف».

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### ثانيًا، حدّد متوسط سعر اليقطين

فكّر في كيفية تحديد متوسط سعر اليقطين في شهر معين. ما الأعمدة التي ستختارها لهذه المهمة؟ تلميح: ستحتاج إلى 3 أعمدة.

الحل: احسب متوسط العمودين `Low Price` و `High Price` لملء عمود Price الجديد، وحوّل عمود Date ليعرض الشهر فقط. ولحسن الحظ، لا توجد بيانات مفقودة في التواريخ أو الأسعار، وفقًا للفحص السابق.

1. لحساب المتوسط، أضف التعليمة البرمجية التالية:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ يمكنك طباعة أي بيانات تريد التحقق منها باستخدام `print(month)`.

2. والآن، انسخ بياناتك المحوّلة إلى إطار بيانات Pandas جديد:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    ستُظهر طباعة إطار البيانات مجموعة بيانات نظيفة ومرتبة يمكنك استخدامها لإنشاء نموذج الانحدار الجديد.

### لكن انتظر! هناك أمر غريب هنا

إذا نظرت إلى عمود `Package` ، فستجد أن اليقطين يُباع بأشكال مختلفة عديدة. يُباع بعضه بمقاييس '1 1/9 bushel'، وبعضه بمقاييس '1/2 bushel'، وبعضه بالحبة أو بالرطل، وبعضه في صناديق كبيرة بعروض متفاوتة.

> يبدو أن وزن اليقطين يصعب توحيده

عند التعمق في البيانات الأصلية، من المثير للاهتمام أن كل ما تكون قيمته `Unit of Sale` هي 'EACH' أو 'PER BIN' له أيضًا نوع `Package` بوصة لكل وحدة أو صندوق لكل وحدة أو «حبة». يبدو أن وزن اليقطين يصعب توحيده، لذا لِنُصفِّ البيانات ونختَر اليقطين الذي تحتوي قيمة العمود `Package` لديه على السلسلة النصية 'bushel'.

1. أضف عامل تصفية في أعلى الملف، أسفل استيراد ملف .csv الأولي:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    إذا طبعت البيانات الآن، فسترى أنك تحصل على نحو 415 صفًا فقط، وهي الصفوف التي تحتوي على بيانات اليقطين المباع بالبوشل.

### لكن انتظر! هناك أمر آخر يجب فعله

هل لاحظت اختلاف كمية البوشل من صف إلى آخر؟ عليك توحيد الأسعار بحيث تعرض السعر لكل بوشل، لذا أجرِ بعض العمليات الحسابية لتوحيدها.

1. أضف هذه الأسطر بعد الكتلة التي تنشئ إطار البيانات new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ وفقًا لموقع [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)، يعتمد وزن البوشل على نوع المنتج، لأنه وحدة قياس للحجم. «من المفترض، على سبيل المثال، أن يزن بوشل الطماطم 56 رطلًا... تشغل الأوراق والخضراوات حيزًا أكبر مع وزن أقل، لذا لا يتجاوز وزن بوشل السبانخ 20 رطلًا». الأمر معقد إلى حد كبير! دعنا لا نهتم بتحويل البوشل إلى أرطال، ونحسب السعر لكل بوشل بدلًا من ذلك. ومع ذلك، تُظهر لنا هذه الدراسة لبوشل اليقطين مدى أهمية فهم طبيعة بياناتك!

يمكنك الآن تحليل الأسعار لكل وحدة استنادًا إلى قياسها بالبوشل. وإذا طبعت البيانات مرة أخرى، فسترى كيف جرى توحيدها.

✅ هل لاحظت أن اليقطين المباع بنصف بوشل باهظ الثمن؟ هل يمكنك معرفة السبب؟ تلميح: اليقطينات الصغيرة أغلى بكثير من الكبيرة، على الأرجح لأن عددها في البوشل الواحد أكبر بكثير، نظرًا إلى المساحة غير المستغلة التي تشغلها يقطينة كبيرة مجوفة لصنع الفطائر.

## استراتيجيات التصور البصري

من أدوار عالم البيانات توضيح جودة البيانات التي يعمل عليها وطبيعتها. ولتحقيق ذلك، غالبًا ما ينشئ تصورات بصرية جذابة، مثل الرسوم والمخططات والتمثيلات البيانية التي تعرض جوانب مختلفة من البيانات. وبهذه الطريقة، يمكنه إظهار العلاقات والفجوات بصريًا، وهي أمور يصعب اكتشافها بطرق أخرى.

[![التعلم الآلي للمبتدئين - كيفية تمثيل البيانات بصريًا باستخدام Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 انقر على الصورة أعلاه لمشاهدة فيديو قصير يشرح كيفية تمثيل بيانات هذا الدرس بصريًا.

يمكن أن تساعد التصورات البصرية أيضًا في تحديد تقنية التعلم الآلي الأنسب للبيانات. فعلى سبيل المثال، يشير المخطط المبعثر الذي يبدو أن نقاطه تتبع خطًا إلى أن البيانات مناسبة لتطبيق الانحدار الخطي.

إحدى مكتبات تصور البيانات بصريًا التي تعمل جيدًا في دفاتر Jupyter هي [Matplotlib](https://matplotlib.org/) (التي شاهدتها أيضًا في الدرس السابق).

> اكتسب مزيدًا من الخبرة في تصور البيانات بصريًا من خلال [هذه الدروس التعليمية](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## تمرين - التجربة باستخدام Matplotlib

حاول إنشاء بعض الرسوم الأساسية لعرض إطار البيانات الجديد الذي أنشأته للتو. ما الذي سيعرضه مخطط خطي أساسي؟

1. استورد Matplotlib في أعلى الملف، أسفل استيراد Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. أعِد تشغيل دفتر الملاحظات بأكمله لتحديثه.
1. أضف في أسفل دفتر الملاحظات خليةً لتمثيل البيانات بصندوق:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![مخطط مبعثر يوضح العلاقة بين السعر والشهر](../../../../translated_images/ar/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### اجعله مفيدًا

لعرض بيانات مفيدة في المخططات، تحتاج عادةً إلى تجميع البيانات بطريقة ما. لننشئ مخططًا يعرض الأشهر على المحور y، ويبيّن توزيع البيانات.

1. أضف خلية لإنشاء مخطط أعمدة مجمّع:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![مخطط أعمدة يوضح العلاقة بين السعر والشهر](../../../../translated_images/ar/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## تمرين - التجربة باستخدام Seaborn

تتميز Matplotlib بقوة كبيرة، لكن قد يتطلب إنشاء مخطط مصقول باستخدامها كتابة الكثير من التعليمات البرمجية. [Seaborn](https://seaborn.pydata.org/) هي مكتبة مبنية _على_ Matplotlib، ومصممة لتصور البيانات الإحصائية. وهي تعمل مباشرةً مع إطارات بيانات Pandas، وتطبق أنماطًا افتراضية جذابة، وتتيح لك إنشاء مخططات غنية بالمعلومات باستخدام قدر أقل بكثير من التعليمات البرمجية. وبما أن Seaborn تُرجع كائنات Matplotlib، فلا يزال بإمكانك استخدام كل ما تعرفه عن Matplotlib لضبط النتيجة بدقة.

> إذا لم تكن قد ثبّت Seaborn بالفعل، فثبّته باستخدام `pip install seaborn`.

1. استورد Seaborn في أعلى دفتر الملاحظات، أسفل المكتبات الأخرى. ومن المعتاد استيرادها باسم `sns`:

    ```python
    import seaborn as sns
    ```

### المخططات المبعثرة لإظهار العلاقات

يتمثل جزء كبير من استكشاف البيانات قبل إنشاء نموذج في البحث عن _العلاقات_ بين المتغيرات. ويُعد [المخطط المبعثر](https://en.wikipedia.org/wiki/Scatter_plot) من أفضل الأدوات لذلك: فإذا بدت النقاط وكأنها تتبع خطًا، فقد يكون المتغيران مترابطين، وهذا مؤشر جيد على إمكانية استخدام نموذج انحدار خطي.

1. أعِد إنشاء المخطط المبعثر للعلاقة بين السعر والشهر الذي أنشأته سابقًا، ولكن هذه المرة باستخدام دالة Seaborn المسماة [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (المخطط العلائقي)، التي تعمل مباشرةً مع أعمدة إطار بياناتك:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![مخطط مبعثر من Seaborn يوضح العلاقة بين السعر والشهر](../../../../translated_images/ar/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. يمكنك التبديل إلى مخطط خطي بتمرير `kind="line"`. بل إن Seaborn ترسم نطاقًا مظللًا يوضح فترة الثقة حول الخط:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![مخطط خطي من Seaborn يوضح العلاقة بين السعر والشهر](../../../../translated_images/ar/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### مخططات الأعمدة لعرض التوزيعات

سبق أن جمّعت البيانات يدويًا لإنشاء مخطط أعمدة باستخدام Matplotlib. ويمكن لـ Seaborn [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (رسم بياني فئوي) أن يتولى التجميع وحساب القيم المجمّعة نيابةً عنك. افتراضيًا، `kind="bar"` يعرض متوسط كل فئة، إلى جانب خط أسود يشير إلى فترة الثقة.

1. أنشئ مخطط أعمدة لمتوسط السعر لكل شهر:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![مخطط أعمدة من Seaborn يوضح توزيع الأسعار حسب الشهر](../../../../translated_images/ar/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### الخرائط الحرارية لعرض الارتباطات

تقارن المخططات المبعثرة بين متغيرين في كل مرة. وعندما يكون لديك عدة أعمدة رقمية، تتيح لك [الخريطة الحرارية](https://en.wikipedia.org/wiki/Heat_map) عرض قوة العلاقة بين _كل_ زوج من الأعمدة دفعةً واحدة. وهذه طريقة شائعة لمعرفة الميزات الأكثر ارتباطًا قبل اختيار ما ستُدخله إلى النموذج (ويُستخدم النوع نفسه من المخططات لاحقًا لعرض مصفوفات الالتباس في التصنيف).

1. أنشئ مصفوفة ارتباط باستخدام Pandas، ثم ارسمها باستخدام [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). يتيح الخيار `annot=True` طباعة قيم الارتباط في كل خلية:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![خريطة حرارية من Seaborn توضح الارتباطات بين الأعمدة الرقمية](../../../../translated_images/ar/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib أم Seaborn؟

من المفيد معرفة المكتبتين كلتيهما:

- **تمنحك Matplotlib** تحكمًا دقيقًا في كل عنصر من عناصر المخطط، وهي الأساس الذي تعتمد عليه تقريبًا جميع مكتبات الرسم الأخرى في Python.
- **توفر Seaborn** دوالًا ذات مستوى أعلى وإعدادات افتراضية جذابة للمخططات الإحصائية، وتعمل مباشرةً مع إطارات البيانات، وغالبًا ما تكون أسرع في التحليل الاستكشافي للبيانات.

من الممارسات الشائعة استخدام Seaborn لاستكشاف بياناتك بسرعة، ثم الانتقال إلى Matplotlib عندما تحتاج إلى تخصيص التفاصيل.

---

## 🚀تحدٍّ

استكشف أنواع التصورات المختلفة التي توفرها Matplotlib وSeaborn. ما الأنواع الأنسب لمشكلات الانحدار؟

## [اختبار ما بعد المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## مراجعة ودراسة ذاتية

اطّلع على الطرق العديدة لتصوير البيانات. أعدّ قائمة بمكتبات التصوير المختلفة، وحدد الأنسب منها لأنواع المهام المختلفة، مثل التصورات ثنائية الأبعاد مقابل ثلاثية الأبعاد. ما الذي تكتشفه؟

## الواجب

[استكشاف التصورات](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->