# تجميع K-Means

## [اختبار ما قبل الدرس](https://ff-quizzes.netlify.app/en/ml/quiz/29)

في هذا الدرس، ستتعلم كيفية إنشاء العناقيد باستخدام Scikit-learn ومجموعة بيانات الموسيقى النيجيرية التي استوردتها سابقًا. سنتناول أساسيات التجميع باستخدام K-Means. تذكّر أنه، كما تعلمت في الدرس السابق، توجد طرق عديدة للتعامل مع العناقيد، وتعتمد الطريقة التي تستخدمها على بياناتك. سنجرّب K-Means لأنها أكثر تقنيات التجميع شيوعًا. هيا نبدأ!

مصطلحات ستتعرف إليها:

- مقياس الصورة الظلية
- طريقة الكوع
- القصور الذاتي
- التباين

## مقدمة

[التجميع باستخدام K-Means](https://wikipedia.org/wiki/K-means_clustering) هي طريقة مشتقة من مجال معالجة الإشارات. تُستخدم لتقسيم مجموعات البيانات إلى «k» عناقيد باستخدام سلسلة من الملاحظات. وتُسهم كل ملاحظة في تجميع نقطة بيانات معيّنة مع أقرب «متوسط» لها، أو النقطة المركزية للعنقود.

يمكن تصور العناقيد على هيئة [مخططات فورونوي](https://wikipedia.org/wiki/Voronoi_diagram)التي تتضمن نقطة (أو «بذرة») والمنطقة المقابلة لها. 

![مخطط فورونوي](../../../../translated_images/ar/voronoi.1dc1613fb0439b95.webp)

> رسم توضيحي من إعداد [Jen Looper](https://twitter.com/jenlooper)

تُنفَّذ عملية التجميع باستخدام K-Means [على ثلاث خطوات](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. تختار الخوارزمية k نقطة مركزية عن طريق أخذ عينات من مجموعة البيانات. بعد ذلك، تكرّر الخطوات التالية:
    1. تُسنِد كل عينة إلى أقرب مركز عنقود.
    2. تنشئ مراكز جديدة بأخذ متوسط قيم جميع العينات المسندة إلى المراكز السابقة.
    3. ثم تحسب الفرق بين المراكز الجديدة والقديمة، وتكرّر ذلك حتى تستقر المراكز.

من عيوب استخدام K-Means أنك تحتاج إلى تحديد «k»، أي عدد المراكز. ولحسن الحظ، تساعد «طريقة الكوع» على تقدير قيمة ابتدائية مناسبة لـ«k». ستجرّبها بعد قليل.

## المتطلبات المسبقة

ستعمل في هذا الدرس على الملف [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) الذي يتضمن استيراد البيانات والتنظيف الأولي الذي أجريته في الدرس السابق.

## تمرين - التحضير

ابدأ بإلقاء نظرة أخرى على بيانات الأغاني.

1. أنشئ مخططًا صندوقيًا، باستخدام `boxplot()` لكل عمود:

    ```python
    plt.figure(figsize=(20,20), dpi=200)
    
    plt.subplot(4,3,1)
    sns.boxplot(x = 'popularity', data = df)
    
    plt.subplot(4,3,2)
    sns.boxplot(x = 'acousticness', data = df)
    
    plt.subplot(4,3,3)
    sns.boxplot(x = 'energy', data = df)
    
    plt.subplot(4,3,4)
    sns.boxplot(x = 'instrumentalness', data = df)
    
    plt.subplot(4,3,5)
    sns.boxplot(x = 'liveness', data = df)
    
    plt.subplot(4,3,6)
    sns.boxplot(x = 'loudness', data = df)
    
    plt.subplot(4,3,7)
    sns.boxplot(x = 'speechiness', data = df)
    
    plt.subplot(4,3,8)
    sns.boxplot(x = 'tempo', data = df)
    
    plt.subplot(4,3,9)
    sns.boxplot(x = 'time_signature', data = df)
    
    plt.subplot(4,3,10)
    sns.boxplot(x = 'danceability', data = df)
    
    plt.subplot(4,3,11)
    sns.boxplot(x = 'length', data = df)
    
    plt.subplot(4,3,12)
    sns.boxplot(x = 'release_date', data = df)
    ```

    تتضمن هذه البيانات بعض الضوضاء: فعند ملاحظة كل عمود في مخطط صندوقي، يمكنك رؤية القيم الشاذة.

    ![outliers](../../../../translated_images/ar/boxplots.8228c29dabd0f292.webp)

يمكنك استعراض مجموعة البيانات وإزالة هذه القيم الشاذة، لكن ذلك سيجعل البيانات محدودة جدًا.

1. في الوقت الحالي، اختر الأعمدة التي ستستخدمها في تمرين التجميع. اختر أعمدة ذات نطاقات متشابهة، وحوّل العمود `artist_top_genre` إلى بيانات رقمية:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. حان الآن وقت اختيار عدد العناقيد المستهدف. أنت تعلم أن مجموعة البيانات تضم 3 أنواع من الأغاني، لذا لنجرب العدد 3:

    ```python
    from sklearn.cluster import KMeans
    
    nclusters = 3 
    seed = 0
    
    km = KMeans(n_clusters=nclusters, random_state=seed)
    km.fit(X)
    
    # Predict the cluster for each data point
    
    y_cluster_kmeans = km.predict(X)
    y_cluster_kmeans
    ```

سترى مصفوفة مطبوعة تتضمن العناقيد المتوقعة (0 و1 و2) لكل صف في إطار البيانات.

1. استخدم هذه المصفوفة لحساب «مقياس الصورة الظلية»:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## مقياس الصورة الظلية

ابحث عن مقياس صورة ظلية أقرب إلى 1. يتراوح هذا المقياس بين -1 و1؛ فإذا كانت قيمته 1، يكون العنقود كثيفًا ومنفصلًا جيدًا عن العناقيد الأخرى. أما القيمة القريبة من 0 فتمثل عناقيد متداخلة، تكون فيها العينات قريبة جدًا من حدود القرار للعناقيد المجاورة. [(المصدر)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

مقياسنا هو **.53**, أي إنه في المنتصف تمامًا. يشير هذا إلى أن بياناتنا ليست ملائمة جدًا لهذا النوع من التجميع، لكن لنتابع.

### تمرين - إنشاء نموذج

1. استورد `KMeans` وابدأ عملية التجميع.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    هناك بضعة أجزاء هنا تستحق التوضيح.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### طريقة الكوع

استنتجت سابقًا أنه بما أنك تستهدف 3 أنواع من الأغاني، فعليك اختيار 3 عناقيد. لكن هل هذا صحيح؟

1. استخدم «طريقة الكوع» للتأكد.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    استخدم `wcss` المتغير الذي أنشأته في الخطوة السابقة لإنشاء مخطط يوضح موضع «الانحناء» في الكوع، والذي يشير إلى العدد الأمثل للعناقيد. ربما **يكون** 3!

    ![elbow method](../../../../translated_images/ar/elbow.72676169eed744ff.webp)

## تمرين - عرض العناقيد

1. جرّب العملية مرة أخرى، مع ضبط عدد العناقيد على ثلاثة هذه المرة، واعرض العناقيد في مخطط مبعثر:

    ```python
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters = 3)
    kmeans.fit(X)
    labels = kmeans.predict(X)
    plt.scatter(df['popularity'],df['danceability'],c = labels)
    plt.xlabel('popularity')
    plt.ylabel('danceability')
    plt.show()
    ```

1. تحقق من دقة النموذج:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    دقة هذا النموذج ليست جيدة جدًا، ويعطيك شكل العناقيد فكرة عن السبب. 

    ![clusters](../../../../translated_images/ar/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/ar/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## التباين

يُعرَّف التباين بأنه «متوسط مربعات الفروق عن المتوسط» [(المصدر)](https://www.mathsisfun.com/data/standard-deviation.html). وفي سياق مسألة التجميع هذه، يشير إلى أن قيم البيانات في مجموعة بياناتنا تميل إلى الابتعاد كثيرًا عن المتوسط. 

✅ هذه فرصة رائعة للتفكير في جميع الطرق التي يمكنك بها معالجة هذه المشكلة. هل يمكنك تعديل البيانات أكثر؟ استخدام أعمدة مختلفة؟ استخدام خوارزمية أخرى؟ تلميح: جرّب [تحجيم بياناتك](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) لتوحيد مقياسها واختبار أعمدة أخرى.

> جرّب «[حاسبة التباين](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)» لفهم المفهوم بشكل أفضل قليلًا.

---

## 🚀تحدٍ

اقضِ بعض الوقت في استكشاف هذا الدفتر وتعديل المعلمات. هل يمكنك تحسين دقة النموذج من خلال تنظيف البيانات أكثر، (عن طريق إزالة القيم الشاذة مثلًا،)؟ يمكنك استخدام الأوزان لمنح عينات بيانات معينة وزنًا أكبر. ما الذي يمكنك فعله أيضًا لإنشاء عناقيد أفضل؟

تلميح: جرّب تحجيم بياناتك. توجد في الدفتر شيفرة معلّق عليها تضيف تحجيمًا معياريًا، لتجعل نطاقات أعمدة البيانات أكثر تقاربًا. ستلاحظ أنه بينما تنخفض قيمة مقياس الصورة الظلية، يصبح «الانحناء» في مخطط الكوع أكثر سلاسة. والسبب أن ترك البيانات من دون تحجيم يسمح للبيانات ذات التباين الأقل بالتأثير بوزن أكبر. اقرأ المزيد عن هذه المشكلة [هنا](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [اختبار ما بعد الدرس](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## مراجعة ودراسة ذاتية

ألقِ نظرة على محاكي K-Means [مثل هذا المحاكي](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). يمكنك استخدام هذه الأداة لتصور نقاط بيانات نموذجية وتحديد مراكزها. كما يمكنك تعديل عشوائية البيانات وعدد العناقيد وعدد المراكز. هل يساعدك ذلك على فهم كيفية تجميع البيانات؟

وألقِ نظرة أيضًا على [هذه النشرة عن K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) من جامعة ستانفورد.

## واجب

[جرّب أساليب تجميع مختلفة](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->