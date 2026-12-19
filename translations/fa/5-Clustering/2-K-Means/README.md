# خوشه‌بندی K&#45;Means

## [آزمون پیش از درس](https://ff-quizzes.netlify.app/en/ml/quiz/29)

در این درس یاد می‌گیرید با استفاده از Scikit&#45;learn و مجموعه‌دادهٔ موسیقی نیجریه که پیش‌تر وارد کرده‌اید، خوشه‌هایی ایجاد کنید&#46; مبانی K&#45;Means برای خوشه‌بندی را بررسی می‌کنیم&#46; به خاطر داشته باشید که همان‌طور که در درس پیشین آموختید، روش‌های زیادی برای کار با خوشه‌ها وجود دارد و روش مورد استفاده به داده‌های شما بستگی دارد&#46; K&#45;Means را امتحان می‌کنیم، چون رایج‌ترین روش خوشه‌بندی است&#46; شروع کنیم!

اصطلاحاتی که با آن‌ها آشنا می‌شوید&#58;

- امتیازدهی سیلوئت
- روش آرنج
- اینرسی
- واریانس

## مقدمه

[خوشه‌بندی K&#45;Means](https://wikipedia.org/wiki/K-means_clustering) روشی است که از حوزهٔ پردازش سیگنال گرفته شده است&#46; از آن برای تقسیم و بخش‌بندی گروه‌های داده به «k» خوشه، با استفاده از مجموعه‌ای از مشاهدات، استفاده می‌شود&#46; هر مشاهده به گروه‌بندی یک نقطهٔ دادهٔ مشخص در نزدیک‌ترین فاصله به «میانگین» یا نقطهٔ مرکزی یک خوشه کمک می‌کند&#46;

خوشه‌ها را می‌توان به شکل [نمودارهای ورونوی](https://wikipedia.org/wiki/Voronoi_diagram)نمایش داد که شامل یک نقطه (یا «بذر») و ناحیهٔ متناظر با آن است&#46; 

![نمودار ورونوی](../../../../translated_images/fa/voronoi.1dc1613fb0439b95.webp)

> اینفوگرافیک از [Jen Looper](https://twitter.com/jenlooper)

فرایند خوشه‌بندی K&#45;Means [در سه مرحله اجرا می‌شود](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. الگوریتم با نمونه‌گیری از مجموعه‌داده، k نقطهٔ مرکزی را انتخاب می‌کند&#46; سپس این چرخه را تکرار می‌کند&#58;
    1. هر نمونه را به نزدیک‌ترین مرکز خوشه اختصاص می‌دهد&#46;
    2. با محاسبهٔ میانگین مقادیر همهٔ نمونه‌های اختصاص‌یافته به مراکز خوشهٔ قبلی، مراکز جدیدی ایجاد می‌کند&#46;
    3. سپس اختلاف بین مراکز جدید و قدیمی را محاسبه می‌کند و این کار را تا زمانی که مراکز تثبیت شوند، تکرار می‌کند&#46;

یکی از معایب استفاده از K&#45;Means این است که باید «k»، یعنی تعداد مراکز خوشه، را تعیین کنید&#46; خوشبختانه «روش آرنج» به تخمین یک مقدار اولیهٔ مناسب برای «k» کمک می‌کند&#46; کمی بعد آن را امتحان خواهید کرد&#46;

## پیش‌نیاز

در این درس با فایل [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) کار خواهید کرد که شامل واردکردن داده‌ها و پاک‌سازی اولیه‌ای است که در درس قبل انجام دادید&#46;

## تمرین &#45; آماده‌سازی

با نگاهی دوباره به داده‌های آهنگ‌ها شروع کنید&#46;

1. برای هر ستون یک نمودار جعبه‌ای ایجاد کنید و `boxplot()` را فراخوانی کنید&#58;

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

    این داده‌ها کمی نویز دارند&#58; با مشاهدهٔ هر ستون به‌صورت نمودار جعبه‌ای، می‌توانید داده‌های پرت را ببینید&#46;

    ![outliers](../../../../translated_images/fa/boxplots.8228c29dabd0f292.webp)

می‌توانید مجموعه‌داده را بررسی و این داده‌های پرت را حذف کنید، اما در آن صورت داده‌ها بسیار محدود می‌شوند&#46;

1. فعلاً ستون‌هایی را انتخاب کنید که در تمرین خوشه‌بندی استفاده خواهید کرد&#46; ستون‌هایی با دامنه‌های مشابه انتخاب کنید و ستون `artist_top_genre` را به‌صورت دادهٔ عددی کدگذاری کنید&#58;

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. حالا باید تعداد خوشه‌های موردنظر را انتخاب کنید&#46; می‌دانید که از مجموعه‌داده ۳ ژانر موسیقی جدا کرده‌ایم، پس بیایید ۳ خوشه را امتحان کنیم&#58;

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

آرایه‌ای با خوشه‌های پیش‌بینی‌شده چاپ‌شده می‌بینید (۰، ۱ یا ۲) برای هر ردیف دیتافریم&#46;

1. از این آرایه برای محاسبهٔ «امتیاز سیلوئت» استفاده کنید&#58;

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## امتیاز سیلوئت

به دنبال امتیاز سیلوئتی نزدیک‌تر به ۱ باشید&#46; این امتیاز از ۱&#45; تا ۱ متغیر است و اگر امتیاز ۱ باشد، خوشه متراکم است و به‌خوبی از خوشه‌های دیگر جدا شده است&#46; مقداری نزدیک به ۰ نشان‌دهندهٔ خوشه‌های هم‌پوشان است که نمونه‌هایشان به مرز تصمیم‌گیری خوشه‌های مجاور بسیار نزدیک‌اند&#46; [(منبع)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

امتیاز ما **.53**, &#42;&#42;۰٫۵۳&#42;&#42; است، یعنی درست در میانه قرار دارد&#46; این نشان می‌دهد که داده‌های ما چندان برای این نوع خوشه‌بندی مناسب نیستند، اما ادامه می‌دهیم&#46;

### تمرین &#45; ساخت مدل

1. را وارد کنید `KMeans` و فرایند خوشه‌بندی را شروع کنید&#46;

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    چند بخش در اینجا وجود دارد که شایستهٔ توضیح‌اند&#46;

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### روش آرنج

پیش‌تر حدس زدید که چون ۳ ژانر موسیقی را هدف گرفته‌اید، باید ۳ خوشه انتخاب کنید&#46; اما آیا واقعاً همین‌طور است؟

1. برای اطمینان از روش «آرنج» استفاده کنید&#46;

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    از متغیر `wcss` که در مرحلهٔ قبل ساختید، برای ایجاد نموداری استفاده کنید که نشان دهد «خمیدگی» آرنج کجاست؛ این خمیدگی تعداد بهینهٔ خوشه‌ها را نشان می‌دهد&#46; شاید **باشد** 3!

    ![elbow method](../../../../translated_images/fa/elbow.72676169eed744ff.webp)

## تمرین &#45; نمایش خوشه‌ها

1. این بار فرایند را با تعیین سه خوشه دوباره امتحان کنید و خوشه‌ها را به‌صورت نمودار پراکندگی نمایش دهید&#58;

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

1. دقت مدل را بررسی کنید&#58;

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    دقت این مدل چندان خوب نیست و شکل خوشه‌ها سرنخی دربارهٔ دلیل آن به شما می‌دهد&#46; 

    ![clusters](../../../../translated_images/fa/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/fa/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## واریانس

واریانس به‌صورت «میانگین اختلاف‌های مجذور از میانگین» تعریف می‌شود [(منبع)](https://www.mathsisfun.com/data/standard-deviation.html)&#46; در چارچوب این مسئلهٔ خوشه‌بندی، منظور داده‌هایی است که مقادیرشان در مجموعه‌دادهٔ ما بیش از حد از میانگین فاصله می‌گیرند&#46; 

✅ این فرصت خوبی است تا به همهٔ راه‌هایی فکر کنید که می‌توانید این مشکل را برطرف کنید&#46; داده‌ها را کمی بیشتر دست‌کاری کنید؟ از ستون‌های دیگری استفاده کنید؟ الگوریتم متفاوتی به کار ببرید؟ راهنمایی&#58; امتحان کنید [داده‌های خود را مقیاس‌بندی کنید](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) تا آن‌ها را نرمال‌سازی کنید و ستون‌های دیگری را بیازمایید&#46;

> برای درک بهتر مفهوم، این «[محاسبه‌گر واریانس](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)» را امتحان کنید&#46;

---

## 🚀چالش

مدتی را با این نوت‌بوک بگذرانید و پارامترها را تغییر دهید&#46; آیا می‌توانید با پاک‌سازی بیشتر داده‌ها، دقت مدل را بهبود دهید (مثلاً با حذف داده‌های پرت)؟ می‌توانید از وزن‌ها استفاده کنید تا به نمونه‌های دادهٔ مشخص وزن بیشتری بدهید&#46; برای ایجاد خوشه‌های بهتر چه کار دیگری می‌توانید انجام دهید؟

راهنمایی&#58; داده‌های خود را مقیاس‌بندی کنید&#46; در نوت‌بوک کدی وجود دارد که از حالت توضیح خارج شده و مقیاس‌بندی استاندارد را اضافه می‌کند تا دامنهٔ ستون‌های داده بیشتر به هم شبیه شود&#46; خواهید دید که با پایین‌آمدن امتیاز سیلوئت، «خمیدگی» نمودار آرنج هموارتر می‌شود&#46; دلیلش این است که مقیاس‌بندی‌نکردن داده‌ها باعث می‌شود داده‌هایی با واریانس کمتر وزن بیشتری داشته باشند&#46; دربارهٔ این مشکل کمی بیشتر بخوانید [اینجا](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [آزمون پس از درس](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## مرور و مطالعهٔ بیشتر

نگاهی به شبیه‌ساز K&#45;Means بیندازید [مثلاً این یکی](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)&#46; می‌توانید با این ابزار نقاط دادهٔ نمونه را تجسم و مراکز خوشه‌هایشان را تعیین کنید&#46; امکان ویرایش تصادفی‌بودن داده‌ها، تعداد خوشه‌ها و تعداد مراکز خوشه را دارید&#46; آیا این ابزار به شما کمک می‌کند بفهمید داده‌ها چگونه می‌توانند گروه‌بندی شوند؟

همچنین نگاهی به [این جزوه دربارهٔ K&#45;Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) از دانشگاه استنفورد بیندازید&#46;

## تکلیف

[روش‌های مختلف خوشه‌بندی را امتحان کنید](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->