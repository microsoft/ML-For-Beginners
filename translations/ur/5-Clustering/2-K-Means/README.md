# K-Means کلسٹرنگ

## [لیکچر سے پہلے کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/29)

اس سبق میں آپ سیکھیں گے کہ Scikit-learn اور نائجیریا کے موسیقی کے ڈیٹاسیٹ کا استعمال کرتے ہوئے کلسٹر کیسے بنائے جاتے ہیں، جسے آپ نے پہلے درآمد کیا تھا۔ ہم کلسٹرنگ کے لیے K-Means کی بنیادی باتوں کا احاطہ کریں گے۔ ذہن میں رکھیں کہ جیسا کہ آپ نے پچھلے سبق میں سیکھا، کلسٹرز کے ساتھ کام کرنے کے کئی طریقے ہیں اور آپ کا منتخب کردہ طریقہ آپ کے ڈیٹا پر منحصر ہے۔ ہم K-Means آزمائیں گے کیونکہ یہ کلسٹرنگ کی سب سے عام تکنیک ہے۔ آئیے شروع کرتے ہیں!

آپ ان اصطلاحات کے بارے میں سیکھیں گے:

- سلہوئیٹ اسکورنگ
- ایلبو طریقہ
- انرشیا
- واریئنس

## تعارف

[K-Means کلسٹرنگ](https://wikipedia.org/wiki/K-means_clustering) سگنل پروسیسنگ کے شعبے سے اخذ کیا گیا ایک طریقہ ہے۔ مشاہدات کی ایک سیریز کے ذریعے ڈیٹا کے گروپس کو 'k' کلسٹرز میں تقسیم اور بانٹنے کے لیے اسے استعمال کیا جاتا ہے۔ ہر مشاہدہ کسی دیے گئے ڈیٹا پوائنٹ کو اس کے قریب ترین 'اوسط'، یا کلسٹر کے مرکزی نقطے کے قریب ترین گروپ میں شامل کرنے کا کام کرتا ہے۔

کلسٹرز کو بصری طور پر یوں دکھایا جا سکتا ہے [وورونوئی ڈایاگرامز](https://wikipedia.org/wiki/Voronoi_diagram)، جن میں ایک نقطہ شامل ہوتا ہے (یا 'سیڈ') اور اس کا متعلقہ خطہ۔ 

![وورونوئی ڈایاگرام](../../../../translated_images/ur/voronoi.1dc1613fb0439b95.webp)

> انفوگرافک از [Jen Looper](https://twitter.com/jenlooper)

K-Means کلسٹرنگ کا عمل [تین مراحل میں مکمل ہوتا ہے](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. الگورتھم ڈیٹاسیٹ سے نمونے لے کر مرکز کے k نقاط منتخب کرتا ہے۔ اس کے بعد یہ ایک چکر میں یہ کام کرتا ہے:
    1. یہ ہر نمونے کو قریب ترین سینٹرائڈ کے ساتھ منسلک کرتا ہے۔
    2. یہ پچھلے سینٹرائڈز کے ساتھ منسلک تمام نمونوں کی اوسط قدر لے کر نئے سینٹرائڈز بناتا ہے۔
    3. پھر یہ نئے اور پرانے سینٹرائڈز کے درمیان فرق کا حساب لگاتا ہے اور اس عمل کو اس وقت تک دہراتا ہے جب تک سینٹرائڈز مستحکم نہ ہو جائیں۔

K-Means استعمال کرنے کا ایک نقصان یہ ہے کہ آپ کو 'k'، یعنی سینٹرائڈز کی تعداد، پہلے سے طے کرنا ہوگی۔ خوش قسمتی سے، 'ایلبو طریقہ' 'k' کے لیے ایک اچھی ابتدائی قدر کا اندازہ لگانے میں مدد کرتا ہے۔ آپ ایک لمحے میں اسے آزمائیں گے۔

## پیشگی ضرورت

اس سبق میں آپ اس فائل پر کام کریں گے [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) جس میں ڈیٹا درآمد کرنا اور ابتدائی صفائی شامل ہے جو آپ نے پچھلے سبق میں کی تھی۔

## مشق - تیاری

شروع کرنے کے لیے گانوں کے ڈیٹا پر ایک بار پھر نظر ڈالیں۔

1. ایک باکس پلاٹ بنائیں، اور ہر کالم کے لیے `boxplot()` استعمال کریں:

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

    اس ڈیٹا میں کچھ شور ہے: ہر کالم کو باکس پلاٹ کے طور پر دیکھنے سے آپ کو آؤٹ لائرز نظر آئیں گے۔

    ![outliers](../../../../translated_images/ur/boxplots.8228c29dabd0f292.webp)

آپ ڈیٹاسیٹ میں جا کر ان آؤٹ لائرز کو ہٹا سکتے ہیں، لیکن اس سے ڈیٹا بہت محدود ہو جائے گا۔

1. ابھی کے لیے، منتخب کریں کہ آپ اپنی کلسٹرنگ مشق میں کون سے کالم استعمال کریں گے۔ ایسے کالم چنیں جن کی حدود ملتی جلتی ہوں، اور `artist_top_genre` کالم کو عددی ڈیٹا کے طور پر انکوڈ کریں:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. اب آپ کو یہ منتخب کرنا ہے کہ کتنے کلسٹرز بنانے ہیں۔ آپ جانتے ہیں کہ ڈیٹاسیٹ سے ہم نے گانوں کی 3 اصناف الگ کی تھیں، تو آئیے 3 آزماتے ہیں:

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

آپ کو پیش گوئی کردہ کلسٹرز کی ایک ارے پرنٹ ہوتی نظر آئے گی (0، 1 یا 2) ڈیٹا فریم کی ہر قطار کے لیے۔

1. اس ارے کو 'سلہوئیٹ اسکور' کا حساب لگانے کے لیے استعمال کریں:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## سلہوئیٹ اسکور

ایسا سلہوئیٹ اسکور تلاش کریں جو 1 کے قریب ہو۔ یہ اسکور -1 سے 1 تک بدلتا ہے، اور اگر اسکور 1 ہو تو کلسٹر گھنا ہوتا ہے اور دوسرے کلسٹرز سے اچھی طرح الگ ہوتا ہے۔ 0 کے قریب قدر ایسے کلسٹرز کی نشاندہی کرتی ہے جو ایک دوسرے پر چڑھے ہوئے ہوں، اور جن کے نمونے پڑوسی کلسٹرز کی فیصلہ کن حد کے بہت قریب ہوں۔ [(ماخذ)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

ہمارا اسکور ہے **.53**, یعنی بالکل درمیان میں۔ اس سے ظاہر ہوتا ہے کہ ہمارا ڈیٹا اس قسم کی کلسٹرنگ کے لیے خاص طور پر موزوں نہیں، لیکن آئیے آگے بڑھتے ہیں۔

### مشق - ماڈل بنائیں

1. درآمد کریں `KMeans` اور کلسٹرنگ کا عمل شروع کریں۔

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    یہاں چند حصے ہیں جن کی وضاحت ضروری ہے۔

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### ایلبو طریقہ

پہلے آپ نے اندازہ لگایا تھا کہ چونکہ آپ نے گانوں کی 3 اصناف کو ہدف بنایا ہے، اس لیے آپ کو 3 کلسٹرز منتخب کرنے چاہییں۔ لیکن کیا واقعی ایسا ہے؟

1. یقین کرنے کے لیے 'ایلبو طریقہ' استعمال کریں۔

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    استعمال کریں `wcss` اس متغیر کو جو آپ نے پچھلے مرحلے میں بنایا تھا، ایک ایسا چارٹ بنانے کے لیے جو دکھائے کہ ایلبو میں 'موڑ' کہاں ہے، جو کلسٹرز کی بہترین تعداد کی نشاندہی کرتا ہے۔ شاید یہ **ہے** 3!

    ![elbow method](../../../../translated_images/ur/elbow.72676169eed744ff.webp)

## مشق - کلسٹرز دکھائیں

1. اس عمل کو دوبارہ آزمائیں، اس بار تین کلسٹرز مقرر کریں اور کلسٹرز کو اسکیٹر پلاٹ کے طور پر دکھائیں:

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

1. ماڈل کی درستگی جانچیں:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    اس ماڈل کی درستگی زیادہ اچھی نہیں ہے، اور کلسٹرز کی شکل آپ کو اس کی وجہ کا اشارہ دیتی ہے۔ 

    ![clusters](../../../../translated_images/ur/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/ur/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## واریئنس

واریئنس کی تعریف "اوسط سے مربع فرقوں کی اوسط" کے طور پر کی جاتی ہے [(ماخذ)](https://www.mathsisfun.com/data/standard-deviation.html). اس کلسٹرنگ مسئلے کے تناظر میں، اس سے مراد یہ ہے کہ ہمارے ڈیٹاسیٹ کی تعدادیں اوسط سے کچھ زیادہ ہی انحراف کرتی ہیں۔ 

✅ یہ اس مسئلے کو درست کرنے کے تمام ممکنہ طریقوں پر غور کرنے کا بہترین موقع ہے۔ کیا ڈیٹا میں کچھ اور ردوبدل کریں؟ مختلف کالم استعمال کریں؟ کوئی اور الگورتھم آزمائیں؟ اشارہ: آزمائیں [اپنے ڈیٹا کو اسکیل کرنا](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) اسے نارملائز کرنے اور دوسرے کالم آزمانے کے لیے۔

> اس تصور کو بہتر طور پر سمجھنے کے لیے یہ '[واریئنس کیلکولیٹر](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' آزمائیں۔

---

## 🚀چیلنج

اس نوٹ بک کے ساتھ کچھ وقت گزاریں اور پیرامیٹرز میں ردوبدل کریں۔ کیا آپ ڈیٹا کو مزید صاف کر کے ماڈل کی درستگی بہتر بنا سکتے ہیں (مثال کے طور پر آؤٹ لائرز ہٹا کر)؟ آپ مخصوص ڈیٹا نمونوں کو زیادہ وزن دینے کے لیے ویٹس استعمال کر سکتے ہیں۔ بہتر کلسٹرز بنانے کے لیے آپ اور کیا کر سکتے ہیں؟

اشارہ: اپنے ڈیٹا کو اسکیل کرنے کی کوشش کریں۔ نوٹ بک میں تبصرے کے طور پر موجود کوڈ، ڈیٹا کے کالمز پر معیاری اسکیلنگ لاگو کرتا ہے تاکہ ان کی حدود ایک دوسرے سے زیادہ قریب ہو جائیں۔ آپ دیکھیں گے کہ اگرچہ سلہوئیٹ اسکور کم ہو جاتا ہے، لیکن ایلبو گراف کا 'خم' ہموار ہو جاتا ہے۔ اس کی وجہ یہ ہے کہ ڈیٹا کو اسکیل نہ کرنے سے کم واریئنس والا ڈیٹا زیادہ وزن رکھتا ہے۔ اس مسئلے کے بارے میں مزید پڑھیں [یہاں](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [لیکچر کے بعد کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## دہرائی اور خود مطالعہ

K-Means Simulator پر ایک نظر ڈالیں [مثلاً اس پر](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). اس ٹول سے آپ نمونے کے ڈیٹا پوائنٹس کو بصری طور پر دیکھ سکتے ہیں اور ان کے سینٹرائڈز کا تعین کر سکتے ہیں۔ آپ ڈیٹا کی بے ترتیبی، کلسٹرز کی تعداد اور سینٹرائڈز کی تعداد میں ترمیم کر سکتے ہیں۔ کیا اس سے آپ کو یہ سمجھنے میں مدد ملتی ہے کہ ڈیٹا کو گروپس میں کیسے بانٹا جا سکتا ہے؟

اس کے علاوہ، دیکھیں [K-Means پر یہ ہینڈ آؤٹ](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) جو Stanford کی جانب سے ہے۔

## اسائنمنٹ

[کلسٹرنگ کے مختلف طریقے آزمائیں](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->