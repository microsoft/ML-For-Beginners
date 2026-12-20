# ការចង្កោម K-Means

## [កម្រងសំណួរមុនមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/29)

ក្នុងមេរៀននេះ អ្នកនឹងរៀនពីរបៀបបង្កើតចង្កោមដោយប្រើ Scikit-learn និងសំណុំទិន្នន័យតន្ត្រីនីហ្សេរីយ៉ាដែលអ្នកបាននាំចូលពីមុន។ យើងនឹងរៀនមូលដ្ឋាននៃ K-Means សម្រាប់ការចង្កោម។ សូមចងចាំថា ដូចដែលអ្នកបានរៀនក្នុងមេរៀនមុន មានវិធីជាច្រើនក្នុងការធ្វើការជាមួយចង្កោម ហើយវិធីសាស្ត្រដែលអ្នកប្រើអាស្រ័យលើទិន្នន័យរបស់អ្នក។ យើងនឹងសាកល្បង K-Means ព្រោះវាជាបច្ចេកទេសចង្កោមដែលគេប្រើជាទូទៅបំផុត។ តោះចាប់ផ្តើម!

ពាក្យដែលអ្នកនឹងរៀន៖

- ការដាក់ពិន្ទុ Silhouette
- វិធីសាស្ត្រ Elbow
- អាំងណឺស្យា
- វ៉ារ្យ៉ង់

## សេចក្តីផ្តើម

[ការចង្កោម K-Means](https://wikipedia.org/wiki/K-means_clustering) គឺជាវិធីសាស្ត្រមួយដែលកើតចេញពីវិស័យដំណើរការសញ្ញា។ វាត្រូវបានប្រើដើម្បីបែងចែក និងបំបែកក្រុមទិន្នន័យជាចង្កោម 'k' ដោយប្រើសំណុំការសង្កេតជាបន្តបន្ទាប់។ ការសង្កេតនីមួយៗជួយដាក់ចំណុចទិន្នន័យមួយទៅក្នុងក្រុមដែលនៅជិត 'មធ្យម' របស់វាបំផុត ឬចំណុចកណ្តាលនៃចង្កោម។

អាចមើលឃើញចង្កោមជា [ដ្យាក្រាម Voronoi](https://wikipedia.org/wiki/Voronoi_diagram)ដែលរួមមានចំណុចមួយ (ឬ 'គ្រាប់ពូជ') និងតំបន់ដែលត្រូវគ្នារបស់វា។ 

![ដ្យាក្រាម Voronoi](../../../../translated_images/km/voronoi.1dc1613fb0439b95.webp)

> អ៊ីនហ្វូក្រាហ្វិកដោយ [Jen Looper](https://twitter.com/jenlooper)

ដំណើរការចង្កោម K-Means [ដំណើរការតាមបីជំហាន](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. ក្បួនដោះស្រាយជ្រើសរើសចំណុចកណ្តាលចំនួន k ដោយយកគំរូពីសំណុំទិន្នន័យ។ បន្ទាប់មក វាធ្វើដំណើរការជាវដ្ត៖
    1. វាចាត់តាំងគំរូនីមួយៗទៅកាន់ចំណុចកណ្តាលចង្កោមដែលនៅជិតបំផុត។
    2. វាបង្កើតចំណុចកណ្តាលចង្កោមថ្មី ដោយយកតម្លៃមធ្យមនៃគំរូទាំងអស់ដែលបានចាត់តាំងទៅចំណុចកណ្តាលចង្កោមមុន។
    3. បន្ទាប់មក វាគណនាភាពខុសគ្នារវាងចំណុចកណ្តាលចង្កោមថ្មី និងចាស់ ហើយធ្វើម្តងទៀតរហូតដល់ចំណុចកណ្តាលចង្កោមមានស្ថិរភាព។

គុណវិបត្តិមួយនៃការប្រើ K-Means គឺអ្នកត្រូវកំណត់ 'k' ដែលជាចំនួនចំណុចកណ្តាលចង្កោម។ ជាសំណាងល្អ 'វិធីសាស្ត្រ elbow' ជួយប៉ាន់ប្រមាណតម្លៃចាប់ផ្តើមដ៏សមស្របសម្រាប់ 'k'។ អ្នកនឹងសាកល្បងវាក្នុងពេលបន្តិចទៀត។

## តម្រូវការជាមុន

ក្នុងមេរៀននេះ អ្នកនឹងធ្វើការជាមួយឯកសារ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) ដែលមានការនាំចូលទិន្នន័យ និងការសម្អាតបឋមដែលអ្នកបានធ្វើក្នុងមេរៀនមុន។

## លំហាត់ - ការរៀបចំ

ចាប់ផ្តើមដោយពិនិត្យទិន្នន័យបទចម្រៀងម្តងទៀត។

1. បង្កើតគំនូសតាងប្រអប់ ដោយហៅ `boxplot()` សម្រាប់ជួរឈរនីមួយៗ៖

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

    ទិន្នន័យនេះមានសំឡេងរំខានបន្តិច៖ ពេលពិនិត្យជួរឈរនីមួយៗជាគំនូសតាងប្រអប់ អ្នកអាចឃើញតម្លៃក្រៅក្រុម។

    ![outliers](../../../../translated_images/km/boxplots.8228c29dabd0f292.webp)

អ្នកអាចពិនិត្យសំណុំទិន្នន័យ ហើយលុបតម្លៃក្រៅក្រុមទាំងនេះចេញ ប៉ុន្តែវានឹងធ្វើឱ្យទិន្នន័យមានតិចតួចពេក។

1. សម្រាប់ពេលនេះ សូមជ្រើសរើសជួរឈរដែលអ្នកនឹងប្រើក្នុងលំហាត់ចង្កោម។ ជ្រើសរើសជួរឈរដែលមានជួរតម្លៃប្រហាក់ប្រហែលគ្នា ហើយបម្លែង `artist_top_genre` ជួរឈរនេះទៅជាទិន្នន័យលេខ៖

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. ឥឡូវនេះ អ្នកត្រូវជ្រើសរើសចំនួនចង្កោមដែលចង់បាន។ អ្នកដឹងថាមានប្រភេទបទចម្រៀងចំនួន 3 ដែលយើងបានបំបែកចេញពីសំណុំទិន្នន័យ ដូច្នេះយើងសាកល្បងចំនួន 3៖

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

អ្នកឃើញអារេមួយត្រូវបានបោះពុម្ពចេញ ដែលបង្ហាញចង្កោមដែលបានព្យាករណ៍ (0, 1 ឬ 2) សម្រាប់ជួរនីមួយៗនៃ dataframe។

1. ប្រើអារេនេះដើម្បីគណនា 'ពិន្ទុ silhouette'៖

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## ពិន្ទុ Silhouette

ស្វែងរកពិន្ទុ silhouette ដែលកាន់តែជិត 1។ ពិន្ទុនេះមានចន្លោះពី -1 ដល់ 1 ហើយបើពិន្ទុស្មើ 1 នោះចង្កោមមានភាពប្រមូលផ្តុំ និងបំបែកចេញពីចង្កោមផ្សេងៗបានល្អ។ តម្លៃជិត 0 បង្ហាញថាចង្កោមត្រួតគ្នា ហើយគំរូនៅជិតបន្ទាត់សម្រេចចិត្តរបស់ចង្កោមជិតខាង។ [(ប្រភព)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

ពិន្ទុរបស់យើងគឺ **.53**, ដូច្នេះវាស្ថិតនៅកណ្តាល។ នេះបង្ហាញថាទិន្នន័យរបស់យើងមិនសូវសមស្របនឹងការចង្កោមប្រភេទនេះទេ ប៉ុន្តែយើងបន្តទៀត។

### លំហាត់ - បង្កើតម៉ូដែល

1. នាំចូល `KMeans` ហើយចាប់ផ្តើមដំណើរការចង្កោម។

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    មានផ្នែកមួយចំនួននៅទីនេះដែលគួរពន្យល់។

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### វិធីសាស្ត្រ Elbow

មុននេះ អ្នកបានសន្និដ្ឋានថា ដោយសារអ្នកកំណត់គោលដៅជាប្រភេទបទចម្រៀងចំនួន 3 អ្នកគួរជ្រើសរើសចង្កោមចំនួន 3។ ប៉ុន្តែតើវាពិតជាដូច្នោះមែនឬ?

1. ប្រើ 'វិធីសាស្ត្រ elbow' ដើម្បីប្រាកដ។

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    ប្រើ `wcss` អថេរដែលអ្នកបានបង្កើតក្នុងជំហានមុន ដើម្បីបង្កើតគំនូសតាងបង្ហាញកន្លែងដែលមាន 'ពត់' នៅលើខ្សែកោង elbow ដែលបញ្ជាក់ពីចំនួនចង្កោមល្អបំផុត។ ប្រហែលជា វា **គឺ** 3!

    ![elbow method](../../../../translated_images/km/elbow.72676169eed744ff.webp)

## លំហាត់ - បង្ហាញចង្កោម

1. សាកល្បងដំណើរការនេះម្តងទៀត ដោយកំណត់ចង្កោមចំនួនបីលើកនេះ ហើយបង្ហាញចង្កោមជាគំនូសតាងចំណុច៖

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

1. ពិនិត្យភាពត្រឹមត្រូវរបស់ម៉ូដែល៖

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    ភាពត្រឹមត្រូវរបស់ម៉ូដែលនេះមិនសូវល្អទេ ហើយទម្រង់នៃចង្កោមក៏ផ្តល់តម្រុយប្រាប់អ្នកពីមូលហេតុដែរ។ 

    ![clusters](../../../../translated_images/km/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/km/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## វ៉ារ្យ៉ង់

វ៉ារ្យ៉ង់ត្រូវបានកំណត់ថាជា "មធ្យមភាគនៃការ៉េនៃភាពខុសគ្នាពីមធ្យមភាគ" [(ប្រភព)](https://www.mathsisfun.com/data/standard-deviation.html). ក្នុងបរិបទនៃបញ្ហាចង្កោមនេះ វាសំដៅលើទិន្នន័យដែលលេខក្នុងសំណុំទិន្នន័យរបស់យើងមានទំនោរខុសពីមធ្យមភាគខ្លាំងពេក។ 

✅ នេះជាពេលវេលាដ៏ល្អក្នុងការគិតអំពីវិធីទាំងអស់ដែលអ្នកអាចប្រើដើម្បីកែបញ្ហានេះ។ កែប្រែទិន្នន័យបន្ថែមបន្តិច? ប្រើជួរឈរផ្សេង? ប្រើក្បួនដោះស្រាយផ្សេង? តម្រុយ៖ សាកល្បង [ធ្វើមាត្រដ្ឋានទិន្នន័យរបស់អ្នក](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) ដើម្បីធ្វើឱ្យវាមានលក្ខណៈធម្មតា និងសាកល្បងជួរឈរផ្សេងទៀត។

> សាកល្បង '[កម្មវិធីគណនាវ៉ារ្យ៉ង់](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' នេះ ដើម្បីយល់ពីគោលគំនិតនេះបន្ថែមបន្តិច។

---

## 🚀 បញ្ហាប្រឈម

ចំណាយពេលខ្លះជាមួយសៀវភៅកត់ត្រានេះ ដោយកែតម្រូវប៉ារ៉ាម៉ែត្រ។ តើអ្នកអាចបង្កើនភាពត្រឹមត្រូវរបស់ម៉ូដែលដោយសម្អាតទិន្នន័យបន្ថែមទៀតបានទេ (ឧទាហរណ៍ ដោយលុបតម្លៃក្រៅក្រុម)? អ្នកអាចប្រើទម្ងន់ដើម្បីផ្តល់ទម្ងន់ច្រើនជាងមុនដល់គំរូទិន្នន័យជាក់លាក់។ តើអ្នកអាចធ្វើអ្វីផ្សេងទៀតដើម្បីបង្កើតចង្កោមឱ្យកាន់តែល្អ?

តម្រុយ៖ សាកល្បងធ្វើមាត្រដ្ឋានទិន្នន័យរបស់អ្នក។ មានកូដដែលដាក់ជាមតិយោបល់ក្នុងសៀវភៅកត់ត្រា ដែលបន្ថែមការធ្វើមាត្រដ្ឋានស្តង់ដារ ដើម្បីឱ្យជួរឈរទិន្នន័យមានជួរតម្លៃកាន់តែប្រហាក់ប្រហែលគ្នា។ អ្នកនឹងឃើញថា ទោះបីពិន្ទុ silhouette ថយចុះក៏ដោយ ក៏ 'ចំណុចកោង' នៅលើក្រាប elbow កាន់តែរលូនដែរ។ នេះដោយសារតែការទុកទិន្នន័យដោយមិនធ្វើមាត្រដ្ឋាន អនុញ្ញាតឱ្យទិន្នន័យដែលមានវ៉ារ្យ៉ង់តិចជាងមានឥទ្ធិពលខ្លាំងជាង។ សូមអានបន្ថែមអំពីបញ្ហានេះ [នៅទីនេះ](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [កម្រងសំណួរក្រោយមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## ពិនិត្យឡើងវិញ និងសិក្សាដោយខ្លួនឯង

សាកល្បងប្រើកម្មវិធីจำลอง K-Means [ដូចជាកម្មវិធីនេះ](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). អ្នកអាចប្រើឧបករណ៍នេះដើម្បីមើលឃើញចំណុចទិន្នន័យគំរូ និងកំណត់ចំណុចកណ្តាលចង្កោមរបស់វា។ អ្នកអាចកែប្រែភាពចៃដន្យនៃទិន្នន័យ ចំនួនចង្កោម និងចំនួនចំណុចកណ្តាលចង្កោម។ តើវាជួយឱ្យអ្នកយល់អំពីរបៀបដែលទិន្នន័យអាចត្រូវបានដាក់ជាក្រុមដែរឬទេ?

លើសពីនេះ សូមមើល [ឯកសារណែនាំនេះអំពី K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) ពីសាកលវិទ្យាល័យ Stanford ផងដែរ។

## កិច្ចការប្រគល់

[សាកល្បងវិធីសាស្ត្រចង្កោមផ្សេងៗ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->