# K-Means ক্লাস্টারিং

## [পাঠ-পূর্ব কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/29)

এই পাঠে, Scikit-learn এবং আগে আমদানি করা Nigerian music ডেটাসেট ব্যবহার করে কীভাবে ক্লাস্টার তৈরি করতে হয়, তা শিখবেন। আমরা K-Means ক্লাস্টারিংয়ের প্রাথমিক বিষয়গুলো আলোচনা করব। মনে রাখবেন, আগের পাঠে যেমন শিখেছেন, ক্লাস্টার নিয়ে কাজ করার অনেক পদ্ধতি আছে এবং কোন পদ্ধতি ব্যবহার করবেন তা আপনার ডেটার ওপর নির্ভর করে। আমরা K-Means ব্যবহার করে দেখব, কারণ এটিই সবচেয়ে প্রচলিত ক্লাস্টারিং কৌশল। শুরু করা যাক!

যেসব পরিভাষা সম্পর্কে শিখবেন:

- সিলুয়েট স্কোরিং
- এলবো পদ্ধতি
- ইনারশিয়া
- ভ্যারিয়েন্স

## ভূমিকা

[K-Means ক্লাস্টারিং](https://wikipedia.org/wiki/K-means_clustering) সিগন্যাল প্রসেসিংয়ের ক্ষেত্র থেকে উদ্ভূত একটি পদ্ধতি। ধারাবাহিক পর্যবেক্ষণ ব্যবহার করে ডেটার দলগুলোকে ‘k’টি ক্লাস্টারে ভাগ ও বিভক্ত করতে এটি ব্যবহৃত হয়। প্রতিটি পর্যবেক্ষণ একটি নির্দিষ্ট ডেটা পয়েন্টকে তার নিকটতম ‘গড়’ বা ক্লাস্টারের কেন্দ্রবিন্দুর সবচেয়ে কাছের দলে রাখতে সাহায্য করে।

ক্লাস্টারগুলোকে দৃশ্যায়িত করা যায় [Voronoi ডায়াগ্রাম](https://wikipedia.org/wiki/Voronoi_diagram)হিসেবে, যাতে থাকে একটি বিন্দু (অথবা ‘বীজ’) এবং তার সংশ্লিষ্ট অঞ্চল। 

![Voronoi ডায়াগ্রাম](../../../../translated_images/bn/voronoi.1dc1613fb0439b95.webp)

> ইনফোগ্রাফিক: [Jen Looper](https://twitter.com/jenlooper)

K-Means ক্লাস্টারিং প্রক্রিয়া [তিনটি ধাপে সম্পন্ন হয়](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. অ্যালগরিদমটি ডেটাসেট থেকে নমুনা নিয়ে k সংখ্যক কেন্দ্রবিন্দু নির্বাচন করে। এরপর এটি একটি লুপ চালায়:
    1. প্রতিটি নমুনাকে নিকটতম সেন্ট্রয়েডে বরাদ্দ করে।
    2. আগের সেন্ট্রয়েডগুলোতে বরাদ্দ করা সব নমুনার গড় মান নিয়ে নতুন সেন্ট্রয়েড তৈরি করে।
    3. এরপর নতুন ও পুরোনো সেন্ট্রয়েডগুলোর পার্থক্য হিসাব করে এবং সেন্ট্রয়েডগুলো স্থিতিশীল না হওয়া পর্যন্ত পুনরাবৃত্তি করে।

K-Means ব্যবহারের একটি অসুবিধা হলো, আপনাকে ‘k’ নির্ধারণ করতে হবে, অর্থাৎ সেন্ট্রয়েডের সংখ্যা। সৌভাগ্যবশত, ‘এলবো পদ্ধতি’ ‘k’-এর একটি ভালো প্রাথমিক মান অনুমান করতে সাহায্য করে। একটু পরেই আপনি এটি চেষ্টা করবেন।

## পূর্বশর্ত

এই পাঠে আপনি কাজ করবেন [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) ফাইলে, যেখানে আগের পাঠে করা ডেটা আমদানি ও প্রাথমিক পরিষ্কারের কাজ রয়েছে।

## অনুশীলন - প্রস্তুতি

শুরুতে গানগুলোর ডেটা আরেকবার দেখে নিন।

1. একটি বক্সপ্লট তৈরি করুন, ব্যবহার করে `boxplot()` প্রতিটি কলামের জন্য:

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

    এই ডেটায় কিছুটা নয়েজ আছে: প্রতিটি কলামকে বক্সপ্লট হিসেবে পর্যবেক্ষণ করলে আপনি আউটলায়ার দেখতে পাবেন।

    ![outliers](../../../../translated_images/bn/boxplots.8228c29dabd0f292.webp)

আপনি ডেটাসেট ঘেঁটে এই আউটলায়ারগুলো সরিয়ে দিতে পারেন, তবে তাতে ডেটা বেশ সীমিত হয়ে পড়বে।

1. আপাতত, ক্লাস্টারিং অনুশীলনে কোন কলামগুলো ব্যবহার করবেন তা বেছে নিন। কাছাকাছি রেঞ্জের কলাম বেছে নিয়ে `artist_top_genre` কলামটিকে সংখ্যাসূচক ডেটা হিসেবে এনকোড করুন:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. এখন লক্ষ্য হিসেবে কতগুলো ক্লাস্টার নেবেন তা বেছে নিতে হবে। আপনি জানেন, ডেটাসেট থেকে আমরা ৩টি গানের ধরন আলাদা করেছি, তাই ৩টি দিয়ে চেষ্টা করা যাক:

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

আপনি পূর্বাভাস করা ক্লাস্টারগুলোর একটি অ্যারে প্রিন্ট হতে দেখছেন (০, ১, অথবা ২) ডেটাফ্রেমের প্রতিটি সারির জন্য।

1. এই অ্যারে ব্যবহার করে একটি ‘সিলুয়েট স্কোর’ হিসাব করুন:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## সিলুয়েট স্কোর

১-এর কাছাকাছি সিলুয়েট স্কোর খুঁজুন। এই স্কোর -১ থেকে ১-এর মধ্যে পরিবর্তিত হয়; স্কোর ১ হলে ক্লাস্টারটি ঘন এবং অন্য ক্লাস্টারগুলো থেকে সুস্পষ্টভাবে পৃথক। ০-এর কাছাকাছি মান বোঝায় ক্লাস্টারগুলো একে অপরের সঙ্গে মিশে আছে এবং নমুনাগুলো পার্শ্ববর্তী ক্লাস্টারগুলোর সিদ্ধান্তসীমার খুব কাছাকাছি। [(উৎস)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

আমাদের স্কোর **.53**, অতএব এটি ঠিক মাঝামাঝি। এর অর্থ, এই ধরনের ক্লাস্টারিংয়ের জন্য আমাদের ডেটা বিশেষ উপযোগী নয়, তবে চলুন এগিয়ে যাই।

### অনুশীলন - একটি মডেল তৈরি করুন

1. আমদানি করুন `KMeans` এবং ক্লাস্টারিং প্রক্রিয়া শুরু করুন।

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    এখানে কয়েকটি বিষয় ব্যাখ্যা করা দরকার।

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### এলবো পদ্ধতি

আগে আপনি অনুমান করেছিলেন যে, ৩টি গানের ধরন লক্ষ্য করায় ৩টি ক্লাস্টার বেছে নেওয়া উচিত। কিন্তু আসলেই কি তাই?

1. নিশ্চিত হতে ‘এলবো পদ্ধতি’ ব্যবহার করুন।

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    আপনার তৈরি করা `wcss` চলকটি ব্যবহার করে একটি চার্ট তৈরি করুন, যা এলবোর ‘বাঁক’ কোথায় আছে তা দেখাবে; এর মাধ্যমে ক্লাস্টারের সর্বোত্তম সংখ্যা বোঝা যায়। হয়তো এটি **হয়** 3!

    ![elbow method](../../../../translated_images/bn/elbow.72676169eed744ff.webp)

## অনুশীলন - ক্লাস্টারগুলো দেখান

1. প্রক্রিয়াটি আবার চেষ্টা করুন, এবার তিনটি ক্লাস্টার নির্ধারণ করে ক্লাস্টারগুলোকে স্ক্যাটারপ্লট হিসেবে দেখান:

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

1. মডেলটির নির্ভুলতা যাচাই করুন:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    এই মডেলের নির্ভুলতা খুব ভালো নয়, আর ক্লাস্টারগুলোর আকৃতি আপনাকে এর কারণের আভাস দেয়। 

    ![clusters](../../../../translated_images/bn/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/bn/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## ভ্যারিয়েন্স

ভ্যারিয়েন্সকে সংজ্ঞায়িত করা হয় “গড় থেকে বর্গকৃত পার্থক্যগুলোর গড়” হিসেবে [(উৎস)](https://www.mathsisfun.com/data/standard-deviation.html)। এই ক্লাস্টারিং সমস্যার প্রেক্ষাপটে, এর অর্থ হলো আমাদের ডেটাসেটের সংখ্যাগুলো গড় থেকে কিছুটা বেশি বিচ্যুত হওয়ার প্রবণতা রাখে। 

✅ এই সমস্যাটি কীভাবে সমাধান করা যায়, তা নিয়ে ভাবার জন্য এটি দারুণ সময়। ডেটা আরও একটু পরিমার্জন করবেন? ভিন্ন কলাম ব্যবহার করবেন? অন্য অ্যালগরিদম ব্যবহার করবেন? ইঙ্গিত: চেষ্টা করুন [আপনার ডেটা স্কেল করতে](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) এটিকে স্বাভাবিকীকরণ করতে এবং অন্য কলাম পরীক্ষা করতে।

> ধারণাটি আরও ভালোভাবে বুঝতে এই ‘[ভ্যারিয়েন্স ক্যালকুলেটর](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)’ ব্যবহার করে দেখুন।

---

## 🚀চ্যালেঞ্জ

এই নোটবুকটি নিয়ে কিছু সময় কাজ করুন এবং প্যারামিটারগুলো পরিবর্তন করে দেখুন। ডেটা আরও ভালোভাবে পরিষ্কার করে মডেলের নির্ভুলতা বাড়াতে পারবেন কি (উদাহরণস্বরূপ, আউটলায়ার সরিয়ে)? নির্দিষ্ট ডেটা নমুনাকে বেশি গুরুত্ব দিতে আপনি ওজন ব্যবহার করতে পারেন। আরও ভালো ক্লাস্টার তৈরির জন্য আর কী করতে পারেন?

ইঙ্গিত: ডেটা স্কেল করে দেখুন। নোটবুকে এমন মন্তব্য করা কোড আছে, যা ডেটা কলামগুলোর রেঞ্জকে আরও কাছাকাছি করতে standard scaling যোগ করে। দেখবেন, সিলুয়েট স্কোর কমলেও এলবো গ্রাফের ‘বাঁক’ মসৃণ হয়। এর কারণ, ডেটা স্কেল না করলে কম ভ্যারিয়েন্সের ডেটা বেশি গুরুত্ব পায়। এই সমস্যাটি সম্পর্কে আরও পড়ুন [এখানে](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [পাঠ-পরবর্তী কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## পর্যালোচনা ও স্ব-অধ্যয়ন

একটি K-Means Simulator দেখে নিন [যেমন এটি](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)। নমুনা ডেটা পয়েন্টকে দৃশ্যায়িত করতে এবং সেগুলোর সেন্ট্রয়েড নির্ধারণ করতে এই টুলটি ব্যবহার করতে পারেন। ডেটার এলোমেলোভাব, ক্লাস্টারের সংখ্যা এবং সেন্ট্রয়েডের সংখ্যা পরিবর্তন করতে পারবেন। ডেটাকে কীভাবে দলে ভাগ করা যায়, তা বুঝতে কি এটি আপনাকে সাহায্য করে?

এছাড়াও, দেখে নিন [K-Means-সম্পর্কিত এই হ্যান্ডআউটটি](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Stanford থেকে।

## অ্যাসাইনমেন্ট

[বিভিন্ন ক্লাস্টারিং পদ্ধতি চেষ্টা করুন](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->