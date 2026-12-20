# K-Means အစုဖွဲ့ခြင်း

## [သင်ခန်းစာမတိုင်မီ ဖြေဆိုရန် ဉာဏ်စမ်းမေးခွန်း](https://ff-quizzes.netlify.app/en/ml/quiz/29)

ဤသင်ခန်းစာတွင် Scikit-learn နှင့် ယခင်က ထည့်သွင်းထားသော နိုင်ဂျီးရီးယားဂီတဒေတာအစုကို အသုံးပြု၍ အစုများ မည်သို့ဖန်တီးရမည်ကို သင်လေ့လာမည်။ အစုဖွဲ့ခြင်းအတွက် K-Means ၏ အခြေခံများကို လေ့လာကြမည်။ ယခင်သင်ခန်းစာတွင် သင်လေ့လာခဲ့သည့်အတိုင်း အစုများနှင့် အလုပ်လုပ်ရန် နည်းလမ်းများစွာရှိပြီး အသုံးပြုသည့်နည်းလမ်းသည် သင့်ဒေတာပေါ် မူတည်ကြောင်း သတိပြုပါ။ K-Means သည် အသုံးအများဆုံး အစုဖွဲ့နည်းလမ်းဖြစ်သောကြောင့် ၎င်းကို စမ်းသုံးကြည့်မည်။ စလိုက်ကြရအောင်!

သင်လေ့လာရမည့် ဝေါဟာရများမှာ-

- Silhouette အမှတ်တွက်ချက်ခြင်း
- တံတောင်ဆစ်နည်းလမ်း
- Inertia
- ကွဲလွဲမှု

## နိဒါန်း

[K-Means အစုဖွဲ့ခြင်း](https://wikipedia.org/wiki/K-means_clustering) သည် signal processing နယ်ပယ်မှ ဆင်းသက်လာသော နည်းလမ်းတစ်ခုဖြစ်သည်။ လေ့လာချက်များစွာကို အသုံးပြု၍ ဒေတာအုပ်စုများကို 'k' အစုများအဖြစ် ခွဲဝေရန်နှင့် ပိုင်းခြားရန် အသုံးပြုသည်။ လေ့လာချက်တစ်ခုစီသည် သတ်မှတ်ထားသော ဒေတာအမှတ်ကို အနီးဆုံး 'ပျမ်းမျှတန်ဖိုး' သို့မဟုတ် အစုတစ်ခု၏ ဗဟိုအမှတ်နှင့် အနီးဆုံးဖြစ်အောင် အုပ်စုဖွဲ့ပေးသည်။

အစုများကို မြင်သာအောင် ဖော်ပြနိုင်သည်၊ ၎င်းတို့မှာ [Voronoi ပုံများ](https://wikipedia.org/wiki/Voronoi_diagram)ဖြစ်ပြီး ၎င်းတို့တွင် အမှတ်တစ်ခု (သို့မဟုတ် 'အစေ့') နှင့် ၎င်းနှင့်သက်ဆိုင်သော နယ်မြေ ပါဝင်သည်။ 

![Voronoi ပုံ](../../../../translated_images/my/voronoi.1dc1613fb0439b95.webp)

> အချက်အလက်ပုံကို ဖန်တီးသူ [Jen Looper](https://twitter.com/jenlooper)

K-Means အစုဖွဲ့ခြင်း လုပ်ငန်းစဉ် [ကို အဆင့်သုံးဆင့်ဖြင့် လုပ်ဆောင်သည်](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. အယ်လဂိုရီသမ်သည် ဒေတာအစုမှ နမူနာယူ၍ ဗဟိုအမှတ် k ခုကို ရွေးချယ်သည်။ ထို့နောက် အောက်ပါအတိုင်း ထပ်ခါတလဲလဲ လုပ်ဆောင်သည်-
    1. နမူနာတစ်ခုစီကို အနီးဆုံး centroid သို့ သတ်မှတ်ပေးသည်။
    2. ယခင် centroid များသို့ သတ်မှတ်ထားသော နမူနာအားလုံး၏ ပျမ်းမျှတန်ဖိုးကို တွက်ချက်ပြီး centroid အသစ်များ ဖန်တီးသည်။
    3. ထို့နောက် centroid အသစ်များနှင့် အဟောင်းများကြား ကွာခြားချက်ကို တွက်ချက်ပြီး centroid များ တည်ငြိမ်သွားသည်အထိ ထပ်လုပ်သည်။

K-Means ကို အသုံးပြုရာတွင် အားနည်းချက်တစ်ခုမှာ 'k'၊ ဆိုလိုသည်မှာ centroid အရေအတွက်ကို ကြိုတင်သတ်မှတ်ရန် လိုအပ်ခြင်းဖြစ်သည်။ ကံကောင်းစွာဖြင့် 'တံတောင်ဆစ်နည်းလမ်း' သည် 'k' အတွက် သင့်လျော်သော အစတန်ဖိုးကို ခန့်မှန်းပေးနိုင်သည်။ ခဏအကြာတွင် ၎င်းကို စမ်းသုံးကြည့်မည်။

## လိုအပ်ချက်

ဤသင်ခန်းစာတွင် [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) ဖိုင်ကို အသုံးပြုမည်ဖြစ်ပြီး၊ ထိုဖိုင်တွင် ဒေတာထည့်သွင်းခြင်းနှင့် ယခင်သင်ခန်းစာတွင် သင်ပြုလုပ်ခဲ့သော အခြေခံသန့်စင်ခြင်းတို့ ပါဝင်သည်။

## လေ့ကျင့်ခန်း - ပြင်ဆင်ခြင်း

သီချင်းဒေတာကို နောက်တစ်ကြိမ် ပြန်ကြည့်ခြင်းဖြင့် စတင်ပါ။

1. ကော်လံတစ်ခုစီအတွက် `boxplot()` ဟုခေါ်၍ boxplot တစ်ခု ဖန်တီးပါ-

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

    ဤဒေတာတွင် အနည်းငယ် ဆူညံမှုရှိသည်။ ကော်လံတစ်ခုစီကို boxplot အဖြစ် ကြည့်ခြင်းဖြင့် အလွန်ကွာခြားသော တန်ဖိုးများကို မြင်နိုင်သည်။

    ![outliers](../../../../translated_images/my/boxplots.8228c29dabd0f292.webp)

ဒေတာအစုကို စစ်ဆေးပြီး ဤအလွန်ကွာခြားသော တန်ဖိုးများကို ဖယ်ရှားနိုင်သော်လည်း ထိုသို့လုပ်လျှင် ဒေတာအလွန်နည်းသွားမည်။

1. ယခုအတွက် အစုဖွဲ့လေ့ကျင့်ခန်းတွင် အသုံးပြုမည့် ကော်လံများကို ရွေးပါ။ အပိုင်းအခြားတူညီသည့် ကော်လံများကို ရွေးပြီး `artist_top_genre` ကော်လံကို ကိန်းဂဏန်းဒေတာအဖြစ် ကုဒ်ပြောင်းပါ-

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. ယခု သင်ရည်ရွယ်ထားသော အစုအရေအတွက်ကို ရွေးချယ်ရန် လိုအပ်သည်။ ဒေတာအစုမှ သီချင်းအမျိုးအစား 3 မျိုးကို ခွဲထုတ်ထားကြောင်း သိထားသဖြင့် 3 ကို စမ်းကြည့်ကြပါစို့-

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

ခန့်မှန်းထားသော အစုများကို ပြသသည့် အခင်းအကျင်းတစ်ခုကို မြင်ရမည် (0၊ 1 သို့မဟုတ် 2) ဒေတာဘောင်၏ အတန်းတစ်ခုစီအတွက်။

1. ဤအခင်းအကျင်းကို အသုံးပြု၍ 'silhouette အမှတ်' ကို တွက်ချက်ပါ-

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhouette အမှတ်

1 နှင့် ပိုနီးသော silhouette အမှတ်ကို ရှာပါ။ ဤအမှတ်သည် -1 မှ 1 အထိ ကွဲပြားပြီး အမှတ် 1 ဖြစ်လျှင် အစုသည် သိပ်သည်းကာ အခြားအစုများနှင့် ကောင်းစွာကွဲပြားနေသည်။ 0 နှင့်နီးသော တန်ဖိုးသည် ဆုံးဖြတ်ချက်နယ်နိမိတ်အနီးတွင် နမူနာများရှိနေသည့် ထပ်နေသောအစုများကို ကိုယ်စားပြုသည်။ [(ရင်းမြစ်)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

ကျွန်ုပ်တို့၏အမှတ်မှာ **.53**, ဖြစ်၍ အလယ်တည့်တည့်တွင် ရှိနေသည်။ ဤအချက်က ကျွန်ုပ်တို့၏ဒေတာသည် ဤအစုဖွဲ့နည်းလမ်းအတွက် အထူးသင့်လျော်ခြင်းမရှိကြောင်း ညွှန်ပြသော်လည်း ဆက်လုပ်ကြည့်ကြပါစို့။

### လေ့ကျင့်ခန်း - မော်ဒယ်တစ်ခု တည်ဆောက်ခြင်း

1. ထည့်သွင်းပါ `KMeans` ပြီး အစုဖွဲ့ခြင်းလုပ်ငန်းစဉ်ကို စတင်ပါ။

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    ဤနေရာတွင် ရှင်းပြသင့်သည့် အပိုင်းအချို့ ရှိသည်။

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### တံတောင်ဆစ်နည်းလမ်း

ယခင်က သင်သတ်မှတ်ခဲ့သည့်အတိုင်း သီချင်းအမျိုးအစား 3 မျိုးကို ရည်ရွယ်ထားသောကြောင့် အစု 3 ခုကို ရွေးချယ်သင့်သည်ဟု ခန့်မှန်းခဲ့သည်။ သို့သော် အမှန်တကယ်လည်း ထိုသို့ဖြစ်ပါသလား။

1. 'တံတောင်ဆစ်နည်းလမ်း' ကို အသုံးပြု၍ သေချာအောင်လုပ်ပါ။

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    ယခင်အဆင့်တွင် သင်ဖန်တီးခဲ့သော `wcss` ကိန်းရှင်ကို အသုံးပြုပြီး တံတောင်ဆစ်၏ 'ကွေးနေသောနေရာ' ကို ပြသသည့် ဇယားတစ်ခု ဖန်တီးပါ။ ၎င်းက အကောင်းဆုံး အစုအရေအတွက်ကို ညွှန်ပြသည်။ ဖြစ်နိုင်သည်မှာ ၎င်း **ဖြစ်သည်** 3!

    ![elbow method](../../../../translated_images/my/elbow.72676169eed744ff.webp)

## လေ့ကျင့်ခန်း - အစုများကို ပြသခြင်း

1. လုပ်ငန်းစဉ်ကို ထပ်မံစမ်းကြည့်ပါ။ ယခုတစ်ကြိမ်တွင် အစုသုံးခု သတ်မှတ်ပြီး အစုများကို scatterplot အဖြစ် ပြသပါ-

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

1. မော်ဒယ်၏ တိကျမှုကို စစ်ဆေးပါ-

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    ဤမော်ဒယ်၏ တိကျမှုမှာ မကောင်းလှပါ၊ အစုများ၏ ပုံသဏ္ဌာန်က အကြောင်းရင်းကို အရိပ်အမြွက်ပြသည်။ 

    ![clusters](../../../../translated_images/my/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/my/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## ကွဲလွဲမှု

ကွဲလွဲမှုကို “ပျမ်းမျှတန်ဖိုးမှ ကွာခြားချက်များ၏ နှစ်ထပ်ကိန်းများ၏ ပျမ်းမျှ” ဟု သတ်မှတ်သည် [(ရင်းမြစ်)](https://www.mathsisfun.com/data/standard-deviation.html)။ ဤအစုဖွဲ့ခြင်းပြဿနာအရ ဆိုလိုသည်မှာ ကျွန်ုပ်တို့၏ဒေတာအစုရှိ ကိန်းဂဏန်းများသည် ပျမ်းမျှတန်ဖိုးမှ အနည်းငယ်များစွာ ကွာဟနေတတ်ခြင်းဖြစ်သည်။ 

✅ ဤပြဿနာကို မည်သို့ပြင်ဆင်နိုင်မည်ဆိုသည်ကို စဉ်းစားရန် အချိန်ကောင်းတစ်ခုဖြစ်သည်။ ဒေတာကို နောက်ထပ် အနည်းငယ် ပြင်ဆင်မလား။ ကော်လံအခြားများကို အသုံးပြုမလား။ အယ်လဂိုရီသမ်တစ်ခု ပြောင်းသုံးမလား။ အရိပ်အမြွက်- [ဒေတာကို စကေးညှိကြည့်ပါ](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) ၎င်းကို ပုံမှန်ဖြစ်အောင်ပြုလုပ်ပြီး အခြားကော်လံများကို စမ်းသပ်ကြည့်ပါ။

> ဤ '[ကွဲလွဲမှုတွက်ချက်စက်](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' ကို စမ်းသုံး၍ သဘောတရားကို ပိုမိုနားလည်အောင်လုပ်ပါ။

---

## 🚀 စိန်ခေါ်မှု

ဤမှတ်စုစာအုပ်ကို အချိန်ယူလေ့လာပြီး ပါရာမီတာများကို ပြင်ဆင်ကြည့်ပါ။ ဒေတာကို ပိုမိုသန့်စင်ခြင်းဖြင့် မော်ဒယ်၏ တိကျမှုကို မြှင့်တင်နိုင်ပါသလား (ဥပမာ၊ အလွန်ကွာခြားသော တန်ဖိုးများကို ဖယ်ရှားခြင်းဖြင့်)? သတ်မှတ်ထားသော ဒေတာနမူနာများကို ပိုမိုအလေးပေးရန် weight များကို အသုံးပြုနိုင်သည်။ ပိုမိုကောင်းမွန်သော အစုများ ဖန်တီးရန် အခြားဘာလုပ်နိုင်သေးသနည်း။

အရိပ်အမြွက်- ဒေတာကို စကေးညှိကြည့်ပါ။ မှတ်စုစာအုပ်တွင် မှတ်ချက်ပိတ်ထားသော ကုဒ်တစ်ခုရှိပြီး ၎င်းသည် ဒေတာကော်လံများ၏ အပိုင်းအခြားများ ပိုမိုနီးစပ်စေရန် standard scaling ကို ထည့်သွင်းပေးသည်။ silhouette အမှတ် ကျဆင်းသွားသော်လည်း တံတောင်ဆစ်ဂရပ်ရှိ 'ကွေးနေသောနေရာ' ပိုမိုချောမွေ့သွားသည်ကို သင်တွေ့ရမည်။ အကြောင်းမှာ ဒေတာကို စကေးမညှိဘဲထားခြင်းဖြင့် ကွဲလွဲမှုနည်းသော ဒေတာကို ပိုမိုအလေးပေးစေသောကြောင့် ဖြစ်သည်။ ဤပြဿနာအကြောင်း နောက်ထပ်ဖတ်ရှုရန် [ဤနေရာတွင်](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [သင်ခန်းစာပြီးနောက် ဖြေဆိုရန် ဉာဏ်စမ်းမေးခွန်း](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## ပြန်လည်သုံးသပ်ခြင်းနှင့် ကိုယ်တိုင်လေ့လာခြင်း

K-Means Simulator တစ်ခုကို လေ့လာကြည့်ပါ [ဥပမာ ဤတစ်ခု](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)။ ဤကိရိယာကို အသုံးပြုပြီး နမူနာဒေတာအမှတ်များကို မြင်သာအောင်ပြသကာ ၎င်းတို့၏ centroid များကို သတ်မှတ်နိုင်သည်။ ဒေတာ၏ ကျပန်းဖြစ်မှု၊ အစုအရေအတွက်နှင့် centroid အရေအတွက်တို့ကို ပြင်ဆင်နိုင်သည်။ ဒေတာကို မည်သို့အုပ်စုဖွဲ့နိုင်ကြောင်း နားလည်ရန် ၎င်းက အထောက်အကူပြုပါသလား။

ထို့အပြင် [K-Means အကြောင်း ဤလက်ကမ်းစာစောင်ကို](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Stanford မှ ထုတ်ဝေထားသည်။

## တာဝန်

[အစုဖွဲ့နည်းလမ်းအမျိုးမျိုးကို စမ်းသပ်ကြည့်ပါ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ပြောကြားချက်**
ဤစာတမ်းကို AI ဘာသာပြန်ဝန်ဆောင်မှု [Co-op Translator](https://github.com/Azure/co-op-translator) အသုံးပြု၍ ဘာသာပြန်ထားပါသည်။ ကျွန်ုပ်တို့သည် တိကျမှန်ကန်မှုအတွက် ကြိုးပမ်းနေသော်လည်း၊ စက်ကိရိယာဘာသာပြန်ခြင်းများတွင် အမှားများ သို့မဟုတ် မှားယွင်းချက်များ ပါဝင်နိုင်ကြောင်း သတိပြုပါရန် လိုအပ်ပါသည်။ မူလစာတမ်းကို မူရင်းဘာသာဖြင့်သာ ယုံကြည်စိတ်ချရသော အချက်အလက်အဖြစ် သတ်မှတ်သင့်သည်။ အရေးကြီးသည့် သတင်းအချက်အလက်များအတွက် ပရော်ဖက်ရှင်နယ် လူသားဘာသာပြန်သူဝန်ဆောင်မှုကို အကြံပြုပါသည်။ ဤဘာသာပြန်ချက်ကို အသုံးပြုခြင်းမှ ဖြစ်ပေါ်လာသော နားလည်မှုကွာခြားမှုများ သို့မဟုတ် မမှန်ကန်သော အသုံးပြုမှုများအတွက် ကျွန်ုပ်တို့ တာဝန်မခံပါ။
<!-- CO-OP TRANSLATOR DISCLAIMER END -->