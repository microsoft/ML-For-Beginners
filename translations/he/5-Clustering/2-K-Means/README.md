# אשכולות K-Means

## [בחן קצר לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/29)

בשיעור הזה תלמדו ליצור אשכולות באמצעות Scikit-learn ומערך הנתונים של מוזיקה ניגרית שייבאתם קודם. נלמד את היסודות של K-Means לאשכולות. זכרו שכפי שלמדתם בשיעור הקודם, יש דרכים רבות לעבוד עם אשכולות, והשיטה שבה תשתמשו תלויה בנתונים שלכם. ננסה את K-Means, מכיוון שזו טכניקת האשכולות הנפוצה ביותר. בואו נתחיל!

מונחים שתלמדו:

- ציון Silhouette
- שיטת המרפק
- אינרציה
- שונות

## מבוא

[אשכולות K-Means](https://wikipedia.org/wiki/K-means_clustering) היא שיטה שמקורה בתחום עיבוד האותות. משתמשים בה כדי לחלק ולפלח קבוצות של נתונים ל־'k' אשכולות באמצעות סדרת תצפיות. כל תצפית משמשת לקיבוץ נקודת נתונים נתונה עם ה'ממוצע' הקרוב ביותר שלה, או עם נקודת המרכז של אשכול.

אפשר להציג את האשכולות בצורה חזותית באמצעות [תרשימי Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), שכוללים נקודה (או 'זרע') ואת האזור המתאים לה. 

![תרשים Voronoi](../../../../translated_images/he/voronoi.1dc1613fb0439b95.webp)

> אינפוגרפיקה מאת [Jen Looper](https://twitter.com/jenlooper)

תהליך האשכולות של K-Means [מתבצע בשלושה שלבים](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. האלגוריתם בוחר k נקודות מרכז על ידי דגימה ממערך הנתונים. לאחר מכן הוא חוזר על השלבים הבאים:
    1. הוא משייך כל דגימה למרכז האשכול הקרוב ביותר.
    2. הוא יוצר מרכזי אשכול חדשים באמצעות חישוב הערך הממוצע של כל הדגימות ששויכו למרכזי האשכול הקודמים.
    3. לאחר מכן הוא מחשב את ההפרש בין מרכזי האשכול החדשים והישנים וחוזר על התהליך עד שמרכזי האשכול מתייצבים.

אחד החסרונות של K-Means הוא שצריך לקבוע את 'k', כלומר את מספר מרכזי האשכולות. למרבה המזל, 'שיטת המרפק' עוזרת להעריך ערך התחלתי טוב עבור 'k'. תנסו אותה בעוד רגע.

## דרישות קדם

בשיעור הזה תעבדו בקובץ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) שכולל את ייבוא הנתונים ואת הניקוי הראשוני שביצעתם בשיעור הקודם.

## תרגיל — הכנה

התחילו בבדיקה נוספת של נתוני השירים.

1. צרו תרשים קופסה, והפעילו את `boxplot()` עבור כל עמודה:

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

    הנתונים האלה מעט רועשים: אם תבחנו כל עמודה בתרשים קופסה, תוכלו לראות חריגים.

    ![outliers](../../../../translated_images/he/boxplots.8228c29dabd0f292.webp)

אפשר לעבור על מערך הנתונים ולהסיר את החריגים האלה, אבל אז יישארו מעט מאוד נתונים.

1. לעת עתה, בחרו באילו עמודות תשתמשו בתרגיל האשכולות. בחרו עמודות עם טווחים דומים וקודדו את `artist_top_genre` העמודה כנתונים מספריים:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. כעת צריך לבחור לכמה אשכולות לשאוף. אתם יודעים שיש שלושה ז'אנרים של שירים שהפרדנו ממערך הנתונים, אז ננסה שלושה:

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

מוצג מערך של אשכולות חזויים (0, 1 או 2) עבור כל שורה ב־dataframe.

1. השתמשו במערך הזה כדי לחשב 'ציון Silhouette':

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## ציון Silhouette

חפשו ציון Silhouette קרוב יותר ל־1. הציון נע בין ‎-1 ל־1, ואם הוא 1, האשכול צפוף ומופרד היטב מאשכולות אחרים. ערך קרוב ל־0 מייצג אשכולות חופפים, שבהם הדגימות קרובות מאוד לגבול ההחלטה של האשכולות הסמוכים. [(מקור)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

הציון שלנו הוא **.53**, ולכן הוא בדיוק באמצע. המשמעות היא שהנתונים שלנו אינם מתאימים במיוחד לסוג כזה של אשכולות, אבל נמשיך בכל זאת.

### תרגיל — בניית מודל

1. ייבאו את `KMeans` והתחילו בתהליך האשכולות.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    יש כאן כמה חלקים שכדאי להסביר.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### שיטת המרפק

קודם לכן הסקתם שמכיוון שבחרתם להתמקד בשלושה ז'אנרים של שירים, כדאי לבחור בשלושה אשכולות. אבל האם זה באמת המצב?

1. השתמשו ב'שיטת המרפק' כדי לוודא.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    השתמשו במשתנה `wcss` שיצרתם בשלב הקודם כדי ליצור תרשים שמציג היכן נמצא ה'כיפוף' במרפק, המציין את מספר האשכולות האופטימלי. אולי הוא **כן** 3!

    ![elbow method](../../../../translated_images/he/elbow.72676169eed744ff.webp)

## תרגיל — הצגת האשכולות

1. נסו שוב את התהליך, הפעם עם שלושה אשכולות, והציגו אותם בתרשים פיזור:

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

1. בדקו את דיוק המודל:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    הדיוק של המודל הזה אינו טוב במיוחד, וצורת האשכולות מרמזת לכם מדוע. 

    ![clusters](../../../../translated_images/he/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/he/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## שונות

שונות מוגדרת כ"ממוצע ההפרשים בריבוע מהממוצע" [(מקור)](https://www.mathsisfun.com/data/standard-deviation.html). בהקשר של בעיית האשכולות הזאת, הכוונה היא שהמספרים במערך הנתונים שלנו נוטים לסטות מהממוצע במידה רבה מדי. 

✅ זהו רגע מצוין לחשוב על כל הדרכים שבהן תוכלו לתקן את הבעיה. לשנות עוד קצת את הנתונים? להשתמש בעמודות אחרות? להשתמש באלגוריתם אחר? רמז: נסו [לשנות את קנה המידה של הנתונים](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) כדי לנרמל אותם ולבדוק עמודות אחרות.

> נסו את '[מחשבון השונות](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' כדי להבין את המושג קצת יותר.

---

## 🚀אתגר

הקדישו זמן לעבודה עם המחברת הזאת ולשינוי הפרמטרים. האם תוכלו לשפר את דיוק המודל באמצעות ניקוי נוסף של הנתונים (למשל, הסרת חריגים)? תוכלו להשתמש במשקולות כדי לתת חשיבות רבה יותר לדגימות נתונים מסוימות. מה עוד תוכלו לעשות כדי ליצור אשכולות טובים יותר?

רמז: נסו לשנות את קנה המידה של הנתונים. במחברת יש קוד שהושבת באמצעות הערות, שמוסיף שינוי קנה מידה סטנדרטי כדי שהטווחים של עמודות הנתונים יהיו דומים יותר. תגלו שבעוד שציון Silhouette יורד, ה'כיפוף' בגרף המרפק נעשה חלק יותר. הסיבה לכך היא שהשארת הנתונים ללא שינוי קנה מידה מאפשרת לנתונים עם שונות נמוכה יותר לקבל משקל רב יותר. קראו עוד על הבעיה הזאת [כאן](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [בחן קצר לאחר השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## חזרה ולימוד עצמי

עיינו בסימולטור K-Means [כמו זה](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). תוכלו להשתמש בכלי הזה כדי להציג נקודות נתונים לדוגמה ולזהות את מרכזי האשכולות שלהן. תוכלו לערוך את האקראיות של הנתונים, את מספר האשכולות ואת מספר מרכזי האשכולות. האם זה עוזר לכם להבין כיצד אפשר לקבץ את הנתונים?

בנוסף, עיינו ב [דף המידע הזה על K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) מאת סטנפורד.

## מטלה

[נסו שיטות אשכולות שונות](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->