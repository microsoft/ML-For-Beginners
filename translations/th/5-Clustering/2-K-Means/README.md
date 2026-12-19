# การจัดกลุ่มด้วย K-Means

## [แบบทดสอบก่อนเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/29)

ในบทเรียนนี้ คุณจะได้เรียนรู้วิธีสร้างคลัสเตอร์โดยใช้ Scikit-learn และชุดข้อมูลเพลงไนจีเรียที่คุณนำเข้าไว้ก่อนหน้านี้ เราจะพูดถึงพื้นฐานของการจัดกลุ่มด้วย K-Means โปรดจำไว้ว่า ดังที่คุณได้เรียนรู้ในบทเรียนก่อนหน้า มีหลายวิธีในการทำงานกับคลัสเตอร์ และวิธีที่คุณใช้ก็ขึ้นอยู่กับข้อมูลของคุณ เราจะลองใช้ K-Means เนื่องจากเป็นเทคนิคการจัดกลุ่มที่พบได้บ่อยที่สุด มาเริ่มกันเลย!

คำศัพท์ที่คุณจะได้เรียนรู้:

- การให้คะแนน Silhouette
- วิธีข้อศอก
- ความเฉื่อย
- ความแปรปรวน

## บทนำ

[การจัดกลุ่มด้วย K-Means](https://wikipedia.org/wiki/K-means_clustering) เป็นวิธีการที่มีที่มาจากสาขาการประมวลผลสัญญาณ ใช้แบ่งและจัดกลุ่มข้อมูลออกเป็นคลัสเตอร์จำนวน 'k' โดยอาศัยชุดการสังเกต แต่ละการสังเกตจะใช้จัดกลุ่มจุดข้อมูลให้อยู่ใกล้กับ 'ค่าเฉลี่ย' ที่ใกล้ที่สุด หรือจุดศูนย์กลางของคลัสเตอร์

คลัสเตอร์สามารถแสดงเป็นภาพได้ในรูปแบบของ [แผนภาพโวโรนอย](https://wikipedia.org/wiki/Voronoi_diagram)ซึ่งประกอบด้วยจุด (หรือ 'จุดตั้งต้น') และบริเวณที่สอดคล้องกัน 

![แผนภาพโวโรนอย](../../../../translated_images/th/voronoi.1dc1613fb0439b95.webp)

> อินโฟกราฟิกโดย [Jen Looper](https://twitter.com/jenlooper)

กระบวนการจัดกลุ่มด้วย K-Means [ดำเนินการเป็นกระบวนการสามขั้นตอน](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. อัลกอริทึมเลือกจุดศูนย์กลางจำนวน k จุดโดยสุ่มตัวอย่างจากชุดข้อมูล หลังจากนั้นจะวนทำขั้นตอนต่อไปนี้:
    1. กำหนดตัวอย่างแต่ละรายการให้กับเซนทรอยด์ที่ใกล้ที่สุด
    2. สร้างเซนทรอยด์ใหม่โดยหาค่าเฉลี่ยของตัวอย่างทั้งหมดที่กำหนดให้กับเซนทรอยด์เดิม
    3. จากนั้นคำนวณความแตกต่างระหว่างเซนทรอยด์ใหม่กับเซนทรอยด์เดิม แล้วทำซ้ำจนกว่าเซนทรอยด์จะคงที่

ข้อเสียอย่างหนึ่งของการใช้ K-Means คือคุณต้องกำหนดค่า 'k' ซึ่งหมายถึงจำนวนเซนทรอยด์ โชคดีที่ 'วิธีข้อศอก' ช่วยประมาณค่าเริ่มต้นที่เหมาะสมสำหรับ 'k' ได้ อีกสักครู่คุณจะได้ลองใช้วิธีนี้

## ข้อกำหนดเบื้องต้น

ในบทเรียนนี้ คุณจะทำงานกับไฟล์ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) ซึ่งมีการนำเข้าข้อมูลและการทำความสะอาดข้อมูลเบื้องต้นที่คุณทำไว้ในบทเรียนที่แล้ว

## แบบฝึกหัด - การเตรียมข้อมูล

เริ่มต้นด้วยการตรวจดูข้อมูลเพลงอีกครั้ง

1. สร้างแผนภาพกล่อง โดยเรียกใช้ `boxplot()` กับแต่ละคอลัมน์:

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

    ข้อมูลนี้มีสัญญาณรบกวนอยู่บ้าง เมื่อดูแต่ละคอลัมน์ในรูปแผนภาพกล่อง คุณจะเห็นค่าผิดปกติ

    ![outliers](../../../../translated_images/th/boxplots.8228c29dabd0f292.webp)

คุณสามารถไล่ดูชุดข้อมูลและลบค่าผิดปกติเหล่านี้ได้ แต่จะทำให้ข้อมูลเหลือน้อยมาก

1. ตอนนี้ให้เลือกคอลัมน์ที่จะใช้ในแบบฝึกหัดการจัดกลุ่ม เลือกคอลัมน์ที่มีช่วงค่าใกล้เคียงกัน และเข้ารหัสคอลัมน์ `artist_top_genre` ให้เป็นข้อมูลตัวเลข:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. ตอนนี้คุณต้องเลือกว่าจะใช้คลัสเตอร์กี่กลุ่ม คุณทราบว่ามีแนวเพลง 3 ประเภทที่เราแยกออกมาจากชุดข้อมูล ดังนั้นลองใช้ 3 กลุ่ม:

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

คุณจะเห็นอาร์เรย์ที่พิมพ์ออกมาพร้อมคลัสเตอร์ที่คาดการณ์ไว้ (0, 1 หรือ 2) สำหรับแต่ละแถวของ dataframe

1. ใช้อาร์เรย์นี้คำนวณ 'คะแนน silhouette':

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## คะแนน Silhouette

พยายามให้คะแนน silhouette ใกล้เคียง 1 คะแนนนี้มีค่าตั้งแต่ -1 ถึง 1 และหากคะแนนเป็น 1 คลัสเตอร์จะหนาแน่นและแยกออกจากคลัสเตอร์อื่นได้ชัดเจน ค่าใกล้ 0 แสดงว่าคลัสเตอร์ซ้อนทับกัน โดยมีตัวอย่างอยู่ใกล้เส้นแบ่งการตัดสินใจของคลัสเตอร์ข้างเคียงมาก [(แหล่งที่มา)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

คะแนนของเราคือ **.53**, จึงอยู่ตรงกลางพอดี แสดงว่าข้อมูลของเราไม่เหมาะกับการจัดกลุ่มประเภทนี้เป็นพิเศษ แต่ลองทำต่อกัน

### แบบฝึกหัด - สร้างโมเดล

1. นำเข้า `KMeans` แล้วเริ่มกระบวนการจัดกลุ่ม

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    มีบางส่วนที่ควรอธิบายเพิ่มเติม

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### วิธีข้อศอก

ก่อนหน้านี้คุณสันนิษฐานว่า เนื่องจากคุณกำหนดเป้าหมายไว้ที่แนวเพลง 3 ประเภท คุณจึงควรเลือก 3 คลัสเตอร์ แต่เป็นเช่นนั้นจริงหรือไม่

1. ใช้ 'วิธีข้อศอก' เพื่อตรวจสอบให้แน่ใจ

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    ใช้ตัวแปร `wcss` ที่คุณสร้างไว้ในขั้นตอนก่อนหน้า เพื่อสร้างกราฟแสดงตำแหน่งที่เกิด 'ข้อพับ' ของข้อศอก ซึ่งบ่งบอกจำนวนคลัสเตอร์ที่เหมาะสมที่สุด บางทีอาจ **เป็น** 3!

    ![elbow method](../../../../translated_images/th/elbow.72676169eed744ff.webp)

## แบบฝึกหัด - แสดงคลัสเตอร์

1. ลองทำขั้นตอนนี้อีกครั้ง โดยคราวนี้กำหนดให้มีสามคลัสเตอร์ แล้วแสดงคลัสเตอร์เป็นแผนภาพกระจาย:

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

1. ตรวจสอบความแม่นยำของโมเดล:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    โมเดลนี้มีความแม่นยำไม่ดีนัก และรูปร่างของคลัสเตอร์ก็เป็นคำใบ้ให้คุณเห็นสาเหตุ 

    ![clusters](../../../../translated_images/th/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/th/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## ความแปรปรวน

ความแปรปรวนหมายถึง "ค่าเฉลี่ยของผลต่างกำลังสองจากค่าเฉลี่ย" [(แหล่งที่มา)](https://www.mathsisfun.com/data/standard-deviation.html)ในบริบทของปัญหาการจัดกลุ่มนี้ หมายถึงตัวเลขในชุดข้อมูลของเรามีแนวโน้มเบี่ยงเบนจากค่าเฉลี่ยมากเกินไป 

✅ นี่เป็นช่วงเวลาที่ดีที่จะลองคิดถึงวิธีต่าง ๆ ที่คุณสามารถแก้ไขปัญหานี้ได้ ลองปรับข้อมูลเพิ่มเติมไหม ใช้คอลัมน์อื่นไหม ใช้อัลกอริทึมอื่นไหม คำใบ้: ลอง [ปรับสเกลข้อมูลของคุณ](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) เพื่อปรับข้อมูลให้เป็นมาตรฐาน แล้วทดสอบคอลัมน์อื่น ๆ

> ลองใช้ '[เครื่องคำนวณความแปรปรวน](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' นี้เพื่อทำความเข้าใจแนวคิดให้มากขึ้น

---

## 🚀ความท้าทาย

ใช้เวลากับโน้ตบุ๊กนี้สักหน่อย ลองปรับพารามิเตอร์ คุณจะเพิ่มความแม่นยำของโมเดลได้ไหม โดยทำความสะอาดข้อมูล (เพิ่มเติม เช่น ลบค่าผิดปกติ)คุณสามารถใช้น้ำหนักเพื่อให้ความสำคัญกับตัวอย่างข้อมูลบางรายการมากขึ้นได้ คุณยังทำอะไรได้อีกบ้างเพื่อสร้างคลัสเตอร์ที่ดีขึ้น

คำใบ้: ลองปรับสเกลข้อมูล ในโน้ตบุ๊กมีโค้ดที่ใส่คำอธิบายไว้ ซึ่งเพิ่มการปรับสเกลมาตรฐานเพื่อทำให้ช่วงค่าของคอลัมน์ข้อมูลใกล้เคียงกันมากขึ้น คุณจะพบว่าแม้คะแนน silhouette จะลดลง แต่ 'จุดหัก' ในกราฟข้อศอกจะเรียบขึ้น เหตุผลคือการปล่อยข้อมูลไว้โดยไม่ปรับสเกลทำให้ข้อมูลที่มีความแปรปรวนน้อยกว่ามีน้ำหนักมากขึ้น อ่านเพิ่มเติมเกี่ยวกับปัญหานี้ได้ [ที่นี่](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [แบบทดสอบหลังเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## ทบทวนและศึกษาเพิ่มเติมด้วยตนเอง

ลองดูเครื่องจำลอง K-Means [อย่างเช่นเครื่องมือนี้](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)คุณสามารถใช้เครื่องมือนี้เพื่อแสดงจุดข้อมูลตัวอย่างและหาเซนทรอยด์ได้ คุณสามารถแก้ไขความสุ่มของข้อมูล จำนวนคลัสเตอร์ และจำนวนเซนทรอยด์ได้ เครื่องมือนี้ช่วยให้คุณเห็นภาพว่าจะแบ่งกลุ่มข้อมูลได้อย่างไรหรือไม่

นอกจากนี้ ลองดู [เอกสารประกอบเรื่อง K-Means ฉบับนี้](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) จาก Stanford

## งานที่มอบหมาย

[ลองใช้วิธีการจัดกลุ่มแบบต่าง ๆ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->