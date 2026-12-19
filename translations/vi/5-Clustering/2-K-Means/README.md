# Phân cụm K-Means

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Trong bài học này, bạn sẽ tìm hiểu cách tạo các cụm bằng Scikit-learn và bộ dữ liệu nhạc Nigeria mà bạn đã nhập ở phần trước. Chúng ta sẽ tìm hiểu những kiến thức cơ bản về K-Means để phân cụm. Hãy nhớ rằng, như bạn đã học trong bài trước, có nhiều cách để làm việc với các cụm và phương pháp bạn sử dụng phụ thuộc vào dữ liệu của mình. Chúng ta sẽ thử K-Means vì đây là kỹ thuật phân cụm phổ biến nhất. Bắt đầu nào!

Các thuật ngữ bạn sẽ tìm hiểu:

- Điểm số Silhouette
- Phương pháp khuỷu tay
- Quán tính
- Phương sai

## Giới thiệu

[Phân cụm K-Means](https://wikipedia.org/wiki/K-means_clustering) là một phương pháp bắt nguồn từ lĩnh vực xử lý tín hiệu. Phương pháp này được dùng để chia và phân nhóm dữ liệu thành 'k' cụm thông qua một chuỗi quan sát. Mỗi quan sát giúp nhóm một điểm dữ liệu vào cụm có giá trị 'trung bình' gần nhất, hay điểm trung tâm của cụm.

Các cụm có thể được hình dung dưới dạng [biểu đồ Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), bao gồm một điểm (hay 'hạt giống') và vùng tương ứng với điểm đó. 

![biểu đồ Voronoi](../../../../translated_images/vi/voronoi.1dc1613fb0439b95.webp)

> đồ họa thông tin của [Jen Looper](https://twitter.com/jenlooper)

Quy trình phân cụm K-Means [được thực hiện qua ba bước](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Thuật toán chọn k điểm trung tâm bằng cách lấy mẫu từ tập dữ liệu. Sau đó, thuật toán lặp lại các bước sau:
    1. Gán mỗi mẫu cho tâm cụm gần nhất.
    2. Tạo các tâm cụm mới bằng cách lấy giá trị trung bình của tất cả mẫu được gán cho các tâm cụm trước đó.
    3. Sau đó, tính độ chênh lệch giữa các tâm cụm mới và cũ rồi lặp lại cho đến khi các tâm cụm ổn định.

Một nhược điểm của K-Means là bạn cần xác định 'k', tức số lượng tâm cụm. May mắn là 'phương pháp khuỷu tay' giúp ước tính một giá trị khởi đầu phù hợp cho 'k'. Bạn sẽ thử phương pháp này ngay sau đây.

## Điều kiện tiên quyết

Trong bài học này, bạn sẽ làm việc với tệp [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) có dữ liệu đã nhập và được làm sạch sơ bộ như bạn đã thực hiện trong bài học trước.

## Bài tập - chuẩn bị

Trước tiên, hãy xem lại dữ liệu bài hát.

1. Tạo biểu đồ hộp, gọi `boxplot()` cho mỗi cột:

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

    Dữ liệu này hơi nhiễu: khi quan sát từng cột dưới dạng biểu đồ hộp, bạn có thể thấy các giá trị ngoại lệ.

    ![outliers](../../../../translated_images/vi/boxplots.8228c29dabd0f292.webp)

Bạn có thể xem qua tập dữ liệu và loại bỏ những giá trị ngoại lệ này, nhưng như vậy dữ liệu sẽ trở nên khá ít.

1. Hiện tại, hãy chọn những cột bạn sẽ dùng cho bài tập phân cụm. Chọn các cột có phạm vi giá trị tương tự và mã hóa cột `artist_top_genre` thành dữ liệu dạng số:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Bây giờ, bạn cần chọn số cụm muốn nhắm đến. Bạn biết rằng có 3 thể loại bài hát được phân tách từ tập dữ liệu, vậy hãy thử 3 cụm:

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

Bạn sẽ thấy một mảng được in ra, trong đó có các cụm dự đoán (0, 1 hoặc 2) cho mỗi hàng trong dataframe.

1. Dùng mảng này để tính 'điểm Silhouette':

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Điểm Silhouette

Hãy tìm điểm Silhouette gần 1 hơn. Điểm này nằm trong khoảng từ -1 đến 1; nếu điểm bằng 1, cụm sẽ dày đặc và tách biệt rõ với các cụm khác. Giá trị gần 0 biểu thị các cụm chồng lấn, với các mẫu nằm rất gần ranh giới quyết định của những cụm lân cận. [(Nguồn)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Điểm của chúng ta là **.53**, nằm ngay khoảng giữa. Điều này cho thấy dữ liệu không thực sự phù hợp với kiểu phân cụm này, nhưng hãy tiếp tục.

### Bài tập - xây dựng mô hình

1. Nhập `KMeans` và bắt đầu quy trình phân cụm.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Có một vài phần ở đây cần được giải thích.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Phương pháp khuỷu tay

Trước đó, bạn suy luận rằng vì muốn nhắm đến 3 thể loại bài hát nên cần chọn 3 cụm. Nhưng có đúng vậy không?

1. Hãy dùng 'phương pháp khuỷu tay' để kiểm tra.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Dùng biến `wcss` mà bạn đã tạo ở bước trước để lập biểu đồ thể hiện vị trí 'chỗ gấp khúc' của khuỷu tay, qua đó chỉ ra số cụm tối ưu. Có thể nó **là** 3!

    ![elbow method](../../../../translated_images/vi/elbow.72676169eed744ff.webp)

## Bài tập - hiển thị các cụm

1. Thử lại quy trình, lần này đặt số cụm là ba và hiển thị các cụm dưới dạng biểu đồ phân tán:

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

1. Kiểm tra độ chính xác của mô hình:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Độ chính xác của mô hình này không cao lắm, và hình dạng các cụm cho bạn biết lý do. 

    ![clusters](../../../../translated_images/vi/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/vi/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Phương sai

Phương sai được định nghĩa là “trung bình của bình phương các độ lệch so với giá trị trung bình” [(Nguồn)](https://www.mathsisfun.com/data/standard-deviation.html). Trong bối cảnh bài toán phân cụm này, khái niệm đó nói đến việc các giá trị trong tập dữ liệu có xu hướng lệch khá nhiều so với giá trị trung bình. 

✅ Đây là thời điểm thích hợp để suy nghĩ về những cách bạn có thể khắc phục vấn đề này. Tinh chỉnh dữ liệu thêm một chút? Dùng các cột khác? Dùng thuật toán khác? Gợi ý: Hãy thử [chuẩn hóa dữ liệu theo tỷ lệ](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) để chuẩn hóa dữ liệu và thử các cột khác.

> Hãy thử “[công cụ tính phương sai](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)” này để hiểu thêm về khái niệm.

---

## 🚀Thử thách

Hãy dành thời gian thử nghiệm với notebook này và tinh chỉnh các tham số. Bạn có thể cải thiện độ chính xác của mô hình bằng cách làm sạch dữ liệu kỹ hơn (chẳng hạn như loại bỏ các giá trị ngoại lệ)không? Bạn có thể dùng trọng số để tăng mức độ ảnh hưởng của một số mẫu dữ liệu. Bạn còn có thể làm gì để tạo ra các cụm tốt hơn?

Gợi ý: Hãy thử chuẩn hóa dữ liệu theo tỷ lệ. Trong notebook có đoạn mã được chú thích để thêm bước chuẩn hóa tiêu chuẩn, giúp phạm vi giá trị của các cột dữ liệu gần nhau hơn. Bạn sẽ thấy điểm Silhouette giảm xuống, nhưng 'chỗ gấp khúc' trong biểu đồ khuỷu tay trở nên thoải hơn. Điều này là do khi không chuẩn hóa dữ liệu, các dữ liệu có phương sai thấp hơn sẽ có trọng số lớn hơn. Hãy đọc thêm về vấn đề này [tại đây](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Bài kiểm tra sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Ôn tập và tự học

Hãy xem Trình mô phỏng K-Means [chẳng hạn như công cụ này](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Bạn có thể dùng công cụ này để trực quan hóa các điểm dữ liệu mẫu và xác định tâm cụm của chúng. Bạn có thể chỉnh sửa tính ngẫu nhiên của dữ liệu, số lượng cụm và số lượng tâm cụm. Công cụ này có giúp bạn hình dung cách nhóm dữ liệu không?

Ngoài ra, hãy xem [tài liệu hướng dẫn về K-Means này](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) của Stanford.

## Bài tập

[Thử các phương pháp phân cụm khác nhau](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->