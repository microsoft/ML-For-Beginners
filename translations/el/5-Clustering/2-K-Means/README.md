# Ομαδοποίηση K-Means

## [Κουίζ πριν από το μάθημα](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Σε αυτό το μάθημα θα μάθετε πώς να δημιουργείτε συστάδες χρησιμοποιώντας το Scikit-learn και το σύνολο δεδομένων μουσικής της Νιγηρίας που εισαγάγατε νωρίτερα. Θα καλύψουμε τις βασικές αρχές της ομαδοποίησης με K-Means. Έχετε υπόψη ότι, όπως μάθατε στο προηγούμενο μάθημα, υπάρχουν πολλοί τρόποι να εργαστείτε με συστάδες και η μέθοδος που χρησιμοποιείτε εξαρτάται από τα δεδομένα σας. Θα δοκιμάσουμε το K-Means, καθώς είναι η πιο συνηθισμένη τεχνική ομαδοποίησης. Ας ξεκινήσουμε!

Όροι που θα μάθετε:

- Βαθμολογία σιλουέτας
- Μέθοδος του αγκώνα
- Αδράνεια
- Διακύμανση

## Εισαγωγή

[Ομαδοποίηση K-Means](https://wikipedia.org/wiki/K-means_clustering) είναι μια μέθοδος που προέρχεται από τον τομέα της επεξεργασίας σημάτων. Χρησιμοποιείται για τη διαίρεση και τον διαμερισμό ομάδων δεδομένων σε «k» συστάδες, μέσω μιας σειράς παρατηρήσεων. Κάθε παρατήρηση συμβάλλει στην ομαδοποίηση ενός συγκεκριμένου σημείου δεδομένων με βάση τον πλησιέστερο «μέσο όρο» του ή το κεντρικό σημείο μιας συστάδας.

Οι συστάδες μπορούν να απεικονιστούν ως [διαγράμματα Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), τα οποία περιλαμβάνουν ένα σημείο (ή «σπόρο») και την αντίστοιχη περιοχή του. 

![διάγραμμα Voronoi](../../../../translated_images/el/voronoi.1dc1613fb0439b95.webp)

> γραφικό από [την Jen Looper](https://twitter.com/jenlooper)

Η διαδικασία ομαδοποίησης K-Means [εκτελείται σε τρία βήματα](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Ο αλγόριθμος επιλέγει k κεντρικά σημεία με δειγματοληψία από το σύνολο δεδομένων. Στη συνέχεια, επαναλαμβάνει τα εξής:
    1. Αντιστοιχίζει κάθε δείγμα στο πλησιέστερο κεντροειδές.
    2. Δημιουργεί νέα κεντροειδή υπολογίζοντας τη μέση τιμή όλων των δειγμάτων που αντιστοιχίστηκαν στα προηγούμενα κεντροειδή.
    3. Έπειτα, υπολογίζει τη διαφορά μεταξύ των νέων και των παλιών κεντροειδών και επαναλαμβάνει τη διαδικασία μέχρι να σταθεροποιηθούν τα κεντροειδή.

Ένα μειονέκτημα της χρήσης του K-Means είναι ότι πρέπει να καθορίσετε το «k», δηλαδή τον αριθμό των κεντροειδών. Ευτυχώς, η «μέθοδος του αγκώνα» βοηθά στην εκτίμηση μιας καλής αρχικής τιμής για το «k». Θα τη δοκιμάσετε σε λίγο.

## Προαπαιτούμενα

Σε αυτό το μάθημα θα εργαστείτε με το αρχείο [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) που περιλαμβάνει την εισαγωγή δεδομένων και τον αρχικό καθαρισμό που κάνατε στο προηγούμενο μάθημα.

## Άσκηση - προετοιμασία

Ξεκινήστε εξετάζοντας ξανά τα δεδομένα των τραγουδιών.

1. Δημιουργήστε ένα διάγραμμα κουτιού, καλώντας `boxplot()` για κάθε στήλη:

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

    Αυτά τα δεδομένα έχουν λίγο θόρυβο: παρατηρώντας κάθε στήλη σε διάγραμμα κουτιού, μπορείτε να δείτε ακραίες τιμές.

    ![outliers](../../../../translated_images/el/boxplots.8228c29dabd0f292.webp)

Θα μπορούσατε να εξετάσετε το σύνολο δεδομένων και να αφαιρέσετε αυτές τις ακραίες τιμές, αλλά έτσι τα δεδομένα θα περιορίζονταν αρκετά.

1. Προς το παρόν, επιλέξτε ποιες στήλες θα χρησιμοποιήσετε στην άσκηση ομαδοποίησης. Επιλέξτε στήλες με παρόμοια εύρη τιμών και κωδικοποιήστε τη `artist_top_genre` στήλη ως αριθμητικά δεδομένα:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Τώρα πρέπει να επιλέξετε πόσες συστάδες θέλετε. Γνωρίζετε ότι υπάρχουν 3 είδη τραγουδιών που διαχωρίσαμε από το σύνολο δεδομένων, οπότε ας δοκιμάσουμε 3:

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

Θα δείτε να εμφανίζεται ένας πίνακας με τις προβλεπόμενες συστάδες (0, 1 ή 2) για κάθε γραμμή του dataframe.

1. Χρησιμοποιήστε αυτόν τον πίνακα για να υπολογίσετε μια «βαθμολογία σιλουέτας»:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Βαθμολογία σιλουέτας

Αναζητήστε μια βαθμολογία σιλουέτας πιο κοντά στο 1. Αυτή η βαθμολογία κυμαίνεται από -1 έως 1 και, αν είναι 1, η συστάδα είναι πυκνή και καλά διαχωρισμένη από τις άλλες συστάδες. Μια τιμή κοντά στο 0 αντιστοιχεί σε επικαλυπτόμενες συστάδες, με δείγματα πολύ κοντά στο όριο απόφασης των γειτονικών συστάδων. [(Πηγή)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Η βαθμολογία μας είναι **.53**, άρα βρίσκεται ακριβώς στη μέση. Αυτό δείχνει ότι τα δεδομένα μας δεν είναι ιδιαίτερα κατάλληλα για αυτό το είδος ομαδοποίησης, αλλά ας συνεχίσουμε.

### Άσκηση - δημιουργία μοντέλου

1. Εισαγάγετε το `KMeans` και ξεκινήστε τη διαδικασία ομαδοποίησης.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Υπάρχουν μερικά σημεία εδώ που αξίζει να εξηγηθούν.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Μέθοδος του αγκώνα

Προηγουμένως, συμπεράνατε ότι, αφού επιλέξατε 3 είδη τραγουδιών, θα έπρεπε να επιλέξετε 3 συστάδες. Ισχύει όμως αυτό;

1. Χρησιμοποιήστε τη «μέθοδο του αγκώνα» για να βεβαιωθείτε.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Χρησιμοποιήστε τη `wcss` μεταβλητή που δημιουργήσατε στο προηγούμενο βήμα για να φτιάξετε ένα γράφημα που δείχνει πού βρίσκεται η «κάμψη» του αγκώνα, η οποία υποδεικνύει τον βέλτιστο αριθμό συστάδων. Ίσως **να είναι** 3!

    ![elbow method](../../../../translated_images/el/elbow.72676169eed744ff.webp)

## Άσκηση - εμφάνιση των συστάδων

1. Δοκιμάστε ξανά τη διαδικασία, αυτή τη φορά ορίζοντας τρεις συστάδες, και εμφανίστε τις ως διάγραμμα διασποράς:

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

1. Ελέγξτε την ακρίβεια του μοντέλου:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Η ακρίβεια αυτού του μοντέλου δεν είναι πολύ καλή και το σχήμα των συστάδων σάς δίνει μια ένδειξη για το γιατί. 

    ![clusters](../../../../translated_images/el/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/el/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Διακύμανση

Η διακύμανση ορίζεται ως «ο μέσος όρος των τετραγωνικών διαφορών από τον μέσο όρο» [(Πηγή)](https://www.mathsisfun.com/data/standard-deviation.html). Στο πλαίσιο αυτού του προβλήματος ομαδοποίησης, αναφέρεται στο γεγονός ότι οι αριθμητικές τιμές του συνόλου δεδομένων μας αποκλίνουν υπερβολικά από τον μέσο όρο. 

✅ Είναι μια εξαιρετική ευκαιρία να σκεφτείτε όλους τους τρόπους με τους οποίους θα μπορούσατε να διορθώσετε αυτό το πρόβλημα. Να τροποποιήσετε λίγο περισσότερο τα δεδομένα; Να χρησιμοποιήσετε διαφορετικές στήλες; Να δοκιμάσετε διαφορετικό αλγόριθμο; Υπόδειξη: δοκιμάστε να [κλιμακώσετε τα δεδομένα σας](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) για να τα κανονικοποιήσετε και να δοκιμάσετε άλλες στήλες.

> Δοκιμάστε αυτόν τον «[υπολογιστή διακύμανσης](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)» για να κατανοήσετε λίγο καλύτερα την έννοια.

---

## 🚀Πρόκληση

Αφιερώστε λίγο χρόνο σε αυτό το notebook, τροποποιώντας τις παραμέτρους. Μπορείτε να βελτιώσετε την ακρίβεια του μοντέλου καθαρίζοντας περισσότερο τα δεδομένα (για παράδειγμα, αφαιρώντας τις ακραίες τιμές); Μπορείτε να χρησιμοποιήσετε βάρη για να δώσετε μεγαλύτερη βαρύτητα σε συγκεκριμένα δείγματα δεδομένων. Τι άλλο μπορείτε να κάνετε για να δημιουργήσετε καλύτερες συστάδες;

Υπόδειξη: δοκιμάστε να κλιμακώσετε τα δεδομένα σας. Στο notebook υπάρχει σχολιασμένος κώδικας που προσθέτει τυπική κλιμάκωση, ώστε τα εύρη τιμών των στηλών δεδομένων να είναι πιο παρόμοια μεταξύ τους. Θα διαπιστώσετε ότι, ενώ η βαθμολογία σιλουέτας μειώνεται, η «γωνία» στο γράφημα του αγκώνα γίνεται πιο ομαλή. Αυτό συμβαίνει επειδή, όταν αφήνετε τα δεδομένα χωρίς κλιμάκωση, τα δεδομένα με μικρότερη διακύμανση αποκτούν μεγαλύτερη βαρύτητα. Διαβάστε περισσότερα σχετικά με αυτό το πρόβλημα [εδώ](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Κουίζ μετά το μάθημα](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Επανάληψη και αυτομελέτη

Ρίξτε μια ματιά σε έναν προσομοιωτή K-Means [όπως αυτόν](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Μπορείτε να χρησιμοποιήσετε αυτό το εργαλείο για να οπτικοποιήσετε δείγματα σημείων δεδομένων και να προσδιορίσετε τα κεντροειδή τους. Μπορείτε να τροποποιήσετε την τυχαιότητα των δεδομένων, τον αριθμό των συστάδων και τον αριθμό των κεντροειδών. Σας βοηθά αυτό να κατανοήσετε πώς μπορούν να ομαδοποιηθούν τα δεδομένα;

Επίσης, ρίξτε μια ματιά σε [αυτό το φυλλάδιο για το K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) από το Stanford.

## Εργασία

[Δοκιμάστε διαφορετικές μεθόδους ομαδοποίησης](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Αποποίηση ευθυνών**:
Αυτό το έγγραφο έχει μεταφραστεί χρησιμοποιώντας την υπηρεσία μετάφρασης με τεχνητή νοημοσύνη [Co-op Translator](https://github.com/Azure/co-op-translator). Ενώ επιδιώκουμε την ακρίβεια, παρακαλούμε να έχετε υπόψη ότι οι αυτοματοποιημένες μεταφράσεις ενδέχεται να περιέχουν λάθη ή ανακρίβειες. Το πρωτότυπο έγγραφο στη μητρική του γλώσσα πρέπει να θεωρείται η αυθεντική πηγή. Για κρίσιμες πληροφορίες, συνιστάται επαγγελματική ανθρώπινη μετάφραση. Δεν φέρουμε ευθύνη για τυχόν παρεξηγήσεις ή λανθασμένες ερμηνείες που προκύπτουν από τη χρήση αυτής της μετάφρασης.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->