# K-Means-klusterointi

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Tässä oppitunnissa opit luomaan klustereita Scikit-learnin ja aiemmin tuomasi Nigerian musiikkiaineiston avulla. Tutustumme K-Means-klusteroinnin perusteisiin. Muista, että kuten opit edellisessä oppitunnissa, klustereita voi käsitellä monin eri tavoin, ja käyttämäsi menetelmä riippuu datastasi. Kokeilemme K-Means-menetelmää, koska se on yleisin klusterointitekniikka. Aloitetaan!

Opit seuraavat käsitteet:

- Silhuettipisteytys
- Kyynärpäämenetelmä
- Inertia
- Varianssi

## Johdanto

[K-Means-klusterointi](https://wikipedia.org/wiki/K-means_clustering) on signaalinkäsittelyn alalta peräisin oleva menetelmä. Sitä käytetään jakamaan dataa ryhmiin ja osioihin 'k' klusteriin havaintojen avulla. Kukin havainto auttaa ryhmittelemään datapisteen lähimpänä olevan 'keskiarvon' eli klusterin keskipisteen mukaan.

Klusterit voidaan visualisoida [Voronoi-diagrammeina](https://wikipedia.org/wiki/Voronoi_diagram), joihin sisältyy piste (eli ”siemen”) ja sitä vastaava alue. 

![Voronoi-diagrammi](../../../../translated_images/fi/voronoi.1dc1613fb0439b95.webp)

> infografiikka: [Jen Looper](https://twitter.com/jenlooper)

K-Means-klusterointiprosessi [etenee kolmessa vaiheessa](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmi valitsee aineistosta otantaan perustuen k keskipistettä. Tämän jälkeen se toistaa seuraavat vaiheet:
    1. Se määrittää kunkin näytteen lähimmälle sentroidille.
    2. Se luo uudet centroidit laskemalla kullekin edellisille centroideille määritetyistä näytteistä keskiarvon.
    3. Sen jälkeen se laskee uusien ja vanhojen centroidien välisen eron ja toistaa vaiheet, kunnes centroidit vakiintuvat.

Yksi K-Means-menetelmän haittapuoli on, että sinun on määritettävä 'k' eli centroidien määrä. Onneksi ”kyynärpäämenetelmä” auttaa arvioimaan hyvän alkuarvon k:lle. Kokeilet sitä hetken kuluttua.

## Edellytys

Työskentelet tämän oppitunnin [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) tiedostossa, joka sisältää edellisellä oppitunnilla tekemäsi datan tuonnin ja alustavan puhdistuksen.

## Harjoitus – valmistelu

Aloita tarkastelemalla kappaledataa uudelleen.

1. Luo laatikkokaavio kutsumalla `boxplot()` kullekin sarakkeelle:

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

    Tässä datassa on jonkin verran kohinaa: kun tarkastelet kutakin saraketta laatikkokaaviona, näet poikkeavia havaintoja.

    ![outliers](../../../../translated_images/fi/boxplots.8228c29dabd0f292.webp)

Voisit käydä aineiston läpi ja poistaa nämä poikkeavat havainnot, mutta silloin dataa jäisi melko vähän.

1. Valitse tässä vaiheessa, mitä sarakkeita käytät klusterointiharjoituksessa. Valitse sarakkeita, joiden vaihteluvälit ovat samankaltaiset, ja koodaa `artist_top_genre` sarake numeeriseksi dataksi:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Nyt sinun on valittava, kuinka monta klusteria haluat. Tiedät, että aineistosta rajattiin esiin kolme kappaleiden lajityyppiä, joten kokeillaan kolmea:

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

Näet tulostetun taulukon, jossa on ennustetut klusterit (0, 1 tai 2) jokaiselle dataframe-riville.

1. Laske tämän taulukon avulla silhuettipisteytys:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhuettipisteytys

Pyri saamaan silhuettipisteytys lähelle arvoa 1. Pisteytys vaihtelee välillä −1–1. Jos arvo on 1, klusteri on tiivis ja erottuu selvästi muista klustereista. Nollan lähellä oleva arvo tarkoittaa päällekkäisiä klustereita, joiden näytteet ovat hyvin lähellä viereisten klustereiden päätösrajaa. [(Lähde)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Pisteytyksemme on **.53**, eli aivan keskivaiheilla. Tämä kertoo, ettei datamme sovellu erityisen hyvin tällaiseen klusterointiin, mutta jatketaan silti.

### Harjoitus – mallin rakentaminen

1. Tuo `KMeans` ja aloita klusterointiprosessi.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Tässä on muutama selittämisen arvoinen kohta.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Kyynärpäämenetelmä

Päätelit aiemmin, että koska kohteena on kolme kappaleiden lajityyppiä, sinun pitäisi valita kolme klusteria. Mutta pitääkö tämä paikkansa?

1. Varmista asia kyynärpäämenetelmällä.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Luo `wcss` edellisessä vaiheessa rakentamasi muuttujan avulla kaavio, joka näyttää, missä kyynärpään ”taitekohta” on. Se ilmaisee klustereiden optimaalisen määrän. Ehkä se **on** 3!

    ![elbow method](../../../../translated_images/fi/elbow.72676169eed744ff.webp)

## Harjoitus – klustereiden näyttäminen

1. Kokeile prosessia uudelleen tällä kertaa asettamalla klustereiden määräksi kolme, ja näytä klusterit hajontakaaviona:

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

1. Tarkista mallin tarkkuus:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Tämän mallin tarkkuus ei ole kovin hyvä, ja klustereiden muoto antaa vihjeen siitä, miksi näin on. 

    ![clusters](../../../../translated_images/fi/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/fi/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varianssi

Varianssi määritellään ”keskiarvosta laskettujen neliöityjen erojen keskiarvona” [(Lähde)](https://www.mathsisfun.com/data/standard-deviation.html). Tässä klusterointiongelmassa sillä tarkoitetaan sitä, että aineistomme arvot poikkeavat keskiarvosta hieman liikaa. 

✅ Nyt on hyvä hetki pohtia kaikkia keinoja, joilla voisit korjata ongelman. Muokkaa dataa vielä hieman? Käytä eri sarakkeita? Kokeile toista algoritmia? Vihje: kokeile [datan skaalaamista](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) normalisoidaksesi sen ja testaa muita sarakkeita.

> Kokeile tätä ”[varianssilaskuria](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)” ymmärtääksesi käsitettä hieman paremmin.

---

## 🚀Haaste

Käytä hetki tämän muistikirjan parissa ja säädä parametreja. Voitko parantaa mallin tarkkuutta puhdistamalla dataa vielä lisää (poistamalla esimerkiksi poikkeavia havaintoja)? Voit painottaa tiettyjä datanäytteitä. Mitä muuta voit tehdä klustereiden parantamiseksi?

Vihje: kokeile datan skaalaamista. Muistikirjassa on kommentoitua koodia, joka lisää standardoinnin, jotta datasarakkeiden vaihteluvälit olisivat keskenään samankaltaisempia. Huomaat, että silhuettipisteytys pienenee, mutta kyynärpääkaavion ”mutka” tasoittuu. Tämä johtuu siitä, että skaalaamattomassa datassa pienemmän varianssin data saa suuremman painoarvon. Lue tästä ongelmasta lisää [täältä](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Jälkikysely](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Kertaus ja itsenäinen opiskelu

Tutustu K-Means-simulaattoriin [kuten tähän](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Tällä työkalulla voit visualisoida esimerkkidatapisteitä ja määrittää niiden centroidit. Voit muokata datan satunnaisuutta, klustereiden määrää ja centroidien määrää. Auttaako tämä sinua hahmottamaan, miten dataa voidaan ryhmitellä?

Tutustu myös [tähän K-Means-esitteeseen](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Stanfordin yliopistolta.

## Tehtävä

[Kokeile erilaisia klusterointimenetelmiä](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->