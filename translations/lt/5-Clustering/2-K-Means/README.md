# K-Means klasterizavimas

## [Viktorina prieš pamoką](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Šioje pamokoje išmoksite kurti klasterius naudodami Scikit-learn ir anksčiau importuotą Nigerijos muzikos duomenų rinkinį. Aptarsime K-Means klasterizavimo pagrindus. Turėkite omenyje, kad, kaip sužinojote ankstesnėje pamokoje, su klasteriais galima dirbti įvairiais būdais, o naudojamas metodas priklauso nuo jūsų duomenų. Išbandysime K-Means, nes tai dažniausiai naudojamas klasterizavimo metodas. Pradėkime!

Sąvokos, kurias išmoksite:

- Silueto koeficientas
- Alkūnės metodas
- Inercija
- Dispersija

## Įvadas

[K-Means klasterizavimas](https://wikipedia.org/wiki/K-means_clustering) yra iš signalų apdorojimo srities kilęs metodas. Jis naudojamas duomenų grupėms suskirstyti į „k“ klasterių, remiantis stebėjimų seka. Kiekvienas stebėjimas padeda priskirti duomenų tašką artimiausiam „vidurkiui“ arba klasterio centrui.

Klasterius galima pavaizduoti kaip [Voronojaus diagramas](https://wikipedia.org/wiki/Voronoi_diagram), kuriose yra taškas (arba „sėkla“) ir ją atitinkanti sritis. 

![Voronojaus diagrama](../../../../translated_images/lt/voronoi.1dc1613fb0439b95.webp)

> infografikos autorius [Jen Looper](https://twitter.com/jenlooper)

K-Means klasterizavimo procesas [vyksta trimis etapais](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmas iš duomenų rinkinio atrenka k centrų taškų. Tada kartoja šiuos veiksmus:
    1. Kiekvieną imties elementą jis priskiria artimiausiam centroidui.
    2. Jis sukuria naujus centroidus apskaičiuodamas visų ankstesniems centroidams priskirtų imties elementų vidurkį.
    3. Tada apskaičiuoja skirtumą tarp naujų ir senų centroidų ir kartoja veiksmus, kol centroidų padėtys stabilizuojasi.

Vienas K-Means trūkumas yra tas, kad reikia nustatyti „k“, t. y. centroidų skaičių. Laimei, „alkūnės metodas“ padeda įvertinti tinkamą pradinę „k“ reikšmę. Jį netrukus išbandysite.

## Būtinos žinios

Šioje pamokoje dirbsite su failu [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) , kuriame yra duomenų importavimo ir pirminio valymo kodas, parengtas ankstesnėje pamokoje.

## Praktinė užduotis – pasiruošimas

Pradėkite dar kartą peržiūrėdami dainų duomenis.

1. Sukurkite dėžutės diagramą, iškviesdami `boxplot()` kiekvienam stulpeliui:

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

    Šie duomenys šiek tiek triukšmingi: peržiūrėję kiekvieną stulpelį dėžutės diagramoje, pastebėsite išskirčių.

    ![outliers](../../../../translated_images/lt/boxplots.8228c29dabd0f292.webp)

Galėtumėte pereiti per duomenų rinkinį ir pašalinti šias išskirtis, bet tuomet duomenų liktų gana mažai.

1. Kol kas pasirinkite, kuriuos stulpelius naudosite klasterizavimo užduotyje. Rinkitės stulpelius, kurių reikšmių intervalai panašūs, ir užkoduokite `artist_top_genre` stulpelį kaip skaitinius duomenis:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Dabar reikia pasirinkti, į kiek klasterių skirstyti duomenis. Žinote, kad duomenų rinkinyje išskyrėme 3 dainų žanrus, tad išbandykime 3:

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

Išspausdinamas masyvas su numatytų klasterių reikšmėmis (0, 1 arba 2) kiekvienai duomenų lentelės eilutei.

1. Naudokite šį masyvą „silueto koeficientui“ apskaičiuoti:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silueto koeficientas

Siekite, kad silueto koeficientas būtų kuo arčiau 1. Jo reikšmė svyruoja nuo -1 iki 1. Jei ji lygi 1, klasteris yra tankus ir aiškiai atskirtas nuo kitų klasterių. Reikšmė, artima 0, reiškia persidengiančius klasterius, kurių imties elementai yra labai arti gretimų klasterių sprendimo ribos. [(Šaltinis)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Mūsų rezultatas yra **.53**, taigi, beveik per vidurį. Tai rodo, kad mūsų duomenys nėra itin tinkami šiam klasterizavimo metodui, tačiau tęskime.

### Praktinė užduotis – sukurti modelį

1. Importuokite `KMeans` ir pradėkite klasterizavimo procesą.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Keletą šios dalies aspektų verta paaiškinti.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Alkūnės metodas

Anksčiau padarėte išvadą, kad, kadangi pasirinkote 3 dainų žanrus, reikėtų rinktis 3 klasterius. Bet ar tikrai?

1. Pasinaudokite „alkūnės metodu“ ir įsitikinkite.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Naudokite `wcss` kintamąjį, kurį sukūrėte ankstesniame žingsnyje, kad nubraižytumėte diagramą ir pamatytumėte, kur yra alkūnės „lūžis“, nurodantis optimalų klasterių skaičių. Galbūt jis **yra** 3!

    ![elbow method](../../../../translated_images/lt/elbow.72676169eed744ff.webp)

## Praktinė užduotis – pavaizduoti klasterius

1. Pakartokite procesą, šį kartą nustatydami tris klasterius, ir pavaizduokite juos sklaidos diagramoje:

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

1. Patikrinkite modelio tikslumą:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Šio modelio tikslumas nėra labai geras, o klasterių forma leidžia suprasti kodėl. 

    ![clusters](../../../../translated_images/lt/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/lt/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Dispersija

Dispersija apibrėžiama kaip „vidutinis kvadratinių nuokrypių nuo vidurkio dydis“ [(Šaltinis)](https://www.mathsisfun.com/data/standard-deviation.html). Šio klasterizavimo uždavinio kontekste tai reiškia, kad mūsų duomenų rinkinio skaitinės reikšmės pernelyg nutolusios nuo vidurkio. 

✅ Puikus metas pagalvoti, kaip galėtumėte išspręsti šią problemą. Dar šiek tiek pakoreguoti duomenis? Naudoti kitus stulpelius? Išbandyti kitą algoritmą? Užuomina: pabandykite [normalizuoti duomenis keičiant jų mastelį](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) ir išbandyti kitus stulpelius.

> Išbandykite šį „[dispersijos skaičiuotuvą](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)“, kad geriau suprastumėte šią sąvoką.

---

## 🚀Iššūkis

Skirkite laiko šiai užrašinei ir koreguokite parametrus. Ar galite pagerinti modelio tikslumą dar ((pavyzdžiui, pašalindami išskirtis))? Galite naudoti svorius, kad tam tikriems duomenų imties elementams suteiktumėte didesnę reikšmę. Ką dar galite padaryti, kad klasteriai būtų geresni?

Užuomina: pabandykite pakeisti duomenų mastelį. Užrašinėje yra užkomentuotas kodas, kuris pritaiko standartinį mastelio keitimą, kad stulpelių reikšmių intervalai būtų panašesni. Pastebėsite, kad silueto koeficientui sumažėjus, alkūnės diagramos „lūžis“ tampa lygesnis. Taip nutinka todėl, kad nekeičiant duomenų mastelio, mažesnės dispersijos duomenys įgauna didesnį svorį. Daugiau apie šią problemą skaitykite [čia](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Viktorina po pamokos](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Apžvalga ir savarankiškas mokymasis

Peržiūrėkite K-Means simuliatorių [pavyzdžiui, šį](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Šiuo įrankiu galite vizualizuoti duomenų taškų pavyzdžius ir nustatyti jų centroidus. Galite keisti duomenų atsitiktinumą, klasterių skaičių ir centroidų skaičių. Ar tai padeda suprasti, kaip galima grupuoti duomenis?

Taip pat peržiūrėkite [šią K-Means atmintinę](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) iš Stanfordo universiteto.

## Užduotis

[Išbandykite skirtingus klasterizavimo metodus](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->