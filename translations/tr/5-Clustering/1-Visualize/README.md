# Kümelemeye giriş

Kümeleme, bir tür [Denetimsiz Öğrenme](https://wikipedia.org/wiki/Unsupervised_learning) yöntemidir; veri kümesinin etiketlenmemiş olduğunu veya girdilerinin önceden tanımlanmış çıktılarla eşleştirilmediğini varsayar. Etiketlenmemiş verileri incelemek ve verilerde fark ettiği örüntülere göre gruplandırmak için çeşitli algoritmalar kullanır. 

[![PSquare'ın No One Like You şarkısı](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Video için yukarıdaki görsele tıklayın. Kümelemeyle makine öğrenimi çalışırken Nijerya dans müziği parçalarının keyfini çıkarın: bu, PSquare'ın 2014 tarihli ve yüksek puan almış bir şarkısı.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Giriş

[Kümeleme](https://doi.org/10.1007/978-0-387-30164-8_124) veri keşfi için çok kullanışlıdır. Nijeryalı dinleyicilerin müzik tüketim biçimlerindeki eğilimleri ve örüntüleri keşfetmeye yardımcı olup olamayacağını görelim.

✅ Kümelemenin kullanım alanlarını düşünmek için bir dakikanızı ayırın. Gerçek hayatta, bir yığın çamaşırınız olduğunda ve aile üyelerinizin kıyafetlerini ayırmanız gerektiğinde kümeleme yapmış olursunuz 🧦👕👖🩲. Veri biliminde ise bir kullanıcının tercihlerini analiz etmeye veya etiketlenmemiş herhangi bir veri kümesinin özelliklerini belirlemeye çalışırken kümeleme yapılır. Kümeleme, bir bakıma kaosun anlamlandırılmasına yardımcı olur; tıpkı bir çorap çekmecesi gibi.

[![Makine Öğrenimine Giriş](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Video için yukarıdaki görsele tıklayın: MIT'den John Guttag kümelemeyi tanıtıyor

Profesyonel bir ortamda kümeleme; örneğin pazar bölümlendirmesi yapmak, hangi yaş gruplarının hangi ürünleri satın aldığını belirlemek için kullanılabilir. Bir başka kullanım alanı, kredi kartı işlemlerinden oluşan bir veri kümesinde dolandırıcılığı tespit etmek gibi anormallik saptamadır. Ayrıca tıbbi taramalardan oluşan bir grupta tümörleri belirlemek için de kümeleme kullanabilirsiniz. 

✅ Bankacılık, e-ticaret veya iş ortamlarında kümeylemenin karşınıza nasıl çıkmış olabileceğini düşünmek için bir dakikanızı ayırın.

> 🎓 İlginçtir ki küme analizi, 1930'larda Antropoloji ve Psikoloji alanlarında ortaya çıkmıştır. Nasıl kullanılmış olabileceğini hayal edebiliyor musunuz?

Alternatif olarak, arama sonuçlarını örneğin alışveriş bağlantılarına, görsellere veya yorumlara göre gruplandırmak için de kullanabilirsiniz. Kümeleme, küçültmek ve üzerinde daha ayrıntılı analiz yapmak istediğiniz büyük bir veri kümeniz olduğunda kullanışlıdır; bu nedenle başka modeller oluşturulmadan önce veriler hakkında bilgi edinmek için kullanılabilir.

✅ Verileriniz kümeler hâlinde düzenlendikten sonra onlara bir küme kimliği atarsınız. Bu teknik, bir veri kümesinin gizliliğini korurken yararlı olabilir; bir veri noktasına, kimliğini açığa çıkaran daha belirgin bilgiler yerine küme kimliğiyle başvurabilirsiniz. Bir kümeyi tanımlamak için kümenin diğer öğeleri yerine küme kimliğine başvurmayı gerektirecek başka nedenler aklınıza geliyor mu?

Kümeleme tekniklerine ilişkin anlayışınızı şu modülde derinleştirin: [Öğrenme modülü](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Kümelemeye başlarken

[Scikit-learn çok çeşitli](https://scikit-learn.org/stable/modules/clustering.html) kümeleme yöntemleri sunar. Seçeceğiniz yöntem kullanım durumunuza bağlıdır. Belgelere göre her yöntemin çeşitli avantajları vardır. Scikit-learn tarafından desteklenen yöntemleri ve uygun kullanım durumlarını gösteren basitleştirilmiş bir tablo aşağıdadır:

| Yöntem adı                  | Kullanım durumu                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | genel amaçlı, tümevarımsal                                             |
| Yakınlık yayılımı         | çok sayıda, eşit olmayan küme, tümevarımsal                                       |
| Ortalama kaydırma                   | çok sayıda, eşit olmayan küme, tümevarımsal                                       |
| Spektral kümeleme          | az sayıda, eşit büyüklükte küme, aktarımsal                                       |
| Ward hiyerarşik kümeleme | çok sayıda, kısıtlı küme, aktarımsal                               |
| Yığılmalı kümeleme     | çok sayıda, kısıtlı, Öklidyen olmayan uzaklıklar, aktarımsal               |
| DBSCAN                       | düzlemsel olmayan geometri, eşit olmayan kümeler, aktarımsal                       |
| OPTICS                       | düzlemsel olmayan geometri, değişken yoğunluklu eşit olmayan kümeler, aktarımsal |
| Gauss karışımları            | düzlemsel geometri, tümevarımsal                                               |
| BIRCH                        | aykırı değerler içeren büyük veri kümesi, tümevarımsal                                 |

> 🎓 Kümeleri nasıl oluşturduğumuz, veri noktalarını gruplar hâlinde nasıl bir araya getirdiğimizle yakından ilgilidir. Bazı terimleri açıklayalım:
>
> 🎓 ['Aktarımsal' ve 'tümevarımsal'](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Aktarımsal çıkarım, belirli test örnekleriyle eşleşen gözlemlenmiş eğitim örneklerinden elde edilir. Tümevarımsal çıkarım ise önce genel kurallarla eşleşen eğitim örneklerinden elde edilir ve bu kurallar ancak daha sonra test örneklerine uygulanır. 
> 
> Bir örnek: Yalnızca kısmen etiketlenmiş bir veri kümeniz olduğunu düşünün. Bazı öğeler 'plak', bazıları 'CD', bazılarıysa boştur. Göreviniz boş olanları etiketlemektir. Tümevarımsal bir yaklaşım seçerseniz, 'plakları' ve 'CD'leri' bulmak için bir model eğitir ve bu etiketleri etiketlenmemiş verilerinize uygularsınız. Bu yaklaşım, aslında 'kaset' olan öğeleri sınıflandırmakta zorlanır. Öte yandan aktarımsal yaklaşım, benzer öğeleri bir arada gruplandırmaya çalışıp ardından gruba bir etiket atadığı için bu bilinmeyen verileri daha etkili biçimde ele alır. Bu durumda kümeler, 'yuvarlak müzik nesneleri' ve 'kare müzik nesneleri' biçiminde oluşabilir. 
> 
> 🎓 ['Düzlemsel olmayan' ve 'düzlemsel' geometri](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Matematik terminolojisinden gelen düzlemsel olmayan ve düzlemsel geometri, noktalar arasındaki uzaklıkların şu yöntemlerle ölçülmesini ifade eder: 'düzlemsel' ([Öklidyen](https://wikipedia.org/wiki/Euclidean_geometry)) veya 'düzlemsel olmayan' (Öklidyen olmayan) geometrik yöntemler. 
>
>Bu bağlamda 'düzlemsel', Öklid geometrisini ifade eder (bunun bazı bölümleri 'düzlem geometrisi' olarak öğretilir); düzlemsel olmayan ise Öklidyen olmayan geometriyi ifade eder. Geometrinin makine öğrenimiyle ne ilgisi var? Matematiğe dayanan iki alan olarak kümelerdeki noktalar arasındaki uzaklıkları ölçmek için ortak bir yöntemin olması gerekir. Verilerin niteliğine bağlı olarak bu ölçüm 'düzlemsel' veya 'düzlemsel olmayan' biçimde yapılabilir. [Öklidyen uzaklıklar](https://wikipedia.org/wiki/Euclidean_distance) iki nokta arasındaki doğru parçasının uzunluğu olarak ölçülür. [Öklidyen olmayan uzaklıklar](https://wikipedia.org/wiki/Non-Euclidean_geometry) bir eğri boyunca ölçülür. Görselleştirildiğinde verileriniz bir düzlemde yer almıyor gibi görünüyorsa, bunları işlemek için özel bir algoritma kullanmanız gerekebilir.
>
![Düzlemsel ve Düzlemsel Olmayan Geometri İnfografiği](../../../../translated_images/tr/flat-nonflat.d1c8c6e2a96110c1.webp)
> İnfografik: [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 ['Uzaklıklar'](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Kümeler, uzaklık matrisleriyle, örneğin noktalar arasındaki uzaklıklarla tanımlanır. Bu uzaklık birkaç şekilde ölçülebilir. Öklidyen kümeler, nokta değerlerinin ortalamasıyla tanımlanır ve bir 'merkez' ya da merkez noktası içerir. Dolayısıyla uzaklıklar bu merkeze olan uzaklık olarak ölçülür. Öklidyen olmayan uzaklıklarda ise diğer noktalara en yakın nokta olan 'küme merkezleri' kullanılır. Küme merkezleri de çeşitli şekillerde tanımlanabilir.
> 
> 🎓 ['Kısıtlı'](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Kısıtlı Kümeleme](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) bu denetimsiz yönteme 'yarı denetimli' öğrenmeyi dâhil eder. Noktalar arasındaki ilişkiler 'bağlanamaz' veya 'bağlanmalı' olarak işaretlenir; böylece veri kümesine bazı kurallar dayatılır.
>
>Bir örnek: Etiketsiz veya kısmen etiketlenmiş bir veri grubunda bir algoritma serbestçe çalıştırılırsa oluşturduğu kümeler kalitesiz olabilir. Yukarıdaki örnekte kümeler 'yuvarlak müzik nesneleri', 'kare müzik nesneleri', 'üçgen nesneler' ve 'kurabiyeler' olarak gruplandırılabilir. Bazı kısıtlar ya da uyulması gereken kurallar verilirse ("öğe plastikten yapılmış olmalı", "öğe müzik üretebilmeli") bu, algoritmanın daha iyi seçimler yapmasını 'kısıtlamaya' yardımcı olabilir.
> 
> 🎓 'Yoğunluk'
> 
> 'Gürültülü' veriler 'yoğun' kabul edilir. Kümelerindeki noktalar arasındaki uzaklıklar incelendiğinde az ya da çok yoğun, yani 'kalabalık' olabilir; bu nedenle bu verilerin uygun kümeleme yöntemiyle analiz edilmesi gerekir. [Bu makale](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) eşit olmayan küme yoğunluğuna sahip gürültülü bir veri kümesini incelemek için K-Means kümelemesi ile HDBSCAN algoritmalarını kullanma arasındaki farkı gösteriyor.

## Kümeleme algoritmaları

100'den fazla kümeleme algoritması vardır ve bunların kullanımı eldeki verilerin niteliğine bağlıdır. Başlıca algoritmalardan bazılarını ele alalım:

- **Hiyerarşik kümeleme**. Bir nesne, daha uzaktaki bir nesneye değil de yakındaki bir nesneye yakınlığına göre sınıflandırılıyorsa kümeler, üyelerinin diğer nesnelere olan uzaklıklarına göre oluşturulur. Scikit-learn'ün yığılmalı kümelemesi hiyerarşiktir.

   ![Hiyerarşik kümeleme infografiği](../../../../translated_images/tr/hierarchical.bf59403aa43c8c47.webp)
   > İnfografik: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Merkez tabanlı kümeleme**. Bu popüler algoritmada önce oluşturulacak küme sayısı olan 'k' seçilir; ardından algoritma bir kümenin merkez noktasını belirler ve bu noktanın çevresindeki verileri toplar. [K-means kümelemesi](https://wikipedia.org/wiki/K-means_clustering) merkez tabanlı kümelemenin popüler bir türüdür. Merkez, en yakın ortalamaya göre belirlenir; adı da buradan gelir. Küme içindeki kareli uzaklık en aza indirilir.

   ![Merkez tabanlı kümeleme infografiği](../../../../translated_images/tr/centroid.097fde836cf6c918.webp)
   > İnfografik: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Dağılım tabanlı kümeleme**. İstatistiksel modellemeye dayanan dağılım tabanlı kümeleme, bir veri noktasının bir kümeye ait olma olasılığını belirlemeye odaklanır ve noktayı buna göre kümeye atar. Gauss karışım yöntemleri bu türe girer.

- **Yoğunluk tabanlı kümeleme**. Veri noktaları, yoğunluklarına veya birbirlerinin çevresinde gruplanma durumlarına göre kümelere atanır. Gruptan uzaktaki veri noktaları aykırı değer ya da gürültü olarak değerlendirilir. DBSCAN, Mean-shift ve OPTICS bu kümeleme türüne girer.

- **Izgara tabanlı kümeleme**. Çok boyutlu veri kümeleri için bir ızgara oluşturulur ve veriler ızgara hücrelerine dağıtılarak kümeler oluşturulur.

## Alıştırma - verilerinizi kümeleyin

Bir teknik olarak kümeleme, uygun görselleştirmeyle büyük ölçüde desteklenir. Bu nedenle müzik verilerimizi görselleştirerek başlayalım. Bu alıştırma, bu verilerin niteliğine en uygun kümeleme yöntemlerinden hangisini kullanmamız gerektiğine karar vermemize yardımcı olacak.

1. Açın [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) bu klasördeki dosyayı.

1. İçe aktarın `Seaborn` iyi veri görselleştirme için gerekli paketi.

    ```python
    !pip install seaborn
    ```

1. Şarkı verilerini ekleyin [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Şarkılara ilişkin bazı verileri içeren bir veri çerçevesi yükleyin. Kitaplıkları içe aktararak ve verileri görüntüleyerek bu verileri keşfetmeye hazırlanın:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Verilerin ilk birkaç satırını inceleyin:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Dataframe hakkında bilgi edinmek için şunu çağırın: `info()`:

    ```python
    df.info()
    ```

   Çıktı şöyle görünüyor:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 530 entries, 0 to 529
    Data columns (total 16 columns):
     #   Column            Non-Null Count  Dtype  
    ---  ------            --------------  -----  
     0   name              530 non-null    object 
     1   album             530 non-null    object 
     2   artist            530 non-null    object 
     3   artist_top_genre  530 non-null    object 
     4   release_date      530 non-null    int64  
     5   length            530 non-null    int64  
     6   popularity        530 non-null    int64  
     7   danceability      530 non-null    float64
     8   acousticness      530 non-null    float64
     9   energy            530 non-null    float64
     10  instrumentalness  530 non-null    float64
     11  liveness          530 non-null    float64
     12  loudness          530 non-null    float64
     13  speechiness       530 non-null    float64
     14  tempo             530 non-null    float64
     15  time_signature    530 non-null    int64  
    dtypes: float64(8), int64(4), object(4)
    memory usage: 66.4+ KB
    ```

1. Şunu çağırarak null değerleri kontrol edin: `isnull()` ve toplamın 0 olduğunu doğrulayın:

    ```python
    df.isnull().sum()
    ```

    Gayet iyi görünüyor:

    ```output
    name                0
    album               0
    artist              0
    artist_top_genre    0
    release_date        0
    length              0
    popularity          0
    danceability        0
    acousticness        0
    energy              0
    instrumentalness    0
    liveness            0
    loudness            0
    speechiness         0
    tempo               0
    time_signature      0
    dtype: int64
    ```

1. Verileri açıklayın:

    ```python
    df.describe()
    ```

    |       | release_date | length      | popularity | danceability | acousticness | energy   | instrumentalness | liveness | loudness  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | count | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | mean  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | std   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | max   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Etiketli veri gerektirmeyen, denetimsiz bir yöntem olan kümeleme üzerinde çalışıyorsak, verileri neden etiketlerle gösteriyoruz? Veri keşfi aşamasında etiketler işe yarar, ancak kümeleme algoritmalarının çalışması için gerekli değildir. Sütun başlıklarını kaldırıp verileri sütun numaralarına göre de ele alabilirsiniz. 

Verilerin genel değerlerine bakın. Popülerlik değerinin '0' olabileceğini ve bunun sıralaması olmayan şarkıları gösterdiğini unutmayın. Birazdan bunları kaldıralım.

1. En popüler türleri bulmak için bir çubuk grafik kullanın:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![en popüler](../../../../translated_images/tr/popular.9c48d84b3386705f.webp)

✅ Daha fazla en yüksek değeri görmek isterseniz, top değerini `[:5]` daha büyük bir sayıya çıkarın ya da tümünü görmek için kaldırın.

En üstteki tür 'Missing' olarak gösterildiğinde, bu Spotify'ın türü sınıflandırmadığı anlamına gelir; o hâlde bunu kaldıralım.

1. Eksik verileri filtreleyerek kaldırın

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Şimdi türleri yeniden kontrol edin:

    ![most popular](../../../../translated_images/tr/all-genres.1d56ef06cefbfcd6.webp)

1. Bu veri kümesinde açık ara ilk üç tür baskın. Şunlara odaklanalım: `afro dancehall`, `afropop`ve `nigerian pop`, ayrıca popülerlik değeri 0 olan her şeyi veri kümesinden filtreleyerek çıkaralım (yani veri kümesinde bir popülerlik değeriyle sınıflandırılmamış ve amaçlarımız açısından gürültü olarak değerlendirilebilir):

    ```python
    # value_counts() lists genres from most to least common; keep the names of the top three
    top_genres = df['artist_top_genre'].value_counts().index[:3]
    # Keep rows in one of those genres (isin) that also have a popularity above 0
    df = df[df['artist_top_genre'].isin(top_genres) & (df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. Verilerin özellikle güçlü bir korelasyon gösterip göstermediğini görmek için hızlı bir test yapın:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelasyonlar](../../../../translated_images/tr/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Bu veri kümesinde bir şarkının algılanan popülerliği ve dans edilebilirliği açısından bir yakınsama var mı? Bir FacetGrid, türden bağımsız olarak hizalanan eşmerkezli daireler olduğunu gösteriyor. Nijeryalı dinleyicilerin bu tür için dans edilebilirliğin belirli bir düzeyinde tercihleri yakınsıyor olabilir mi?  

✅ Farklı veri noktalarını deneyin (energy, loudness, speechiness) ve daha fazla ya da farklı müzik türlerini deneyin. Neler keşfedebilirsiniz? Veri noktalarının genel dağılımını görmek için `df.describe()` tabloya göz atın.

### Alıştırma - veri dağılımı

Popülerliklerine göre, bu üç tür dans edilebilirlik algısı açısından önemli ölçüde farklı mı?

1. İlk üç türümüzün verilerindeki popülerlik ve dans edilebilirlik dağılımını, belirli bir x ve y ekseni boyunca inceleyin.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Noktaların dağılımını gösteren genel bir yakınsama noktasının çevresinde eşmerkezli daireler keşfedebilirsiniz.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/tr/distribution.9be11df42356ca95.webp)

1. Bir dağılım grafiği oluşturun:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Aynı eksenleri kullanan bir dağılım grafiği benzer bir yakınsama örüntüsü gösteriyor

    ![Facetgrid](../../../../translated_images/tr/facetgrid.9b2e65ce707eba1f.webp)

Genel olarak kümeleme için, veri kümelerini göstermek üzere dağılım grafiklerini kullanabilirsiniz; bu nedenle bu görselleştirme türünde ustalaşmak çok faydalıdır. Bir sonraki derste, filtrelenmiş bu verileri alıp k-means kümeleme kullanarak ilginç biçimlerde örtüşüyor gibi görünen veri gruplarını keşfedeceğiz.

---

## 🚀 Meydan okuma

Bir sonraki derse hazırlanırken, üretim ortamında keşfedebileceğiniz ve kullanabileceğiniz çeşitli kümeleme algoritmalarını gösteren bir grafik hazırlayın. Kümeleme hangi tür sorunları çözmeye çalışıyor?

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Gözden geçirme ve bireysel çalışma

Öğrendiğimiz gibi, kümeleme algoritmalarını uygulamadan önce veri kümenizin niteliğini anlamak iyi bir fikirdir. Bu konu hakkında daha fazla bilgiye [buradan](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Bu faydalı makale](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) farklı veri şekillerine göre çeşitli kümeleme algoritmalarının nasıl davrandığını farklı yönleriyle açıklıyor.

## Ödev

[Kümeleme için başka görselleştirmeleri araştırın](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->