# Kümelemeye giriş

Kümeleme, [Denetimsiz Öğrenme](https://wikipedia.org/wiki/Unsupervised_learning) türlerinden biridir; bir veri kümesinin etiketlenmemiş olduğunu veya girdilerinin önceden tanımlanmış çıktılarla eşleştirilmediğini varsayar. Etiketsiz verileri incelemek ve verilerde saptadığı örüntülere göre gruplandırmak için çeşitli algoritmalar kullanır. 

[![PSquare'dan No One Like You](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Video için yukarıdaki görsele tıklayın. Kümelemeyle makine öğrenimi çalışırken Nijerya dans müziği parçalarının keyfini çıkarın. Bu, PSquare'ın 2014'te yayımladığı ve yüksek puan alan bir şarkıdır.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Giriş

[Kümeleme](https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124) veri keşfi için çok kullanışlıdır. Nijeryalı dinleyicilerin müzik tüketme biçimlerindeki eğilimleri ve örüntüleri keşfetmeye yardımcı olup olamayacağını görelim.

✅ Kümelemenin kullanım alanlarını düşünmek için bir dakikanızı ayırın. Gerçek hayatta, bir yığın çamaşırınız olduğunda ve aile üyelerinizin kıyafetlerini ayırmanız gerektiğinde kümeleme yapmış olursunuz 🧦👕👖🩲. Veri biliminde ise bir kullanıcının tercihlerini çözümlemeye veya etiketsiz bir veri kümesinin özelliklerini belirlemeye çalışırken kümeleme kullanılır. Kümeleme, bir bakıma, çorap çekmecesinde olduğu gibi kaosu anlamlandırmaya yardımcı olur.

[![Makine Öğrenimine Giriş](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Video için yukarıdaki görsele tıklayın: MIT'den John Guttag kümelenmeyi tanıtıyor

Profesyonel ortamlarda kümeleme; örneğin pazar bölümlendirmesi yapmak veya hangi yaş gruplarının hangi ürünleri satın aldığını belirlemek için kullanılabilir. Bir başka kullanım alanı, kredi kartı işlemlerinden oluşan bir veri kümesindeki dolandırıcılığı tespit etmek gibi anormalliklerin belirlenmesidir. Ya da bir dizi tıbbi tarama görüntüsündeki tümörleri belirlemek için kümeleme kullanabilirsiniz. 

✅ Bankacılık, e-ticaret veya iş dünyasında kümelemeyle gerçek hayatta nasıl karşılaşmış olabileceğinizi düşünmek için bir dakikanızı ayırın.

> 🎓 İlginçtir ki kümeleme analizi, 1930'larda Antropoloji ve Psikoloji alanlarında ortaya çıkmıştır. Nasıl kullanılmış olabileceğini tahmin edebilir misiniz?

Alternatif olarak, arama sonuçlarını alışveriş bağlantılarına, görsellere veya incelemelere göre gruplamak için de kullanabilirsiniz. Kümeleme, azaltmak ve daha ayrıntılı analizler yapmak istediğiniz büyük bir veri kümeniz olduğunda işe yarar; dolayısıyla bu teknik, başka modeller oluşturulmadan önce verileri öğrenmek için kullanılabilir.

✅ Verileriniz kümeler hâlinde düzenlendikten sonra bunlara bir küme Id'si atarsınız. Bu teknik, veri kümesinin gizliliğini korumak için yararlı olabilir; bir veri noktasını daha fazla bilgi açığa çıkaran tanımlayıcı veriler yerine küme id'siyle ifade edebilirsiniz. Bir kümeyi tanımlamak için küme Id'sini, kümenin diğer öğeleri yerine kullanabileceğiniz başka nedenler aklınıza geliyor mu?

Bu bölümde kümeleme tekniklerine ilişkin anlayışınızı derinleştirin: [Öğrenme modülü](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Kümelemeye başlarken

[Scikit-learn çok çeşitli](https://scikit-learn.org/stable/modules/clustering.html) kümeleme yöntemleri sunar. Seçeceğiniz tür, kullanım durumunuza bağlıdır. Belgelere göre her yöntemin çeşitli avantajları vardır. Scikit-learn tarafından desteklenen yöntemleri ve uygun kullanım durumlarını gösteren basitleştirilmiş bir tablo aşağıdadır:

| Yöntem adı                  | Kullanım durumu                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | genel amaçlı, tümevarımsal                                             |
| Yakınlık yayılımı         | çok sayıda, eşit olmayan küme, tümevarımsal                                       |
| Ortalama-kaydırma                   | çok sayıda, eşit olmayan küme, tümevarımsal                                       |
| Spektral kümeleme          | az sayıda, eşit büyüklükte küme, transdüktif                                       |
| Ward hiyerarşik kümeleme | çok sayıda, kısıtlı küme, transdüktif                               |
| Birleştirici kümeleme     | çok sayıda, kısıtlı, Öklidyen olmayan mesafeler, transdüktif               |
| DBSCAN                       | düzlemsel olmayan geometri, eşit olmayan kümeler, transdüktif                       |
| OPTICS                       | düzlemsel olmayan geometri, değişken yoğunluklu eşit olmayan kümeler, transdüktif |
| Gauss karışımları            | düzlemsel geometri, tümevarımsal                                               |
| BIRCH                        | aykırı değerler içeren büyük veri kümesi, tümevarımsal                                 |

> 🎓 Kümeleri nasıl oluşturduğumuz, veri noktalarını gruplar hâlinde nasıl topladığımızla yakından ilgilidir. Bazı terimleri açıklayalım:
>
> 🎓 ['Transdüktif' ve 'tümevarımsal'](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transdüktif çıkarım, belirli test örnekleriyle eşleştirilen gözlemlenmiş eğitim örneklerinden elde edilir. Tümevarımsal çıkarım ise genel kurallara karşılık gelen eğitim örneklerinden elde edilir; bu kurallar ancak daha sonra test örneklerine uygulanır. 
> 
> Örneğin, yalnızca kısmen etiketlenmiş bir veri kümeniz olduğunu düşünün. Bazı öğeler 'plak', bazıları 'CD', bazılarıysa boştur. Göreviniz boş olanlara etiket vermektir. Tümevarımsal bir yaklaşım seçerseniz, 'plakları' ve 'CD'leri bulmak üzere bir model eğitir ve bu etiketleri etiketsiz verilerinize uygularsınız. Bu yaklaşım, aslında 'kaset' olan öğeleri sınıflandırmakta zorlanır. Öte yandan transdüktif yaklaşım, benzer öğeleri birlikte gruplandırıp gruba bir etiket atadığı için bu bilinmeyen verileri daha etkili biçimde işler. Bu durumda kümeler, 'yuvarlak müzik nesneleri' ve 'kare müzik nesneleri' şeklinde ayrılabilir. 
> 
> 🎓 ['Düzlemsel olmayan' ve 'düzlemsel' geometri](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Matematik terminolojisinden gelen düzlemsel olmayan ve düzlemsel geometri, noktalar arasındaki mesafelerin 'düzlemsel' ([Öklidyen](https://wikipedia.org/wiki/Euclidean_geometry)) ya da 'düzlemsel olmayan' (Öklidyen olmayan) geometrik yöntemlerle ölçülmesini ifade eder. 
>
>Bu bağlamda 'düzlemsel', Öklid geometrisini ifade eder (bunun bazı bölümleri 'düzlem' geometrisi olarak öğretilir), düzlemsel olmayan ise Öklidyen olmayan geometriyi ifade eder. Geometrinin makine öğrenimiyle ne ilgisi var? Matematik temeline dayanan iki alan olarak, kümelerdeki noktalar arasındaki mesafeleri ölçmenin ortak bir yolu olmalı. Verilerin niteliğine bağlı olarak bu ölçüm 'düzlemsel' veya 'düzlemsel olmayan' bir biçimde yapılabilir. [Öklidyen mesafeler](https://wikipedia.org/wiki/Euclidean_distance) iki nokta arasındaki doğru parçasının uzunluğu olarak ölçülür. [Öklidyen olmayan mesafeler](https://wikipedia.org/wiki/Non-Euclidean_geometry) bir eğri boyunca ölçülür. Görselleştirildiğinde verileriniz bir düzlemde yer almıyor gibi görünüyorsa, bunları işlemek için özel bir algoritma kullanmanız gerekebilir.
>
![Düzlemsel ve düzlemsel olmayan geometri bilgi grafiği](../../../../translated_images/tr/flat-nonflat.d1c8c6e2a96110c1.webp)
> Bilgi grafiğinin sahibi: [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 ['Mesafeler'](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Kümeler, mesafe matrislerine, örneğin noktalar arasındaki mesafelere göre tanımlanır. Bu mesafe birkaç şekilde ölçülebilir. Öklidyen kümeler, nokta değerlerinin ortalamasıyla tanımlanır ve bir 'merkez' ya da merkez noktası içerir. Bu nedenle mesafeler, o merkeze olan uzaklıkla ölçülür. Öklidyen olmayan mesafelerde ise diğer noktalara en yakın nokta olan 'küme merkez noktaları' kullanılır. Küme merkez noktaları da çeşitli şekillerde tanımlanabilir.
> 
> 🎓 ['Kısıtlı'](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Kısıtlı Kümeleme](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) bu denetimsiz yönteme 'yarı denetimli' öğrenmeyi dâhil eder. Noktalar arasındaki ilişkiler 'bağlanamaz' veya 'bağlanmalı' olarak işaretlenir; böylece veri kümesine bazı kurallar zorunlu olarak uygulanır.
>
>Örneğin, etiketlenmemiş veya kısmen etiketlenmiş bir veri kümesi üzerinde bir algoritma serbestçe çalıştırılırsa, oluşturduğu kümelerin kalitesi düşük olabilir. Yukarıdaki örnekte kümeler, 'yuvarlak müzik nesneleri', 'kare müzik nesneleri', 'üçgen nesneler' ve 'kurabiyeler' biçiminde gruplandırılabilir. Bazı kısıtlar veya uyulacak kurallar verilirse ("nesne plastikten yapılmış olmalı", "nesne müzik üretebilmeli") bu, algoritmayı daha iyi seçimler yapmaya 'zorlamaya' yardımcı olabilir.
> 
> 🎓 'Yoğunluk'
> 
> 'Gürültülü' veriler 'yoğun' kabul edilir. Kümelerin her birindeki noktalar arasındaki mesafeler incelendiğinde, verilerin az ya da çok yoğun veya 'kalabalık' olduğu görülebilir; dolayısıyla bu veriler uygun kümeleme yöntemiyle analiz edilmelidir. [Bu makale](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) eşit olmayan küme yoğunluğuna sahip gürültülü bir veri kümesini incelerken K-Means kümelemesi ile HDBSCAN algoritmalarını kullanmanın farkını gösteriyor.

## Kümeleme algoritmaları

100'den fazla kümeleme algoritması vardır ve bunların kullanımı eldeki verinin niteliğine bağlıdır. Başlıca algoritmalardan bazılarını ele alalım:

- **Hiyerarşik kümeleme**. Bir nesne, daha uzaktaki bir nesneye göre değil de yakındaki bir nesneye yakınlığına göre sınıflandırılırsa, kümeler üyelerinin diğer nesnelere olan uzaklıkları temel alınarak oluşturulur. Scikit-learn'ün birleştirici kümelemesi hiyerarşiktir.

   ![Hiyerarşik kümeleme bilgi grafiği](../../../../translated_images/tr/hierarchical.bf59403aa43c8c47.webp)
   > Bilgi grafiğinin sahibi: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Merkez tabanlı kümeleme**. Bu popüler algoritmada önce oluşturulacak küme sayısı olan 'k' seçilir; ardından algoritma bir kümenin merkez noktasını belirler ve bu noktanın çevresinde veri toplar. [K-means kümeleme](https://wikipedia.org/wiki/K-means_clustering) merkez tabanlı kümelemenin popüler bir türüdür. Merkez, en yakın ortalamaya göre belirlenir; adı da buradan gelir. Küme içindeki kareli mesafe en aza indirilir.

   ![Merkez tabanlı kümeleme bilgi grafiği](../../../../translated_images/tr/centroid.097fde836cf6c918.webp)
   > Bilgi grafiğinin sahibi: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Dağılım tabanlı kümeleme**. İstatistiksel modellemeye dayanan dağılım tabanlı kümeleme, bir veri noktasının kümeye ait olma olasılığını belirlemeye ve noktayı buna göre atamaya odaklanır. Gauss karışım yöntemleri bu türe girer.

- **Yoğunluk tabanlı kümeleme**. Veri noktaları, yoğunluklarına veya birbirlerinin çevresinde nasıl gruplandıklarına göre kümelere atanır. Gruptan uzaktaki veri noktaları aykırı değer ya da gürültü kabul edilir. DBSCAN, Mean-shift ve OPTICS bu kümeleme türüne girer.

- **Izgara tabanlı kümeleme**. Çok boyutlu veri kümeleri için bir ızgara oluşturulur ve veriler ızgaranın hücrelerine dağıtılarak kümeler meydana getirilir.

## Alıştırma - verilerinizi kümeleyin

Kümeleme tekniği, uygun görselleştirmeyle büyük ölçüde desteklenir. Öyleyse müzik verilerimizi görselleştirerek başlayalım. Bu alıştırma, verinin niteliğine en uygun kümeleme yöntemlerini belirlememize yardımcı olacak.

1. Şu dosyayı açın: [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) bu klasördeki dosya.

1. Şunu içe aktarın: `Seaborn` iyi bir veri görselleştirme paketi.

    ```python
    !pip install seaborn
    ```

1. Şuradaki şarkı verilerini ekleyin: [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Şarkılarla ilgili bazı verileri içeren bir dataframe yükleyin. Kütüphaneleri içe aktararak ve verileri görüntüleyerek bu verileri incelemeye hazırlanın:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Verilerin ilk birkaç satırını kontrol edin:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Şunu çağırarak veri çerçevesi hakkında bilgi edinin: `info()`:

    ```python
    df.info()
    ```

   Çıktı şöyle görünür:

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

1. Şunu çağırarak null değerleri yeniden kontrol edin: `isnull()` ve toplamın 0 olduğunu doğrulayın:

    ```python
    df.isnull().sum()
    ```

    Görünüşe göre her şey yolunda:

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

    |       | release_date | uzunluk      | popülerlik | dans edilebilirlik | akustiklik | enerji   | enstrümantallik | canlılık | ses yüksekliği  | konuşma oranı | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | sayı | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | ortalama  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | standart sapma   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | minimum   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | maksimum   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Etiketli veri gerektirmeyen, denetimsiz bir yöntem olan kümeleme üzerinde çalışıyorsak, bu verileri neden etiketlerle gösteriyoruz? Veri keşfi aşamasında etiketler işe yarar, ancak kümeleme algoritmalarının çalışması için gerekli değildir. Sütun başlıklarını kaldırıp verilere sütun numaralarıyla da başvurabilirsiniz. 

Verilerin genel değerlerine bakın. Popülerliğin '0' olabileceğini, bunun da sıralaması olmayan şarkıları gösterdiğini unutmayın. Bunları birazdan kaldıralım.

1. En popüler türleri bulmak için çubuk grafik kullanın:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![en popüler](../../../../translated_images/tr/popular.9c48d84b3386705f.webp)

✅ Daha fazla en yüksek değeri görmek isterseniz, top `[:5]` değerini artırın veya tümünü görmek için kaldırın.

En üstteki tür 'Missing' olarak gösterildiğinde, Spotify'ın bu türü sınıflandırmadığı anlamına gelir. Öyleyse bunu kaldıralım.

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

1. Bu veri kümesinde açık ara en çok öne çıkan üç tür var. Şunlara odaklanalım: `afro dancehall`, `afropop`ve `nigerian pop`, ayrıca popülerlik değeri 0 olanları kaldırmak için veri kümesini filtreleyelim (yani veri kümesinde popülerlik değeriyle sınıflandırılmamışlar ve amaçlarımız açısından gürültü olarak kabul edilebilirler):

    ```python
    df = df[(df['artist_top_genre'] == 'afro dancehall') | (df['artist_top_genre'] == 'afropop') | (df['artist_top_genre'] == 'nigerian pop')]
    df = df[(df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. Verilerin belirgin bir şekilde korelasyon gösterip göstermediğini görmek için hızlı bir test yapın:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelasyonlar](../../../../translated_images/tr/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Bu veri kümesinde bir şarkının algılanan popülerliği ile dans edilebilirliği arasında bir yakınlaşma var mı? FacetGrid, türden bağımsız olarak hizalanan eşmerkezli daireler olduğunu gösteriyor. Nijeryalıların bu türdeki müzik zevkleri belirli bir dans edilebilirlik düzeyinde birleşiyor olabilir mi?  

✅ Farklı veri noktalarını (enerji, ses yüksekliği, konuşma oranı) ve daha fazla ya da farklı müzik türünü deneyin. Neler keşfedebilirsiniz? Veri noktalarının genel dağılımını görmek için `df.describe()` tablosuna göz atın.

### Alıştırma - veri dağılımı

Bu üç tür, popülerliklerine göre dans edilebilirlik algısı bakımından önemli ölçüde farklı mı?

1. İlk üç türümüzün popülerlik ve dans edilebilirlik açısından veri dağılımını, belirli bir x ve y ekseni boyunca inceleyin.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Noktaların dağılımını gösteren, genel bir yakınlaşma noktasının çevresindeki eşmerkezli daireleri keşfedebilirsiniz.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/tr/distribution.9be11df42356ca95.webp)

1. Bir dağılım grafiği oluşturun:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Aynı eksenlerdeki bir dağılım grafiği benzer bir yakınlaşma örüntüsü gösteriyor

    ![Facetgrid](../../../../translated_images/tr/facetgrid.9b2e65ce707eba1f.webp)

Genel olarak, kümeleme için veri kümelerini göstermek amacıyla dağılım grafiklerini kullanabilirsiniz; bu nedenle bu görselleştirme türünde ustalaşmak oldukça yararlıdır. Bir sonraki derste bu filtrelenmiş verileri alıp k-means kümelemesi kullanarak, ilginç biçimlerde örtüşüyor gibi görünen veri gruplarını keşfedeceğiz.

---

## 🚀 Meydan okuma

Bir sonraki derse hazırlanmak için, keşfedip üretim ortamında kullanabileceğiniz çeşitli kümeleme algoritmaları hakkında bir grafik hazırlayın. Kümeleme hangi tür sorunları çözmeye çalışıyor?

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Gözden geçirme ve bireysel çalışma

Öğrendiğimiz gibi, kümeleme algoritmalarını uygulamadan önce veri kümenizin yapısını anlamak iyi bir fikirdir. Bu konu hakkında daha fazla bilgi edinin [burada](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Bu faydalı makale](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) farklı veri şekilleri verildiğinde çeşitli kümeleme algoritmalarının nasıl davrandığını farklı yönleriyle açıklıyor.

## Ödev

[Kümeleme için başka görselleştirme yöntemlerini araştırın](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->