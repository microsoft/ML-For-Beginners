# Scikit-learn kullanarak regresyon modeli oluşturma: dört farklı regresyon yöntemi

## Yeni başlayanlar için not

Doğrusal regresyon, bir **sayısal değeri** (örneğin ev fiyatını, sıcaklığı veya satışları).
Girdi özellikleri ile çıktı arasındaki ilişkiyi en iyi temsil eden doğruyu bularak çalışır.

Bu derste, daha gelişmiş regresyon tekniklerini incelemeden önce kavramı anlamaya odaklanacağız.
![Doğrusal ve polinom regresyon karşılaştırması infografiği](../../../../translated_images/tr/linear-polynomial.5523c7cb6576ccab.webp)
> İnfografik: [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Bu ders R dilinde de mevcuttur!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Giriş 

Şimdiye kadar regresyonun ne olduğunu, bu ders boyunca kullanacağımız balkabağı fiyatlandırma veri kümesinden alınan örnek verilerle incelediniz. Ayrıca verileri Matplotlib kullanarak görselleştirdiniz.

Artık makine öğrenmesinde regresyonu daha derinlemesine incelemeye hazırsınız. Görselleştirme verileri anlamlandırmanızı sağlarken makine öğrenmesinin asıl gücü _modellerin eğitilmesinden gelir_. Modeller, veriler arasındaki bağımlılıkları otomatik olarak yakalamak için geçmiş verilerle eğitilir ve modelin daha önce görmediği yeni veriler için sonuçları tahmin etmenizi sağlar.

Bu derste iki regresyon türü hakkında daha fazla bilgi edineceksiniz: _temel doğrusal regresyon_ ve _polinom regresyon_, Ayrıca bu tekniklerin temelindeki matematiğin bir kısmını da öğreneceksiniz. Bu modeller, farklı girdi verilerine göre balkabağı fiyatlarını tahmin etmemizi sağlayacak. 

[![Yeni başlayanlar için makine öğrenmesi - Doğrusal regresyonu anlama](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Doğrusal regresyona kısa bir genel bakış sunan videoyu izlemek için yukarıdaki görsele tıklayın.

> Bu eğitim programında, okuyucuların asgari düzeyde matematik bilgisine sahip olduğunu varsayıyor ve içeriği farklı alanlardan gelen öğrenciler için erişilebilir kılmayı amaçlıyoruz. Bu nedenle anlamanıza yardımcı olacak notlara, 🧮 açıklamalara, diyagramlara ve diğer öğrenme araçlarına dikkat edin.

### Ön koşul

Şimdiye kadar incelediğimiz balkabağı verilerinin yapısına aşina olmuş olmalısınız. Verileri bu derse ait _notebook.ipynb_ dosyasında önceden yüklenmiş ve temizlenmiş olarak bulabilirsiniz. Dosyada balkabağı fiyatı, yeni bir veri çerçevesinde bushel başına gösterilir. Bu notebook'ları Visual Studio Code'daki çekirdeklerde çalıştırabildiğinizden emin olun.

### Hazırlık

Hatırlatmak gerekirse, bu verileri onlara ilişkin sorular sormak için yüklüyorsunuz. 

- Balkabağı satın almak için en iyi zaman ne zaman? 
- Bir kasa minyatür balkabağı için ne kadar ödemeyi bekleyebilirim?
- Bunları yarım bushel'lik sepetlerde mi, yoksa 1 1/9 bushel'lik kutularda mı satın almalıyım?
Bu verileri incelemeye devam edelim.

Önceki derste bir Pandas veri çerçevesi oluşturdunuz ve orijinal veri kümesinin bir bölümünü bu çerçeveye aktararak fiyatları bushel başına standartlaştırdınız. Ancak bunu yaparak yalnızca yaklaşık 400 veri noktası elde edebildiniz ve bunlar da yalnızca sonbahar aylarına aitti. 

Bu derse eşlik eden notebook'a önceden yüklediğimiz verilere göz atın. Veriler önceden yüklenmiş ve ay verilerini göstermek için ilk dağılım grafiği çizilmiştir. Verileri daha fazla temizleyerek özellikleri hakkında biraz daha ayrıntı elde edebiliriz.

## Doğrusal regresyon doğrusu

Birinci derste öğrendiğiniz gibi, doğrusal regresyon çalışmasının amacı şu işlevleri yerine getiren bir doğru çizebilmektir:

- **Değişkenler arasındaki ilişkileri gösterme**. Değişkenler arasındaki ilişkiyi gösterin.
- **Tahminlerde bulunma**. Yeni bir veri noktasının bu doğruya göre nerede yer alacağına ilişkin doğru tahminlerde bulunun. 
 
Bu tür bir doğru çizmek **En Küçük Kareler Regresyonu** için tipiktir. "En küçük kareler" terimi, modelimizdeki toplam hatayı en aza indirme sürecini ifade eder. Her veri noktası için gerçek nokta ile regresyon doğrumuz arasındaki dikey mesafeyi (artık olarak adlandırılır) ölçeriz.  

Bu mesafelerin karelerini iki temel nedenle alırız:  

1. **Yön yerine büyüklük:** -5'lik bir hatayı +5'lik bir hatayla aynı şekilde değerlendirmek isteriz. Kare alma işlemi tüm değerleri pozitif hale getirir.  

2. **Aykırı değerleri cezalandırma:** Kare alma işlemi, büyük hatalara daha fazla ağırlık vererek doğruyu uzaktaki noktalara daha yakın kalmaya zorlar.  

Daha sonra kareleri alınmış tüm bu değerleri toplarız. Amacımız, bu son toplamın en düşük olduğu doğruyu bulmaktır (mümkün olan en küçük değer); "en küçük kareler" adı da buradan gelir.  

> **🧮 Matematiği göster** 
> 
> Bu doğru, yani _en iyi uyum doğrusu_ şu şekilde ifade edilebilir: [bir denklem](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` açıklayıcı değişkendir. `Y` bağımlı değişkendir. Doğrunun eğimi `b` ve `a` y ekseniyle kesişim noktasıdır; bu nokta, `Y` iken şu değişkenin değerini ifade eder: `X = 0`. 
>
>![eğimi hesaplama](../../../../translated_images/tr/slope.f3c9d5910ddbfcf9.webp)
>
> Önce eğimi hesaplayın: `b`. İnfografik: [Jen Looper](https://twitter.com/jenlooper)
>
> Başka bir deyişle, balkabağı verilerimize ilişkin ilk sorumuza, yani "aylara göre bushel başına balkabağı fiyatını tahmin et" sorusuna bakarsak, `X` fiyatı, `Y` ise satış yapılan ayı ifade eder. 
>
>![denklemi tamamlama](../../../../translated_images/tr/calculation.a209813050a1ddb1.webp)
>
> Y'nin değerini hesaplayın. Yaklaşık şu tutarı ödüyorsanız: $4, ay nisan olmalı! İnfografik: [Jen Looper](https://twitter.com/jenlooper)
>
> Doğruyu hesaplayan matematik, doğrunun eğimini göstermelidir. Bu eğim aynı zamanda kesişim noktasına, yani şu değişkenin konumuna bağlıdır: `Y` şu durumda: `X = 0`.
>
> Bu değerlerin hesaplanma yöntemini şu sitede inceleyebilirsiniz: [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Ayrıca [bu en küçük kareler hesaplayıcısını](https://www.mathsisfun.com/data/least-squares-calculator.html) ziyaret ederek sayıların değerlerinin doğruyu nasıl etkilediğini görebilirsiniz.

## Korelasyon

Anlaşılması gereken bir diğer terim, verilen X ve Y değişkenleri arasındaki **Korelasyon Katsayısıdır** . Bir dağılım grafiği kullanarak bu katsayıyı hızlıca görselleştirebilirsiniz. Veri noktalarının düzgün bir doğru boyunca dağıldığı bir grafikte korelasyon yüksektir; ancak noktaların X ve Y arasında her yere dağıldığı bir grafikte korelasyon düşüktür.

İyi bir doğrusal regresyon modeli, en küçük kareler regresyonu yöntemiyle oluşturulan bir regresyon doğrusu için yüksek (0'dan çok 1'e yakın) korelasyon katsayısına sahip olacaktır.

✅ Bu derse eşlik eden notebook'u çalıştırın ve Month ile Price dağılım grafiğine bakın. Grafiği görsel olarak yorumladığınızda, balkabağı satışlarında Month ile Price arasındaki ilişkinin korelasyonu yüksek mi, düşük mü görünüyor? Şu ölçü yerine daha ayrıntılı bir ölçü kullanırsanız bu değişir mi: `Month`, örneğin *yılın günü* (yani yılın başlangıcından itibaren geçen gün sayısı)?

Aşağıdaki kodda, verileri temizlediğimizi ve şu adlı bir veri çerçevesi elde ettiğimizi varsayacağız: `new_pumpkins`. Bu çerçeve aşağıdakine benzer:

ID | Month | DayOfYear | Variety | City | Package | Low Price | High Price | Price
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | TURTA TÜRÜ | BALTIMORE | 1 1/9 bushel'lik karton kutular | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | TURTA TÜRÜ | BALTIMORE | 1 1/9 bushel'lik karton kutular | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | TURTA TÜRÜ | BALTIMORE | 1 1/9 bushel'lik karton kutular | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | TURTA TÜRÜ | BALTIMORE | 1 1/9 bushel'lik karton kutular | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | TURTA TÜRÜ | BALTIMORE | 1 1/9 bushel'lik karton kutular | 15.0 | 15.0 | 13.636364

> Verileri temizlemek için kullanılan kod burada bulunabilir: [`notebook.ipynb`](notebook.ipynb). Önceki dersteki temizleme adımlarının aynısını uyguladık ve şu sütunu `DayOfYear` aşağıdaki ifadeyi kullanarak hesapladık: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Artık doğrusal regresyonun ardındaki matematiği anladığınıza göre, hangi balkabağı paketinin en uygun fiyatı sunacağını tahmin edip edemeyeceğimizi görmek için bir regresyon modeli oluşturalım. Bir bayram etkinliğindeki balkabağı alanı için alışveriş yapan biri, satın alacağı balkabağı paketlerini en uygun şekilde seçmek amacıyla bu bilgiden yararlanabilir.

## Korelasyon arayışı

[![Yeni başlayanlar için makine öğrenmesi - Korelasyon arayışı: Doğrusal regresyonun anahtarı](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Korelasyona kısa bir genel bakış sunan videoyu izlemek için yukarıdaki görsele tıklayın.

Önceki derste farklı aylara ait ortalama fiyatın aşağıdaki gibi göründüğünü muhtemelen fark etmişsinizdir:

<img alt="Average price by month" src="../../../../translated_images/tr/barchart.a833ea9194346d76.webp" width="50%"/>

Bu, bir miktar korelasyon olması gerektiğini gösteriyor. Şu iki değişken arasındaki ilişkiyi tahmin etmek için bir doğrusal regresyon modeli eğitmeyi deneyebiliriz: `Month` ve `Price`; ya da şu iki değişken arasındaki ilişkiyi tahmin edebiliriz: `DayOfYear` ve `Price`. İkinci ilişkiyi gösteren dağılım grafiği aşağıdadır:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/tr/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Şu fonksiyonu kullanarak korelasyon olup olmadığına bakalım: `corr` fonksiyonu:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Korelasyon oldukça küçük görünüyor: şu yönteme göre -0,15: `Month` ve şu yönteme göre -0,17: `DayOfYear`. Ancak başka önemli bir ilişki olabilir. Farklı balkabağı çeşitlerine karşılık gelen farklı fiyat kümeleri var gibi görünüyor. Bu hipotezi doğrulamak için her balkabağı kategorisini farklı bir renkle çizelim. Şu parametreyi `ax` şu çizim fonksiyonuna `scatter` aktararak tüm noktaları aynı grafikte gösterebiliriz:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/tr/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

İncelememiz, çeşidin genel fiyat üzerinde gerçek satış tarihinden daha fazla etkisi olduğunu gösteriyor. Bunu bir çubuk grafikle görebiliriz:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/tr/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Şimdilik yalnızca bir balkabağı çeşidine, 'turta türüne', odaklanalım ve tarihin fiyat üzerinde nasıl bir etkisi olduğuna bakalım:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/tr/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Şimdi şu değişkenler arasındaki korelasyonu hesaplarsak: `Price` ve `DayOfYear` şu fonksiyonu kullanarak: `corr` şuna benzer bir sonuç elde ederiz: `-0.27` - bu da bir tahmin modeli eğitmenin mantıklı olduğu anlamına gelir.

> Doğrusal regresyon modeli eğitmeden önce verilerimizin temiz olduğundan emin olmak önemlidir. Doğrusal regresyon eksik değerlerle iyi çalışmaz; bu nedenle tüm boş hücrelerden kurtulmak mantıklıdır:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Başka bir yaklaşım da bu boş değerleri ilgili sütunun ortalama değerleriyle doldurmak olabilir.

## Basit doğrusal regresyon

[![Yeni başlayanlar için makine öğrenmesi - Scikit-learn ile doğrusal ve polinom regresyon](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Doğrusal ve polinom regresyona kısa bir genel bakış sunan videoyu izlemek için yukarıdaki görsele tıklayın.

Doğrusal regresyon modelimizi eğitmek için **Scikit-learn** kütüphanesini kullanacağız.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

İlk olarak girdi değerlerini (özellikler) ve beklenen çıktıyı (etiket) ayrı numpy dizilerine ayırıyoruz:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Doğrusal regresyon paketinin girdi verilerini doğru anlaması için verilere şu işlemi uygulamamız gerektiğine dikkat edin: `reshape` . Doğrusal regresyon, girdi olarak dizinin her satırının bir girdi özellikleri vektörüne karşılık geldiği iki boyutlu bir dizi bekler. Bizim durumumuzda yalnızca bir girdi olduğundan N&times;1 boyutunda bir diziye ihtiyacımız var; burada N, veri kümesinin boyutudur.

Ardından modelimizi eğittikten sonra doğrulayabilmek için verileri eğitim ve test veri kümelerine ayırmamız gerekir:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Son olarak, doğrusal regresyon modelinin kendisini eğitmek yalnızca iki satır kod gerektirir. Şu nesneyi `LinearRegression` tanımlar ve şu yöntemi kullanarak verilerimize uydururuz: `fit` yöntemi:

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Şu `LinearRegression` nesnesi, `fit`işleminden sonra regresyonun tüm katsayılarını içerir; bunlara şu özellik kullanılarak erişilebilir: `.coef_` özelliği. Bizim durumumuzda yalnızca bir katsayı var; bu katsayı yaklaşık şu değerde olmalıdır: `-0.017`. Bu, fiyatların zamanla biraz düştüğünü, ancak çok fazla düşmediğini, günde yaklaşık 2 sent azaldığını gösterir. Regresyonun Y ekseniyle kesişim noktasına da şu kullanılarak erişebiliriz: `lin_reg.intercept_` — bizim durumumuzda yaklaşık `21` olacaktır; bu da yılın başındaki fiyatı gösterir.

Modelimizin ne kadar doğru olduğunu görmek için bir test veri kümesindeki fiyatları tahmin edip, ardından tahminlerimizin beklenen değerlere ne kadar yakın olduğunu ölçebiliriz. Bu, kök ortalama kare hatası (RMSE) ölçütü kullanılarak yapılabilir; bu ölçüt, beklenen ve tahmin edilen değerler arasındaki tüm farkların karelerinin ortalamasının kareköküdür.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Hata yaklaşık 2 puan gibi görünüyor; bu da ~%17. Pek iyi değil. Model kalitesinin bir başka göstergesi de **belirleme katsayısıdır**, ve şu şekilde elde edilebilir:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Değer 0 ise modelin girdi verilerini dikkate almadığı ve *en kötü doğrusal tahminci*, gibi davrandığı anlamına gelir; bu tahminci yalnızca sonuçların ortalama değeridir. Değerin 1 olması, beklenen tüm çıktıları kusursuz biçimde tahmin edebildiğimiz anlamına gelir. Bizim durumumuzda katsayı yaklaşık 0,06; bu oldukça düşük.

Bizim durumumuzda regresyonun nasıl çalıştığını daha iyi görebilmek için test verilerini regresyon doğrusu ile birlikte çizebiliriz:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/tr/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polinomsal Regresyon

Doğrusal Regresyonun bir başka türü Polinomsal Regresyondur. Değişkenler arasında bazen doğrusal bir ilişki bulunur; örneğin balkabağının hacmi büyüdükçe fiyatı artar. Ancak bu ilişkiler bazen bir düzlem ya da doğru olarak gösterilemez. 

✅ İşte [daha fazla örnek](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) Polinomsal Regresyonla modellenebilecek verilerden

Tarih ve Fiyat arasındaki ilişkiye bir kez daha bakın. Bu dağılım grafiğinin mutlaka bir doğruyla analiz edilmesi gerektiğini düşünüyor musunuz? Fiyatlar dalgalanamaz mı? Bu durumda polinomsal regresyonu deneyebilirsiniz.

✅ Polinomlar, bir veya daha fazla değişken ve katsayıdan oluşabilen matematiksel ifadelerdir

Polinomsal regresyon, doğrusal olmayan verilere daha iyi uyum sağlayan eğri bir çizgi oluşturur. Bizim durumumuzda, girdilere karesi alınmış bir `DayOfYear` değişken eklersek, verilerimize parabolik bir eğriyle uyum sağlayabiliriz. Bu eğrinin yılın belirli bir noktasında minimum değeri olacaktır.

Scikit-learn, farklı veri işleme adımlarını bir araya getirmek için kullanışlı bir [pipeline API'si](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) içerir. Bir **pipeline** bir dizi **tahmin ediciden**. oluşur. Bizim durumumuzda, önce modelimize polinomsal özellikler ekleyen, ardından regresyonu eğiten bir pipeline oluşturacağız:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Kullanımı `PolynomialFeatures(2)` girdilerdeki ikinci derece polinomların tümünü dahil edeceğimiz anlamına gelir. Bizim durumumuzda bu yalnızca `DayOfYear`<sup>2</sup>anlamına gelir; ancak X ve Y olmak üzere iki girdi değişkeni verildiğinde X<sup>2</sup>, XY ve Y<sup>2</sup>eklenir. İstersek daha yüksek dereceli polinomlar da kullanabiliriz.

Pipeline'lar, orijinal `LinearRegression` nesneyle aynı şekilde kullanılabilir; yani pipeline'ı `fit` eğitebilir ve ardından `predict` tahmin sonuçlarını almak için kullanabiliriz:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Düzgün yaklaşım eğrisini çizmek için `np.linspace` sıralanmamış test verilerini doğrudan çizmek yerine, tekdüze bir girdi değerleri aralığı oluşturmak üzere kullanırız (; aksi hâlde zikzaklı bir çizgi oluşurdu):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Test verilerini ve yaklaşım eğrisini gösteren grafik şöyle:

<img alt="Polynomial regression" src="../../../../translated_images/tr/poly-results.ee587348f0f1f60b.webp" width="50%" />

Polinomsal Regresyon kullanarak biraz daha düşük RMSE ve daha yüksek belirleme katsayısı elde edebiliriz, ancak fark önemli değil. Başka özellikleri de hesaba katmamız gerekiyor!

> En düşük balkabağı fiyatlarının Cadılar Bayramı civarında görüldüğünü fark edebilirsiniz. Bunu nasıl açıklarsınız? 

🎃 Tebrikler, artık pasta yapımında kullanılan balkabaklarının fiyatını tahmin etmeye yardımcı olabilecek bir model oluşturdunuz. Muhtemelen aynı işlemi tüm balkabağı türleri için tekrarlayabilirsiniz, ancak bu zahmetli olur. Şimdi balkabağı çeşidini modelimizde nasıl hesaba katacağımızı öğrenelim!

## Kategorik Özellikler

İdeal bir dünyada, aynı modeli kullanarak farklı balkabağı çeşitlerinin fiyatlarını tahmin edebilmek isteriz. Ancak `Variety` sütunu, `Month`gibi sütunlardan biraz farklıdır; çünkü sayısal olmayan değerler içerir. Bu tür sütunlara **kategorik**.

[![Yeni başlayanlar için makine öğrenmesi - Doğrusal Regresyonla Kategorik Özellik Tahminleri](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Kategorik özelliklerin kullanımına ilişkin kısa bir videoyu izlemek için yukarıdaki görsele tıklayın.

Çeşide bağlı olarak ortalama fiyatın nasıl değiştiğini burada görebilirsiniz:

<img alt="Average price by variety" src="../../../../translated_images/tr/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Çeşidi hesaba katmak için önce onu sayısal biçime dönüştürmemiz, yani **kodlamamız** gerekir. Bunu yapmanın birkaç yolu vardır:

* Basit **sayısal kodlama** farklı çeşitlerden oluşan bir tablo oluşturur ve ardından çeşit adını bu tablodaki bir dizinle değiştirir. Doğrusal regresyon için bu en iyi fikir değildir; çünkü doğrusal regresyon dizinin gerçek sayısal değerini alır ve bir katsayıyla çarparak sonuca ekler. Bizim durumumuzda, dizin numarası ile fiyat arasındaki ilişki, dizinlerin belirli bir sıraya göre düzenlendiğinden emin olsak bile açıkça doğrusal değildir.
* **One-hot kodlama** sütununu 4 ayrı sütunla değiştirir; her çeşit için bir sütun. Her sütunda, ilgili satır belirli bir çeşide aitse `Variety` değeri, `1` ise `0` değeri bulunur. Böylece doğrusal regresyonda her balkabağı çeşidi için bir tane olmak üzere dört katsayı olur ve her biri o çeşidin "başlangıç fiyatını" (ya da daha doğrusu "ek fiyatını") belirler.

Aşağıdaki kod, bir çeşidi one-hot kodlamayla nasıl kodlayabileceğimizi gösteriyor:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 KİMLİK | MASALSI | MİNİATÜR | KARMA MİRAS ÇEŞİTLERİ | TATLILIK TÜRÜ
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Girdi olarak one-hot kodlanmış çeşidi kullanarak doğrusal regresyonu eğitmek için yalnızca `X` başlatmamız ve `y` verilerini doğru şekilde oluşturmamız gerekir:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Kodun geri kalanı, yukarıda Doğrusal Regresyonu eğitmek için kullandığımız kodla aynıdır. Denerseniz, ortalama kare hatasının yaklaşık aynı olduğunu, ancak belirleme katsayısının çok daha yüksek olduğunu göreceksiniz (~77%). Daha da doğru tahminler elde etmek için, kategorik özelliklerin yanı sıra sayısal özellikleri de hesaba katabiliriz; örneğin `Month` veya `DayOfYear`. Özelliklerden oluşan tek bir büyük dizi elde etmek için şunu kullanabiliriz: `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Burada ayrıca `City` ve `Package` türünü de hesaba katıyoruz; bu bize 2,84 RMSE (10.5%)ve 0,94 belirleme katsayısı veriyor!

## Hepsini bir araya getirme

En iyi modeli oluşturmak için, yukarıdaki örnekteki birleştirilmiş (one-hot kodlanmış kategorik + sayısal) verileri Polinomsal Regresyonla birlikte kullanabiliriz. Kolaylık olması açısından kodun tamamı şöyle:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Bu, neredeyse %97'lik en iyi belirleme katsayısını ve RMSE=2,23 değerini vermelidir (~%8 tahmin hatası).

| Model | RMSE | Belirleme katsayısı |
|-------|-----|---------------|
| `DayOfYear` Doğrusal | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomsal | 2.73 (17.0%) | 0.08 |
| `Variety` Doğrusal | 5.24 (19.7%) | 0.77 |
| Tüm özellikler: Doğrusal | 2.84 (10.5%) | 0.94 |
| Tüm özellikler: Polinomsal | 2.23 (8.25%) | 0.97 |

🏆 Aferin! Bu derste dört Regresyon modeli oluşturdunuz ve model kalitesini %97'ye yükselttiniz. Regresyonla ilgili son bölümde, kategorileri belirlemek için Lojistik Regresyonu öğreneceksiniz. 

---
## 🚀Görev

Korelasyonun model doğruluğuyla nasıl ilişkili olduğunu görmek için bu not defterinde birkaç farklı değişkeni deneyin.

## [Ders sonu sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Gözden Geçirme ve Bireysel Çalışma

Bu derste Doğrusal Regresyonu öğrendik. Başka önemli Regresyon türleri de vardır. Stepwise, Ridge, Lasso ve Elasticnet tekniklerini okuyun. Daha fazlasını öğrenmek için inceleyebileceğiniz iyi bir ders: [Stanford İstatistiksel Öğrenme dersi](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Ödev 

[Bir Model Oluşturun](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->