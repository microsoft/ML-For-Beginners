# Scikit-learn kullanarak regresyon modeli oluşturma: dört farklı regresyon yöntemi

## Yeni Başlayanlar İçin Not

Doğrusal regresyon, tahmin etmek istediğimiz değer **sayısal bir değer** (örneğin ev fiyatı, sıcaklık veya satış miktarı).
olduğunda kullanılır. Girdi özellikleri ile çıktı arasındaki ilişkiyi en iyi temsil eden doğruyu bularak çalışır.

Bu derste, daha gelişmiş regresyon tekniklerini incelemeden önce kavramı anlamaya odaklanacağız.
![Doğrusal ve polinom regresyon karşılaştırması infografiği](../../../../translated_images/tr/linear-polynomial.5523c7cb6576ccab.webp)
> İnfografik: [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Bu ders R dilinde de sunulmaktadır!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Giriş 

Şimdiye kadar, bu ders boyunca kullanacağımız balkabağı fiyatlandırma veri kümesinden alınan örnek verilerle regresyonun ne olduğunu incelediniz. Ayrıca verileri Matplotlib kullanarak görselleştirdiniz.

Artık makine öğrenmesinde regresyonu daha derinlemesine incelemeye hazırsınız. Görselleştirme verileri anlamlandırmanızı sağlasa da makine öğrenmesinin gerçek gücü _modellerin eğitilmesinden gelir_. Modeller, veriler arasındaki bağımlılıkları otomatik olarak yakalamak için geçmiş verilerle eğitilir ve modelin daha önce görmediği yeni verilere ilişkin sonuçları tahmin etmenizi sağlar.

Bu derste iki regresyon türü hakkında daha fazla bilgi edineceksiniz: _temel doğrusal regresyon_ ve _polinom regresyon_, ayrıca bu tekniklerin altında yatan matematiğin bir kısmını da öğreneceksiniz. Bu modeller, farklı girdi verilerine göre balkabağı fiyatlarını tahmin etmemizi sağlayacak. 

[![Yeni başlayanlar için makine öğrenmesi - Doğrusal regresyonu anlama](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Doğrusal regresyona kısa bir genel bakış sunan videoyu izlemek için yukarıdaki görsele tıklayın.

> Bu müfredat boyunca asgari düzeyde matematik bilgisi varsayıyor ve içeriği diğer alanlardan gelen öğrenciler için erişilebilir kılmaya çalışıyoruz. Bu nedenle anlamanıza yardımcı olacak notlara, 🧮 açıklama kutularına, diyagramlara ve diğer öğrenme araçlarına dikkat edin.

### Ön koşul

İncelediğimiz balkabağı verilerinin yapısına artık aşina olmalısınız. Bu verileri, bu derse ait _notebook.ipynb_ dosyasında önceden yüklenmiş ve temizlenmiş olarak bulabilirsiniz. Dosyada balkabağı fiyatı, yeni bir veri çerçevesinde bushel başına gösterilir. Bu not defterlerini Visual Studio Code içindeki çekirdeklerde çalıştırabildiğinizden emin olun.

### Hazırlık

Hatırlatmak gerekirse, bu verileri onlar hakkında sorular sormak için yüklüyorsunuz. 

- Balkabağı satın almak için en uygun zaman ne zamandır? 
- Bir kasa minyatür balkabağının fiyatı ne kadar olabilir?
- Bunları yarım bushel'lik sepetlerde mi yoksa 1 1/9 bushel'lik kutularda mı satın almalıyım?
Bu verileri incelemeye devam edelim.

Önceki derste bir Pandas veri çerçevesi oluşturdunuz ve orijinal veri kümesinin bir bölümüyle doldurarak fiyatları bushel başına standartlaştırdınız. Ancak bunu yaparak yalnızca sonbahar aylarına ait yaklaşık 400 veri noktası elde edebildiniz. 

Bu derse eşlik eden not defterine önceden yüklediğimiz verilere bakın. Veriler önceden yüklenmiş ve aylık verileri göstermek için bir ilk dağılım grafiği çizilmiştir. Verileri daha fazla temizleyerek yapıları hakkında belki biraz daha ayrıntı edinebiliriz.

## Doğrusal regresyon doğrusu

Birinci derste öğrendiğiniz gibi, doğrusal regresyon çalışmasının amacı şu işlevleri görecek bir doğru çizebilmektir:

- **Değişkenler arasındaki ilişkileri gösterme**. Değişkenler arasındaki ilişkiyi gösterir.
- **Tahminlerde bulunma**. Yeni bir veri noktasının bu doğruya göre nerede yer alacağına ilişkin doğru tahminler yapar. 
 
Bu tür bir doğrunun çizilmesi **En Küçük Kareler Regresyonunun** tipik bir özelliğidir. “En Küçük Kareler” terimi, modelimizdeki toplam hatayı en aza indirme sürecini ifade eder. Her veri noktası için gerçek nokta ile regresyon doğrumuz arasındaki dikey mesafeyi (artık olarak adlandırılır) ölçeriz.  

Bu mesafelerin karesini iki temel nedenle alırız:  

1. **Yön yerine büyüklük:** -5'lik bir hatayı +5'lik bir hatayla aynı şekilde ele almak isteriz. Kare alma işlemi tüm değerleri pozitif hale getirir.  

2. **Aykırı değerleri cezalandırma:** Kare alma işlemi daha büyük hatalara daha fazla ağırlık vererek doğruyu uzaktaki noktalara daha yakın kalmaya zorlar.  

Ardından bu karelenmiş değerlerin tümünü toplarız. Amacımız, bu nihai toplamın en düşük olduğu doğruyu bulmaktır (mümkün olan en küçük değer)—“En Küçük Kareler” adı da buradan gelir.  

> **🧮 Matematiği göster** 
> 
> Bu doğru, _en iyi uyum doğrusu_ olarak adlandırılır ve şu şekilde ifade edilebilir: [bir denklem](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` 'açıklayıcı değişken'dir. `Y` 'bağımlı değişken'dir. Doğrunun eğimi `b` ve `a` ise y eksenini kestiği noktadır; bu, şu değişkenin değerini ifade eder: `Y` şu durumda: `X = 0`. 
>
>![eğimi hesaplayın](../../../../translated_images/tr/slope.f3c9d5910ddbfcf9.webp)
>
> Önce eğimi hesaplayın: `b`. İnfografik: [Jen Looper](https://twitter.com/jenlooper)
>
> Başka bir deyişle, balkabağı verilerimize ilişkin ilk sorumuza, yani “bushel başına balkabağı fiyatını aya göre tahmin et” sorusuna dönersek, `X` fiyatı, `Y` ise satış ayını ifade eder. 
>
>![denklemi tamamlayın](../../../../translated_images/tr/calculation.a209813050a1ddb1.webp)
>
> Y değerini hesaplayın. Yaklaşık şu kadar ödüyorsanız: $4, Nisan ayı olmalı! İnfografik: [Jen Looper](https://twitter.com/jenlooper)
>
> Doğruyu hesaplayan matematik, doğrunun eğimini göstermelidir. Eğim aynı zamanda ekseni kestiği noktaya, yani şu değişkenin konumuna da bağlıdır: `Y` şu durumda: `X = 0`.
>
> Bu değerlerin hesaplama yöntemini şu sitede inceleyebilirsiniz: [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Ayrıca sayıların değerlerinin doğruyu nasıl etkilediğini görmek için şu aracı ziyaret edin: [bu En Küçük Kareler hesaplayıcısı](https://www.mathsisfun.com/data/least-squares-calculator.html) .

## Korelasyon

Anlaşılması gereken bir diğer terim, verilen X ve Y değişkenleri arasındaki **Korelasyon Katsayısıdır** . Bir dağılım grafiği kullanarak bu katsayıyı hızlıca görselleştirebilirsiniz. Veri noktalarının düzgün bir doğru boyunca dağıldığı bir grafikte korelasyon yüksek, X ve Y arasında her yere dağıldığı bir grafikte ise düşüktür.

İyi bir doğrusal regresyon modeli, bir regresyon doğrusu ile En Küçük Kareler Regresyonu yöntemi kullanıldığında yüksek (0'dan ziyade 1'e yakın) bir Korelasyon Katsayısına sahip olacaktır.

✅ Bu derse eşlik eden not defterini çalıştırın ve Month ile Price arasındaki dağılım grafiğine bakın. Dağılım grafiğine ilişkin görsel yorumunuza göre, balkabağı satışlarında Month ile Price arasındaki ilişki yüksek mi yoksa düşük korelasyona mı sahip görünüyor? Şunun yerine daha ayrıntılı bir ölçü kullanırsanız bu durum değişiyor mu: `Month`, örneğin *yılın günü* (yani yılın başlangıcından itibaren geçen gün sayısı)?

Aşağıdaki kodda, verileri temizlediğimizi ve şu adlı bir veri çerçevesi elde ettiğimizi varsayacağız: `new_pumpkins`. Bu çerçeve aşağıdakine benzer:

ID | Month | DayOfYear | Variety | City | Package | Low Price | High Price | Price
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | TURTALIK TÜR | BALTIMORE | 1 1/9 bushel'lik karton kutular | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | TURTALIK TÜR | BALTIMORE | 1 1/9 bushel'lik karton kutular | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | TURTALIK TÜR | BALTIMORE | 1 1/9 bushel'lik karton kutular | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | TURTALIK TÜR | BALTIMORE | 1 1/9 bushel'lik karton kutular | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | TURTALIK TÜR | BALTIMORE | 1 1/9 bushel'lik karton kutular | 15.0 | 15.0 | 13.636364

> Verileri temizleme kodu şurada bulunabilir: [`notebook.ipynb`](notebook.ipynb). Önceki dersteki temizleme adımlarının aynısını uyguladık ve şu sütunu hesapladık: `DayOfYear` . Bunun için aşağıdaki ifadeyi kullandık: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Artık doğrusal regresyonun ardındaki matematiği anladığınıza göre, hangi balkabağı paketinin en uygun fiyatlı olacağını tahmin edip edemeyeceğimizi görmek için bir regresyon modeli oluşturalım. Bir bayram etkinliği için balkabağı alan biri, paket alımlarını en iyi şekilde planlamak amacıyla bu bilgiye ihtiyaç duyabilir.

## Korelasyon Arayışı

[![Yeni başlayanlar için makine öğrenmesi - Korelasyon arayışı: Doğrusal regresyonun anahtarı](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Korelasyona kısa bir genel bakış sunan videoyu izlemek için yukarıdaki görsele tıklayın.

Önceki derste muhtemelen farklı ayların ortalama fiyatlarının şöyle göründüğünü gördünüz:

<img alt="Average price by month" src="../../../../translated_images/tr/barchart.a833ea9194346d76.webp" width="50%"/>

Bu, bir miktar korelasyon olması gerektiğini gösteriyor. Şu değişkenler arasındaki ilişkiyi tahmin etmek için bir doğrusal regresyon modeli eğitmeyi deneyebiliriz: `Month` ve `Price`veya şu değişkenler arasında: `DayOfYear` ve `Price`. İkinci ilişkiyi gösteren dağılım grafiği aşağıdadır:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/tr/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Şu işlevi kullanarak bir korelasyon olup olmadığına bakalım: `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Korelasyon oldukça düşük görünüyor: şu yönteme göre -0,15: `Month` ve şu yönteme göre -0,17: `DayOfYear`. Ancak başka bir önemli ilişki olabilir. Farklı balkabağı çeşitlerine karşılık gelen farklı fiyat kümeleri var gibi görünüyor. Bu hipotezi doğrulamak için her balkabağı kategorisini farklı bir renkle çizelim. Şu parametreyi `ax` şu çizim işlevine ileterek `scatter` tüm noktaları aynı grafikte çizebiliriz:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/tr/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

İncelememiz, çeşidin genel fiyat üzerinde gerçek satış tarihinden daha fazla etkisi olduğunu gösteriyor. Bunu bir çubuk grafikte görebiliriz:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/tr/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Şimdilik yalnızca bir balkabağı çeşidine, 'turtalık tür'e odaklanalım ve tarihin fiyat üzerinde nasıl bir etkisi olduğunu görelim:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/tr/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Şimdi şu değişkenler arasındaki korelasyonu hesaplarsak: `Price` ve `DayOfYear` , şu işlevi kullanarak: `corr` , şuna benzer bir sonuç elde ederiz: `-0.27` - bu da tahmin modeli eğitmenin anlamlı olduğu anlamına gelir.

> Doğrusal regresyon modeli eğitmeden önce verilerimizin temiz olduğundan emin olmak önemlidir. Doğrusal regresyon eksik değerlerle iyi çalışmaz; bu nedenle tüm boş hücreleri kaldırmak mantıklıdır:

```python
pie_pumpkins.dropna(inplace=True)
pie_pumpkins.info()
```

Başka bir yaklaşım da bu boş değerleri ilgili sütunun ortalama değeriyle doldurmak olabilir.

## Basit Doğrusal Regresyon

[![Yeni başlayanlar için makine öğrenmesi - Scikit-learn ile doğrusal ve polinom regresyon](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Doğrusal ve polinom regresyona kısa bir genel bakış sunan videoyu izlemek için yukarıdaki görsele tıklayın.

Doğrusal Regresyon modelimizi eğitmek için **Scikit-learn** kütüphanesini kullanacağız.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Girdi değerlerini (özellikler) ve beklenen çıktıyı (etiket) ayrı numpy dizilerine ayırarak başlarız:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Doğrusal Regresyon paketinin girdi verilerini doğru anlaması için şu işlemi uygulamamız gerektiğine dikkat edin: `reshape` . Doğrusal Regresyon, girdi olarak iki boyutlu bir dizi bekler; dizinin her satırı bir girdi özellikleri vektörüne karşılık gelir. Bizim durumumuzda yalnızca bir girdimiz olduğundan N&times;1 şeklinde bir diziye ihtiyacımız vardır; burada N veri kümesinin boyutudur.

Ardından, modelimizi eğitimden sonra doğrulayabilmek için verileri eğitim ve test veri kümelerine ayırmamız gerekir:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Son olarak, Doğrusal Regresyon modelinin kendisini eğitmek yalnızca iki satır kod gerektirir. Şu nesneyi tanımlarız: `LinearRegression` ve şu yöntemi kullanarak verilerimize uydururuz: `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Söz konusu `LinearRegression` nesnesi ... sonrasında `fit`regresyonun tüm katsayılarını içerir; bunlara `.coef_` özelliğini kullanarak erişebiliriz. Bizim durumumuzda yalnızca bir katsayı var ve bunun yaklaşık `-0.017`olması gerekir. Bu, fiyatların zamanla biraz düştüğünü, ancak çok fazla değil, günde yaklaşık 2 sent kadar düştüğünü gösterir. Ayrıca regresyonun Y ekseniyle kesiştiği noktaya `lin_reg.intercept_` kullanarak erişebiliriz; bu değer `21` olacaktır ve yılın başındaki fiyatı gösterir.

Modelimizin ne kadar doğru olduğunu görmek için bir test veri kümesindeki fiyatları tahmin edebilir ve ardından tahminlerimizin beklenen değerlere ne kadar yakın olduğunu ölçebiliriz. Bu, kareleri alınmış beklenen ve tahmin edilen değerler arasındaki farkların ortalamasının karekökü olan (RMSE) ölçütü kullanılarak yapılabilir.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Hata yaklaşık 2 puan gibi görünüyor; bu da ~%17 demek. Pek iyi değil. Model kalitesinin bir diğer göstergesi de **belirleme katsayısıdır**, ve şu şekilde elde edilebilir:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Değer 0 ise modelin girdi verilerini dikkate almadığı ve *en kötü doğrusal tahminci*, gibi davrandığı anlamına gelir; bu, sonuçların ortalamasından ibarettir. Değerin 1 olması, beklenen tüm çıktıları kusursuz biçimde tahmin edebileceğimiz anlamına gelir. Bizim durumumuzda katsayı yaklaşık 0,06; bu oldukça düşük.

Regresyonun bizim durumumuzda nasıl çalıştığını daha iyi görebilmek için test verilerini regresyon doğrusuyla birlikte çizdirebiliriz:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/tr/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polinom Regresyonu

Doğrusal Regresyonun bir diğer türü Polinom Regresyonudur. Bazen değişkenler arasında doğrusal bir ilişki vardır; örneğin balkabağının hacmi büyüdükçe fiyatı artar. Ancak kimi zaman bu ilişkiler bir düzlem ya da düz çizgiyle gösterilemez. 

✅ İşte [birkaç örnek daha](https://online.stat.psu.edu/stat501/lesson/9/9.8) Polinom Regresyonuyla modellenebilecek veriler

Tarih ve Fiyat arasındaki ilişkiye tekrar bakın. Bu dağılım grafiğinin mutlaka düz bir çizgiyle analiz edilmesi gerektiğini düşünüyor musunuz? Fiyatlar dalgalanamaz mı? Bu durumda polinom regresyonunu deneyebilirsiniz.

✅ Polinomlar, bir veya daha fazla değişken ve katsayı içerebilen matematiksel ifadelerdir

Polinom regresyonu, doğrusal olmayan verilere daha iyi uyum sağlamak için eğri bir çizgi oluşturur. Bizim durumumuzda, girdi verilerine karesi alınmış bir `DayOfYear` değişken eklersek verilerimize parabolik bir eğriyle uyum sağlayabiliriz; bu eğrinin yıl içinde belirli bir noktada minimum değeri olur.

Scikit-learn, farklı veri işleme adımlarını bir araya getirmeye yarayan kullanışlı bir [pipeline API'si](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) içerir. Bir **pipeline** bir **tahminci**. zinciridir. Bizim durumumuzda, önce modelimize polinom özellikler ekleyen, ardından regresyonu eğiten bir pipeline oluşturacağız:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Kullanımı `PolynomialFeatures(2)` girdi verilerindeki tüm ikinci dereceden polinomları dahil edeceğimiz anlamına gelir. Bizim durumumuzda bu yalnızca `DayOfYear`<sup>2</sup>anlamına gelir; ancak X ve Y olmak üzere iki girdi değişkeni verildiğinde X<sup>2</sup>, XY ve Y<sup>2</sup>de eklenir. İstersek daha yüksek dereceli polinomlar da kullanabiliriz.

Pipeline'lar, özgün `LinearRegression` nesnesiyle aynı şekilde kullanılabilir; yani pipeline'ı `fit` ve ardından tahmin sonuçlarını almak için `predict` kullanabiliriz:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Düzgün yaklaşım eğrisini çizmek için `np.linspace` test verilerini doğrudan, sıralanmamış hâlleriyle çizmek yerine tekdüze bir girdi değerleri aralığı oluşturmak amacıyla kullanırız (; aksi hâlde zikzaklı bir çizgi oluşur):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Test verilerini ve yaklaşım eğrisini gösteren grafik şöyle:

<img alt="Polynomial regression" src="../../../../translated_images/tr/poly-results.ee587348f0f1f60b.webp" width="50%" />

Polinom Regresyonu kullanarak RMSE değerini biraz düşürüp belirleme katsayısını yükseltebiliriz, ancak iyileşme önemli değil. Başka özellikleri de hesaba katmamız gerekiyor!

> En düşük balkabağı fiyatlarının Cadılar Bayramı civarında görüldüğünü fark edebilirsiniz. Bunu nasıl açıklarsınız? 

🎃 Tebrikler, turta yapımında kullanılan balkabaklarının fiyatını tahmin etmeye yardımcı olabilecek bir model oluşturdunuz. Muhtemelen aynı işlemi tüm balkabağı türleri için tekrarlayabilirsiniz, ancak bu zahmetli olur. Şimdi modelimizde balkabağı çeşidini nasıl hesaba katacağımızı öğrenelim!

## Kategorik Özellikler

İdeal dünyada, aynı modeli kullanarak farklı balkabağı çeşitlerinin fiyatlarını tahmin edebilmek isteriz. Ancak `Variety` sütunu, `Month`gibi sütunlardan biraz farklıdır; çünkü sayısal olmayan değerler içerir. Bu tür sütunlara **kategorik**.

[![Yeni başlayanlar için makine öğrenmesi - Doğrusal Regresyonla Kategorik Özellik Tahminleri](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Kategorik özelliklerin kullanımına ilişkin kısa bir video özeti için yukarıdaki görsele tıklayın.

Ortalama fiyatın çeşide bağlı olarak nasıl değiştiğini burada görebilirsiniz:

<img alt="Average price by variety" src="../../../../translated_images/tr/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Çeşidi hesaba katmak için önce onu sayısal bir biçime dönüştürmemiz, yani **kodlamamız** gerekir. Bunu yapmanın birkaç yolu vardır:

* Basit **sayısal kodlama** farklı çeşitlerin bir tablosunu oluşturur ve ardından çeşit adını bu tablodaki bir dizinle değiştirir. Doğrusal regresyon için bu en iyi fikir değildir; çünkü doğrusal regresyon dizinin gerçek sayısal değerini alıp bir katsayıyla çarparak sonuca ekler. Bizim durumumuzda, dizin numarasıyla fiyat arasındaki ilişki, dizinleri belirli bir sıraya koyduğumuzdan emin olsak bile, açıkça doğrusal değildir.
* **Tek-sıcak kodlama** sütununu, her çeşit için bir tane olmak üzere 4 farklı sütunla değiştirir. Her sütun, ilgili satır belirli bir çeşide aitse `Variety` değerini, `1` aksi durumda ise `0` değerini içerir. Böylece doğrusal regresyonda her balkabağı çeşidi için, o çeşidin “başlangıç fiyatından” (ya da daha doğrusu “ek fiyatından”) sorumlu bir katsayı bulunur.

Aşağıdaki kod, bir çeşidi tek-sıcak kodlamayla nasıl kodlayabileceğimizi gösteriyor:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 KİMLİK | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Girdi olarak tek-sıcak kodlanmış çeşidi kullanarak doğrusal regresyonu eğitmek için yalnızca `X` başlatmamız ve `y` verilerini doğru biçimde düzenlememiz yeterli:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Kodun geri kalanı, Doğrusal Regresyonu eğitmek için yukarıda kullandığımız kodla aynıdır. Denerseniz ortalama kare hatasının yaklaşık aynı olduğunu, ancak belirleme katsayısının çok daha yüksek olduğunu göreceksiniz (~77%). Daha da doğru tahminler elde etmek için, kategorik özelliklerin yanı sıra `Month` veya `DayOfYear`gibi sayısal özellikleri de hesaba katabiliriz. Tek bir büyük özellik dizisi elde etmek için `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Burada ayrıca `City` ve `Package` türünü de hesaba katıyoruz; bu bize 2,84 RMSE (10.5%)ve 0,94 belirleme katsayısı!

## elde etmemizi sağlıyor

En iyi modeli oluşturmak için, yukarıdaki örnekteki (tek-sıcak kodlanmış kategorik ve sayısal) verileri Polinom Regresyonuyla birleştirebiliriz. İşte kolaylık olması için tüm kod:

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
| `DayOfYear` Polinom | 2.73 (17.0%) | 0.08 |
| `Variety` Doğrusal | 5.24 (19.7%) | 0.77 |
| Tüm özellikler, doğrusal | 2.84 (10.5%) | 0.94 |
| Tüm özellikler, polinom | 2.23 (8.25%) | 0.97 |

🏆 Aferin! Tek bir derste dört Regresyon modeli oluşturdunuz ve model kalitesini %97'ye yükselttiniz. Regresyon konusundaki son bölümde, kategorileri belirlemek için Lojistik Regresyonu öğreneceksiniz. 

---
## 🚀Meydan okuma

Korelasyonun model doğruluğuyla nasıl ilişkili olduğunu görmek için bu not defterinde birkaç farklı değişkeni deneyin.

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Gözden Geçirme ve Bireysel Çalışma

Bu derste Doğrusal Regresyonu öğrendik. Başka önemli Regresyon türleri de vardır. Stepwise, Ridge, Lasso ve Elasticnet tekniklerini okuyun. Daha fazlasını öğrenmek için yararlanabileceğiniz iyi bir kurs: [Stanford İstatistiksel Öğrenme kursu](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Ödev 

[Bir Model Oluşturun](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->