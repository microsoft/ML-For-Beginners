# Python ve Scikit-learn ile regresyon modellerine başlayın

![Bir çizim notunda regresyonların özeti](../../../../translated_images/tr/ml-regression.4e4f70e3b3ed446e.webp)

> Çizim notu: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Bu ders R dilinde de mevcuttur!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Giriş

Bu dört derste regresyon modelleri oluşturmayı öğreneceksiniz. Bunların ne işe yaradığını birazdan ele alacağız. Ancak herhangi bir şey yapmadan önce, sürece başlamak için gerekli araçlara sahip olduğunuzdan emin olun!

Bu derste şunları öğreneceksiniz:

- Yerel makine öğrenimi görevleri için bilgisayarınızı yapılandırın.
- Jupyter Notebooks ile çalışın.
- Kurulum da dahil olmak üzere Scikit-learn kullanın.
- Uygulamalı bir alıştırmayla doğrusal regresyonu keşfedin.

## Kurulumlar ve yapılandırmalar

[![Makine öğrenimi modelleri oluşturmaya hazır olmak için araçlarınızı kurun - Makine öğrenimine yeni başlayanlar için](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Bilgisayarınızı makine öğrenimi için yapılandırmayı anlatan kısa videoyu izlemek için yukarıdaki görsele tıklayın.

1. **Python'ı yükleyin**. Şunlardan emin olun: [Python](https://www.python.org/downloads/) bilgisayarınızda yüklü. Python'ı birçok veri bilimi ve makine öğrenimi görevi için kullanacaksınız. Çoğu bilgisayar sisteminde Python zaten yüklüdür. Kurulumla ilgili adım adım yönergeler için şu kaynağı izleyin: [Visual Studio Code için Python öğreticisi](https://code.visualstudio.com/docs/python/python-tutorial).

   Ancak bazı Python kullanımları yazılımın belirli bir sürümünü, bazılarıysa başka bir sürümünü gerektirir. Bu nedenle, bir [sanal ortam](https://docs.python.org/3/library/venv.html).

2. **Visual Studio Code'u yükleyin**. Visual Studio Code'un bilgisayarınızda yüklü olduğundan emin olun. Şu yönergeleri izleyerek [Visual Studio Code'u yükleyin](https://code.visualstudio.com/) temel kurulumu yapın. Bu kursta Python'ı Visual Studio Code içinde kullanacaksınız; bu nedenle [Visual Studio Code'da Python kullanmayı](https://code.visualstudio.com/docs/python/python-tutorial).

   > şu koleksiyondaki içerikleri uygulayarak öğrenebilirsiniz: [Öğrenme modülleri](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Visual Studio Code ile Python kurulumu](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Video için yukarıdaki görsele tıklayın: VS Code içinde Python kullanımı.

3. **Scikit-learn'ü yükleyin**, şu yönergeleri [izleyerek](https://scikit-learn.org/stable/install.html). Python 3 kullanmanız gerektiğinden, sanal ortam kullanmanız önerilir. Bu kitaplığı M1 Mac'e yüklüyorsanız, yukarıda bağlantısı verilen sayfada özel yönergeler bulunduğunu unutmayın.

1. **Jupyter Notebook'u yükleyin**. Şunu [yüklemeniz gerekecek: Jupyter paketi](https://pypi.org/project/jupyter/).

## Makine öğrenimi geliştirme ortamınız

Şunları **notebook'ları** Python kodunuzu geliştirmek ve makine öğrenimi modelleri oluşturmak için kullanacaksınız. Bu dosya türü, veri bilimcilerinin yaygın olarak kullandığı bir araçtır ve sonekinden veya uzantısından tanınabilir `.ipynb`.

Notebook'lar, geliştiricinin hem kod yazmasına hem de notlar ekleyip kodla ilgili belgeler oluşturmasına olanak tanıyan etkileşimli bir ortamdır. Bu özellik, deneysel veya araştırma odaklı projelerde oldukça kullanışlıdır.

[![Makine öğrenimine yeni başlayanlar için - Regresyon modelleri oluşturmaya başlamak üzere Jupyter Notebook'ları kurun](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Bu alıştırmayı anlatan kısa videoyu izlemek için yukarıdaki görsele tıklayın.

### Alıştırma - bir notebook ile çalışın

Bu klasörde şu dosyayı bulacaksınız: _notebook.ipynb_.

1. Açın _notebook.ipynb_ Visual Studio Code'da.

   Python 3+ ile bir Jupyter sunucusu başlatılacak. Notebook'ta şu şekilde `run`olabilecek alanlar bulacaksınız: kod parçaları. Oynat düğmesine benzeyen simgeyi seçerek bir kod bloğunu çalıştırabilirsiniz.

1. Seçin `md` simgesini seçip biraz Markdown ekleyin ve şu metni yazın: **# Notebook'unuza hoş geldiniz**.

   Ardından biraz Python kodu ekleyin.

1. Şunu yazın: **print('hello notebook')** kod bloğuna.
1. Kodu çalıştırmak için oka tıklayın.

   Yazdırılan ifadeyi görmelisiniz:

    ```output
    hello notebook
    ```

![Notebook açıkken VS Code](../../../../translated_images/tr/notebook.4a3ee31f396b8832.webp)

Notebook'u kendi kendini belgeleyecek şekilde kodun arasına yorumlar ekleyebilirsiniz.

✅ Bir web geliştiricisinin çalışma ortamının veri bilimcisininkinden ne kadar farklı olduğunu düşünün.

## Scikit-learn ile çalışmaya başlayın

Python'ı yerel ortamınızda kurduğunuza ve Jupyter Notebook'ları kullanmaya alıştığınıza göre, şimdi Scikit-learn'e de aynı ölçüde alışalım (şöyle telaffuz edin: `sci` şu sözcük gibi: `science`). Scikit-learn, makine öğrenimi görevlerini gerçekleştirmenize yardımcı olacak [kapsamlı bir API](https://scikit-learn.org/stable/modules/classes.html#api-ref) sunar.

Resmî [web sitesine](https://scikit-learn.org/stable/getting_started.html)göre: “Scikit-learn, denetimli ve denetimsiz öğrenmeyi destekleyen açık kaynaklı bir makine öğrenimi kitaplığıdır. Ayrıca model uydurma, veri ön işleme, model seçimi ve değerlendirmesi için çeşitli araçların yanı sıra başka birçok yardımcı araç da sunar.”

Bu kursta, geleneksel makine öğrenimi görevleri dediğimiz işlemleri gerçekleştiren makine öğrenimi modelleri oluşturmak için Scikit-learn ve diğer araçları kullanacaksınız. Sinir ağlarını ve derin öğrenmeyi özellikle kapsam dışında bıraktık; çünkü bunlar yakında yayımlanacak olan “Yapay Zekâya Giriş” müfredatımızda daha iyi ele alınacak.

Scikit-learn, modeller oluşturmayı ve kullanım için değerlendirmeyi kolaylaştırır. Temel olarak sayısal verileri kullanmaya odaklanır ve öğrenme araçları olarak kullanılabilecek birkaç hazır veri kümesi içerir. Ayrıca öğrencilerin deneyebileceği önceden oluşturulmuş modeller de sunar. Önceden paketlenmiş verileri yükleme sürecini ve yerleşik bir tahmin ediciyi kullanarak temel verilerle Scikit-learn'de ilk makine öğrenimi modelinizi oluşturmayı keşfedelim.

## Alıştırma - ilk Scikit-learn notebook'unuz

> Bu öğretici şu kaynaktaki [doğrusal regresyon örneğinden](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) esinlenmiştir: Scikit-learn web sitesi.


[![Makine öğrenimine yeni başlayanlar için - Python'daki İlk Doğrusal Regresyon Projeniz](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Bu alıştırmayı anlatan kısa videoyu izlemek için yukarıdaki görsele tıklayın.

Bu dersle ilişkili _notebook.ipynb_ dosyasındaki tüm hücreleri çöp kutusu simgesine tıklayarak temizleyin.

Bu bölümde, Scikit-learn'de öğrenme amacıyla yerleşik olarak bulunan küçük bir diyabet veri kümesiyle çalışacaksınız. Diyabet hastaları için bir tedaviyi denemek istediğinizi düşünün. Makine öğrenimi modelleri, değişken birleşimlerine dayanarak hangi hastaların tedaviye daha iyi yanıt vereceğini belirlemenize yardımcı olabilir. Görselleştirildiğinde, çok temel bir regresyon modeli bile teorik klinik araştırmalarınızı düzenlemenize yardımcı olabilecek değişkenlere ilişkin bilgiler gösterebilir.

✅ Birçok regresyon yöntemi vardır ve hangisini seçeceğiniz, aradığınız yanıta bağlıdır. Belirli bir yaştaki kişinin olası boyunu tahmin etmek istiyorsanız, **sayısal bir değer**. aramakta olduğunuz için doğrusal regresyon kullanırsınız. Bir yemek türünün vegan sayılıp sayılmaması gerektiğini öğrenmek istiyorsanız, bir **kategori ataması** arıyorsunuz demektir; bu nedenle lojistik regresyon kullanırsınız. Lojistik regresyon hakkında daha sonra daha fazla bilgi edineceksiniz. Verilere hangi soruları sorabileceğinizi ve bu yöntemlerden hangisinin daha uygun olacağını biraz düşünün.

Bu göreve başlayalım.

### Kitaplıkları içe aktarın

Bu görev için bazı kitaplıkları içe aktaracağız:

- **matplotlib**. Bu, kullanışlı bir [grafik çizme aracıdır](https://matplotlib.org/) ve çizgi grafiği oluşturmak için kullanacağız.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) Python'da sayısal verileri işlemek için kullanışlı bir kitaplıktır.
- **sklearn**. Bu, [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) kitaplığıdır.

Görevlerinizde size yardımcı olacak bazı kitaplıkları içe aktarın.

1. Aşağıdaki kodu yazarak içe aktarma ifadelerini ekleyin:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Yukarıda şunu içe aktarıyorsunuz: `matplotlib`, `numpy` ve şunu içe aktarıyorsunuz: `datasets`, `linear_model` ve `model_selection` şuradan `sklearn`. `model_selection` verileri eğitim ve test kümelerine ayırmak için kullanılır.

### Diyabet veri kümesi

Yerleşik [diyabet veri kümesi](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) Diyabetle ilgili 442 veri örneği ve 10 özellik değişkeni içerir. Bunlardan bazıları şunlardır:

- age: yıl olarak yaş
- bmi: vücut kitle indeksi
- bp: ortalama kan basıncı
- s1 tc: T hücreleri (bir tür beyaz kan hücresi)

✅ Bu veri kümesi, diyabet araştırmaları açısından önemli bir özellik değişkeni olarak “cinsiyet” kavramını içerir. Birçok tıbbi veri kümesinde bu tür ikili sınıflandırmalar bulunur. Bunun gibi kategorilendirmelerin, nüfusun belirli kesimlerini tedavilerin dışında bırakma olasılığını düşünün.

Şimdi X ve y verilerini yükleyin.

> 🎓 Unutmayın, bu denetimli öğrenmedir ve adlandırılmış bir “y” hedefine ihtiyacımız var.

Yeni bir kod hücresinde, diyabet veri kümesini şu işlevi çağırarak yükleyin: `load_diabetes()`. Girdi `return_X_y=True` şunu belirtir: `X` bir veri matrisi olacak, `y` ise regresyon hedefi olacak.

1. Veri matrisinin şeklini ve ilk öğesini göstermek için bazı print komutları ekleyin:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Yanıt olarak aldığınız şey bir demettir. Yaptığınız işlem, demetin ilk iki değerini sırasıyla şu değişkenlere atamaktır: `X` ve `y` . Daha fazla bilgi edinin: [demetler hakkında](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Veri ile regresyon hedefi arasındaki ilişkiyi biraz düşünün. Doğrusal regresyon, X özelliği ile y hedef değişkeni arasındaki ilişkileri tahmin eder. Belgelerde diyabet veri kümesinin [hedefini](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) bulabilir misiniz? Bu hedef göz önüne alındığında, bu veri kümesi neyi gösteriyor?

2. Ardından, veri kümesinin 3. sütununu seçerek grafiğe dökmek üzere bir bölümünü seçin. Bunu, tüm satırları seçmek için `:` işlecini, ardından dizin (2)ile 3. sütunu seçerek yapabilirsiniz. Verileri, çizim için gerektiği gibi, 2 boyutlu bir diziye dönüştürmek için `reshape(n_rows, n_columns)`işlecini de kullanabilirsiniz. Parametrelerden biri -1 ise, karşılık gelen boyut otomatik olarak hesaplanır.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Verilerin şeklini kontrol etmek için istediğiniz zaman verileri yazdırın.

3. Artık grafiğe dökülecek verileriniz hazır. Bir makinenin bu veri kümesindeki sayılar arasında mantıklı bir ayrım belirlemenize yardımcı olup olamayacağını görebilirsiniz. Bunun için hem verileri (X) hem de hedefi (y) eğitim ve test kümelerine ayırmanız gerekir. Scikit-learn bunu kolayca yapmanızı sağlar; test verilerinizi belirli bir noktadan bölebilirsiniz.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Artık modelinizi eğitmeye hazırsınız! Doğrusal regresyon modelini yükleyin ve X ile y eğitim kümelerinizi kullanarak şu işlevle eğitin: `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` TensorFlow gibi birçok makine öğrenimi kitaplığında göreceğiniz bir işlevdir

5. Ardından, test verilerini kullanarak şu işlevle bir tahmin oluşturun: `predict()`. Bu, veri grupları arasına çizgi çekmek için kullanılacak

    ```python
    y_pred = model.predict(X_test)
    ```

6. Şimdi verileri grafikte gösterme zamanı. Matplotlib bu görev için çok kullanışlı bir araçtır. Tüm X ve y test verilerinin dağılım grafiğini oluşturun ve tahmini kullanarak modelin veri grupları arasında en uygun yere bir çizgi çizin.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![diyabetle ilgili veri noktalarını gösteren bir dağılım grafiği](../../../../translated_images/tr/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Burada neler olup bittiğini biraz düşünün. Birçok küçük veri noktasının içinden düz bir çizgi geçiyor; peki bu çizgi tam olarak ne yapıyor? Bu çizgiyi, yeni ve daha önce görülmemiş bir veri noktasının grafiğin y ekseniyle ilişkili olarak nereye denk geleceğini tahmin etmek için nasıl kullanabileceğinizi görebiliyor musunuz? Bu modelin pratik kullanımını kendi sözcüklerinizle anlatmaya çalışın.

Tebrikler, ilk doğrusal regresyon modelinizi oluşturdunuz, modelle bir tahmin yaptınız ve bunu bir grafikte gösterdiniz!

---
## 🚀Meydan okuma

Bu veri kümesinden farklı bir değişkeni grafiğe dökün. İpucu: şu satırı düzenleyin: `X = X[:,2]`. Bu veri kümesinin hedefi göz önüne alındığında, diyabetin bir hastalık olarak ilerleyişi hakkında neler keşfedebilirsiniz?
## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Gözden geçirme ve bireysel çalışma

Bu öğreticide, tek değişkenli veya çoklu doğrusal regresyon yerine basit doğrusal regresyonla çalıştınız. Bu yöntemler arasındaki farklar hakkında biraz okuyun veya [şu videoyu izleyin](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Regresyon kavramı hakkında daha fazla bilgi edinin ve bu teknikle ne tür soruların yanıtlanabileceğini düşünün. Bu [eğitimi](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) anlayışınızı derinleştirmek için.

## Ödev

[Farklı bir veri kümesi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->