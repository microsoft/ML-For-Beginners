# Python ve Scikit-learn ile regresyon modellerine başlayın

![Bir sketchnote'ta regresyonların özeti](../../../../translated_images/tr/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Ders öncesi test](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Bu ders R dilinde de mevcut!!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Giriş

Bu dört derste regresyon modelleri oluşturmayı keşfedeceksiniz. Bunların ne işe yaradığını birazdan ele alacağız. Ancak herhangi bir şey yapmadan önce, sürece başlamak için gerekli araçların kurulu olduğundan emin olun!

Bu derste şunları öğreneceksiniz:

- Bilgisayarınızı yerel makine öğrenimi görevleri için yapılandırın.
- Jupyter Notebook'larla çalışın.
- Kurulumu da dahil olmak üzere Scikit-learn'ü kullanın.
- Uygulamalı bir alıştırmayla doğrusal regresyonu keşfedin.

## Kurulumlar ve yapılandırmalar

[![Makine Öğrenmesi modelleri oluşturmaya hazır olmak için araçlarınızı kurun - ML for beginners](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Bilgisayarınızı makine öğrenimi için yapılandırmayı anlatan kısa bir video için yukarıdaki görsele tıklayın.

1. **Python'ı yükleyin**. Şunlardan emin olun: [Python](https://www.python.org/downloads/) bilgisayarınızda yüklü. Python'ı birçok veri bilimi ve makine öğrenimi görevi için kullanacaksınız. Çoğu bilgisayarda Python zaten yüklüdür. Bazı kullanıcıların kurulumu kolayca yapabilmesi için çeşitli [Python Kodlama Paketleri](https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott) de mevcuttur.

   Ancak Python'ın bazı kullanımları yazılımın belirli bir sürümünü, bazılarıysa başka bir sürümünü gerektirir. Bu nedenle bir [sanal ortam](https://docs.python.org/3/library/venv.html).

2. **Visual Studio Code'u yükleyin**. Visual Studio Code'un bilgisayarınızda yüklü olduğundan emin olun. Temel kurulumu yapmak için şu yönergeleri izleyin: [Visual Studio Code'u yükleyin](https://code.visualstudio.com/) Bu kursta Python'ı Visual Studio Code'da kullanacağınız için, Python geliştirme amacıyla Visual Studio Code'u [yapılandırma](https://docs.microsoft.com/learn/modules/python-install-vscode?WT.mc_id=academic-77952-leestott) konusundaki bilgilerinizi tazelemek isteyebilirsiniz.

   > Şu modül koleksiyonunu tamamlayarak Python konusunda deneyim kazanın: [Öğrenme modülleri](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Visual Studio Code ile Python kurulumu](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Bir video için yukarıdaki görsele tıklayın: VS Code içinde Python kullanımı.

3. **Scikit-learn'ü yükleyin**, şu yönergeleri izleyerek: [bu yönergeler](https://scikit-learn.org/stable/install.html). Python 3 kullandığınızdan emin olmanız gerektiği için sanal ortam kullanmanız önerilir. Bu kitaplığı bir M1 Mac'e yüklüyorsanız, yukarıda bağlantısı verilen sayfada özel yönergeler bulunduğunu unutmayın.

1. **Jupyter Notebook'u yükleyin**. Şunu [yüklemeniz gerekecek: Jupyter paketi](https://pypi.org/project/jupyter/).

## Makine öğrenimi geliştirme ortamınız

Şunu kullanacaksınız: **notebook'ları** Python kodunuzu geliştirmek ve makine öğrenimi modelleri oluşturmak için. Bu dosya türü, veri bilimcilerin sık kullandığı bir araçtır ve son ekinden ya da uzantısından tanınabilir `.ipynb`.

Notebook'lar, geliştiricinin hem kod yazmasına hem de kodun çevresine notlar ve belgeler eklemesine olanak tanıyan etkileşimli bir ortamdır; bu özellik deneysel veya araştırma odaklı projeler için oldukça kullanışlıdır.

[![Regresyon modelleri oluşturmaya başlamak için Jupyter Notebook'ları kurun - ML for beginners](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Bu alıştırmanın anlatıldığı kısa bir video için yukarıdaki görsele tıklayın.

### Alıştırma - bir notebook ile çalışın

Bu klasörde şu dosyayı bulacaksınız: _notebook.ipynb_.

1. Açın _notebook.ipynb_ Visual Studio Code'da.

   Python 3+ ile bir Jupyter sunucusu başlatılacak. Notebook'ta şu şekilde `run`kod parçaları bulunan bölümler göreceksiniz. Oynat düğmesine benzeyen simgeyi seçerek bir kod bloğunu çalıştırabilirsiniz.

1. Şunu seçin: `md` simgesini seçin ve biraz Markdown ekleyin; ardından şu metni yazın: **# Notebook'unuza hoş geldiniz**.

   Ardından biraz Python kodu ekleyin.

1. Şunu yazın: **print('hello notebook')** kod bloğuna.
1. Kodu çalıştırmak için oka tıklayın.

   Şu ifadenin yazdırıldığını görmelisiniz:

    ```output
    hello notebook
    ```

![Notebook açıkken VS Code](../../../../translated_images/tr/notebook.4a3ee31f396b8832.webp)

Notebook'u kendinize notlar ekleyerek belgelemek için kodunuzun arasına açıklamalar ekleyebilirsiniz.

✅ Bir web geliştiricinin çalışma ortamıyla bir veri bilimcinin çalışma ortamının ne kadar farklı olduğunu biraz düşünün.

## Scikit-learn ile çalışmaya başlayın

Python'ı yerel ortamınızda kurduğunuza ve Jupyter Notebook'ları kullanmaya alıştığınıza göre, şimdi Scikit-learn'ü de aynı şekilde tanıyalım (şöyle telaffuz edilir: `sci` gibi `science`). Scikit-learn, makine öğrenimi görevlerini gerçekleştirmenize yardımcı olacak [kapsamlı bir API](https://scikit-learn.org/stable/modules/classes.html#api-ref) sunar.

Resmî [web sitesine](https://scikit-learn.org/stable/getting_started.html)göre: “Scikit-learn, gözetimli ve gözetimsiz öğrenmeyi destekleyen açık kaynaklı bir makine öğrenimi kitaplığıdır. Ayrıca model uydurma, veri ön işleme, model seçimi ve değerlendirmesi için çeşitli araçların yanı sıra pek çok başka yardımcı araç da sunar.”

Bu kursta, makine öğrenimi modelleri oluşturmak ve “geleneksel makine öğrenimi” görevleri olarak adlandırdığımız işlemleri gerçekleştirmek için Scikit-learn'ü ve diğer araçları kullanacaksınız. Sinir ağlarını ve derin öğrenmeyi özellikle kapsam dışında bıraktık; çünkü bunlar yakında sunacağımız “Yapay Zekâya Giriş” müfredatında daha iyi ele alınacak.

Scikit-learn, modeller oluşturmayı ve bunları kullanım amacıyla değerlendirmeyi kolaylaştırır. Öncelikli olarak sayısal verilerle çalışmaya odaklanır ve öğrenme araçları olarak kullanılabilecek hazır veri kümeleri içerir. Ayrıca öğrencilerin deneyebileceği, önceden oluşturulmuş modeller de sunar. Hazır verileri yükleyip yerleşik bir tahmin edici kullanarak temel verilerle ilk Scikit-learn makine öğrenimi modelinizi oluşturma sürecini keşfedelim.

## Alıştırma - ilk Scikit-learn notebook'unuz

> Bu öğretici hazırlanırken şu örnekten esinlenilmiştir: [doğrusal regresyon örneği](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) Scikit-learn web sitesinde.


[![Python'da İlk Doğrusal Regresyon Projeniz - ML for beginners](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Bu alıştırmanın anlatıldığı kısa bir video için yukarıdaki görsele tıklayın.

Bu derse ait _notebook.ipynb_ dosyasındaki tüm hücreleri çöp kutusu simgesine tıklayarak temizleyin.

Bu bölümde, Scikit-learn'de öğrenme amacıyla yerleşik olarak bulunan, diyabetle ilgili küçük bir veri kümesiyle çalışacaksınız. Diyabet hastaları için bir tedaviyi test etmek istediğinizi düşünün. Makine öğrenimi modelleri, değişken bileşimlerine dayanarak hangi hastaların tedaviye daha iyi yanıt vereceğini belirlemenize yardımcı olabilir. Görselleştirildiğinde çok temel bir regresyon modeli bile, teorik klinik deneylerinizi düzenlemenize yardımcı olabilecek değişkenlerle ilgili bilgiler gösterebilir.

✅ Pek çok regresyon yöntemi vardır ve hangisini seçeceğiniz aradığınız yanıta bağlıdır. Belirli bir yaştaki bir kişinin olası boyunu tahmin etmek istiyorsanız, bir **sayısal değer**. bulmaya çalıştığınız için doğrusal regresyon kullanırsınız. Bir mutfak türünün vegan olup olmadığını öğrenmek istiyorsanız, bir **kategori ataması** arıyorsunuz demektir; bu nedenle lojistik regresyon kullanırsınız. Lojistik regresyon hakkında daha fazla bilgiyi ileride öğreneceksiniz. Verilere yöneltebileceğiniz bazı soruları ve bu yöntemlerden hangisinin daha uygun olacağını biraz düşünün.

Bu göreve başlayalım.

### Kitaplıkları içe aktarın

Bu görev için bazı kitaplıkları içe aktaracağız:

- **matplotlib**. Kullanışlı bir [grafik oluşturma aracıdır](https://matplotlib.org/) ve bunu bir çizgi grafiği oluşturmak için kullanacağız.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) Python'da sayısal verileri işlemek için kullanışlı bir kitaplıktır.
- **sklearn**. Bu, [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) kitaplığıdır.

Görevlerinizde yardımcı olacak bazı kitaplıkları içe aktarın.

1. Aşağıdaki kodu yazarak içe aktarma komutlarını ekleyin:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Yukarıda şunu içe aktarıyorsunuz: `matplotlib`, `numpy` ve şunu içe aktarıyorsunuz: `datasets`, `linear_model` ve `model_selection` şuradan `sklearn`. `model_selection` verileri eğitim ve test kümelerine ayırmak için kullanılır.

### Diyabet veri kümesi

Yerleşik [diyabet veri kümesi](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) diyabetle ilgili 442 veri örneği ve 10 özellik değişkeni içerir. Bunlardan bazıları şunlardır:

- age: yıl cinsinden yaş
- bmi: vücut kitle indeksi
- bp: ortalama kan basıncı
- s1 tc: T hücreleri (bir tür beyaz kan hücresi)

✅ Bu veri kümesinde, diyabet araştırmaları açısından önemli bir özellik değişkeni olarak “cinsiyet” kavramı yer alır. Pek çok tıbbi veri kümesinde bu tür ikili sınıflandırmalar bulunur. Bu tür kategorilerin nüfusun belirli kesimlerini tedavilerin dışında bırakabileceğini düşünün.

Şimdi X ve y verilerini yükleyin.

> 🎓 Unutmayın, bu gözetimli öğrenmedir ve adlandırılmış bir “y” hedef değişkenine ihtiyacımız var.

Yeni bir kod hücresinde, diyabet veri kümesini şu komutu çağırarak yükleyin: `load_diabetes()`. Girdi `return_X_y=True` şunu belirtir: `X` bir veri matrisi olacak ve `y` regresyon hedefi olacak.

1. Veri matrisinin şeklini ve ilk elemanını görüntülemek için birkaç print komutu ekleyin:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Yanıt olarak bir demet alırsınız. Yaptığınız işlem, demetin ilk iki değerini sırasıyla `X` ve `y` değişkenlerine atamaktır. Daha fazla bilgi edinin: [demetler hakkında](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Veri ile regresyon hedefi arasındaki ilişkiyi biraz düşünün. Doğrusal regresyon, X özellikleriyle y hedef değişkeni arasındaki ilişkileri tahmin eder. Belgelerde diyabet veri kümesinin [hedefini](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) bulabilir misiniz? Bu hedef göz önüne alındığında, veri kümesi neyi gösteriyor?

2. Ardından, veri kümesinin 3. sütununu seçerek grafiğe dökmek için bir bölümünü alın. Bunu, tüm satırları seçmek için `:` işlecini, ardından da 3. sütunu seçmek için (2)indeksini kullanarak yapabilirsiniz. Ayrıca çizim için gerektiği gibi veriyi 2B diziye dönüştürmek üzere `reshape(n_rows, n_columns)`kullanabilirsiniz. Parametrelerden biri -1 ise ilgili boyut otomatik olarak hesaplanır.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ İstediğiniz zaman, şeklini kontrol etmek için veriyi yazdırın.

3. Artık grafiğe dökülecek veriler hazır olduğuna göre, bu veri kümesindeki sayılar arasında mantıklı bir ayrım belirleme konusunda makinenin yardımcı olup olamayacağını görebilirsiniz. Bunu yapmak için hem veriyi (X) hem de hedefi (y) test ve eğitim kümelerine ayırmanız gerekir. Scikit-learn bunu yapmanın kolay bir yolunu sunar; test verinizi belirli bir noktadan bölebilirsiniz.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Artık modelinizi eğitmeye hazırsınız! Doğrusal regresyon modelini yükleyin ve X ve y eğitim kümelerinizi kullanarak şu komutla eğitin: `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` TensorFlow gibi pek çok makine öğrenimi kitaplığında göreceğiniz bir işlevdir

5. Ardından, şu işlevi kullanarak test verilerinden bir tahmin oluşturun: `predict()`. Bu, veri grupları arasına bir çizgi çizmek için kullanılacak

    ```python
    y_pred = model.predict(X_test)
    ```

6. Şimdi verileri bir grafikte gösterme zamanı. Matplotlib bu görev için çok kullanışlı bir araçtır. Tüm X ve y test verilerinin bir dağılım grafiğini oluşturun ve modelin veri grupları arasındaki en uygun yere bir çizgi çizmek için tahmini kullanın.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![diyabetle ilgili veri noktalarını gösteren bir dağılım grafiği](../../../../translated_images/tr/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Burada neler olduğunu biraz düşünün. Birçok küçük veri noktası arasından düz bir çizgi geçiyor; peki bu çizgi tam olarak ne yapıyor? Bu çizgiyi kullanarak, yeni ve görülmemiş bir veri noktasının grafiğin y eksenine göre nereye yerleşeceğini nasıl tahmin edebileceğinizi görebiliyor musunuz? Bu modelin pratik kullanımını kendi sözcüklerinizle ifade etmeye çalışın.

Tebrikler, ilk doğrusal regresyon modelinizi oluşturdunuz, modelle bir tahmin yaptınız ve bunu bir grafikte gösterdiniz!

---
## 🚀Meydan okuma

Bu veri kümesinden farklı bir değişkeni grafiğe dökün. İpucu: şu satırı düzenleyin: `X = X[:,2]`. Bu veri kümesinin hedefi göz önüne alındığında, diyabetin bir hastalık olarak ilerleyişi hakkında neler keşfedebilirsiniz?
## [Ders sonrası test](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Gözden Geçirme ve Bireysel Çalışma

Bu öğreticide tek değişkenli veya çoklu doğrusal regresyon yerine basit doğrusal regresyon kullandınız. Bu yöntemler arasındaki farkları biraz okuyun veya [bu videoya göz atın](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Regresyon kavramı hakkında daha fazla bilgi edinin ve bu teknikle ne tür soruların yanıtlanabileceğini düşünün. Bu [eğitimi](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) anlayışınızı derinleştirmek için.

## Ödev

[Farklı bir veri kümesi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->