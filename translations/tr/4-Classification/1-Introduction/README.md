# Sınıflandırmaya giriş

Bu dört derste, klasik makine öğrenmesinin temel odaklarından birini keşfedeceksiniz: _sınıflandırma_. Asya ve Hindistan'ın tüm o harika mutfaklarına ait bir veri kümesiyle çeşitli sınıflandırma algoritmalarını kullanmayı adım adım inceleyeceğiz. Umarız acıkmışsınızdır!

![bir tutam!](../../../../translated_images/tr/pinch.1b035ec9ba7e0d40.webp)

> Bu derslerde Pan-Asya mutfaklarını kutlayın! Görsel: [Jen Looper](https://twitter.com/jenlooper)

Sınıflandırma, [denetimli öğrenmenin](https://wikipedia.org/wiki/Supervised_learning) regresyon teknikleriyle pek çok ortak yönü bulunan bir biçimidir. Makine öğrenmesi, veri kümelerini kullanarak değerleri veya nesnelerin adlarını tahmin etmekle ilgiliyse, sınıflandırma genellikle iki gruba ayrılır: _ikili sınıflandırma_ ve _çok sınıflı sınıflandırma_.

[![Sınıflandırmaya giriş](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Video için yukarıdaki görsele tıklayın: MIT'den John Guttag sınıflandırmayı tanıtıyor

Unutmayın:

- **Doğrusal regresyon** değişkenler arasındaki ilişkileri tahmin etmenize ve yeni bir veri noktasının bu doğruya göre nerede yer alacağını doğru biçimde öngörmenize yardımcı oldu. Örneğin, _bir balkabağının eylül ayında mı yoksa aralık ayında mı ne kadara mal olacağını_, tahmin edebilirdiniz.
- **Lojistik regresyon** “ikili kategorileri” keşfetmenize yardımcı oldu: Bu fiyat noktasında, _bu balkabağı turuncu mu, değil mi_?

Sınıflandırma, bir veri noktasının etiketini veya sınıfını belirlemenin farklı yollarını bulmak için çeşitli algoritmalar kullanır. Bir grup malzemeye bakarak hangi mutfaktan geldiğini belirleyip belirleyemeyeceğimizi görmek için bu mutfak verileriyle çalışalım.

## [Ders öncesi testi](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Bu ders R dilinde de mevcuttur!!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Giriş

Sınıflandırma, makine öğrenmesi araştırmacılarının ve veri bilimcilerinin temel çalışmalarından biridir. İkili bir değeri temel düzeyde sınıflandırmaktan (“Bu e-posta istenmeyen posta mı, değil mi?”)bilgisayarlı görü kullanarak karmaşık görüntü sınıflandırma ve bölümlemeye kadar, verileri sınıflara ayırabilmek ve onlarla ilgili sorular sorabilmek her zaman yararlıdır.

Süreci daha bilimsel bir dille ifade edecek olursak, sınıflandırma yönteminiz girdi değişkenleriyle çıktı değişkenleri arasındaki ilişkiyi eşlemenizi sağlayan bir tahmin modeli oluşturur.

![ikili ve çok sınıflı sınıflandırma](../../../../translated_images/tr/binary-multiclass.b56d0c86c81105a6.webp)

> Sınıflandırma algoritmalarının ele aldığı ikili ve çok sınıflı problemler. Bilgi grafiği: [Jen Looper](https://twitter.com/jenlooper)

Verilerimizi temizleme, görselleştirme ve makine öğrenmesi görevlerimiz için hazırlama sürecine başlamadan önce, makine öğrenmesinin verileri sınıflandırmak için nasıl kullanılabileceğine göz atalım.

İstatistikten [istatistik](https://wikipedia.org/wiki/Statistical_classification)türetilen klasik makine öğrenmesiyle yapılan sınıflandırmada, örneğin şu özellikler kullanılır: `smoker`, `weight`ve `age` belirlemek için _X hastalığına yakalanma olasılığı_. Daha önce yaptığınız regresyon alıştırmalarına benzer bir denetimli öğrenme tekniği olan bu yöntemde verileriniz etiketlenir ve makine öğrenmesi algoritmaları bu etiketleri kullanarak sınıfları sınıflandırıp tahmin eder (veya “özelliklerini”) ve bunları bir gruba ya da sonuca atar.

✅ Mutfaklarla ilgili bir veri kümesi hayal edin. Çok sınıflı bir model hangi soruları yanıtlayabilir? İkili bir model hangi soruları yanıtlayabilir? Belirli bir mutfağın çemen otu kullanma olasılığını belirlemek isteseydiniz ne olurdu? İçinde yıldız anason, enginar, karnabahar ve yaban turpu bulunan bir market poşeti hediye edildiğinde, bunlarla tipik bir Hint yemeği yapılıp yapılamayacağını görmek isteseydiniz ne olurdu?

[![Çılgın gizem sepetleri](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Video için yukarıdaki görsele tıklayın. “Chopped” adlı programın tüm fikri, şeflerin rastgele seçilmiş malzemelerle bir yemek hazırlamak zorunda kaldıkları “gizem sepeti” üzerine kuruludur. Elbette bir makine öğrenmesi modeli yardımcı olabilirdi!

## Merhaba, “sınıflandırıcı”

Bu mutfak veri kümesiyle ilgili sormak istediğimiz soru aslında bir **çok sınıflı soru**, çünkü üzerinde çalışabileceğimiz birkaç farklı ulusal mutfak var. Bir grup malzeme verildiğinde, bu birçok sınıftan hangisine ait olur?

Scikit-learn, çözmek istediğiniz problemin türüne bağlı olarak verileri sınıflandırmak için kullanabileceğiniz birçok farklı algoritma sunar. Sonraki iki derste bu algoritmalardan birkaçını öğreneceksiniz.

## Alıştırma - verilerinizi temizleyin ve dengeleyin

Bu projeye başlamadan önce yapılması gereken ilk iş, verilerinizi temizlemek ve nasıl **dengeleyebileceğinizi** öğrenmektir. Bu klasörün kök dizinindeki boş _notebook.ipynb_ dosyasıyla başlayın.

Yüklemeniz gereken ilk şey [imblearn](https://imbalanced-learn.org/stable/). Bu, verileri daha iyi dengelemenizi sağlayacak bir Scikit-learn paketidir (bu görev hakkında birazdan daha fazla bilgi edineceksiniz).

1. Yüklemek için `imblearn`, şunu çalıştırın `pip install`:

    ```python
    pip install imblearn
    ```

1. Verilerinizi içe aktarmak ve görselleştirmek için gereken paketleri içe aktarın; ayrıca şunu da içe aktarın `SMOTE` şuradan `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Artık verileri okumaya ve içe aktarmaya hazırsınız.

1. Sıradaki görev verileri içe aktarmak:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Şunu kullanarak `read_csv()` csv dosyasının içeriğini okuyacak _cusines.csv_ ve bunu şu değişkene atayacak `df`.

1. Verilerin şeklini kontrol edin:

    ```python
    df.head()
    ```

   İlk beş satır şöyle görünür:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Şunu çağırarak bu veriler hakkında bilgi alın `info()`:

    ```python
    df.info()
    ```

    Çıktınız şöyle görünür:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Alıştırma - mutfakları öğrenme

Şimdi işler ilginçleşmeye başlıyor. Her mutfak için verilerin dağılımını keşfedelim 

1. Verileri çubuk grafik olarak çizmek için şunu çağırın `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![mutfak verilerinin dağılımı](../../../../translated_images/tr/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Her mutfak için ne kadar veri bulunduğunu öğrenin ve yazdırın:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    çıktı şöyle görünür:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Malzemeleri keşfetme

Artık verileri daha derinlemesine inceleyebilir ve her mutfağa özgü malzemelerin neler olduğunu öğrenebilirsiniz. Mutfaklar arasında karışıklığa neden olan tekrarlayan verileri temizlemelisiniz; bu nedenle şimdi bu sorunu inceleyelim.

1. Bir fonksiyon oluşturun `create_ingredient()` Python'da malzeme veri çerçevesi oluşturmak için. Bu fonksiyon, işe yarar olmayan bir sütunu kaldırarak başlayacak ve malzemeleri sayılarına göre sıralayacak:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Artık bu fonksiyonu kullanarak her mutfaktaki en popüler on malzeme hakkında fikir edinebilirsiniz.

1. Şunu çağırın `create_ingredient()` ve şunu çağırarak grafiğini çizin `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![Tayland](../../../../translated_images/tr/thai.0269dbab2e78bd38.webp)

1. Japonya verileri için de aynısını yapın:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![Japonya](../../../../translated_images/tr/japanese.30260486f2a05c46.webp)

1. Şimdi Çin malzemelerine bakalım:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![Çin](../../../../translated_images/tr/chinese.e62cafa5309f111a.webp)

1. Hint malzemelerinin grafiğini çizin:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![Hindistan](../../../../translated_images/tr/indian.2c4292002af1a1f9.webp)

1. Son olarak, Kore malzemelerinin grafiğini çizin:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![Kore](../../../../translated_images/tr/korean.4a4f0274f3d9805a.webp)

1. Şimdi, farklı mutfaklar arasında karışıklığa yol açan en yaygın malzemeleri şunu çağırarak kaldırın `drop()`: 

   Herkes pirinci, sarımsağı ve zencefili sever!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Veri kümesini dengeleyin

Artık verileri temizlediğinize göre, dengelemek için [SMOTE'u](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) - “Sentetik Azınlık Aşırı Örnekleme Tekniği”ni - kullanın.

Bu yalnızca bir gösterimdir: Bu sentetik örnekleri değil, temizlenmiş özgün verileri kaydedeceğiz. Sonraki derslerde önce verileri bölün ve SMOTE'u yalnızca eğitim kümesine uygulayın. Bölmeden önce yeniden örnekleme yapmak, eğitim ve test örnekleri arasında bilgi sızıntısına neden olur ve değerlendirme puanlarını yapay olarak yükseltebilir. Test kümesi yalnızca özgün örnekleri, doğal sınıf dağılımlarıyla içermelidir. Çapraz doğrulama için bir `imblearn` ardışık düzen kullanın; böylece SMOTE yalnızca her eğitim katının içinde çalışır.

1. Şunu çağırın `fit_resample()`, bu strateji enterpolasyon yoluyla yeni örnekler oluşturur.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Verilerinizi dengeleyerek sınıflandırma sırasında daha iyi sonuçlar elde edersiniz. İkili sınıflandırmayı düşünün. Verilerinizin çoğu tek bir sınıfa aitse, makine öğrenmesi modeli o sınıf için daha fazla veri bulunduğundan, daha sık o sınıfı tahmin edecektir. Verileri dengelemek, çarpık dağılımları düzeltmeye ve bu dengesizliği gidermeye yardımcı olur. 

1. Artık malzeme başına etiket sayılarını kontrol edebilirsiniz:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Çıktınız şöyle görünür:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Veriler güzelce temizlenmiş ve dengelenmiş; üstelik çok lezzetli! 

1. Son adım, özgün etiketleri ve temizlenmiş özellikleri birleştirerek gelecekteki derslerde kullanmak üzere verileri dengesiz hâliyle korumaktır:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Şunu kullanarak verilere bir kez daha göz atabilirsiniz `cleaned_df.head()` ve `cleaned_df.info()`. Bu verilerin bir kopyasını ilerideki derslerde kullanmak üzere kaydedin:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Bu yeni CSV dosyasını artık data klasörünün kök dizininde bulabilirsiniz.

---

## 🚀Meydan okuma

Bu müfredatta ilgi çekici birkaç veri kümesi bulunuyor. İçinde ikili veya çok sınıflı sınıflandırmaya uygun veri kümeleri olup olmadığını görmek için `data` klasörlerini inceleyin. Bu veri kümesiyle ilgili hangi soruları sorardınız?

## [Ders sonrası testi](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Gözden geçirme ve bireysel çalışma

SMOTE'un API'sini inceleyin. En çok hangi kullanım durumları için uygundur? Hangi sorunları çözer?

## Ödev 

[Sınıflandırma yöntemlerini keşfedin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->