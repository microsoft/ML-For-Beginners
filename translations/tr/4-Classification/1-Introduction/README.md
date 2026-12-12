# Sınıflandırmaya giriş

Bu dört derste, klasik makine öğrenmesinin temel odak noktalarından birini keşfedeceksiniz: _sınıflandırma_. Asya ve Hindistan'ın birbirinden harika mutfaklarına ait bir veri kümesiyle çeşitli sınıflandırma algoritmalarını kullanmayı adım adım inceleyeceğiz. Umarız acıkmışsınızdır!

![bir tutam!](../../../../translated_images/tr/pinch.1b035ec9ba7e0d40.webp)

> Bu derslerde pan-Asya mutfaklarını kutlayın! Görsel: [Jen Looper](https://twitter.com/jenlooper)

Sınıflandırma, bir [denetimli öğrenme](https://wikipedia.org/wiki/Supervised_learning) biçimidir ve regresyon teknikleriyle pek çok ortak yönü vardır. Makine öğrenmesi, veri kümelerini kullanarak değerleri veya nesneleri adlarıyla tahmin etmekle ilgiliyse, sınıflandırma genellikle iki gruba ayrılır: _ikili sınıflandırma_ ve _çok sınıflı sınıflandırma_.

[![Sınıflandırmaya giriş](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Video için yukarıdaki görsele tıklayın: MIT'den John Guttag sınıflandırmayı tanıtıyor

Unutmayın:

- **Doğrusal regresyon** değişkenler arasındaki ilişkileri tahmin etmenize ve yeni bir veri noktasının bu doğruya göre nerede yer alacağına dair doğru tahminlerde bulunmanıza yardımcı oldu. Örneğin, _bir balkabağının eylülde mi yoksa aralıkta mı hangi fiyatta olacağını_, tahmin edebilirdiniz.
- **Lojistik regresyon** “ikili kategorileri” keşfetmenize yardımcı oldu: Bu fiyat noktasında, _bu balkabağı turuncu mu, değil mi_?

Sınıflandırma, bir veri noktasının etiketini veya sınıfını belirlemenin başka yollarını bulmak için çeşitli algoritmalardan yararlanır. Bir grup malzemeyi gözlemleyerek geldiği mutfağı belirleyip belirleyemeyeceğimizi görmek için bu mutfak verileriyle çalışalım.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Bu ders R dilinde kullanılabilir!!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Giriş

Sınıflandırma, makine öğrenmesi araştırmacısının ve veri bilimcisinin temel uğraşlarından biridir. İkili bir değerin temel sınıflandırılmasından (“bu e-posta istenmeyen posta mı, değil mi?”)bilgisayarlı görü kullanılarak yapılan karmaşık görüntü sınıflandırma ve bölümlemeye kadar, verileri sınıflara ayırabilmek ve onlara sorular sorabilmek her zaman yararlıdır.

Süreci daha bilimsel bir biçimde ifade etmek gerekirse, sınıflandırma yönteminiz girdi değişkenleri ile çıktı değişkenleri arasındaki ilişkiyi eşlemenizi sağlayan bir tahmin modeli oluşturur.

![ikili ve çok sınıflı sınıflandırma](../../../../translated_images/tr/binary-multiclass.b56d0c86c81105a6.webp)

> Sınıflandırma algoritmalarının ele aldığı ikili ve çok sınıflı problemler. İnfografik: [Jen Looper](https://twitter.com/jenlooper)

Verilerimizi temizlemeye, görselleştirmeye ve makine öğrenmesi görevlerimiz için hazırlamaya başlamadan önce, makine öğrenmesinin verileri sınıflandırmak için kullanılabileceği çeşitli yolları biraz öğrenelim.

Kökeni [istatistik](https://wikipedia.org/wiki/Statistical_classification)alanına dayanan klasik makine öğrenmesiyle sınıflandırma; `smoker`, `weight`gibi özellikleri ve `age` belirlemek için kullanır _X hastalığına yakalanma olasılığını_. Daha önce yaptığınız regresyon alıştırmalarına benzer bir denetimli öğrenme tekniği olan bu yöntemde verileriniz etiketlidir ve makine öğrenmesi algoritmaları, veri kümesinin etiketlerini kullanarak sınıfları sınıflandırır ve tahmin eder (ya da “özelliklerini”) ve bunları bir gruba veya sonuca atar.

✅ Mutfaklarla ilgili bir veri kümesini gözünüzde canlandırın. Çok sınıflı bir model hangi soruyu yanıtlayabilir? İkili bir model hangi soruyu yanıtlayabilir? Belirli bir mutfakta çemen otu kullanılıp kullanılmayacağını belirlemek isteseydiniz ne olurdu? Yıldız anason, enginar, karnabahar ve yaban turpu dolu bir market poşeti verildiğinde, tipik bir Hint yemeği yapılıp yapılamayacağını görmek isteseydiniz ne olurdu?

[![Çılgın gizem sepetleri](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Video için yukarıdaki görsele tıklayın. “Chopped” adlı programın temel fikri, aşçıların rastgele seçilmiş malzemelerden bir yemek hazırlamak zorunda olduğu “gizem sepeti”dir. Elbette bir makine öğrenmesi modeli yardımcı olabilirdi!

## Merhaba, “sınıflandırıcı”

Bu mutfak veri kümesiyle ilgili sormak istediğimiz soru aslında bir **çok sınıflı soru**, çünkü üzerinde çalışabileceğimiz birkaç olası ulusal mutfak var. Bir grup malzeme verildiğinde, veriler bu çok sayıdaki sınıftan hangisine uyar?

Scikit-learn, çözmek istediğiniz problemin türüne bağlı olarak verileri sınıflandırmak için kullanabileceğiniz çeşitli algoritmalar sunar. Sonraki iki derste bu algoritmalardan birkaçını öğreneceksiniz.

## Alıştırma - verilerinizi temizleme ve dengeleme

Bu projeye başlamadan önce yapılması gereken ilk iş, verilerinizi temizlemek ve nasıl **dengeleyebileceğinizi** keşfetmektir. Bu klasörün kökündeki boş _notebook.ipynb_ dosyasıyla başlayın.

Yüklemeniz gereken ilk şey [imblearn](https://imbalanced-learn.org/stable/)paketidir. Bu, verileri daha iyi dengelemenizi sağlayan bir Scikit-learn paketidir (bu görev hakkında birazdan daha fazla bilgi edineceksiniz).

1. Yüklemek için `imblearn`şunu çalıştırın `pip install`örneğin:

    ```python
    pip install imblearn
    ```

1. Verilerinizi içe aktarıp görselleştirmek için ihtiyacınız olan paketleri içe aktarın; ayrıca şunu da içe aktarın: `SMOTE` şuradan `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Artık verileri okuyup içe aktarmaya hazırsınız.

1. Sıradaki görev verileri içe aktarmak:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Şunu kullanarak `read_csv()` csv dosyasının içeriğini okuyacak _cusines.csv_ ve bunu şu değişkene yerleştirecek `df`.

1. Verilerin şeklini kontrol edin:

    ```python
    df.head()
    ```

   İlk beş satır şöyle görünüyor:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Şunu çağırarak bu veriler hakkında bilgi alın: `info()`:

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

## Alıştırma - mutfaklar hakkında bilgi edinme

Şimdi işler daha ilginç hâle geliyor. Her mutfağa göre verilerin dağılımını keşfedelim 

1. Şunu çağırarak verileri çubuk grafik olarak çizin: `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![mutfak verilerinin dağılımı](../../../../translated_images/tr/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Her mutfak için ne kadar veri bulunduğunu öğrenip yazdırın:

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

Artık verileri daha derinlemesine inceleyebilir ve her mutfağın tipik malzemelerinin neler olduğunu öğrenebilirsiniz. Mutfaklar arasında karışıklığa yol açan tekrarlayan verileri temizlemelisiniz; bu yüzden bu sorun hakkında bilgi edinelim.

1. Bir işlev oluşturun `create_ingredient()` Python'da malzemeler için bir veri çerçevesi oluşturun. Bu işlev, işe yaramayan bir sütunu kaldırarak başlayacak ve malzemeleri sayımlarına göre sıralayacak:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Artık bu işlevi kullanarak mutfaklara göre en popüler on malzeme hakkında fikir edinebilirsiniz.

1. Şunu çağırın `create_ingredient()` ve şunu çağırarak grafiğini çizin: `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![Tayland mutfağı](../../../../translated_images/tr/thai.0269dbab2e78bd38.webp)

1. Japon mutfağı verileri için de aynısını yapın:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![Japon mutfağı](../../../../translated_images/tr/japanese.30260486f2a05c46.webp)

1. Şimdi Çin mutfağının malzemelerine bakalım:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![Çin mutfağı](../../../../translated_images/tr/chinese.e62cafa5309f111a.webp)

1. Hint mutfağının malzemelerini grafik olarak çizin:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![Hint mutfağı](../../../../translated_images/tr/indian.2c4292002af1a1f9.webp)

1. Son olarak Kore mutfağının grafiğini çizin:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![Kore mutfağı](../../../../translated_images/tr/korean.4a4f0274f3d9805a.webp)

1. Şimdi, farklı mutfaklar arasında karışıklığa yol açan en yaygın malzemeleri şu komutu çağırarak kaldırın: `drop()`: 

   Herkes pirinci, sarımsağı ve zencefili sever!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Veri kümesini dengeleme

Artık verileri temizlediğinize göre, [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) yöntemini ("Synthetic Minority Over-sampling Technique" — sentetik azınlık sınıfı aşırı örnekleme tekniği) kullanarak verileri dengeleyin.

Bu yalnızca bir gösterimdir: temizlenmiş, özgün verileri kaydedeceğiz; bu sentetik örnekleri değil. Sonraki derslerde önce verileri bölün ve SMOTE'u yalnızca eğitim kümesine uygulayın. Bölmeden önce yeniden örnekleme yapmak, eğitim ve test örnekleri arasında bilgi sızıntısına yol açar ve değerlendirme puanlarını olduğundan yüksek gösterebilir. Test kümesi yalnızca doğal sınıf dağılımlarındaki özgün örnekleri içermelidir. Çapraz doğrulama için bir `imblearn` işlem hattı kullanın; böylece SMOTE yalnızca her eğitim katlamasının içinde çalışır.

1. Şunu çağırın `fit_resample()`bu strateji enterpolasyon yoluyla yeni örnekler oluşturur.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Verilerinizi dengeleyerek sınıflandırma yaparken daha iyi sonuçlar elde edersiniz. İkili sınıflandırmayı düşünün. Verilerinizin çoğu tek bir sınıfa aitse, makine öğrenmesi modeli sırf o sınıfa ait daha fazla veri olduğu için bu sınıfı daha sık tahmin eder. Verileri dengelemek, çarpık dağılımlı verileri ele alıp bu dengesizliği gidermeye yardımcı olur. 

1. Artık her malzemeye ait etiketlerin sayılarını kontrol edebilirsiniz:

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

    Veriler güzelce temizlenmiş, dengelenmiş ve çok lezzetli! 

1. Son adım, özgün etiketleri ve temizlenmiş özellikleri birleştirerek dengesiz verileri ilerideki dersler için korumaktır:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Şunu kullanarak verilere bir kez daha göz atabilirsiniz: `cleaned_df.head()` ve `cleaned_df.info()`. İlerideki derslerde kullanmak üzere bu verilerin bir kopyasını kaydedin:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Bu yeni CSV dosyasını artık data klasörünün kökünde bulabilirsiniz.

---

## 🚀Meydan okuma

Bu müfredatta ilgi çekici birkaç veri kümesi var. Şu `data` klasörleri inceleyin ve ikili ya da çok sınıflı sınıflandırmaya uygun veri kümeleri içerip içermediklerine bakın. Bu veri kümeleri hakkında hangi soruları sorardınız?

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Gözden geçirme ve bireysel çalışma

SMOTE API'sini keşfedin. Hangi kullanım durumlarında en iyi sonucu verir? Hangi sorunları çözer?

## Ödev 

[Sınıflandırma yöntemlerini keşfedin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->