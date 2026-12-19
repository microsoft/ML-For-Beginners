# Kategorileri tahmin etmek için lojistik regresyon

![Lojistik ve doğrusal regresyon infografiği](../../../../translated_images/tr/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Ders öncesi testi](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Bu ders R dilinde de sunulmaktadır!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Giriş

Regresyon konusundaki bu son derste, temel _klasik_ makine öğrenimi tekniklerinden biri olan Lojistik Regresyon'a göz atacağız. İkili kategorilerdeki örüntüleri keşfedip tahminlerde bulunmak için bu tekniği kullanabilirsiniz. Bu şeker çikolatalı mı, değil mi? Bu hastalık bulaşıcı mı, değil mi? Bu müşteri bu ürünü seçer mi, seçmez mi? 

Bu derste şunları öğreneceksiniz:

- Veri görselleştirme için yeni bir kütüphane
- Lojistik regresyon teknikleri

Bu regresyon türüyle çalışmayı daha iyi anlamak için bu [Öğrenme modülünü inceleyin](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Ön koşul

Kabak verileriyle çalıştığımız için artık verileri, üzerinde çalışabileceğimiz ikili bir kategori olduğunu anlayacak kadar tanıyoruz: `Color`.

Şimdi, bazı değişkenler verildiğinde _belirli bir kabağın hangi renkte olabileceğini_ (tahmin eden bir lojistik regresyon modeli oluşturalım (turuncu 🎃 ya da beyaz 👻).).

> Regresyon konulu bir ders grubunda neden ikili sınıflandırmadan söz ediyoruz? Yalnızca dilsel kolaylık açısından; çünkü lojistik regresyon [aslında bir sınıflandırma yöntemidir](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), ancak doğrusal temellidir. Bir sonraki ders grubunda verileri sınıflandırmanın diğer yollarını öğrenin.

## Soruyu tanımlayın

Amacımız için bunu ikili bir seçenek olarak ifade edeceğiz: “Beyaz” veya “Beyaz Değil”. Veri kümemizde “çizgili” diye bir kategori de var ancak çok az örneği bulunduğundan bunu kullanmayacağız. Zaten veri kümesindeki null değerleri kaldırdığımızda bu kategori de ortadan kalkıyor.

> 🎃 Eğlenceli bilgi: Beyaz kabaklara bazen “hayalet” kabak da deriz. Oyulmaları pek kolay değildir; bu yüzden turuncu olanlar kadar popüler değillerdir ama havalı görünürler! Dolayısıyla sorumuzu şöyle de yeniden ifade edebiliriz: “Hayalet” veya “Hayalet Değil”. 👻

## Lojistik regresyon hakkında

Lojistik regresyon, daha önce öğrendiğiniz doğrusal regresyondan birkaç önemli açıdan farklıdır.

[![Yeni başlayanlar için makine öğrenimi - Makine Öğrenimi Sınıflandırması için Lojistik Regresyonu Anlamak](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Lojistik regresyona dair kısa bir video özeti için yukarıdaki görsele tıklayın.

### İkili sınıflandırma

Lojistik regresyon, doğrusal regresyonla aynı özellikleri sunmaz. İlki, ikili bir kategori hakkında tahminde bulunur (“beyaz veya beyaz değil”) oysa ikincisi sürekli değerleri tahmin edebilir; örneğin kabağın menşei ve hasat zamanı verildiğinde, _fiyatının ne kadar artacağını_.

![Kabak sınıflandırma modeli](../../../../translated_images/tr/pumpkin-classifier.562771f104ad5436.webp)
> İnfografik: [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Diğer sınıflandırmalar

Çok terimli ve sıralı regresyon da dahil olmak üzere başka lojistik regresyon türleri vardır:

- **Çok terimli**, birden fazla kategori içeren türdür: “Turuncu, Beyaz ve Çizgili”.
- **Sıralı**, sıralı kategorilerle çalışır. Kabaklarımızı sınırlı sayıda boyuta göre sıraladığımız gibi, sonuçlarımızı mantıksal olarak sıralamak istediğimizde kullanışlıdır (mini,sm,med,lg,xl,xxl).

![Çok terimli ve sıralı regresyon](../../../../translated_images/tr/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Değişkenlerin birbiriyle korelasyonlu olması GEREKMEZ

Doğrusal regresyonun korelasyonu daha yüksek değişkenlerle daha iyi çalıştığını hatırlıyor musunuz? Lojistik regresyonda durum tam tersidir; değişkenlerin birbiriyle uyumlu olması gerekmez. Korelasyonları nispeten zayıf olan bu veriler için bu işe yarar.

### Çok miktarda temiz veriye ihtiyacınız var

Daha fazla veri kullanırsanız lojistik regresyon daha doğru sonuçlar verir. Küçük veri kümemiz bu görev için ideal değil, bunu aklınızda bulundurun.

[![Yeni başlayanlar için makine öğrenimi - Lojistik Regresyon için Veri Analizi ve Hazırlama](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Doğrusal regresyon için veri hazırlamaya dair kısa bir video özeti için yukarıdaki görsele tıklayın

✅ Lojistik regresyona uygun veri türlerini düşünün

## Alıştırma - verileri düzenleme

Öncelikle null değerleri kaldırıp yalnızca bazı sütunları seçerek verileri biraz temizleyin:

1. Aşağıdaki kodu ekleyin:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Yeni veri çerçevenize her zaman göz atabilirsiniz:

    ```python
    pumpkins.info
    ```

### Görselleştirme - kategorik grafik

Artık [başlangıç not defterini](./notebook.ipynb) kabak verileriyle yeniden yüklediniz ve birkaç değişken içeren bir veri kümesini koruyacak şekilde temizlediniz; bunlardan biri `Color`. Not defterindeki veri çerçevesini farklı bir kütüphane kullanarak görselleştirelim: [Seaborn](https://seaborn.pydata.org/index.html), daha önce kullandığımız Matplotlib üzerine kuruludur. 

Seaborn, verilerinizi görselleştirmek için bazı kullanışlı yöntemler sunar. Örneğin, kategorik bir grafikte her bir `Variety` ve `Color` için veri dağılımlarını karşılaştırabilirsiniz.

1. Böyle bir grafik oluşturmak için `catplot` işlevini kabak verilerimizle kullanın `pumpkins`ve her kabak kategorisi için bir renk eşlemesi belirtin (turuncu veya beyaz):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Görselleştirilmiş verilerden oluşan bir ızgara](../../../../translated_images/tr/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Veri ön işleme: özellik ve etiket kodlama
Kabak veri kümemizdeki tüm sütunlar metin değerleri içeriyor. Kategorik veriler insanlar için sezgiseldir ancak makineler için değildir. Makine öğrenimi algoritmaları sayılarla iyi çalışır. Bu nedenle kodlama, veri ön işleme aşamasında çok önemli bir adımdır; kategorik verileri hiçbir bilgiyi kaybetmeden sayısal verilere dönüştürmemizi sağlar. İyi kodlama, iyi bir model oluşturmaya yardımcı olur.

Özellik kodlama için iki ana kodlayıcı türü vardır:

1. Sıralı kodlayıcı: Verilerinin mantıksal bir sıralamayı izlediği kategorik değişkenler olan sıralı değişkenler için uygundur; örneğin veri kümemizdeki `Item Size` sütunu. Her kategorinin sütundaki sırasını gösteren bir sayıyla temsil edildiği bir eşleme oluşturur.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorik kodlayıcı: Verileri mantıksal bir sıralamayı izlemeyen kategorik değişkenler olan nominal değişkenler için uygundur; örneğin veri kümemizdeki `Item Size` dışındaki tüm özellikler. Bu, one-hot kodlamadır; yani her kategori ikili bir sütunla temsil edilir: kodlanmış değişken, kabak söz konusu Variety kategorisine aitse 1, değilse 0 değerini alır.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Ardından, `ColumnTransformer` birden fazla kodlayıcıyı tek bir adımda birleştirmek ve uygun sütunlara uygulamak için kullanılır.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Öte yandan, etiketi kodlamak için scikit-learn'deki `LabelEncoder` sınıfını kullanırız. Bu yardımcı sınıf, etiketleri yalnızca 0 ile n_classes-1 (arasındaki değerleri içerecek şekilde normalleştirir; burada 0 ve 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Özellikleri ve etiketi kodladıktan sonra bunları yeni bir veri çerçevesinde birleştirebiliriz `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ İçin sıralı kodlayıcı kullanmanın avantajları nelerdir? `Item Size` sütunu?

### Değişkenler arasındaki ilişkileri inceleyin

Artık verilerimizi ön işledik. Modelin, özellikler verildiğinde etiketi ne kadar iyi tahmin edebileceği hakkında fikir edinmek için özelliklerle etiket arasındaki ilişkileri inceleyebiliriz.
Bu tür bir analizi yapmanın en iyi yolu verileri grafiğe dökmektir. İlişkileri görselleştirmek için yine Seaborn'un `catplot` işlevini kullanarak `Item Size`,  `Variety` ve `Color` değişkenlerini kategorik bir grafikte göstereceğiz. Verileri daha iyi çizebilmek için kodlanmış `Item Size` sütununu ve kodlanmamış `Variety` sütununu kullanacağız.

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Görselleştirilmiş verilerin catplot grafiği](../../../../translated_images/tr/pumpkins_catplot_2.87a354447880b388.webp)

### Swarm grafiği kullanın

Color ikili bir kategori olduğundan (Beyaz veya Değil), görselleştirmek için [özel bir yaklaşım](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) gerektirir. Bu kategorinin diğer değişkenlerle ilişkisini görselleştirmenin başka yolları da vardır. 

Değişkenleri Seaborn grafikleriyle yan yana görselleştirebilirsiniz.

1. Değerlerin dağılımını göstermek için bir “swarm” grafiği deneyin:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Görselleştirilmiş verilerden oluşan bir swarm grafiği](../../../../translated_images/tr/swarm_2.efeacfca536c2b57.webp)

**Dikkat**: seaborn, bir swarm grafiğinde bu kadar çok veri noktasını gösteremediği için yukarıdaki kod bir uyarı oluşturabilir. Olası bir çözüm, “size” parametresini kullanarak işaretçi boyutunu küçültmektir. Ancak bunun grafiğin okunabilirliğini etkilediğini unutmayın.


> **🧮 Matematiği Göster**
>
> Lojistik regresyon, [sigmoid fonksiyonlarını](https://wikipedia.org/wiki/Sigmoid_function)kullanarak “en çok olabilirlik” kavramına dayanır. Grafikteki bir “Sigmoid Fonksiyonu” S harfine benzer. Bir değer alır ve bunu 0 ile 1 arasında bir değere eşler. Eğrisi “lojistik eğri” olarak da adlandırılır. Formülü şöyledir:
>
> ![lojistik fonksiyon](../../../../translated_images/tr/sigmoid.8b7ba9d095c789cf.webp)
>
> Sigmoid fonksiyonunun orta noktası x'in 0 noktasında bulunur; L eğrinin en yüksek değerini, k ise eğrinin dikliğini gösterir. Fonksiyonun sonucu 0,5'ten büyükse söz konusu etikete ikili seçenekteki “1” sınıfı atanır. Değilse “0” olarak sınıflandırılır.

## Modelinizi oluşturun

Bu ikili sınıflandırmayı bulacak bir model oluşturmak, Scikit-learn'de şaşırtıcı derecede kolaydır.

[![Yeni başlayanlar için makine öğrenimi - Verileri sınıflandırmak için Lojistik Regresyon](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Doğrusal regresyon modeli oluşturmaya dair kısa bir video özeti için yukarıdaki görsele tıklayın

1. Sınıflandırma modelinizde kullanmak istediğiniz değişkenleri seçin ve eğitim ile test kümelerini bölmek için `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Artık modelinizi eğitebilirsiniz; bunun için `fit()` eğitim verilerinizi kullanın ve sonucu yazdırın:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Modelinizin puan tablosuna göz atın. Yalnızca yaklaşık 1000 satır veriniz olduğunu düşünürsek sonuç fena değil:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Karışıklık matrisiyle daha iyi kavrayış

Yukarıdaki öğeleri yazdırarak bir puan tablosu raporunun [terimlerini](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) alabilirsiniz; ancak modelinizi bir [karışıklık matrisi](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) kullanarak daha kolay anlayabilir ve modelin performansını değerlendirebilirsiniz.

> 🎓 “[karışıklık matrisi](https://wikipedia.org/wiki/Confusion_matrix)' (ya da “hata matrisi”) modelinizin doğru ve yanlış pozitifleri ile negatiflerini gösteren, böylece tahminlerin doğruluğunu ölçen bir tablodur.

1. Karışıklık metriklerini kullanmak için `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Modelinizin karışıklık matrisine göz atın:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Scikit-learn'de karışıklık matrisinin satırları (0 eksenindeki) gerçek etiketleri, sütunları ise (1 eksenindeki) tahmin edilen etiketleri gösterir.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Burada neler oluyor? Diyelim ki modelimizden kabakları iki ikili kategoriye, “beyaz” ve “beyaz değil” kategorilerine ayırması isteniyor.

- Modeliniz bir kabağı beyaz değil diye tahmin ediyorsa ve kabak gerçekte de “beyaz değil” kategorisine aitse buna doğru negatif deriz; bu, sol üstteki sayıyla gösterilir.
- Modeliniz bir kabağı beyaz diye tahmin ediyorsa ancak kabak gerçekte “beyaz değil” kategorisine aitse buna yanlış negatif deriz; bu, sol alttaki sayıyla gösterilir. 
- Modeliniz bir kabağı beyaz değil diye tahmin ediyorsa ancak kabak gerçekte “beyaz” kategorisine aitse buna yanlış pozitif deriz; bu, sağ üstteki sayıyla gösterilir. 
- Modeliniz bir kabağı beyaz diye tahmin ediyorsa ve kabak gerçekte de “beyaz” kategorisine aitse buna doğru pozitif deriz; bu, sağ alttaki sayıyla gösterilir.

Tahmin edebileceğiniz gibi, doğru pozitif ve doğru negatif değerlerinin yüksek; yanlış pozitif ve yanlış negatif değerlerinin düşük olması tercih edilir. Bu da modelin daha iyi performans gösterdiği anlamına gelir.

Karışıklık matrisi kesinlik ve duyarlılıkla nasıl ilişkilidir? Yukarıda yazdırılan sınıflandırma raporunun kesinlik değerini gösterdiğini unutmayın: (0.85) ve duyarlılık değerini (0.67).

Kesinlik = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Duyarlılık = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ S: Karmaşıklık matrisine göre model nasıl performans gösterdi? C: Fena değil; çok sayıda doğru negatif var, ancak birkaç yanlış negatif de bulunuyor. 

Karmaşıklık matrisinin TP/TN ve FP/FN eşlemesini kullanarak daha önce gördüğümüz terimleri yeniden ele alalım:

🎓 Kesinlik: TP/(TP + FP) Elde edilen örnekler arasındaki ilgili örneklerin oranı (ör. doğru etiketlenmiş etiketler)

🎓 Duyarlılık: TP/(TP + FN) Doğru etiketlenmiş olsun ya da olmasın, elde edilen ilgili örneklerin oranı

🎓 F1 puanı: (2 * kesinlik * duyarlılık)/(kesinlik + duyarlılık) Kesinlik ve duyarlılığın ağırlıklı ortalaması; en iyi değer 1, en kötü değer 0'dır

🎓 Destek: Elde edilen her etiketin görülme sayısı

🎓 Doğruluk: (TP + TN)/(TP + TN + FP + FN) Bir örnek için doğru tahmin edilen etiketlerin yüzdesi.

🎓 Makro Ortalama: Etiket dengesizliğini hesaba katmadan, her etiket için ölçütlerin ağırlıksız ortalamasının hesaplanması.

🎓 Ağırlıklı Ortalama: Etiket dengesizliğini, etiketleri destek sayılarına göre ağırlıklandırarak hesaba katan her etiket için ölçütlerin ortalamasının hesaplanması (her etiket için doğru örneklerin sayısı).

✅ Modelinizin yanlış negatif sayısını azaltmasını istiyorsanız hangi ölçütü izlemeniz gerektiğini düşünebiliyor musunuz?

## Bu modelin ROC eğrisini görselleştirin

[![Yeni başlayanlar için makine öğrenmesi - ROC Eğrileriyle Lojistik Regresyon Performansını Analiz Etme](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 ROC eğrilerine kısa bir genel bakış için yukarıdaki görsele tıklayın

Sözde 'ROC' eğrisini görmek için bir görselleştirme daha yapalım:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Matplotlib kullanarak modelin [Alıcı İşletim Karakteristiği](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) ya da ROC eğrisini çizin. ROC eğrileri, sınıflandırıcının çıktısını doğru ve yanlış pozitifler açısından değerlendirmek için sıklıkla kullanılır. "ROC eğrilerinde genellikle Y ekseninde doğru pozitif oranı, X ekseninde ise yanlış pozitif oranı gösterilir." Bu nedenle eğrinin dikliği ve orta nokta çizgisiyle eğri arasındaki alan önemlidir: çizginin hızla yükselip diğer tarafa geçmesini istersiniz. Bizim durumumuzda başlangıçta yanlış pozitifler var, ardından çizgi düzgün biçimde yükselip diğer tarafa geçiyor:

![ROC](../../../../translated_images/tr/ROC_2.777f20cdfc4988ca.webp)

Son olarak, Scikit-learn'ün [`roc_auc_score` API'sini](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) gerçek 'Eğri Altındaki Alan'ı hesaplamak için kullanın (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Sonuç `0.9749908725812341`. AUC 0 ile 1 arasında değiştiğinden, yüksek bir puan istersiniz; çünkü tahminlerinde %100 doğru olan bir modelin AUC değeri 1 olur. Bu durumda model _oldukça iyi_. 

Sınıflandırma konulu gelecek derslerde, modelinizin puanlarını iyileştirmek için yinelemeler yapmayı öğreneceksiniz. Ama şimdilik tebrikler! Bu regresyon derslerini tamamladınız!

---
## 🚀 Meydan Okuma

Lojistik regresyon hakkında keşfedilecek daha pek çok şey var! Ancak öğrenmenin en iyi yolu denemeler yapmaktır. Bu tür bir analize uygun bir veri kümesi bulun ve bununla bir model oluşturun. Ne öğreniyorsunuz? İpucu: [Kaggle'ı](https://www.kaggle.com/search?q=logistic+regression+datasets) ilginç veri kümeleri bulmak için deneyin.

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Gözden Geçirme ve Bireysel Çalışma

İlk birkaç sayfasını okuyun: [Stanford'dan bu makalenin](https://web.stanford.edu/~jurafsky/slp3/5.pdf) lojistik regresyonun bazı pratik kullanımları hakkında. Şimdiye kadar incelediğimiz regresyon türlerinden hangisinin hangi görevlere daha uygun olduğunu düşünün. Hangisi en iyi sonucu verir?

## Ödev 

[Bu regresyonu yeniden deneme](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->