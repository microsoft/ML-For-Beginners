# Kategorileri tahmin etmek için lojistik regresyon

![Lojistik ve doğrusal regresyon infografiği](../../../../translated_images/tr/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Bu ders R dilinde sunulmaktadır!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Giriş

Regresyon konusundaki bu son derste, temel _klasik_ ML tekniklerinden biri olan Lojistik Regresyonu inceleyeceğiz. İkili kategorileri tahmin etmeye yönelik örüntüleri keşfetmek için bu tekniği kullanabilirsiniz. Bu şekerleme çikolatalı mı değil mi? Bu hastalık bulaşıcı mı değil mi? Bu müşteri bu ürünü tercih edecek mi etmeyecek mi? 

Bu derste şunları öğreneceksiniz:

- Veri görselleştirme için yeni bir kitaplık
- Lojistik regresyon teknikleri

Bu regresyon türüyle çalışma konusundaki anlayışınızı şu bölümde [öğrenme modülünde](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Ön koşul

Kabak verileriyle çalıştıktan sonra, üzerinde çalışabileceğimiz tek bir ikili kategori olduğunu anlayacak kadar veriye aşinayız: `Color`.

Bazı değişkenler verildiğinde _belirli bir kabağın hangi renkte olacağını tahmin etmek için_ (turuncu 🎃 mu beyaz 👻 mı).

> Regresyon başlığı altındaki bir derste neden ikili sınıflandırmadan söz ediyoruz? Yalnızca dilsel kolaylık için; çünkü lojistik regresyon [aslında bir sınıflandırma yöntemidir](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), ancak doğrusal temellidir. Sonraki ders grubunda verileri sınıflandırmanın başka yollarını öğrenin.

## Soruyu tanımlayın

Amacımız doğrultusunda bunu ikili biçimde ifade edeceğiz: “Beyaz” veya “Beyaz Değil”. Veri kümemizde “Çizgili” adlı bir kategori de var, ancak bu kategoride çok az örnek bulunduğundan onu kullanmayacağız. Her durumda, veri kümesindeki null değerleri kaldırdığımızda bu kategori ortadan kalkıyor.

> 🎃 Eğlenceli bir bilgi: Beyaz kabaklara bazen “hayalet” kabağı deriz. Oyması pek kolay olmadığından turuncu olanlar kadar popüler değiller ama havalı görünüyorlar! Dolayısıyla sorumuzu “Hayalet” veya “Hayalet Değil” şeklinde de yeniden ifade edebiliriz. 👻

## Lojistik regresyon hakkında

Lojistik regresyon, daha önce öğrendiğiniz doğrusal regresyondan birkaç önemli açıdan farklıdır.

[![Yeni başlayanlar için ML - Makine öğrenmesi sınıflandırması için Lojistik Regresyonu anlama](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Lojistik regresyona dair kısa bir video özeti için yukarıdaki görsele tıklayın.

### İkili sınıflandırma

Lojistik regresyon, doğrusal regresyonla aynı özellikleri sunmaz. İlki, ikili bir kategori için tahmin sunar (“beyaz mı, beyaz değil mi”) oysa ikincisi sürekli değerleri tahmin edebilir; örneğin, kabağın yetiştiği yer ve hasat zamanı verildiğinde _fiyatının ne kadar artacağını_.

![Kabak sınıflandırma modeli](../../../../translated_images/tr/pumpkin-classifier.562771f104ad5436.webp)
> İnfografik: [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Diğer sınıflandırmalar

Çok terimli ve sıralı lojistik regresyon da dahil olmak üzere başka türler de vardır:

- **Çok terimli**, birden fazla kategori içermesi anlamına gelir: “Turuncu, Beyaz ve Çizgili”.
- **Sıralı**, sıralı kategoriler kullanır; sonuçlarımızı, sınırlı sayıda boyuta göre sınıflandırılmış kabaklarımız gibi, mantıksal bir sıraya koymak istediğimizde yararlıdır (mini, küçük, orta, büyük, çok büyük, ekstra büyük).

![Çok terimli ve sıralı regresyon](../../../../translated_images/tr/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Değişkenlerin birbiriyle ilişkili olması GEREKMEZ

Doğrusal regresyonun, değişkenler birbiriyle daha ilişkili olduğunda daha iyi çalıştığını hatırlıyor musunuz? Lojistik regresyonda bunun tam tersi geçerlidir: değişkenlerin birbiriyle uyumlu olması gerekmez. Değişkenler arasındaki ilişkilerin görece zayıf olduğu bu veri kümesi için bu durum işe yarar.

### Çok miktarda temiz veriye ihtiyacınız var

Daha fazla veri kullanırsanız lojistik regresyon daha doğru sonuçlar verir. Küçük veri kümemiz bu görev için ideal değil; bunu aklınızda bulundurun.

[![Yeni başlayanlar için ML - Lojistik Regresyon için Veri Analizi ve Hazırlama](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Doğrusal regresyon için veri hazırlamaya dair kısa bir video özeti için yukarıdaki görsele tıklayın

✅ Lojistik regresyona uygun olabilecek veri türlerini düşünün

## Alıştırma - verileri düzenleme

Önce null değerleri kaldırıp yalnızca bazı sütunları seçerek verileri biraz temizleyelim:

1. Aşağıdaki kodu ekleyin:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins.dropna(inplace=True)
    ```

    Yeni veri çerçevenize her zaman göz atabilirsiniz:

    ```python
    pumpkins.info
    ```

### Görselleştirme - kategorik grafik

Şimdiye kadar kabak verilerini içeren [başlangıç not defterini](./notebook.ipynb) yeniden yüklediniz ve aşağıdakiler de dahil olmak üzere birkaç değişken içeren bir veri kümesini koruyacak şekilde temizlediniz `Color`. Veri çerçevesini, daha önce kullandığımız Matplotlib üzerine kurulu farklı bir kitaplık olan [Seaborn](https://seaborn.pydata.org/index.html)ile not defterinde görselleştirelim. 

Seaborn, verilerinizi görselleştirmek için bazı kullanışlı yöntemler sunar. Örneğin, bir kategorik grafikte her bir `Variety` ve `Color` için veri dağılımlarını karşılaştırabilirsiniz.

1. Kabak verilerimizi kullanarak ve her kabak kategorisi için bir renk eşlemesi belirterek `catplot` işlevini `pumpkins`kullanıp böyle bir grafik oluşturun (turuncu veya beyaz):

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

    ![Görselleştirilmiş verilerin ızgarası](../../../../translated_images/tr/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Veri ön işleme: özellik ve etiket kodlama
Kabak veri kümemizdeki tüm sütunların değerleri dizelerdir. Kategorik verilerle çalışmak insanlar için sezgiseldir, ancak makineler için değildir. Makine öğrenmesi algoritmaları sayılarla iyi çalışır. Bu nedenle kodlama, veri ön işleme aşamasında çok önemli bir adımdır; çünkü kategorik verileri hiçbir bilgiyi kaybetmeden sayısal verilere dönüştürmemizi sağlar. İyi kodlama, iyi bir model oluşturmaya yardımcı olur.

Özellik kodlama için başlıca iki kodlayıcı türü vardır:

1. Sıralı kodlayıcı: Verileri mantıksal bir sıralamaya sahip kategorik değişkenlere, örneğin veri kümemizdeki `Item Size` sütununa uygundur. Her kategorinin sütundaki sırasını gösteren bir sayıyla temsil edildiği bir eşleme oluşturur.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorik kodlayıcı: Verileri mantıksal bir sıralamaya sahip olmayan kategorik değişkenlere, örneğin veri kümemizdeki `Item Size` dışındaki tüm özelliklere uygundur. Bu, one-hot kodlamadır; yani her kategori ikili bir sütunla temsil edilir: Kodlanmış değişken, kabak söz konusu Çeşit'e aitse 1, değilse 0 değerini alır.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Ardından, `ColumnTransformer` birden çok kodlayıcıyı tek bir adımda birleştirmek ve bunları uygun sütunlara uygulamak için kullanılır.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Öte yandan, etiketi kodlamak için scikit-learn'ün `LabelEncoder` sınıfını kullanırız. Bu yardımcı sınıf, etiketleri yalnızca 0 ile n_classes-1 (arasındaki değerleri içerecek şekilde normalleştirir (burada 0 ve 1).).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Özellikleri ve etiketi kodladıktan sonra bunları yeni bir veri çerçevesinde birleştirebiliriz `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Sıralı kodlayıcı kullanmanın `Item Size` sütunu için avantajları nelerdir?

### Değişkenler arasındaki ilişkileri inceleme

Verilerimizi artık ön işleme tabi tuttuğumuza göre, özellikler verildiğinde modelin etiketi ne kadar iyi tahmin edebileceği hakkında fikir edinmek için özelliklerle etiket arasındaki ilişkileri inceleyebiliriz.
Bu tür bir analizi gerçekleştirmenin en iyi yolu verileri grafiğe dökmektir. İlişkileri görselleştirmek için yine Seaborn'un `catplot` işlevini kullanacağız; bu işlev `Item Size`,  `Variety` ve `Color` arasındaki ilişkileri kategorik bir grafikte gösterir. Verileri daha iyi çizebilmek için kodlanmış `Item Size` sütununu ve kodlanmamış `Variety` sütununu kullanacağız.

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

### Bir swarm grafiği kullanın

Renk ikili bir kategori olduğundan (Beyaz veya Değil), görselleştirme için [özel bir yaklaşım](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) gerektirir. Bu kategorinin diğer değişkenlerle ilişkisini görselleştirmenin başka yolları da vardır. 

Seaborn grafikleriyle değişkenleri yan yana görselleştirebilirsiniz.

1. Değerlerin dağılımını göstermek için bir “swarm” grafiği deneyin:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Görselleştirilmiş verilerin swarm grafiği](../../../../translated_images/tr/swarm_2.efeacfca536c2b57.webp)

**Dikkat**: Yukarıdaki kod bir uyarı oluşturabilir; çünkü seaborn bu kadar çok veri noktasını swarm grafiğinde gösteremeyebilir. Olası bir çözüm, “size” parametresini kullanarak işaretçi boyutunu küçültmektir. Ancak bunun grafiğin okunabilirliğini etkilediğini unutmayın.


> **🧮 Matematiği Göster**
>
> Lojistik regresyon, [sigmoid işlevlerini](https://wikipedia.org/wiki/Sigmoid_function)kullanarak “maksimum olabilirlik” kavramına dayanır. Grafikteki bir “Sigmoid İşlevi” S biçiminde görünür. Bir değer alıp onu 0 ile 1 arasında bir değere dönüştürür. Eğrisine “lojistik eğri” de denir. Formülü şöyledir:
>
> ![lojistik işlev](../../../../translated_images/tr/sigmoid.8b7ba9d095c789cf.webp)
>
> burada sigmoidin orta noktası x'in 0 noktasındadır, L eğrinin maksimum değeridir ve k eğrinin dikliğini belirler. İşlevin sonucu 0,5'ten büyükse söz konusu etikete ikili seçimin “1” sınıfı atanır. Değilse “0” olarak sınıflandırılır.

## Modelinizi oluşturun

Bu ikili sınıflandırma görevleri için model oluşturmak Scikit-learn'de şaşırtıcı derecede kolaydır.

[![Yeni başlayanlar için ML - Verileri sınıflandırmak için Lojistik Regresyon](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Doğrusal regresyon modeli oluşturmaya dair kısa bir video özeti için yukarıdaki görsele tıklayın

1. Sınıflandırma modelinizde kullanmak istediğiniz değişkenleri seçin ve eğitim ile test kümelerini bölmek için `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Şimdi modelinizi şu çağrıyı yaparak eğitebilirsiniz: `fit()` eğitim verilerinizle birlikte kullanıp sonucu yazdırın:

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

    Modelinizin puan tablosuna göz atın. Yalnızca yaklaşık 1000 satırlık veriyle bu hiç fena değil:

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

## Hata matrisiyle daha iyi anlama

Bir puan tablosu raporu alabilmenize rağmen [öğelerini](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) yukarıdakileri yazdırarak, modelinizi bir [hata matrisi](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) kullanarak daha kolay anlayabilir ve modelin performansını değerlendirebilirsiniz.

> 🎓 Bir “[hata matrisi](https://wikipedia.org/wiki/Confusion_matrix)' (veya “yanlışlık matrisi”) modelinizin doğru ve yanlış pozitifleri ile negatiflerini gösteren, böylece tahminlerin doğruluğunu ölçen bir tablodur.

1. Bir hata metriği kullanmak için şunu çağırın: `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Modelinizin hata matrisine göz atın:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Scikit-learn'de hata matrislerinin satırları (0. eksen) gerçek etiketleri, sütunları ise (1. eksen) tahmin edilen etiketleri gösterir.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  Doğru negatif   |  Yanlış pozitif   |
|   1   |  Yanlış negatif   |  Doğru pozitif   |

Burada neler oluyor? Modelimizden kabakları iki ikili kategori arasında, “beyaz” ve “beyaz değil” şeklinde sınıflandırmasını istediğimizi varsayalım.

- Modeliniz bir kabağın beyaz olmadığını tahmin eder ve kabak gerçekte “beyaz değil” kategorisine aitse buna doğru negatif deriz; bu, sol üstteki sayıyla gösterilir.
- Modeliniz bir kabağın beyaz olduğunu tahmin eder ve kabak gerçekte “beyaz değil” kategorisine aitse buna yanlış negatif deriz; bu, sol alttaki sayıyla gösterilir. 
- Modeliniz bir kabağın beyaz olmadığını tahmin eder ve kabak gerçekte “beyaz” kategorisine aitse buna yanlış pozitif deriz; bu, sağ üstteki sayıyla gösterilir. 
- Modeliniz bir kabağın beyaz olduğunu tahmin eder ve kabak gerçekte “beyaz” kategorisine aitse buna doğru pozitif deriz; bu, sağ alttaki sayıyla gösterilir.

Tahmin edebileceğiniz gibi, doğru pozitif ve doğru negatiflerin sayısının yüksek; yanlış pozitif ve yanlış negatiflerin sayısının düşük olması tercih edilir. Bu, modelin daha iyi performans gösterdiği anlamına gelir.

Hata matrisi kesinlik ve duyarlılıkla nasıl ilişkilidir? Yukarıda yazdırılan sınıflandırma raporunda kesinlik değerinin (0.85) ve duyarlılığın (0.67).

Kesinlik = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Duyarlılık = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ S: Karmaşıklık matrisine göre model nasıl performans gösterdi? C: Fena değil; çok sayıda doğru negatif var, ancak birkaç yanlış negatif de mevcut. 

Daha önce gördüğümüz terimleri, karmaşıklık matrisinin TP/TN ve FP/FN eşlemesiyle yeniden inceleyelim:

🎓 Kesinlik: TP/(TP + FP) Getirilen örnekler arasındaki ilgili örneklerin oranı (ör. hangi etiketlerin doğru etiketlendiği)

🎓 Duyarlılık: TP/(TP + FN) Doğru etiketlenmiş olsun ya da olmasın, getirilen ilgili örneklerin oranı

🎓 f1-skoru: (2 * kesinlik * duyarlılık)/(kesinlik + duyarlılık) Kesinlik ve duyarlılığın ağırlıklı ortalaması; en iyi değer 1, en kötü değer 0'dır

🎓 Destek: Getirilen her etiketin görülme sayısı

🎓 Doğruluk: (TP + TN)/(TP + TN + FP + FN) Bir örnek için doğru tahmin edilen etiketlerin yüzdesi.

🎓 Makro Ort.: Etiket dengesizliğini dikkate almadan her etiket için ölçümlerin ağırlıksız ortalamasını hesaplama.

🎓 Ağırlıklı Ort.: Her etiket için ölçümlerin ortalamasını, desteklerine göre ağırlıklandırarak hesaplama; böylece etiket dengesizliği dikkate alınır (her etiket için doğru örneklerin sayısı).

✅ Modelinizin yanlış negatif sayısını azaltmasını istiyorsanız hangi metriği izlemeniz gerektiğini düşünebiliyor musunuz?

## Bu modelin ROC eğrisini görselleştirin

[![Yeni başlayanlar için makine öğrenmesi - Lojistik Regresyon Performansını ROC Eğrileriyle Analiz Etme](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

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

Matplotlib kullanarak modelin [Alıcı İşletim Karakteristiği](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) veya ROC eğrisini çizin. ROC eğrileri, sınıflandırıcının çıktısını doğru ve yanlış pozitifler açısından değerlendirmek için sıklıkla kullanılır. “ROC eğrilerinde genellikle Y ekseninde doğru pozitif oranı, X ekseninde ise yanlış pozitif oranı yer alır.” Bu nedenle eğrinin dikliği ve orta çizgiyle eğri arasındaki alan önemlidir: çizginin hızla yükselip orta çizginin üzerine çıkmasını istersiniz. Bizim durumumuzda başlangıçta yanlış pozitifler var ve ardından çizgi düzgün biçimde yükselip orta çizginin üzerine çıkıyor:

![ROC](../../../../translated_images/tr/ROC_2.777f20cdfc4988ca.webp)

Son olarak Scikit-learn'ün [`roc_auc_score` API'sini](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) kullanarak gerçek 'Eğri Altındaki Alan'ı hesaplayın (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Sonuç `0.9749908725812341`. AUC 0 ile 1 arasında değiştiğinden yüksek bir değer istersiniz; tahminlerinde %100 doğru olan bir modelin AUC değeri 1 olur. Bu durumda model _oldukça iyi_. 

Sınıflandırmayla ilgili gelecek derslerde modelinizin puanlarını iyileştirmek için yinelemeler yapmayı öğreneceksiniz. Ancak şimdilik tebrikler! Bu regresyon derslerini tamamladınız!

---
## 🚀Meydan okuma

Lojistik regresyonla ilgili incelenecek daha pek çok konu var! Ancak öğrenmenin en iyi yolu denemektir. Bu tür bir analize uygun bir veri kümesi bulun ve onunla bir model oluşturun. Neler öğreniyorsunuz? İpucu: ilginç veri kümeleri için [Kaggle'ı](https://www.kaggle.com/search?q=logistic+regression+datasets) deneyin.

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Gözden Geçirme ve Kendi Kendine Çalışma

İlk birkaç sayfasını okuyun: [Stanford'dan bu makalenin](https://web.stanford.edu/~jurafsky/slp3/5.pdf) lojistik regresyonun bazı pratik kullanımları hakkında. Şimdiye kadar incelediğimiz regresyon türlerinden hangisinin hangi görevlere daha uygun olduğunu düşünün. Hangisi daha iyi sonuç verir?

## Ödev 

[Bu regresyonu yeniden deneme](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->