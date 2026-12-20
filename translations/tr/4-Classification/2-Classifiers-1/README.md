# Mutfak sınıflandırıcıları 1

Bu derste, mutfaklarla ilgili temiz ve dengesiz verilerle dolu, önceki derste kaydettiğiniz veri kümesini kullanacaksınız.

Bu veri kümesini çeşitli sınıflandırıcılarla _bir grup malzemeye dayanarak verilen ulusal mutfağı tahmin etmek için_. kullanacaksınız. Bunu yaparken algoritmaların sınıflandırma görevlerinde nasıl kullanılabileceği hakkında daha fazla bilgi edineceksiniz.

## [Ders öncesi sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Hazırlık

Şunları tamamladığınızı varsayarsak: [Ders 1](../1-Introduction/README.md), _temizlenmiş_cuisines.csv_ dosyasının kök `/data` klasörde, bu dört ders için mevcut olduğundan emin olun.

## Alıştırma - ulusal bir mutfağı tahmin etme

1. Bu dersin _notebook.ipynb_ klasöründe, bu dosyayı Pandas kitaplığıyla birlikte içe aktarın:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Veriler şu şekilde görünür:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Şimdi birkaç kitaplığı daha içe aktarın:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. X ve y koordinatlarını eğitim için iki veri çerçevesine ayırın. `cuisine` etiketler veri çerçevesi olabilir:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Şöyle görünecektir:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Şu `Unnamed: 0` sütununu ve `cuisine` sütununu kaldırıp `drop()`olarak adlandırın. Verilerin geri kalanını eğitilebilir özellikler olarak kaydedin:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Özellikleriniz şu şekilde görünür:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Artık modelinizi eğitmeye hazırsınız!

## Sınıflandırıcınızı seçme

Verileriniz temiz ve eğitime hazır olduğuna göre, bu iş için hangi algoritmayı kullanacağınıza karar vermeniz gerekiyor. 

Scikit-learn, sınıflandırmayı Denetimli Öğrenme altında gruplandırır ve bu kategoride sınıflandırma yapmanın birçok yolunu bulabilirsiniz. [Çeşitlilik](https://scikit-learn.org/stable/supervised_learning.html) ilk bakışta oldukça kafa karıştırıcıdır. Aşağıdaki yöntemlerin tümü sınıflandırma teknikleri içerir:

- Doğrusal Modeller
- Destek Vektör Makineleri
- Stokastik Gradyan İnişi
- En Yakın Komşular
- Gauss Süreçleri
- Karar Ağaçları
- Topluluk yöntemleri (oylama Sınıflandırıcısı)
- Çok sınıflı ve çok çıktılı algoritmalar (çok sınıflı ve çok etiketli sınıflandırma, çok sınıflı-çok çıktılı sınıflandırma)

> Verileri sınıflandırmak için [sinir ağlarını da kullanabilirsiniz](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), ancak bu dersin kapsamı dışındadır.

### Hangi sınıflandırıcıyı seçmeli?

Peki hangi sınıflandırıcıyı seçmelisiniz? Çoğu zaman birkaçını deneyip iyi bir sonuç aramak, seçim yapmanın bir yoludur. Scikit-learn, oluşturulan bir veri kümesinde KNeighbors, SVC'nin iki farklı biçimini, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB ve QuadraticDiscrinationAnalysis'ı karşılaştıran ve sonuçları görselleştiren bir [yan yana karşılaştırma](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) sunar: 

![sınıflandırıcıların karşılaştırması](../../../../translated_images/tr/comparison.edfab56193a85e7f.webp)
> Scikit-learn belgelerinden oluşturulan grafikler

> AutoML, bu karşılaştırmaları bulutta çalıştırarak ve verileriniz için en iyi algoritmayı seçmenizi sağlayarak bu sorunu kolayca çözer. Şuradan deneyin: [buradan](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Daha iyi bir yaklaşım

Ancak rastgele tahminler yapmak yerine, indirilebilir bu belgedeki önerileri izleyebilirsiniz: [ML Kopya Kağıdı](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Burada, çok sınıflı problemimiz için birkaç seçeneğimiz olduğunu görüyoruz:

![çok sınıflı problemler için kopya kağıdı](../../../../translated_images/tr/cheatsheet.07a475ea444d2223.webp)
> Microsoft'un Algoritma Kopya Kağıdı'ndan çok sınıflı sınıflandırma seçeneklerini açıklayan bir bölüm

✅ Bu kopya kağıdını indirin, yazdırın ve duvarınıza asın!

### Akıl yürütme

Elimizdeki kısıtlamaları göz önünde bulundurarak farklı yaklaşımlar hakkında akıl yürütebilir miyiz, görelim:

- **Sinir ağları çok ağırdır**. Temiz ancak küçük veri kümemiz ve eğitimi not defterleri aracılığıyla yerel olarak çalıştırıyor olmamız göz önüne alındığında, sinir ağları bu görev için fazla ağırdır.
- **İki sınıflı bir sınıflandırıcı, çok sınıflı bir strateji gerektirir**. Her mutfağı diğerlerine karşı sınıflandırmak üzere ikili bir sınıflandırıcı eğitmek için bire karşı tümünü stratejisini kullanabiliriz.
- **Karar ağacı veya lojistik regresyon işe yarayabilir**. Çok sınıflı veriler için bir karar ağacı ya da lojistik regresyon işe yarayabilir. 
- **Çok sınıflı artırılmış karar ağaçları farklı bir problemi çözer**. Çok sınıflı artırılmış karar ağacı, sıralama oluşturmak üzere tasarlanmış görevler gibi parametrik olmayan görevler için en uygunudur; bu nedenle bizim işimize yaramaz.

### Scikit-learn kullanma 

Verilerimizi analiz etmek için Scikit-learn kullanacağız. Ancak Scikit-learn'de lojistik regresyonu kullanmanın birçok yolu vardır. Şuraya göz atın: [aktarılacak parametreler](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Çok sınıflı bir strateji ve bir `solver` seçmemiz gerekiyor; Scikit-learn'den lojistik regresyon uygulamasını istediğimizde çözücü, modeli uydurmak için hangi algoritmanın kullanılacağını belirler. `multi_class` parametresi Scikit-learn 1.5'te kullanımdan kaldırıldı ve o zamandan beri kaldırıldı; bu nedenle `OneVsRestClassifier` bire karşı tümü stratejisini açıkça seçmek için kullanıyoruz.

Belgelere göre, çok sınıflı durumda eğitim algoritması:

- **Bire karşı tümü (OvR) şemasını kullanır** şu durumda: `LogisticRegression` ile sarmalanırsa [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Bu, her sınıf için bir ikili sınıflandırıcı eğitir ve yalnızca ikili sınıflandırmayı destekleyen `liblinear` çözücüsünü kullanmamızı sağlar.
- **Çok terimli çapraz entropi kaybını kullanır** şu durumda: `LogisticRegression` çok sınıflı sınıflandırmayı destekleyen bir çözücüyle doğrudan kullanılırsa, örneğin `lbfgs`, `sag`, `saga`ya da `newton-cg`.

> 🎓 Buradaki 'şema' 'ovr' (bire karşı tümü) veya 'multinomial' olabilir. Lojistik regresyon esasen ikili sınıflandırmayı desteklemek üzere tasarlandığından, bu şemalar çok sınıflı sınıflandırma görevlerini daha iyi ele almasını sağlar. [kaynak](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'Çözücü', "optimizasyon probleminde kullanılacak algoritma" olarak tanımlanır. [kaynak](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn, çözücülerin farklı veri yapılarının ortaya çıkardığı çeşitli zorlukları nasıl ele aldığını açıklamak için bu tabloyu sunar:

![çözücüler](../../../../translated_images/tr/solvers.5fc648618529e627.webp)

## Alıştırma - verileri bölme

Önceki bir derste lojistik regresyonu yakın zamanda öğrendiğiniz için, ilk eğitim denememizde buna odaklanabiliriz.
Şunu çağırarak verilerinizi eğitim ve test gruplarına ayırın: `train_test_split()`, sınıf oranlarını koruyarak `stratify`. Ardından SMOTE'u yalnızca eğitim verilerine uygulayın:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Test kümesini hiçbir zaman yeniden örneklemeyin: test kümesi, doğal sınıf dağılımlarına sahip yalnızca özgün tarifleri içermelidir. Bölmeden önce SMOTE uygulamak, eğitim ve test kümeleri arasında bilgi sızıntısına yol açar ve değerlendirme puanlarını yapay olarak yükseltebilir.

## Alıştırma - lojistik regresyon uygulama

Çok sınıflı durumu kullandığınız için hangi _şemayı_ ve hangi _çözücüyü_ ayarlayacağınızı seçmeniz gerekir. LogisticRegression'ı OneVsRestClassifier içine sarın ve modeli eğitmek için **liblinear** çözücüsünü kullanın.

1. Çözücüsü şu değere ayarlanmış, bire karşı tümü lojistik regresyonu oluşturun: `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Şu türden farklı bir çözücü deneyin: `lbfgs`, bu genellikle varsayılan olarak ayarlanır

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Bu modeli, bir veri satırını test ederek çalışırken görebilirsiniz (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Sonuç yazdırılır:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Farklı bir satır numarası deneyin ve sonuçları kontrol edin

1. Daha ayrıntılı inceleyerek bu tahminin doğruluğunu kontrol edebilirsiniz:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Sonuç yazdırılır: En iyi tahmini Kore mutfağıdır ve olasılığı yüksektir:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Regresyon derslerinde yaptığınız gibi, bir sınıflandırma raporu yazdırarak daha fazla ayrıntı edinebilirsiniz:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | kesinlik | duyarlılık | f1-skoru | destek |
    | ------------ | --------- | ------ | -------- | ------- |
    | Çin      | 0.72      | 0.71   | 0.72     | 133     |
    | Hint       | 0.92      | 0.95   | 0.94     | 179     |
    | Japon     | 0.62      | 0.68   | 0.65     | 96      |
    | Kore       | 0.85      | 0.77   | 0.81     | 240     |
    | Tayland         | 0.70      | 0.77   | 0.73     | 87      |
    | doğruluk     |           |        | 0.79     | 735     |
    | makro ortalama    | 0.76      | 0.78   | 0.77     | 735     |
    | ağırlıklı ortalama | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 Meydan okuma

Bu derste, temizlenmiş verilerinizi kullanarak bir dizi malzemeye dayanarak ulusal mutfağı tahmin edebilen bir makine öğrenimi modeli oluşturdunuz. Scikit-learn'ün verileri sınıflandırmak için sunduğu birçok seçeneği incelemeye zaman ayırın. Arka planda neler olup bittiğini anlamak için 'solver' kavramını daha ayrıntılı inceleyin.

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Gözden geçirme ve bireysel çalışma

Lojistik regresyonun ardındaki matematiği biraz daha ayrıntılı olarak şu derste inceleyin: [bu derste](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Ödev 

[Çözücüleri inceleyin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->