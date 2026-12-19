# Mutfak sınıflandırıcıları 2

Bu ikinci sınıflandırma dersinde, sayısal verileri sınıflandırmanın daha fazla yolunu keşfedeceksiniz. Ayrıca bir sınıflandırıcıyı diğerine tercih etmenin sonuçlarını da öğreneceksiniz.

## [Ders öncesi sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Ön koşul

Önceki dersleri tamamladığınızı ve temizlenmiş bir veri kümesine sahip olduğunuzu varsayıyoruz. Bu veri kümesi, `data` adlı klasörünüzde _temizlenmiş_cuisines.csv_ dosyası olarak bu 4 derslik klasörün kök dizininde bulunuyor.

### Hazırlık

Temizlenmiş veri kümesinin yüklü olduğu _notebook.ipynb_ dosyanızı yükledik ve model oluşturma sürecine hazır olacak şekilde X ve y veri çerçevelerine ayırdık.

## Sınıflandırma haritası

Daha önce, Microsoft'un başvuru sayfasını kullanarak verileri sınıflandırırken sahip olduğunuz çeşitli seçenekleri öğrendiniz. Scikit-learn, tahmin edicilerinizi daha da daraltmanıza yardımcı olabilecek benzer ancak daha ayrıntılı bir başvuru sayfası sunuyor (sınıflandırıcılar için kullanılan başka bir terim):

![Scikit-learn'den ML Haritası](../../../../translated_images/tr/map.e963a6a51349425a.webp)
> İpucu: [bu haritayı çevrimiçi ziyaret edin](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ve belgeleri okumak için iz üzerindeki adımlara tıklayın.

### Plan

Verilerinizi net bir şekilde anladıktan sonra bu harita çok kullanışlıdır; karar vermek için izlediği yolları takip edebilirsiniz:

- Elimizde >50 örnek
- Bir kategoriyi tahmin etmek istiyoruz
- Etiketlenmiş verilerimiz var
- 100 bin örnekten az verimiz var
- ✨ Linear SVC'yi seçebiliriz
- İşe yaramazsa, sayısal verilerimiz olduğundan
    - ✨ KNeighbors Classifier'ı deneyebiliriz 
      - İşe yaramazsa ✨ SVC ve ✨ Ensemble Classifiers'ı deneyin

İzlenecek çok kullanışlı bir yol.

## Alıştırma - verileri bölme

Bu yolu izleyerek, önce kullanacağımız bazı kitaplıkları içe aktarmalıyız.

1. Gerekli kitaplıkları içe aktarın:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Eğitim ve test verilerinizi bölün:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Test kümesini yeniden örneklemeden bırakın; böylece yalnızca doğal sınıf dağılımlarına sahip özgün tarifleri içersin. Değerlendirme verilerinin sızmasını önlemek için SMOTE, bölme işleminden sonra yalnızca eğitim verilerine uygulanmalıdır. Aşağıdaki sonuçlar örnektir; puanlar kitaplık sürümlerine ve sınıflandırıcının rastgeleliğine göre değişebilir.

## Linear SVC sınıflandırıcısı

Destek Vektörü kümeleme (SVC) ML tekniklerinin Support-Vector Machines ailesinin bir alt türüdür (bunlar hakkında aşağıda daha fazla bilgi edinin)Bu yöntemde, etiketlerin nasıl kümeleneceğini belirlemek için bir 'kernel' seçebilirsiniz. 'C' parametresi, parametrelerin etkisini düzenleyen 'regularization' değerini ifade eder. Kernel seçeneklerden biri olabilir: [birkaçı](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)burada, Linear SVC'den yararlanabilmek için 'linear' olarak ayarlıyoruz. Probability varsayılan olarak 'false' değerindedir; olasılık tahminleri elde etmek için burada 'true' olarak ayarlıyoruz. Olasılıkları elde etmek amacıyla verileri karıştırmak için random state değerini '0' olarak ayarlıyoruz.

### Alıştırma - Linear SVC uygulama

Bir sınıflandırıcı dizisi oluşturarak başlayın. Test ettikçe bu diziye aşamalı olarak yenilerini ekleyeceksiniz. 

1. Linear SVC ile başlayın:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Modelinizi Linear SVC kullanarak eğitin ve bir rapor yazdırın:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Sonuç oldukça iyi:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## K-Neighbors sınıflandırıcısı

K-Neighbors, hem denetimli hem de denetimsiz öğrenmede kullanılabilen ML yöntemlerinin "neighbors" ailesinin bir parçasıdır. Bu yöntemde, önceden belirlenmiş sayıda nokta oluşturulur ve veriler bu noktaların çevresinde toplanır; böylece veriler için genellenmiş etiketler tahmin edilebilir.

### Alıştırma - K-Neighbors sınıflandırıcısını uygulama

Önceki sınıflandırıcı iyiydi ve verilerle iyi çalıştı; ancak belki doğruluğu artırabiliriz. Bir K-Neighbors sınıflandırıcısını deneyin.

1. Sınıflandırıcı dizinize bir satır ekleyin (Linear SVC öğesinden sonra virgül ekleyin):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Sonuç biraz daha kötü:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ Hakkında bilgi edinin: [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector sınıflandırıcısı

Support-Vector sınıflandırıcıları, [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) sınıflandırma ve regresyon görevlerinde kullanılan ML yöntemleri ailesinin bir parçasıdır. SVM'ler, iki kategori arasındaki mesafeyi en üst düzeye çıkarmak için "eğitim örneklerini uzaydaki noktalara eşler". Sonraki veriler de bu uzaya eşlenerek kategorileri tahmin edilebilir.

### Alıştırma - Support Vector sınıflandırıcısı uygulama

Support Vector sınıflandırıcısıyla doğruluğu biraz daha artırmayı deneyelim.

1. K-Neighbors öğesinden sonra virgül ekleyin ve ardından bu satırı ekleyin:

    ```python
    'SVC': SVC(),
    ```

    Sonuç oldukça iyi!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ Hakkında bilgi edinin: [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble sınıflandırıcıları

Önceki test oldukça iyi sonuç vermiş olsa da yolun sonuna kadar ilerleyelim. Bazı 'Ensemble Classifiers' yöntemlerini, özellikle Random Forest ve AdaBoost'u deneyelim:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Sonuçlar, Random Forest ile AdaBoost'u aynı özgün test tarifleri üzerinde karşılaştırmamızı sağlıyor:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ Hakkında bilgi edinin: [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

Bu Makine Öğrenimi yöntemi, modelin kalitesini artırmak için "birkaç temel tahmin edicinin tahminlerini birleştirir". Örneğimizde Random Trees ve AdaBoost kullandık. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), bir ortalama alma yöntemi olarak, aşırı öğrenmeyi önlemek için rastgelelik içeren bir 'karar ağaçları' 'ormanı' oluşturur. n_estimators parametresi ağaç sayısına ayarlanır.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) bir sınıflandırıcıyı veri kümesine uydurur, ardından aynı veri kümesine bu sınıflandırıcının kopyalarını uydurur. Yanlış sınıflandırılan öğelerin ağırlıklarına odaklanır ve sonraki sınıflandırıcının hatayı düzeltmesi için uyarlamayı ayarlar.

---

## 🚀Meydan okuma

Bu tekniklerin her birinde ayarlayabileceğiniz çok sayıda parametre vardır. Her birinin varsayılan parametrelerini araştırın ve bunları değiştirmenin modelin kalitesi açısından ne anlama geleceğini düşünün.

## [Ders sonrası sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Gözden geçirme ve bireysel çalışma

Bu derslerde pek çok teknik terim var; gözden geçirmek için biraz zaman ayırın: [bu listeyi](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) yararlı terimlerden oluşan!

## Ödev 

[Parametrelerle oynama](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->