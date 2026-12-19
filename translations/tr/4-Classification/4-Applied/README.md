# Bir Mutfak Öneri Web Uygulaması Oluşturun

Bu derste, önceki derslerde öğrendiğiniz bazı teknikleri ve bu seri boyunca kullandığımız lezzetli mutfak veri kümesini kullanarak bir sınıflandırma modeli oluşturacaksınız. Ayrıca, kaydedilmiş bir modeli kullanmak için Onnx'in web çalışma zamanından yararlanan küçük bir web uygulaması geliştireceksiniz.

Makine öğreniminin en yararlı pratik kullanım alanlarından biri öneri sistemleri oluşturmaktır ve bugün bu yönde ilk adımı atabilirsiniz!

[![Bu web uygulamasını tanıtalım](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Videoyu izlemek için yukarıdaki görsele tıklayın: Jen Looper, sınıflandırılmış mutfak verilerini kullanarak bir web uygulaması oluşturuyor

## [Ders öncesi sınav](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Bu derste şunları öğreneceksiniz:

- Bir model oluşturup Onnx modeli olarak kaydetmeyi
- Modeli incelemek için Netron kullanmayı
- Çıkarım yapmak üzere modelinizi bir web uygulamasında kullanmayı

## Modelinizi oluşturun

Uygulamalı makine öğrenimi sistemleri oluşturmak, bu teknolojilerden iş sistemlerinizde yararlanmanın önemli bir parçasıdır. Modelleri web uygulamalarınızda kullanabilir (ve böylece gerekirse çevrimdışı bir bağlamda da çalıştırabilirsiniz) Onnx kullanarak.

Bir [önceki derste](../../3-Web-App/1-Web-App/README.md), UFO gözlemleri hakkında bir Regresyon modeli oluşturdunuz, modeli "pickle" ile serileştirdiniz ve bir Flask uygulamasında kullandınız. Bu mimariyi bilmek çok yararlı olsa da, tam kapsamlı bir Python uygulamasıdır ve gereksinimleriniz arasında bir JavaScript uygulaması kullanmak da olabilir. 

Bu derste, çıkarım yapmak için JavaScript tabanlı temel bir sistem oluşturabilirsiniz. Ancak önce bir model eğitmeniz ve Onnx ile kullanılacak biçime dönüştürmeniz gerekir.

## Alıştırma - sınıflandırma modeli eğitme

Önce, temizlenmiş ve kullandığımız mutfaklar veri kümesini kullanarak bir sınıflandırma modeli eğitin. 

1. Yararlı kitaplıkları içe aktararak başlayın:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Dönüştürmeye yardımcı olması için '[skl2onnx](https://onnx.ai/sklearn-onnx/)' gerekir; bu kitaplık Scikit-learn modelinizi Onnx biçimine dönüştürmenizi sağlar.

1. Ardından, önceki derslerde yaptığınız gibi, bir CSV dosyasını şu yöntemi kullanarak okuyup verileriniz üzerinde çalışın: `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. İlk iki gereksiz sütunu kaldırın ve kalan verileri 'X' olarak kaydedin:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Etiketleri 'y' olarak kaydedin:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Eğitim sürecini başlatın

İyi doğruluk sağlayan 'SVC' kitaplığını kullanacağız.

1. Scikit-learn'den uygun kitaplıkları içe aktarın:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Sınıf oranlarını koruyarak eğitim ve test kümelerini ayırın, ardından yalnızca eğitim kümesini dengeleyin:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    SMOTE'u bölmeden önce uygulamak bilgi sızıntısına yol açabilir ve değerlendirme puanlarını yapay biçimde yükseltebilir. Test kümesini değiştirmeyin: Bu kümede yalnızca özgün tarifler, doğal sınıf dağılımlarıyla yer almalıdır.

1. Önceki derste yaptığınız gibi bir SVC Sınıflandırma modeli oluşturun:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Şimdi, modelinizi şu işlevi çağırarak test edin: `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Modelin kalitesini kontrol etmek için bir sınıflandırma raporu yazdırın:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Özgün test tarifleri için örnek bir rapor aşağıda verilmiştir (sonuçlar kitaplık sürümlerine göre değişebilir):

    ```output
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

### Modelinizi Onnx'e dönüştürün

Dönüştürme işlemini doğru Tensor sayısıyla yaptığınızdan emin olun. Bu veri kümesinde listelenmiş 380 malzeme var; bu nedenle bu sayıyı şurada belirtmeniz gerekir: `FloatTensorType`:

1. 380 Tensor sayısıyla dönüştürün.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx'i oluşturup dosya olarak kaydedin **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Dönüştürme betiğinizde [options](https://onnx.ai/sklearn-onnx/parameterized.html) seçeneklerini kullanabileceğinizi unutmayın. Bu durumda 'nocl' seçeneğini True, 'zipmap' seçeneğini ise False olarak belirttik. Bu bir sınıflandırma modeli olduğundan, sözlük listesi oluşturan ZipMap'i kaldırma seçeneğiniz vardır (gerekli değildir). `nocl` modelde sınıf bilgilerinin bulunmasını ifade eder. Şunu ayarlayarak modelinizin boyutunu küçültün: `nocl` 'True' olarak. 

Not defterinin tamamını çalıştırdığınızda bir Onnx modeli oluşturulup bu klasöre kaydedilir.

## Modelinizi görüntüleyin

Onnx modelleri Visual Studio Code'da pek görünür değildir; ancak birçok araştırmacının modeli görselleştirip doğru oluşturulduğunu denetlemek için kullandığı çok iyi ve ücretsiz bir yazılım vardır. Şunu indirin: [Netron](https://github.com/lutzroeder/Netron) ve model.onnx dosyanızı açın. Basit modelinizin görselleştirilmiş hâlini, 380 girdisi ve sınıflandırıcısıyla birlikte görebilirsiniz:

![Netron görseli](../../../../translated_images/tr/netron.a05f39410211915e.webp)

Netron, modellerinizi görüntülemek için kullanışlı bir araçtır.

Artık bu kullanışlı modeli bir web uygulamasında kullanmaya hazırsınız. Buzdolabınıza baktığınızda ve modelinizin belirlediği belirli bir mutfağı pişirmek için artan malzemelerinizin hangi birleşimini kullanabileceğinizi anlamaya çalıştığınızda işinize yarayacak bir uygulama oluşturalım.

## Bir öneri web uygulaması oluşturun

Modelinizi doğrudan bir web uygulamasında kullanabilirsiniz. Bu mimari, modeli yerel olarak, hatta gerekirse çevrimdışı çalıştırmanıza da olanak tanır. Önce, aynı klasörde bir `index.html` dosyası oluşturun; bu klasörde `model.onnx` dosyanızı saklamıştınız.

1. Bu dosyada _index.html_, aşağıdaki işaretlemeyi ekleyin:

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. Şimdi, `body` etiketlerinin içinde, bazı malzemeleri yansıtan onay kutularından oluşan bir listeyi göstermek için biraz işaretleme ekleyin:

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    Her onay kutusuna bir değer verildiğine dikkat edin. Bu değer, veri kümesine göre malzemenin bulunduğu dizini gösterir. Örneğin Apple, bu alfabetik listede beşinci sütunda yer alır; saymaya 0'dan başladığımız için değeri '4'tür. Bir malzemenin dizinini bulmak için [malzemeler e-tablosuna](../../../../4-Classification/data/ingredient_indexes.csv) bakabilirsiniz.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Önce, [Onnx Runtime'ı](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > içe aktarın. Onnx Runtime, optimizasyonlar ve kullanım için bir API de sunarak Onnx modellerinizi çok çeşitli donanım platformlarında çalıştırmanızı sağlar.

1. Runtime yerleştirildikten sonra onu çağırabilirsiniz:

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

Bu kodda birkaç işlem yapılıyor:

1. 380 olası değerden oluşan bir dizi oluşturdunuz (1 veya 0) değerlerinden oluşan bu dizi, malzeme onay kutusunun işaretli olup olmamasına bağlı olarak modele çıkarım için ayarlanıp gönderilir.
2. Onay kutularından oluşan bir dizi oluşturdunuz ve işaretli olup olmadıklarını belirlemek için bir yöntem kullandınız. Bu yöntem, `init` uygulama başlatıldığında çağrılan bir işlevde çalışır. Bir onay kutusu işaretlendiğinde `ingredients` dizisi seçilen malzemeyi yansıtacak şekilde değiştirilir.
3. İşaretli herhangi bir onay kutusu olup olmadığını denetleyen bir `testCheckboxes` işlevi oluşturdunuz.
4. Düğmeye basıldığında bir `startInference` işlevi kullanırsınız; herhangi bir onay kutusu işaretliyse çıkarım işlemini başlatırsınız.
5. Çıkarım sürecinde şunlar yer alır:
   1. Modelin eşzamansız olarak yüklenmesini ayarlama
   2. Modele gönderilecek bir Tensor yapısı oluşturma
   3. Şunu yansıtan 'feeds' oluşturma: `float_input` modelinizi eğitirken oluşturduğunuz input (bu adı Netron ile doğrulayabilirsiniz)
   4. 'feeds' değerlerini modele gönderme ve yanıt bekleme

## Uygulamanızı test edin

index.html dosyanızın bulunduğu klasörde Visual Studio Code'da bir terminal oturumu açın. Şunun [http-server](https://www.npmjs.com/package/http-server) global olarak yüklü olduğundan emin olun ve istemde `http-server` yazın. Bir localhost sayfası açılmalı ve web uygulamanızı görüntüleyebilmelisiniz. Farklı malzemelere göre hangi mutfağın önerildiğini kontrol edin:

![malzeme web uygulaması](../../../../translated_images/tr/web-app.4c76450cabe20036.webp)

Tebrikler, birkaç alan içeren bir 'öneri' web uygulaması oluşturdunuz. Bu sistemi geliştirmek için biraz zaman ayırın!
## 🚀Meydan Okuma

Web uygulamanız oldukça basit; bu nedenle [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) verilerindeki malzemeleri ve dizinlerini kullanarak geliştirmeye devam edin. Belirli bir ulusal yemeği hazırlamak için hangi lezzet birleşimleri işe yarar?

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Gözden Geçirme ve Bireysel Çalışma

Bu derste yiyecek malzemeleri için bir öneri sistemi oluşturmanın yararına yalnızca kısaca değindik; ancak makine öğrenimi uygulamalarının bu alanı örnekler açısından oldukça zengindir. Bu sistemlerin nasıl oluşturulduğu hakkında daha fazla bilgi edinin:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Ödev 

[Yeni bir öneri sistemi oluşturun](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->