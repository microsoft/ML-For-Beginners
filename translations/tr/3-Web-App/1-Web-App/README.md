# Bir ML Modeli Kullanmak için Web Uygulaması Oluşturun

Bu derste, dünyamızın dışından gelen bir veri kümesiyle bir ML modeli eğiteceksiniz: _son yüzyıldaki UFO gözlemleri_, NUFORC'un veritabanından alınmıştır.

Şunları öğreneceksiniz:

- Eğitilmiş bir modeli 'pickle' ile serileştirmeyi
- Bu modeli bir Flask uygulamasında kullanmayı

Verileri temizlemek ve modelimizi eğitmek için not defterlerini kullanmaya devam edeceğiz. Ancak bir modeli, tabiri caizse, 'gerçek dünyada' kullanmayı; yani bir web uygulamasında kullanmayı keşfederek süreci bir adım ileri taşıyabilirsiniz.

Bunu yapmak için Flask kullanarak bir web uygulaması oluşturmanız gerekir.

## [Ders öncesi sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Uygulama oluşturma

Makine öğrenmesi modellerini kullanacak web uygulamaları oluşturmanın çeşitli yolları vardır. Web mimariniz, modelinizin eğitilme şeklini etkileyebilir. Veri bilimi ekibinin bir model eğittiği ve bu modeli bir uygulamada kullanmanızı istediği bir şirkette çalıştığınızı düşünün.

### Dikkat edilmesi gerekenler

Sormanız gereken birçok soru var:

- **Bu bir web uygulaması mı, yoksa mobil uygulama mı?** Bir mobil uygulama geliştiriyorsanız veya modeli IoT bağlamında kullanmanız gerekiyorsa, [TensorFlow Lite](https://www.tensorflow.org/lite/) kullanabilir ve modeli bir Android veya iOS uygulamasında çalıştırabilirsiniz.
- **Model nerede bulunacak?** Bulutta mı, yoksa yerel olarak mı?
- **Çevrimdışı destek.** Uygulamanın çevrimdışı çalışması gerekiyor mu?
- **Modeli eğitmek için hangi teknoloji kullanıldı?** Seçilen teknoloji, kullanmanız gereken araçları etkileyebilir.
    - **TensorFlow kullanma.** Örneğin TensorFlow kullanarak bir model eğitiyorsanız, bu ekosistem TensorFlow modelini bir web uygulamasında kullanmak üzere dönüştürme olanağı sunar. Bunun için [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch kullanma.** Şu tür bir kitaplık kullanarak bir model oluşturuyorsanız: [PyTorch](https://pytorch.org/), modeli şu biçimde dışa aktarma seçeneğiniz vardır: [ONNX](https://onnx.ai/) (Open Neural Network Exchange) biçimi. Bu biçim, [Onnx Runtime](https://www.onnxruntime.ai/)kullanabilen JavaScript web uygulamalarında kullanılabilir. Bu seçenek, Scikit-learn ile eğitilmiş bir model için ilerideki bir derste ele alınacaktır.
    - **Lobe.ai veya Azure Custom Vision kullanma.** Şu tür bir ML SaaS (Hizmet olarak Yazılım) sistemi kullanıyorsanız: [Lobe.ai](https://lobe.ai/) veya [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) modeli eğitmek için bu tür yazılımlar, modelin birçok platform için dışa aktarılmasını sağlar. Buna, çevrimiçi uygulamanızın bulutta sorgulayabileceği özel bir API oluşturmak da dahildir.

Ayrıca, modelin kendisini bir web tarayıcısında eğitebilecek eksiksiz bir Flask web uygulaması oluşturabilirsiniz. Bu, JavaScript bağlamında TensorFlow.js kullanılarak da yapılabilir.

Bizim amacımız açısından, Python tabanlı not defterleriyle çalıştığımız için, eğitilmiş bir modeli böyle bir not defterinden Python ile oluşturulmuş bir web uygulamasının okuyabileceği biçime aktarmak için gereken adımları inceleyelim.

## Araçlar

Bu görev için Python üzerinde çalışan iki araca ihtiyacınız var: Flask ve Pickle.

✅ Nedir [Flask](https://palletsprojects.com/p/flask/)? Oluşturucularının 'mikro çatı' olarak tanımladığı Flask, web sayfaları oluşturmak için Python ve bir şablon motoru kullanarak web çatılarına ait temel özellikleri sunar. Flask ile uygulama geliştirme pratiği yapmak için [bu Learn modülüne](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) göz atın.

✅ Nedir [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒, Python nesne yapılarını serileştiren ve serileştirmeyi geri alan bir Python modülüdür. Bir modeli 'pickle' ile serileştirdiğinizde, modelin yapısını web'de kullanmak üzere serileştirir veya düzleştirirsiniz. Dikkatli olun: pickle doğası gereği güvenli değildir; bu nedenle bir dosyayı 'un-pickle' etmeniz istendiğinde dikkatli davranın. Pickle ile serileştirilmiş bir dosyanın uzantısı `.pkl`.

## Alıştırma - verilerinizi temizleyin

Bu derste, [NUFORC](https://nuforc.org) (The National UFO Reporting Center)tarafından derlenen 80.000 UFO gözlemine ait verileri kullanacaksınız. Bu veriler, örneğin şu tür ilginç UFO gözlemi açıklamaları içeriyor:

- **Uzun örnek açıklama.** "Gece vakti çimenlik bir alana ışık huzmesi düşer ve içinden bir adam çıkar; adam Texas Instruments otoparkına doğru koşar."
- **Kısa örnek açıklama.** "ışıklar bizi kovaladı".

Şu [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) elektronik tablosunda şu konularla ilgili sütunlar bulunur: `city`, `state` ve `country` gözlemin gerçekleştiği yer, nesnenin `shape` ve `latitude` bilgileri. `longitude`.

Bu derse eklenmiş boş [not defterinde](notebook.ipynb) :

1. içe aktarın `pandas`, `matplotlib`ve `numpy` önceki derslerde yaptığınız gibi, ufos elektronik tablosunu içe aktarın. Örnek bir veri kümesine göz atabilirsiniz:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos verilerini yeni başlıklarla küçük bir DataFrame'e dönüştürün. İçindeki benzersiz değerleri kontrol edin: `Country` alan.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Şimdi, eksik değerleri kaldırıp yalnızca 1-60 saniye arasındaki gözlemleri içe aktararak üzerinde çalışmamız gereken veri miktarını azaltabilirsiniz:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn'ün `LabelEncoder` kitaplığını içe aktararak ülke metin değerlerini sayıya dönüştürün:

    ✅ LabelEncoder verileri alfabetik sıraya göre kodlar

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Verileriniz şöyle görünmelidir:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Alıştırma - modelinizi oluşturun

Şimdi verileri eğitim ve test gruplarına ayırarak modeli eğitmeye hazırlanabilirsiniz.

1. Eğitmek istediğiniz üç özelliği X vektörünüz olarak seçin; y vektörü ise `Country`olacaktır. Girdi olarak `Seconds`, `Latitude` ve `Longitude` sağlayıp karşılığında bir ülke kimliği elde edebilmek istiyorsunuz.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Modelinizi lojistik regresyon kullanarak eğitin:

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

Doğruluk fena değil **(yaklaşık %95)**, şaşırtıcı değil, çünkü `Country` ve `Latitude/Longitude` birbiriyle ilişkili.

Oluşturduğunuz model pek çığır açıcı değil; çünkü bir `Country` değerini, onun `Latitude` ve `Longitude`bilgilerinden çıkarabilmeniz gerekir. Ancak temizlediğiniz ve dışa aktardığınız ham verilerle model eğitmeyi, ardından bu modeli bir web uygulamasında kullanmayı denemek iyi bir alıştırmadır.

## Alıştırma - modelinizi 'pickle' ile serileştirin

Şimdi modelinizi _pickle ile serileştirme_ zamanı! Bunu birkaç satır kodla yapabilirsiniz. Modeliniz _pickle ile serileştirildikten sonra,_, pickle ile serileştirilmiş modelinizi yükleyin ve saniye, enlem ve boylam değerlerini içeren örnek bir veri dizisiyle test edin:

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Model şu değeri döndürür: **'3'**, Birleşik Krallık'ın ülke kodu olan '3'. Vay canına!! 👽

Yalnızca kendiniz oluşturduğunuz veya güvenilir bir kaynaktan edindiğiniz pickle dosyalarını yükleyin: bir pickle dosyasını yüklemek Python kodu çalıştırabilir. Kitaplık sürümlerinin eşleşmesi için modeli, Flask'ta kullanacağınız Python ortamında eğitip kaydedin.

> **Bunu yerel bir öğrenme demosu olarak kullanın.** Uygulama şunu ayarlar: `debug=False`, ancak Flask'ın yerleşik geliştirme sunucusu hâlâ üretim ortamı için değil, yerel pratik içindir. Bunu herkese açık bir hizmet olarak sunmayın; dağıtım için [Flask'ın üretim ortamına yönelik yönergelerini](https://flask.palletsprojects.com/en/stable/deploying/).

## Alıştırma - bir Flask uygulaması oluşturun

Şimdi modelinizi çağırıp benzer sonuçlar döndüren, ancak görsel açıdan daha hoş bir Flask uygulaması oluşturabilirsiniz.

1. Önce şu adlı bir klasör oluşturun: **web-app** şu dosyanın yanına: _notebook.ipynb_ içinde _ufo-model.pkl_ dosyasının bulunduğu dosyanın.

1. Bu klasörün içinde üç klasör daha oluşturun: **static**, içinde bir klasör **css** bulunsun ve **templates**. Artık aşağıdaki dosya ve dizinlere sahip olmalısınız:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Tamamlanmış uygulamayı görmek için çözüm klasörüne bakın

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Oluşturulacak ilk dosya _web-app_ klasöründeki dosya **requirements.txt** dosyasıdır. JavaScript uygulamasındaki _package.json_ gibi bu dosya da uygulamanın gereksinim duyduğu bağımlılıkları listeler. Şu dosyaya **requirements.txt** satırları ekleyin:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Şimdi şu dizine gidip bu dosyayı çalıştırın: _web-app_:

    ```bash
    cd web-app
    ```

1. Terminalinize şunu yazın: `pip install`, böylece listelenen kitaplıklar _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. dosyasına yüklenir.

    1. Şimdi uygulamayı tamamlamak için üç dosya daha oluşturabilirsiniz: **app.py** dosyasını kök dizinde oluşturun.
    2. Oluşturun: **index.html** şu _templates_ dizininin içinde.
    3. Oluşturun: **styles.css** şu _static/css_ dizininin içinde.

1. Şu dosyaya stiller ekleyin: _styles.css_ dosyasına birkaç stil ekleyin:

    ```css
    body {
    	width: 100%;
    	height: 100%;
    	font-family: 'Helvetica';
    	background: black;
    	color: #fff;
    	text-align: center;
    	letter-spacing: 1.4px;
    	font-size: 30px;
    }
    
    input {
    	min-width: 150px;
    }
    
    .grid {
    	width: 300px;
    	border: 1px solid #2d2d2d;
    	display: grid;
    	justify-content: center;
    	margin: 20px auto;
    }
    
    .box {
    	color: #fff;
    	background: #2d2d2d;
    	padding: 12px;
    	display: inline-block;
    }
    ```

1. Ardından şu dosyayı oluşturun: _index.html_ :

    ```html
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>🛸 UFO Appearance Prediction! 👽</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='css/styles.css') }}">
      </head>
    
      <body>
        <div class="grid">
    
          <div class="box">
    
            <p>According to the number of seconds, latitude and longitude, which country is likely to have reported seeing a UFO?</p>
    
            <form action="{{ url_for('predict')}}" method="post">
              <input type="number" name="seconds" placeholder="Seconds" required="required" min="1" max="60" step="any" />
              <input type="number" name="latitude" placeholder="Latitude" required="required" min="-90" max="90" step="any" />
              <input type="number" name="longitude" placeholder="Longitude" required="required" min="-180" max="180" step="any" />
              <button type="submit" class="btn">Predict country where the UFO is seen</button>
            </form>
    
            <p>{{ prediction_text }}</p>
    
          </div>
    
        </div>
    
      </body>
    </html>
    ```

    Bu dosyadaki şablon kullanımına göz atın. Tahmin metni gibi uygulama tarafından sağlanacak değişkenlerin çevresindeki 'mustache' söz dizimine dikkat edin: `{{}}`. Ayrıca tahmini şu adrese gönderen bir form da vardır: `/predict` yoluna.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Şu dosyaya `app.py` ekleyin:

    ```python
    import math
    import pickle
    from pathlib import Path
    
    import pandas as pd
    from flask import Flask, request, render_template

    app = Flask(__name__)
    
    model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run notebook.ipynb in the directory "
            "above web-app to train and save your own model before starting the app."
        )
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    
    
    @app.route("/")
    def home():
        return render_template("index.html")
    
    
    @app.route("/predict", methods=["POST"])
    def predict():
        fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
        error = (
            "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
            "latitude (-90 to 90), and longitude (-180 to 180)."
        )
        if set(request.form) != set(fields) or any(
            len(request.form.getlist(field)) != 1 for field in fields
        ):
            return render_template("index.html", prediction_text=error), 400

        features = []
        for field, (minimum, maximum) in fields.items():
            try:
                value = float(request.form[field])
            except ValueError:
                return render_template("index.html", prediction_text=error), 400
            if not math.isfinite(value) or not minimum <= value <= maximum:
                return render_template("index.html", prediction_text=error), 400
            features.append(value)

        final_features = pd.DataFrame(
            [features], columns=["Seconds", "Latitude", "Longitude"]
        )
        prediction = model.predict(final_features)
    
        output = prediction[0]
    
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
        return render_template(
            "index.html", prediction_text="Likely country: {}".format(countries[output])
        )
    
    
    if __name__ == "__main__":
        app.run(debug=False)
    ```

    > 💡 İpucu: Bu örnekte hata ayıklama modunu kapalı tutun. Flask'ın yerleşik sunucusu üretim ortamında barındırma için değil, yerel öğrenme içindir.

Şunu çalıştırırsanız: `python app.py` veya `python3 app.py` web sunucunuz yerel olarak başlar ve UFO'ların nerede görüldüğüne ilişkin merak ettiğiniz sorunun yanıtını almak için kısa bir form doldurabilirsiniz!

Bunu yapmadan önce, şu dosyanın bölümlerine göz atın: `app.py`:

1. Önce bağımlılıklar yüklenir ve uygulama başlatılır.
1. Ardından model içe aktarılır.
1. Sonra index.html ana sayfa yolunda oluşturulur.

Şu `/predict` yolunda, form gönderildiğinde birkaç işlem gerçekleşir:

1. Uygulama, formun adı belirtilen her alan için tam olarak bir değer içerdiğini denetler. Saniye değeri, eğitim verileriyle uyumlu olarak 1 ile 60 arasında olmalıdır; enlem -90 ile 90 derece, boylam ise -180 ile 180 derece arasında olmalıdır. Ondalık değerlere izin verilir. Eksik, fazladan, yinelenen, sayısal olmayan, sonlu olmayan veya aralık dışındaki değerlerde form bir açıklamayla birlikte HTTP `400` (bad request).
1. durum koduyla geri döndürülür. Geçerli değerler, eğitim verileriyle aynı sütun adlarına ve sıralamasına sahip tek satırlı bir DataFrame'e yerleştirilir: `Seconds`, `Latitude`, `Longitude`. Gönderilen form alanlarının sırası, özelliklerin anlamını değiştirmez.
2. Görüntülemek istediğimiz ülkeler, tahmin edilen ülke kodlarından okunabilir metinlere dönüştürülerek yeniden oluşturulur ve bu değer şablonda işlenmek üzere index.html dosyasına gönderilir.

Flask ve pickle ile serileştirilmiş bir model kullanmak görece kolaydır. En zor kısım, tahmin almak için modele gönderilmesi gereken verinin biçimini anlamaktır. Bu tamamen modelin nasıl eğitildiğine bağlıdır. Bu modele tahmin yaptırmak için sırayla üç veri noktası girmek gerekir.

Tamamlanmış örneği denetlemek için, ders dizininden `python -m unittest discover -s solution/web-app -p test_app.py -v` çalıştırın. Testler, çözüm not defterindeki Python hücrelerini geçici bir kopyada çalıştırır, kendi modellerini oluşturur ve geçerli tahminleri, alan sıralamasını, geçersiz girdileri, model konumunu ve hata ayıklama ayarını denetler. Modelinizin veya not defterinizin üzerine yazmazlar.

Profesyonel bir ortamda, modeli eğiten kişilerle modeli bir web veya mobil uygulamada kullanan kişiler arasında iyi iletişimin ne kadar gerekli olduğunu görebilirsiniz. Bizim durumumuzda bu kişi yalnızca bir kişi: siz!

---

## 🚀 Meydan okuma

Bir not defterinde çalışıp modeli Flask uygulamasına aktarmak yerine, modeli doğrudan Flask uygulamasının içinde eğitebilirsiniz! Not defterindeki Python kodunuzu, belki verileriniz temizlendikten sonra, uygulama içinden modeli eğitmek üzere şu adlı bir rotada dönüştürmeyi deneyin: `train`. Bu yöntemi izlemenin artıları ve eksileri nelerdir?

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Gözden Geçirme ve Bireysel Çalışma

ML modellerini kullanacak bir web uygulaması oluşturmanın birçok yolu vardır. Makine öğreniminden yararlanan bir web uygulaması geliştirmek için JavaScript veya Python kullanabileceğiniz yolların bir listesini yapın. Mimariyi göz önünde bulundurun: Model uygulamanın içinde mi kalmalı, yoksa bulutta mı çalışmalı? İkincisi söz konusuysa modele nasıl erişirsiniz? Uygulamalı bir ML web çözümü için mimari bir model çizin.

## Ödev

[Farklı bir model deneyin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->