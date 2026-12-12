# Bir ML Modelini Kullanmak İçin Web Uygulaması Oluşturma

Bu derste, dünya dışı bir veri kümesiyle bir ML modeli eğiteceksiniz&#58; _geçen yüzyıldaki UFO gözlemleri_, NUFORC&#39;ın veri tabanından alınmıştır&#46;

Şunları öğreneceksiniz&#58;

- Eğitilmiş bir modeli nasıl &#39;pickle&#39; dosyasına dönüştüreceğinizi
- Bu modeli bir Flask uygulamasında nasıl kullanacağınızı

Verileri temizlemek ve modelimizi eğitmek için not defterlerini kullanmaya devam edeceğiz; ancak süreci bir adım öteye taşıyarak, tabiri caizse modeli &#39;gerçek dünyada&#39;, yani bir web uygulamasında kullanmayı keşfedebilirsiniz&#46;

Bunu yapmak için Flask kullanarak bir web uygulaması oluşturmanız gerekir&#46;

## [Ders öncesi sınav](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Uygulama oluşturma

Makine öğrenmesi modellerini kullanacak web uygulamaları oluşturmanın çeşitli yolları vardır&#46; Web mimariniz, modelinizin nasıl eğitildiğini etkileyebilir&#46; Veri bilimi grubunun bir uygulamada kullanmanızı istediği bir modeli eğittiği bir şirkette çalıştığınızı düşünün&#46;

### Dikkat edilmesi gerekenler

Kendinize sormanız gereken birçok soru vardır&#58;

- **Bu bir web uygulaması mı, yoksa mobil uygulama mı?** Bir mobil uygulama geliştiriyorsanız veya modeli bir IoT bağlamında kullanmanız gerekiyorsa, [TensorFlow Lite](https://www.tensorflow.org/lite/) kullanabilir ve modeli bir Android veya iOS uygulamasında kullanabilirsiniz&#46;
- **Model nerede bulunacak?** Bulutta mı, yoksa yerel olarak mı?
- **Çevrimdışı destek.** Uygulamanın çevrimdışı çalışması gerekiyor mu?
- **Modeli eğitmek için hangi teknoloji kullanıldı?** Seçilen teknoloji, kullanmanız gereken araçları etkileyebilir&#46;
    - **TensorFlow kullanımı.** Örneğin, TensorFlow kullanarak bir model eğitiyorsanız, bu ekosistem TensorFlow modelini bir web uygulamasında kullanılmak üzere dönüştürme olanağı sunar; bunun için [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch kullanımı.** Şu tür bir kitaplık kullanarak model oluşturuyorsanız&#58; [PyTorch](https://pytorch.org/), modeli şu biçimde dışa aktarma seçeneğiniz vardır&#58; [ONNX](https://onnx.ai/) (Open Neural Network Exchange) biçimi&#46; Böylece modeli, [Onnx Runtime](https://www.onnxruntime.ai/)kullanabilen JavaScript web uygulamalarında kullanabilirsiniz&#46; Bu seçenek, Scikit&#45;learn ile eğitilmiş bir model için gelecek bir derste ele alınacaktır&#46;
    - **Lobe&#46;ai veya Azure Custom Vision kullanımı.** Bir ML SaaS (Hizmet Olarak Yazılım) sistemi, örneğin [Lobe.ai](https://lobe.ai/) veya [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) kullanarak model eğitiyorsanız, bu tür yazılımlar modeli birçok platform için dışa aktarma yolları sunar&#46; Bunlar arasında, çevrimiçi uygulamanızın bulutta sorgulayabileceği özel bir API oluşturmak da bulunur&#46;

Modeli web tarayıcısında eğitebilecek eksiksiz bir Flask web uygulaması oluşturma olanağınız da var&#46; Bu, JavaScript bağlamında TensorFlow&#46;js kullanılarak da yapılabilir&#46;

Bu ders kapsamında Python tabanlı not defterleriyle çalıştığımız için, eğitilmiş bir modeli böyle bir not defterinden Python ile oluşturulmuş bir web uygulamasının okuyabileceği biçime aktarmak için izlemeniz gereken adımları inceleyelim&#46;

## Araç

Bu görev için Python üzerinde çalışan iki araca ihtiyacınız var&#58; Flask ve Pickle&#46;

✅ Nedir [Flask](https://palletsprojects.com/p/flask/)? Oluşturucuları tarafından &#39;mikro çerçeve&#39; olarak tanımlanan Flask, web sayfaları oluşturmak için Python ve bir şablon motoru kullanarak web çerçevelerinin temel özelliklerini sunar&#46; Flask ile uygulama oluşturma pratiği yapmak için [bu Learn modülüne](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) göz atın&#46;

✅ Nedir [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒, bir Python nesne yapısını serileştiren ve serileştirmeyi geri alan bir Python modülüdür&#46; Bir modeli &#39;pickle&#39; dosyasına dönüştürdüğünüzde, web&#39;de kullanmak üzere yapısını serileştirir veya düzleştirirsiniz&#46; Dikkatli olun&#58; pickle doğası gereği güvenli değildir; bu nedenle bir dosyayı &#39;un&#45;pickle&#39; etmeniz istenirse dikkatli olun&#46; Pickle dosyalarının uzantısı `.pkl`.

## Alıştırma &#45; verilerinizi temizleyin

Bu derste, [NUFORC](https://nuforc.org) (The National UFO Reporting Center)tarafından derlenen 80&#46;000 UFO gözlemine ait verileri kullanacaksınız&#46; Bu verilerde UFO gözlemlerine ilişkin bazı ilginç açıklamalar bulunuyor&#46; Örneğin&#58;

- **Uzun açıklama örneği.** &#34;Gece vakti çimenlik bir alana ışık huzmesi düşer; bir adam bu ışığın içinden çıkar ve Texas Instruments otoparkına doğru koşar&#46;&#34;
- **Kısa açıklama örneği.** &#34;ışıklar bizi kovaladı&#34;&#46;

Bu [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) tablosunda, şu konulara ilişkin sütunlar bulunuyor&#58; `city`, `state` ve `country` gözlemin gerçekleştiği yer, nesnenin `shape` ve `latitude` ile `longitude`.

Bu derse dahil edilen boş [not defterinde](notebook.ipynb) &#58;

1. import `pandas`, `matplotlib`ve `numpy` önceki derslerde yaptığınız gibi, ufo tablosunu içe aktarın&#46; Örnek bir veri kümesine göz atabilirsiniz&#58;

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos verilerini yeni başlıklarla küçük bir veri çerçevesine dönüştürün&#46; Şu alandaki benzersiz değerleri kontrol edin&#58; `Country` alanı&#46;

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Şimdi, tüm boş değerleri bırakarak ve yalnızca 1&#45;60 saniye arasındaki gözlemleri içe aktararak üzerinde çalışmamız gereken veri miktarını azaltabilirsiniz&#58;

    ```python
    ufos.dropna(inplace=True)
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Metin biçimindeki ülke değerlerini sayıya dönüştürmek için Scikit&#45;learn&#39;ün `LabelEncoder` kitaplığını içe aktarın&#58;

    ✅ LabelEncoder verileri alfabetik sıraya göre kodlar

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Verileriniz şöyle görünmeli&#58;

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Alıştırma &#45; modelinizi oluşturun

Şimdi, verileri eğitim ve test gruplarına bölerek modeli eğitmeye hazırlanabilirsiniz&#46;

1. Eğitim için kullanmak istediğiniz üç özelliği X vektörü olarak seçin; y vektörü ise `Country`olacaktır&#46; Girdi olarak `Seconds`, `Latitude` ve `Longitude` verip karşılığında bir ülke kimliği alabilmek istiyorsunuz&#46;

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Modelinizi lojistik regresyon kullanarak eğitin&#58;

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

Doğruluk oranı fena değil **(yaklaşık %95)**, şaşırtıcı değil, çünkü `Country` ve `Latitude/Longitude` birbiriyle ilişkili&#46;

Oluşturduğunuz model pek çığır açıcı değil; çünkü bir `Country` değerini `Latitude` ve `Longitude`değerinden çıkarabilmeniz gerekir&#46; Yine de bu, temizlediğiniz ham verilerle model eğitmek, modeli dışa aktarmak ve ardından bir web uygulamasında kullanmak için iyi bir alıştırmadır&#46;

## Alıştırma &#45; modelinizi &#39;pickle&#39; dosyasına dönüştürün

Şimdi, modelinizi _pickle_ dosyasına dönüştürme zamanı! Bunu birkaç satır kodla yapabilirsiniz&#46; Modeliniz _pickle dosyasına dönüştürüldükten sonra,_, pickle dosyasındaki modelinizi yükleyin ve saniye, enlem ve boylam değerlerini içeren örnek bir veri dizisiyle test edin&#46;

```python
import pickle
model_filename = 'ufo-model.pkl'
pickle.dump(model, open(model_filename,'wb'))

model = pickle.load(open('ufo-model.pkl','rb'))
print(model.predict([[50,44,-12]]))
```

Model şu sonucu döndürür&#58; **'3'**, Birleşik Krallık&#39;ın ülke kodu olan &#42;&#42;&#39;3&#39;&#42;&#42;&#46; Vay canına&#33; 👽! 👽

Yalnızca kendinizin oluşturduğu veya güvenilir bir kaynaktan edindiğiniz pickle dosyalarını yükleyin&#58; pickle yüklemek Python kodu çalıştırabilir&#46; Kitaplık sürümlerinin eşleşmesi için modeli Flask&#39;ta kullanacağınız Python ortamında eğitip kaydedin&#46;

## Alıştırma &#45; Flask uygulaması oluşturun

Şimdi modelinizi çağırıp benzer sonuçlar döndürecek, ancak görsel açıdan daha hoş bir Flask uygulaması oluşturabilirsiniz&#46;

1. Önce **web-app** adlı bir klasörü, _notebook.ipynb_ dosyanızın bulunduğu ve _ufo-model.pkl_ dosyanızın yer aldığı klasörün yanına oluşturun&#46;

1. Bu klasörün içinde üç klasör daha oluşturun&#58; **static**, adlı klasörün içinde **css** klasörü ve **templates**. Artık aşağıdaki dosya ve dizinlere sahip olmalısınız&#58;

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Tamamlanmış uygulamanın görünümü için çözüm klasörüne bakın

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. İlk olarak _web-app_ klasöründe oluşturmanız gereken dosya **requirements.txt** dosyasıdır&#46; Bir JavaScript uygulamasındaki _package.json_ dosyası gibi, bu dosya da uygulamanın gerektirdiği bağımlılıkları listeler&#46; Dosyaya **requirements.txt** şu satırları ekleyin&#58;

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Şimdi, _web-app_:

    ```bash
    cd web-app
    ```

1. dizinine gidip terminalinizde `pip install`komutunu yazarak _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. dosyasında listelenen kitaplıkları yükleyin&#46;

    1. Şimdi, uygulamayı tamamlamak için üç dosya daha oluşturabilirsiniz&#58; **app.py** dosyasını kök dizinde oluşturun&#46;
    2. index&#46;html **dosyasını** templates _dizininde oluşturun&#46;_ styles&#46;css
    3. dosyasını **static** dizinindeki _css/klasöründe oluşturun&#46;_ styles&#46;css

1. dosyasını birkaç stil ekleyerek _oluşturun&#58;_ Ardından,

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

1. index&#46;html _dosyasını oluşturun&#58;_ Bu dosyadaki şablonlamaya göz atın&#46; Tahmin metni gibi uygulama tarafından sağlanacak değişkenlerin çevresindeki &#39;mustache&#39; söz dizimine dikkat edin&#58;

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

    &#46; Ayrıca, tahmini `{{}}`rotasına gönderen bir form da var&#46; `/predict` İçine

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. şunu ekleyin&#58; `app.py` 💡 İpucu&#58; Bu örnekte hata ayıklama modunu kapalı tutun&#46; Flask&#39;ın yerleşik sunucusu yerel öğrenme içindir, üretim ortamında barındırma için değil&#46;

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

    > Uygulamanızı

veya `python app.py` komutuyla çalıştırırsanız web sunucunuz yerel olarak başlar ve UFO&#39;ların nerede görüldüğüne ilişkin merak ettiğiniz sorunun yanıtını almak için kısa bir form doldurabilirsiniz `python3 app.py` Bunu yapmadan önce,!

dosyasının ilgili bölümlerine göz atın&#58; `app.py`:

1. Önce bağımlılıklar yüklenir ve uygulama başlatılır&#46;
1. Ardından model içe aktarılır&#46;
1. Sonra, ana rotada index&#46;html oluşturulur&#46;

rotasında form gönderildiğinde birkaç işlem gerçekleşir&#58; `/predict` Uygulama, formun adlandırılmış her alan için tam olarak bir değer içerip içermediğini kontrol eder&#46; Saniye değeri, eğitim verileriyle uyumlu olarak 1 ile 60 arasında olmalıdır; enlem &#45;90 ile 90 derece, boylam ise &#45;180 ile 180 derece arasında olmalıdır&#46; Ondalık değerlere izin verilir&#46; Eksik, fazladan, yinelenen, sayısal olmayan, sonlu olmayan veya izin verilen aralığın dışındaki değerlerde form bir açıklamayla ve HTTP

1. bad request `400` (durum koduyla döndürülür&#46;).
1. Geçerli değerler, eğitim verileriyle aynı sütun adlarına ve sıralamasına sahip tek satırlı bir DataFrame&#39;e yerleştirilir&#58; `Seconds`, `Latitude`, `Longitude`&#46; Gönderilen formdaki alanların sırası, özelliklerin anlamını değiştirmez&#46;
2. Görüntülemek istediğimiz ülkeler, tahmin edilen ülke kodlarından okunabilir metin olarak yeniden oluşturulur ve bu değer, şablonda gösterilmek üzere index&#46;html dosyasına geri gönderilir&#46;

Flask ve pickle dosyasına dönüştürülmüş bir model kullanarak bu şekilde model kullanmak oldukça kolaydır&#46; En zor kısım, tahmin almak için modele gönderilmesi gereken verilerin yapısını anlamaktır&#46; Bu, tamamen modelin nasıl eğitildiğine bağlıdır&#46; Bu modelde tahmin almak için sırayla girilmesi gereken üç veri noktası vardır&#46;

Tamamlanmış örneği kontrol etmek için, `python -m unittest discover -s solution/web-app -p test_app.py -v` bu dersin dizininden çalıştırın&#46; Testler, çözüm not defterindeki Python hücrelerini geçici bir kopyada çalıştırır, kendi modellerini oluşturur ve geçerli tahminleri, alan sıralamasını, geçersiz girdileri, model konumunu ve hata ayıklama ayarını denetler&#46; Modelinizin veya not defterinizin üzerine yazmazlar&#46;

Profesyonel bir ortamda, modeli eğiten kişilerle modeli bir web veya mobil uygulamada kullanan kişiler arasında iyi iletişimin ne kadar gerekli olduğunu görebilirsiniz&#46; Bizim durumumuzda ise tek kişi var&#58; siz!

---

## 🚀 Meydan okuma

Bir not defterinde çalışıp modeli Flask uygulamasına aktarmak yerine, modeli doğrudan Flask uygulamasının içinde eğitebilirsiniz! Not defterindeki Python kodunuzu, belki veriler temizlendikten sonra, dönüştürmeyi deneyin; böylece modeli uygulamanın içinde `train`adlı bir rotada eğitebilirsiniz&#46; Bu yöntemi uygulamanın artıları ve eksileri nelerdir?

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Gözden geçirme ve bireysel çalışma

ML modellerinden yararlanan bir web uygulaması geliştirmenin birçok yolu vardır. Makine öğreniminden yararlanmak için JavaScript veya Python kullanarak web uygulaması geliştirme yollarının bir listesini hazırlayın. Mimariyi göz önünde bulundurun: Model uygulamanın içinde mi kalmalı, yoksa bulutta mı çalışmalı? İkinci seçenek söz konusuysa modele nasıl erişirsiniz? Uygulamalı bir ML web çözümü için mimari bir model çizin.

## Ödev

[Farklı bir modeli deneyin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->