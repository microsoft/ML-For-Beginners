# Bina Aplikasi Web untuk Menggunakan Model ML

Dalam pelajaran ini, anda akan melatih model ML menggunakan set data yang luar biasa: _penampakan UFO sepanjang abad yang lalu_, diperoleh daripada pangkalan data NUFORC.

Anda akan belajar:

- Cara 'pickle' model yang telah dilatih
- Cara menggunakan model itu dalam aplikasi Flask

Kita akan terus menggunakan notebook untuk membersihkan data dan melatih model, tetapi anda boleh melangkah lebih jauh dengan meneroka penggunaan model di luar persekitaran pembangunan, boleh dikatakan: dalam aplikasi web.

Untuk melakukannya, anda perlu membina aplikasi web menggunakan Flask.

## [Kuiz prakuliah](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Membina aplikasi

Terdapat beberapa cara untuk membina aplikasi web yang menggunakan model pembelajaran mesin. Seni bina web anda mungkin mempengaruhi cara model anda dilatih. Bayangkan anda bekerja di sebuah syarikat yang kumpulan sains datanya telah melatih model yang ingin mereka gunakan dalam aplikasi.

### Perkara yang perlu dipertimbangkan

Terdapat banyak soalan yang perlu anda tanyakan:

- **Adakah aplikasi ini aplikasi web atau aplikasi mudah alih?** Jika anda membina aplikasi mudah alih atau perlu menggunakan model dalam konteks IoT, anda boleh menggunakan [TensorFlow Lite](https://www.tensorflow.org/lite/) dan menggunakan model itu dalam aplikasi Android atau iOS.
- **Di manakah model akan ditempatkan?** Dalam awan atau secara setempat?
- **Sokongan luar talian.** Adakah aplikasi perlu berfungsi di luar talian?
- **Teknologi apakah yang digunakan untuk melatih model?** Teknologi yang dipilih mungkin mempengaruhi alatan yang perlu anda gunakan.
    - **Menggunakan TensorFlow.** Contohnya, jika anda melatih model menggunakan TensorFlow, ekosistem itu menyediakan keupayaan untuk menukar model TensorFlow supaya boleh digunakan dalam aplikasi web dengan menggunakan [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Menggunakan PyTorch.** Jika anda membina model menggunakan pustaka seperti [PyTorch](https://pytorch.org/), anda boleh mengeksportnya dalam format [ONNX](https://onnx.ai/) (Open Neural Network Exchange) untuk digunakan dalam aplikasi web JavaScript yang boleh menggunakan [Onnx Runtime](https://www.onnxruntime.ai/). Pilihan ini akan diterokai dalam pelajaran akan datang untuk model yang dilatih menggunakan Scikit-learn.
    - **Menggunakan Lobe.ai atau Azure Custom Vision.** Jika anda menggunakan sistem ML SaaS (Software as a Service) seperti [Lobe.ai](https://lobe.ai/) atau [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) untuk melatih model, perisian jenis ini menyediakan cara untuk mengeksport model bagi pelbagai platform, termasuk membina API tersuai yang boleh ditanya oleh aplikasi dalam talian anda melalui awan.

Anda juga berpeluang membina keseluruhan aplikasi web Flask yang boleh melatih model itu sendiri dalam pelayar web. Ini juga boleh dilakukan menggunakan TensorFlow.js dalam persekitaran JavaScript.

Untuk tujuan kita, memandangkan kita telah menggunakan notebook berasaskan Python, mari terokai langkah-langkah yang perlu anda ambil untuk mengeksport model terlatih daripada notebook sedemikian kepada format yang boleh dibaca oleh aplikasi web yang dibina menggunakan Python.

## Alat

Untuk tugasan ini, anda memerlukan dua alat: Flask dan Pickle, yang kedua-duanya berjalan pada Python.

✅ Apakah [Flask](https://palletsprojects.com/p/flask/)? Penciptanya mentakrifkan Flask sebagai 'rangka kerja mikro'. Flask menyediakan ciri asas rangka kerja web menggunakan Python dan enjin templat untuk membina halaman web. Lihat [modul Learn ini](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) untuk berlatih membina aplikasi menggunakan Flask.

✅ Apakah [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 ialah modul Python yang menyiri dan menyahsiiri struktur objek Python. Apabila anda 'pickle' model, anda menyirikan atau meratakan strukturnya untuk digunakan di web. Berhati-hati: pickle tidak semestinya selamat, jadi berhati-hatilah jika diminta untuk 'menyah-pickle' fail. Fail yang dipickle mempunyai akhiran `.pkl`.

## Latihan - bersihkan data anda

Dalam pelajaran ini, anda akan menggunakan data daripada 80,000 penampakan UFO yang dikumpulkan oleh [NUFORC](https://nuforc.org) (Pusat Pelaporan UFO Kebangsaan). Data ini mengandungi beberapa keterangan penampakan UFO yang menarik, contohnya:

- **Contoh keterangan panjang.** "Seorang lelaki muncul daripada pancaran cahaya yang menyinari padang berumput pada waktu malam lalu berlari ke arah tempat letak kereta Texas Instruments".
- **Contoh keterangan pendek.** "lampu-lampu itu mengejar kami".

Hamparan [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) merangkumi lajur tentang `city`, `state` dan `country` tempat penampakan itu berlaku, `shape` objek itu serta `latitude` dan `longitude`.

Dalam [notebook](notebook.ipynb) kosong yang disertakan dalam pelajaran ini:

1. import `pandas`, `matplotlib`, dan `numpy` seperti yang anda lakukan dalam pelajaran terdahulu, kemudian import hamparan ufos. Anda boleh melihat contoh set data:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Tukarkan data ufos kepada kerangka data kecil dengan tajuk baharu. Semak nilai unik dalam medan `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Kini, anda boleh mengurangkan jumlah data yang perlu kita kendalikan dengan menggugurkan sebarang nilai nol dan hanya mengimport penampakan yang berlangsung antara 1 hingga 60 saat:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Import pustaka `LabelEncoder` Scikit-learn untuk menukar nilai teks negara kepada nombor:

    ✅ LabelEncoder mengekod data mengikut abjad

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Data anda sepatutnya kelihatan seperti ini:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Latihan - bina model anda

Kini anda boleh bersedia untuk melatih model dengan membahagikan data kepada kumpulan latihan dan ujian.

1. Pilih tiga ciri yang ingin anda gunakan untuk latihan sebagai vektor X, manakala vektor y ialah `Country`. Anda mahu dapat memasukkan `Seconds`, `Latitude` dan `Longitude` serta mendapatkan ID negara sebagai hasil.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Latih model anda menggunakan regresi logistik:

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

Ketepatannya tidaklah buruk **(kira-kira 95%)**, seperti yang dijangka, kerana `Country` dan `Latitude/Longitude` berkorelasi.

Model yang anda cipta tidak begitu revolusioner kerana anda sepatutnya dapat membuat inferens tentang `Country` daripada `Latitude` dan `Longitude`model itu, tetapi latihan ini bagus untuk mencuba melatih model daripada data mentah yang telah anda bersihkan dan eksport, kemudian menggunakan model itu dalam aplikasi web.

## Latihan - 'pickle' model anda

Kini, tiba masanya untuk _pickle_ model anda! Anda boleh melakukannya dengan beberapa baris kod. Setelah model itu _di-pickle_, muatkan model yang telah di-pickle dan uji model itu dengan tatasusunan data sampel yang mengandungi nilai untuk saat, latitud dan longitud,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Model itu mengembalikan **'3'**, iaitu kod negara UK. Hebat! 👽

Muatkan hanya fail pickle yang anda cipta sendiri atau peroleh daripada sumber yang dipercayai: memuatkan fail pickle boleh menjalankan kod Python. Latih dan simpan model dalam persekitaran Python yang sama dengan yang anda gunakan untuk Flask supaya versi pustakanya sepadan.

> **Kekalkan ini sebagai demo pembelajaran setempat.** Aplikasi ini menetapkan `debug=False`, tetapi pelayan pembangunan terbina dalam Flask masih bertujuan untuk latihan setempat, bukan untuk penggunaan produksi. Jangan dedahkannya sebagai perkhidmatan awam; untuk penggunaan, ikuti panduan produksi [Flask](https://flask.palletsprojects.com/en/stable/deploying/).

## Latihan - bina aplikasi Flask

Kini anda boleh membina aplikasi Flask untuk memanggil model anda dan mengembalikan hasil yang serupa, tetapi dengan paparan yang lebih menarik.

1. Mulakan dengan mencipta folder bernama **web-app** bersebelahan dengan fail _notebook.ipynb_ yang mengandungi fail _ufo-model.pkl_ .

1. Dalam folder itu, cipta tiga folder lagi: **static**, dengan folder **css** di dalamnya, dan **templates**. Anda kini sepatutnya mempunyai fail dan direktori berikut:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Rujuk folder penyelesaian untuk melihat aplikasi yang telah siap

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Fail pertama yang perlu dicipta dalam folder _web-app_ ialah fail **requirements.txt** . Seperti _package.json_ dalam aplikasi JavaScript, fail ini menyenaraikan kebergantungan yang diperlukan oleh aplikasi. Dalam **requirements.txt** tambahkan baris berikut:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Sekarang, jalankan fail ini dengan pergi ke folder _web-app_:

    ```bash
    cd web-app
    ```

1. Taipkan dalam terminal `pip install`, untuk memasang pustaka yang disenaraikan dalam _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Kini, anda bersedia untuk mencipta tiga fail lagi bagi melengkapkan aplikasi:

    1. Cipta **app.py** di direktori utama.
    2. Cipta **index.html** dalam direktori _templates_ .
    3. Cipta **styles.css** dalam direktori _static/css_ .

1. Lengkapkan fail _styles.css_ dengan beberapa gaya:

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

1. Seterusnya, lengkapkan fail _index.html_ :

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

    Perhatikan penggunaan templat dalam fail ini. Lihat sintaks 'misai' di sekeliling pemboleh ubah yang akan disediakan oleh aplikasi, seperti teks ramalan: `{{}}`. Terdapat juga borang yang menghantar ramalan ke laluan `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Dalam `app.py` tambahkan:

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

    > 💡 Petua: pastikan mod nyahpepijat dimatikan untuk contoh ini. Pelayan terbina dalam Flask adalah untuk pembelajaran setempat, bukan pengehosan produksi.

Jika anda menjalankan `python app.py` atau `python3 app.py` - pelayan web anda akan bermula secara setempat, dan anda boleh mengisi borang ringkas untuk mendapatkan jawapan kepada persoalan anda tentang tempat UFO pernah dilihat!

Sebelum melakukannya, lihat bahagian-bahagian `app.py`:

1. Mula-mula, kebergantungan dimuatkan dan aplikasi dimulakan.
1. Kemudian, model diimport.
1. Selepas itu, index.html dipaparkan pada laluan utama.

Pada laluan `/predict` , beberapa perkara berlaku apabila borang dihantar:

1. Aplikasi menyemak bahawa borang mengandungi tepat satu nilai bagi setiap medan yang dinamakan. Nilai saat mestilah antara 1 hingga 60, selaras dengan data latihan; latitud mestilah antara -90 hingga 90 darjah, dan longitud antara -180 hingga 180 darjah. Nilai perpuluhan diterima. Nilai yang tiada, berlebihan, berulang, bukan angka, bukan terhingga atau di luar julat akan menyebabkan borang dipaparkan semula dengan penjelasan dan status HTTP `400` (permintaan tidak sah).
1. Nilai yang sah diletakkan dalam DataFrame satu baris dengan nama dan susunan lajur yang sama seperti data latihan: `Seconds`, `Latitude`, `Longitude`. Susunan medan dalam borang yang dihantar tidak mengubah maksud ciri-ciri tersebut.
2. Negara yang ingin kita paparkan dipaparkan semula sebagai teks yang boleh dibaca berdasarkan kod negara ramalannya, dan nilai itu dihantar kembali ke index.html untuk dipaparkan dalam templat.

Penggunaan model dengan cara ini, menggunakan Flask dan model yang di-pickle, agak mudah. Perkara yang paling sukar ialah memahami bentuk data yang perlu dihantar kepada model untuk mendapatkan ramalan. Semuanya bergantung pada cara model itu dilatih. Model ini memerlukan tiga titik data sebagai input untuk menghasilkan ramalan.

Untuk menyemak contoh yang telah siap, jalankan `python -m unittest discover -s solution/web-app -p test_app.py -v` daripada direktori pelajaran ini. Ujian menjalankan sel Python dalam notebook penyelesaian dalam salinan sementara, menjana model sendiri dan menyemak ramalan yang sah, susunan medan, input tidak sah, lokasi model serta tetapan nyahpepijat. Ujian ini tidak akan menimpa model atau notebook anda.

Dalam persekitaran profesional, anda dapat melihat betapa pentingnya komunikasi yang baik antara mereka yang melatih model dengan mereka yang menggunakannya dalam aplikasi web atau mudah alih. Dalam kes kita, orangnya cuma seorang, iaitu anda!

---

## 🚀 Cabaran

Daripada bekerja dalam notebook dan mengimport model ke dalam aplikasi Flask, anda boleh melatih model terus dalam aplikasi Flask! Cuba tukarkan kod Python anda dalam notebook, mungkin selepas data anda dibersihkan, untuk melatih model dalam aplikasi melalui laluan yang dipanggil `train`. Apakah kelebihan dan kekurangan kaedah ini?

## [Kuiz pasca kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Ulang Kaji & Pembelajaran Kendiri

Terdapat banyak cara untuk membina aplikasi web yang menggunakan model ML. Senaraikan cara anda boleh menggunakan JavaScript atau Python untuk membina aplikasi web yang memanfaatkan pembelajaran mesin. Pertimbangkan seni bina: patutkah model kekal dalam aplikasi atau berada di awan? Jika di awan, bagaimanakah anda akan mengaksesnya? Lakarkan model seni bina untuk penyelesaian web ML gunaan.

## Tugasan

[Cuba model yang berbeza](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->