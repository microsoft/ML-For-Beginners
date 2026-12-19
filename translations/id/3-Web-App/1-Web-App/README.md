# Membangun Aplikasi Web untuk Menggunakan Model ML

Dalam pelajaran ini, Anda akan melatih model ML dengan kumpulan data yang luar biasa: _penampakan UFO selama satu abad terakhir_, yang bersumber dari basis data NUFORC.

Anda akan mempelajari:

- Cara melakukan 'pickle' pada model yang telah dilatih
- Cara menggunakan model tersebut dalam aplikasi Flask

Kita akan melanjutkan penggunaan notebook untuk membersihkan data dan melatih model, tetapi Anda dapat melangkah lebih jauh dengan menjelajahi cara menggunakan model 'di dunia nyata', bisa dikatakan demikian: dalam aplikasi web.

Untuk melakukannya, Anda perlu membangun aplikasi web menggunakan Flask.

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Membangun aplikasi

Ada beberapa cara untuk membangun aplikasi web yang menggunakan model machine learning. Arsitektur web Anda dapat memengaruhi cara model dilatih. Bayangkan Anda bekerja di sebuah perusahaan tempat kelompok ilmu data telah melatih model yang ingin mereka gunakan dalam aplikasi.

### Hal-hal yang perlu dipertimbangkan

Ada banyak pertanyaan yang perlu Anda ajukan:

- **Apakah ini aplikasi web atau aplikasi seluler?** Jika Anda membangun aplikasi seluler atau perlu menggunakan model dalam konteks IoT, Anda dapat menggunakan [TensorFlow Lite](https://www.tensorflow.org/lite/) dan menggunakan model tersebut dalam aplikasi Android atau iOS.
- **Di mana model akan berada?** Di cloud atau secara lokal?
- **Dukungan offline.** Apakah aplikasi harus berfungsi secara offline?
- **Teknologi apa yang digunakan untuk melatih model?** Teknologi yang dipilih dapat memengaruhi perangkat yang perlu Anda gunakan.
    - **Menggunakan TensorFlow.** Misalnya, jika Anda melatih model menggunakan TensorFlow, ekosistem tersebut menyediakan kemampuan untuk mengonversi model TensorFlow agar dapat digunakan dalam aplikasi web dengan menggunakan [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Menggunakan PyTorch.** Jika Anda membangun model menggunakan pustaka seperti [PyTorch](https://pytorch.org/), Anda memiliki opsi untuk mengekspornya dalam format [ONNX](https://onnx.ai/) (Open Neural Network Exchange) agar dapat digunakan dalam aplikasi web JavaScript yang dapat menggunakan [Onnx Runtime](https://www.onnxruntime.ai/). Opsi ini akan dibahas dalam pelajaran mendatang untuk model yang dilatih dengan Scikit-learn.
    - **Menggunakan Lobe.ai atau Azure Custom Vision.** Jika Anda menggunakan sistem ML SaaS (Software as a Service) seperti [Lobe.ai](https://lobe.ai/) atau [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) untuk melatih model, perangkat lunak jenis ini menyediakan cara untuk mengekspor model ke berbagai platform, termasuk membuat API khusus yang dapat dikueri di cloud oleh aplikasi online Anda.

Anda juga berkesempatan membangun seluruh aplikasi web Flask yang dapat melatih model itu sendiri di peramban web. Hal ini juga dapat dilakukan menggunakan TensorFlow.js dalam konteks JavaScript.

Untuk keperluan kita, karena selama ini kita menggunakan notebook berbasis Python, mari kita pelajari langkah-langkah untuk mengekspor model yang telah dilatih dari notebook tersebut ke format yang dapat dibaca oleh aplikasi web yang dibuat dengan Python.

## Alat

Untuk tugas ini, Anda memerlukan dua alat: Flask dan Pickle, yang keduanya berjalan di Python.

✅ Apa itu [Flask](https://palletsprojects.com/p/flask/)? Oleh pembuatnya disebut sebagai 'kerangka kerja mikro', Flask menyediakan fitur dasar kerangka kerja web menggunakan Python dan mesin templat untuk membuat halaman web. Lihat [modul Learn ini](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) untuk berlatih membangun aplikasi dengan Flask.

✅ Apa itu [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 adalah modul Python yang membuat serialisasi dan deserialisasi struktur objek Python. Saat Anda melakukan 'pickle' pada model, Anda membuat serialisasi atau meratakan strukturnya agar dapat digunakan di web. Berhati-hatilah: pickle pada dasarnya tidak aman, jadi berhati-hatilah jika diminta untuk 'un-pickle' sebuah file. File yang di-pickle memiliki akhiran `.pkl`.

## Latihan - bersihkan data Anda

Dalam pelajaran ini, Anda akan menggunakan data dari 80.000 penampakan UFO yang dikumpulkan oleh [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Data ini memuat beberapa deskripsi penampakan UFO yang menarik, misalnya:

- **Contoh deskripsi panjang.** "Seorang pria muncul dari seberkas cahaya yang menyinari lapangan berumput pada malam hari, lalu berlari menuju tempat parkir Texas Instruments".
- **Contoh deskripsi pendek.** "cahaya-cahaya itu mengejar kami".

Lembar kerja [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) mencakup kolom tentang `city`, `state` serta `country` lokasi penampakan, `shape` objek tersebut, `latitude` dan `longitude`.

Di dalam [notebook](notebook.ipynb) kosong yang disertakan dalam pelajaran ini:

1. impor `pandas`, `matplotlib`, dan `numpy` seperti yang Anda lakukan pada pelajaran sebelumnya, lalu impor lembar kerja ufos. Anda dapat melihat contoh kumpulan data:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Ubah data ufos menjadi dataframe kecil dengan judul baru. Periksa nilai unik di kolom `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Sekarang, Anda dapat mengurangi jumlah data yang perlu kita tangani dengan menghapus nilai null dan hanya mengimpor penampakan yang berlangsung antara 1–60 detik:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Impor pustaka `LabelEncoder` Scikit-learn untuk mengubah nilai teks negara menjadi angka:

    ✅ LabelEncoder mengodekan data menurut abjad

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Data Anda seharusnya terlihat seperti ini:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Latihan - bangun model Anda

Sekarang Anda dapat bersiap melatih model dengan membagi data menjadi kelompok pelatihan dan pengujian.

1. Pilih tiga fitur yang ingin Anda gunakan untuk pelatihan sebagai vektor X, dan vektor y akan menjadi `Country`negara `Seconds`, `Latitude` dan `Longitude` lalu menghasilkan ID negara.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Latih model Anda menggunakan regresi logistik:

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

Akurasi model cukup baik **(sekitar 95%)**, yang tidak mengherankan, karena `Country` dan `Latitude/Longitude` saling berkorelasi.

Model yang Anda buat tidak terlalu revolusioner karena Anda seharusnya dapat menyimpulkan `Country` dari `Latitude` dan `Longitude`model tersebut, tetapi ini merupakan latihan yang bagus untuk mencoba melatih model dari data mentah yang telah Anda bersihkan dan ekspor, lalu menggunakan model ini dalam aplikasi web.

## Latihan - lakukan 'pickle' pada model Anda

Sekarang, saatnya untuk _melakukan pickle pada_ model Anda! Anda dapat melakukannya dengan beberapa baris kode. Setelah model _di-pickle_, muat model yang telah di-pickle dan uji dengan array data contoh yang berisi nilai durasi dalam detik, lintang, dan bujur,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Model tersebut menghasilkan **'3'**, yaitu kode negara untuk Inggris. Luar biasa! 👽

Muat hanya file pickle yang Anda buat sendiri atau peroleh dari sumber tepercaya: memuat file pickle dapat menjalankan kode Python. Latih dan simpan model dalam lingkungan Python yang sama dengan yang Anda gunakan untuk Flask agar versi pustakanya cocok.

> **Gunakan ini sebagai demo pembelajaran lokal.** Aplikasi ini mengatur `debug=False`, tetapi server pengembangan bawaan Flask tetap ditujukan untuk latihan lokal, bukan untuk produksi. Jangan jadikan server ini layanan publik; untuk penerapan, ikuti [panduan produksi Flask](https://flask.palletsprojects.com/en/stable/deploying/).

## Latihan - bangun aplikasi Flask

Sekarang Anda dapat membangun aplikasi Flask untuk memanggil model dan mengembalikan hasil serupa, tetapi dengan tampilan yang lebih menarik.

1. Mulailah dengan membuat folder bernama **web-app** di sebelah _notebook.ipynb_ tempat file _ufo-model.pkl_ berada.

1. Di dalam folder tersebut, buat tiga folder lagi: **static**, dengan folder **css** di dalamnya, serta **templates**. Sekarang Anda seharusnya memiliki file dan direktori berikut:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Lihat folder solusi untuk mengetahui tampilan aplikasi yang sudah selesai

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. File pertama yang dibuat di dalam folder _web-app_ adalah **requirements.txt** file. Seperti _package.json_ dalam aplikasi JavaScript, file ini mencantumkan dependensi yang diperlukan oleh aplikasi. Di dalam **requirements.txt** tambahkan baris berikut:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Sekarang, jalankan file ini dengan berpindah ke direktori _web-app_:

    ```bash
    cd web-app
    ```

1. Ketik di terminal `pip install`, untuk memasang pustaka yang tercantum dalam _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Sekarang, Anda siap membuat tiga file lagi untuk menyelesaikan aplikasi:

    1. Buat **app.py** di direktori utama.
    2. Buat **index.html** di dalam direktori _templates_ .
    3. Buat **styles.css** di dalam _static/css_ directory.

1. Tambahkan beberapa gaya ke file _styles.css_ :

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

1. Selanjutnya, lengkapi file _index.html_ :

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

    Perhatikan penggunaan templat dalam file ini. Amati sintaks 'mustache' di sekitar variabel yang akan disediakan oleh aplikasi, seperti teks prediksi: `{{}}`. Ada juga formulir yang mengirimkan prediksi ke rute `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Di dalam `app.py` tambahkan:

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

    > 💡 Tips: nonaktifkan mode debug untuk contoh ini. Server bawaan Flask ditujukan untuk pembelajaran lokal, bukan untuk hosting produksi.

Jika Anda menjalankan `python app.py` atau `python3 app.py` - server web Anda akan aktif secara lokal, dan Anda dapat mengisi formulir singkat untuk mendapatkan jawaban atas pertanyaan yang mengusik Anda tentang lokasi penampakan UFO!

Sebelum melakukannya, perhatikan bagian-bagian dari `app.py`:

1. Pertama, dependensi dimuat dan aplikasi dijalankan.
1. Kemudian, model diimpor.
1. Lalu, index.html dirender pada rute beranda.

Pada rute `/predict` , beberapa hal terjadi saat formulir dikirim:

1. Aplikasi memeriksa bahwa formulir berisi tepat satu nilai untuk setiap kolom bernama. Durasi dalam detik harus antara 1 dan 60, sesuai dengan data pelatihan; lintang harus antara -90 dan 90 derajat, dan bujur antara -180 dan 180 derajat. Nilai desimal diterima. Nilai yang hilang, berlebih, berulang, bukan angka, tidak terbatas, atau di luar rentang akan mengembalikan formulir beserta penjelasan dan status HTTP `400` (permintaan tidak valid).
1. Nilai yang valid dimasukkan ke dalam DataFrame satu baris dengan nama dan urutan kolom yang sama seperti data pelatihan: `Seconds`, `Latitude`, `Longitude`. Urutan formulir yang dikirim tidak mengubah arti fitur.
2. Negara yang ingin kita tampilkan dirender ulang sebagai teks yang mudah dibaca berdasarkan kode negara hasil prediksi, lalu nilai itu dikirim kembali ke index.html untuk dirender dalam templat.

Menggunakan model dengan cara ini, bersama Flask dan model yang di-pickle, relatif mudah. Hal tersulit adalah memahami bentuk data yang harus dikirim ke model agar menghasilkan prediksi. Semuanya bergantung pada cara model dilatih. Model ini memerlukan tiga titik data sebagai masukan untuk menghasilkan prediksi.

Untuk memeriksa contoh yang sudah selesai, jalankan `python -m unittest discover -s solution/web-app -p test_app.py -v` dari direktori pelajaran ini. Pengujian menjalankan sel Python dari notebook solusi di salinan sementara, membuat model sendiri, serta memeriksa prediksi yang valid, urutan kolom, masukan yang tidak valid, lokasi model, dan pengaturan debug. Pengujian tidak menimpa model atau notebook Anda.

Dalam lingkungan profesional, Anda dapat melihat betapa pentingnya komunikasi yang baik antara orang-orang yang melatih model dan mereka yang menggunakannya dalam aplikasi web atau seluler. Dalam kasus kita, hanya ada satu orang, yaitu Anda!

---

## 🚀 Tantangan

Alih-alih bekerja di notebook lalu mengimpor model ke aplikasi Flask, Anda dapat melatih model langsung di dalam aplikasi Flask! Cobalah mengonversi kode Python Anda di notebook, mungkin setelah data dibersihkan, untuk melatih model dari dalam aplikasi pada rute bernama `train`. Apa saja kelebihan dan kekurangan dari pendekatan ini?

## [Kuis setelah kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Tinjauan & Belajar Mandiri

Ada banyak cara untuk membangun aplikasi web yang menggunakan model ML. Buat daftar cara menggunakan JavaScript atau Python untuk membangun aplikasi web yang memanfaatkan machine learning. Pertimbangkan arsitekturnya: apakah model sebaiknya tetap berada di aplikasi atau ditempatkan di cloud? Jika ditempatkan di cloud, bagaimana Anda akan mengaksesnya? Gambarlah model arsitektur untuk solusi web ML terapan.

## Tugas

[Cobalah model yang berbeda](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->