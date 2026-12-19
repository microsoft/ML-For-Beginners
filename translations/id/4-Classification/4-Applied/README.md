# Membangun Aplikasi Web Rekomendasi Kuliner

Dalam pelajaran ini, Anda akan membangun model klasifikasi menggunakan beberapa teknik yang telah Anda pelajari di pelajaran sebelumnya dan dataset kuliner lezat yang digunakan sepanjang seri ini. Selain itu, Anda akan membangun aplikasi web kecil untuk menggunakan model tersimpan dengan memanfaatkan runtime web Onnx.

Salah satu penerapan praktis pembelajaran mesin yang paling berguna adalah membangun sistem rekomendasi, dan hari ini Anda dapat mengambil langkah pertama ke arah itu!

[![Memperkenalkan aplikasi web ini](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Klik gambar di atas untuk menonton video: Jen Looper membangun aplikasi web menggunakan data kuliner yang diklasifikasikan

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Dalam pelajaran ini, Anda akan mempelajari:

- Cara membangun model dan menyimpannya sebagai model Onnx
- Cara menggunakan Netron untuk memeriksa model
- Cara menggunakan model Anda dalam aplikasi web untuk melakukan inferensi

## Bangun model Anda

Membangun sistem ML terapan merupakan bagian penting dalam memanfaatkan teknologi ini untuk sistem bisnis Anda. Anda dapat menggunakan model di dalam aplikasi web (dan dengan demikian menggunakannya dalam konteks offline jika diperlukan) dengan menggunakan Onnx.

Dalam [pelajaran sebelumnya](../../3-Web-App/1-Web-App/README.md), Anda membangun model Regresi tentang penampakan UFO, menyimpannya dalam format "pickle", lalu menggunakannya di aplikasi Flask. Arsitektur ini sangat berguna untuk dipahami, tetapi merupakan aplikasi Python full-stack, dan kebutuhan Anda mungkin mencakup penggunaan aplikasi JavaScript. 

Dalam pelajaran ini, Anda dapat membangun sistem dasar berbasis JavaScript untuk melakukan inferensi. Namun, pertama-tama Anda perlu melatih model dan mengonversinya agar dapat digunakan dengan Onnx.

## Latihan - melatih model klasifikasi

Pertama, latih model klasifikasi menggunakan dataset kuliner yang telah dibersihkan dan digunakan sebelumnya. 

1. Mulailah dengan mengimpor pustaka yang berguna:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Anda memerlukan '[skl2onnx](https://onnx.ai/sklearn-onnx/)' untuk membantu mengonversi model Scikit-learn Anda ke format Onnx.

1. Selanjutnya, olah data Anda dengan cara yang sama seperti di pelajaran sebelumnya, dengan membaca file CSV menggunakan `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Hapus dua kolom pertama yang tidak diperlukan dan simpan data yang tersisa sebagai 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Simpan label sebagai 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Mulai proses pelatihan

Kita akan menggunakan pustaka 'SVC' yang memiliki akurasi bagus.

1. Impor pustaka yang sesuai dari Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Pisahkan set pelatihan dan pengujian dengan mempertahankan proporsi kelas, lalu seimbangkan hanya set pelatihan:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Menerapkan SMOTE sebelum pemisahan dapat menyebabkan kebocoran informasi dan meningkatkan skor evaluasi secara berlebihan. Biarkan set pengujian tidak berubah: set tersebut hanya boleh berisi resep asli dengan distribusi kelas alaminya.

1. Bangun model Klasifikasi SVC seperti yang Anda lakukan pada pelajaran sebelumnya:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Sekarang, uji model Anda dengan memanggil `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Cetak laporan klasifikasi untuk memeriksa kualitas model:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Berikut contoh laporan untuk resep asli dalam set pengujian (hasilnya dapat berbeda-beda bergantung pada versi pustaka):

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

### Konversi model Anda ke Onnx

Pastikan Anda melakukan konversi dengan jumlah Tensor yang tepat. Dataset ini mencantumkan 380 bahan, jadi Anda perlu menentukan angka tersebut di `FloatTensorType`:

1. Lakukan konversi menggunakan jumlah tensor 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Buat onx dan simpan sebagai file **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Perhatikan, Anda dapat meneruskan [options](https://onnx.ai/sklearn-onnx/parameterized.html) dalam skrip konversi. Dalam kasus ini, kita meneruskan 'nocl' dengan nilai True dan 'zipmap' dengan nilai False. Karena ini adalah model klasifikasi, Anda dapat memilih untuk menghapus ZipMap yang menghasilkan daftar kamus (tidak diperlukan). `nocl` mengacu pada informasi kelas yang disertakan dalam model. Kurangi ukuran model Anda dengan menetapkan `nocl` ke nilai 'True'. 

Menjalankan seluruh notebook sekarang akan membangun model Onnx dan menyimpannya ke folder ini.

## Lihat model Anda

Model Onnx tidak terlalu mudah dilihat di Visual Studio Code, tetapi ada perangkat lunak gratis yang sangat bagus dan digunakan banyak peneliti untuk memvisualisasikan model guna memastikan model tersebut dibangun dengan benar. Unduh [Netron](https://github.com/lutzroeder/Netron) dan buka file model.onnx Anda. Anda dapat melihat visualisasi model sederhana Anda, beserta 380 input dan pengklasifikasinya:

![Tampilan Netron](../../../../translated_images/id/netron.a05f39410211915e.webp)

Netron adalah alat yang berguna untuk melihat model Anda.

Sekarang Anda siap menggunakan model praktis ini dalam aplikasi web. Mari kita bangun aplikasi yang akan berguna saat Anda melihat isi kulkas dan mencoba mencari tahu kombinasi bahan sisa yang dapat digunakan untuk memasak hidangan kuliner tertentu, sebagaimana ditentukan oleh model Anda.

## Bangun aplikasi web rekomendasi

Anda dapat menggunakan model secara langsung di aplikasi web. Arsitektur ini juga memungkinkan Anda menjalankannya secara lokal, bahkan secara offline jika diperlukan. Mulailah dengan membuat `index.html` file di folder yang sama tempat Anda menyimpan file `model.onnx` file.

1. Di dalam file ini _index.html_, tambahkan markup berikut:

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

1. Selanjutnya, di dalam tag `body` tambahkan sedikit markup untuk menampilkan daftar kotak centang yang mewakili beberapa bahan:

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

    Perhatikan bahwa setiap kotak centang diberi nilai. Nilai ini menunjukkan indeks tempat bahan tersebut ditemukan dalam dataset. Misalnya, dalam daftar alfabetis ini, apel menempati kolom kelima, sehingga nilainya adalah '4' karena kita mulai menghitung dari 0. Anda dapat melihat [lembar kerja bahan](../../../../4-Classification/data/ingredient_indexes.csv) untuk mengetahui indeks bahan tertentu.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Pertama, impor [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime digunakan untuk memungkinkan model Onnx Anda berjalan di berbagai platform perangkat keras, termasuk dengan optimasi dan API yang dapat digunakan.

1. Setelah Runtime tersedia, Anda dapat memanggilnya:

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

Dalam kode ini, ada beberapa hal yang terjadi:

1. Anda membuat array berisi 380 nilai yang mungkin (1 atau 0) yang akan ditetapkan dan dikirim ke model untuk inferensi, bergantung pada apakah kotak centang suatu bahan dicentang.
2. Anda membuat array kotak centang dan cara untuk menentukan apakah kotak-kotak tersebut dicentang di dalam sebuah `init` fungsi yang dipanggil saat aplikasi dimulai. Saat kotak centang dicentang, array `ingredients` diubah untuk mencerminkan bahan yang dipilih.
3. Anda membuat sebuah `testCheckboxes` fungsi yang memeriksa apakah ada kotak centang yang dicentang.
4. Anda menggunakan `startInference` fungsi saat tombol ditekan dan, jika ada kotak centang yang dicentang, Anda memulai inferensi.
5. Rutinitas inferensi mencakup:
   1. Menyiapkan pemuatan model secara asinkron
   2. Membuat struktur Tensor untuk dikirim ke model
   3. Membuat 'feeds' yang mencerminkan `float_input` input yang Anda buat saat melatih model (Anda dapat menggunakan Netron untuk memverifikasi nama tersebut)
   4. Mengirim 'feeds' ini ke model dan menunggu respons

## Uji aplikasi Anda

Buka sesi terminal di Visual Studio Code dalam folder tempat file index.html Anda berada. Pastikan Anda telah menginstal [http-server](https://www.npmjs.com/package/http-server) secara global, lalu ketik `http-server` pada prompt. Jendela localhost akan terbuka dan Anda dapat melihat aplikasi web Anda. Periksa kuliner apa yang direkomendasikan berdasarkan berbagai bahan:

![aplikasi web bahan](../../../../translated_images/id/web-app.4c76450cabe20036.webp)

Selamat, Anda telah membuat aplikasi web 'rekomendasi' dengan beberapa kolom. Luangkan waktu untuk mengembangkan sistem ini lebih lanjut!
## 🚀Tantangan

Aplikasi web Anda sangat sederhana, jadi kembangkan lebih lanjut dengan menggunakan bahan dan indeksnya dari [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) data. Kombinasi rasa apa yang cocok untuk membuat hidangan nasional tertentu?

## [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Tinjauan & Belajar Mandiri

Dalam pelajaran ini, kita baru membahas sedikit kegunaan membuat sistem rekomendasi bahan makanan. Bidang penerapan ML ini sangat kaya akan contoh. Bacalah lebih lanjut tentang cara membangun sistem semacam ini:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Tugas 

[Bangun sistem rekomendasi baru](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->