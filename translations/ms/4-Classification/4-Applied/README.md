# Bina Aplikasi Web Pengesyorkan Masakan

Dalam pelajaran ini, anda akan membina model pengelasan menggunakan beberapa teknik yang telah anda pelajari dalam pelajaran terdahulu serta set data masakan lazat yang digunakan sepanjang siri ini. Selain itu, anda akan membina aplikasi web kecil untuk menggunakan model yang disimpan dengan memanfaatkan runtime web Onnx.

Salah satu kegunaan praktikal pembelajaran mesin yang paling berguna ialah membina sistem pengesyoran, dan anda boleh mengambil langkah pertama ke arah itu hari ini!

[![Mempersembahkan aplikasi web ini](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Klik imej di atas untuk menonton video: Jen Looper membina aplikasi web menggunakan data masakan yang dikelaskan

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Dalam pelajaran ini, anda akan belajar:

- Cara membina model dan menyimpannya sebagai model Onnx
- Cara menggunakan Netron untuk memeriksa model
- Cara menggunakan model anda dalam aplikasi web untuk membuat inferens

## Bina model anda

Membina sistem ML gunaan ialah bahagian penting dalam memanfaatkan teknologi ini untuk sistem perniagaan anda. Anda boleh menggunakan model dalam aplikasi web anda (dan dengan itu menggunakannya dalam konteks luar talian jika perlu) dengan menggunakan Onnx.

Dalam [pelajaran terdahulu](../../3-Web-App/1-Web-App/README.md), anda membina model Regresi untuk penampakan UFO, "memerapkannya" dan menggunakannya dalam aplikasi Flask. Walaupun seni bina ini sangat berguna untuk diketahui, ia ialah aplikasi Python tindanan penuh, dan keperluan anda mungkin merangkumi penggunaan aplikasi JavaScript. 

Dalam pelajaran ini, anda boleh membina sistem asas berasaskan JavaScript untuk membuat inferens. Namun, terlebih dahulu anda perlu melatih model dan menukarkannya untuk digunakan dengan Onnx.

## Latihan - latih model pengelasan

Mula-mula, latih model pengelasan menggunakan set data masakan yang telah dibersihkan dan kita gunakan sebelum ini. 

1. Mulakan dengan mengimport pustaka yang berguna:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Anda memerlukan '[skl2onnx](https://onnx.ai/sklearn-onnx/)' untuk membantu menukar model Scikit-learn anda kepada format Onnx.

1. Kemudian, kendalikan data anda dengan cara yang sama seperti dalam pelajaran terdahulu, dengan membaca fail CSV menggunakan `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Buang dua lajur pertama yang tidak diperlukan dan simpan data selebihnya sebagai 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Simpan label sebagai 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Mulakan rutin latihan

Kita akan menggunakan pustaka 'SVC' yang mempunyai ketepatan yang baik.

1. Import pustaka yang sesuai daripada Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Asingkan set latihan dan ujian sambil mengekalkan perkadaran kelas, kemudian seimbangkan set latihan sahaja:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Menggunakan SMOTE sebelum mengasingkan data boleh menyebabkan kebocoran maklumat dan meningkatkan skor penilaian secara tidak wajar. Biarkan set ujian tidak berubah: set itu sepatutnya mengandungi resipi asal sahaja dengan taburan kelas semula jadinya.

1. Bina model Pengelasan SVC seperti yang anda lakukan dalam pelajaran terdahulu:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Sekarang, uji model anda dengan memanggil `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Paparkan laporan pengelasan untuk menyemak kualiti model:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Berikut ialah contoh laporan bagi resipi ujian asal (hasilnya mungkin berbeza mengikut versi pustaka):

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

### Tukar model anda kepada Onnx

Pastikan anda melakukan penukaran dengan nombor Tensor yang betul. Set data ini mempunyai 380 ramuan yang disenaraikan, jadi anda perlu menyatakan nombor tersebut dalam `FloatTensorType`:

1. Tukar menggunakan nombor tensor 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Cipta onx dan simpan sebagai fail **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Ambil perhatian, anda boleh memasukkan [pilihan](https://onnx.ai/sklearn-onnx/parameterized.html) dalam skrip penukaran anda. Dalam kes ini, kita menetapkan 'nocl' kepada True dan 'zipmap' kepada False. Memandangkan ini ialah model pengelasan, anda boleh memilih untuk membuang ZipMap yang menghasilkan senarai kamus (tidak diperlukan). `nocl` merujuk kepada maklumat kelas yang disertakan dalam model. Kurangkan saiz model anda dengan menetapkan `nocl` kepada 'True'. 

Dengan menjalankan keseluruhan buku nota, model Onnx akan dibina dan disimpan dalam folder ini.

## Lihat model anda

Model Onnx tidak begitu mudah dilihat dalam Visual Studio Code, tetapi terdapat perisian percuma yang sangat baik dan digunakan oleh ramai penyelidik untuk memvisualisasikan model bagi memastikan model itu dibina dengan betul. Muat turun [Netron](https://github.com/lutzroeder/Netron) dan buka fail model.onnx anda. Anda boleh melihat visualisasi model ringkas anda, dengan 380 input dan pengelasan disenaraikan:

![Visual Netron](../../../../translated_images/ms/netron.a05f39410211915e.webp)

Netron ialah alat yang berguna untuk melihat model anda.

Kini anda sudah bersedia untuk menggunakan model hebat ini dalam aplikasi web. Mari bina aplikasi yang berguna apabila anda melihat isi peti sejuk dan cuba menentukan gabungan bahan lebihan yang boleh digunakan untuk memasak masakan tertentu, seperti yang ditentukan oleh model anda.

## Bina aplikasi web pengesyor

Anda boleh menggunakan model anda secara langsung dalam aplikasi web. Seni bina ini juga membolehkan anda menjalankannya secara setempat dan juga di luar talian jika perlu. Mulakan dengan mencipta `index.html` fail dalam folder yang sama tempat anda menyimpan `model.onnx` fail.

1. Dalam fail ini _index.html_, tambahkan penanda berikut:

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

1. Sekarang, dalam `body` teg, tambahkan sedikit penanda untuk memaparkan senarai kotak pilihan yang mewakili beberapa ramuan:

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

    Perhatikan bahawa setiap kotak pilihan diberikan nilai. Nilai ini mencerminkan indeks tempat ramuan itu ditemukan menurut set data. Sebagai contoh, dalam senarai mengikut abjad ini, Epal berada di lajur kelima, jadi nilainya ialah '4' kerana pengiraan bermula dari 0. Anda boleh merujuk [hamparan ramuan](../../../../4-Classification/data/ingredient_indexes.csv) untuk mengetahui indeks sesuatu ramuan.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Mula-mula, import [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime digunakan untuk membolehkan model Onnx anda dijalankan merentasi pelbagai platform perkakasan, termasuk pengoptimuman dan API untuk digunakan.

1. Setelah Runtime tersedia, anda boleh memanggilnya:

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

Dalam kod ini, beberapa perkara sedang berlaku:

1. Anda mencipta tatasusunan dengan 380 nilai yang mungkin (1 atau 0) untuk ditetapkan dan dihantar kepada model bagi membuat inferens, bergantung pada sama ada kotak pilihan ramuan ditandakan.
2. Anda mencipta tatasusunan kotak pilihan dan cara untuk menentukan sama ada kotak itu ditandakan dalam `init` fungsi yang dipanggil apabila aplikasi dimulakan. Apabila kotak pilihan ditandakan, tatasusunan `ingredients` diubah untuk mencerminkan ramuan yang dipilih.
3. Anda mencipta fungsi `testCheckboxes` yang menyemak sama ada mana-mana kotak pilihan ditandakan.
4. Anda menggunakan fungsi `startInference` apabila butang ditekan dan, jika mana-mana kotak pilihan ditandakan, anda memulakan inferens.
5. Rutin inferens merangkumi:
   1. Menyediakan pemuatan model secara tak segerak
   2. Mencipta struktur Tensor untuk dihantar kepada model
   3. Mencipta 'feeds' yang mencerminkan `float_input` input yang anda cipta semasa melatih model anda (anda boleh menggunakan Netron untuk mengesahkan nama itu)
   4. Menghantar 'feeds' ini kepada model dan menunggu respons

## Uji aplikasi anda

Buka sesi terminal dalam Visual Studio Code di dalam folder yang mengandungi fail index.html anda. Pastikan anda telah memasang [http-server](https://www.npmjs.com/package/http-server) secara global, kemudian taip `http-server` pada gesaan. Pelayan localhost sepatutnya dibuka dan anda boleh melihat aplikasi web anda. Semak masakan yang disyorkan berdasarkan pelbagai ramuan:

![Aplikasi web ramuan](../../../../translated_images/ms/web-app.4c76450cabe20036.webp)

Tahniah, anda telah mencipta aplikasi web 'pengesyoran' dengan beberapa medan. Luangkan sedikit masa untuk mengembangkan sistem ini!
## 🚀Cabaran

Aplikasi web anda sangat ringkas, jadi terus kembangkan dengan menggunakan ramuan dan indeksnya daripada [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) data. Gabungan rasa yang manakah sesuai untuk menghasilkan hidangan kebangsaan tertentu?

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Ulasan & Pembelajaran Kendiri

Walaupun pelajaran ini hanya menyentuh kegunaan membina sistem pengesyoran untuk ramuan makanan, bidang aplikasi ML ini kaya dengan contoh. Baca lebih lanjut tentang cara sistem ini dibina:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Tugasan 

[Bina pengesyor baharu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->