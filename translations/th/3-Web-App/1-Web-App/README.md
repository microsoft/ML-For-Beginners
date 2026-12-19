# สร้างเว็บแอปเพื่อใช้งานโมเดล ML

ในบทเรียนนี้ คุณจะฝึกโมเดล ML ด้วยชุดข้อมูลที่ไม่ธรรมดา: _การพบเห็น UFO ตลอดศตวรรษที่ผ่านมา_, ซึ่งได้มาจากฐานข้อมูลของ NUFORC

คุณจะได้เรียนรู้:

- วิธี 'pickle' โมเดลที่ฝึกแล้ว
- วิธีใช้โมเดลดังกล่าวในแอป Flask

เราจะใช้โน้ตบุ๊กต่อไปเพื่อทำความสะอาดข้อมูลและฝึกโมเดล แต่คุณสามารถต่อยอดกระบวนการนี้ได้อีกขั้นด้วยการลองใช้โมเดลใน 'โลกจริง' หรือในเว็บแอป

ในการทำเช่นนี้ คุณต้องสร้างเว็บแอปโดยใช้ Flask

## [แบบทดสอบก่อนเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## การสร้างแอป

มีหลายวิธีในการสร้างเว็บแอปเพื่อใช้งานโมเดลแมชชีนเลิร์นนิง สถาปัตยกรรมเว็บของคุณอาจส่งผลต่อวิธีฝึกโมเดล ลองนึกภาพว่าคุณทำงานในธุรกิจแห่งหนึ่ง ซึ่งทีมวิทยาศาสตร์ข้อมูลได้ฝึกโมเดลที่ต้องการให้คุณนำไปใช้ในแอป

### ข้อควรพิจารณา

มีคำถามมากมายที่คุณต้องถาม:

- **เป็นเว็บแอปหรือแอปมือถือ?** หากคุณกำลังสร้างแอปมือถือหรือต้องการใช้โมเดลในบริบท IoT คุณอาจใช้ [TensorFlow Lite](https://www.tensorflow.org/lite/) และใช้โมเดลในแอป Android หรือ iOS
- **โมเดลจะอยู่ที่ไหน?** บนคลาวด์หรือในเครื่อง?
- **การรองรับการทำงานแบบออฟไลน์.** แอปต้องทำงานแบบออฟไลน์ได้หรือไม่?
- **ใช้เทคโนโลยีอะไรในการฝึกโมเดล?** เทคโนโลยีที่เลือกอาจส่งผลต่อเครื่องมือที่คุณต้องใช้
    - **การใช้ TensorFlow.** ตัวอย่างเช่น หากคุณฝึกโมเดลด้วย TensorFlow ระบบนิเวศของ TensorFlow มีความสามารถในการแปลงโมเดล TensorFlow ให้ใช้ในเว็บแอปได้โดยใช้ [TensorFlow.js](https://www.tensorflow.org/js/).
    - **การใช้ PyTorch.** หากคุณกำลังสร้างโมเดลโดยใช้ไลบรารีอย่าง [PyTorch](https://pytorch.org/)คุณสามารถส่งออกโมเดลในรูปแบบ [ONNX](https://onnx.ai/) (Open Neural Network Exchange) เพื่อนำไปใช้ในเว็บแอป JavaScript ที่รองรับ [Onnx Runtime](https://www.onnxruntime.ai/)ตัวเลือกนี้จะกล่าวถึงในบทเรียนถัดไปสำหรับโมเดลที่ฝึกด้วย Scikit-learn
    - **การใช้ Lobe.ai หรือ Azure Custom Vision.** หากคุณใช้ระบบ ML แบบ SaaS (ซอฟต์แวร์ในรูปแบบบริการ) เช่น [Lobe.ai](https://lobe.ai/) หรือ [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) เพื่อฝึกโมเดล ซอฟต์แวร์ประเภทนี้มีวิธีส่งออกโมเดลไปยังแพลตฟอร์มต่าง ๆ รวมถึงการสร้าง API เฉพาะที่แอปพลิเคชันออนไลน์ของคุณสามารถเรียกใช้งานผ่านคลาวด์ได้

คุณยังสามารถสร้างเว็บแอป Flask ทั้งระบบที่ฝึกโมเดลได้โดยตรงในเว็บเบราว์เซอร์ ซึ่งทำได้โดยใช้ TensorFlow.js ในบริบทของ JavaScript เช่นกัน

สำหรับจุดประสงค์ของเรา เนื่องจากเราใช้โน้ตบุ๊กที่ทำงานบน Python มาตลอด ลองมาดูขั้นตอนที่ต้องทำเพื่อส่งออกโมเดลที่ฝึกแล้วจากโน้ตบุ๊กให้อยู่ในรูปแบบที่เว็บแอปที่สร้างด้วย Python อ่านได้

## เครื่องมือ

สำหรับงานนี้ คุณต้องใช้เครื่องมือสองอย่าง ได้แก่ Flask และ Pickle ซึ่งทำงานบน Python ทั้งคู่

✅ คืออะไร [Flask](https://palletsprojects.com/p/flask/)? Flask ซึ่งผู้สร้างเรียกว่า 'ไมโครเฟรมเวิร์ก' มีฟีเจอร์พื้นฐานของเว็บเฟรมเวิร์กโดยใช้ Python และเอนจินเทมเพลตสำหรับสร้างหน้าเว็บ ลองดู [โมดูลการเรียนรู้นี้](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) เพื่อฝึกสร้างแอปด้วย Flask

✅ คืออะไร [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 เป็นโมดูล Python ที่ใช้ซีเรียลไลซ์และดีซีเรียลไลซ์โครงสร้างออบเจ็กต์ของ Python เมื่อคุณ 'pickle' โมเดล คุณจะซีเรียลไลซ์หรือทำให้โครงสร้างแบนราบเพื่อใช้บนเว็บ โปรดระวัง: pickle ไม่ได้ปลอดภัยโดยเนื้อแท้ ดังนั้นควรระมัดระวังหากได้รับข้อความให้ 'un-pickle' ไฟล์ ไฟล์ที่ผ่านการ pickle จะมีนามสกุล `.pkl`.

## แบบฝึกหัด - ทำความสะอาดข้อมูล

ในบทเรียนนี้ คุณจะใช้ข้อมูลจากการพบเห็น UFO จำนวน 80,000 ครั้ง ซึ่งรวบรวมโดย [NUFORC](https://nuforc.org) (ศูนย์รายงาน UFO แห่งชาติ)ข้อมูลนี้มีคำบรรยายการพบเห็น UFO ที่น่าสนใจอยู่บ้าง ตัวอย่างเช่น:

- **คำบรรยายตัวอย่างแบบยาว.** "ชายคนหนึ่งปรากฏตัวจากลำแสงที่ส่องลงบนสนามหญ้าในเวลากลางคืน แล้ววิ่งไปยังลานจอดรถของ Texas Instruments"
- **คำบรรยายตัวอย่างแบบสั้น.** "แสงไฟไล่ตามเรา"

สเปรดชีต [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) มีคอลัมน์เกี่ยวกับ `city`, `state` และ `country` สถานที่ที่พบเห็น วัตถุมี `shape` และ `latitude` ของวัตถุนั้น `longitude`.

ใน [โน้ตบุ๊ก](notebook.ipynb) เปล่าที่รวมอยู่ในบทเรียนนี้:

1. นำเข้า `pandas`, `matplotlib`และ `numpy` เช่นเดียวกับบทเรียนก่อนหน้า แล้วนำเข้าสเปรดชีต ufos คุณสามารถดูตัวอย่างชุดข้อมูลได้ที่:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. แปลงข้อมูล ufos เป็น DataFrame ขนาดเล็กพร้อมชื่อคอลัมน์ใหม่ ตรวจสอบค่าไม่ซ้ำกันในฟิลด์ `Country` ดังกล่าว

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. ตอนนี้คุณลดปริมาณข้อมูลที่ต้องจัดการได้โดยลบค่าที่หายไปทั้งหมด และนำเข้าเฉพาะการพบเห็นที่มีระยะเวลาระหว่าง 1–60 วินาที:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. นำเข้าไลบรารี `LabelEncoder` ของ Scikit-learn เพื่อแปลงค่าข้อความของประเทศให้เป็นตัวเลข:

    ✅ LabelEncoder เข้ารหัสข้อมูลตามลำดับตัวอักษร

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    ข้อมูลของคุณควรมีลักษณะดังนี้:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## แบบฝึกหัด - สร้างโมเดล

ตอนนี้คุณเตรียมฝึกโมเดลได้แล้ว โดยแบ่งข้อมูลออกเป็นกลุ่มฝึกและกลุ่มทดสอบ

1. เลือกฟีเจอร์สามรายการที่ต้องการใช้ฝึกเป็นเวกเตอร์ X ส่วนเวกเตอร์ y จะเป็น `Country`คุณต้องการป้อน `Seconds`, `Latitude` และ `Longitude` เพื่อให้ได้รหัสประเทศกลับมา

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. ฝึกโมเดลโดยใช้การถดถอยโลจิสติก:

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

ความแม่นยำก็ไม่เลว **(ประมาณ 95%)**, ซึ่งไม่น่าแปลกใจ เพราะ `Country` และ `Latitude/Longitude` มีความสัมพันธ์กัน

โมเดลที่คุณสร้างไม่ได้ล้ำหน้าอะไรนัก เพราะคุณน่าจะอนุมาน `Country` ได้จาก `Latitude` และ `Longitude`ของมัน แต่การลองฝึกโมเดลจากข้อมูลดิบที่คุณทำความสะอาดและส่งออก แล้วนำโมเดลนี้ไปใช้ในเว็บแอป ก็เป็นแบบฝึกหัดที่ดี

## แบบฝึกหัด - 'pickle' โมเดลของคุณ

ตอนนี้ถึงเวลา _pickle_ โมเดลของคุณแล้ว! คุณทำได้ด้วยโค้ดเพียงไม่กี่บรรทัด เมื่อโมเดลถูก _pickle_, แล้ว ให้โหลดโมเดลที่ผ่านการ pickle และทดสอบกับอาร์เรย์ข้อมูลตัวอย่างที่มีค่าระยะเวลาเป็นวินาที ละติจูด และลองจิจูด

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

โมเดลส่งค่ากลับมาเป็น **'3'**, ซึ่งเป็นรหัสประเทศของสหราชอาณาจักร เจ๋งไปเลย! 👽

โหลดเฉพาะไฟล์ pickle ที่คุณสร้างขึ้นเองหรือได้รับจากแหล่งที่เชื่อถือได้เท่านั้น การโหลดไฟล์ pickle อาจเรียกใช้โค้ด Python ได้ ฝึกและบันทึกโมเดลในสภาพแวดล้อม Python เดียวกับที่คุณใช้กับ Flask เพื่อให้เวอร์ชันของไลบรารีตรงกัน

> **ใช้ตัวอย่างนี้เป็นเดโมเพื่อการเรียนรู้ในเครื่องเท่านั้น.** แอปกำหนดค่า `debug=False`แต่เซิร์ฟเวอร์พัฒนาที่มาพร้อม Flask ยังคงมีไว้สำหรับฝึกใช้งานในเครื่อง ไม่ใช่สำหรับระบบใช้งานจริง อย่าเปิดให้บริการแก่สาธารณะ หากต้องการนำไปใช้งานจริง ให้ทำตาม [คำแนะนำสำหรับการใช้งาน Flask ในระบบจริง](https://flask.palletsprojects.com/en/stable/deploying/).

## แบบฝึกหัด - สร้างแอป Flask

ตอนนี้คุณสร้างแอป Flask เพื่อเรียกใช้โมเดลและส่งผลลัพธ์ที่คล้ายกันกลับมาได้แล้ว แต่แสดงผลในรูปแบบที่ดูสวยงามยิ่งขึ้น

1. เริ่มด้วยการสร้างโฟลเดอร์ชื่อ **web-app** ไว้ข้าง ๆ ไฟล์ _notebook.ipynb_ ซึ่งมีไฟล์ _ufo-model.pkl_ อยู่

1. สร้างโฟลเดอร์เพิ่มอีกสามโฟลเดอร์ภายในโฟลเดอร์นั้น: **static**, โดยมีโฟลเดอร์ **css** อยู่ภายใน และ **templates**. ตอนนี้คุณควรมีไฟล์และไดเรกทอรีดังต่อไปนี้:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ ดูโฟลเดอร์ solution เพื่อดูแอปที่สร้างเสร็จแล้ว

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. ไฟล์แรกที่ต้องสร้างในโฟลเดอร์ _web-app_ คือ **requirements.txt** เช่นเดียวกับไฟล์ _package.json_ ในแอป JavaScript ไฟล์นี้จะแสดงรายการ dependency ที่แอปต้องใช้ ในไฟล์ **requirements.txt** ให้เพิ่มบรรทัดต่อไปนี้:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. ตอนนี้ให้เรียกใช้ไฟล์นี้โดยไปที่โฟลเดอร์ _web-app_:

    ```bash
    cd web-app
    ```

1. พิมพ์คำสั่งต่อไปนี้ในเทอร์มินัล `pip install`เพื่อติดตั้งไลบรารีที่ระบุไว้ใน _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. ตอนนี้คุณพร้อมสร้างไฟล์เพิ่มอีกสามไฟล์เพื่อทำแอปให้เสร็จแล้ว:

    1. สร้างไฟล์ **app.py** ไว้ในโฟลเดอร์ราก
    2. สร้างไฟล์ **index.html** ไว้ในไดเรกทอรี _templates_ .
    3. สร้างไฟล์ **styles.css** ไว้ในไดเรกทอรี _static/css_ .

1. เขียนโค้ดในไฟล์ _styles.css_ โดยเพิ่มสไตล์เล็กน้อย:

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

1. ต่อไป เขียนโค้ดในไฟล์ _index.html_ :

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

    ลองดูการใช้เทมเพลตในไฟล์นี้ สังเกตไวยากรณ์ 'mustache' ที่อยู่รอบตัวแปรซึ่งแอปจะส่งมาให้ เช่น ข้อความการคาดการณ์ `{{}}`นอกจากนี้ยังมีฟอร์มที่ส่งการคาดการณ์ไปยังเส้นทาง `/predict` ดังกล่าว

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. ในไฟล์ `app.py` ให้เพิ่ม:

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

    > 💡 เคล็ดลับ: ปิดโหมดดีบักไว้สำหรับตัวอย่างนี้ เซิร์ฟเวอร์ที่มาพร้อม Flask มีไว้เพื่อการเรียนรู้ในเครื่อง ไม่ใช่สำหรับโฮสต์ระบบใช้งานจริง

หากคุณเรียกใช้ `python app.py` หรือ `python3 app.py` เว็บเซิร์ฟเวอร์ของคุณจะเริ่มทำงานในเครื่อง และคุณสามารถกรอกแบบฟอร์มสั้น ๆ เพื่อหาคำตอบสำหรับคำถามที่คาใจว่ามีผู้พบเห็น UFO ที่ไหนบ้าง!

ก่อนทำเช่นนั้น ลองดูส่วนต่าง ๆ ของ `app.py`:

1. ขั้นแรก ระบบจะโหลด dependency และเริ่มต้นแอป
1. จากนั้นจึงนำเข้าโมเดล
1. ต่อมา index.html จะถูกเรนเดอร์ที่เส้นทางหลัก

ที่เส้นทาง `/predict` จะเกิดหลายขั้นตอนเมื่อมีการส่งฟอร์ม:

1. แอปจะตรวจสอบว่าฟอร์มมีค่าครบหนึ่งค่าสำหรับแต่ละฟิลด์ที่ระบุชื่อไว้พอดีหรือไม่ วินาทีต้องอยู่ระหว่าง 1 ถึง 60 ซึ่งตรงกับข้อมูลฝึก ละติจูดต้องอยู่ระหว่าง -90 ถึง 90 องศา และลองจิจูดต้องอยู่ระหว่าง -180 ถึง 180 องศา ยอมรับค่าทศนิยมได้ หากไม่มีค่า มีค่าเกินมา มีค่าซ้ำ ไม่ใช่ตัวเลข ไม่ใช่ค่าจำกัด หรืออยู่นอกช่วง ระบบจะส่งฟอร์มกลับพร้อมคำอธิบายและสถานะ HTTP `400` (คำขอไม่ถูกต้อง).
1. ค่าที่ถูกต้องจะถูกใส่ลงใน DataFrame หนึ่งแถว โดยใช้ชื่อคอลัมน์และลำดับเดียวกับข้อมูลฝึก: `Seconds`, `Latitude`, `Longitude`ลำดับของฟอร์มที่ส่งมาไม่มีผลต่อความหมายของฟีเจอร์
2. ชื่อประเทศที่ต้องการแสดงจะถูกแปลงกลับจากรหัสประเทศที่โมเดลคาดการณ์ให้อยู่ในรูปข้อความที่อ่านเข้าใจได้ แล้วส่งค่านั้นกลับไปยัง index.html เพื่อเรนเดอร์ในเทมเพลต

การใช้โมเดลด้วยวิธีนี้ผ่าน Flask และโมเดลที่ผ่านการ pickle นั้นค่อนข้างตรงไปตรงมา สิ่งที่ยากที่สุดคือการทำความเข้าใจว่าข้อมูลที่จะส่งให้โมเดลมีรูปแบบอย่างไรจึงจะได้ผลการคาดการณ์ ทั้งหมดขึ้นอยู่กับวิธีฝึกโมเดล โมเดลนี้ต้องรับข้อมูลสามจุดตามลำดับเพื่อให้ได้ผลการคาดการณ์

หากต้องการตรวจสอบตัวอย่างที่เสร็จแล้ว ให้เรียกใช้ `python -m unittest discover -s solution/web-app -p test_app.py -v` จากไดเรกทอรีบทเรียนนี้ การทดสอบจะเรียกใช้เซลล์ Python ในโน้ตบุ๊ก solution ภายในสำเนาชั่วคราว สร้างโมเดลของตนเอง และตรวจสอบการคาดการณ์ที่ถูกต้อง ลำดับฟิลด์ อินพุตที่ไม่ถูกต้อง ตำแหน่งโมเดล และการตั้งค่าดีบัก โดยจะไม่เขียนทับโมเดลหรือโน้ตบุ๊กของคุณ

ในการทำงานแบบมืออาชีพ คุณจะเห็นได้ว่าการสื่อสารที่ดีระหว่างผู้ฝึกโมเดลกับผู้ที่นำโมเดลไปใช้ในเว็บหรือแอปมือถือเป็นสิ่งจำเป็น สำหรับกรณีของเรา มีเพียงคนเดียว นั่นก็คือคุณ!

---

## 🚀 ภารกิจ

แทนที่จะทำงานในโน้ตบุ๊กแล้วนำเข้าโมเดลไปยังแอป Flask คุณสามารถฝึกโมเดลภายในแอป Flask ได้โดยตรง! ลองแปลงโค้ด Python ในโน้ตบุ๊กของคุณ อาจทำหลังจากทำความสะอาดข้อมูลแล้ว เพื่อฝึกโมเดลจากภายในแอปบนเส้นทางที่เรียกว่า `train`. ข้อดีและข้อเสียของการใช้วิธีนี้มีอะไรบ้าง?

## [แบบทดสอบหลังการบรรยาย](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## ทบทวนและศึกษาด้วยตนเอง

มีหลายวิธีในการสร้างเว็บแอปเพื่อใช้งานโมเดล ML จงเขียนรายการวิธีต่าง ๆ ที่คุณสามารถใช้ JavaScript หรือ Python เพื่อสร้างเว็บแอปที่ใช้ประโยชน์จากแมชชีนเลิร์นนิง พิจารณาสถาปัตยกรรม: โมเดลควรอยู่ในแอปหรือทำงานบนคลาวด์? หากเลือกอย่างหลัง คุณจะเข้าถึงโมเดลได้อย่างไร? วาดแผนภาพสถาปัตยกรรมสำหรับโซลูชันเว็บที่ประยุกต์ใช้ ML

## งานที่มอบหมาย

[ลองใช้โมเดลอื่น](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->