# สร้างเว็บแอปแนะนำอาหาร

ในบทเรียนนี้ คุณจะสร้างโมเดลจำแนกประเภทโดยใช้เทคนิคบางอย่างที่ได้เรียนรู้จากบทเรียนก่อนหน้า และชุดข้อมูลอาหารที่ใช้ตลอดบทเรียนชุดนี้ นอกจากนี้ คุณจะสร้างเว็บแอปขนาดเล็กเพื่อใช้โมเดลที่บันทึกไว้ โดยอาศัยเว็บรันไทม์ของ Onnx

หนึ่งในการใช้งานแมชชีนเลิร์นนิงเชิงปฏิบัติที่มีประโยชน์มากที่สุดคือการสร้างระบบแนะนำ และวันนี้คุณเริ่มก้าวแรกไปในทิศทางนั้นได้!

[![นำเสนอเว็บแอปนี้](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 คลิกภาพด้านบนเพื่อดูวิดีโอ: Jen Looper สร้างเว็บแอปโดยใช้ข้อมูลอาหารที่จำแนกประเภทแล้ว

## [แบบทดสอบก่อนเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/25)

ในบทเรียนนี้ คุณจะได้เรียนรู้:

- วิธีสร้างโมเดลและบันทึกเป็นโมเดล Onnx
- วิธีใช้ Netron เพื่อตรวจสอบโมเดล
- วิธีใช้โมเดลของคุณในเว็บแอปเพื่ออนุมานผล

## สร้างโมเดลของคุณ

การสร้างระบบ ML เชิงประยุกต์เป็นส่วนสำคัญในการนำเทคโนโลยีเหล่านี้มาใช้กับระบบธุรกิจของคุณ คุณสามารถใช้โมเดลภายในเว็บแอปพลิเคชันของคุณ (และจึงใช้งานในบริบทออฟไลน์ได้หากจำเป็น) โดยใช้ Onnx

ใน [บทเรียนก่อนหน้า](../../3-Web-App/1-Web-App/README.md)คุณได้สร้างโมเดล Regression เกี่ยวกับการพบเห็น UFO แล้วทำการ “ดอง” โมเดลและนำไปใช้ในแอป Flask แม้สถาปัตยกรรมนี้จะมีประโยชน์อย่างยิ่งที่ควรทำความเข้าใจ แต่ก็เป็นแอป Python แบบฟูลสแตก และข้อกำหนดของคุณอาจรวมถึงการใช้แอปพลิเคชัน JavaScript ด้วย 

ในบทเรียนนี้ คุณสามารถสร้างระบบพื้นฐานที่ใช้ JavaScript สำหรับการอนุมานผลได้ แต่ก่อนอื่น คุณต้องฝึกโมเดลและแปลงโมเดลให้ใช้งานกับ Onnx ได้

## แบบฝึกหัด - ฝึกโมเดลจำแนกประเภท

ขั้นแรก ฝึกโมเดลจำแนกประเภทโดยใช้ชุดข้อมูลอาหารที่ผ่านการทำความสะอาดแล้วซึ่งเราใช้กัน 

1. เริ่มต้นด้วยการนำเข้าไลบรารีที่มีประโยชน์:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    คุณต้องใช้ '[skl2onnx](https://onnx.ai/sklearn-onnx/)' เพื่อช่วยแปลงโมเดล Scikit-learn ของคุณเป็นรูปแบบ Onnx

1. จากนั้น จัดการข้อมูลของคุณแบบเดียวกับที่ทำในบทเรียนก่อนหน้า โดยอ่านไฟล์ CSV ด้วย `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. นำสองคอลัมน์แรกที่ไม่จำเป็นออก แล้วบันทึกข้อมูลที่เหลือเป็น 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. บันทึกป้ายกำกับเป็น 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### เริ่มขั้นตอนการฝึก

เราจะใช้ไลบรารี 'SVC' ซึ่งมีความแม่นยำดี

1. นำเข้าไลบรารีที่เหมาะสมจาก Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. แยกชุดฝึกและชุดทดสอบโดยคงสัดส่วนของคลาสไว้ จากนั้นปรับสมดุลเฉพาะชุดฝึก:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    การใช้ SMOTE ก่อนแบ่งชุดข้อมูลอาจทำให้ข้อมูลรั่วไหลและทำให้คะแนนประเมินสูงเกินจริง อย่าปรับเปลี่ยนชุดทดสอบ: ควรมีเฉพาะสูตรอาหารต้นฉบับและมีการกระจายคลาสตามธรรมชาติ

1. สร้างโมเดลจำแนกประเภท SVC แบบเดียวกับที่ทำในบทเรียนก่อนหน้า:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. จากนั้นทดสอบโมเดลของคุณ โดยเรียกใช้ `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. พิมพ์รายงานการจำแนกประเภทเพื่อตรวจสอบคุณภาพของโมเดล:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    นี่คือตัวอย่างรายงานจากสูตรอาหารต้นฉบับในชุดทดสอบ (ผลลัพธ์อาจแตกต่างกันตามเวอร์ชันของไลบรารี):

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

### แปลงโมเดลของคุณเป็น Onnx

ตรวจสอบให้แน่ใจว่าแปลงโดยใช้จำนวน Tensor ที่ถูกต้อง ชุดข้อมูลนี้มีส่วนผสม 380 รายการ ดังนั้นคุณต้องระบุจำนวนดังกล่าวใน `FloatTensorType`:

1. แปลงโดยใช้จำนวน Tensor เท่ากับ 380

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. สร้าง onx และบันทึกเป็นไฟล์ **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > โปรดทราบว่าคุณสามารถส่ง [options](https://onnx.ai/sklearn-onnx/parameterized.html) ไปในสคริปต์การแปลงได้ ในกรณีนี้ เราส่ง 'nocl' เป็น True และ 'zipmap' เป็น False เนื่องจากนี่เป็นโมเดลจำแนกประเภท คุณจึงเลือกนำ ZipMap ออกได้ ซึ่งจะสร้างรายการพจนานุกรม (ไม่จำเป็น). `nocl` หมายถึงการรวมข้อมูลคลาสไว้ในโมเดล ลดขนาดโมเดลได้โดยตั้งค่า `nocl` เป็น 'True' 

เมื่อเรียกใช้โน้ตบุ๊กทั้งหมด ตอนนี้ระบบจะสร้างโมเดล Onnx และบันทึกลงในโฟลเดอร์นี้

## ดูโมเดลของคุณ

โมเดล Onnx มองเห็นได้ไม่ชัดนักใน Visual Studio Code แต่มีซอฟต์แวร์ฟรีที่ดีมากซึ่งนักวิจัยจำนวนมากใช้เพื่อแสดงภาพโมเดลและตรวจสอบว่าสร้างได้ถูกต้อง ดาวน์โหลด [Netron](https://github.com/lutzroeder/Netron) แล้วเปิดไฟล์ model.onnx ของคุณ คุณจะเห็นภาพแสดงโมเดลอย่างง่าย พร้อมอินพุต 380 รายการและตัวจำแนกประเภท:

![ภาพแสดงผลจาก Netron](../../../../translated_images/th/netron.a05f39410211915e.webp)

Netron เป็นเครื่องมือที่มีประโยชน์สำหรับดูโมเดลของคุณ

ตอนนี้คุณพร้อมแล้วที่จะนำโมเดลแสนสะดวกนี้ไปใช้ในเว็บแอป มาสร้างแอปที่จะเป็นประโยชน์เมื่อคุณเปิดตู้เย็นและพยายามคิดว่าจะใช้ส่วนผสมที่เหลืออยู่ชุดใดทำอาหารสัญชาติหนึ่งได้บ้าง โดยให้โมเดลของคุณเป็นผู้กำหนด

## สร้างเว็บแอปแนะนำ

คุณสามารถใช้โมเดลของคุณได้โดยตรงในเว็บแอป สถาปัตยกรรมนี้ยังช่วยให้คุณเรียกใช้โมเดลในเครื่อง และแม้แต่ออฟไลน์ได้หากจำเป็น เริ่มต้นด้วยการสร้าง `index.html` ไฟล์ในโฟลเดอร์เดียวกับที่คุณบันทึก `model.onnx` ไฟล์ไว้

1. ในไฟล์นี้ _index.html_, ให้เพิ่มมาร์กอัปต่อไปนี้:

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

1. ตอนนี้ ภายในแท็ก `body` ให้เพิ่มมาร์กอัปเล็กน้อยเพื่อแสดงรายการช่องทำเครื่องหมายที่สะท้อนส่วนผสมบางรายการ:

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

    สังเกตว่าช่องทำเครื่องหมายแต่ละช่องมีค่า ค่านี้แสดงดัชนีตำแหน่งที่พบส่วนผสมในชุดข้อมูล ตัวอย่างเช่น Apple ในรายการเรียงตามตัวอักษรนี้อยู่ในคอลัมน์ที่ห้า จึงมีค่าเป็น '4' เนื่องจากเราเริ่มนับจาก 0 คุณสามารถดู [สเปรดชีตส่วนผสม](../../../../4-Classification/data/ingredient_indexes.csv) เพื่อค้นหาดัชนีของส่วนผสมที่ต้องการ

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. ขั้นแรก ให้นำเข้า [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime ใช้เพื่อให้สามารถเรียกใช้โมเดล Onnx ของคุณบนแพลตฟอร์มฮาร์ดแวร์ได้หลากหลาย พร้อมการปรับประสิทธิภาพและ API สำหรับใช้งาน

1. เมื่อติดตั้ง Runtime แล้ว คุณก็เรียกใช้งานได้:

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

ในโค้ดนี้มีหลายสิ่งเกิดขึ้น:

1. คุณสร้างอาร์เรย์ที่มีค่าที่เป็นไปได้ 380 ค่า (1 หรือ 0) เพื่อกำหนดและส่งไปยังโมเดลสำหรับการอนุมาน โดยขึ้นอยู่กับว่ามีการเลือกช่องทำเครื่องหมายของส่วนผสมนั้นหรือไม่
2. คุณสร้างอาร์เรย์ของช่องทำเครื่องหมายและวิธีตรวจสอบว่าเลือกช่องเหล่านั้นหรือไม่ใน `init` ฟังก์ชันที่เรียกใช้เมื่อแอปพลิเคชันเริ่มทำงาน เมื่อเลือกช่องทำเครื่องหมาย `ingredients` อาร์เรย์จะเปลี่ยนแปลงเพื่อสะท้อนส่วนผสมที่เลือก
3. คุณสร้าง `testCheckboxes` ฟังก์ชันที่ตรวจสอบว่ามีการเลือกช่องทำเครื่องหมายหรือไม่
4. คุณใช้ฟังก์ชัน `startInference` เมื่อกดปุ่ม และหากมีการเลือกช่องทำเครื่องหมายอย่างน้อยหนึ่งช่อง คุณก็จะเริ่มการอนุมาน
5. ขั้นตอนการอนุมานประกอบด้วย:
   1. ตั้งค่าให้โหลดโมเดลแบบอะซิงโครนัส
   2. สร้างโครงสร้าง Tensor เพื่อส่งไปยังโมเดล
   3. สร้าง 'feeds' ที่สะท้อน `float_input` input ที่คุณสร้างขึ้นตอนฝึกโมเดล (คุณใช้ Netron ตรวจสอบชื่อนี้ได้)
   4. ส่ง 'feeds' เหล่านี้ไปยังโมเดลและรอรับการตอบกลับ

## ทดสอบแอปพลิเคชันของคุณ

เปิดเทอร์มินัลใน Visual Studio Code ที่โฟลเดอร์ซึ่งมีไฟล์ index.html ตรวจสอบให้แน่ใจว่าคุณได้ติดตั้ง [http-server](https://www.npmjs.com/package/http-server) ไว้ทั่วทั้งระบบแล้ว แล้วพิมพ์ `http-server` ที่พรอมป์ต์ จากนั้น localhost ควรเปิดขึ้น และคุณจะดูเว็บแอปของคุณได้ ตรวจสอบว่าแนะนำอาหารประเภทใดโดยใช้ส่วนผสมต่าง ๆ:

![เว็บแอปแนะนำอาหารจากส่วนผสม](../../../../translated_images/th/web-app.4c76450cabe20036.webp)

ยินดีด้วย คุณสร้างเว็บแอป “แนะนำ” ที่มีเพียงไม่กี่ช่องเสร็จแล้ว ลองใช้เวลาเพิ่มฟีเจอร์ให้ระบบนี้!
## 🚀ความท้าทาย

เว็บแอปของคุณยังเรียบง่ายมาก ดังนั้นลองต่อยอดโดยใช้ส่วนผสมและดัชนีของส่วนผสมจาก [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) ข้อมูล องค์ประกอบของรสชาติแบบใดที่เหมาะสำหรับทำอาหารประจำชาติแต่ละเมนู

## [แบบทดสอบหลังเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## ทบทวนและศึกษาด้วยตนเอง

แม้บทเรียนนี้จะแตะเพียงเรื่องประโยชน์ของการสร้างระบบแนะนำส่วนผสมอาหาร แต่การประยุกต์ใช้ ML ในด้านนี้มีตัวอย่างมากมาย ลองอ่านเพิ่มเติมเกี่ยวกับวิธีสร้างระบบเหล่านี้:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## งานที่มอบหมาย 

[สร้างระบบแนะนำใหม่](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->