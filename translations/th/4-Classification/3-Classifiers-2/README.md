# ตัวจำแนกประเภท Cuisine 2

ในบทเรียนการจำแนกประเภทบทที่สองนี้ คุณจะได้สำรวจวิธีเพิ่มเติมในการจำแนกข้อมูลเชิงตัวเลข และเรียนรู้ผลที่ตามมาจากการเลือกใช้ตัวจำแนกประเภทตัวหนึ่งแทนอีกตัวหนึ่ง

## [แบบทดสอบก่อนเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### ข้อกำหนดเบื้องต้น

เราสมมติว่าคุณเรียนบทเรียนก่อนหน้าเสร็จแล้ว และมีชุดข้อมูลที่ทำความสะอาดแล้วอยู่ในโฟลเดอร์ `data` ของคุณชื่อ _ที่ทำความสะอาดแล้ว_cuisines.csv_ ที่โฟลเดอร์รากของโฟลเดอร์บทเรียน 4 บทนี้

### การเตรียมตัว

เราได้โหลดไฟล์ _notebook.ipynb_ ของคุณพร้อมชุดข้อมูลที่ทำความสะอาดแล้ว และแบ่งข้อมูลออกเป็นดาตาเฟรม X และ y ซึ่งพร้อมสำหรับกระบวนการสร้างโมเดล

## แผนที่การจำแนกประเภท

ก่อนหน้านี้ คุณได้เรียนรู้เกี่ยวกับตัวเลือกต่าง ๆ ในการจำแนกข้อมูลโดยใช้เอกสารสรุปของ Microsoft Scikit-learn มีเอกสารสรุปที่คล้ายกันแต่มีรายละเอียดมากกว่า ซึ่งช่วยจำกัดตัวเลือกของตัวประมาณค่าให้แคบลงได้อีก (อีกคำหนึ่งที่ใช้เรียกตัวจำแนกประเภท):

![แผนที่ ML จาก Scikit-learn](../../../../translated_images/th/map.e963a6a51349425a.webp)
> เคล็ดลับ: [ไปดูแผนที่นี้ทางออนไลน์](https://scikit-learn.org/stable/tutorial/machine_learning_map/) แล้วคลิกตามเส้นทางเพื่ออ่านเอกสารประกอบ

### แผนการ

แผนที่นี้มีประโยชน์มากเมื่อคุณเข้าใจข้อมูลของตนเองอย่างชัดเจนแล้ว เพราะคุณสามารถ 'เดิน' ไปตามเส้นทางเพื่อตัดสินใจได้ว่า:

- เรามี >50 ตัวอย่าง
- เราต้องการทำนายหมวดหมู่
- เรามีข้อมูลที่ติดป้ายกำกับแล้ว
- เรามีตัวอย่างน้อยกว่า 100K รายการ
- ✨ เราสามารถเลือกใช้ Linear SVC
- หากวิธีนั้นไม่ได้ผล เนื่องจากเรามีข้อมูลเชิงตัวเลข
    - เราสามารถลองใช้ ✨ ตัวจำแนกประเภท KNeighbors 
      - หากวิธีนั้นไม่ได้ผล ให้ลองใช้ ✨ SVC และ ✨ ตัวจำแนกประเภทแบบ Ensemble

นี่เป็นเส้นทางที่มีประโยชน์มากให้ลองทำตาม

## แบบฝึกหัด - แบ่งข้อมูล

เมื่อทำตามเส้นทางนี้ เราควรเริ่มจากการนำเข้าไลบรารีที่ต้องใช้

1. นำเข้าไลบรารีที่จำเป็น:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. แบ่งข้อมูลสำหรับฝึกและทดสอบ:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

อย่าปรับจำนวนข้อมูลในชุดทดสอบ เพื่อให้มีเฉพาะสูตรอาหารต้นฉบับและสัดส่วนของแต่ละคลาสตามธรรมชาติเท่านั้น ต้องเรียกใช้ SMOTE หลังจากแบ่งข้อมูลแล้ว และใช้กับข้อมูลฝึกเท่านั้น เพื่อป้องกันข้อมูลรั่วไหลเข้าสู่การประเมินผล ผลลัพธ์ด้านล่างเป็นเพียงตัวอย่าง คะแนนอาจแตกต่างกันไปตามเวอร์ชันของไลบรารีและความสุ่มของตัวจำแนกประเภท

## ตัวจำแนกประเภท Linear SVC

การจัดกลุ่ม Support-Vector (SVC) เป็นส่วนหนึ่งของตระกูลเทคนิค ML ที่เรียกว่า Support-Vector machines (เรียนรู้เพิ่มเติมเกี่ยวกับวิธีเหล่านี้ด้านล่าง). ในวิธีนี้ คุณสามารถเลือก 'เคอร์เนล' เพื่อกำหนดวิธีจัดกลุ่มป้ายกำกับได้ พารามิเตอร์ 'C' หมายถึง 'การทำให้เป็นปกติ' ซึ่งควบคุมอิทธิพลของพารามิเตอร์ เคอร์เนลอาจเป็นแบบใดแบบหนึ่งจาก [หลายแบบ](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); ที่นี่เรากำหนดเป็น 'linear' เพื่อให้ใช้ประโยชน์จาก Linear SVC ได้ ค่าเริ่มต้นของ Probability คือ 'false' แต่ที่นี่เรากำหนดเป็น 'true' เพื่อรวบรวมค่าประมาณความน่าจะเป็น เรากำหนด random state เป็น '0' เพื่อสับเปลี่ยนข้อมูลและหาค่าความน่าจะเป็น

### แบบฝึกหัด - ใช้ Linear SVC

เริ่มจากสร้างอาร์เรย์ของตัวจำแนกประเภท คุณจะค่อย ๆ เพิ่มรายการลงในอาร์เรย์นี้ขณะทดสอบ 

1. เริ่มด้วย Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. ฝึกโมเดลโดยใช้ Linear SVC แล้วพิมพ์รายงาน:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    ผลลัพธ์ค่อนข้างดี:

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

## ตัวจำแนกประเภท K-Neighbors

K-Neighbors เป็นส่วนหนึ่งของตระกูลวิธี ML ที่เรียกว่า "neighbors" ซึ่งใช้ได้ทั้งกับการเรียนรู้แบบมีผู้สอนและไม่มีผู้สอน วิธีนี้จะสร้างจุดจำนวนหนึ่งไว้ล่วงหน้า แล้วรวบรวมข้อมูลรอบจุดเหล่านั้นเพื่อให้ทำนายป้ายกำกับทั่วไปของข้อมูลได้

### แบบฝึกหัด - ใช้ตัวจำแนกประเภท K-Neighbors

ตัวจำแนกประเภทก่อนหน้านี้ทำงานได้ดีและใช้กับข้อมูลได้ดี แต่อาจทำให้ความแม่นยำดีขึ้นได้อีก ลองใช้ตัวจำแนกประเภท K-Neighbors

1. เพิ่มบรรทัดหนึ่งลงในอาร์เรย์ตัวจำแนกประเภทของคุณ (ใส่เครื่องหมายจุลภาคหลังรายการ Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    ผลลัพธ์แย่ลงเล็กน้อย:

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

    ✅ เรียนรู้เกี่ยวกับ [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## ตัวจำแนกประเภท Support Vector

ตัวจำแนกประเภท Support-Vector เป็นส่วนหนึ่งของตระกูล [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ของวิธี ML ที่ใช้กับงานจำแนกประเภทและการถดถอย SVM จะ "แมปตัวอย่างสำหรับฝึกให้เป็นจุดในปริภูมิ" เพื่อเพิ่มระยะห่างระหว่างสองหมวดหมู่ให้มากที่สุด จากนั้นข้อมูลใหม่จะถูกแมปลงในปริภูมินี้เพื่อให้ทำนายหมวดหมู่ได้

### แบบฝึกหัด - ใช้ตัวจำแนกประเภท Support Vector

มาลองเพิ่มความแม่นยำอีกเล็กน้อยด้วยตัวจำแนกประเภท Support Vector

1. ใส่เครื่องหมายจุลภาคหลังรายการ K-Neighbors แล้วเพิ่มบรรทัดนี้:

    ```python
    'SVC': SVC(),
    ```

    ผลลัพธ์ค่อนข้างดี!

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

    ✅ เรียนรู้เกี่ยวกับ [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## ตัวจำแนกประเภทแบบ Ensemble

มาทำตามเส้นทางให้จบ แม้ว่าการทดสอบก่อนหน้าจะได้ผลค่อนข้างดีแล้วก็ตาม ลองใช้ 'ตัวจำแนกประเภทแบบ Ensemble' โดยเฉพาะ Random Forest และ AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

ผลลัพธ์ช่วยให้เราเปรียบเทียบ Random Forest กับ AdaBoost โดยใช้สูตรอาหารต้นฉบับชุดทดสอบเดียวกันได้:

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

✅ เรียนรู้เกี่ยวกับ [ตัวจำแนกประเภทแบบ Ensemble](https://scikit-learn.org/stable/modules/ensemble.html)

วิธีการเรียนรู้ของเครื่องนี้ "รวมผลการทำนายจากตัวประมาณค่าพื้นฐานหลายตัว" เพื่อปรับปรุงคุณภาพของโมเดล ในตัวอย่างของเรา เราใช้ Random Trees และ AdaBoost 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)ซึ่งเป็นวิธีหาค่าเฉลี่ย จะสร้าง 'ป่า' ของ 'ต้นไม้ตัดสินใจ' ที่เติมความสุ่มเข้าไปเพื่อหลีกเลี่ยงการปรับให้เข้ากับข้อมูลฝึกมากเกินไป ส่วนพารามิเตอร์ n_estimators กำหนดเป็นจำนวนต้นไม้

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) จะฝึกตัวจำแนกประเภทกับชุดข้อมูล แล้วฝึกสำเนาของตัวจำแนกประเภทนั้นกับชุดข้อมูลเดิม โดยให้ความสำคัญกับน้ำหนักของรายการที่จำแนกผิด และปรับการฝึกของตัวจำแนกประเภทตัวถัดไปเพื่อแก้ไขข้อผิดพลาด

---

## 🚀โจทย์ท้าทาย

เทคนิคเหล่านี้แต่ละแบบมีพารามิเตอร์จำนวนมากที่คุณปรับแต่งได้ ลองค้นคว้าค่าพารามิเตอร์เริ่มต้นของแต่ละแบบ และพิจารณาว่าการปรับพารามิเตอร์เหล่านี้จะส่งผลต่อคุณภาพของโมเดลอย่างไร

## [แบบทดสอบหลังเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## ทบทวนและศึกษาด้วยตนเอง

บทเรียนเหล่านี้มีศัพท์เฉพาะอยู่มาก ลองใช้เวลาสักครู่ทบทวน [รายการนี้](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ของคำศัพท์ที่มีประโยชน์!

## งานที่มอบหมาย 

[การทดลองปรับพารามิเตอร์](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->