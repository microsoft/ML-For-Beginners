# ตัวจำแนกประเภทอาหาร 1

ในบทเรียนนี้ คุณจะใช้ชุดข้อมูลที่บันทึกไว้จากบทเรียนก่อน ซึ่งประกอบด้วยข้อมูลอาหารที่สะอาดและไม่สมดุล

คุณจะใช้ชุดข้อมูลนี้กับตัวจำแนกประเภทหลากหลายชนิดเพื่อ _ทำนายอาหารประจำชาติที่กำหนดจากกลุ่มส่วนผสม_. ระหว่างทำเช่นนั้น คุณจะได้เรียนรู้เพิ่มเติมเกี่ยวกับวิธีต่าง ๆ ที่สามารถนำอัลกอริทึมมาใช้กับงานจำแนกประเภท

## [แบบทดสอบก่อนเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# การเตรียมตัว

สมมติว่าคุณทำ [บทเรียนที่ 1](../1-Introduction/README.md)เสร็จแล้ว ตรวจสอบให้แน่ใจว่า _ไฟล์ที่ทำความสะอาดแล้ว_cuisines.csv_ อยู่ในโฟลเดอร์ราก `/data` สำหรับบทเรียนทั้งสี่นี้

## แบบฝึกหัด - ทำนายอาหารประจำชาติ

1. ทำงานในโฟลเดอร์ _notebook.ipynb_ ของบทเรียนนี้ แล้วนำเข้าไฟล์นั้นพร้อมกับไลบรารี Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    ข้อมูลมีลักษณะดังนี้:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. ตอนนี้ให้นำเข้าไลบรารีเพิ่มเติมอีกหลายรายการ:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. แบ่งพิกัด X และ y ออกเป็น DataFrame สองชุดสำหรับการฝึก `cuisine` สามารถเป็น DataFrame ของป้ายกำกับได้:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    ข้อมูลจะมีลักษณะดังนี้:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. ลบ `Unnamed: 0` คอลัมน์และ `cuisine` คอลัมน์ โดยตั้งชื่อว่า `drop()`. บันทึกข้อมูลที่เหลือเป็นคุณลักษณะสำหรับการฝึก:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    คุณลักษณะของคุณมีลักษณะดังนี้:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

ตอนนี้คุณก็พร้อมที่จะฝึกโมเดลแล้ว!

## การเลือกตัวจำแนกประเภท

เมื่อข้อมูลของคุณสะอาดและพร้อมสำหรับการฝึกแล้ว คุณต้องตัดสินใจว่าจะใช้อัลกอริทึมใดกับงานนี้ 

Scikit-learn จัดการจำแนกประเภทไว้ในหมวดการเรียนรู้แบบมีผู้สอน ซึ่งในหมวดนี้มีวิธีจำแนกประเภทให้เลือกมากมาย [ความหลากหลาย](https://scikit-learn.org/stable/supervised_learning.html) อาจทำให้สับสนไม่น้อยเมื่อเห็นครั้งแรก วิธีการต่อไปนี้ล้วนมีเทคนิคการจำแนกประเภทอยู่ด้วย:

- โมเดลเชิงเส้น
- เครื่องเวกเตอร์รองรับ
- การไล่ระดับสีแบบสุ่ม
- เพื่อนบ้านที่ใกล้ที่สุด
- กระบวนการเกาส์เซียน
- ต้นไม้ตัดสินใจ
- วิธีการแบบกลุ่ม (ตัวจำแนกประเภทแบบลงคะแนนเสียง)
- อัลกอริทึมแบบหลายคลาสและหลายเอาต์พุต (การจำแนกประเภทแบบหลายคลาสและหลายป้ายกำกับ การจำแนกประเภทแบบหลายคลาส-หลายเอาต์พุต)

> คุณยังสามารถใช้ [โครงข่ายประสาทเทียมเพื่อจำแนกข้อมูลได้](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)แต่หัวข้อนี้อยู่นอกขอบเขตของบทเรียนนี้

### ควรเลือกตัวจำแนกประเภทตัวใด?

แล้วคุณควรเลือกตัวจำแนกประเภทตัวใด? บ่อยครั้ง การลองใช้หลายตัวแล้วค้นหาผลลัพธ์ที่ดีเป็นวิธีทดสอบอย่างหนึ่ง Scikit-learn มี [การเปรียบเทียบแบบเคียงข้างกัน](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) บนชุดข้อมูลที่สร้างขึ้น โดยเปรียบเทียบ KNeighbors, SVC สองรูปแบบ, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB และ QuadraticDiscrinationAnalysis พร้อมแสดงผลลัพธ์เป็นภาพดังนี้: 

![การเปรียบเทียบตัวจำแนกประเภท](../../../../translated_images/th/comparison.edfab56193a85e7f.webp)
> กราฟที่สร้างจากเอกสารประกอบของ Scikit-learn

> AutoML แก้ปัญหานี้ได้อย่างเป็นระเบียบ โดยทำการเปรียบเทียบเหล่านี้บนคลาวด์ ทำให้คุณเลือกอัลกอริทึมที่เหมาะกับข้อมูลได้ ลองใช้ได้ [ที่นี่](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### แนวทางที่ดีกว่า

อย่างไรก็ตาม แทนที่จะเดาสุ่ม แนวทางที่ดีกว่าคือทำตามแนวคิดในเอกสารสรุป [สรุปย่อเกี่ยวกับ ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)ที่ดาวน์โหลดได้ฉบับนี้ ที่นี่เราจะเห็นว่าสำหรับปัญหาแบบหลายคลาสของเรา มีตัวเลือกอยู่หลายแบบ:

![เอกสารสรุปสำหรับปัญหาแบบหลายคลาส](../../../../translated_images/th/cheatsheet.07a475ea444d2223.webp)
> ส่วนหนึ่งของเอกสารสรุปอัลกอริทึมของ Microsoft ซึ่งอธิบายตัวเลือกการจำแนกประเภทแบบหลายคลาส

✅ ดาวน์โหลดเอกสารสรุปนี้ พิมพ์ออกมา แล้วนำไปติดไว้บนผนัง!

### การให้เหตุผล

มาลองใช้เหตุผลพิจารณาแนวทางต่าง ๆ โดยคำนึงถึงข้อจำกัดที่เรามีกัน:

- **โครงข่ายประสาทเทียมมีภาระมากเกินไป**. เมื่อพิจารณาจากชุดข้อมูลที่สะอาดแต่มีขนาดเล็ก และข้อเท็จจริงที่ว่าเราฝึกโมเดลในเครื่องผ่านโน้ตบุ๊ก โครงข่ายประสาทเทียมจึงมีภาระมากเกินไปสำหรับงานนี้
- **ตัวจำแนกประเภทสองคลาสต้องใช้กลยุทธ์แบบหลายคลาส**. เราสามารถใช้ one-vs-rest เพื่อฝึกตัวจำแนกประเภทแบบไบนารีสำหรับอาหารแต่ละประเภท โดยเทียบกับประเภทอื่นทั้งหมด
- **ต้นไม้ตัดสินใจหรือการถดถอยโลจิสติกอาจใช้ได้**. ต้นไม้ตัดสินใจอาจใช้ได้ หรืออาจใช้การถดถอยโลจิสติกสำหรับข้อมูลแบบหลายคลาส 
- **ต้นไม้ตัดสินใจแบบบูสต์หลายคลาสแก้ปัญหาอีกประเภทหนึ่ง**. ต้นไม้ตัดสินใจแบบบูสต์หลายคลาสเหมาะที่สุดกับงานแบบไม่อิงพารามิเตอร์ เช่น งานที่ออกแบบมาเพื่อสร้างการจัดอันดับ จึงไม่เหมาะกับเรา

### การใช้ Scikit-learn 

เราจะใช้ Scikit-learn วิเคราะห์ข้อมูลของเรา อย่างไรก็ตาม Scikit-learn มีวิธีใช้การถดถอยโลจิสติกได้หลายแบบ ลองดู [พารามิเตอร์ที่ต้องส่ง](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

เราต้องเลือกกลยุทธ์แบบหลายคลาสและ `solver` เมื่อให้ Scikit-learn ทำการถดถอยโลจิสติก ตัวแก้ปัญหาจะกำหนดว่าใช้อัลกอริทึมใดเพื่อปรับโมเดลให้เหมาะสม พารามิเตอร์ `multi_class` เลิกใช้แล้วใน Scikit-learn 1.5 และถูกนำออกในภายหลัง ดังนั้นเราจึงใช้ `OneVsRestClassifier` เพื่อเลือกกลยุทธ์ one-vs-rest อย่างชัดเจน

ตามเอกสารประกอบ ในกรณีหลายคลาส อัลกอริทึมการฝึกจะ:

- **ใช้รูปแบบ (OvR) แบบ one-vs-rest** เมื่อ `LogisticRegression` ถูกครอบด้วย [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). วิธีนี้จะฝึกตัวจำแนกประเภทแบบไบนารีหนึ่งตัวต่อหนึ่งคลาส และทำให้เราใช้ตัวแก้ปัญหา `liblinear` ได้ ซึ่งรองรับเฉพาะการจำแนกประเภทแบบไบนารีเท่านั้น
- **ใช้ฟังก์ชันสูญเสียเอนโทรปีไขว้แบบพหุนาม** เมื่อ `LogisticRegression` ถูกใช้โดยตรงร่วมกับตัวแก้ปัญหาที่รองรับการจำแนกประเภทแบบหลายคลาส เช่น `lbfgs`, `sag`, `saga`หรือ `newton-cg`.

> 🎓 ในที่นี้ 'รูปแบบ' อาจเป็น 'ovr' (แบบ one-vs-rest) หรือ 'multinomial' เนื่องจากการถดถอยโลจิสติกได้รับการออกแบบมาเพื่อรองรับการจำแนกประเภทแบบไบนารีเป็นหลัก รูปแบบเหล่านี้จึงช่วยให้จัดการงานจำแนกประเภทแบบหลายคลาสได้ดียิ่งขึ้น [แหล่งที่มา](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'ตัวแก้ปัญหา' หมายถึง “อัลกอริทึมที่ใช้ในปัญหาการหาค่าเหมาะที่สุด” [แหล่งที่มา](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn มีตารางนี้เพื่ออธิบายว่าตัวแก้ปัญหาจัดการกับความท้าทายต่าง ๆ ที่เกิดจากโครงสร้างข้อมูลแต่ละชนิดอย่างไร:

![ตัวแก้ปัญหา](../../../../translated_images/th/solvers.5fc648618529e627.webp)

## แบบฝึกหัด - แบ่งข้อมูล

เราสามารถเริ่มทดลองฝึกครั้งแรกด้วยการถดถอยโลจิสติก เนื่องจากคุณเพิ่งเรียนรู้เรื่องนี้ในบทเรียนก่อนหน้า
แบ่งข้อมูลของคุณเป็นชุดฝึกและชุดทดสอบโดยเรียกใช้ `train_test_split()`โดยรักษาสัดส่วนของแต่ละคลาสไว้ด้วย `stratify`จากนั้นใช้ SMOTE กับข้อมูลฝึกเท่านั้น:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

ห้ามสุ่มตัวอย่างชุดทดสอบใหม่: ชุดนี้ควรมีเฉพาะสูตรอาหารต้นฉบับที่มีการกระจายของคลาสตามธรรมชาติ การใช้ SMOTE ก่อนแบ่งข้อมูลจะทำให้ข้อมูลรั่วไหลระหว่างชุดฝึกกับชุดทดสอบ และอาจทำให้คะแนนการประเมินสูงเกินจริง

## แบบฝึกหัด - ใช้การถดถอยโลจิสติก

เนื่องจากคุณกำลังใช้กรณีแบบหลายคลาส คุณต้องเลือกว่าจะใช้ _รูปแบบ_ ใด และกำหนด _ตัวแก้ปัญหา_ แบบใด ครอบ LogisticRegression ด้วย OneVsRestClassifier แล้วใช้ตัวแก้ปัญหา **liblinear** เพื่อฝึกโมเดล

1. สร้างการถดถอยโลจิสติกแบบ one-vs-rest โดยกำหนดตัวแก้ปัญหาเป็น `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ ลองใช้ตัวแก้ปัญหาอื่น เช่น `lbfgs`ซึ่งมักถูกตั้งเป็นค่าเริ่มต้น

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. คุณสามารถดูโมเดลนี้ทำงานได้โดยทดสอบข้อมูลหนึ่งแถว (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    ผลลัพธ์ที่พิมพ์ออกมาคือ:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ ลองใช้หมายเลขแถวอื่นแล้วตรวจสอบผลลัพธ์

1. เจาะลึกยิ่งขึ้นได้โดยตรวจสอบความแม่นยำของการทำนายนี้:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    ผลลัพธ์ที่พิมพ์ออกมา — โมเดลคาดเดาว่าเป็นอาหารเกาหลีได้ดีที่สุด โดยมีความน่าจะเป็นสูง:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. ดูรายละเอียดเพิ่มเติมได้โดยพิมพ์รายงานการจำแนกประเภท เช่นเดียวกับที่คุณทำในบทเรียนเรื่องการถดถอย:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | ความแม่นยำ | อัตราการเรียกคืน | คะแนน F1 | จำนวนตัวอย่าง |
    | ------------ | --------- | ------ | -------- | ------- |
    | จีน      | 0.72      | 0.71   | 0.72     | 133     |
    | อินเดีย       | 0.92      | 0.95   | 0.94     | 179     |
    | ญี่ปุ่น     | 0.62      | 0.68   | 0.65     | 96      |
    | เกาหลี       | 0.85      | 0.77   | 0.81     | 240     |
    | ไทย         | 0.70      | 0.77   | 0.73     | 87      |
    | ความแม่นยำ     |           |        | 0.79     | 735     |
    | ค่าเฉลี่ยมาโคร    | 0.76      | 0.78   | 0.77     | 735     |
    | ค่าเฉลี่ยถ่วงน้ำหนัก | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 โจทย์ท้าทาย

ในบทเรียนนี้ คุณใช้ข้อมูลที่ทำความสะอาดแล้วสร้างโมเดลแมชชีนเลิร์นนิงที่สามารถทำนายประเภทอาหารประจำชาติจากชุดของวัตถุดิบ ลองใช้เวลาอ่านตัวเลือกมากมายที่ Scikit-learn มีให้สำหรับการจำแนกข้อมูล เจาะลึกแนวคิดเรื่อง 'solver' เพื่อทำความเข้าใจสิ่งที่เกิดขึ้นเบื้องหลัง

## [แบบทดสอบหลังเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## ทบทวนและศึกษาด้วยตนเอง

ศึกษาเพิ่มเติมเกี่ยวกับคณิตศาสตร์เบื้องหลังการถดถอยโลจิสติกใน [บทเรียนนี้](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## งานที่มอบหมาย 

[ศึกษา solver ต่าง ๆ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->