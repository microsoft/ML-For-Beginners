# การพยากรณ์อนุกรมเวลาด้วย Support Vector Regressor

ในบทเรียนก่อนหน้า คุณได้เรียนรู้วิธีใช้โมเดล ARIMA เพื่อพยากรณ์อนุกรมเวลา ตอนนี้คุณจะได้เรียนรู้โมเดล Support Vector Regressor ซึ่งเป็นโมเดลถดถอยที่ใช้พยากรณ์ข้อมูลต่อเนื่อง

## [แบบทดสอบก่อนเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## บทนำ

ในบทเรียนนี้ คุณจะได้เรียนรู้วิธีเฉพาะสำหรับสร้างโมเดลด้วย [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) สำหรับงานถดถอย หรือ **SVR: เครื่องถดถอยเวกเตอร์สนับสนุน**. 

### SVR ในบริบทของอนุกรมเวลา [^1]

ก่อนทำความเข้าใจความสำคัญของ SVR ในการพยากรณ์อนุกรมเวลา ต่อไปนี้คือแนวคิดสำคัญบางประการที่คุณควรรู้:

- **การถดถอย:** เทคนิคการเรียนรู้แบบมีผู้สอนเพื่อพยากรณ์ค่าต่อเนื่องจากชุดอินพุตที่กำหนด แนวคิดคือการลากเส้นโค้ง (หรือเส้นตรง) ในปริภูมิคุณลักษณะให้ผ่านจุดข้อมูลให้ได้มากที่สุด [คลิกที่นี่](https://en.wikipedia.org/wiki/Regression_analysis) เพื่อดูข้อมูลเพิ่มเติม
- **Support Vector Machine (SVM):** โมเดลการเรียนรู้ของเครื่องแบบมีผู้สอนชนิดหนึ่ง ซึ่งใช้สำหรับการจำแนกประเภท การถดถอย และการตรวจจับค่าผิดปกติ โมเดลนี้เป็นไฮเปอร์เพลนในปริภูมิคุณลักษณะ โดยในกรณีการจำแนกประเภทจะทำหน้าที่เป็นเส้นแบ่ง และในกรณีการถดถอยจะทำหน้าที่เป็นเส้นที่เหมาะสมที่สุด โดยทั่วไป SVM จะใช้ฟังก์ชันเคอร์เนลเพื่อแปลงชุดข้อมูลไปยังปริภูมิที่มีจำนวนมิติมากขึ้น ทำให้สามารถแบ่งแยกข้อมูลได้ง่ายขึ้น [คลิกที่นี่](https://en.wikipedia.org/wiki/Support-vector_machine) เพื่อดูข้อมูลเพิ่มเติมเกี่ยวกับ SVM
- **Support Vector Regressor (SVR):** SVM ชนิดหนึ่งที่ใช้หาเส้นที่เหมาะสมที่สุด (ซึ่งในกรณีของ SVM จะเป็นไฮเปอร์เพลน) ที่ผ่านจุดข้อมูลให้ได้มากที่สุด

### ทำไมต้องใช้ SVR? [^1]

ในบทเรียนก่อนหน้า คุณได้เรียนรู้เกี่ยวกับ ARIMA ซึ่งเป็นวิธีเชิงเส้นทางสถิติที่มีประสิทธิภาพสูงในการพยากรณ์ข้อมูลอนุกรมเวลา อย่างไรก็ตาม ในหลายกรณี ข้อมูลอนุกรมเวลามีลักษณะ *ไม่เป็นเชิงเส้น*, ซึ่งไม่สามารถจำลองด้วยโมเดลเชิงเส้นได้ ในกรณีเช่นนี้ ความสามารถของ SVM ในการคำนึงถึงความไม่เป็นเชิงเส้นของข้อมูลสำหรับงานถดถอย ทำให้ SVR ใช้พยากรณ์อนุกรมเวลาได้อย่างมีประสิทธิภาพ

## แบบฝึกหัด - สร้างโมเดล SVR

ขั้นตอนแรก ๆ ในการเตรียมข้อมูลเหมือนกับบทเรียนก่อนหน้าเกี่ยวกับ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

เปิด [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) โฟลเดอร์ในบทเรียนนี้ แล้วค้นหาไฟล์ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ไฟล์[^2]

1. เรียกใช้โน้ตบุ๊กและนำเข้าไลบรารีที่จำเป็น:  [^2]

   ```python
   import sys
   sys.path.append('../../')
   ```

   ```python
   import os
   import warnings
   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   import datetime as dt
   import math
   
   from sklearn.svm import SVR
   from sklearn.preprocessing import MinMaxScaler
   from common.utils import load_data, mape
   ```

2. โหลดข้อมูลจาก `/data/energy.csv` ไฟล์ลงใน Pandas dataframe แล้วลองตรวจดูข้อมูล:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. พล็อตข้อมูลพลังงานทั้งหมดที่มี ตั้งแต่เดือนมกราคม 2012 ถึงเดือนธันวาคม 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![ข้อมูลทั้งหมด](../../../../translated_images/th/full-data.a82ec9957e580e97.webp)

   ตอนนี้มาสร้างโมเดล SVR กัน

### สร้างชุดข้อมูลฝึกและชุดข้อมูลทดสอบ

แบ่งค่าที่อ่านได้รายชั่วโมงตามเวลา ก่อนสร้างหน้าต่างอินพุต โดยฝึกกับค่าที่เกิดขึ้นก่อนหน้าและทดสอบกับค่าที่เกิดขึ้นภายหลัง การสลับลำดับค่าที่อ่านได้ก่อนแบ่งชุดข้อมูลอาจทำให้โมเดลเรียนรู้จากวันที่ยังมาไม่ถึงในเวลาที่ต้องทำการพยากรณ์ [^2]

1. ใช้ข้อมูลตั้งแต่วันที่ 1 พฤศจิกายนถึง 29 ธันวาคม 2014 สำหรับฝึกโมเดล และเก็บ 48 ชั่วโมงสุดท้าย คือวันที่ 30 และ 31 ธันวาคม ไว้สำหรับทดสอบ: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. แสดงความแตกต่างเป็นภาพ: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![ข้อมูลฝึกและข้อมูลทดสอบ](../../../../translated_images/th/train-test.ead0cecbfc341921.webp)



### เตรียมข้อมูลสำหรับการฝึก

ตอนนี้คุณต้องเตรียมข้อมูลสำหรับการฝึก โดยกรองและปรับสเกลข้อมูล กรองชุดข้อมูลให้เหลือเฉพาะช่วงเวลาและคอลัมน์ที่ต้องการ แล้วปรับสเกลเพื่อให้ข้อมูลอยู่ในช่วง 0 ถึง 1

1. กรองชุดข้อมูลต้นฉบับให้เหลือเฉพาะช่วงเวลาที่กล่าวถึงข้างต้นสำหรับแต่ละชุด และเลือกเฉพาะคอลัมน์ที่จำเป็น คือ 'load' พร้อมกับวันที่: [^2]

   ```python
   train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
   test = energy.copy()[energy.index >= test_start_dt][['load']]
   
   print('Training data shape: ', train.shape)
   print('Test data shape: ', test.shape)
   ```

   ```output
   Training data shape:  (1416, 1)
   Test data shape:  (48, 1)
   ```
   
2. ปรับสเกลข้อมูลฝึกให้อยู่ในช่วง (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. ตอนนี้ปรับสเกลข้อมูลทดสอบ: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### สร้างข้อมูลที่มีลำดับเวลา [^1]

สำหรับ SVR คุณจะแปลงข้อมูลอินพุตให้อยู่ในรูปแบบ `[batch, timesteps]`ดังนั้น ให้ปรับรูปร่างของข้อมูลที่มีอยู่ `train_data` และ `test_data` เพื่อให้มีมิติใหม่ที่ใช้แทนลำดับเวลา 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

สำหรับตัวอย่างนี้ เราใช้ `timesteps = 5`ดังนั้น อินพุตของโมเดลคือข้อมูลจาก 4 ลำดับเวลาแรก และเอาต์พุตคือข้อมูลจากลำดับเวลาที่ 5

```python
timesteps=5
```

แปลงข้อมูลฝึกเป็นเทนเซอร์ 2 มิติ โดยใช้ list comprehension แบบซ้อนกัน:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

แปลงข้อมูลทดสอบเป็นเทนเซอร์ 2 มิติ:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 เลือกอินพุตและเอาต์พุตจากข้อมูลฝึกและข้อมูลทดสอบ:

```python
x_train, y_train = train_data_timesteps[:,:timesteps-1],train_data_timesteps[:,[timesteps-1]]
x_test, y_test = test_data_timesteps[:,:timesteps-1],test_data_timesteps[:,[timesteps-1]]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

```output
(1412, 4) (1412, 1)
(44, 4) (44, 1)
```

### นำ SVR ไปใช้งาน [^1]

ตอนนี้ถึงเวลานำ SVR ไปใช้งานแล้ว หากต้องการอ่านเพิ่มเติมเกี่ยวกับการนำไปใช้นี้ โปรดดู [เอกสารประกอบนี้](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)สำหรับการนำไปใช้งานของเรา เราทำตามขั้นตอนต่อไปนี้:

  1. กำหนดโมเดลโดยเรียกใช้ `SVR()` และส่งไฮเปอร์พารามิเตอร์ของโมเดล ได้แก่ kernel, gamma, c และ epsilon
  2. เตรียมโมเดลสำหรับข้อมูลฝึกโดยเรียกใช้ `fit()` ฟังก์ชัน
  3. ทำการพยากรณ์โดยเรียกใช้ `predict()` ฟังก์ชัน

ตอนนี้เราจะสร้างโมเดล SVR โดยใช้ [เคอร์เนล RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)และกำหนดไฮเปอร์พารามิเตอร์ gamma, C และ epsilon เป็น 0.5, 10 และ 0.05 ตามลำดับ

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### ฝึกโมเดลด้วยข้อมูลฝึก [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### ทำการพยากรณ์ด้วยโมเดล [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` มีค่าที่โมเดลฟิตแล้ว ได้แก่ ค่าพยากรณ์สำหรับหน้าต่างชุดเดียวกับที่โมเดลใช้เรียนรู้ `y_test_pred` มีค่าพยากรณ์ล่วงหน้าหนึ่งชั่วโมงแยกกัน 44 ค่า แต่ละค่าจะใช้ค่า **ที่สังเกตได้** จาก load สี่ค่าก่อนหน้า ดังนั้นนี่จึงไม่ใช่การพยากรณ์ครั้งเดียวล่วงหน้า 44 ชั่วโมง

### ประเมินโมเดลของคุณ [^1]

ในการประเมิน ขั้นแรกเราจะปรับสเกลข้อมูลกลับไปเป็นสเกลดั้งเดิม จากนั้นตรวจสอบประสิทธิภาพด้วยการพล็อตอนุกรมเวลาจริงและอนุกรมเวลาที่พยากรณ์ไว้ แล้วแสดงผล MAPE

ปรับสเกลเอาต์พุตที่พยากรณ์และเอาต์พุตจริง:

```python
# Scaling the predictions
y_train_pred = scaler.inverse_transform(y_train_pred)
y_test_pred = scaler.inverse_transform(y_test_pred)

print(len(y_train_pred), len(y_test_pred))
```

```python
# Scaling the original values
y_train = scaler.inverse_transform(y_train)
y_test = scaler.inverse_transform(y_test)

print(len(y_train), len(y_test))
```

#### ตรวจสอบประสิทธิภาพของโมเดลกับข้อมูลฝึกและข้อมูลทดสอบ [^1]

เราดึงค่าเวลาออกจากชุดข้อมูลเพื่อใช้แสดงบนแกน x ของกราฟ โปรดทราบว่าเราใช้ค่าแรก ```timesteps-1``` เป็นอินพุตสำหรับเอาต์พุตแรก ดังนั้นค่าเวลาของเอาต์พุตจึงจะเริ่มหลังจากนั้น

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

พล็อตค่าพยากรณ์สำหรับข้อมูลฝึก:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![ค่าพยากรณ์ข้อมูลฝึก](../../../../translated_images/th/train-data-predict.3c4ef4e78553104f.webp)

แสดงค่า MAPE สำหรับข้อมูลฝึก

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

พล็อตค่าพยากรณ์สำหรับข้อมูลทดสอบ

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![ค่าพยากรณ์ข้อมูลทดสอบ](../../../../translated_images/th/test-data-predict.8afc47ee7e52874f.webp)

แสดงค่า MAPE สำหรับข้อมูลทดสอบ

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

การพยากรณ์ค่า load ล่าสุดเพียงอย่างเดียวจะให้ผลดีพอ ๆ กันหรือไม่? สำหรับแต่ละหน้าต่างทดสอบ ให้ใช้ค่า load ที่สี่เพื่อพยากรณ์ค่าที่ห้า เปรียบเทียบค่า MAPE ของวิธีพื้นฐานนี้กับ MAPE ของ SVR ใน 44 ชั่วโมงทดสอบเดียวกัน โดยใช้หน่วย load ดั้งเดิม

### ตรวจสอบประสิทธิภาพของโมเดลกับชุดข้อมูลทั้งหมด [^1]

```python
# Extracting load values as numpy array
data = energy.copy().values

# Scaling
data = scaler.transform(data)

# Transforming to 2D tensor as per model input requirement
data_timesteps=np.array([[j for j in data[i:i+timesteps]] for i in range(0,len(data)-timesteps+1)])[:,:,0]
print("Tensor shape: ", data_timesteps.shape)

# Selecting inputs and outputs from data
X, Y = data_timesteps[:,:timesteps-1],data_timesteps[:,[timesteps-1]]
print("X shape: ", X.shape,"\nY shape: ", Y.shape)
```

```output
Tensor shape:  (26300, 5)
X shape:  (26300, 4) 
Y shape:  (26300, 1)
```

```python
# Make model predictions
Y_pred = model.predict(X).reshape(-1,1)

# Inverse scale and reshape
Y_pred = scaler.inverse_transform(Y_pred)
Y = scaler.inverse_transform(Y)
```

```python
plt.figure(figsize=(30,8))
plt.plot(Y, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(Y_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![ค่าพยากรณ์ข้อมูลทั้งหมด](../../../../translated_images/th/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



กราฟอนุกรมเวลาทั้งหมดช่วยให้คุณสังเกตช่วงที่โมเดลพลาดการเปลี่ยนแปลงของ load ได้ ค่า MAPE นี้รวมข้อมูลฝึกด้วย ดังนั้นให้ใช้คะแนนของชุดทดสอบแยกต่างหากเพื่อตัดสินว่าโมเดลพยากรณ์ชั่วโมงหลัง ๆ ได้ดีเพียงใด

---

## 🚀ความท้าทาย

- หากต้องการลองใช้การตั้งค่าที่แตกต่างกัน ให้กันข้อมูลส่วนท้ายของช่วงฝึกไว้สำหรับตรวจสอบความถูกต้อง ฝึกกับข้อมูลส่วนต้น แล้วใช้ชั่วโมงสำหรับตรวจสอบเพื่อเลือก gamma, C และ epsilon เก็บช่วงทดสอบไว้ตรวจสอบขั้นสุดท้ายหลังจากเลือกการตั้งค่าแล้ว [เรียนรู้เพิ่มเติมเกี่ยวกับไฮเปอร์พารามิเตอร์เหล่านี้](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- ลองใช้ฟังก์ชันเคอร์เนลแบบต่าง ๆ กับโมเดล แล้ววิเคราะห์ประสิทธิภาพกับชุดข้อมูล เอกสารที่มีประโยชน์หาได้ [ที่นี่](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- ลองใช้ค่าที่แตกต่างกันสำหรับ `timesteps` เพื่อกำหนดจำนวนช่วงเวลาก่อนหน้าที่โมเดลจะใช้ในการพยากรณ์

## [แบบทดสอบหลังเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## ทบทวนและศึกษาด้วยตนเอง

บทเรียนนี้เป็นการแนะนำการประยุกต์ใช้ SVR สำหรับการพยากรณ์อนุกรมเวลา หากต้องการอ่านเพิ่มเติมเกี่ยวกับ SVR โปรดดู [บทความนี้](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)ส่วน [เอกสารประกอบเกี่ยวกับ scikit-learn](https://scikit-learn.org/stable/modules/svm.html) ให้คำอธิบายเกี่ยวกับ SVM โดยทั่วไปอย่างครอบคลุมยิ่งขึ้น [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) และรายละเอียดการนำไปใช้อื่น ๆ เช่น [ฟังก์ชันเคอร์เนล](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) แบบต่าง ๆ ที่สามารถใช้ได้ รวมถึงพารามิเตอร์ของฟังก์ชันเหล่านั้น

## งานที่มอบหมาย

[โมเดล SVR ใหม่](assignment.md)



## เครดิต


[^1]: ข้อความ โค้ด และผลลัพธ์ในส่วนนี้ได้รับการสนับสนุนโดย [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: ข้อความ โค้ด และผลลัพธ์ในส่วนนี้นำมาจาก [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->