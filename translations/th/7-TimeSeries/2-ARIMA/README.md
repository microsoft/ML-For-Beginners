# การพยากรณ์อนุกรมเวลาด้วย ARIMA

ในบทเรียนก่อนหน้านี้ คุณได้เรียนรู้เล็กน้อยเกี่ยวกับการพยากรณ์อนุกรมเวลา และโหลดชุดข้อมูลที่แสดงความผันผวนของโหลดไฟฟ้าในช่วงเวลาหนึ่ง

[![บทนำสู่ ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 คลิกภาพด้านบนเพื่อดูวิดีโอ: บทนำโดยย่อเกี่ยวกับโมเดล ARIMA ตัวอย่างนี้ทำด้วย R แต่แนวคิดใช้ได้ทั่วไป

## [แบบทดสอบก่อนเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## บทนำ

ในบทเรียนนี้ คุณจะได้รู้จักวิธีเฉพาะในการสร้างโมเดลด้วย [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). โมเดล ARIMA เหมาะอย่างยิ่งสำหรับการปรับให้เข้ากับข้อมูลที่แสดง [ภาวะไม่คงที่](https://wikipedia.org/wiki/Stationary_process).

## แนวคิดทั่วไป

ในการใช้งาน ARIMA มีแนวคิดบางอย่างที่คุณจำเป็นต้องรู้จักดังนี้:

- 🎓 **ภาวะคงที่**. ในทางสถิติ ภาวะคงที่หมายถึงข้อมูลที่การแจกแจงไม่เปลี่ยนแปลงเมื่อเลื่อนตามเวลา ส่วนข้อมูลที่ไม่คงที่จะแสดงความผันผวนจากแนวโน้ม ซึ่งต้องแปลงข้อมูลก่อนนำไปวิเคราะห์ ตัวอย่างเช่น ฤดูกาลอาจทำให้ข้อมูลผันผวน และสามารถกำจัดได้ด้วยกระบวนการ “ผลต่างตามฤดูกาล”

- 🎓 **[การหาผลต่าง](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. ในทางสถิติเช่นกัน การหาผลต่างของข้อมูลหมายถึงกระบวนการแปลงข้อมูลที่ไม่คงที่ให้เป็นข้อมูลคงที่ โดยนำแนวโน้มที่ไม่คงที่ออก “การหาผลต่างจะกำจัดการเปลี่ยนแปลงระดับของอนุกรมเวลา รวมถึงแนวโน้มและฤดูกาล จึงช่วยทำให้ค่าเฉลี่ยของอนุกรมเวลาคงที่” [บทความโดย Shixiong และคณะ](https://arxiv.org/abs/1904.07632)

## ARIMA ในบริบทของอนุกรมเวลา

มาทำความเข้าใจองค์ประกอบต่าง ๆ ของ ARIMA ให้ชัดเจนยิ่งขึ้น เพื่อดูว่าโมเดลนี้ช่วยสร้างแบบจำลองอนุกรมเวลาและใช้พยากรณ์ได้อย่างไร

- **AR — AutoRegressive (อัตถดถอย)**. ตามชื่อ โมเดลอัตถดถอยจะมองย้อนกลับไปในเวลาเพื่อวิเคราะห์ค่าก่อนหน้าในข้อมูลและตั้งสมมติฐานเกี่ยวกับค่าเหล่านั้น ค่าในอดีตเหล่านี้เรียกว่า “lag” ตัวอย่างเช่น ข้อมูลยอดขายดินสอรายเดือน ยอดขายรวมของแต่ละเดือนจะถือเป็น “ตัวแปรที่เปลี่ยนแปลงตามเวลา” ในชุดข้อมูล โมเดลนี้สร้างขึ้นโดยให้ “ตัวแปรที่สนใจซึ่งเปลี่ยนแปลงตามเวลาเป็นตัวแปรตามในการถดถอยกับค่าของตัวเองที่หน่วงไว้ (กล่าวคือ ค่าก่อนหน้า) ” [วิกิพีเดีย](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — Integrated (ผลต่างสะสม)**. ต่างจากโมเดล “ARMA” ที่คล้ายกัน ตัว “I” ใน ARIMA หมายถึงองค์ประกอบ *[ผลต่างสะสม](https://wikipedia.org/wiki/Order_of_integration)* ข้อมูลจะถือว่า “ผ่านการหาผลต่างสะสม” เมื่อมีการใช้ขั้นตอนการหาผลต่างเพื่อกำจัดภาวะไม่คงที่

- **MA — Moving Average (ค่าเฉลี่ยเคลื่อนที่)**. องค์ประกอบ [ค่าเฉลี่ยเคลื่อนที่](https://wikipedia.org/wiki/Moving-average_model) ของโมเดลนี้หมายถึงตัวแปรผลลัพธ์ที่กำหนดจากการสังเกตค่า lag ปัจจุบันและค่าในอดีต

สรุปคือ ARIMA ใช้สร้างโมเดลที่ปรับให้เข้ากับรูปแบบเฉพาะของข้อมูลอนุกรมเวลาได้ใกล้เคียงที่สุด

## แบบฝึกหัด — สร้างโมเดล ARIMA

เปิดโฟลเดอร์ [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ในบทเรียนนี้ แล้วค้นหาไฟล์ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) นี้

1. เรียกใช้โน้ตบุ๊กเพื่อโหลดไลบรารี `statsmodels` ของ Python ซึ่งจำเป็นสำหรับโมเดล ARIMA

1. โหลดไลบรารีที่จำเป็น

1. ต่อไป โหลดไลบรารีเพิ่มเติมสำหรับการพล็อตข้อมูล:

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. โหลดข้อมูลจากไฟล์ `/data/energy.csv` ลงใน DataFrame ของ Pandas แล้วตรวจดูข้อมูล:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. พล็อตข้อมูลพลังงานทั้งหมดที่มี ตั้งแต่มกราคม 2012 ถึงธันวาคม 2014 ไม่น่ามีอะไรน่าประหลาดใจ เพราะเราเห็นข้อมูลนี้แล้วในบทเรียนก่อน:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ตอนนี้มาสร้างโมเดลกัน!

### สร้างชุดข้อมูลฝึกและทดสอบ

แบ่งค่าที่อ่านได้รายชั่วโมงตามเวลา โดยไม่สลับลำดับ เริ่มจากค่าที่เก่ากว่าเพื่อใช้ฝึก แล้วตรวจสอบการพยากรณ์กับค่าที่เกิดขึ้นภายหลัง ซึ่งยังไม่มีข้อมูลในขณะที่ทำการพยากรณ์แต่ละครั้ง

1. ใช้ข้อมูลตั้งแต่วันที่ 1 พฤศจิกายนถึง 29 ธันวาคม 2014 สำหรับฝึก เก็บ 48 ชั่วโมงสุดท้าย คือวันที่ 30 และ 31 ธันวาคม ไว้ทดสอบ:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. แสดงภาพความแตกต่าง:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![ข้อมูลฝึกและข้อมูลทดสอบ](../../../../translated_images/th/train-test.8928d14e5b91fc94.webp)

### เตรียมข้อมูลสำหรับการฝึก

ตอนนี้คุณต้องเตรียมข้อมูลสำหรับการฝึก โดยกรองและปรับสเกลข้อมูล กรองชุดข้อมูลให้เหลือเฉพาะช่วงเวลาและคอลัมน์ที่ต้องใช้ แล้วปรับสเกลเพื่อให้ข้อมูลอยู่ในช่วง 0 ถึง 1

1. กรองชุดข้อมูลต้นฉบับให้เหลือเฉพาะช่วงเวลาที่กล่าวถึงสำหรับแต่ละชุด และเลือกเฉพาะคอลัมน์ที่จำเป็นคือ 'load' พร้อมกับวันที่:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    คุณสามารถดูรูปร่างของข้อมูลได้:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. ปรับสเกลข้อมูลให้อยู่ในช่วง (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. แสดงภาพข้อมูลต้นฉบับเทียบกับข้อมูลที่ปรับสเกลแล้ว:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![ข้อมูลต้นฉบับ](../../../../translated_images/th/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/th/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. เมื่อปรับสเกลข้อมูลเรียบร้อยแล้ว ก็ปรับสเกลข้อมูลทดสอบได้:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### นำ ARIMA ไปใช้งาน

ถึงเวลานำ ARIMA ไปใช้งาน! ตอนนี้คุณจะใช้ไลบรารี `statsmodels` ที่ติดตั้งไว้ก่อนหน้านี้

ต่อไปให้ทำตามขั้นตอนต่าง ๆ

   1. กำหนดโมเดลโดยเรียกใช้ `SARIMAX()` และส่งพารามิเตอร์ของโมเดล ได้แก่ p, d และ q รวมถึง P, D และ Q
   2. เตรียมโมเดลด้วยข้อมูลฝึกโดยเรียกใช้ฟังก์ชัน fit() ฟังก์ชัน
   3. พยากรณ์โดยเรียกใช้ฟังก์ชัน `forecast()` และระบุจำนวนขั้นตอน (ที่ต้องการ `horizon`) พยากรณ์

> 🎓 พารามิเตอร์เหล่านี้มีไว้ทำอะไร? โมเดล ARIMA มีพารามิเตอร์ 3 ตัวที่ใช้ช่วยจำลององค์ประกอบหลักของอนุกรมเวลา ได้แก่ ฤดูกาล แนวโน้ม และสัญญาณรบกวน พารามิเตอร์เหล่านี้คือ:

`p`: พารามิเตอร์ที่เกี่ยวข้องกับองค์ประกอบอัตถดถอยของโมเดล ซึ่งรวม *ค่าในอดีต* เข้าไว้ด้วย
`d`: พารามิเตอร์ที่เกี่ยวข้องกับส่วนผลต่างสะสมของโมเดล ซึ่งมีผลต่อปริมาณการ *หาผลต่าง* (🎓 จำการหาผลต่างได้ไหม 👆?) ที่ใช้กับอนุกรมเวลา
`q`: พารามิเตอร์ที่เกี่ยวข้องกับส่วนค่าเฉลี่ยเคลื่อนที่ของโมเดล

> หมายเหตุ: หากข้อมูลมีองค์ประกอบตามฤดูกาล — ซึ่งข้อมูลชุดนี้มี — เราจะใช้โมเดล ARIMA ตามฤดูกาล (SARIMA)ในกรณีนั้น คุณต้องใช้พารามิเตอร์อีกชุดหนึ่ง: `P`, `D`, และ `Q` ซึ่งอธิบายความสัมพันธ์แบบเดียวกับ `p`, `d`, และ `q`แต่สอดคล้องกับองค์ประกอบตามฤดูกาลของโมเดล

1. เริ่มจากกำหนดค่าระยะพยากรณ์ที่ต้องการ ลองใช้ 3 ชั่วโมง:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    การเลือกค่าที่ดีที่สุดสำหรับพารามิเตอร์ของโมเดล ARIMA อาจทำได้ยาก เพราะต้องใช้ดุลยพินิจและใช้เวลามาก คุณอาจลองใช้ฟังก์ชัน `auto_arima()` จากไลบรารี [`pyramid` เพื่อช่วย](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. ตอนนี้ลองเลือกค่าด้วยตนเองเพื่อหาโมเดลที่ดี

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    ตารางผลลัพธ์จะแสดงขึ้น

คุณสร้างโมเดลแรกเสร็จแล้ว! ตอนนี้เราต้องหาวิธีประเมินโมเดล

### ประเมินโมเดลของคุณ

สรุปด้านบนอธิบายการปรับโมเดลให้เข้ากับข้อมูลฝึก หากต้องการดูว่าโมเดลพยากรณ์ชั่วโมงถัดไปได้ดีเพียงใด ให้ใช้การประเมินแบบ **เดินหน้าทีละขั้น**. ลูปด้านล่างจะปรับโมเดลโดยใช้ค่ารายชั่วโมงล่าสุด 720 ค่า แล้วพยากรณ์สามชั่วโมงถัดไปก่อนที่จะเห็นโหลดของชั่วโมงเหล่านั้น

หลังการพยากรณ์แต่ละครั้ง ให้เพิ่มเฉพาะโหลดที่เพิ่งสังเกตพบค่าแรก และนำค่าที่เก่าที่สุดออก การพยากรณ์ครั้งถัดไปจะเริ่มหลังจากนั้นหนึ่งชั่วโมง ไม่ใช่สามชั่วโมง วิธีนี้ทำให้ขนาดหน้าต่างฝึกคงเดิม แม้การปรับโมเดลใหม่ในแต่ละขั้นจะใช้เวลาก็ตาม

1. ขั้นแรก สร้างจุดข้อมูลทดสอบสำหรับแต่ละขั้นของ HORIZON

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | โหลด | โหลด+1 | โหลด+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. พยากรณ์ข้อมูลทดสอบด้วยแนวทางหน้าต่างเลื่อน โดยวนซ้ำตามจำนวนข้อมูลทดสอบ:

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    คุณสามารถดูการฝึกโมเดลได้:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. เปรียบเทียบค่าพยากรณ์กับโหลดจริง:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    ผลลัพธ์
    |     |            | เวลา | ชั่วโมง   | ค่าพยากรณ์ | ค่าจริง   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### ตรวจสอบความแม่นยำของโมเดล

ตรวจสอบความแม่นยำของโมเดลโดยทดสอบค่าความคลาดเคลื่อนร้อยละสัมบูรณ์เฉลี่ย (MAPE) จากค่าพยากรณ์ทั้งหมด

> **🧮 แสดงวิธีคำนวณ**
>
> ![MAPE](../../../../translated_images/th/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) ใช้แสดงความแม่นยำของการพยากรณ์เป็นอัตราส่วนตามสูตรด้านบน ผลต่างระหว่างค่าจริง<sub>t</sub> กับค่าพยากรณ์<sub>t</sub> จะหารด้วยค่าจริง<sub>t</sub>. “ค่าสัมบูรณ์ในการคำนวณนี้จะถูกรวมสำหรับทุกจุดเวลาที่พยากรณ์ แล้วหารด้วยจำนวนจุดที่ปรับโมเดล n” [วิกิพีเดีย](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. เขียนสมการเป็นโค้ด:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. คำนวณ MAPE สำหรับหนึ่งขั้น:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE ของการพยากรณ์หนึ่งขั้น: 0.5570581332313952 %

1. พิมพ์ค่า MAPE ของการพยากรณ์หลายขั้น:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    ค่า MAPE ยิ่งต่ำยิ่งดี สำหรับค่าฐาน ลองใช้โหลดล่าสุดที่สังเกตได้เป็นค่าพยากรณ์สำหรับทั้งสามชั่วโมงของแต่ละครั้ง แล้วเปรียบเทียบค่าความคลาดเคลื่อนกับโมเดล โดยใช้ชั่วโมงทดสอบเดียวกันและพิจารณาทีละระยะพยากรณ์

1. แต่เช่นเคย การดูการวัดความแม่นยำแบบนี้ด้วยภาพจะเข้าใจง่ายกว่า มาพล็อตกัน:

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![โมเดลอนุกรมเวลา](../../../../translated_images/th/accuracy.2c47fe1bf15f44b3.webp)

การพยากรณ์ติดตามค่าโหลดได้ใกล้เคียงในช่วงใด และพลาดจุดสูงสุดช่วงใด?

---

## 🚀 โจทย์ท้าทาย

ค้นคว้าวิธีทดสอบความแม่นยำของโมเดลอนุกรมเวลาให้ลึกซึ้งยิ่งขึ้น ในบทเรียนนี้เราได้กล่าวถึง MAPE แล้ว แต่ยังมีวิธีอื่นที่ใช้ได้อีกหรือไม่? ค้นคว้าและเขียนคำอธิบายประกอบไว้ ดูเอกสารที่เป็นประโยชน์ได้ [ที่นี่](https://otexts.com/fpp2/accuracy.html)

## [แบบทดสอบหลังเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## ทบทวนและศึกษาด้วยตนเอง

บทเรียนนี้กล่าวถึงเพียงพื้นฐานของการพยากรณ์อนุกรมเวลาด้วย ARIMA เท่านั้น ใช้เวลาสักหน่อยเพื่อเพิ่มพูนความรู้โดยศึกษา [ที่เก็บนี้](https://microsoft.github.io/forecasting/) และประเภทโมเดลต่าง ๆ เพื่อเรียนรู้วิธีอื่น ๆ ในการสร้างโมเดลอนุกรมเวลา

## งานที่มอบหมาย

[โมเดล ARIMA ใหม่](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->