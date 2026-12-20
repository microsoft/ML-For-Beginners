# ការព្យាករណ៍ស៊េរីពេលវេលាដោយប្រើ ARIMA

ក្នុងមេរៀនមុន អ្នកបានរៀនបន្តិចអំពីការព្យាករណ៍ស៊េរីពេលវេលា ហើយបានផ្ទុកសំណុំទិន្នន័យដែលបង្ហាញពីការប្រែប្រួលនៃបន្ទុកអគ្គិសនីក្នុងរយៈពេលមួយ។

[![ការណែនាំអំពី ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 ចុចរូបភាពខាងលើដើម្បីមើលវីដេអូ៖ ការណែនាំសង្ខេបអំពីម៉ូដែល ARIMA។ ឧទាហរណ៍នេះធ្វើឡើងក្នុង R ប៉ុន្តែគោលគំនិតអាចប្រើបានជាសកល។

## [សំណួរមុនមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## សេចក្តីណែនាំ

ក្នុងមេរៀននេះ អ្នកនឹងស្វែងយល់ពីវិធីជាក់លាក់មួយក្នុងការបង្កើតម៉ូដែលដោយប្រើ [ARIMA៖ *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ម៉ូដែល ARIMA សមស្របជាពិសេសសម្រាប់ផ្គូផ្គងទិន្នន័យដែលបង្ហាញពី [ភាពមិនស្ថិតស្ថេរ](https://wikipedia.org/wiki/Stationary_process).

## គោលគំនិតទូទៅ

ដើម្បីអាចធ្វើការជាមួយ ARIMA បាន អ្នកត្រូវស្គាល់គោលគំនិតមួយចំនួន៖

- 🎓 **ភាពស្ថិតស្ថេរ**. ក្នុងន័យស្ថិតិ ភាពស្ថិតស្ថេរសំដៅលើទិន្នន័យដែលការចែកចាយរបស់វាមិនផ្លាស់ប្តូរនៅពេលផ្លាស់ទីតាមពេលវេលា។ ដូច្នេះ ទិន្នន័យដែលមិនស្ថិតស្ថេរបង្ហាញពីការប្រែប្រួលដោយសារនិន្នាការ ដែលត្រូវបម្លែងមុនពេលវិភាគ។ ឧទាហរណ៍ ភាពតាមរដូវអាចបង្កឱ្យមានការប្រែប្រួលក្នុងទិន្នន័យ ហើយអាចលុបបំបាត់បានដោយដំណើរការ «ការធ្វើផលខុសតាមរដូវ»។

- 🎓 **[ការធ្វើផលខុស](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. ក្នុងន័យស្ថិតិ ការធ្វើផលខុសលើទិន្នន័យសំដៅលើដំណើរការបម្លែងទិន្នន័យដែលមិនស្ថិតស្ថេរ ឱ្យទៅជាទិន្នន័យស្ថិតស្ថេរ ដោយដកនិន្នាការដែលមិនថេរចេញ។ «ការធ្វើផលខុសដកការប្រែប្រួលកម្រិតនៃស៊េរីពេលវេលាចេញ ដោយលុបនិន្នាការ និងភាពតាមរដូវ ហើយជាលទ្ធផលធ្វើឱ្យមធ្យមភាគនៃស៊េរីពេលវេលាមានស្ថិរភាព»។ [អត្ថបទដោយ Shixiong និងសហការី](https://arxiv.org/abs/1904.07632)

## ARIMA ក្នុងបរិបទស៊េរីពេលវេលា

ចូរពិនិត្យផ្នែកនីមួយៗនៃ ARIMA ដើម្បីយល់កាន់តែច្បាស់ថាវាជួយយើងធ្វើម៉ូដែលស៊េរីពេលវេលា និងជួយព្យាករណ៍យ៉ាងដូចម្តេច។

- **AR — សម្រាប់ AutoRegressive**. ដូចដែលឈ្មោះបង្ហាញ ម៉ូដែល AutoRegressive មើលត្រឡប់ទៅអតីតកាល ដើម្បីវិភាគតម្លៃពីមុនក្នុងទិន្នន័យរបស់អ្នក និងធ្វើការសន្មតអំពីតម្លៃទាំងនោះ។ តម្លៃពីមុនទាំងនេះហៅថា «តម្លៃយឺត»។ ឧទាហរណ៍ ទិន្នន័យបង្ហាញការលក់ខ្មៅដៃប្រចាំខែ។ ចំនួនលក់សរុបក្នុងខែនីមួយៗត្រូវបានចាត់ទុកជា «អថេរវិវត្ត» ក្នុងសំណុំទិន្នន័យ។ ម៉ូដែលនេះត្រូវបានបង្កើតឡើងដោយ «ធ្វើតំរែតំរង់អថេរវិវត្តដែលចាប់អារម្មណ៍លើតម្លៃយឺតរបស់វាផ្ទាល់ (ឧទាហរណ៍ តម្លៃមុនៗ) »។ [វិគីភីឌា](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — សម្រាប់ Integrated**. ខុសពីម៉ូដែល «ARMA» ដែលស្រដៀងគ្នា អក្សរ «I» ក្នុង ARIMA សំដៅលើផ្នែក *[រួមបញ្ចូល](https://wikipedia.org/wiki/Order_of_integration)* របស់វា។ ទិន្នន័យត្រូវបាន «រួមបញ្ចូល» នៅពេលអនុវត្តជំហានធ្វើផលខុស ដើម្បីលុបភាពមិនស្ថិតស្ថេរ។

- **MA — សម្រាប់ Moving Average**. ផ្នែក [មធ្យមរំកិល](https://wikipedia.org/wiki/Moving-average_model) នៃម៉ូដែលនេះសំដៅលើអថេរលទ្ធផល ដែលត្រូវបានកំណត់ដោយការសង្កេតតម្លៃបច្ចុប្បន្ន និងតម្លៃយឺតពីអតីតកាល។

សរុបមក៖ ARIMA ត្រូវបានប្រើដើម្បីធ្វើឱ្យម៉ូដែលផ្គូផ្គងទម្រង់ពិសេសនៃទិន្នន័យស៊េរីពេលវេលាឱ្យបានជិតបំផុតតាមដែលអាចធ្វើទៅបាន។

## លំហាត់ — បង្កើតម៉ូដែល ARIMA

បើក [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) ថតឯកសារក្នុងមេរៀននេះ ហើយស្វែងរកឯកសារ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) ។

1. ដំណើរការ notebook ដើម្បីផ្ទុក `statsmodels` បណ្ណាល័យ Python; អ្នកនឹងត្រូវការវាសម្រាប់ម៉ូដែល ARIMA។

1. ផ្ទុកបណ្ណាល័យចាំបាច់

1. ឥឡូវនេះ ផ្ទុកបណ្ណាល័យបន្ថែមមួយចំនួនទៀតដែលមានប្រយោជន៍សម្រាប់គូសក្រាហ្វទិន្នន័យ៖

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

1. ផ្ទុកទិន្នន័យពីឯកសារ `/data/energy.csv` ទៅក្នុង dataframe របស់ Pandas ហើយពិនិត្យមើលវា៖

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. គូសក្រាហ្វទិន្នន័យថាមពលដែលមានទាំងអស់ ចាប់ពីខែមករា ឆ្នាំ 2012 ដល់ខែធ្នូ ឆ្នាំ 2014។ វាមិនគួរឱ្យភ្ញាក់ផ្អើលទេ ព្រោះយើងបានឃើញទិន្នន័យនេះក្នុងមេរៀនមុន៖

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ឥឡូវនេះ ចូរបង្កើតម៉ូដែល!

### បង្កើតសំណុំទិន្នន័យបង្វឹក និងសាកល្បង

បែងចែកការអានតាមម៉ោងដោយផ្អែកលើពេលវេលា ដោយមិនច្របល់លំដាប់។ ចាប់ផ្តើមពីការអានមុនៗសម្រាប់ការបង្វឹក បន្ទាប់មកពិនិត្យការព្យាករណ៍ធៀបនឹងការអានពេលក្រោយ ដែលមិនទាន់មាននៅពេលធ្វើការព្យាករណ៍នីមួយៗ។

1. ប្រើទិន្នន័យចាប់ពីថ្ងៃទី 1 ខែវិច្ឆិកា ដល់ថ្ងៃទី 29 ខែធ្នូ ឆ្នាំ 2014 សម្រាប់ការបង្វឹក។ ទុករយៈពេល 48 ម៉ោងចុងក្រោយ គឺថ្ងៃទី 30 និង 31 ខែធ្នូ សម្រាប់ការសាកល្បង៖

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. បង្ហាញភាពខុសគ្នាជាក្រាហ្វ៖

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![ទិន្នន័យបង្វឹក និងសាកល្បង](../../../../translated_images/km/train-test.8928d14e5b91fc94.webp)

### រៀបចំទិន្នន័យសម្រាប់ការបង្វឹក

ឥឡូវនេះ អ្នកត្រូវរៀបចំទិន្នន័យសម្រាប់ការបង្វឹក ដោយត្រង និងធ្វើមាត្រដ្ឋានទិន្នន័យរបស់អ្នក។ ត្រងសំណុំទិន្នន័យឱ្យមានតែរយៈពេល និងជួរឈរដែលអ្នកត្រូវការ ហើយធ្វើមាត្រដ្ឋានដើម្បីធានាថាតម្លៃទិន្នន័យស្ថិតក្នុងចន្លោះ 0 ដល់ 1។

1. ត្រងសំណុំទិន្នន័យដើមឱ្យមានតែរយៈពេលដែលបានរៀបរាប់ខាងលើសម្រាប់សំណុំនីមួយៗ និងមានតែជួរឈរដែលត្រូវការ គឺ «load» រួមជាមួយកាលបរិច្ឆេទ៖

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    អ្នកអាចឃើញទំហំរបស់ទិន្នន័យ៖

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. ធ្វើមាត្រដ្ឋានទិន្នន័យឱ្យស្ថិតក្នុងចន្លោះ (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. បង្ហាញទិន្នន័យដើមធៀបនឹងទិន្នន័យដែលបានធ្វើមាត្រដ្ឋានជាក្រាហ្វ៖

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![ដើម](../../../../translated_images/km/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/km/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. ឥឡូវនេះ អ្នកបានកែសម្រួលទិន្នន័យដែលបានធ្វើមាត្រដ្ឋានរួចហើយ អ្នកអាចធ្វើមាត្រដ្ឋានទិន្នន័យសាកល្បងបាន៖

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### អនុវត្ត ARIMA

ដល់ពេលអនុវត្ត ARIMA ហើយ! ឥឡូវនេះ អ្នកនឹងប្រើ `statsmodels` បណ្ណាល័យដែលអ្នកបានដំឡើងពីមុន។

ឥឡូវនេះ អ្នកត្រូវអនុវត្តតាមជំហានមួយចំនួន

   1. កំណត់ម៉ូដែលដោយហៅ `SARIMAX()` ហើយបញ្ជូនប៉ារ៉ាម៉ែត្ររបស់ម៉ូដែល៖ ប៉ារ៉ាម៉ែត្រ p, d និង q ព្រមទាំងប៉ារ៉ាម៉ែត្រ P, D និង Q។
   2. រៀបចំម៉ូដែលដោយប្រើទិន្នន័យបង្វឹក ដោយហៅមុខងារ fit() ។
   3. ធ្វើការព្យាករណ៍ដោយហៅមុខងារ `forecast()` ហើយកំណត់ចំនួនជំហាន (ដែល `horizon`) ត្រូវព្យាករណ៍។

> 🎓 តើប៉ារ៉ាម៉ែត្រទាំងអស់នេះមានន័យដូចម្តេច? ក្នុងម៉ូដែល ARIMA មានប៉ារ៉ាម៉ែត្រ 3 ដែលប្រើដើម្បីជួយធ្វើម៉ូដែលផ្នែកសំខាន់ៗនៃស៊េរីពេលវេលា៖ ភាពតាមរដូវ និន្នាការ និងសំឡេងរំខាន។ ប៉ារ៉ាម៉ែត្រទាំងនេះមាន៖

`p`៖ ប៉ារ៉ាម៉ែត្រដែលទាក់ទងនឹងផ្នែក AutoRegressive របស់ម៉ូដែល ដែលបញ្ចូល *អតីតកាល* ។
`d`៖ ប៉ារ៉ាម៉ែត្រដែលទាក់ទងនឹងផ្នែក Integrated របស់ម៉ូដែល ដែលប៉ះពាល់ដល់បរិមាណនៃការ *ធ្វើផលខុស* (🎓 ចងចាំការធ្វើផលខុសដែលបានរៀនពីមុនទេ 👆?) ដែលត្រូវអនុវត្តលើស៊េរីពេលវេលា។
`q`៖ ប៉ារ៉ាម៉ែត្រដែលទាក់ទងនឹងផ្នែក Moving Average របស់ម៉ូដែល។

> ចំណាំ៖ ប្រសិនបើទិន្នន័យរបស់អ្នកមានលក្ខណៈតាមរដូវ — ដូចទិន្នន័យនេះ — យើងប្រើម៉ូដែល Seasonal ARIMA (SARIMA)។ ក្នុងករណីនោះ អ្នកត្រូវប្រើសំណុំប៉ារ៉ាម៉ែត្រមួយទៀត៖ `P`, `D`និង `Q` ដែលពណ៌នាអំពីទំនាក់ទំនងដូចគ្នានឹង `p`, `d`និង `q`ប៉ុន្តែវាត្រូវគ្នានឹងសមាសធាតុតាមរដូវរបស់ម៉ូដែល។

1. ចាប់ផ្តើមដោយកំណត់តម្លៃ horizon ដែលអ្នកពេញចិត្ត។ សាកល្បង 3 ម៉ោង៖

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ការជ្រើសរើសតម្លៃល្អបំផុតសម្រាប់ប៉ារ៉ាម៉ែត្ររបស់ម៉ូដែល ARIMA អាចជាការលំបាក ព្រោះវាមានលក្ខណៈអាស្រ័យលើការវិនិច្ឆ័យ និងចំណាយពេលច្រើន។ អ្នកអាចពិចារណាប្រើមុខងារ `auto_arima()` ពីបណ្ណាល័យ [`pyramid` ។](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. សម្រាប់ពេលនេះ សាកល្បងជ្រើសរើសតម្លៃដោយដៃ ដើម្បីរកម៉ូដែលល្អមួយ។

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    តារាងលទ្ធផលត្រូវបានបង្ហាញ។

អ្នកបានបង្កើតម៉ូដែលដំបូងរបស់អ្នកហើយ! ឥឡូវនេះ យើងត្រូវរកវិធីវាយតម្លៃវា។

### វាយតម្លៃម៉ូដែលរបស់អ្នក

សេចក្តីសង្ខេបខាងលើពិពណ៌នាអំពីការផ្គូផ្គងទៅនឹងទិន្នន័យបង្វឹក។ ដើម្បីមើលថាម៉ូដែលព្យាករណ៍ម៉ោងបន្ទាប់ៗបានល្អកម្រិតណា សូមប្រើ **ការវាយតម្លៃបន្តទៅមុខ**. រង្វិលជុំខាងក្រោមនឹងផ្គូផ្គងម៉ូដែលទៅនឹងការអានតាមម៉ោង 720 តម្លៃថ្មីៗបំផុត ហើយព្យាករណ៍ 3 ម៉ោងបន្ទាប់ មុនពេលដឹងបន្ទុកម៉ោងណាមួយក្នុងចំណោមម៉ោងទាំងនោះ។

បន្ទាប់ពីការព្យាករណ៍នីមួយៗ បន្ថែមតែបន្ទុកថ្មីដែលទើបសង្កេតឃើញដំបូងប៉ុណ្ណោះ ហើយដកការអានចាស់បំផុតចេញ។ ការព្យាករណ៍បន្ទាប់ចាប់ផ្តើមមួយម៉ោងក្រោយ មិនមែនបីម៉ោងក្រោយទេ។ វារក្សាទំហំបង្អួចបង្វឹកឱ្យនៅដដែល ប៉ុន្តែការផ្គូផ្គងឡើងវិញនៅជំហាននីមួយៗត្រូវការពេលវេលា។

1. ដំបូង បង្កើតចំណុចទិន្នន័យសាកល្បងមួយសម្រាប់ជំហាន HORIZON នីមួយៗ។

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | បន្ទុក | បន្ទុក+1 | បន្ទុក+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. ធ្វើការព្យាករណ៍លើទិន្នន័យសាកល្បងរបស់អ្នកដោយប្រើវិធីបង្អួចរំកិលនេះក្នុងរង្វិលជុំដែលមានចំនួនជំហានស្មើនឹងប្រវែងទិន្នន័យសាកល្បង៖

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

    អ្នកអាចមើលដំណើរការបង្វឹកបាន៖

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. ប្រៀបធៀបការព្យាករណ៍នឹងបន្ទុកជាក់ស្តែង៖

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    លទ្ធផល
    |     |            | ត្រាពេលវេលា | ម៉ោង   | ការព្យាករណ៍ | ជាក់ស្តែង   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### ពិនិត្យភាពត្រឹមត្រូវរបស់ម៉ូដែល

ពិនិត្យភាពត្រឹមត្រូវរបស់ម៉ូដែល ដោយគណនាកំហុសភាគរយដាច់ខាតមធ្យមរបស់វា (MAPE) លើការព្យាករណ៍ទាំងអស់។

> **🧮 បង្ហាញរូបមន្តគណនា**
>
> ![MAPE](../../../../translated_images/km/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) ត្រូវបានប្រើដើម្បីបង្ហាញភាពត្រឹមត្រូវនៃការព្យាករណ៍ជាសមាមាត្រ ដែលកំណត់ដោយរូបមន្តខាងលើ។ ភាពខុសគ្នារវាងតម្លៃជាក់ស្តែង<sub>t</sub> និងតម្លៃព្យាករណ៍<sub>t</sub> ត្រូវបានចែកនឹងតម្លៃជាក់ស្តែង<sub>t</sub>។ «តម្លៃដាច់ខាតក្នុងការគណនានេះត្រូវបានបូកសរុបសម្រាប់គ្រប់ចំណុចពេលវេលាដែលបានព្យាករណ៍ ហើយចែកនឹងចំនួនចំណុចដែលបានផ្គូផ្គង n»។ [វិគីភីឌា](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. សរសេរសមីការជាកូដ៖

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. គណនា MAPE សម្រាប់មួយជំហាន៖

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE នៃការព្យាករណ៍មួយជំហាន៖  0.5570581332313952 %

1. បង្ហាញ MAPE នៃការព្យាករណ៍ច្រើនជំហាន៖

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE កាន់តែទាប កាន់តែល្អ។ ជាតម្លៃគោល សាកល្បងព្យាករណ៍បន្ទុកដែលបានសង្កេតចុងក្រោយសម្រាប់រយៈពេលទាំងបីម៉ោងនៃការព្យាករណ៍នីមួយៗ។ ប្រៀបធៀបកំហុសរបស់វានឹងកំហុសរបស់ម៉ូដែលសម្រាប់ម៉ោងសាកល្បងដូចគ្នា ដោយពិនិត្យម្តងមួយ horizon នៃការព្យាករណ៍។

1. ប៉ុន្តែដូចធម្មតា ការមើលការវាស់វែងភាពត្រឹមត្រូវប្រភេទនេះជាក្រាហ្វងាយយល់ជាង ដូច្នេះចូរគូសវាជាក្រាហ្វ៖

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

    ![ម៉ូដែលស៊េរីពេលវេលា](../../../../translated_images/km/accuracy.2c47fe1bf15f44b3.webp)

តើការព្យាករណ៍តាមបន្ទុកបានជិតស្និទ្ធនៅកន្លែងណា ហើយខកខានកំពូលនៅកន្លែងណា?

---

## 🚀 បញ្ហាប្រឈម

ស្វែងយល់ស៊ីជម្រៅអំពីវិធីសាកល្បងភាពត្រឹមត្រូវរបស់ម៉ូដែលស៊េរីពេលវេលា។ ក្នុងមេរៀននេះ យើងនិយាយអំពី MAPE ប៉ុន្តែតើមានវិធីផ្សេងទៀតដែលអ្នកអាចប្រើបានទេ? ស្រាវជ្រាវវិធីទាំងនោះ ហើយកត់ចំណាំ។ អ្នកអាចរកឯកសារមានប្រយោជន៍ [នៅទីនេះ](https://otexts.com/fpp2/accuracy.html)

## [សំណួរក្រោយមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## ពិនិត្យឡើងវិញ និងសិក្សាដោយខ្លួនឯង

មេរៀននេះប៉ះពាល់តែចំណេះដឹងមូលដ្ឋានអំពីការព្យាករណ៍ស៊េរីពេលវេលាដោយប្រើ ARIMA ប៉ុណ្ណោះ។ សូមចំណាយពេលស្វែងយល់ឱ្យកាន់តែស៊ីជម្រៅ ដោយសិក្សា [ឃ្លាំងកូដនេះ](https://microsoft.github.io/forecasting/) និងប្រភេទម៉ូដែលផ្សេងៗរបស់វា ដើម្បីស្វែងយល់ពីវិធីផ្សេងទៀតក្នុងការបង្កើតម៉ូដែលស៊េរីពេលវេលា។

## លំហាត់

[ម៉ូដែល ARIMA ថ្មីមួយ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->