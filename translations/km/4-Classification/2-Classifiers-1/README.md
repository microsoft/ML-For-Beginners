# ឧបករណ៍ចាត់ថ្នាក់ម្ហូបជាតិ ១

ក្នុងមេរៀននេះ អ្នកនឹងប្រើសំណុំទិន្នន័យដែលអ្នកបានរក្សាទុកពីមេរៀនមុន ដែលមានទិន្នន័យស្អាត និងមិនមានតុល្យភាពអំពីមុខម្ហូបជាតិផ្សេងៗ។

អ្នកនឹងប្រើសំណុំទិន្នន័យនេះជាមួយឧបករណ៍ចាត់ថ្នាក់ជាច្រើនប្រភេទ ដើម្បី _ទាយថាម្ហូបនោះជាម្ហូបជាតិណា ដោយផ្អែកលើក្រុមគ្រឿងផ្សំមួយ_. ក្នុងដំណើរការនេះ អ្នកនឹងស្វែងយល់បន្ថែមអំពីវិធីមួយចំនួនដែលអាចប្រើក្បួនដោះស្រាយសម្រាប់កិច្ចការចាត់ថ្នាក់។

## [កម្រងសំណួរមុនមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# ការរៀបចំ

ដោយសន្មតថាអ្នកបានបញ្ចប់ [មេរៀនទី 1](../1-Introduction/README.md)សូមប្រាកដថា _ដែលបានសម្អាត_cuisines.csv_ មាននៅក្នុងថត root `/data` សម្រាប់មេរៀនទាំងបួននេះ។

## លំហាត់ - ទាយថាម្ហូបនោះជាម្ហូបជាតិណា

1. ដោយធ្វើការនៅក្នុង _notebook.ipynb_ របស់មេរៀននេះ សូមនាំចូលឯកសារនោះ រួមជាមួយបណ្ណាល័យ Pandas៖

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    ទិន្នន័យមានរូបរាងដូចនេះ៖

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. ឥឡូវនេះ សូមនាំចូលបណ្ណាល័យបន្ថែមមួយចំនួនទៀត៖

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. បែងចែកកូអរដោនេ X និង y ទៅជាស៊ុមទិន្នន័យពីរ សម្រាប់ការបង្វឹក។ `cuisine` អាចជាស៊ុមទិន្នន័យស្លាក៖

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    វានឹងមានរូបរាងដូចនេះ៖

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. ទម្លាក់ `Unnamed: 0` ជួរឈរនោះ និង `cuisine` ជួរឈរ ហើយហៅវាថា `drop()`. រក្សាទុកទិន្នន័យដែលនៅសល់ជាលក្ខណៈពិសេសសម្រាប់ការបង្វឹក៖

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    លក្ខណៈពិសេសរបស់អ្នកមានរូបរាងដូចនេះ៖

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

ឥឡូវនេះ អ្នករួចរាល់ក្នុងការបង្វឹកម៉ូដែលរបស់អ្នកហើយ!

## ការជ្រើសរើសឧបករណ៍ចាត់ថ្នាក់

ឥឡូវនេះ ទិន្នន័យរបស់អ្នកស្អាត និងរួចរាល់សម្រាប់ការបង្វឹកហើយ អ្នកត្រូវសម្រេចចិត្តថាតើត្រូវប្រើក្បួនដោះស្រាយណាសម្រាប់កិច្ចការនេះ។ 

Scikit-learn ដាក់ការចាត់ថ្នាក់នៅក្រោមការរៀនមានការត្រួតពិនិត្យ ហើយក្នុងប្រភេទនេះ អ្នកនឹងឃើញវិធីចាត់ថ្នាក់ជាច្រើន។ [ភាពចម្រុះ](https://scikit-learn.org/stable/supervised_learning.html) គឺធ្វើឱ្យងឿងឆ្ងល់ខ្លាំងនៅពេលមើលដំបូង។ វិធីសាស្ត្រខាងក្រោមសុទ្ធតែរួមបញ្ចូលបច្ចេកទេសចាត់ថ្នាក់៖

- ម៉ូដែលលីនេអ៊ែរ
- ម៉ាស៊ីនវ៉ិចទ័រគាំទ្រ
- ការចុះជម្រាលស្តូកាស្ទិក
- អ្នកជិតខាងជិតបំផុត
- ដំណើរការហ្គូស៊ីន
- ដើមឈើសម្រេចចិត្ត
- វិធីសាស្ត្រសមូហភាព (ឧបករណ៍ចាត់ថ្នាក់ដោយការបោះឆ្នោត)
- ក្បួនដោះស្រាយពហុថ្នាក់ និងពហុលទ្ធផល (ការចាត់ថ្នាក់ពហុថ្នាក់ និងពហុស្លាក ការចាត់ថ្នាក់ពហុថ្នាក់-ពហុលទ្ធផល)

> អ្នកក៏អាចប្រើ [បណ្ដាញសរសៃប្រសាទដើម្បីចាត់ថ្នាក់ទិន្នន័យ](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)បានដែរ ប៉ុន្តែវាលើសពីវិសាលភាពនៃមេរៀននេះ។

### តើគួរជ្រើសរើសឧបករណ៍ចាត់ថ្នាក់មួយណា?

ដូច្នេះ តើអ្នកគួរជ្រើសរើសឧបករណ៍ចាត់ថ្នាក់មួយណា? ជាញឹកញាប់ ការសាកល្បងឧបករណ៍ជាច្រើន ហើយស្វែងរកលទ្ធផលល្អ គឺជាវិធីសាកល្បងមួយ។ Scikit-learn ផ្ដល់ [ការប្រៀបធៀបដោយដាក់នៅក្បែរគ្នា](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) លើសំណុំទិន្នន័យដែលបានបង្កើត ដោយប្រៀបធៀប KNeighbors, SVC តាមពីរវិធី, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB និង QuadraticDiscrinationAnalysis ព្រមទាំងបង្ហាញលទ្ធផលជារូបភាព៖ 

![ការប្រៀបធៀបឧបករណ៍ចាត់ថ្នាក់](../../../../translated_images/km/comparison.edfab56193a85e7f.webp)
> ក្រាហ្វដែលបង្កើតឡើងក្នុងឯកសាររបស់ Scikit-learn

> AutoML ដោះស្រាយបញ្ហានេះយ៉ាងរលូន ដោយដំណើរការការប្រៀបធៀបទាំងនេះនៅលើ cloud និងអនុញ្ញាតឱ្យអ្នកជ្រើសរើសក្បួនដោះស្រាយដែលល្អបំផុតសម្រាប់ទិន្នន័យរបស់អ្នក។ សាកល្បងវា [នៅទីនេះ](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### វិធីសាស្ត្រល្អជាង

ទោះយ៉ាងណា វិធីល្អជាងការស្មានដោយគ្មានទិសដៅ គឺអនុវត្តតាមគំនិតក្នុងឯកសារ [សន្លឹកជំនួយ ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)ដែលអាចទាញយកបាននេះ។ នៅទីនេះ យើងឃើញថា សម្រាប់បញ្ហាពហុថ្នាក់របស់យើង មានជម្រើសមួយចំនួន៖

![សន្លឹកជំនួយសម្រាប់បញ្ហាពហុថ្នាក់](../../../../translated_images/km/cheatsheet.07a475ea444d2223.webp)
> ផ្នែកមួយនៃសន្លឹកជំនួយអំពីក្បួនដោះស្រាយរបស់ Microsoft ដែលរៀបរាប់ពីជម្រើសនៃការចាត់ថ្នាក់ពហុថ្នាក់

✅ ទាញយកសន្លឹកជំនួយនេះ បោះពុម្ពវា ហើយព្យួរវានៅលើជញ្ជាំងរបស់អ្នក!

### ការពិចារណាហេតុផល

តោះមើលថា តើយើងអាចពិចារណាវិធីសាស្ត្រផ្សេងៗបានដែរឬទេ ដោយផ្អែកលើកម្រិតកំណត់ដែលយើងមាន៖

- **បណ្ដាញសរសៃប្រសាទមានទម្ងន់ធ្ងន់ពេក**. ដោយសារសំណុំទិន្នន័យរបស់យើងស្អាត ប៉ុន្តែមានទំហំតិចតួច ហើយយើងកំពុងដំណើរការការបង្វឹកក្នុងម៉ាស៊ីនផ្ទាល់តាមរយៈ notebooks នោះបណ្ដាញសរសៃប្រសាទធ្ងន់ធ្ងរពេកសម្រាប់កិច្ចការនេះ។
- **ឧបករណ៍ចាត់ថ្នាក់ពីរថ្នាក់ត្រូវការយុទ្ធសាស្ត្រពហុថ្នាក់**. យើងអាចប្រើវិធីមួយទល់នឹងអ្វីៗដែលនៅសល់ ដើម្បីបង្វឹកឧបករណ៍ចាត់ថ្នាក់គោលពីរសម្រាប់ម្ហូបជាតិនីមួយៗ ដោយប្រៀបធៀបនឹងម្ហូបជាតិផ្សេងទៀតទាំងអស់។
- **ដើមឈើសម្រេចចិត្ត ឬតំរែតំរង់ឡូជីស្ទីកអាចដំណើរការបាន**. ដើមឈើសម្រេចចិត្តអាចដំណើរការបាន ឬក៏តំរែតំរង់ឡូជីស្ទីកសម្រាប់ទិន្នន័យពហុថ្នាក់។ 
- **ដើមឈើសម្រេចចិត្តដែលបានជំរុញពហុថ្នាក់ដោះស្រាយបញ្ហាផ្សេង**. ដើមឈើសម្រេចចិត្តដែលបានជំរុញពហុថ្នាក់សមស្របបំផុតសម្រាប់កិច្ចការមិនមែនប៉ារ៉ាម៉ែត្រ ឧទាហរណ៍ កិច្ចការដែលបង្កើតចំណាត់ថ្នាក់ ដូច្នេះវាមិនមានប្រយោជន៍សម្រាប់យើងទេ។

### ការប្រើ Scikit-learn 

យើងនឹងប្រើ Scikit-learn ដើម្បីវិភាគទិន្នន័យរបស់យើង។ ទោះយ៉ាងណា មានវិធីជាច្រើនក្នុងការប្រើតំរែតំរង់ឡូជីស្ទីកក្នុង Scikit-learn។ សូមមើល [ប៉ារ៉ាម៉ែត្រដែលត្រូវផ្ដល់](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

យើងត្រូវជ្រើសរើសយុទ្ធសាស្ត្រពហុថ្នាក់ និង `solver` នៅពេលយើងស្នើឱ្យ Scikit-learn ធ្វើតំរែតំរង់ឡូជីស្ទីក។ Solver កំណត់ថាតើក្បួនដោះស្រាយណាត្រូវប្រើដើម្បីផ្គូផ្គងម៉ូដែល។ `multi_class` ប៉ារ៉ាម៉ែត្រ ត្រូវបានលែងប្រើក្នុង Scikit-learn 1.5 ហើយត្រូវបានដកចេញតាំងពីពេលនោះមក ដូច្នេះយើងប្រើ `OneVsRestClassifier` ដើម្បីជ្រើសរើសយុទ្ធសាស្ត្រមួយទល់នឹងអ្វីៗដែលនៅសល់ដោយផ្ទាល់។

យោងតាមឯកសារបច្ចេកទេស ក្នុងករណីពហុថ្នាក់ ក្បួនដោះស្រាយសម្រាប់ការបង្វឹក៖

- **ប្រើវិធីមួយទល់នឹងអ្វីៗដែលនៅសល់ (OvR) នៅពេល** នៅពេលដែល `LogisticRegression` ត្រូវបានរុំក្នុង [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). វិធីនេះបង្វឹកឧបករណ៍ចាត់ថ្នាក់គោលពីរមួយសម្រាប់ថ្នាក់នីមួយៗ ហើយអនុញ្ញាតឱ្យយើងប្រើ `liblinear` solver ដែលគាំទ្រតែការចាត់ថ្នាក់គោលពីរប៉ុណ្ណោះ។
- **ប្រើការបាត់បង់ឆ្លងកម្រិតពហុនាម** នៅពេល `LogisticRegression` ត្រូវបានប្រើដោយផ្ទាល់ជាមួយ solver ដែលគាំទ្រការចាត់ថ្នាក់ពហុថ្នាក់ ដូចជា `lbfgs`, `sag`, `saga`ឬ `newton-cg`.

> 🎓 ‘scheme’ នៅទីនេះអាចជា ‘ovr’ (មួយទល់នឹងអ្វីៗដែលនៅសល់) ឬ ‘multinomial’។ ដោយសារតំរែតំរង់ឡូជីស្ទីកត្រូវបានរចនាឡើងជាចម្បងដើម្បីគាំទ្រការចាត់ថ្នាក់គោលពីរ យុទ្ធសាស្ត្រទាំងនេះជួយឱ្យវាដោះស្រាយកិច្ចការចាត់ថ្នាក់ពហុថ្នាក់បានប្រសើរជាងមុន។ [ប្រភព](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 ‘solver’ ត្រូវបានកំណត់ថាជា «ក្បួនដោះស្រាយដែលត្រូវប្រើក្នុងបញ្ហាបង្កើនប្រសិទ្ធភាព»។ [ប្រភព](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn ផ្ដល់តារាងនេះដើម្បីពន្យល់ពីរបៀបដែល solvers ដោះស្រាយបញ្ហាប្រឈមផ្សេងៗដែលកើតមានជាមួយរចនាសម្ព័ន្ធទិន្នន័យប្រភេទផ្សេងៗ៖

![solvers](../../../../translated_images/km/solvers.5fc648618529e627.webp)

## លំហាត់ - បែងចែកទិន្នន័យ

យើងអាចផ្ដោតលើតំរែតំរង់ឡូជីស្ទីកសម្រាប់ការសាកល្បងបង្វឹកលើកដំបូង ព្រោះអ្នកទើបបានរៀនអំពីវានៅក្នុងមេរៀនមុន។
បែងចែកទិន្នន័យរបស់អ្នកជាក្រុមបង្វឹក និងក្រុមសាកល្បង ដោយហៅ `train_test_split()`ដោយរក្សាសមាមាត្រនៃថ្នាក់នីមួយៗឱ្យដដែលតាមរយៈ `stratify`. បន្ទាប់មកអនុវត្ត SMOTE តែលើទិន្នន័យបង្វឹកប៉ុណ្ណោះ៖

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

កុំធ្វើការយកគំរូឡើងវិញលើសំណុំសាកល្បង៖ វាគួរតែមានតែរូបមន្តដើម ដែលមានការចែកចាយថ្នាក់តាមធម្មជាតិរបស់វាប៉ុណ្ណោះ។ ការអនុវត្ត SMOTE មុនពេលបែងចែកនឹងធ្វើឱ្យព័ត៌មានលេចធ្លាយរវាងសំណុំបង្វឹក និងសំណុំសាកល្បង ហើយអាចធ្វើឱ្យពិន្ទុវាយតម្លៃខ្ពស់ជាងការពិត។

## លំហាត់ - អនុវត្តតំរែតំរង់ឡូជីស្ទីក

ដោយសារអ្នកកំពុងប្រើករណីពហុថ្នាក់ អ្នកត្រូវជ្រើសរើសថាតើ _គ្រោងការណ៍_ ណាដែលត្រូវប្រើ និង _solver_ ណាដែលត្រូវកំណត់។ រុំ LogisticRegression ក្នុង OneVsRestClassifier ហើយប្រើ **liblinear** solver ដើម្បីបង្វឹក។

1. បង្កើតតំរែតំរង់ឡូជីស្ទីកមួយទល់នឹងអ្វីៗដែលនៅសល់ ដោយកំណត់ solver ទៅជា `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ សាកល្បង solver ផ្សេង ដូចជា `lbfgs`ដែលជាញឹកញាប់ត្រូវបានកំណត់ជាតម្លៃលំនាំដើម

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. អ្នកអាចមើលម៉ូដែលនេះកំពុងដំណើរការ ដោយសាកល្បងទិន្នន័យមួយជួរ (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    លទ្ធផលត្រូវបានបង្ហាញ៖

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ សាកល្បងលេខជួរផ្សេង ហើយពិនិត្យមើលលទ្ធផល

1. ដើម្បីស្វែងយល់ឱ្យស៊ីជម្រៅ អ្នកអាចពិនិត្យមើលភាពត្រឹមត្រូវនៃការទស្សន៍ទាយនេះ៖

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    លទ្ធផលត្រូវបានបង្ហាញ — ម្ហូបកូរ៉េគឺជាការទស្សន៍ទាយដែលមានប្រូបាប៊ីលីតេល្អបំផុតរបស់វា៖

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. បង្ហាញរបាយការណ៍ចាត់ថ្នាក់ ដើម្បីទទួលបានព័ត៌មានលម្អិតបន្ថែម ដូចដែលអ្នកបានធ្វើក្នុងមេរៀនអំពីការតំរែតំរង់៖

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | ភាពជាក់លាក់ | អត្រារកឃើញ | ពិន្ទុ f1 | ចំនួនគំរូ |
    | ------------ | --------- | ------ | -------- | ------- |
    | ចិន      | 0.72      | 0.71   | 0.72     | 133     |
    | ឥណ្ឌា       | 0.92      | 0.95   | 0.94     | 179     |
    | ជប៉ុន     | 0.62      | 0.68   | 0.65     | 96      |
    | កូរ៉េ       | 0.85      | 0.77   | 0.81     | 240     |
    | ថៃ         | 0.70      | 0.77   | 0.73     | 87      |
    | ភាពត្រឹមត្រូវ     |           |        | 0.79     | 735     |
    | មធ្យមភាគម៉ាក្រូ    | 0.76      | 0.78   | 0.77     | 735     |
    | មធ្យមភាគមានទម្ងន់ | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 បញ្ហាប្រឈម

ក្នុងមេរៀននេះ អ្នកបានប្រើទិន្នន័យដែលបានសម្អាតរួច ដើម្បីបង្កើតម៉ូដែលរៀនដោយម៉ាស៊ីន ដែលអាចទស្សន៍ទាយម្ហូបប្រចាំប្រទេសដោយផ្អែកលើគ្រឿងផ្សំជាបន្តបន្ទាប់។ សូមចំណាយពេលអានអំពីជម្រើសជាច្រើនដែល Scikit-learn ផ្ដល់ជូនសម្រាប់ចាត់ថ្នាក់ទិន្នន័យ។ ស្វែងយល់ឱ្យស៊ីជម្រៅអំពីគោលគំនិត «solver» ដើម្បីយល់ពីអ្វីដែលកើតឡើងនៅពីក្រោយឆាក។

## [សំណួរសាកល្បងក្រោយមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## ពិនិត្យឡើងវិញ និងសិក្សាដោយខ្លួនឯង

ស្វែងយល់បន្ថែមបន្តិចអំពីគណិតវិទ្យានៅពីក្រោយ logistic regression ក្នុង [មេរៀននេះ](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## កិច្ចការ 

[សិក្សាអំពី solver](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->