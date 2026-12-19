# ការប្រើ Logistic regression ដើម្បីទស្សន៍ទាយប្រភេទ

![Infographic ប្រៀបធៀប Logistic regression និង linear regression](../../../../translated_images/km/linear-vs-logistic.ba180bf95e7ee667.webp)

## [សំណួរមុនមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [មេរៀននេះមាននៅក្នុង R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## សេចក្ដីផ្ដើម

ក្នុងមេរៀនចុងក្រោយនេះអំពី Regression យើងនឹងពិនិត្យមើល _បុរាណ_ បច្ចេកទេស ML មួយ។ យើងនឹងពិនិត្យមើល Logistic Regression។ អ្នកអាចប្រើបច្ចេកទេសនេះដើម្បីរកឃើញលំនាំសម្រាប់ទស្សន៍ទាយប្រភេទគោលពីរ។ តើស្ករគ្រាប់នេះមានសូកូឡាឬអត់? តើជំងឺនេះឆ្លងឬអត់? តើអតិថិជននេះនឹងជ្រើសរើសផលិតផលនេះឬអត់? 

ក្នុងមេរៀននេះ អ្នកនឹងរៀនអំពី៖

- បណ្ណាល័យថ្មីសម្រាប់ការមើលឃើញទិន្នន័យ
- បច្ចេកទេសសម្រាប់ Logistic regression

✅ ពង្រឹងការយល់ដឹងរបស់អ្នកអំពីការធ្វើការជាមួយប្រភេទ regression នេះក្នុង [ម៉ូឌុលសិក្សា](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## ចំណេះដឹងតម្រូវជាមុន

បន្ទាប់ពីបានធ្វើការជាមួយទិន្នន័យល្ពៅ ឥឡូវនេះយើងស្គាល់វាគ្រប់គ្រាន់ដើម្បីដឹងថា មានប្រភេទគោលពីរមួយដែលយើងអាចប្រើបាន៖ `Color`.

តោះបង្កើតម៉ូដែល logistic regression ដើម្បីទស្សន៍ទាយថា ដោយផ្អែកលើអថេរមួយចំនួន _ល្ពៅមួយមានលទ្ធភាពជាពណ៌អ្វី_ (ពណ៌ទឹកក្រូច 🎃 ឬពណ៌ស 👻).

> ហេតុអ្វីបានជាយើងនិយាយអំពីការចាត់ថ្នាក់គោលពីរ នៅក្នុងក្រុមមេរៀនអំពី regression? គ្រាន់តែដើម្បីភាពងាយស្រួលក្នុងការប្រើពាក្យប៉ុណ្ណោះ ព្រោះ logistic regression គឺ [ពិតជាវិធីសាស្ត្រចាត់ថ្នាក់មួយ](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)ទោះបីជាវាផ្អែកលើលក្ខណៈលីនេអ៊ែរក៏ដោយ។ ស្វែងយល់ពីវិធីផ្សេងទៀតក្នុងការចាត់ថ្នាក់ទិន្នន័យនៅក្នុងក្រុមមេរៀនបន្ទាប់។

## កំណត់សំណួរ

សម្រាប់គោលបំណងរបស់យើង យើងនឹងបង្ហាញវាជាប្រភេទគោលពីរ៖ «ពណ៌ស» ឬ «មិនមែនពណ៌ស»។ ក្នុងសំណុំទិន្នន័យរបស់យើងក៏មានប្រភេទ «ឆ្នូត» ផងដែរ ប៉ុន្តែមានករណីតិចតួច ដូច្នេះយើងនឹងមិនប្រើវាទេ។ ទោះជាយ៉ាងណា វានឹងបាត់ទៅវិញនៅពេលយើងលុបតម្លៃ null ចេញពីសំណុំទិន្នន័យ។

> 🎃 ការពិតគួរឱ្យចាប់អារម្មណ៍៖ ពេលខ្លះយើងហៅល្ពៅពណ៌សថា ល្ពៅ «ខ្មោច»។ វាមិនងាយស្រួលក្នុងការឆ្លាក់រូបទេ ដូច្នេះវាមិនពេញនិយមដូចល្ពៅពណ៌ទឹកក្រូចទេ ប៉ុន្តែវាមើលទៅស្អាត! ដូច្នេះ យើងក៏អាចរៀបចំសំណួររបស់យើងឡើងវិញជា៖ «ខ្មោច» ឬ «មិនមែនខ្មោច»។ 👻

## អំពី Logistic regression

Logistic regression ខុសពី linear regression ដែលអ្នកបានរៀនពីមុន នៅក្នុងចំណុចសំខាន់ៗមួយចំនួន។

[![ML សម្រាប់អ្នកចាប់ផ្ដើម - ស្វែងយល់ពី Logistic Regression សម្រាប់ការចាត់ថ្នាក់ដោយ Machine Learning](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 ចុចលើរូបភាពខាងលើដើម្បីមើលវីដេអូសង្ខេបខ្លីអំពី logistic regression។

### ការចាត់ថ្នាក់គោលពីរ

Logistic regression មិនមានមុខងារដូចគ្នានឹង linear regression ទេ។ វាអាចទស្សន៍ទាយប្រភេទគោលពីរ («ពណ៌ស ឬមិនមែនពណ៌ស») ចំណែកឯ linear regression អាចទស្សន៍ទាយតម្លៃបន្តបាន ឧទាហរណ៍ ដោយផ្អែកលើប្រភពដើមរបស់ល្ពៅ និងពេលវេលាប្រមូលផល _តម្លៃរបស់វានឹងកើនឡើងប៉ុន្មាន_.

![ម៉ូដែលចាត់ថ្នាក់ល្ពៅ](../../../../translated_images/km/pumpkin-classifier.562771f104ad5436.webp)
> Infographic ដោយ [Dasani Madipalli](https://twitter.com/dasani_decoded)

### ការចាត់ថ្នាក់ផ្សេងទៀត

មាន Logistic regression ប្រភេទផ្សេងទៀត រួមមាន multinomial និង ordinal៖

- **Multinomial**, ដែលមានប្រភេទច្រើនជាងមួយ - «ពណ៌ទឹកក្រូច ពណ៌ស និងឆ្នូត»។
- **Ordinal**, ដែលមានប្រភេទតាមលំដាប់ មានប្រយោជន៍ប្រសិនបើយើងចង់រៀបលទ្ធផលតាមលំដាប់ឡូជីខល ដូចជាល្ពៅរបស់យើងដែលត្រូវបានចាត់តាមទំហំកំណត់ជាច្រើនកម្រិត (mini,sm,med,lg,xl,xxl).

![ការប្រៀបធៀប Multinomial និង ordinal regression](../../../../translated_images/km/multinomial-vs-ordinal.36701b4850e37d86.webp)

### អថេរមិនចាំបាច់មានទំនាក់ទំនងគ្នាទេ

ចងចាំថា linear regression ដំណើរការបានល្អជាងនៅពេលអថេរមានទំនាក់ទំនងគ្នាកាន់តែខ្លាំងមែនទេ? Logistic regression ផ្ទុយពីនេះ គឺអថេរមិនចាំបាច់ស្របគ្នាទេ។ វាសមស្របនឹងទិន្នន័យនេះ ដែលមានទំនាក់ទំនងខ្សោយបន្តិច។

### អ្នកត្រូវការទិន្នន័យស្អាតច្រើន

Logistic regression នឹងផ្ដល់លទ្ធផលត្រឹមត្រូវជាង ប្រសិនបើអ្នកប្រើទិន្នន័យច្រើន។ សំណុំទិន្នន័យតូចរបស់យើងមិនសូវសមស្របនឹងកិច្ចការនេះទេ ដូច្នេះសូមចងចាំចំណុចនេះ។

[![ML សម្រាប់អ្នកចាប់ផ្ដើម - ការវិភាគ និងការរៀបចំទិន្នន័យសម្រាប់ Logistic Regression](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 ចុចលើរូបភាពខាងលើដើម្បីមើលវីដេអូសង្ខេបខ្លីអំពីការរៀបចំទិន្នន័យសម្រាប់ linear regression

✅ សូមគិតអំពីប្រភេទទិន្នន័យដែលសមស្របសម្រាប់ logistic regression

## លំហាត់ - រៀបចំទិន្នន័យឱ្យមានរបៀប

ដំបូង សម្អាតទិន្នន័យបន្តិច ដោយលុបតម្លៃ null និងជ្រើសរើសតែជួរឈរមួយចំនួន៖

1. បន្ថែមកូដខាងក្រោម៖

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    អ្នកអាចមើល dataframe ថ្មីរបស់អ្នកបានគ្រប់ពេល៖

    ```python
    pumpkins.info
    ```

### ការមើលឃើញទិន្នន័យ - គំនូសតាងតាមប្រភេទ

មកដល់ពេលនេះ អ្នកបានផ្ទុក [notebook ចាប់ផ្ដើម](./notebook.ipynb) ដែលមានទិន្នន័យល្ពៅម្ដងទៀត ហើយបានសម្អាតវាដើម្បីរក្សាទុកសំណុំទិន្នន័យដែលមានអថេរមួយចំនួន រួមទាំង `Color`ផងដែរ។ តោះមើលឃើញ dataframe នៅក្នុង notebook ដោយប្រើបណ្ណាល័យផ្សេង៖ [Seaborn](https://seaborn.pydata.org/index.html)ដែលបង្កើតឡើងលើ Matplotlib ដែលយើងបានប្រើពីមុន។ 

Seaborn ផ្ដល់វិធីល្អៗមួយចំនួនសម្រាប់មើលឃើញទិន្នន័យរបស់អ្នក។ ឧទាហរណ៍ អ្នកអាចប្រៀបធៀបការចែកចាយទិន្នន័យនៃ `Variety` និង `Color` នីមួយៗនៅក្នុងគំនូសតាងតាមប្រភេទ។

1. បង្កើតគំនូសតាងបែបនេះដោយប្រើ `catplot` មុខងារ ដោយប្រើទិន្នន័យល្ពៅរបស់យើង `pumpkins`ហើយកំណត់ការផ្គូផ្គងពណ៌សម្រាប់ប្រភេទល្ពៅនីមួយៗ (ពណ៌ទឹកក្រូច ឬពណ៌ស):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![ក្រឡាចត្រង្គទិន្នន័យដែលបានមើលឃើញ](../../../../translated_images/km/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### ដំណើរការទិន្នន័យជាមុន៖ ការអ៊ិនកូដលក្ខណៈ និងស្លាក
សំណុំទិន្នន័យល្ពៅរបស់យើងមានតម្លៃជាអក្សរសម្រាប់ជួរឈរទាំងអស់។ ការធ្វើការជាមួយទិន្នន័យតាមប្រភេទគឺងាយយល់សម្រាប់មនុស្ស ប៉ុន្តែមិនមែនសម្រាប់ម៉ាស៊ីនទេ។ ក្បួនដោះស្រាយ machine learning ដំណើរការល្អជាមួយលេខ។ ហេតុនេះហើយបានជាការអ៊ិនកូដជាជំហានសំខាន់ក្នុងដំណាក់កាលដំណើរការទិន្នន័យជាមុន ព្រោះវាអនុញ្ញាតឱ្យយើងបម្លែងទិន្នន័យតាមប្រភេទទៅជាទិន្នន័យជាលេខ ដោយមិនបាត់បង់ព័ត៌មានណាមួយ។ ការអ៊ិនកូដល្អនាំឱ្យបង្កើតម៉ូដែលល្អ។

សម្រាប់ការអ៊ិនកូដលក្ខណៈ មានកម្មវិធីអ៊ិនកូដសំខាន់ពីរប្រភេទ៖

1. កម្មវិធីអ៊ិនកូដ Ordinal៖ វាសមស្របនឹងអថេរ ordinal ដែលជាអថេរតាមប្រភេទដែលទិន្នន័យមានលំដាប់ឡូជីខល ដូចជា `Item Size` ជួរឈរនៅក្នុងសំណុំទិន្នន័យរបស់យើង។ វាបង្កើតការផ្គូផ្គង ដើម្បីឱ្យប្រភេទនីមួយៗត្រូវបានតំណាងដោយលេខ ដែលបង្ហាញលំដាប់របស់ប្រភេទនោះនៅក្នុងជួរឈរ។

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. កម្មវិធីអ៊ិនកូដតាមប្រភេទ៖ វាសមស្របនឹងអថេរប្រភេទ nominal ដែលជាអថេរតាមប្រភេទដែលទិន្នន័យមិនមានលំដាប់ឡូជីខល ដូចជាលក្ខណៈទាំងអស់ដែលខុសពី `Item Size` នៅក្នុងសំណុំទិន្នន័យរបស់យើង។ វាជាការអ៊ិនកូដ one-hot ដែលមានន័យថា ប្រភេទនីមួយៗត្រូវបានតំណាងដោយជួរឈរគោលពីរ៖ អថេរដែលបានអ៊ិនកូដមានតម្លៃ 1 ប្រសិនបើល្ពៅជារបស់ Variety នោះ ហើយមានតម្លៃ 0 បើមិនដូច្នោះទេ។

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
បន្ទាប់មក `ColumnTransformer` ត្រូវបានប្រើដើម្បីបញ្ចូលកម្មវិធីអ៊ិនកូដច្រើនទៅជាជំហានតែមួយ ហើយអនុវត្តវាទៅជួរឈរដែលសមស្រប។

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
ចំណែកឯការអ៊ិនកូដស្លាក យើងប្រើ scikit-learn `LabelEncoder` class ដែលជាថ្នាក់ប្រើប្រាស់សម្រាប់ជួយធ្វើឱ្យស្លាកមានស្តង់ដារ ដើម្បីឱ្យវាមានតែតម្លៃចន្លោះពី 0 ដល់ n_classes-1 (ក្នុងករណីនេះ គឺ 0 និង 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
នៅពេលយើងបានអ៊ិនកូដលក្ខណៈ និងស្លាករួចហើយ យើងអាចបញ្ចូលវាទៅក្នុង dataframe ថ្មី `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ តើការប្រើកម្មវិធីអ៊ិនកូដ ordinal សម្រាប់ `Item Size` ជួរឈរមានអត្ថប្រយោជន៍អ្វីខ្លះ?

### វិភាគទំនាក់ទំនងរវាងអថេរ

ឥឡូវនេះយើងបានដំណើរការទិន្នន័យជាមុនរួចហើយ យើងអាចវិភាគទំនាក់ទំនងរវាងលក្ខណៈ និងស្លាក ដើម្បីយល់ថាម៉ូដែលអាចទស្សន៍ទាយស្លាកបានល្អកម្រិតណា ដោយផ្អែកលើលក្ខណៈ។
វិធីល្អបំផុតសម្រាប់ការវិភាគប្រភេទនេះគឺគូសប្លង់ទិន្នន័យ។ យើងនឹងប្រើមុខងារ Seaborn `catplot` ម្ដងទៀត ដើម្បីមើលឃើញទំនាក់ទំនងរវាង `Item Size`,  `Variety` និង `Color` នៅក្នុងគំនូសតាងតាមប្រភេទ។ ដើម្បីគូសប្លង់ទិន្នន័យឱ្យកាន់តែប្រសើរ យើងនឹងប្រើជួរឈរ `Item Size` ដែលបានអ៊ិនកូដ និងជួរឈរ `Variety` ដែលមិនបានអ៊ិនកូដ។

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Catplot នៃទិន្នន័យដែលបានមើលឃើញ](../../../../translated_images/km/pumpkins_catplot_2.87a354447880b388.webp)

### ប្រើគំនូសតាង swarm

ដោយសារ Color ជាប្រភេទគោលពីរ (ពណ៌ស ឬមិនមែនពណ៌ស)វាត្រូវការ «វិធីសាស្ត្រ [ពិសេស](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) សម្រាប់ការមើលឃើញ»។ មានវិធីផ្សេងទៀតសម្រាប់មើលឃើញទំនាក់ទំនងរវាងប្រភេទនេះ និងអថេរផ្សេងៗ។ 

អ្នកអាចមើលឃើញអថេរដាក់ក្បែរគ្នាដោយប្រើគំនូសតាង Seaborn។

1. សាកល្បងគំនូសតាង «swarm» ដើម្បីបង្ហាញការចែកចាយតម្លៃ៖

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![ចំណុចទិន្នន័យដែលបានមើលឃើញជាទម្រង់ swarm](../../../../translated_images/km/swarm_2.efeacfca536c2b57.webp)

**ប្រយ័ត្ន**: កូដខាងលើអាចបង្ហាញការព្រមាន ព្រោះ seaborn មិនអាចបង្ហាញចំណុចទិន្នន័យច្រើនបែបនេះក្នុងគំនូសតាង swarm បានទេ។ ដំណោះស្រាយមួយគឺកាត់បន្ថយទំហំសញ្ញាសម្គាល់ ដោយប្រើប៉ារ៉ាម៉ែត្រ 'size'។ ទោះជាយ៉ាងណា សូមចងចាំថា វាប៉ះពាល់ដល់ភាពងាយអានរបស់គំនូសតាង។


> **🧮 បង្ហាញគណិតវិទ្យា**
>
> Logistic regression ពឹងផ្អែកលើគំនិត «លទ្ធភាពអតិបរមា» ដោយប្រើ [អនុគមន៍ sigmoid](https://wikipedia.org/wiki/Sigmoid_function)។ «អនុគមន៍ Sigmoid» នៅលើគំនូសតាងមានរាងដូចអក្សរ S។ វាយកតម្លៃមួយ ហើយផ្គូផ្គងវាទៅនឹងតម្លៃណាមួយចន្លោះពី 0 ដល់ 1។ ខ្សែកោងរបស់វាក៏ត្រូវបានហៅថា «ខ្សែកោង logistic» ផងដែរ។ រូបមន្តរបស់វាមានដូចខាងក្រោម៖
>
> ![អនុគមន៍ logistic](../../../../translated_images/km/sigmoid.8b7ba9d095c789cf.webp)
>
> ដែលចំណុចកណ្ដាលរបស់ sigmoid ស្ថិតនៅត្រង់ចំណុច x ស្មើ 0, L ជាតម្លៃអតិបរមារបស់ខ្សែកោង ហើយ k ជាភាពចោតរបស់ខ្សែកោង។ ប្រសិនបើលទ្ធផលនៃអនុគមន៍មានតម្លៃលើស 0.5 នោះស្លាកដែលកំពុងពិចារណានឹងត្រូវបានផ្ដល់ថ្នាក់ '1' ក្នុងជម្រើសគោលពីរ។ បើមិនដូច្នោះទេ វានឹងត្រូវបានចាត់ថ្នាក់ជា '0'។

## បង្កើតម៉ូដែលរបស់អ្នក

ការបង្កើតម៉ូដែលដើម្បីស្វែងរកការចាត់ថ្នាក់គោលពីរទាំងនេះគឺងាយស្រួលគួរឱ្យភ្ញាក់ផ្អើលនៅក្នុង Scikit-learn។

[![ML សម្រាប់អ្នកចាប់ផ្ដើម - Logistic Regression សម្រាប់ការចាត់ថ្នាក់ទិន្នន័យ](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 ចុចលើរូបភាពខាងលើដើម្បីមើលវីដេអូសង្ខេបខ្លីអំពីការបង្កើតម៉ូដែល linear regression

1. ជ្រើសរើសអថេរដែលអ្នកចង់ប្រើក្នុងម៉ូដែលចាត់ថ្នាក់របស់អ្នក ហើយបែងចែកសំណុំទិន្នន័យបង្រៀន និងសាកល្បង ដោយហៅ `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. ឥឡូវនេះ អ្នកអាចបង្រៀនម៉ូដែលរបស់អ្នក ដោយហៅ `fit()` ជាមួយទិន្នន័យបង្រៀនរបស់អ្នក ហើយបង្ហាញលទ្ធផលរបស់វា៖

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    សូមមើលតារាងពិន្ទុរបស់ម៉ូដែលអ្នក។ វាមិនអាក្រក់ទេ បើគិតថាអ្នកមានទិន្នន័យត្រឹមតែប្រហែល 1000 ជួរដេក៖

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## ការយល់ដឹងកាន់តែច្បាស់តាមរយៈ confusion matrix

ទោះបីជាអ្នកអាចទទួលបានរបាយការណ៍តារាងពិន្ទុ [terms](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) ដោយបង្ហាញធាតុខាងលើក៏ដោយ អ្នកប្រហែលជាអាចយល់ម៉ូដែលរបស់អ្នកបានកាន់តែងាយស្រួល ដោយប្រើ [confusion matrix](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) ដើម្បីជួយឱ្យយើងយល់ថាម៉ូដែលដំណើរការបានល្អកម្រិតណា។

> 🎓 «[confusion matrix](https://wikipedia.org/wiki/Confusion_matrix)' (ឬ «តារាងកំហុស») គឺជាតារាងបង្ហាញលទ្ធផលវិជ្ជមាន និងអវិជ្ជមានពិត និងមិនពិតរបស់ម៉ូដែល ដើម្បីវាស់ស្ទង់ភាពត្រឹមត្រូវនៃការទស្សន៍ទាយ។

1. ដើម្បីប្រើ confusion metrics សូមហៅ `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    សូមមើល confusion matrix របស់ម៉ូដែលអ្នក៖

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

នៅក្នុង Scikit-learn ជួរដេករបស់ confusion matrix (អ័ក្ស 0) ជាស្លាកពិត ហើយជួរឈរ (អ័ក្ស 1) ជាស្លាកដែលបានទស្សន៍ទាយ។

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

តើមានអ្វីកើតឡើងនៅទីនេះ? ឧបមាថាម៉ូដែលរបស់យើងត្រូវបានស្នើឱ្យចាត់ថ្នាក់ល្ពៅទៅក្នុងប្រភេទគោលពីរពីរ គឺប្រភេទ «ពណ៌ស» និង «មិនមែនពណ៌ស»។

- ប្រសិនបើម៉ូដែលរបស់អ្នកទស្សន៍ទាយថាល្ពៅមិនមែនពណ៌ស ហើយតាមការពិតវាជាកម្មសិទ្ធិរបស់ប្រភេទ «មិនមែនពណ៌ស» យើងហៅវាថា អវិជ្ជមានពិត ដែលបង្ហាញដោយលេខនៅជ្រុងខាងលើឆ្វេង។
- ប្រសិនបើម៉ូដែលរបស់អ្នកទស្សន៍ទាយថាល្ពៅពណ៌ស ប៉ុន្តែតាមការពិតវាជាកម្មសិទ្ធិរបស់ប្រភេទ «មិនមែនពណ៌ស» យើងហៅវាថា អវិជ្ជមានមិនពិត ដែលបង្ហាញដោយលេខនៅជ្រុងខាងក្រោមឆ្វេង។ 
- ប្រសិនបើម៉ូដែលរបស់អ្នកទស្សន៍ទាយថាល្ពៅមិនមែនពណ៌ស ប៉ុន្តែតាមការពិតវាជាកម្មសិទ្ធិរបស់ប្រភេទ «ពណ៌ស» យើងហៅវាថា វិជ្ជមានមិនពិត ដែលបង្ហាញដោយលេខនៅជ្រុងខាងលើស្ដាំ។ 
- ប្រសិនបើម៉ូដែលរបស់អ្នកទស្សន៍ទាយថាល្ពៅពណ៌ស ហើយតាមការពិតវាជាកម្មសិទ្ធិរបស់ប្រភេទ «ពណ៌ស» យើងហៅវាថា វិជ្ជមានពិត ដែលបង្ហាញដោយលេខនៅជ្រុងខាងក្រោមស្ដាំ។

ដូចដែលអ្នកប្រហែលជាបានទាយរួចមកហើយ គួរតែមានចំនួនវិជ្ជមានពិត និងអវិជ្ជមានពិតច្រើន ហើយមានចំនួនវិជ្ជមានមិនពិត និងអវិជ្ជមានមិនពិតតិច ដែលបង្ហាញថាម៉ូដែលដំណើរការបានល្អជាង។

តើ confusion matrix ទាក់ទងនឹង precision និង recall យ៉ាងដូចម្ដេច? សូមចងចាំថា របាយការណ៍ចាត់ថ្នាក់ដែលបានបង្ហាញខាងលើបង្ហាញ precision (0.85) និង recall (0.67).

Precision = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Recall = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ សំណួរ៖ យោងតាមម៉ាទ្រីសច្រឡំ តើម៉ូដែលដំណើរការយ៉ាងដូចម្តេច? ចម្លើយ៖ មិនអាក្រក់ទេ; មានតម្លៃអវិជ្ជមានពិតច្រើន ប៉ុន្តែក៏មានតម្លៃអវិជ្ជមានក្លែងក្លាយមួយចំនួនដែរ។ 

តោះពិនិត្យឡើងវិញនូវពាក្យដែលយើងបានឃើញពីមុន ដោយមានជំនួយពីការផ្គូផ្គងរបស់ម៉ាទ្រីសច្រឡំរវាង TP/TN និង FP/FN៖

🎓 ភាពជាក់លាក់៖ TP/(TP + FP) សមាមាត្រនៃធាតុដែលពាក់ព័ន្ធ ក្នុងចំណោមធាតុដែលបានទាញយក (ឧ. ស្លាកណាខ្លះត្រូវបានដាក់ស្លាកបានត្រឹមត្រូវ)

🎓 ភាពគ្របដណ្តប់៖ TP/(TP + FN) សមាមាត្រនៃធាតុដែលពាក់ព័ន្ធដែលបានទាញយក មិនថាដាក់ស្លាកបានត្រឹមត្រូវឬអត់ទេ

🎓 ពិន្ទុ f1៖ (2 * ភាពជាក់លាក់ * ភាពគ្របដណ្តប់)/(ភាពជាក់លាក់ + ភាពគ្របដណ្តប់) មធ្យមភាគមានទម្ងន់នៃភាពជាក់លាក់ និងភាពគ្របដណ្តប់ ដែលល្អបំផុតគឺ 1 និងអាក្រក់បំផុតគឺ 0

🎓 ចំនួនគាំទ្រ៖ ចំនួនដងដែលស្លាកនីមួយៗត្រូវបានទាញយក

🎓 ភាពត្រឹមត្រូវ៖ (TP + TN)/(TP + TN + FP + FN) ភាគរយនៃស្លាកដែលបានទស្សន៍ទាយយ៉ាងត្រឹមត្រូវសម្រាប់គំរូមួយ។

🎓 មធ្យមម៉ាក្រូ៖ ការគណនាមធ្យមភាគដោយមិនប្រើទម្ងន់នៃរង្វាស់សម្រាប់ស្លាកនីមួយៗ ដោយមិនគិតពីអតុល្យភាពនៃស្លាក។

🎓 មធ្យមមានទម្ងន់៖ ការគណនាមធ្យមភាគនៃរង្វាស់សម្រាប់ស្លាកនីមួយៗ ដោយគិតគូរពីអតុល្យភាពនៃស្លាក តាមរយៈការផ្តល់ទម្ងន់ដោយផ្អែកលើចំនួនគាំទ្ររបស់វា (ចំនួនធាតុពិតសម្រាប់ស្លាកនីមួយៗ).

✅ តើអ្នកអាចគិតបានទេថា អ្នកគួរតាមដានរង្វាស់មួយណា ប្រសិនបើអ្នកចង់ឱ្យម៉ូដែលរបស់អ្នកកាត់បន្ថយចំនួនតម្លៃអវិជ្ជមានក្លែងក្លាយ?

## បង្ហាញខ្សែកោង ROC របស់ម៉ូដែលនេះ

[![រៀនម៉ាស៊ីនសម្រាប់អ្នកចាប់ផ្តើមដំបូង - វិភាគដំណើរការរបស់ Logistic Regression ដោយប្រើខ្សែកោង ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 ចុចលើរូបភាពខាងលើ ដើម្បីមើលវីដេអូសង្ខេបខ្លីអំពីខ្សែកោង ROC

តោះបង្កើតការបង្ហាញទិន្នន័យមួយទៀត ដើម្បីមើលខ្សែកោងដែលគេហៅថា «ROC»៖

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

ដោយប្រើ Matplotlib សូមគូរខ្សែកោងរបស់ម៉ូដែល [លក្ខណៈប្រតិបត្តិការរបស់អ្នកទទួល](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) ឬ ROC។ ជារឿយៗ គេប្រើខ្សែកោង ROC ដើម្បីមើលលទ្ធផលរបស់កម្មវិធីចាត់ថ្នាក់ ដោយប្រៀបធៀបតម្លៃវិជ្ជមានពិត និងតម្លៃវិជ្ជមានក្លែងក្លាយ។ «ខ្សែកោង ROC ជាទូទៅបង្ហាញអត្រាវិជ្ជមានពិតនៅលើអ័ក្ស Y និងអត្រាវិជ្ជមានក្លែងក្លាយនៅលើអ័ក្ស X»។ ដូច្នេះ ភាពចោតនៃខ្សែកោង និងចន្លោះរវាងបន្ទាត់កណ្ដាលនិងខ្សែកោងគឺសំខាន់៖ អ្នកចង់បានខ្សែកោងដែលឡើងខ្ពស់យ៉ាងរហ័ស ហើយឆ្លងផុតបន្ទាត់។ ក្នុងករណីរបស់យើង ដំបូងមានតម្លៃវិជ្ជមានក្លែងក្លាយ បន្ទាប់មកខ្សែកោងឡើងខ្ពស់ និងឆ្លងផុតបន្ទាត់បានល្អ៖

![ROC](../../../../translated_images/km/ROC_2.777f20cdfc4988ca.webp)

ចុងក្រោយ ប្រើ [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) របស់ Scikit-learn ដើម្បីគណនា «ផ្ទៃក្រោមខ្សែកោង» ពិតប្រាកដ (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
លទ្ធផលគឺ `0.9749908725812341`. ដោយសារ AUC មានចន្លោះពី 0 ដល់ 1 អ្នកចង់បានពិន្ទុខ្ពស់ ព្រោះម៉ូដែលដែលទស្សន៍ទាយបានត្រឹមត្រូវ 100% នឹងមាន AUC ស្មើនឹង 1; ក្នុងករណីនេះ ម៉ូដែលនេះ _ល្អគួរសម_. 

ក្នុងមេរៀននាពេលអនាគតអំពីការចាត់ថ្នាក់ អ្នកនឹងរៀនពីរបៀបធ្វើម្តងហើយម្តងទៀត ដើម្បីកែលម្អពិន្ទុរបស់ម៉ូដែល។ ប៉ុន្តែសម្រាប់ពេលនេះ សូមអបអរសាទរ! អ្នកបានបញ្ចប់មេរៀនទាំងនេះអំពីការតំរែតំរង់ហើយ!

---
## 🚀 បញ្ហាប្រឈម

នៅមានចំណុចជាច្រើនទៀតដែលត្រូវស្វែងយល់អំពី logistic regression! ប៉ុន្តែវិធីរៀនដ៏ល្អបំផុតគឺការសាកល្បង។ ស្វែងរកសំណុំទិន្នន័យដែលសមស្របនឹងការវិភាគប្រភេទនេះ ហើយបង្កើតម៉ូដែលដោយប្រើវា។ តើអ្នកបានរៀនអ្វីខ្លះ? គន្លឹះ៖ សាកល្បងប្រើ [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) ដើម្បីស្វែងរកសំណុំទិន្នន័យគួរឱ្យចាប់អារម្មណ៍។

## [កម្រងសំណួរក្រោយមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## ពិនិត្យឡើងវិញ និងសិក្សាដោយខ្លួនឯង

អានទំព័រដំបូងៗនៃ [ឯកសារស្រាវជ្រាវនេះពីសាកលវិទ្យាល័យ Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) អំពីការប្រើប្រាស់ជាក់ស្តែងមួយចំនួននៃ logistic regression។ សូមគិតអំពីកិច្ចការដែលសមស្របជាងសម្រាប់ប្រភេទនៃការតំរែតំរង់មួយ ឬមួយទៀត ក្នុងចំណោមប្រភេទដែលយើងបានសិក្សារហូតមកដល់ពេលនេះ។ តើមួយណានឹងមានប្រសិទ្ធភាពបំផុត?

## កិច្ចការដែលត្រូវធ្វើ 

[សាកល្បងមេរៀនអំពីការតំរែតំរង់នេះម្ដងទៀត](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->