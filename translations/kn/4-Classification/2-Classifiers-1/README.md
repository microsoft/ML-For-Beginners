# ತಿನಿಸುಗಳ ವರ್ಗೀಕರಣಕಾರರು 1

ಈ ಪಾಠದಲ್ಲಿ, ಪಾಕಪದ್ಧತಿಗಳ ಕುರಿತಾದ ಸ್ವಚ್ಛಗೊಳಿಸಿದ, ಅಸಮತೋಲಿತ ದತ್ತಾಂಶದಿಂದ ತುಂಬಿರುವ, ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ ನೀವು ಉಳಿಸಿದ ದತ್ತಸಂಚಯವನ್ನು ಬಳಸುತ್ತೀರಿ.

ಈ ದತ್ತಸಂಚಯವನ್ನು ವಿವಿಧ ವರ್ಗೀಕರಣಕಾರರೊಂದಿಗೆ ಬಳಸಿ _ಪದಾರ್ಥಗಳ ಗುಂಪಿನ ಆಧಾರದ ಮೇಲೆ ನಿರ್ದಿಷ್ಟ ರಾಷ್ಟ್ರದ ಪಾಕಪದ್ಧತಿಯನ್ನು ಊಹಿಸುತ್ತೀರಿ_. ಹೀಗೆ ಮಾಡುವಾಗ, ವರ್ಗೀಕರಣ ಕಾರ್ಯಗಳಿಗಾಗಿ ಅಲ್ಗಾರಿದಮ್‌ಗಳನ್ನು ಬಳಸಬಹುದಾದ ಕೆಲವು ವಿಧಾನಗಳ ಬಗ್ಗೆ ಇನ್ನಷ್ಟು ತಿಳಿದುಕೊಳ್ಳುತ್ತೀರಿ.

## [ಪೂರ್ವ-ಉಪನ್ಯಾಸ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# ತಯಾರಿ

ನೀವು ಪೂರ್ಣಗೊಳಿಸಿದ್ದೀರಿ ಎಂದು ಭಾವಿಸಿ [ಪಾಠ 1](../1-Introduction/README.md), _ಶುದ್ಧೀಕರಿಸಿದ_cuisines.csv_ ಫೈಲ್ ಈ ಪಾಠಗಳ ನಾಲ್ಕು `/data` ಫೋಲ್ಡರ್‌ಗಳ ಮೂಲ ಡೈರೆಕ್ಟರಿಯಲ್ಲಿ ಇದೆಯೇ ಎಂದು ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಿ.

## ಅಭ್ಯಾಸ - ರಾಷ್ಟ್ರದ ಪಾಕಪದ್ಧತಿಯನ್ನು ಊಹಿಸಿ

1. ಈ ಪಾಠದ _notebook.ipynb_ ಫೋಲ್ಡರ್‌ನಲ್ಲಿ ಕೆಲಸ ಮಾಡುತ್ತಾ, Pandas ಲೈಬ್ರರಿಯೊಂದಿಗೆ ಆ ಫೈಲ್ ಅನ್ನು ಆಮದುಮಾಡಿ:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    ದತ್ತಾಂಶವು ಹೀಗಿದೆ:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. ಈಗ, ಇನ್ನೂ ಕೆಲವು ಲೈಬ್ರರಿಗಳನ್ನು ಆಮದುಮಾಡಿ:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. ತರಬೇತಿಗಾಗಿ X ಮತ್ತು y ಅಕ್ಷಗಳನ್ನು ಎರಡು ಡೇಟಾಫ್ರೇಮ್‌ಗಳಾಗಿ ವಿಭಜಿಸಿ. `cuisine` ಲೇಬಲ್‌ಗಳ ಡೇಟಾಫ್ರೇಮ್ ಆಗಿರಬಹುದು:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    ಇದು ಹೀಗಿರುತ್ತದೆ:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. ಆ `Unnamed: 0` ಕಾಲಮ್ ಮತ್ತು `cuisine` ಕಾಲಮ್ ಅನ್ನು ತೆಗೆದುಹಾಕಿ, ಇದಕ್ಕೆ `drop()`ಎಂದು ಹೆಸರಿಸಿ. ಉಳಿದ ದತ್ತಾಂಶವನ್ನು ತರಬೇತಿಗೆ ಬಳಸಬಹುದಾದ ವೈಶಿಷ್ಟ್ಯಗಳಾಗಿ ಉಳಿಸಿ:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    ನಿಮ್ಮ ವೈಶಿಷ್ಟ್ಯಗಳು ಹೀಗಿವೆ:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

ಈಗ ನಿಮ್ಮ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಲು ನೀವು ಸಿದ್ಧರಾಗಿದ್ದೀರಿ!

## ನಿಮ್ಮ ವರ್ಗೀಕರಣಕಾರರನ್ನು ಆಯ್ಕೆಮಾಡುವುದು

ಈಗ ನಿಮ್ಮ ದತ್ತಾಂಶ ಸ್ವಚ್ಛವಾಗಿದೆ ಮತ್ತು ತರಬೇತಿಗೆ ಸಿದ್ಧವಾಗಿದೆ; ಈ ಕೆಲಸಕ್ಕಾಗಿ ಯಾವ ಅಲ್ಗಾರಿದಮ್ ಬಳಸಬೇಕೆಂದು ನೀವು ನಿರ್ಧರಿಸಬೇಕು. 

Scikit-learn ವರ್ಗೀಕರಣವನ್ನು ಮೇಲ್ವಿಚಾರಿತ ಕಲಿಕೆಯ ಅಡಿಯಲ್ಲಿ ವರ್ಗೀಕರಿಸುತ್ತದೆ; ಆ ವಿಭಾಗದಲ್ಲಿ ವರ್ಗೀಕರಿಸಲು ಹಲವು ವಿಧಾನಗಳಿವೆ. [ವೈವಿಧ್ಯ](https://scikit-learn.org/stable/supervised_learning.html) ಮೊದಲ ನೋಟಕ್ಕೆ ಬಹಳ ಗೊಂದಲಮಯವಾಗಿದೆ. ಕೆಳಗಿನ ವಿಧಾನಗಳೆಲ್ಲವೂ ವರ್ಗೀಕರಣ ತಂತ್ರಗಳನ್ನು ಒಳಗೊಂಡಿವೆ:

- ರೇಖೀಯ ಮಾದರಿಗಳು
- ಬೆಂಬಲ ವೆಕ್ಟರ್ ಯಂತ್ರಗಳು
- ಸ್ಟೋಕಾಸ್ಟಿಕ್ ಗ್ರೇಡಿಯಂಟ್ ಡಿಸೆಂಟ್
- ಅತ್ಯಂತ ಸಮೀಪದ ನೆರೆಹೊರೆಯವರು
- ಗಾಸಿಯನ್ ಪ್ರಕ್ರಿಯೆಗಳು
- ನಿರ್ಧಾರ ವೃಕ್ಷಗಳು
- ಸಮೂಹ ವಿಧಾನಗಳು (ಮತದಾನ ವರ್ಗೀಕರಣಕಾರ)
- ಬಹುವರ್ಗ ಮತ್ತು ಬಹುಔಟ್‌ಪುಟ್ ಅಲ್ಗಾರಿದಮ್‌ಗಳು (ಬಹುವರ್ಗ ಮತ್ತು ಬಹುಲೇಬಲ್ ವರ್ಗೀಕರಣ, ಬಹುವರ್ಗ-ಬಹುಔಟ್‌ಪುಟ್ ವರ್ಗೀಕರಣ)

> ನೀವು [ದತ್ತಾಂಶವನ್ನು ವರ್ಗೀಕರಿಸಲು ನರಜಾಲಗಳನ್ನು](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)ಸಹ ಬಳಸಬಹುದು, ಆದರೆ ಈ ಪಾಠದ ವ್ಯಾಪ್ತಿಗೆ ಅದು ಸೇರದು.

### ಯಾವ ವರ್ಗೀಕರಣಕಾರರನ್ನು ಆಯ್ಕೆ ಮಾಡಬೇಕು?

ಹಾಗಾದರೆ, ಯಾವ ವರ್ಗೀಕರಣಕಾರರನ್ನು ಆಯ್ಕೆ ಮಾಡಬೇಕು? ಹಲವಾರು ವರ್ಗೀಕರಣಕಾರಗಳನ್ನು ಪ್ರಯೋಗಿಸಿ ಉತ್ತಮ ಫಲಿತಾಂಶ ಹುಡುಕುವುದು ಪರೀಕ್ಷಿಸುವ ಒಂದು ವಿಧಾನ. Scikit-learn, ರಚಿಸಿದ ದತ್ತಸಂಚಯದಲ್ಲಿ [ಪಕ್ಕಪಕ್ಕದ ಹೋಲಿಕೆಯನ್ನು](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) ನೀಡುತ್ತದೆ. ಇದು KNeighbors, SVCಯ ಎರಡು ವಿಧಾನಗಳು, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB ಮತ್ತು QuadraticDiscrinationAnalysis ಅನ್ನು ಹೋಲಿಸಿ, ಫಲಿತಾಂಶಗಳನ್ನು ದೃಶ್ಯೀಕರಿಸಿ ತೋರಿಸುತ್ತದೆ: 

![ವರ್ಗೀಕರಣಕಾರಗಳ ಹೋಲಿಕೆ](../../../../translated_images/kn/comparison.edfab56193a85e7f.webp)
> Scikit-learn ದಸ್ತಾವೇಜುಗಳಿಂದ ರಚಿಸಲಾದ ಚಿತ್ರಗಳು

> AutoML ಈ ಹೋಲಿಕೆಗಳನ್ನು ಕ್ಲೌಡ್‌ನಲ್ಲಿ ನಡೆಸುವ ಮೂಲಕ ಸಮಸ್ಯೆಯನ್ನು ಸುಲಭವಾಗಿ ಪರಿಹರಿಸುತ್ತದೆ; ನಿಮ್ಮ ದತ್ತಾಂಶಕ್ಕೆ ಸೂಕ್ತವಾದ ಅಲ್ಗಾರಿದಮ್ ಅನ್ನು ಆಯ್ಕೆಮಾಡಲು ಇದು ನಿಮಗೆ ಅವಕಾಶ ನೀಡುತ್ತದೆ. ಇದನ್ನು [ಇಲ್ಲಿ](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### ಉತ್ತಮ ವಿಧಾನ

ಆದರೆ, ಯಾದೃಚ್ಛಿಕವಾಗಿ ಊಹಿಸುವುದಕ್ಕಿಂತ ಉತ್ತಮವಾದ ವಿಧಾನವೆಂದರೆ, ಡೌನ್‌ಲೋಡ್ ಮಾಡಬಹುದಾದ ಈ [ML ಚೀಟ್ ಶೀಟ್‌ನಲ್ಲಿರುವ](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)ಆಲೋಚನೆಗಳನ್ನು ಅನುಸರಿಸುವುದು. ಇಲ್ಲಿ, ನಮ್ಮ ಬಹುವರ್ಗದ ಸಮಸ್ಯೆಗೆ ಕೆಲವು ಆಯ್ಕೆಗಳಿವೆ ಎಂದು ತಿಳಿಯುತ್ತದೆ:

![ಬಹುವರ್ಗದ ಸಮಸ್ಯೆಗಳಿಗಾಗಿ ಚೀಟ್‌ಶೀಟ್](../../../../translated_images/kn/cheatsheet.07a475ea444d2223.webp)
> ಬಹುವರ್ಗ ವರ್ಗೀಕರಣದ ಆಯ್ಕೆಗಳನ್ನು ವಿವರಿಸುವ Microsoft‌ನ ಅಲ್ಗಾರಿದಮ್ ಚೀಟ್ ಶೀಟ್‌ನ ಒಂದು ವಿಭಾಗ

✅ ಈ ಚೀಟ್ ಶೀಟ್ ಅನ್ನು ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ, ಮುದ್ರಿಸಿ, ನಿಮ್ಮ ಗೋಡೆಗೆ ತೂಗುಹಾಕಿ!

### ತರ್ಕಬದ್ಧ ವಿಶ್ಲೇಷಣೆ

ನಮಗಿರುವ ಮಿತಿಗಳನ್ನು ಗಮನದಲ್ಲಿಟ್ಟುಕೊಂಡು, ವಿಭಿನ್ನ ವಿಧಾನಗಳನ್ನು ತಾರ್ಕಿಕವಾಗಿ ಪರಿಶೀಲಿಸಬಹುದೇ ಎಂದು ನೋಡೋಣ:

- **ನರಜಾಲಗಳು ತುಂಬಾ ಭಾರವಾದವು**. ನಮ್ಮ ದತ್ತಸಂಚಯ ಸ್ವಚ್ಛವಾಗಿದ್ದರೂ ಕನಿಷ್ಠ ಪ್ರಮಾಣದಲ್ಲಿದೆ; ಜೊತೆಗೆ ನೋಟ್‌ಬುಕ್‌ಗಳ ಮೂಲಕ ಸ್ಥಳೀಯವಾಗಿ ತರಬೇತಿ ನೀಡುತ್ತಿದ್ದೇವೆ. ಆದ್ದರಿಂದ ಈ ಕಾರ್ಯಕ್ಕೆ ನರಜಾಲಗಳು ಅತಿಯಾಗಿ ಭಾರವಾಗಿವೆ.
- **ಎರಡು-ವರ್ಗದ ವರ್ಗೀಕರಣಕಾರಕ್ಕೆ ಬಹುವರ್ಗದ ತಂತ್ರ ಬೇಕು**. ಪ್ರತಿ ಪಾಕಪದ್ಧತಿಗೆ ಒಂದರಂತೆ, ಅದನ್ನು ಉಳಿದ ಎಲ್ಲ ಪಾಕಪದ್ಧತಿಗಳ ವಿರುದ್ಧ ಹೋಲಿಸುವ ದ್ವಿಮಾನ ವರ್ಗೀಕರಣಕಾರಕ್ಕೆ one-vs-rest ವಿಧಾನವನ್ನು ಬಳಸಬಹುದು.
- **ನಿರ್ಧಾರ ವೃಕ್ಷ ಅಥವಾ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಕೆಲಸ ಮಾಡಬಹುದು**. ನಿರ್ಧಾರ ವೃಕ್ಷವು ಕೆಲಸ ಮಾಡಬಹುದು; ಅಥವಾ ಬಹುವರ್ಗದ ದತ್ತಾಂಶಕ್ಕೆ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಬಳಸಬಹುದು. 
- **ಬಹುವರ್ಗದ ಬೂಸ್ಟೆಡ್ ನಿರ್ಧಾರ ವೃಕ್ಷಗಳು ಬೇರೆ ಸಮಸ್ಯೆಯನ್ನು ಪರಿಹರಿಸುತ್ತವೆ**. ಬಹುವರ್ಗದ ಬೂಸ್ಟೆಡ್ ನಿರ್ಧಾರ ವೃಕ್ಷವು ಶ್ರೇಯಾಂಕಗಳನ್ನು ನಿರ್ಮಿಸಲು ವಿನ್ಯಾಸಗೊಳಿಸಲಾದ ಕಾರ್ಯಗಳಂತಹ, ನಿಯತಾಂಕೇತರ ಕಾರ್ಯಗಳಿಗೆ ಹೆಚ್ಚು ಸೂಕ್ತವಾಗಿದೆ; ಆದ್ದರಿಂದ ಅದು ನಮಗೆ ಉಪಯುಕ್ತವಲ್ಲ.

### Scikit-learn ಬಳಸುವುದು 

ನಮ್ಮ ದತ್ತಾಂಶವನ್ನು ವಿಶ್ಲೇಷಿಸಲು Scikit-learn ಬಳಸುತ್ತೇವೆ. ಆದರೆ, Scikit-learn‌ನಲ್ಲಿ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಬಳಸಲು ಹಲವು ವಿಧಾನಗಳಿವೆ. ಒದಗಿಸಬೇಕಾದ [ನಿಯತಾಂಕಗಳನ್ನು](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

ನಾವು ಬಹುವರ್ಗದ ತಂತ್ರವೊಂದನ್ನು ಮತ್ತು `solver` ಅನ್ನು ಆಯ್ಕೆಮಾಡಬೇಕು; Scikit-learn‌ಗೆ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ನಿರ್ವಹಿಸಲು ಕೇಳುವಾಗ ಇದು ಅಗತ್ಯ. ಪರಿಹಾರಕವು ಮಾದರಿಯನ್ನು ಹೊಂದಿಸಲು ಬಳಸುವ ಅಲ್ಗಾರಿದಮ್ ಅನ್ನು ನಿರ್ಧರಿಸುತ್ತದೆ. ಈ `multi_class` ನಿಯತಾಂಕವನ್ನು Scikit-learn 1.5ರಲ್ಲಿ ಬಳಕೆಯಿಂದ ತೆಗೆದುಹಾಕಲು ಸೂಚಿಸಲಾಯಿತು ಮತ್ತು ನಂತರ ತೆಗೆದುಹಾಕಲಾಗಿದೆ; ಆದ್ದರಿಂದ ನಾವು `OneVsRestClassifier` one-vs-rest ತಂತ್ರವನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ಆಯ್ಕೆಮಾಡಲು ಇದನ್ನು ಬಳಸುತ್ತೇವೆ.

ದಸ್ತಾವೇಜಿನ ಪ್ರಕಾರ, ಬಹುವರ್ಗದ ಸಂದರ್ಭದಲ್ಲಿ, ತರಬೇತಿ ಅಲ್ಗಾರಿದಮ್:

- **one-vs-rest (OvR) ವಿಧಾನವನ್ನು ಬಳಸುತ್ತದೆ** ಯಾವಾಗ `LogisticRegression` ಅನ್ನು ಇದರಲ್ಲಿ ಸುತ್ತುವರಿಯಲಾಗುತ್ತದೆಯೋ [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). ಇದು ಪ್ರತಿ ವರ್ಗಕ್ಕೂ ಒಂದೊಂದು ದ್ವಿಮಾನ ವರ್ಗೀಕರಣಕಾರಕ್ಕೆ ತರಬೇತಿ ನೀಡುತ್ತದೆ ಮತ್ತು ದ್ವಿಮಾನ ವರ್ಗೀಕರಣಕ್ಕೆ ಮಾತ್ರ ಬೆಂಬಲ ನೀಡುವ `liblinear` ಪರಿಹಾರಕವನ್ನು ಬಳಸಲು ನಮಗೆ ಅವಕಾಶ ನೀಡುತ್ತದೆ.
- **ಬಹುನಾಮೀಯ ಕ್ರಾಸ್-ಎಂಟ್ರಪಿ ನಷ್ಟವನ್ನು ಬಳಸುತ್ತದೆ** ಯಾವಾಗ `LogisticRegression` ಬಹುವರ್ಗ ವರ್ಗೀಕರಣವನ್ನು ಬೆಂಬಲಿಸುವ ಪರಿಹಾರಕದೊಂದಿಗೆ ನೇರವಾಗಿ ಬಳಸಲಾಗುತ್ತದೆಯೋ, ಉದಾಹರಣೆಗೆ `lbfgs`, `sag`, `saga`, ಅಥವಾ `newton-cg`.

> 🎓 ಇಲ್ಲಿನ 'ವಿಧಾನ'ವು 'ovr' (one-vs-rest) ಅಥವಾ 'multinomial' ಆಗಿರಬಹುದು. ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಅನ್ನು ಮೂಲತಃ ದ್ವಿಮಾನ ವರ್ಗೀಕರಣಕ್ಕೆ ಬೆಂಬಲ ನೀಡುವಂತೆ ವಿನ್ಯಾಸಗೊಳಿಸಿರುವುದರಿಂದ, ಈ ವಿಧಾನಗಳು ಬಹುವರ್ಗದ ವರ್ಗೀಕರಣ ಕಾರ್ಯಗಳನ್ನು ಉತ್ತಮವಾಗಿ ನಿರ್ವಹಿಸಲು ನೆರವಾಗುತ್ತವೆ. [ಮೂಲ](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'ಪರಿಹಾರಕ' ಎಂದರೆ "ಆಪ್ಟಿಮೈಸೇಶನ್ ಸಮಸ್ಯೆಯಲ್ಲಿ ಬಳಸಬೇಕಾದ ಅಲ್ಗಾರಿದಮ್" ಎಂದು ವ್ಯಾಖ್ಯಾನಿಸಲಾಗಿದೆ. [ಮೂಲ](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

ವಿಭಿನ್ನ ದತ್ತಾಂಶ ರಚನೆಗಳಿಂದ ಎದುರಾಗುವ ಸವಾಲುಗಳನ್ನು ಪರಿಹಾರಕಗಳು ಹೇಗೆ ನಿರ್ವಹಿಸುತ್ತವೆ ಎಂಬುದನ್ನು ವಿವರಿಸಲು Scikit-learn ಈ ಕೋಷ್ಟಕವನ್ನು ಒದಗಿಸುತ್ತದೆ:

![ಪರಿಹಾರಕಗಳು](../../../../translated_images/kn/solvers.5fc648618529e627.webp)

## ಅಭ್ಯಾಸ - ದತ್ತಾಂಶವನ್ನು ವಿಭಜಿಸಿ

ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ ನೀವು ಇತ್ತೀಚೆಗೆ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಬಗ್ಗೆ ಕಲಿತಿರುವುದರಿಂದ, ಮೊದಲ ತರಬೇತಿ ಪ್ರಯೋಗಕ್ಕೆ ಅದನ್ನೇ ಬಳಸಬಹುದು.
ಇದನ್ನು ಕರೆದು ನಿಮ್ಮ ದತ್ತಾಂಶವನ್ನು ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಗುಂಪುಗಳಾಗಿ ವಿಭಜಿಸಿ `train_test_split()`, ವರ್ಗಗಳ ಅನುಪಾತವನ್ನು ಹಾಗೆಯೇ ಉಳಿಸಿಕೊಂಡು `stratify`. ನಂತರ SMOTE ಅನ್ನು ತರಬೇತಿ ದತ್ತಾಂಶಕ್ಕೆ ಮಾತ್ರ ಅನ್ವಯಿಸಿ:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

ಪರೀಕ್ಷಾ ಸಮೂಹವನ್ನು ಎಂದಿಗೂ ಮರುಮಾದರಿಗೊಳಿಸಬೇಡಿ: ಅದರಲ್ಲಿ ಸಹಜ ವರ್ಗ ವಿತರಣೆಯಿರುವ ಮೂಲ ಪಾಕವಿಧಾನಗಳು ಮಾತ್ರ ಇರಬೇಕು. ವಿಭಜಿಸುವ ಮೊದಲು SMOTE ಅನ್ವಯಿಸಿದರೆ, ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಸಮೂಹಗಳ ನಡುವೆ ಮಾಹಿತಿ ಸೋರಿಕೆಯಾಗುತ್ತದೆ ಮತ್ತು ಮೌಲ್ಯಮಾಪನ ಅಂಕಗಳು ಕೃತಕವಾಗಿ ಹೆಚ್ಚಾಗಬಹುದು.

## ಅಭ್ಯಾಸ - ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಅನ್ವಯಿಸಿ

ನೀವು ಬಹುವರ್ಗದ ಪ್ರಕರಣವನ್ನು ಬಳಸುತ್ತಿರುವುದರಿಂದ, ಯಾವ _ವಿಧಾನವನ್ನು_ ಬಳಸಬೇಕು ಮತ್ತು ಯಾವ _ಪರಿಹಾರಕವನ್ನು_ ಹೊಂದಿಸಬೇಕು ಎಂದು ಆಯ್ಕೆಮಾಡಬೇಕು. LogisticRegression ಅನ್ನು OneVsRestClassifier ಒಳಗೆ ಸುತ್ತಿ, ತರಬೇತಿಗಾಗಿ **liblinear** ಪರಿಹಾರಕವನ್ನು ಬಳಸಿ.

1. ಪರಿಹಾರಕವನ್ನು ಇದಕ್ಕೆ ಹೊಂದಿಸಿ one-vs-rest ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ರಚಿಸಿ `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ ಬೇರೆ ಪರಿಹಾರಕವನ್ನು ಪ್ರಯತ್ನಿಸಿ; ಉದಾಹರಣೆಗೆ `lbfgs`, ಇದನ್ನು ಸಾಮಾನ್ಯವಾಗಿ ಡೀಫಾಲ್ಟ್ ಆಗಿ ಹೊಂದಿಸಲಾಗುತ್ತದೆ

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. ಈ ಮಾದರಿಯ ಕಾರ್ಯವೈಖರಿಯನ್ನು ನೋಡಲು, ಡೇಟಾದ ಒಂದು ಸಾಲನ್ನು ಪರೀಕ್ಷಿಸಿ (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    ಫಲಿತಾಂಶವನ್ನು ಮುದ್ರಿಸಲಾಗಿದೆ:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ ಬೇರೆ ಸಾಲಿನ ಸಂಖ್ಯೆಯನ್ನು ಪ್ರಯತ್ನಿಸಿ ಮತ್ತು ಫಲಿತಾಂಶಗಳನ್ನು ಪರಿಶೀಲಿಸಿ

1. ಇನ್ನಷ್ಟು ಆಳವಾಗಿ ಪರಿಶೀಲಿಸಲು, ಈ ಭವಿಷ್ಯವಾಣಿಯ ನಿಖರತೆಯನ್ನು ಪರಿಶೀಲಿಸಬಹುದು:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    ಫಲಿತಾಂಶ ಮುದ್ರಿಸಲಾಗಿದೆ - ಕೊರಿಯನ್ ಪಾಕಪದ್ಧತಿಯೇ ಇದರ ಅತ್ಯುತ್ತಮ ಊಹೆ, ಉತ್ತಮ ಸಂಭವನೀಯತೆಯೊಂದಿಗೆ:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. ವರ್ಗೀಕರಣ ವರದಿಯನ್ನು ಮುದ್ರಿಸುವ ಮೂಲಕ ಇನ್ನಷ್ಟು ವಿವರಗಳನ್ನು ಪಡೆಯಿರಿ, ರಿಗ್ರೆಷನ್ ಪಾಠಗಳಲ್ಲಿ ಮಾಡಿದಂತೆಯೇ:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | ನಿಖರತೆ | ಮರುಪಡೆಯುವಿಕೆ | F1-ಅಂಕ | ಮಾದರಿ ಸಂಖ್ಯೆ |
    | ------------ | --------- | ------ | -------- | ------- |
    | ಚೈನೀಸ್      | 0.72      | 0.71   | 0.72     | 133     |
    | ಭಾರತೀಯ       | 0.92      | 0.95   | 0.94     | 179     |
    | ಜಪಾನೀಸ್     | 0.62      | 0.68   | 0.65     | 96      |
    | ಕೊರಿಯನ್       | 0.85      | 0.77   | 0.81     | 240     |
    | ಥಾಯ್         | 0.70      | 0.77   | 0.73     | 87      |
    | ನಿಖರತೆ     |           |        | 0.79     | 735     |
    | ಮ್ಯಾಕ್ರೋ ಸರಾಸರಿ    | 0.76      | 0.78   | 0.77     | 735     |
    | ತೂಕಿತ ಸರಾಸರಿ | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 ಸವಾಲು

ಈ ಪಾಠದಲ್ಲಿ, ಪದಾರ್ಥಗಳ ಸರಣಿಯ ಆಧಾರದ ಮೇಲೆ ರಾಷ್ಟ್ರೀಯ ಪಾಕಪದ್ಧತಿಯನ್ನು ಊಹಿಸಬಲ್ಲ ಯಂತ್ರ ಕಲಿಕೆ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಲು ನಿಮ್ಮ ಸ್ವಚ್ಛಗೊಳಿಸಿದ ಡೇಟಾವನ್ನು ಬಳಸಿದ್ದೀರಿ. ಡೇಟಾವನ್ನು ವರ್ಗೀಕರಿಸಲು Scikit-learn ಒದಗಿಸುವ ಹಲವು ಆಯ್ಕೆಗಳನ್ನು ಓದಲು ಸ್ವಲ್ಪ ಸಮಯ ತೆಗೆದುಕೊಳ್ಳಿ. ತೆರೆಮರೆಯಲ್ಲಿ ಏನು ನಡೆಯುತ್ತದೆ ಎಂಬುದನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳಲು 'solver' ಪರಿಕಲ್ಪನೆಯನ್ನು ಇನ್ನಷ್ಟು ಆಳವಾಗಿ ತಿಳಿಯಿರಿ.

## [ಉಪನ್ಯಾಸಾನಂತರದ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## ಪರಿಶೀಲನೆ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್‌ನ ಹಿಂದಿನ ಗಣಿತದ ಬಗ್ಗೆ ಇನ್ನಷ್ಟು ತಿಳಿಯಿರಿ [ಈ ಪಾಠದಲ್ಲಿ](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## ಕಾರ್ಯಯೋಜನೆ 

[solver ಗಳನ್ನು ಅಧ್ಯಯನ ಮಾಡಿ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->