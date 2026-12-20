# Cuisine classifiers 2

在這第二堂分類課程中，你將探索更多分類數值資料的方法，也會了解選擇不同分類器所帶來的影響。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### 先備條件

我們假設你已完成先前的課程，並在你的 `data` 資料夾中有一個名為 _cleaned_cuisines.csv_ 的檔案，位於這個 4 堂課資料夾的根目錄。

### 準備工作

我們已將你的 _notebook.ipynb_ 檔案載入清理過的資料集，並將資料分成 X 和 y 資料框，準備好進行模型建置。

## 分類地圖

先前你學過使用 Microsoft 速查表分類資料時可選擇的各種方法。Scikit-learn 也提供了類似但更詳盡的速查表，能進一步協助你縮小估計器的選擇範圍 (分類器的另一種說法):

![Scikit-learn 的 ML 地圖](../../../../translated_images/zh-TW/map.e963a6a51349425a.webp)
> 提示： [在線上查看這張地圖](https://scikit-learn.org/stable/tutorial/machine_learning_map/) 並沿著路徑點選，即可閱讀說明文件。

### 計畫

一旦清楚掌握資料狀況，這張地圖就非常實用，你可以沿著路徑「走」到某個決策：

- 我們有 >50 個樣本
- 我們想預測一個類別
- 我們有已標記的資料
- 我們的樣本少於 100K 個
- ✨ 我們可以選擇 Linear SVC
- 如果效果不理想，因為我們有數值資料
    - 我們可以試試 ✨ KNeighbors 分類器 
      - 如果效果不理想，試試 ✨ SVC 和 ✨ Ensemble Classifiers

這是一條非常實用的參考路徑。

## 練習－切分資料

按照這條路徑，我們應該先匯入要使用的程式庫。

1. 匯入所需的程式庫：

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. 切分訓練資料和測試資料：

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

不要對測試集重新取樣，讓其中只包含原始食譜，並保留其自然類別分布。為避免評估資料洩漏，SMOTE 必須在切分後僅對訓練資料執行。以下結果僅為範例；分數可能因程式庫版本和分類器的隨機性而有所不同。

## Linear SVC 分類器

支援向量叢集 (SVC) 是機器學習技術中支援向量機家族的一個子類 (以下將進一步介紹)。在這個方法中，你可以選擇「核心函數」來決定如何對標籤進行叢集。「C」參數指的是「正則化」，用來調節參數的影響。核心函數可以是 [多種選項](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)之一；在這裡我們將它設為「linear」，以確保使用線性 SVC。Probability 預設為「false」；在這裡我們將它設為「true」以取得機率估計值。我們將 random state 設為「0」，以隨機打亂資料並取得機率。

### 練習－套用線性 SVC

先建立一個分類器陣列。測試時，你會逐步將分類器加入這個陣列。 

1. 從 Linear SVC 開始：

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. 使用 Linear SVC 訓練模型，並輸出報告：

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    結果相當不錯：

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

## K-Neighbors 分類器

K-Neighbors 屬於「neighbors」機器學習方法家族，可用於監督式和非監督式學習。在這個方法中，會建立預先指定數量的點，並在這些點周圍收集資料，藉此預測資料的概括性標籤。

### 練習－套用 K-Neighbors 分類器

前一個分類器效果不錯，也很適用於這些資料，但也許我們能得到更高的準確度。試試 K-Neighbors 分類器。

1. 在你的分類器陣列中新增一行 (在 Linear SVC 項目後面加上逗號):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    結果稍微差了一些：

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

    ✅ 深入了解 [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## 支援向量分類器

支援向量分類器屬於 [支援向量機](https://wikipedia.org/wiki/Support-vector_machine) 這個機器學習方法家族，可用於分類和迴歸任務。SVM 會「將訓練範例映射到空間中的點」，以最大化兩個類別之間的距離。接著，新的資料也會映射到這個空間中，藉此預測其類別。

### 練習－套用支援向量分類器

我們試試支援向量分類器，看看能否進一步提高準確度。

1. 在 K-Neighbors 項目後面加上逗號，然後新增這一行：

    ```python
    'SVC': SVC(),
    ```

    結果相當不錯!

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

    ✅ 深入了解 [支援向量](https://scikit-learn.org/stable/modules/svm.html#svm)

## 集成分類器

即使前一次測試結果相當不錯，我們還是沿著路徑走到底。試試一些「集成分類器」，特別是 Random Forest 和 AdaBoost：

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

以下結果讓我們能在相同的原始測試食譜上比較 Random Forest 和 AdaBoost：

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

✅ 深入了解 [集成分類器](https://scikit-learn.org/stable/modules/ensemble.html)

這種機器學習方法會「結合多個基礎估計器的預測結果」，以提升模型品質。在這個範例中，我們使用了 Random Trees 和 AdaBoost。 

- [隨機森林](https://scikit-learn.org/stable/modules/ensemble.html#forest)是一種平均法，會建立由「決策樹」組成的「森林」，並加入隨機性以避免過度擬合。 n_estimators 參數設定為樹的數量。

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) 會先將分類器配適到資料集，再將該分類器的副本配適到相同的資料集。它會著重於錯誤分類項目的權重，並調整下一個分類器的配適方式以修正錯誤。

---

## 🚀 挑戰

這些技術都有許多可調整的參數。請研究每種技術的預設參數，並思考調整這些參數會如何影響模型品質。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## 複習與自學

這些課程中有許多專業術語，請花點時間複習 [這份清單](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) 中的實用術語!

## 作業 

[參數探索](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->