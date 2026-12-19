# 菜式分類器 2

在這第二堂分類課中，你將探索更多分類數值資料的方法。你亦會了解選擇某個分類器而非另一個所帶來的影響。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### 先備條件

我們假設你已完成之前的課程，並在你的 `data` 資料夾中有一個已清理的資料集，名為 _已清理的_cuisines.csv_ ，位於這個四課程資料夾的根目錄。

### 準備工作

我們已將你的 _notebook.ipynb_ 檔案載入已清理的資料集，並將資料分成 X 和 y 資料框，準備好進行模型建構。

## 分類地圖

之前，你學習了使用 Microsoft 備忘單分類資料時的各種選項。Scikit-learn 提供了類似但更詳細的備忘單，可以進一步協助你縮小估算器的選擇範圍 (分類器的另一種稱呼):

![Scikit-learn 的 ML 地圖](../../../../translated_images/zh-MO/map.e963a6a51349425a.webp)
> 提示： [在線上查看這張地圖](https://scikit-learn.org/stable/tutorial/machine_learning_map/) 並沿着路徑點擊，以閱讀相關文件。

### 計劃

當你清楚掌握資料後，這張地圖便非常有用，因為你可以沿着路徑「走」向一個決定：

- 我們有 >50 個樣本
- 我們想預測一個類別
- 我們有已標記的資料
- 我們有少於 100K 個樣本
- ✨ 我們可以選用 Linear SVC
- 如果效果不理想，由於我們有數值資料，
    - 我們可以試試 ✨ KNeighbors Classifier 
      - 如果效果仍不理想，試試 ✨ SVC 和 ✨ Ensemble Classifiers

這是一條非常有用的探索路徑。

## 練習 - 分割資料

沿着這條路徑，我們應先匯入一些要使用的程式庫。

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

1. 分割訓練資料和測試資料：

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

不要對測試集重新取樣，讓它只包含原始食譜，並保留其自然的類別分佈。SMOTE 必須在分割後只對訓練資料執行，以避免評估時出現資料洩漏。以下結果僅供參考；分數可能會因程式庫版本和分類器的隨機性而有所不同。

## Linear SVC 分類器

支援向量聚類 (SVC) 是 ML 技術中支援向量機系列的一個分支 (以下會進一步介紹)。在這個方法中，你可以選擇一種「核心」來決定如何聚類標籤。「C」參數指的是「正則化」，用來調節參數的影響。核心可以是 [幾種選項之一](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)；此處我們將它設為「linear」，以確保使用線性 SVC。Probability 預設為「false」；此處我們將它設為「true」，以取得機率估算值。我們將 random state 設為「0」，以隨機打亂資料並取得機率。

### 練習 - 套用線性 SVC

首先建立一個分類器陣列。測試時，你會逐步將分類器加入這個陣列。 

1. 先從 Linear SVC 開始：

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. 使用 Linear SVC 訓練模型，並列印報告：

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

K-Neighbors 屬於 ML 方法的「neighbors」系列，可用於監督式和非監督式學習。在這個方法中，會建立預先指定數目的點，並在這些點周圍收集資料，從而預測資料的通用標籤。

### 練習 - 套用 K-Neighbors 分類器

上一個分類器效果不錯，亦能很好地處理資料，但準確度或許還可以更高。試試 K-Neighbors 分類器。

1. 在分類器陣列中加入一行 (在 Linear SVC 項目後加上逗號):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    結果稍差一些：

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

    ✅ 了解 [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## 支援向量分類器

支援向量分類器屬於 [支援向量機](https://wikipedia.org/wiki/Support-vector_machine) 這個 ML 方法系列，可用於分類和迴歸任務。SVM 會「將訓練範例映射至空間中的點」，以最大化兩個類別之間的距離。之後的資料會映射至這個空間，從而預測其類別。

### 練習 - 套用支援向量分類器

我們試試使用支援向量分類器，看看能否提高準確度。

1. 在 K-Neighbors 項目後加上逗號，然後加入以下一行：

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

    ✅ 了解 [支援向量](https://scikit-learn.org/stable/modules/svm.html#svm)

## 集成分類器

儘管之前的測試結果相當不錯，我們還是沿着路徑走到最後。試試一些「集成分類器」，特別是 Random Forest 和 AdaBoost：

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

結果讓我們能在相同的原始測試食譜上比較 Random Forest 和 AdaBoost：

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

✅ 了解 [集成分類器](https://scikit-learn.org/stable/modules/ensemble.html)

這種機器學習方法會「結合多個基礎估算器的預測」，以提升模型的質素。在這個例子中，我們使用了 Random Trees 和 AdaBoost。 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)是一種平均法，會建立一片由「決策樹」組成的「森林」，並加入隨機性以避免過度擬合。 n_estimators 參數設定為樹的數目。

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) 會先對資料集擬合一個分類器，再將該分類器的副本擬合至同一資料集。它會着重處理被錯誤分類項目的權重，並調整下一個分類器的擬合，以修正錯誤。

---

## 🚀挑戰

這些技術各自都有大量可調整的參數。研究每種技術的預設參數，並思考調整這些參數會如何影響模型的質素。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## 複習及自學

這些課程中有不少術語，請花一點時間複習 [這份清單](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) 中的實用術語!

## 作業 

[參數調整](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->