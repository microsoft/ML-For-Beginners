# 美食分类器 2

在第二节分类课程中，你将探索更多对数值数据进行分类的方法。你还将了解选择一种分类器而非另一种分类器会带来的影响。

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### 先决条件

我们假设你已完成前面的课程，并且在以下位置有一个清理好的数据集： `data` 名为 _cleaned_cuisines.csv_ 位于这 4 节课程文件夹的根目录中。

### 准备

我们已将你的 _notebook.ipynb_ 文件加载了清理好的数据集，并将其划分为 X 和 y 两个数据框，已准备好用于模型构建过程。

## 分类地图

之前，你了解了使用 Microsoft 的速查表对数据进行分类时可选的各种方案。Scikit-learn 提供了类似但更细致的速查表，可进一步帮助你缩小估算器的选择范围 (分类器的另一种说法):

![Scikit-learn 的机器学习地图](../../../../translated_images/zh-CN/map.e963a6a51349425a.webp)
> 提示： [在线查看此地图](https://scikit-learn.org/stable/tutorial/machine_learning_map/) 并沿着路径点击以阅读文档。

### 计划

一旦你清楚地了解自己的数据，这张地图就会非常有用，因为你可以沿着路径“前行”，做出选择：

- 我们有 >50 个样本
- 我们想预测一个类别
- 我们有带标签的数据
- 我们的样本少于 100K
- ✨ 我们可以选择线性 SVC
- 如果效果不好，由于我们有数值数据
    - 我们可以尝试 ✨ K 近邻分类器 
      - 如果效果不好，可以尝试 ✨ SVC 和 ✨ 集成分类器

这是一条非常有用的参考路径。

## 练习 - 拆分数据

按照这条路径，我们应先导入一些要使用的库。

1. 导入所需的库：

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. 拆分训练数据和测试数据：

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

保持测试集不进行重采样，使其仅包含原始食谱，并保留其自然类别分布。为避免评估信息泄漏，SMOTE 必须在拆分之后仅对训练数据运行。以下结果仅为示例；分数可能因库版本和分类器的随机性而异。

## 线性 SVC 分类器

支持向量聚类 (SVC) 属于支持向量机这一机器学习技术家族 (下文将详细介绍)。在这种方法中，你可以选择一个“核”来决定如何对标签进行聚类。“C”参数指的是“正则化”，用于调节参数的影响。核可以是 [几种](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)；这里我们将其设为“linear”，以确保使用线性 SVC。概率选项默认为“false”；这里我们将其设为“true”，以获取概率估计值。我们将随机状态设为“0”，以打乱数据并获得概率值。

### 练习 - 应用线性 SVC

首先创建一个分类器数组。随着测试的进行，你会逐步向这个数组中添加内容。 

1. 先从线性 SVC 开始：

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. 使用线性 SVC 训练模型并打印报告：

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    结果相当不错：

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

## K 近邻分类器

K 近邻属于机器学习方法中的“邻居”家族，可用于监督学习和无监督学习。在这种方法中，会预先确定一定数量的点，并围绕这些点收集数据，从而预测数据的通用标签。

### 练习 - 应用 K 近邻分类器

前一个分类器表现不错，也很好地处理了数据，但准确率或许还能提高。试试 K 近邻分类器。

1. 在分类器数组中添加一行 (在线性 SVC 项后添加一个逗号):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    结果稍差一些：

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

    ✅ 了解 [K 近邻](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## 支持向量分类器

支持向量分类器属于 [支持向量机](https://wikipedia.org/wiki/Support-vector_machine) 这一机器学习方法家族，用于分类和回归任务。SVM 会“将训练示例映射为空间中的点”，以最大化两个类别之间的距离。后续数据也会映射到这个空间中，以便预测其类别。

### 练习 - 应用支持向量分类器

我们来试试支持向量分类器，看看准确率能否再提高一些。

1. 在 K 近邻项后添加一个逗号，然后添加这一行：

    ```python
    'SVC': SVC(),
    ```

    结果相当不错!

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

    ✅ 了解 [支持向量](https://scikit-learn.org/stable/modules/svm.html#svm)

## 集成分类器

尽管上一次测试的结果相当不错，我们还是沿着这条路径走到最后。来试试一些“集成分类器”，具体来说是随机森林和 AdaBoost：

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

这些结果让我们可以在相同的原始测试食谱上比较随机森林和 AdaBoost：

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

✅ 了解 [集成分类器](https://scikit-learn.org/stable/modules/ensemble.html)

这种机器学习方法“结合多个基础估算器的预测结果”，以提高模型质量。在我们的示例中，我们使用了随机树和 AdaBoost。 

- [随机森林](https://scikit-learn.org/stable/modules/ensemble.html#forest)是一种平均方法，通过构建包含随机性的“决策树”“森林”来避免过拟合。 n_estimators 参数设为树的数量。

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) 会先在数据集上拟合一个分类器，然后在同一数据集上拟合该分类器的多个副本。它会重点关注被错误分类项的权重，并调整拟合结果，让下一个分类器进行纠正。

---

## 🚀挑战

这些技术都有大量可调整的参数。研究每种技术的默认参数，并思考调整这些参数会对模型质量产生什么影响。

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## 复习与自学

这些课程中有很多术语，花一点时间复习一下 [这份列表](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) 中的实用术语!

## 作业 

[参数探索](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->