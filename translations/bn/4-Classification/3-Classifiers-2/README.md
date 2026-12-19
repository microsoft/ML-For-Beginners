# কুইজিন শ্রেণিবিন্যাসকারী ২

এই দ্বিতীয় শ্রেণিবিন্যাস পাঠে, সংখ্যাসূচক ডেটা শ্রেণিবদ্ধ করার আরও উপায় আপনি অন্বেষণ করবেন। এক শ্রেণিবিন্যাসকারীর বদলে অন্যটি বেছে নেওয়ার পরিণতি সম্পর্কেও জানবেন।

## [পাঠ-পূর্ব কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### পূর্বশর্ত

আমরা ধরে নিচ্ছি যে আপনি আগের পাঠগুলো সম্পন্ন করেছেন এবং আপনার `data` ফোল্ডারে _পরিষ্কার করা_cuisines.csv_ এই ৪-পাঠের ফোল্ডারের মূল ডিরেক্টরিতে আছে।

### প্রস্তুতি

আমরা আপনার _notebook.ipynb_ ফাইলটি লোড করেছি, যাতে পরিষ্কার করা ডেটাসেট রয়েছে এবং সেটিকে X ও y ডেটাফ্রেমে ভাগ করা হয়েছে—মডেল তৈরির প্রক্রিয়ার জন্য প্রস্তুত।

## একটি শ্রেণিবিন্যাস মানচিত্র

আগে, Microsoft-এর চিট শিট ব্যবহার করে ডেটা শ্রেণিবদ্ধ করার সময় আপনার কাছে থাকা বিভিন্ন বিকল্প সম্পর্কে আপনি শিখেছেন। Scikit-learn-এও একই রকম, তবে আরও বিস্তারিত একটি চিট শিট রয়েছে, যা আপনার সম্ভাব্য মডেলগুলো আরও নির্দিষ্ট করতে সাহায্য করতে পারে (শ্রেণিবিন্যাসকারীর আরেকটি নাম):

![Scikit-learn-এর ML মানচিত্র](../../../../translated_images/bn/map.e963a6a51349425a.webp)
> পরামর্শ: [এই মানচিত্রটি অনলাইনে দেখুন](https://scikit-learn.org/stable/tutorial/machine_learning_map/) এবং ডকুমেন্টেশন পড়তে পথ ধরে ক্লিক করুন।

### পরিকল্পনা

আপনার ডেটা সম্পর্কে স্পষ্ট ধারণা থাকলে এই মানচিত্রটি খুবই সহায়ক; সিদ্ধান্তে পৌঁছাতে আপনি এর পথ ধরে এগোতে পারেন:

- আমাদের আছে >৫০টি নমুনা
- আমরা একটি শ্রেণি অনুমান করতে চাই
- আমাদের লেবেলযুক্ত ডেটা আছে
- আমাদের ১ লক্ষের কম নমুনা আছে
- ✨ আমরা একটি Linear SVC বেছে নিতে পারি
- এটি কাজ না করলে, যেহেতু আমাদের সংখ্যাসূচক ডেটা আছে
    - আমরা ✨ KNeighbors Classifier ব্যবহার করে দেখতে পারি 
      - এটি কাজ না করলে, ✨ SVC এবং ✨ Ensemble Classifiers ব্যবহার করে দেখুন

এটি অনুসরণ করার জন্য খুবই সহায়ক একটি পথ।

## অনুশীলন - ডেটা ভাগ করুন

এই পথ অনুসরণ করে, প্রথমে ব্যবহার করার জন্য কয়েকটি লাইব্রেরি ইমপোর্ট করা উচিত।

1. প্রয়োজনীয় লাইব্রেরিগুলো ইমপোর্ট করুন:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. আপনার প্রশিক্ষণ ও পরীক্ষার ডেটা ভাগ করুন:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

পরীক্ষার সেটটি পুনঃনমুনায়িত করবেন না, যাতে এতে স্বাভাবিক শ্রেণি-বণ্টনসহ শুধু মূল রেসিপিগুলো থাকে। মূল্যায়নে তথ্য ফাঁস এড়াতে SMOTE অবশ্যই ভাগ করার পরে, শুধু প্রশিক্ষণ ডেটায় চালাতে হবে। নিচের ফলাফলগুলো উদাহরণ; লাইব্রেরির সংস্করণ ও শ্রেণিবিন্যাসকারীর দৈবতার কারণে স্কোর ভিন্ন হতে পারে।

## Linear SVC শ্রেণিবিন্যাসকারী

সাপোর্ট-ভেক্টর ক্লাস্টারিং (SVC) হলো ML কৌশলের Support-Vector machines পরিবারের একটি উপধরন (নিচে এ সম্পর্কে আরও জানুন)। এই পদ্ধতিতে, লেবেলগুলো কীভাবে ক্লাস্টার করা হবে তা নির্ধারণ করতে আপনি একটি 'কার্নেল' বেছে নিতে পারেন। 'C' প্যারামিটারটি 'রেগুলারাইজেশন' বোঝায়, যা প্যারামিটারগুলোর প্রভাব নিয়ন্ত্রণ করে। কার্নেল হতে পারে [বিভিন্ন](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); এখানে আমরা 'linear' নির্ধারণ করেছি, যাতে Linear SVC ব্যবহার করা নিশ্চিত হয়। Probability-এর ডিফল্ট মান 'false'; সম্ভাব্যতার অনুমান সংগ্রহ করতে এখানে আমরা এটিকে 'true' করেছি। সম্ভাব্যতা পাওয়ার জন্য ডেটা এলোমেলোভাবে সাজাতে random state '0' নির্ধারণ করেছি।

### অনুশীলন - একটি Linear SVC প্রয়োগ করুন

শ্রেণিবিন্যাসকারীদের একটি অ্যারে তৈরি করে শুরু করুন। পরীক্ষার সঙ্গে সঙ্গে আপনি ধাপে ধাপে এই অ্যারেতে আরও যোগ করবেন। 

1. একটি Linear SVC দিয়ে শুরু করুন:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC ব্যবহার করে আপনার মডেলকে প্রশিক্ষণ দিন এবং একটি প্রতিবেদন প্রিন্ট করুন:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    ফলাফল বেশ ভালো:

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

## K-Neighbors শ্রেণিবিন্যাসকারী

K-Neighbors, ML পদ্ধতির "neighbors" পরিবারের অংশ; এটি তত্ত্বাবধানে এবং তত্ত্বাবধানহীন—উভয় ধরনের শিক্ষার জন্য ব্যবহার করা যায়। এই পদ্ধতিতে, আগে থেকে নির্ধারিত সংখ্যক বিন্দু তৈরি করা হয় এবং সেগুলোর চারপাশে ডেটা সংগ্রহ করা হয়, যাতে ডেটার জন্য সাধারণীকৃত লেবেল অনুমান করা যায়।

### অনুশীলন - K-Neighbors শ্রেণিবিন্যাসকারী প্রয়োগ করুন

আগের শ্রেণিবিন্যাসকারীটি ভালো ছিল এবং ডেটার সঙ্গে ভালোভাবে কাজ করেছে, তবে হয়তো আমরা আরও ভালো নির্ভুলতা পেতে পারি। K-Neighbors শ্রেণিবিন্যাসকারী ব্যবহার করে দেখুন।

1. আপনার শ্রেণিবিন্যাসকারীর অ্যারেতে একটি লাইন যোগ করুন (Linear SVC আইটেমটির পরে একটি কমা যোগ করুন):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    ফলাফলটি সামান্য খারাপ:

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

    ✅ জানুন [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector শ্রেণিবিন্যাসকারী

Support-Vector শ্রেণিবিন্যাসকারীরা [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ML পদ্ধতির পরিবারের অংশ, যা শ্রেণিবিন্যাস ও রিগ্রেশন কাজের জন্য ব্যবহৃত হয়। SVM-গুলো "প্রশিক্ষণ উদাহরণকে স্থানের বিন্দুতে রূপান্তর করে", যাতে দুটি শ্রেণির মধ্যবর্তী দূরত্ব সর্বাধিক হয়। পরবর্তী ডেটাও এই স্থানে রূপান্তরিত হয়, যাতে তার শ্রেণি অনুমান করা যায়।

### অনুশীলন - একটি Support Vector শ্রেণিবিন্যাসকারী প্রয়োগ করুন

Support Vector শ্রেণিবিন্যাসকারী দিয়ে আরও ভালো নির্ভুলতা পাওয়ার চেষ্টা করি।

1. K-Neighbors আইটেমটির পরে একটি কমা যোগ করুন, তারপর এই লাইনটি যোগ করুন:

    ```python
    'SVC': SVC(),
    ```

    ফলাফলটি বেশ ভালো!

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

    ✅ জানুন [Support-Vector](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble শ্রেণিবিন্যাসকারী

আগের পরীক্ষাটি বেশ ভালো হলেও, চলুন একেবারে শেষ পর্যন্ত পথটি অনুসরণ করি। 'Ensemble Classifiers' ব্যবহার করে দেখি, বিশেষ করে Random Forest এবং AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

ফলাফলগুলো একই মূল পরীক্ষার রেসিপিতে Random Forest এবং AdaBoost-এর তুলনা করতে সাহায্য করে:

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

✅ জানুন [Ensemble শ্রেণিবিন্যাসকারী](https://scikit-learn.org/stable/modules/ensemble.html)

মেশিন লার্নিংয়ের এই পদ্ধতিতে মডেলের গুণমান বাড়াতে "বেশ কয়েকটি বেস এস্টিমেটরের পূর্বাভাস একত্র করা হয়"। আমাদের উদাহরণে, আমরা Random Trees এবং AdaBoost ব্যবহার করেছি। 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), একটি গড় নির্ণয়কারী পদ্ধতি, অতিরিক্ত ফিটিং এড়াতে দৈবতা যুক্ত করে 'সিদ্ধান্ত গাছের' একটি 'বন' তৈরি করে। n_estimators প্যারামিটারটি গাছের সংখ্যা নির্ধারণ করে।

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) একটি ডেটাসেটে শ্রেণিবিন্যাসকারীকে ফিট করে, তারপর একই ডেটাসেটে সেই শ্রেণিবিন্যাসকারীর অনুলিপিগুলো ফিট করে। ভুলভাবে শ্রেণিবদ্ধ আইটেমগুলোর ওজনের ওপর এটি গুরুত্ব দেয় এবং পরবর্তী শ্রেণিবিন্যাসকারীর ফিট সামঞ্জস্য করে, যাতে ভুল সংশোধন হয়।

---

## 🚀চ্যালেঞ্জ

এই প্রতিটি কৌশলে প্রচুর প্যারামিটার রয়েছে, যেগুলো আপনি সামঞ্জস্য করতে পারেন। প্রতিটির ডিফল্ট প্যারামিটার খুঁজে দেখুন এবং প্যারামিটারগুলো সামঞ্জস্য করলে মডেলের গুণমানের ওপর কী প্রভাব পড়তে পারে, তা ভেবে দেখুন।

## [পাঠ-পরবর্তী কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## পুনরালোচনা ও স্ব-অধ্যয়ন

এই পাঠগুলোতে অনেক কারিগরি শব্দ রয়েছে, তাই একটু সময় নিয়ে পর্যালোচনা করুন [এই তালিকাটি](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) প্রয়োজনীয় পরিভাষার!

## অ্যাসাইনমেন্ট 

[প্যারামিটার নিয়ে পরীক্ষা](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->