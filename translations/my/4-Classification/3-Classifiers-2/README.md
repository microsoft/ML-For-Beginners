# ဟင်းလျာအမျိုးအစား ခွဲခြားစက်များ ၂

ဤဒုတိယမြောက် အမျိုးအစားခွဲခြားခြင်း သင်ခန်းစာတွင် ကိန်းဂဏန်းဒေတာများကို အမျိုးအစားခွဲခြားရန် နည်းလမ်းများကို ထပ်မံလေ့လာပါမည်။ အမျိုးအစားခွဲခြားစက်တစ်ခုကို အခြားတစ်ခုထက် ရွေးချယ်ခြင်း၏ အကျိုးဆက်များကိုလည်း လေ့လာပါမည်။

## [သင်ခန်းစာမတိုင်မီ စစ်ဆေးမေးခွန်းများ](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### ကြိုတင်လိုအပ်ချက်

ယခင်သင်ခန်းစာများကို ပြီးမြောက်ထားပြီး သန့်စင်ထားသော ဒေတာအစုံကို သင့် `data` ဖိုလ်ဒါထဲတွင် _သန့်စင်ထားသော_cuisines.csv_ ဤသင်ခန်းစာ ၄ ခုပါဖိုလ်ဒါ၏ ပင်မနေရာတွင် ရှိသည်ဟု ယူဆထားပါသည်။

### ပြင်ဆင်မှု

သန့်စင်ထားသော ဒေတာအစုံပါဝင်သည့် သင့် _notebook.ipynb_ ဖိုင်ကို ကျွန်ုပ်တို့ တင်ထားပြီး၊ မော်ဒယ်တည်ဆောက်ရန် အသင့်ဖြစ်စေရန် ၎င်းကို X နှင့် y ဒေတာဖရိမ်များအဖြစ် ခွဲထားပါသည်။

## အမျိုးအစားခွဲခြားမှု လမ်းညွှန်မြေပုံ

ယခင်က Microsoft ၏ အချက်အလက်စာရွက်ကို အသုံးပြုပြီး ဒေတာကို အမျိုးအစားခွဲခြားရာတွင် ရွေးချယ်နိုင်သော နည်းလမ်းအမျိုးမျိုးအကြောင်း သင်လေ့လာခဲ့ပါသည်။ Scikit-learn တွင်လည်း အလားတူဖြစ်သော်လည်း ပိုမိုအသေးစိတ်သော အချက်အလက်စာရွက်တစ်ခု ရှိပြီး၊ ၎င်းက သင့် estimator ရွေးချယ်မှုများကို ပိုမိုကျဉ်းမြောင်းစေရန် ကူညီပေးနိုင်ပါသည် (အမျိုးအစားခွဲခြားစက်များအတွက် အခြားအသုံးအနှုန်း):

![Scikit-learn မှ ML လမ်းညွှန်မြေပုံ](../../../../translated_images/my/map.e963a6a51349425a.webp)
> အကြံပြုချက်- [ဤမြေပုံကို အွန်လိုင်းတွင် ဝင်ကြည့်ပြီး](https://scikit-learn.org/stable/tutorial/machine_learning_map/) စာရွက်စာတမ်းများကို ဖတ်ရန် လမ်းကြောင်းတစ်လျှောက်ကို နှိပ်ပါ။

### အစီအစဉ်

သင့်ဒေတာကို ကောင်းစွာနားလည်ပြီးသည်နှင့် ဤမြေပုံသည် အလွန်အသုံးဝင်ပါသည်။ ဆုံးဖြတ်ချက်တစ်ခုသို့ရောက်ရန် ၎င်း၏လမ်းကြောင်းများအတိုင်း “လျှောက်သွား” နိုင်သောကြောင့် ဖြစ်ပါသည်-

- ကျွန်ုပ်တို့တွင် >နမူနာ ၅၀ ခု
- အမျိုးအစားတစ်ခုကို ခန့်မှန်းလိုသည်
- အညွှန်းတပ်ထားသော ဒေတာရှိသည်
- နမူနာ ၁၀၀K ထက်နည်းသည်
- ✨ Linear SVC ကို ရွေးချယ်နိုင်သည်
- အဆင်မပြေပါက၊ ကျွန်ုပ်တို့တွင် ကိန်းဂဏန်းဒေတာရှိသောကြောင့်
    - ✨ KNeighbors Classifier ကို စမ်းကြည့်နိုင်သည် 
      - အဆင်မပြေပါက ✨ SVC နှင့် ✨ Ensemble Classifiers ကို စမ်းကြည့်ပါ

ဤလမ်းကြောင်းသည် လိုက်နာရန် အလွန်အသုံးဝင်ပါသည်။

## လေ့ကျင့်ခန်း - ဒေတာကို ခွဲခြားခြင်း

ဤလမ်းကြောင်းအတိုင်း ဆက်လုပ်ရန်၊ အသုံးပြုမည့် စာကြည့်တိုက်အချို့ကို တင်သွင်းခြင်းဖြင့် စတင်သင့်ပါသည်။

1. လိုအပ်သော စာကြည့်တိုက်များကို တင်သွင်းပါ-

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. လေ့ကျင့်ရေးဒေတာနှင့် စမ်းသပ်ဒေတာကို ခွဲပါ-

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

စမ်းသပ်အစုကို ပြန်လည်နမူနာမယူဘဲ ထားပါ၊ သို့မှသာ ၎င်းတွင် မူလအတန်းအစားဖြန့်ဝေမှုအတိုင်းရှိသော မူရင်းဟင်းချက်နည်းများသာ ပါဝင်မည်ဖြစ်သည်။ အကဲဖြတ်မှုဒေတာသို့ အချက်အလက်များ စိမ့်ဝင်မှုကို ရှောင်ရှားရန် SMOTE ကို ခွဲပြီးနောက် လေ့ကျင့်ရေးဒေတာတွင်သာ လုပ်ဆောင်ရပါမည်။ အောက်ပါရလဒ်များသည် ဥပမာများသာဖြစ်ပြီး၊ စာကြည့်တိုက်ဗားရှင်းများနှင့် အမျိုးအစားခွဲခြားစက်၏ ကျပန်းဖြစ်မှုအပေါ်မူတည်၍ ရမှတ်များ ကွဲပြားနိုင်သည်။

## Linear SVC အမျိုးအစားခွဲခြားစက်

Support-Vector အစုဖွဲ့ခြင်း (SVC) သည် ML နည်းပညာများထဲရှိ Support-Vector machines မိသားစု၏ အမျိုးအစားခွဲတစ်ခုဖြစ်သည် (အောက်တွင် ပိုမိုလေ့လာပါ). ဤနည်းလမ်းတွင် အညွှန်းများကို မည်သို့အစုဖွဲ့မည်ကို ဆုံးဖြတ်ရန် “kernel” တစ်ခုကို ရွေးချယ်နိုင်သည်။ “C” ပါရာမီတာသည် ပါရာမီတာများ၏ သက်ရောက်မှုကို ထိန်းညှိပေးသော “regularization” ကို ရည်ညွှန်းသည်။ Kernel သည် အောက်ပါတို့ထဲမှ တစ်ခုဖြစ်နိုင်သည် [အမျိုးမျိုး](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); ဤနေရာတွင် linear SVC ကို အသုံးချနိုင်ရန် “linear” ဟု သတ်မှတ်ထားသည်။ ပုံမှန်အားဖြင့် Probability သည် “false” ဖြစ်သော်လည်း ဖြစ်နိုင်ခြေခန့်မှန်းချက်များ ရရှိရန် ဤနေရာတွင် “true” ဟု သတ်မှတ်ထားသည်။ ဖြစ်နိုင်ခြေများရရှိရန် ဒေတာကို ကျပန်းစီရန် random state ကို “0” ဟု သတ်မှတ်ထားသည်။

### လေ့ကျင့်ခန်း - linear SVC ကို အသုံးပြုခြင်း

အမျိုးအစားခွဲခြားစက်များ၏ array တစ်ခုကို ဖန်တီးခြင်းဖြင့် စတင်ပါ။ စမ်းသပ်သွားသည်နှင့်အမျှ ဤ array ထဲသို့ တဖြည်းဖြည်း ထပ်ထည့်သွားပါမည်။ 

1. Linear SVC ဖြင့် စတင်ပါ-

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC ကို အသုံးပြုပြီး မော်ဒယ်ကို လေ့ကျင့်ကာ အစီရင်ခံစာကို ပရင့်ထုတ်ပါ-

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    ရလဒ်က အတော်ကောင်းပါသည်-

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

## K-Neighbors အမျိုးအစားခွဲခြားစက်

K-Neighbors သည် ကြီးကြပ်သင်ယူမှုနှင့် ကြီးကြပ်မှုမဲ့သင်ယူမှု နှစ်မျိုးစလုံးအတွက် အသုံးပြုနိုင်သော ML နည်းလမ်းများ၏ “neighbors” မိသားစုဝင်ဖြစ်သည်။ ဤနည်းလမ်းတွင် ကြိုတင်သတ်မှတ်ထားသော အမှတ်အရေအတွက်ကို ဖန်တီးပြီး၊ ယေဘုယျအညွှန်းများကို ခန့်မှန်းနိုင်ရန် ထိုအမှတ်များအနီးရှိ ဒေတာများကို စုဆောင်းသည်။

### လေ့ကျင့်ခန်း - K-Neighbors အမျိုးအစားခွဲခြားစက်ကို အသုံးပြုခြင်း

ယခင်အမျိုးအစားခွဲခြားစက်သည် ကောင်းမွန်ပြီး ဒေတာနှင့်လည်း အဆင်ပြေစွာ လုပ်ဆောင်ခဲ့ပါသည်။ သို့သော် ပိုမိုတိကျအောင် လုပ်နိုင်မည်လား။ K-Neighbors အမျိုးအစားခွဲခြားစက်ကို စမ်းကြည့်ပါ။

1. သင့်အမျိုးအစားခွဲခြားစက် array ထဲသို့ စာကြောင်းတစ်ကြောင်း ထပ်ထည့်ပါ (Linear SVC အရာပြီးနောက် ကော်မာတစ်ခု ထည့်ပါ):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    ရလဒ်က အနည်းငယ် ပိုဆိုးပါသည်-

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

    ✅ အကြောင်းလေ့လာပါ [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector အမျိုးအစားခွဲခြားစက်များသည် [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) အမျိုးအစားခွဲခြားခြင်းနှင့် regression လုပ်ငန်းများတွင် အသုံးပြုသော ML နည်းလမ်းများ၏ မိသားစုဝင်များဖြစ်သည်။ SVM များသည် အမျိုးအစားနှစ်ခုကြား အကွာအဝေးကို အများဆုံးဖြစ်စေရန် “လေ့ကျင့်ရေးနမူနာများကို အာကာသအတွင်းရှိ အမှတ်များအဖြစ် မြေပုံချ” သည်။ ထို့နောက် ဒေတာအသစ်များကိုလည်း ထိုအာကာသအတွင်း မြေပုံချပြီး ၎င်းတို့၏ အမျိုးအစားကို ခန့်မှန်းနိုင်သည်။

### လေ့ကျင့်ခန်း - Support Vector Classifier ကို အသုံးပြုခြင်း

Support Vector Classifier ကို အသုံးပြုပြီး ပိုမိုတိကျအောင် စမ်းကြည့်ကြပါစို့။

1. K-Neighbors အရာပြီးနောက် ကော်မာတစ်ခုထည့်ပြီး၊ ထို့နောက် ဤစာကြောင်းကို ထည့်ပါ-

    ```python
    'SVC': SVC(),
    ```

    ရလဒ်က အတော်ကောင်းပါသည်!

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

    ✅ အကြောင်းလေ့လာပါ [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

ယခင်စမ်းသပ်မှုက အတော်ကောင်းခဲ့သော်လည်း လမ်းကြောင်းအဆုံးအထိ ဆက်သွားကြပါစို့။ “Ensemble Classifiers” အချို့၊ အထူးသဖြင့် Random Forest နှင့် AdaBoost ကို စမ်းကြည့်ကြပါစို့-

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

ရလဒ်များက တူညီသော မူရင်းစမ်းသပ်ဟင်းချက်နည်းများကို အသုံးပြုပြီး Random Forest နှင့် AdaBoost ကို နှိုင်းယှဉ်နိုင်စေသည်-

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

✅ အကြောင်းလေ့လာပါ [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

ဤ Machine Learning နည်းလမ်းသည် မော်ဒယ်၏ အရည်အသွေးကို မြှင့်တင်ရန် “အခြေခံ estimator အများအပြား၏ ခန့်မှန်းချက်များကို ပေါင်းစပ်” သည်။ ကျွန်ုပ်တို့၏ ဥပမာတွင် Random Trees နှင့် AdaBoost ကို အသုံးပြုခဲ့သည်။ 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), ပျမ်းမျှယူသည့် နည်းလမ်းတစ်ခုဖြစ်ပြီး overfitting ကို ရှောင်ရှားရန် ကျပန်းဖြစ်မှုထည့်သွင်းထားသော “ဆုံးဖြတ်ချက်သစ်ပင်များ” ဖြင့် “သစ်တော” တစ်ခုကို တည်ဆောက်သည်။ n_estimators ပါရာမီတာကို သစ်ပင်အရေအတွက်အဖြစ် သတ်မှတ်ထားသည်။

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) သည် ဒေတာအစုံတစ်ခုတွင် အမျိုးအစားခွဲခြားစက်တစ်ခုကို တပ်ဆင်ပြီးနောက် ထိုအမျိုးအစားခွဲခြားစက်၏ မိတ္တူများကို တူညီသောဒေတာအစုံတွင် တပ်ဆင်သည်။ ၎င်းသည် မှားယွင်းစွာ အမျိုးအစားခွဲထားသော အရာများ၏ အလေးချိန်များကို အာရုံစိုက်ပြီး နောက်အမျိုးအစားခွဲခြားစက်အတွက် တပ်ဆင်မှုကို ချိန်ညှိကာ အမှားကို ပြင်ဆင်ပေးသည်။

---

## 🚀 စိန်ခေါ်မှု

ဤနည်းပညာတစ်ခုစီတွင် ချိန်ညှိနိုင်သော ပါရာမီတာများစွာ ရှိပါသည်။ တစ်ခုစီ၏ မူလပါရာမီတာများကို ရှာဖွေလေ့လာပြီး၊ ၎င်းတို့ကို ချိန်ညှိခြင်းက မော်ဒယ်၏ အရည်အသွေးအပေါ် မည်သို့သက်ရောက်နိုင်သည်ကို စဉ်းစားပါ။

## [သင်ခန်းစာအပြီး စစ်ဆေးမေးခွန်းများ](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## ပြန်လည်သုံးသပ်ခြင်းနှင့် ကိုယ်တိုင်လေ့လာခြင်း

ဤသင်ခန်းစာများတွင် နားလည်ရခက်သော အသုံးအနှုန်းများစွာ ပါဝင်သောကြောင့် ခဏတာအချိန်ယူပြီး [ဤစာရင်းကို](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) အသုံးဝင်သော အသုံးအနှုန်းများအကြောင်း ပြန်လည်သုံးသပ်ပါ!

## တာဝန် 

[ပါရာမီတာများကို စမ်းသပ်ခြင်း](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ပြောကြားချက်**
ဤစာတမ်းကို AI ဘာသာပြန်ဝန်ဆောင်မှု [Co-op Translator](https://github.com/Azure/co-op-translator) အသုံးပြု၍ ဘာသာပြန်ထားပါသည်။ ကျွန်ုပ်တို့သည် တိကျမှန်ကန်မှုအတွက် ကြိုးပမ်းနေသော်လည်း၊ စက်ကိရိယာဘာသာပြန်ခြင်းများတွင် အမှားများ သို့မဟုတ် မှားယွင်းချက်များ ပါဝင်နိုင်ကြောင်း သတိပြုပါရန် လိုအပ်ပါသည်။ မူလစာတမ်းကို မူရင်းဘာသာဖြင့်သာ ယုံကြည်စိတ်ချရသော အချက်အလက်အဖြစ် သတ်မှတ်သင့်သည်။ အရေးကြီးသည့် သတင်းအချက်အလက်များအတွက် ပရော်ဖက်ရှင်နယ် လူသားဘာသာပြန်သူဝန်ဆောင်မှုကို အကြံပြုပါသည်။ ဤဘာသာပြန်ချက်ကို အသုံးပြုခြင်းမှ ဖြစ်ပေါ်လာသော နားလည်မှုကွာခြားမှုများ သို့မဟုတ် မမှန်ကန်သော အသုံးပြုမှုများအတွက် ကျွန်ုပ်တို့ တာဝန်မခံပါ။
<!-- CO-OP TRANSLATOR DISCLAIMER END -->