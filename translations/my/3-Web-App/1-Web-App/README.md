# ML မော်ဒယ်ကို အသုံးပြုရန် ဝဘ်အက်ပ်တစ်ခု တည်ဆောက်ခြင်း

ဤသင်ခန်းစာတွင် ကမ္ဘာပြင်ပမှ ရလာသည့် ဒေတာအစုတစ်ခုဖြင့် ML မော်ဒယ်ကို သင်လေ့ကျင့်မည်ဖြစ်သည်- _လွန်ခဲ့သော ရာစုနှစ်အတွင်း UFO တွေ့ရှိမှုများ_, NUFORC ၏ ဒေတာဘေ့စ်မှ ရယူထားသည်။

သင်လေ့လာရမည့်အရာများ-

- လေ့ကျင့်ပြီးသော မော်ဒယ်ကို 'pickle' လုပ်နည်း
- ထိုမော်ဒယ်ကို Flask အက်ပ်တွင် အသုံးပြုနည်း

ဒေတာများကို သန့်စင်ရန်နှင့် မော်ဒယ်ကို လေ့ကျင့်ရန် notebook များကို ဆက်လက်အသုံးပြုမည်ဖြစ်သော်လည်း၊ မော်ဒယ်ကို ဝဘ်အက်ပ်တစ်ခုတွင် အသုံးပြုခြင်းဖြင့် လုပ်ငန်းစဉ်ကို နောက်တစ်ဆင့်သို့ တိုးမြှင့်နိုင်သည်။

ဤသို့ပြုလုပ်ရန် Flask ကို အသုံးပြု၍ ဝဘ်အက်ပ်တစ်ခု တည်ဆောက်ရန် လိုအပ်သည်။

## [သင်ခန်းစာမတိုင်မီ ဖြေဆိုရန် ပဟေဠိ](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## အက်ပ်တစ်ခု တည်ဆောက်ခြင်း

စက်သင်ယူမှုမော်ဒယ်များကို အသုံးပြုသည့် ဝဘ်အက်ပ်များ တည်ဆောက်ရန် နည်းလမ်းများစွာ ရှိသည်။ သင့်ဝဘ်အက်ပ်တည်ဆောက်ပုံသည် မော်ဒယ်ကို လေ့ကျင့်ပုံအပေါ် သက်ရောက်နိုင်သည်။ ဒေတာသိပ္ပံအဖွဲ့က မော်ဒယ်တစ်ခုကို လေ့ကျင့်ထားပြီး ၎င်းကို အက်ပ်တစ်ခုတွင် အသုံးပြုစေလိုသည့် လုပ်ငန်းတစ်ခုတွင် သင်လုပ်ကိုင်နေသည်ဟု စိတ်ကူးကြည့်ပါ။

### စဉ်းစားရန်အချက်များ

သင်မေးမြန်းရမည့် မေးခွန်းများစွာ ရှိသည်-

- **၎င်းသည် ဝဘ်အက်ပ်လား၊ မိုဘိုင်းအက်ပ်လား?** မိုဘိုင်းအက်ပ်တစ်ခု တည်ဆောက်နေပါက သို့မဟုတ် IoT ပတ်ဝန်းကျင်တွင် မော်ဒယ်ကို အသုံးပြုရန် လိုအပ်ပါက [TensorFlow Lite](https://www.tensorflow.org/lite/) ကို အသုံးပြုပြီး Android သို့မဟုတ် iOS အက်ပ်တစ်ခုတွင် မော်ဒယ်ကို အသုံးပြုနိုင်သည်။
- **မော်ဒယ်ကို ဘယ်နေရာတွင် ထားရှိမည်နည်း?** Cloud ပေါ်တွင်လား၊ စက်တွင်းတွင်လား။
- **အင်တာနက်မရှိဘဲ အသုံးပြုနိုင်မှု.** အက်ပ်သည် အင်တာနက်မရှိဘဲ အလုပ်လုပ်ရန် လိုအပ်သလား။
- **မော်ဒယ်ကို လေ့ကျင့်ရန် မည်သည့်နည်းပညာကို အသုံးပြုခဲ့သနည်း?** ရွေးချယ်ထားသော နည်းပညာက သင်အသုံးပြုရန် လိုအပ်သည့် ကိရိယာများအပေါ် သက်ရောက်နိုင်သည်။
    - **TensorFlow ကို အသုံးပြုခြင်း.** ဥပမာအားဖြင့် TensorFlow ကို အသုံးပြု၍ မော်ဒယ်တစ်ခုကို လေ့ကျင့်နေပါက၊ ထိုဂေဟစနစ်တွင် TensorFlow မော်ဒယ်ကို ဝဘ်အက်ပ်တစ်ခုတွင် အသုံးပြုနိုင်ရန် ပြောင်းလဲပေးသည့် လုပ်ဆောင်ချက် ပါဝင်ပြီး ၎င်းကို [TensorFlow.js](https://www.tensorflow.org/js/).
    - **ဖြင့် လုပ်ဆောင်နိုင်သည်။ PyTorch ကို အသုံးပြုခြင်း.** ထိုကဲ့သို့သော စာကြည့်တိုက်တစ်ခုကို အသုံးပြု၍ မော်ဒယ်တစ်ခု တည်ဆောက်နေပါက [PyTorch](https://pytorch.org/), ၎င်းကို [ONNX](https://onnx.ai/) (Open Neural Network Exchange) ဖော်မတ်အဖြစ် ထုတ်ယူပြီး [Onnx Runtime](https://www.onnxruntime.ai/)ကို အသုံးပြုနိုင်သော JavaScript ဝဘ်အက်ပ်များတွင် အသုံးပြုနိုင်သည်။ Scikit-learn ဖြင့် လေ့ကျင့်ထားသော မော်ဒယ်အတွက် ဤရွေးချယ်မှုကို နောင်သင်ခန်းစာတစ်ခုတွင် လေ့လာမည်။
    - **Lobe.ai သို့မဟုတ် Azure Custom Vision ကို အသုံးပြုခြင်း.** အကယ်၍ သင်သည် (Software as a Service) ဖြစ်သည့် ML SaaS စနစ်တစ်ခုဖြစ်သော [Lobe.ai](https://lobe.ai/) သို့မဟုတ် [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) ကို အသုံးပြု၍ မော်ဒယ်ကို လေ့ကျင့်ပါက၊ ဤဆော့ဖ်ဝဲအမျိုးအစားတွင် ပလက်ဖောင်းများစွာအတွက် မော်ဒယ်ကို ထုတ်ယူနိုင်သည့် နည်းလမ်းများ ပါဝင်သည်။ ၎င်းတို့တွင် သင့်အွန်လိုင်းအက်ပ်က Cloud ပေါ်တွင် ခေါ်ယူအသုံးပြုနိုင်မည့် ကိုယ်ပိုင် API တစ်ခု တည်ဆောက်ခြင်းလည်း ပါဝင်သည်။

ဝဘ်ဘရောက်ဇာတစ်ခုအတွင်း မော်ဒယ်ကိုယ်တိုင် လေ့ကျင့်နိုင်သည့် Flask ဝဘ်အက်ပ်တစ်ခုလုံးကိုလည်း တည်ဆောက်နိုင်သည်။ JavaScript ပတ်ဝန်းကျင်တွင် TensorFlow.js ကို အသုံးပြု၍လည်း ဤသို့ပြုလုပ်နိုင်သည်။

ဤသင်ခန်းစာအတွက် Python အခြေပြု notebook များကို အသုံးပြုခဲ့သောကြောင့်၊ notebook မှ လေ့ကျင့်ပြီးသော မော်ဒယ်ကို Python ဖြင့် တည်ဆောက်ထားသည့် ဝဘ်အက်ပ်က ဖတ်နိုင်သော ဖော်မတ်သို့ ထုတ်ယူရန် လုပ်ဆောင်ရမည့် အဆင့်များကို လေ့လာကြပါစို့။

## ကိရိယာများ

ဤလုပ်ငန်းအတွက် Python ပေါ်တွင် လုပ်ဆောင်သော Flask နှင့် Pickle ဟူသည့် ကိရိယာနှစ်ခု လိုအပ်သည်။

✅ ဘာလဲ [Flask](https://palletsprojects.com/p/flask/)? ၎င်းကို ဖန်တီးသူများက 'micro-framework' ဟု သတ်မှတ်ထားပြီး၊ Flask သည် Python နှင့် templating engine ကို အသုံးပြုကာ ဝဘ်စာမျက်နှာများ တည်ဆောက်ရန် ဝဘ် framework များ၏ အခြေခံလုပ်ဆောင်ချက်များကို ပံ့ပိုးပေးသည်။ [ဤ Learn သင်ခန်းစာ](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) တွင် Flask ဖြင့် တည်ဆောက်လေ့ကျင့်ကြည့်ပါ။

✅ ဘာလဲ [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 သည် Python object ဖွဲ့စည်းပုံကို serialize နှင့် deserialize လုပ်ပေးသော Python module တစ်ခုဖြစ်သည်။ မော်ဒယ်တစ်ခုကို 'pickle' လုပ်သောအခါ ဝဘ်ပေါ်တွင် အသုံးပြုနိုင်ရန် ၎င်း၏ဖွဲ့စည်းပုံကို serialize လုပ်ခြင်း သို့မဟုတ် ပြားချပ်အောင် ပြောင်းလဲခြင်းဖြစ်သည်။ သတိပြုရန်- pickle သည် မူလအားဖြင့် လုံခြုံမှုရှိသည်မဟုတ်ပါ။ ထို့ကြောင့် ဖိုင်တစ်ခုကို 'un-pickle' လုပ်ရန် တောင်းဆိုလာပါက သတိထားပါ။ pickle လုပ်ထားသော ဖိုင်၏ နောက်ဆက်တွဲမှာ `.pkl`.

## လေ့ကျင့်ခန်း - ဒေတာများကို သန့်စင်ခြင်း

ဤသင်ခန်းစာတွင် UFO တွေ့ရှိမှု ၈၀,၀၀၀ မှ ရရှိထားသော ဒေတာများကို အသုံးပြုမည်ဖြစ်ပြီး၊ ၎င်းတို့ကို [NUFORC](https://nuforc.org) (The National UFO Reporting Center)မှ စုဆောင်းထားသည်။ ဤဒေတာတွင် UFO တွေ့ရှိမှုနှင့်ပတ်သက်သည့် စိတ်ဝင်စားဖွယ်ဖော်ပြချက်များ ပါဝင်သည်။ ဥပမာ-

- **ရှည်လျားသော ဖော်ပြချက် ဥပမာ.** "ညဘက် မြက်ခင်းပြင်ပေါ်သို့ အလင်းတန်းတစ်ခု ကျရောက်လာပြီး ထိုအလင်းတန်းထဲမှ လူတစ်ဦး ထွက်လာကာ Texas Instruments ကားရပ်နားရာနေရာဘက်သို့ ပြေးသွားသည်"။
- **တိုတောင်းသော ဖော်ပြချက် ဥပမာ.** "အလင်းတွေက ကျွန်တော်တို့ကို လိုက်ခဲ့တယ်"။

ဤ [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) စာရင်းဇယားတွင် `city`, `state` နှင့် `country` တွေ့ရှိမှုဖြစ်ပွားသည့် နေရာ၊ အရာဝတ္ထု၏ `shape` နှင့် ၎င်း၏ `latitude` နှင့်ပတ်သက်သည့် ကော်လံများ ပါဝင်သည်။ `longitude`.

အလွတ် [notebook](notebook.ipynb) တွင်၊ ဤသင်ခန်းစာ၌ ပါဝင်သော-

1. တင်သွင်းပါ `pandas`, `matplotlib`နှင့် `numpy` ယခင်သင်ခန်းစာများတွင် လုပ်ခဲ့သည့်အတိုင်း ufos စာရင်းဇယားကို တင်သွင်းပါ။ နမူနာဒေတာအစုကိုလည်း ကြည့်နိုင်သည်-

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos ဒေတာကို ခေါင်းစဉ်အသစ်များဖြင့် သေးငယ်သော dataframe အဖြစ် ပြောင်းပါ။ အတွင်းရှိ ထူးခြားသောတန်ဖိုးများကို စစ်ဆေးပါ `Country` ကော်လံ။

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. ယခုအခါ null တန်ဖိုးများကို ဖယ်ရှားပြီး ၁ မှ ၆၀ စက္ကန့်အတွင်း ကြာမြင့်သည့် တွေ့ရှိမှုများကိုသာ တင်သွင်းကာ ကိုင်တွယ်ရမည့် ဒေတာပမာဏကို လျှော့ချနိုင်သည်-

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn ၏ `LabelEncoder` စာကြည့်တိုက်ကို တင်သွင်းပြီး နိုင်ငံများအတွက် စာသားတန်ဖိုးများကို ဂဏန်းများအဖြစ် ပြောင်းပါ-

    ✅ LabelEncoder သည် ဒေတာများကို အက္ခရာစဉ်အလိုက် ကုဒ်ပြောင်းပေးသည်

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    သင့်ဒေတာသည် ဤပုံစံအတိုင်း ဖြစ်သင့်သည်-

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## လေ့ကျင့်ခန်း - မော်ဒယ်တည်ဆောက်ခြင်း

ယခုအခါ ဒေတာများကို လေ့ကျင့်ရေးအုပ်စုနှင့် စမ်းသပ်ရေးအုပ်စုဟူ၍ ခွဲကာ မော်ဒယ်တစ်ခုကို လေ့ကျင့်ရန် ပြင်ဆင်နိုင်ပြီဖြစ်သည်။

1. X vector အဖြစ် လေ့ကျင့်လိုသည့် အင်္ဂါရပ်သုံးခုကို ရွေးပါ။ y vector သည် `Country`ဖြစ်လိမ့်မည်။ ထည့်သွင်းပေးနိုင်ရန် လိုအပ်သည်မှာ `Seconds`, `Latitude` နှင့် `Longitude` ဖြစ်ပြီး ရလဒ်အဖြစ် နိုင်ငံ ID တစ်ခုကို ပြန်ရရှိမည်။

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. logistic regression ကို အသုံးပြု၍ မော်ဒယ်ကို လေ့ကျင့်ပါ-

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

တိကျမှုက မဆိုးပါ **(၉၅% ဝန်းကျင်)**, အံ့ဩစရာမရှိပါ၊ အကြောင်းမှာ `Country` နှင့် `Latitude/Longitude` တို့သည် ဆက်စပ်နေသောကြောင့် ဖြစ်သည်။

သင်ဖန်တီးထားသော မော်ဒယ်သည် အလွန်ဆန်းသစ်သော မော်ဒယ်တော့ မဟုတ်ပါ၊ အကြောင်းမှာ `Country` ကို ၎င်း၏ `Latitude` နှင့် `Longitude`မှ ခန့်မှန်းနိုင်သင့်သောကြောင့် ဖြစ်သည်။ သို့သော် သန့်စင်ပြီး ထုတ်ယူထားသော မူရင်းဒေတာများမှ မော်ဒယ်တစ်ခုကို လေ့ကျင့်ကာ ၎င်းကို ဝဘ်အက်ပ်တစ်ခုတွင် အသုံးပြုကြည့်ရန် လေ့ကျင့်ခန်းကောင်းတစ်ခု ဖြစ်သည်။

## လေ့ကျင့်ခန်း - မော်ဒယ်ကို 'pickle' လုပ်ခြင်း

ယခုအခါ သင့်မော်ဒယ်ကို _pickle_ လုပ်ရန် အချိန်ရောက်ပြီ! ကုဒ်လိုင်းအနည်းငယ်ဖြင့် ထိုသို့ပြုလုပ်နိုင်သည်။ ၎င်းကို _pickle_, လုပ်ပြီးနောက် pickle လုပ်ထားသော မော်ဒယ်ကို ဖွင့်၍ စက္ကန့်၊ လတ္တီတွဒ်နှင့် လောင်ဂျီတွဒ်တန်ဖိုးများ ပါဝင်သည့် နမူနာဒေတာအခင်းအကျင်းတစ်ခုဖြင့် စမ်းသပ်ပါ။

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

မော်ဒယ်က **'3'**, ကို ပြန်ပေးသည်။ ၎င်းသည် UK အတွက် နိုင်ငံကုဒ်ဖြစ်သည်။ အံ့ဩစရာပဲ 👽! 👽

သင်ကိုယ်တိုင် ဖန်တီးထားသော သို့မဟုတ် ယုံကြည်စိတ်ချရသော ရင်းမြစ်မှ ရယူထားသော pickle ဖိုင်ကိုသာ ဖွင့်ပါ- pickle ဖိုင်တစ်ခုကို ဖွင့်ခြင်းဖြင့် Python ကုဒ်ကို လုပ်ဆောင်စေနိုင်သည်။ စာကြည့်တိုက်ဗားရှင်းများ ကိုက်ညီစေရန် Flask တွင် အသုံးပြုမည့် Python ပတ်ဝန်းကျင်တစ်ခုတည်း၌ မော်ဒယ်ကို လေ့ကျင့်ပြီး သိမ်းဆည်းပါ။

> **ဤအရာကို စက်တွင်းလေ့လာရေး နမူနာအဖြစ်သာ ထားရှိပါ.** အက်ပ်က `debug=False`ကို သတ်မှတ်ပေးသော်လည်း Flask ၏ ပါဝင်ပြီးသား development server သည် စက်တွင်းလေ့ကျင့်ရန်အတွက်သာ ရည်ရွယ်ပြီး production အတွက် မဟုတ်ပါ။ ၎င်းကို အများပြည်သူအသုံးပြုနိုင်သော ဝန်ဆောင်မှုအဖြစ် မဖော်ထုတ်ပါနှင့်။ ဖြန့်ချိအသုံးပြုရန်အတွက် [Flask ၏ production လမ်းညွှန်ချက်](https://flask.palletsprojects.com/en/stable/deploying/).

## လေ့ကျင့်ခန်း - Flask အက်ပ်တစ်ခု တည်ဆောက်ခြင်း

ယခုအခါ သင့်မော်ဒယ်ကို ခေါ်ယူပြီး အလားတူရလဒ်များကို ပိုမိုလှပသောပုံစံဖြင့် ပြန်ပေးမည့် Flask အက်ပ်တစ်ခုကို တည်ဆောက်နိုင်ပြီဖြစ်သည်။

1. အမည်ကို **web-app** ဟု ပေးထားသော ဖိုင်တွဲတစ်ခုကို _notebook.ipynb_ သင့် _ufo-model.pkl_ ဖိုင်ရှိရာ ဖိုင်ဘေးတွင် စတင်ဖန်တီးပါ။

1. ထိုဖိုင်တွဲအတွင်း နောက်ထပ် ဖိုင်တွဲသုံးခု ဖန်တီးပါ- **static**, ဟု အမည်ပေးထားသော ဖိုင်တွဲတစ်ခု၊ **css** ဖိုင်တွဲတစ်ခုကို ၎င်းအတွင်း ထည့်ပါ၊ ထို့နောက် **templates**. ဖိုင်တွဲကို ဖန်တီးပါ။ ယခုအခါ အောက်ပါဖိုင်များနှင့် ဖိုင်တွဲများ ရှိနေသင့်သည်-

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ ပြီးစီးသွားသော အက်ပ်ကို ကြည့်ရန် solution ဖိုင်တွဲကို ကိုးကားပါ

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. တွင် ပထမဆုံး ဖန်တီးရမည့် ဖိုင်မှာ _web-app_ ဖိုင်တွဲ၏ **requirements.txt** ဖြစ်သည်။ _package.json_ သည် JavaScript အက်ပ်တစ်ခုတွင် ပြုလုပ်သကဲ့သို့ ဤဖိုင်တွင် အက်ပ်အတွက် လိုအပ်သော dependency များကို စာရင်းပြုစုထားသည်။ **requirements.txt** အတွင်းတွင် အောက်ပါစာကြောင်းများကို ထည့်ပါ-

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. ယခု ဤဖိုင်ကို လုပ်ဆောင်ရန် _web-app_:

    ```bash
    cd web-app
    ```

1. သ р terminal ထဲတွင် ရိုက်ထည့်ပါ `pip install`၊ _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. တွင် စာရင်းပြုစုထားသော စာကြည့်တိုက်များကို ထည့်သွင်းရန် ဖြစ်သည်။ ယခုအခါ အက်ပ်ကို အပြီးသတ်ရန် နောက်ထပ် ဖိုင်သုံးခု ဖန်တီးရန် အသင့်ဖြစ်ပါပြီ-

    1. ဖန်တီးပါ **app.py** ကို root ဖိုင်တွဲတွင်။
    2. ဖန်တီးပါ **index.html** ကို _templates_ ဖိုင်တွဲအတွင်း။
    3. ဖန်တီးပါ **styles.css** ကို _static/css_ ဖိုင်တွဲအတွင်း။

1. အောက်ပါအတိုင်း _styles.css_ ဖိုင်တွင် စတိုင်အချို့ ထည့်သွင်းပါ-

    ```css
    body {
    	width: 100%;
    	height: 100%;
    	font-family: 'Helvetica';
    	background: black;
    	color: #fff;
    	text-align: center;
    	letter-spacing: 1.4px;
    	font-size: 30px;
    }
    
    input {
    	min-width: 150px;
    }
    
    .grid {
    	width: 300px;
    	border: 1px solid #2d2d2d;
    	display: grid;
    	justify-content: center;
    	margin: 20px auto;
    }
    
    .box {
    	color: #fff;
    	background: #2d2d2d;
    	padding: 12px;
    	display: inline-block;
    }
    ```

1. ထို့နောက် _index.html_ ဖိုင်ကို တည်ဆောက်ပါ-

    ```html
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>🛸 UFO Appearance Prediction! 👽</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='css/styles.css') }}">
      </head>
    
      <body>
        <div class="grid">
    
          <div class="box">
    
            <p>According to the number of seconds, latitude and longitude, which country is likely to have reported seeing a UFO?</p>
    
            <form action="{{ url_for('predict')}}" method="post">
              <input type="number" name="seconds" placeholder="Seconds" required="required" min="1" max="60" step="any" />
              <input type="number" name="latitude" placeholder="Latitude" required="required" min="-90" max="90" step="any" />
              <input type="number" name="longitude" placeholder="Longitude" required="required" min="-180" max="180" step="any" />
              <button type="submit" class="btn">Predict country where the UFO is seen</button>
            </form>
    
            <p>{{ prediction_text }}</p>
    
          </div>
    
        </div>
    
      </body>
    </html>
    ```

    ဤဖိုင်ရှိ templating ကို ကြည့်ပါ။ ခန့်မှန်းချက်စာသားကဲ့သို့ အက်ပ်က ပေးမည့် variable များပတ်လည်တွင် 'mustache' သင်္ကေတများ ရှိသည်ကို သတိပြုပါ- `{{}}`။ ခန့်မှန်းချက်တစ်ခုကို `/predict` လမ်းကြောင်းသို့ ပို့ပေးသော form တစ်ခုလည်း ပါဝင်သည်။

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. တွင် `app.py` အောက်ပါတို့ကို ထည့်ပါ-

    ```python
    import math
    import pickle
    from pathlib import Path
    
    import pandas as pd
    from flask import Flask, request, render_template

    app = Flask(__name__)
    
    model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run notebook.ipynb in the directory "
            "above web-app to train and save your own model before starting the app."
        )
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    
    
    @app.route("/")
    def home():
        return render_template("index.html")
    
    
    @app.route("/predict", methods=["POST"])
    def predict():
        fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
        error = (
            "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
            "latitude (-90 to 90), and longitude (-180 to 180)."
        )
        if set(request.form) != set(fields) or any(
            len(request.form.getlist(field)) != 1 for field in fields
        ):
            return render_template("index.html", prediction_text=error), 400

        features = []
        for field, (minimum, maximum) in fields.items():
            try:
                value = float(request.form[field])
            except ValueError:
                return render_template("index.html", prediction_text=error), 400
            if not math.isfinite(value) or not minimum <= value <= maximum:
                return render_template("index.html", prediction_text=error), 400
            features.append(value)

        final_features = pd.DataFrame(
            [features], columns=["Seconds", "Latitude", "Longitude"]
        )
        prediction = model.predict(final_features)
    
        output = prediction[0]
    
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
        return render_template(
            "index.html", prediction_text="Likely country: {}".format(countries[output])
        )
    
    
    if __name__ == "__main__":
        app.run(debug=False)
    ```

    > 💡 အကြံပြုချက်- ဤဥပမာအတွက် debug mode ကို ပိတ်ထားပါ။ Flask ၏ built-in server သည် စက်တွင်းလေ့လာရန်အတွက်သာ ဖြစ်ပြီး production hosting အတွက် မဟုတ်ပါ။

သင် `python app.py` သို့မဟုတ် `python3 app.py` ကို လုပ်ဆောင်ပါက သင့်ဝဘ်ဆာဗာသည် စက်တွင်းတွင် စတင်လည်ပတ်မည်ဖြစ်ပြီး UFO များကို မည်သည့်နေရာတွင် တွေ့ရှိခဲ့သနည်းဟူသော သင်သိချင်နေသည့် မေးခွန်းအတွက် အဖြေရရန် ဖောင်တိုတစ်ခုကို ဖြည့်နိုင်မည်ဖြစ်သည်။!

ထိုသို့မလုပ်မီ `app.py`:

1. ၏ အစိတ်အပိုင်းများကို ကြည့်ပါ။ ပထမဦးစွာ dependency များကို ဖွင့်သွင်းပြီး အက်ပ်ကို စတင်သည်။
1. ထို့နောက် မော်ဒယ်ကို တင်သွင်းသည်။
1. ထို့နောက် home route တွင် index.html ကို render လုပ်သည်။

ရှိ `/predict` route တွင် form ကို ပို့လိုက်သောအခါ အရာများစွာ ဖြစ်ပျက်သည်-

1. အက်ပ်သည် form တွင် အမည်ပေးထားသော field တစ်ခုစီအတွက် တန်ဖိုးတစ်ခုတိတိ ပါဝင်ခြင်း ရှိမရှိ စစ်ဆေးသည်။ လေ့ကျင့်ရေးဒေတာနှင့် ကိုက်ညီစေရန် စက္ကန့်တန်ဖိုးသည် ၁ မှ ၆၀ အတွင်း ဖြစ်ရမည်။ လတ္တီတွဒ်သည် -၉၀ မှ ၉၀ ဒီဂရီအတွင်း၊ လောင်ဂျီတွဒ်သည် -၁၈၀ မှ ၁၈၀ ဒီဂရီအတွင်း ဖြစ်ရမည်။ ဒသမတန်ဖိုးများကို လက်ခံသည်။ တန်ဖိုးမပါခြင်း၊ ပိုနေခြင်း၊ ထပ်နေခြင်း၊ ဂဏန်းမဟုတ်ခြင်း၊ အကန့်အသတ်မရှိသော ကိန်းတန်ဖိုးဖြစ်ခြင်း သို့မဟုတ် သတ်မှတ်အကွာအဝေးပြင်ပဖြစ်ခြင်းတို့တွင် ရှင်းလင်းချက်နှင့် HTTP အခြေအနေကုဒ် `400` (bad request).
1. ဖြင့် form ကို ပြန်ပေးသည်။ မှန်ကန်သောတန်ဖိုးများကို လေ့ကျင့်ရေးဒေတာနှင့် ကော်လံအမည်များ၊ အစီအစဉ်တူညီသော တစ်တန်းပါ DataFrame တစ်ခုထဲသို့ ထည့်သွင်းသည်- `Seconds`, `Latitude`, `Longitude`။ တင်သွင်းထားသော form ၏ အစီအစဉ်သည် အင်္ဂါရပ်များ၏ အဓိပ္ပာယ်ကို မပြောင်းလဲစေပါ။
2. ဖော်ပြလိုသော နိုင်ငံများကို ခန့်မှန်းထားသော နိုင်ငံကုဒ်မှ ဖတ်ရှုနိုင်သော စာသားအဖြစ် ပြန်လည်ဖော်ပြပြီး၊ ထိုတန်ဖိုးကို template တွင် render လုပ်ရန် index.html သို့ ပြန်ပို့သည်။

Flask နှင့် pickle လုပ်ထားသော မော်ဒယ်ကို အသုံးပြုသည့် ဤနည်းလမ်းသည် အတော်လေး ရိုးရှင်းပါသည်။ အခက်ခဲဆုံးမှာ ခန့်မှန်းချက်ရရန် မော်ဒယ်သို့ ပေးပို့ရမည့် ဒေတာ၏ ပုံစံကို နားလည်ရန် ဖြစ်သည်။ ၎င်းသည် မော်ဒယ်ကို မည်သို့လေ့ကျင့်ထားသည်အပေါ် မူတည်သည်။ ဤမော်ဒယ်တွင် ခန့်မှန်းချက်ရရန် ထည့်သွင်းရမည့် ဒေတာအချက် သုံးခု ရှိသည်။

ပြီးစီးသွားသော ဥပမာကို စစ်ဆေးရန် `python -m unittest discover -s solution/web-app -p test_app.py -v` ဤသင်ခန်းစာ၏ ဖိုင်တွဲမှ လုပ်ဆောင်ပါ။ စမ်းသပ်မှုများသည် solution notebook ၏ Python cell များကို ယာယီကော်ပီတစ်ခုတွင် လုပ်ဆောင်ကာ ကိုယ်ပိုင်မော်ဒယ်တစ်ခု ထုတ်ပေးပြီး၊ မှန်ကန်သော ခန့်မှန်းချက်များ၊ field အစီအစဉ်၊ မမှန်ကန်သော ထည့်သွင်းချက်များ၊ မော်ဒယ်တည်နေရာနှင့် debug ဆက်တင်တို့ကို စစ်ဆေးသည်။ ၎င်းတို့သည် သင့်မော်ဒယ် သို့မဟုတ် notebook ကို အစားထိုးမရေးပါ။

ပရော်ဖက်ရှင်နယ်လုပ်ငန်းခွင်တွင် မော်ဒယ်ကို လေ့ကျင့်သူများနှင့် ဝဘ် သို့မဟုတ် မိုဘိုင်းအက်ပ်တွင် အသုံးပြုသူများအကြား ကောင်းမွန်သော ဆက်သွယ်မှု မည်မျှလိုအပ်သည်ကို မြင်တွေ့နိုင်သည်။ ယခုအခါမှာတော့ လူတစ်ဦးတည်းသာ ဖြစ်ပြီး၊ သင်ကိုယ်တိုင်ပင် ဖြစ်သည်!

---

## 🚀 စိန်ခေါ်မှု

notebook ထဲတွင် အလုပ်လုပ်ပြီး model ကို Flask app ထဲသို့ import လုပ်မည့်အစား၊ model ကို Flask app အတွင်းမှာပင် train လုပ်နိုင်သည်! notebook ထဲရှိ သင်၏ Python code ကို၊ ဒေတာများကို သန့်စင်ပြီးနောက် ဖြစ်နိုင်သည်၊ app အတွင်းမှ model ကို train လုပ်ရန် route တစ်ခုအဖြစ် သတ်မှတ်ထားသော `train`။ ဤနည်းလမ်းကို အသုံးပြုခြင်း၏ အားသာချက်များနှင့် အားနည်းချက်များက ဘာတွေလဲ။

## [သင်ခန်းစာပြီးနောက် ဖြေဆိုရန် မေးခွန်းတို](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## ပြန်လည်သုံးသပ်ခြင်းနှင့် ကိုယ်တိုင်လေ့လာခြင်း

ML models များကို အသုံးပြုနိုင်သည့် web app တစ်ခုတည်ဆောက်ရန် နည်းလမ်းများစွာရှိသည်။ Machine learning ကို အသုံးချနိုင်သည့် web app တစ်ခုတည်ဆောက်ရန် JavaScript သို့မဟုတ် Python ကို မည်သို့အသုံးပြုနိုင်သည်ဆိုသည့် နည်းလမ်းများကို စာရင်းပြုစုပါ။ Architecture ကို စဉ်းစားပါ။ model သည် app ထဲတွင်ပင် ရှိနေသင့်သလား၊ သို့မဟုတ် cloud ပေါ်တွင် ရှိနေသင့်သလား။ နောက်ဆုံးနည်းလမ်းကို ရွေးပါက ၎င်းကို မည်သို့ဝင်ရောက်အသုံးပြုမည်နည်း။ လက်တွေ့အသုံးချ ML web solution တစ်ခုအတွက် architecture ပုံစံတစ်ခု ရေးဆွဲပါ။

## တာဝန်

[အခြား model တစ်ခုကို စမ်းကြည့်ပါ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ပြောကြားချက်**
ဤစာတမ်းကို AI ဘာသာပြန်ဝန်ဆောင်မှု [Co-op Translator](https://github.com/Azure/co-op-translator) အသုံးပြု၍ ဘာသာပြန်ထားပါသည်။ ကျွန်ုပ်တို့သည် တိကျမှန်ကန်မှုအတွက် ကြိုးပမ်းနေသော်လည်း၊ စက်ကိရိယာဘာသာပြန်ခြင်းများတွင် အမှားများ သို့မဟုတ် မှားယွင်းချက်များ ပါဝင်နိုင်ကြောင်း သတိပြုပါရန် လိုအပ်ပါသည်။ မူလစာတမ်းကို မူရင်းဘာသာဖြင့်သာ ယုံကြည်စိတ်ချရသော အချက်အလက်အဖြစ် သတ်မှတ်သင့်သည်။ အရေးကြီးသည့် သတင်းအချက်အလက်များအတွက် ပရော်ဖက်ရှင်နယ် လူသားဘာသာပြန်သူဝန်ဆောင်မှုကို အကြံပြုပါသည်။ ဤဘာသာပြန်ချက်ကို အသုံးပြုခြင်းမှ ဖြစ်ပေါ်လာသော နားလည်မှုကွာခြားမှုများ သို့မဟုတ် မမှန်ကန်သော အသုံးပြုမှုများအတွက် ကျွန်ုပ်တို့ တာဝန်မခံပါ။
<!-- CO-OP TRANSLATOR DISCLAIMER END -->