# التزلج بعربة CartPole

قد تبدو المشكلة التي كنا نحلّها في الدرس السابق مشكلةً بسيطةً للتدريب، وليست قابلةً للتطبيق فعليًا في الحياة الواقعية. لكن هذا غير صحيح، لأن كثيرًا من مشكلات العالم الحقيقي تشترك في هذا النمط أيضًا، بما فيها لعب الشطرنج أو لعبة Go. وهي متشابهة لأن لدينا لوحةً ذات قواعد محددة و **حالة متقطعة**.

## [اختبار ما قبل الدرس](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## مقدمة

سنطبّق في هذا الدرس مبادئ التعلّم المعزّز بالقيم نفسها على مشكلة ذات **حالة مستمرة**, أي حالة تُحدَّد بعدد حقيقي واحد أو أكثر. سنتناول المشكلة التالية:

> **المشكلة**: إذا أراد بيتر الهروب من الذئب، فعليه أن يتمكن من التحرك بسرعة أكبر. سنرى كيف يمكن لبيتر أن يتعلم التزلج، وتحديدًا الحفاظ على توازنه، باستخدام التعلّم المعزّز بالقيم.

![الهروب الكبير!](../../../../translated_images/ar/escape.18862db9930337e3.webp)

> ابتكر بيتر وأصدقاؤه حيلةً للهروب من الذئب! الصورة من [Jen Looper](https://twitter.com/jenlooper)

سنستخدم نسخة مبسّطة من التوازن تُعرف باسم مشكلة **CartPole** في عالم CartPole، لدينا عربة أفقية يمكنها التحرك إلى اليسار أو اليمين، والهدف هو موازنة عمود رأسي فوق العربة.

<img alt="a cartpole" src="../../../../translated_images/ar/cartpole.b5609cc0494a14f7.webp" width="200"/>

## المتطلبات السابقة

سنستخدم في هذا الدرس **Gymnasium** (الخليفة الذي تتم صيانته لمكتبة OpenAI Gym القديمة) لمحاكاة **بيئات**. يمكنك تشغيل شيفرة هذا الدرس محليًا (مثلًا، من Visual Studio Code أو Jupyter Notebook)وفي هذه الحالة، يؤدي إنشاء بيئة باستخدام `render_mode="human"` إلى فتح المحاكاة في نافذة جديدة. عند التشغيل في بيئة سحابية أو بلا واجهة عرض، احذف `render_mode` أثناء التدريب أو استخدم `render_mode="rgb_array"` لالتقاط الإطارات كصور.

## Gymnasium

في الدرس السابق، كانت قواعد اللعبة والحالة محددة بواسطة `Board` الصنف الذي عرّفناه بأنفسنا. أما هنا فسنستخدم **بيئة محاكاة**, تحاكي الفيزياء الكامنة وراء عمود التوازن. ومن أشهر مكتبات المحاكاة لتدريب خوارزميات التعلّم المعزّز [Gymnasium](https://gymnasium.farama.org/)التي تتولى صيانتها [مؤسسة Farama](https://farama.org/). وباستخدام Gymnasium، يمكننا إنشاء **بيئات**, لمشكلات التحكم التقليدية مثل CartPole وألعاب Atari.

> **ملاحظة**: يمكنك استكشاف بيئات التحكم التقليدية الأخرى في [وثائق Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

أولًا، لنثبّت Gymnasium (بما في ذلك `classic-control` الإضافة اللازمة لعرض CartPole) ولنستورد المكتبات المطلوبة (كتلة التعليمات البرمجية 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## تمرين - تهيئة بيئة CartPole

للعمل على مشكلة موازنة عربة CartPole، نحتاج إلى تهيئة البيئة المناسبة. ترتبط كل بيئة بما يلي:

- **حيّز الملاحظات** الذي يحدد بنية المعلومات التي نتلقاها من البيئة. في مشكلة CartPole، نتلقى موضع العمود وسرعته وبعض القيم الأخرى.

- **حيّز الأفعال** الذي يحدد الأفعال الممكنة. حيّز الأفعال لدينا متقطع ويتألف من فعلين: **اليسار** و **اليمين**. (كتلة التعليمات البرمجية 2)

1. لتهيئة البيئة مع نافذة عرض محلية، مرّر `render_mode="human"` إلى `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

لمعرفة طريقة عمل البيئة، لنشغّل محاكاة قصيرة من 100 خطوة. في كل خطوة، نقدّم أحد الأفعال المطلوب تنفيذها؛ وفي هذه المحاكاة، نختار فعلًا عشوائيًا فحسب من `action_space`. 

1. شغّل الشيفرة أدناه ولاحظ النتيجة. بما أن البيئة أُنشئت باستخدام `render_mode="human"`، تعرض Gymnasium كل خطوة تلقائيًا، لذا لا حاجة إلى استدعاء `env.render()` يدويًا. أعد ضبط البيئة كلما انتهت حلقة (`terminated or truncated`).

    ✅ تذكّر أن الأفضل تشغيل هذه الشيفرة على تثبيت Python محلي! (كتلة التعليمات البرمجية 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    ينبغي أن ترى شيئًا مشابهًا لهذه الصورة:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. أثناء المحاكاة، نحتاج إلى الحصول على ملاحظات لنقرر كيفية التصرف. في Gymnasium، `reset()` تعيد `(observation, info)`، بينما `step()` تعيد خمس قيم: الملاحظات الحالية، ومكافأة، وعلامة `terminated` تشير إلى (سقوط العمود أو خروج العربة عن الحدود)، وعلامة `truncated` تشير إلى (بلوغ الحلقة الحد الأقصى للخطوات)، و `info` قاموس. تنتهي الحلقة إذا تحقق أيٌّ من `terminated` أو `truncated` كانت `True`: (كتلة التعليمات البرمجية 4)

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"{obs} -> {rew}")

    env.close()
    ```

    سترى شيئًا كهذا في مخرجات دفتر الملاحظات:

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    يتضمن متجه الملاحظات المُعاد في كل خطوة من المحاكاة القيم التالية:
    - موضع العربة
    - سرعة العربة
    - زاوية العمود
    - معدل دوران العمود

1. استخرج أصغر وأكبر قيمة لهذه الأعداد: (كتلة التعليمات البرمجية 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    قد تلاحظ أيضًا أن قيمة المكافأة في كل خطوة من المحاكاة تساوي دائمًا 1. والسبب هو أن هدفنا البقاء لأطول مدة ممكنة، أي إبقاء العمود في وضع رأسي إلى حد معقول لأطول وقت.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## تقطيع الحالة

في التعلّم المعزّز بالقيم، نحتاج إلى إنشاء جدول Q يحدد ما يجب فعله في كل حالة. وللتمكن من ذلك، يجب أن تكون الحالة **متقطعة**, وبعبارة أدق، يجب أن تحتوي على عدد محدود من القيم المتقطعة. لذلك نحتاج بطريقة ما إلى **تقطيع** ملاحظاتنا، وتحويلها إلى مجموعة محدودة من الحالات.

يمكننا فعل ذلك بعدة طرق:

- **تقسيم إلى فئات**. إذا عرفنا نطاق قيمة معينة، فيمكننا تقسيم هذا النطاق إلى عدد من **الفئات**, ثم استبدال القيمة برقم الفئة التي تنتمي إليها. ويمكن فعل ذلك باستخدام الدالة في numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) ‏. في هذه الحالة، سنعرف حجم الحالة بدقة، لأنه سيتوقف على عدد الفئات التي نختارها للتكميم.
  
✅ يمكننا استخدام الاستيفاء الخطي لتحويل القيم إلى نطاق محدود (مثلًا، من ‎-20 إلى 20)، ثم تحويل الأعداد إلى أعداد صحيحة بتقريبها. يمنحنا ذلك تحكمًا أقل قليلًا في حجم الحالة، وخصوصًا إذا لم نعرف النطاقات الدقيقة لقيم الإدخال. فعلى سبيل المثال، لا يوجد لقيمتين من القيم الأربع في حالتنا حد أعلى/أو حد أدنى، ما قد يؤدي إلى عدد لا نهائي من الحالات.

في مثالنا، سنختار الطريقة الثانية. وكما ستلاحظ لاحقًا، رغم عدم تحديد الحدود العليا/والدنيا، نادرًا ما تخرج هذه القيم عن نطاقات محدودة معينة، لذا ستكون الحالات ذات القيم المتطرفة نادرة جدًا.

1. إليك الدالة التي تأخذ الملاحظة من نموذجنا وتنتج مجموعة من 4 قيم صحيحة: (كتلة التعليمات البرمجية 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. لنستكشف أيضًا طريقة أخرى للتقطيع باستخدام الفئات: (كتلة التعليمات البرمجية 7)

    ```python
    def create_bins(i, num):
        return np.arange(num + 1) * (i[1] - i[0]) / num + i[0]

    print("Sample bins for interval (-5,5) with 10 bins\n", create_bins((-5, 5), 10))

    ints = [(-5, 5), (-2, 2), (-0.5, 0.5), (-2, 2)]  # intervals of values for each parameter
    nbins = [20, 20, 10, 10]  # number of bins for each parameter
    bins = [create_bins(ints[i], nbins[i]) for i in range(4)]

    def discretize_bins(x):
        return tuple(int(np.digitize(x[i], bins[i])) for i in range(4))
    ```

1. لنجري الآن محاكاة قصيرة ونلاحظ قيم البيئة المتقطعة. جرّب كلًا من `discretize` و `discretize_bins` ولا حظ إن كان هناك اختلاف.

    ✅ discretize_bins تعيد رقم الفئة، الذي يبدأ من 0. لذلك، بالنسبة إلى قيم متغير الإدخال القريبة من 0، تعيد الرقم الواقع في منتصف النطاق (10). في discretize، لم نهتم بنطاق قيم المخرجات، وسمحنا لها بأن تكون سالبة، لذا لا تُزاح قيم الحالة، ويقابل الصفرُ الصفرَ. (كتلة التعليمات البرمجية 8)

    ```python
    env = gym.make("CartPole-v1")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        # print(discretize_bins(obs))
        print(discretize(obs))

    env.close()
    ```

    ✅ بما أننا حذفنا `render_mode`، تعمل هذه المحاكاة في الخلفية دون واجهة عرض، وهذا أسرع بكثير. مرّر `render_mode="human"` إلى `gym.make` إذا أردت مشاهدة التنفيذ. سنستخدم هذا الوضع بلا واجهة عرض أثناء حلقة تدريب التعلّم المعزّز بالقيم.

## بنية جدول Q

في درسنا السابق، كانت الحالة زوجًا بسيطًا من الأعداد من 0 إلى 8، ولذلك كان من الملائم تمثيل جدول Q بموتر من numpy ذي الشكل 8x8x2. وإذا استخدمنا التقطيع إلى فئات، فسيكون حجم متجه حالتنا معلومًا أيضًا، لذا يمكننا استخدام النهج نفسه وتمثيل الحالة بمصفوفة ذات الشكل 20x20x10x10x2 (حيث يمثّل العدد 2 بُعد حيّز الأفعال، وتمثل الأبعاد الأولى عدد الفئات التي اخترنا استخدامها لكل معلمة في حيّز الملاحظات).

لكن أحيانًا لا تكون الأبعاد الدقيقة لحيّز الملاحظات معروفة. في حالة الدالة `discretize` ، قد لا نكون متأكدين أبدًا من بقاء حالتنا ضمن حدود معينة، لأن بعض القيم الأصلية غير محدودة. لذلك سنستخدم نهجًا مختلفًا قليلًا، ونمثل جدول Q بقاموس. 

1. استخدم الزوج *(الحالة، الفعل)* مفتاحًا للقاموس، وستكون القيمة المقابلة هي قيمة المدخل في جدول Q. (كتلة التعليمات البرمجية 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    نعرّف هنا أيضًا دالة `qvalues()`، تعيد قائمة بقيم جدول Q لحالة معيّنة، بما يقابل جميع الأفعال الممكنة. وإذا لم يكن المدخل موجودًا في جدول Q، فسنُعيد 0 بوصفها القيمة الافتراضية.

## لنبدأ التعلّم المعزّز بالقيم

أصبحنا الآن مستعدين لتعليم بيتر كيفية الحفاظ على توازنه!!

1. أولًا، لنضبط بعض المعلمات الفائقة: (كتلة التعليمات البرمجية 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    هنا، `alpha` هو **معدل التعلّم** الذي يحدد مدى تعديلنا للقيم الحالية في جدول Q في كل خطوة. في الدرس السابق، بدأنا بالقيمة 1 ثم خفّضنا `alpha` إلى قيم أقل أثناء التدريب. في هذا المثال، سنبقيه ثابتًا للتبسيط، ويمكنك تجربة تعديل قيم `alpha` لاحقًا.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### تحسين الخوارزمية

يمكننا أيضًا إدخال تحسينين على خوارزميتنا من الدرس السابق:

- **حساب متوسط المكافأة التراكمية**, على امتداد عدد من المحاكاة. سنطبع التقدم كل 5000 حلقة، ونحسب متوسط المكافأة التراكمية لكل نافذة من 5000 حلقة. في Gymnasium، يمكن أن تصل الحلقات إلى 500 خطوة، وحد المكافأة المسجل هو `CartPole-v1`475 **475**.
  
- **حساب أعلى متوسط للنتيجة التراكمية**, `Qmax`وسنحفظ نسخة من جدول Q الموافق لهذه النتيجة (`Qbest`). عند تشغيل التدريب، ستلاحظ أحيانًا أن متوسط النتيجة التراكمية يبدأ بالانخفاض، ونريد الاحتفاظ بقيم جدول Q التي تقابل أفضل نموذج تمت ملاحظته أثناء التدريب.

1. اجمع كل المكافآت التراكمية في كل محاكاة ضمن متجه `rewards` لرسمها لاحقًا. (كتلة التعليمات البرمجية 11)

    ```python
    def probs(v, eps=1e-4):
        v = v - v.min() + eps
        v = v / v.sum()
        return v

    env = gym.make("CartPole-v1")
    Qmax = 0
    Qbest = {}
    cum_rewards = []
    rewards = []

    for epoch in range(100000):
        obs, info = env.reset()
        terminated = False
        truncated = False
        cum_reward = 0

        # == do the simulation ==
        while not (terminated or truncated):
            s = discretize(obs)
            if random.random() < epsilon:
                # exploitation - choose an action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions, weights=v)[0]
            else:
                # exploration - choose a random action
                a = random.choice(actions)

            obs, rew, terminated, truncated, info = env.step(a)
            cum_reward += rew
            ns = discretize(obs)
            future_q = 0 if terminated else max(qvalues(ns))
            Q[(s, a)] = (1 - alpha) * Q.get((s, a), 0) + alpha * (rew + gamma * future_q)

        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)

        # == Periodically print results and calculate average reward ==
        if (epoch + 1) % 5000 == 0:
            avg_reward = np.mean(cum_rewards)
            print(f"{epoch + 1}: {avg_reward:.2f}, alpha={alpha}, epsilon={epsilon}")
            if avg_reward > Qmax:
                Qmax = avg_reward
                Qbest = Q.copy()
            cum_rewards = []

    env.close()
    ```

من النتائج، قد تلاحظ ما يلي:

- **مقارنة متوسطات التدريب بالحد**. أثناء التدريب، نواصل الاستكشاف العشوائي بنسبة (`1 - epsilon` من الوقت) ونحسب المتوسط على 5000 حلقة، لذا قد تكون متوسطات التدريب أقل من متوسط تقييم السياسة المتعلَّمة بطريقة جشعة. للتحقق مما إذا كانت السياسة تبلغ حد المكافأة المسجل في `CartPole-v1`، وهو **475** (من أصل 500 خطوة كحد أقصى)، قيّم `Qbest` على امتداد 100 حلقة مستقلة دون استكشاف.
  
- **بدء انخفاض المكافأة**. أحيانًا تبدأ المكافأة بالانخفاض، وهذا يعني أننا قد «نفسد» القيم التي تعلمناها بالفعل في جدول Q باستبدالها بقيم تجعل الوضع أسوأ.

يتضح هذا الأمر أكثر عند رسم تقدم التدريب.

## رسم تقدم التدريب

جمعنا أثناء التدريب قيمة المكافأة التراكمية في كل تكرار ضمن متجه `rewards` . إليك شكلها عند رسمها مقابل رقم التكرار:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![التقدم الأولي](../../../../translated_images/ar/train_progress_raw.2adfdf2daea09c59.webp)

من هذا الرسم البياني، لا يمكن استنتاج أي شيء، لأن طول جلسات التدريب يتفاوت كثيرًا بحكم الطبيعة العشوائية لعملية التدريب. ولجعل هذا الرسم البياني أكثر دلالة، يمكننا حساب **المتوسط الجاري** على سلسلة من التجارب، لنقل 100 تجربة. ويمكن تنفيذ ذلك بسهولة باستخدام `np.convolve`: (كتلة التعليمات البرمجية 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![التقدم في التدريب](../../../../translated_images/ar/train_progress_runav.c71694a8fa9ab359.webp)

## تغيير المعلمات الفائقة

لجعل التعلّم أكثر استقرارًا، من المنطقي ضبط بعض معلماتنا الفائقة أثناء التدريب. وعلى وجه الخصوص:

- **بالنسبة إلى معدل التعلّم**, `alpha`، يمكننا البدء بقيم قريبة من 1، ثم مواصلة خفض المعلمة. وبمرور الوقت، سنحصل على قيم احتمالية جيدة في Q-Table، لذا ينبغي أن نجري عليها تعديلات طفيفة، لا أن نستبدلها بالكامل بقيم جديدة.

- **زيادة epsilon**. قد نرغب في زيادة `epsilon` ببطء، لكي نستكشف بدرجة أقل ونستغل بدرجة أكبر. ومن المرجح أن يكون من المنطقي البدء بقيمة أقل لـ `epsilon`، ثم رفعها تدريجيًا إلى ما يقارب 1.

> **المهمة 1**: جرّب قيمًا مختلفة للمعلمات الفائقة وانظر إن كان بإمكانك تحقيق مكافأة تراكمية أعلى. ما مدى قربك من `CartPole-v1` عتبة المكافأة البالغة 475 (حد أقصى 500)?

> **المهمة 2**: قيّم السياسة التي درّبتها (`Qbest`) على مدى 100 حلقة مستقلة (مع إيقاف الاستكشاف) وتحقق مما إذا كان متوسط المكافأة يبلغ `CartPole-v1` عتبة 475!

## مشاهدة النتيجة عمليًا

سيكون من الممتع أن نرى فعليًا كيف يتصرف النموذج المدرَّب. لنشغّل المحاكاة ونتّبع استراتيجية اختيار الإجراء نفسها المستخدمة أثناء التدريب، مع أخذ عينات وفقًا للتوزيع الاحتمالي في Q-Table: (كتلة التعليمات البرمجية 13)

```python
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    s = discretize(obs)
    v = probs(np.array(qvalues(s)))
    a = random.choices(actions, weights=v)[0]
    obs, _, terminated, truncated, info = env.step(a)

env.close()
```

ينبغي أن ترى شيئًا كهذا:

![عمود توازن](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀تحدٍّ

> **المهمة 3**: استخدمنا هنا النسخة النهائية من Q-Table، والتي قد لا تكون الأفضل. تذكّر أننا حفظنا أفضل Q-Table أداءً في `Qbest` المتغير! جرّب المثال نفسه باستخدام Q-Table الأفضل أداءً، وذلك بنسخ `Qbest` إلى `Q` وانظر إن كنت ستلاحظ الفرق.

> **المهمة 4**: لم نكن نختار أفضل إجراء في كل خطوة، بل كنا نأخذ عينة وفقًا للتوزيع الاحتمالي المقابل. فهل سيكون من الأفضل اختيار الإجراء الأفضل دائمًا، أي الإجراء ذي أعلى قيمة في Q-Table؟ يمكن فعل ذلك باستخدام `np.argmax` دالة للعثور على رقم الإجراء المقابل لأعلى قيمة في Q-Table. نفّذ هذه الاستراتيجية وانظر إن كانت تحسّن عملية موازنة العمود.

## [اختبار ما بعد المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## الواجب
[درّب سيارة الجبل](assignment.md)

## الخلاصة

لقد تعلمنا الآن كيفية تدريب الوكلاء على تحقيق نتائج جيدة، وذلك بمجرد تزويدهم بدالة مكافأة تحدد الحالة المطلوبة للعبة، ومنحهم فرصة لاستكشاف فضاء البحث بذكاء. وقد طبّقنا بنجاح خوارزمية Q-Learning في البيئات المتقطعة والمستمرة، مع إجراءات متقطعة.

ومن المهم أيضًا دراسة الحالات التي تكون فيها حالة الإجراء مستمرة، ويكون فيها فضاء الملاحظات أكثر تعقيدًا بكثير، مثل صورة شاشة لعبة Atari. وغالبًا ما نحتاج في هذه المسائل إلى استخدام تقنيات تعلّم آلي أكثر قوة، مثل الشبكات العصبية، لتحقيق نتائج جيدة. وهذه الموضوعات الأكثر تقدمًا هي محور دورة الذكاء الاصطناعي المتقدمة التي سنقدمها مستقبلًا.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->