# החלקה על CartPole

הבעיה שפתרנו בשיעור הקודם עשויה להיראות כמו בעיית צעצוע, שאינה ממש ישימה בתרחישים מהעולם האמיתי. אין זה כך, משום שבעיות רבות מהעולם האמיתי חולקות גם הן את התרחיש הזה — כולל משחק שחמט או גו. הן דומות, כי גם לנו יש לוח עם כללים נתונים ו **מצב בדיד**.

## [בוחן לפני השיעור](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## מבוא

בשיעור זה ניישם את אותם עקרונות של Q-Learning על בעיה עם **מצב רציף**, כלומר, מצב המיוצג באמצעות מספר ממשי אחד או יותר. נעסוק בבעיה הבאה:

> **בעיה**: אם פיטר רוצה לברוח מהזאב, עליו להיות מסוגל לנוע מהר יותר. נראה כיצד פיטר יכול ללמוד להחליק, ובפרט לשמור על שיווי משקל, באמצעות Q-Learning.

![הבריחה הגדולה!](../../../../translated_images/he/escape.18862db9930337e3.webp)

> פיטר וחבריו נעשים יצירתיים כדי לברוח מהזאב! התמונה מאת [Jen Looper](https://twitter.com/jenlooper)

נשתמש בגרסה פשוטה של בעיית איזון המכונה **CartPole** בעיה. בעולם CartPole יש לנו עגלה אופקית שיכולה לנוע שמאלה או ימינה, והמטרה היא לאזן מוט אנכי מעליה.

<img alt="a cartpole" src="../../../../translated_images/he/cartpole.b5609cc0494a14f7.webp" width="200"/>

## דרישות מקדימות

בשיעור זה נשתמש ב־ **Gymnasium** (היורשת המתוחזקת של OpenAI Gym הישנה) כדי לדמות **סביבות**. אפשר להריץ את הקוד של השיעור הזה באופן מקומי (למשל, מתוך Visual Studio Code או Jupyter Notebook), ובמקרה כזה יצירת סביבה באמצעות `render_mode="human"` פותחת את הסימולציה בחלון חדש. כשמריצים בסביבה ללא ממשק תצוגה או בענן, יש להשמיט את `render_mode` במהלך האימון, או להשתמש ב־ `render_mode="rgb_array"` כדי ללכוד פריימים כתמונות.

## Gymnasium

בשיעור הקודם, כללי המשחק והמצב הוגדרו באמצעות ה־ `Board` מחלקה שהגדרנו בעצמנו. כאן נשתמש ב־ **סביבת סימולציה**, שתדמה את הפיזיקה של מוט האיזון. אחת מספריות הסימולציה הפופולריות ביותר לאימון אלגוריתמים של למידת חיזוק היא [Gymnasium](https://gymnasium.farama.org/), המתוחזקת על ידי [Farama Foundation](https://farama.org/). באמצעות Gymnasium, אפשר ליצור **סביבות**, מגוונות, מבעיות בקרה קלאסיות כמו CartPole ועד למשחקי Atari.

> **הערה**: אפשר לעיין בסביבות בקרה קלאסיות נוספות בתיעוד של [Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

ראשית, נתקין את Gymnasium (כולל את התוספת `classic-control` הנדרשת לרינדור של CartPole) ונייבא את הספריות הדרושות (בלוק קוד 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## תרגיל — אתחול סביבת CartPole

כדי לעבוד עם בעיית איזון CartPole, עלינו לאתחל את הסביבה המתאימה. לכל סביבה יש:

- **מרחב תצפיות** שמגדיר את מבנה המידע שאנו מקבלים מהסביבה. בבעיית CartPole, אנחנו מקבלים את מיקום המוט, את מהירותו וערכים נוספים.

- **מרחב פעולות** שמגדיר את הפעולות האפשריות. במקרה שלנו, מרחב הפעולות בדיד ומורכב משתי פעולות — **שמאלה** ו־ **ימינה**. (בלוק קוד 2)

1. כדי לאתחל את הסביבה עם חלון תצוגה מקומי, העבירו `render_mode="human"` אל `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

כדי לראות כיצד הסביבה פועלת, נריץ סימולציה קצרה של 100 צעדים. בכל צעד נספק אחת מהפעולות שיש לבצע — בסימולציה הזו פשוט נבחר פעולה באקראי מתוך `action_space`. 

1. הריצו את הקוד שלהלן ובדקו מה מתקבל. מכיוון שהסביבה נוצרה באמצעות `render_mode="human"`, Gymnasium מציגה כל צעד באופן אוטומטי — אין צורך לקרוא ל־ `env.render()` באופן ידני. אפסו את הסביבה בכל פעם שאפיזודה מסתיימת (`terminated or truncated`).

    ✅ מומלץ להריץ את הקוד הזה בהתקנת Python מקומית! (בלוק קוד 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    אתם אמורים לראות משהו דומה לתמונה הזו:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. במהלך הסימולציה, עלינו לקבל תצפיות כדי להחליט כיצד לפעול. ב־Gymnasium, `reset()` מחזירה `(observation, info)`, ו־ `step()` מחזירה חמישה ערכים: התצפיות הנוכחיות, תגמול, `terminated` דגל (המציין שהמוט נפל או שהעגלה חרגה מהגבולות), דגל `truncated` דגל (המציין שהאפיזודה הגיעה למגבלת מספר הצעדים המרבי), ומילון `info` . אפיזודה מסתיימת כאשר אחד מהתנאים הבאים מתקיים: `terminated` או `truncated` הוא אמת `True`: (בלוק קוד 4)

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

    בפלט של המחברת תראו משהו דומה לזה:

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

    וקטור התצפיות שמוחזר בכל צעד בסימולציה מכיל את הערכים הבאים:
    - מיקום העגלה
    - מהירות העגלה
    - זווית המוט
    - קצב הסיבוב של המוט

1. קבלו את הערכים המזעריים והמרביים של המספרים האלה: (בלוק קוד 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    ייתכן שתשימו לב גם שערך התגמול בכל צעד בסימולציה הוא תמיד 1. הסיבה לכך היא שהמטרה שלנו היא לשרוד זמן רב ככל האפשר, כלומר להשאיר את המוט במצב אנכי במידה סבירה למשך הזמן הארוך ביותר.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## דיסקרטיזציה של מצבים

ב־Q-Learning, עלינו לבנות טבלת Q שמגדירה מה לעשות בכל מצב. כדי שנוכל לעשות זאת, המצב צריך להיות **בדיד**, ליתר דיוק, עליו להכיל מספר סופי של ערכים בדידים. לכן עלינו איכשהו **לבצע דיסקרטיזציה של** התצפיות שלנו ולמפות אותן לקבוצה סופית של מצבים.

יש כמה דרכים לעשות זאת:

- **חלוקה לתאים**. אם ידוע לנו הטווח של ערך מסוים, אפשר לחלק את הטווח למספר **תאים**, ואז להחליף את הערך במספר התא שאליו הוא שייך. אפשר לעשות זאת באמצעות שיטת numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . במקרה כזה נדע בדיוק את גודל המצב, כי הוא יהיה תלוי במספר התאים שנבחר לדיסקרטיזציה.
  
✅ אפשר להשתמש באינטרפולציה ליניארית כדי להעביר את הערכים לטווח סופי כלשהו (למשל, מ־‎-20 עד 20), ולאחר מכן להמיר את המספרים לשלמים באמצעות עיגול. כך יש לנו מעט פחות שליטה בגודל המצב, במיוחד אם איננו יודעים את הטווחים המדויקים של ערכי הקלט. לדוגמה, במקרה שלנו ל־2 מתוך 4 הערכים אין גבולות עליונים/ותחתונים לערכים שלהם, וכתוצאה מכך עלול להתקבל מספר אינסופי של מצבים.

בדוגמה שלנו נבחר בגישה השנייה. כפי שתבחינו בהמשך, למרות שאין גבולות עליונים/ותחתונים מוגדרים, ערכים אלה כמעט אף פעם אינם חורגים מטווחים סופיים מסוימים, ולכן מצבים עם ערכים קיצוניים יהיו נדירים מאוד.

1. הנה הפונקציה שתקבל את התצפית מהמודל שלנו ותפיק טַפְּלֶת של 4 ערכים שלמים: (בלוק קוד 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. נבדוק גם שיטת דיסקרטיזציה נוספת באמצעות תאים: (בלוק קוד 7)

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

1. כעת נריץ סימולציה קצרה ונבחן את ערכי הסביבה הבדידים. אתם מוזמנים לנסות גם את `discretize` וגם את `discretize_bins` ולבדוק אם יש הבדל.

    ✅ discretize_bins מחזירה את מספר התא, שמתחיל מ־0. לכן, עבור ערכי משתנה הקלט בסביבות 0, היא מחזירה את המספר מאמצע הטווח (10). בפונקציית discretize לא הגבלנו את טווח ערכי הפלט, כך שהם יכולים להיות שליליים. לכן ערכי המצבים אינם מוזזים, ו־0 מתאים ל־0. (בלוק קוד 8)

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

    ✅ מכיוון שהשמטנו את `render_mode`, הסימולציה הזו פועלת ברקע ללא ממשק תצוגה וללא פתיחת חלון, ולכן היא מהירה הרבה יותר. העבירו את `render_mode="human"` אל `gym.make` אם ברצונכם לצפות בהרצה. במהלך לולאת האימון של Q-Learning נשתמש במצב ללא ממשק תצוגה.

## מבנה טבלת Q

בשיעור הקודם, המצב היה זוג פשוט של מספרים מ־0 עד 8, ולכן היה נוח לייצג את טבלת Q באמצעות טנזור numpy בממדים 8x8x2. אם נשתמש בדיסקרטיזציה לתאים, גם גודל וקטור המצב יהיה ידוע, ולכן נוכל להשתמש באותה גישה ולייצג את המצב כמערך בממדים 20x20x10x10x2 (כאשר 2 הוא הממד של מרחב הפעולות, והממדים הראשונים מתאימים למספר התאים שבחרנו להשתמש בהם עבור כל אחד מהפרמטרים במרחב התצפיות).

עם זאת, לפעמים הממדים המדויקים של מרחב התצפיות אינם ידועים. במקרה של פונקציית `discretize` ייתכן שלא נוכל לדעת בוודאות אם המצב שלנו נשאר בתוך גבולות מסוימים, כי לחלק מהערכים המקוריים אין גבולות. לכן נשתמש בגישה מעט שונה ונייצג את טבלת Q באמצעות מילון. 

1. השתמשו בזוג *(state,action)* כמפתח במילון, והערך יתאים לערך הרשומה בטבלת Q. (בלוק קוד 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    כאן נגדיר גם פונקציה `qvalues()`, שמחזירה רשימה של ערכי טבלת Q עבור מצב נתון, המתאימים לכל הפעולות האפשריות. אם הרשומה אינה קיימת בטבלת Q, נחזיר 0 כברירת מחדל.

## נתחיל ב־Q-Learning

כעת אנחנו מוכנים ללמד את פיטר לשמור על שיווי משקל!

1. ראשית, נגדיר כמה היפרפרמטרים: (בלוק קוד 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    כאן, `alpha` הוא **קצב הלמידה** שמגדיר עד כמה עלינו להתאים את הערכים הנוכחיים של טבלת Q בכל צעד. בשיעור הקודם התחלנו ב־1, ואז הפחתנו את `alpha` לערכים נמוכים יותר במהלך האימון. בדוגמה זו נשאיר אותו קבוע לשם הפשטות, ואפשר להתנסות בהתאמת הערכים `alpha` בהמשך.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### שיפור האלגוריתם

נוכל גם לשפר בשתי דרכים את האלגוריתם מהשיעור הקודם:

- **חישוב התגמול המצטבר הממוצע**, על פני מספר סימולציות. נדפיס את ההתקדמות כל 5,000 אפיזודות ונחשב את התגמול המצטבר הממוצע בכל חלון של 5,000 אפיזודות. ב־ `CartPole-v1`Gymnasium, אפיזודות יכולות להגיע עד 500 צעדים, וסף התגמול הרשום הוא **475**.
  
- **חישוב התוצאה המצטברת הממוצעת המרבית**, `Qmax`, ונשמור עותק של טבלת Q המתאימה לתוצאה זו (`Qbest`). במהלך האימון תבחינו לפעמים שהתוצאה המצטברת הממוצעת מתחילה לרדת, ולכן נרצה לשמור את הערכים של טבלת Q שמתאימים למודל הטוב ביותר שנצפה במהלך האימון.

1. אספו את כל התגמולים המצטברים בכל סימולציה לתוך `rewards` וקטור לצורך שרטוט בהמשך. (בלוק קוד 11)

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

מהתוצאות האלה תוכלו להבחין בכמה דברים:

- **השוואת ממוצעי האימון לסף**. במהלך האימון אנחנו עדיין מבצעים חקירה אקראית במשך (`1 - epsilon` מהזמן) ומחשבים ממוצע על פני 5,000 אפיזודות, ולכן ממוצעי האימון עשויים להיות נמוכים יותר מאשר בהערכת המדיניות שנלמדה באופן חמדני. כדי לבדוק אם המדיניות מגיעה לסף התגמול של `CartPole-v1`Gymnasium, שהוא **475** (מתוך 500 צעדים לכל היותר), העריכו את `Qbest` על פני 100 אפיזודות בלתי תלויות, ללא חקירה.
  
- **התגמול מתחיל לרדת**. לפעמים התגמול מתחיל לרדת, כלומר אנחנו עלולים להרוס ערכים שכבר נלמדו בטבלת Q ולהחליפם בערכים שמחמירים את המצב.

התופעה הזו נראית בבירור רב יותר כשמציגים את התקדמות האימון בגרף.

## שרטוט התקדמות האימון

במהלך האימון אספנו את ערך התגמול המצטבר בכל אחת מהאיטרציות אל תוך `rewards` וקטור. כך הוא נראה כשמציגים אותו מול מספר האיטרציה:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![התקדמות גולמית](../../../../translated_images/he/train_progress_raw.2adfdf2daea09c59.webp)

מהגרף הזה אי אפשר להסיק דבר, משום שבשל אופיו של תהליך האימון הסטוכסטי, משך האימונים משתנה מאוד. כדי להבין טוב יותר את הגרף הזה, אפשר לחשב את **הממוצע הנע** על פני סדרת ניסויים, נניח 100. אפשר לעשות זאת בקלות באמצעות `np.convolve`: (בלוק הקוד 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![התקדמות האימון](../../../../translated_images/he/train_progress_runav.c71694a8fa9ab359.webp)

## שינוי היפרפרמטרים

כדי להפוך את הלמידה ליציבה יותר, כדאי להתאים חלק מההיפרפרמטרים שלנו במהלך האימון. בפרט:

- **עבור קצב הלמידה**, `alpha`, אפשר להתחיל בערכים הקרובים ל-1, ואז להמשיך להקטין את הפרמטר. עם הזמן נקבל ערכי הסתברות טובים ב-Q-Table, ולכן כדאי לבצע התאמות קטנות ולא להחליף את הערכים לגמרי בחדשים.

- **הגדלת אפסילון**. ייתכן שנרצה להגדיל את ה `epsilon` בהדרגה, כדי לחקור פחות ולנצל יותר. כנראה שכדאי להתחיל בערך נמוך יותר של `epsilon`, ולהתקדם עד לערך הקרוב ל-1.

> **משימה 1**: שחקו עם ערכי ההיפרפרמטרים ובדקו אם תוכלו להשיג תגמול מצטבר גבוה יותר. עד כמה תוכלו להתקרב ל `CartPole-v1` סף התגמול של 475 (מקסימום 500)?

> **משימה 2**: העריכו את המדיניות שאימנתם (`Qbest`) במהלך 100 פרקים בלתי תלויים (כאשר החקירה כבויה) ובדקו אם התגמול הממוצע מגיע ל `CartPole-v1` סף של 475!

## צפייה בתוצאה בפעולה

מעניין יהיה לראות בפועל כיצד המודל המאומן מתנהג. נריץ את הסימולציה ונפעל לפי אותה אסטרטגיה לבחירת פעולות שבה השתמשנו במהלך האימון, תוך דגימה לפי התפלגות ההסתברות שב-Q-Table: (בלוק הקוד 13)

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

אתם אמורים לראות משהו כזה:

![מוט מטוטלת מאוזן על עגלה](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀אתגר

> **משימה 3**: כאן השתמשנו בעותק הסופי של Q-Table, שאולי אינו הטוב ביותר. זכרו ששמרנו את Q-Table שהשיגה את הביצועים הטובים ביותר במשתנה `Qbest` !! נסו את אותה הדוגמה עם Q-Table שהשיגה את הביצועים הטובים ביותר, על ידי העתקת `Qbest` אל `Q` ובדקו אם אתם מבחינים בהבדל.

> **משימה 4**: כאן לא בחרנו בכל שלב את הפעולה הטובה ביותר, אלא דגמנו לפי התפלגות ההסתברות המתאימה. האם יהיה הגיוני יותר לבחור תמיד בפעולה הטובה ביותר, בעלת הערך הגבוה ביותר ב-Q-Table? אפשר לעשות זאת באמצעות `np.argmax` פונקציה כדי למצוא את מספר הפעולה המתאים לערך הגבוה ביותר ב-Q-Table. ממשו את האסטרטגיה הזו ובדקו אם היא משפרת את האיזון.

## [בוחן לאחר ההרצאה](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## מטלה
[אימון מכונית הרים](assignment.md)

## סיכום

למדנו כעת כיצד לאמן סוכנים להשיג תוצאות טובות, פשוט על ידי מתן פונקציית תגמול שמגדירה את המצב הרצוי במשחק ומתן הזדמנות לחקור בתבונה את מרחב החיפוש. יישמנו בהצלחה את אלגוריתם Q-Learning בסביבות בדידות ורציפות, אך עם פעולות בדידות.

חשוב גם ללמוד מצבים שבהם מרחב הפעולות רציף, ומרחב התצפיות מורכב הרבה יותר, למשל תמונה של מסך משחק Atari. בבעיות כאלה עלינו לעיתים קרובות להשתמש בטכניקות מתקדמות יותר של למידת מכונה, כגון רשתות נוירונים, כדי להשיג תוצאות טובות. הנושאים המתקדמים יותר האלה יילמדו בקורס המתקדם יותר שלנו בתחום הבינה המלאכותית, שיוצע בקרוב.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->