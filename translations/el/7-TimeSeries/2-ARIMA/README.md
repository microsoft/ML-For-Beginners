# Πρόβλεψη χρονοσειρών με ARIMA

Στο προηγούμενο μάθημα μάθατε λίγα πράγματα για την πρόβλεψη χρονοσειρών και φορτώσατε ένα σύνολο δεδομένων που δείχνει τις διακυμάνσεις του ηλεκτρικού φορτίου σε μια χρονική περίοδο.

[![Εισαγωγή στο ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Κάντε κλικ στην παραπάνω εικόνα για να δείτε ένα βίντεο: Μια σύντομη εισαγωγή στα μοντέλα ARIMA. Το παράδειγμα παρουσιάζεται σε R, αλλά οι έννοιες είναι καθολικές.

## [Κουίζ πριν από το μάθημα](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Εισαγωγή

Σε αυτό το μάθημα θα ανακαλύψετε έναν συγκεκριμένο τρόπο κατασκευής μοντέλων με [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Τα μοντέλα ARIMA είναι ιδιαίτερα κατάλληλα για την προσαρμογή σε δεδομένα που εμφανίζουν [μη στασιμότητα](https://wikipedia.org/wiki/Stationary_process).

## Γενικές έννοιες

Για να μπορέσετε να εργαστείτε με το ARIMA, χρειάζεται να γνωρίζετε ορισμένες έννοιες:

- 🎓 **Στασιμότητα**. Στο στατιστικό πλαίσιο, στασιμότητα σημαίνει ότι η κατανομή των δεδομένων δεν αλλάζει όταν αυτά μετατοπίζονται στον χρόνο. Τα μη στάσιμα δεδομένα παρουσιάζουν διακυμάνσεις λόγω τάσεων, οι οποίες πρέπει να μετασχηματιστούν για να αναλυθούν. Για παράδειγμα, η εποχικότητα μπορεί να προκαλέσει διακυμάνσεις στα δεδομένα και να εξαλειφθεί με τη διαδικασία της «εποχικής διαφοροποίησης».

- 🎓 **[Διαφοροποίηση](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Στο στατιστικό πλαίσιο, η διαφοροποίηση δεδομένων είναι η διαδικασία μετασχηματισμού μη στάσιμων δεδομένων σε στάσιμα, με την αφαίρεση της μη σταθερής τάσης τους. «Η διαφοροποίηση αφαιρεί τις μεταβολές στο επίπεδο μιας χρονοσειράς, εξαλείφοντας την τάση και την εποχικότητα και, κατά συνέπεια, σταθεροποιώντας τον μέσο όρο της χρονοσειράς.» [Άρθρο των Shixiong κ.ά.](https://arxiv.org/abs/1904.07632)

## Το ARIMA στο πλαίσιο των χρονοσειρών

Ας αναλύσουμε τα μέρη του ARIMA για να κατανοήσουμε καλύτερα πώς μας βοηθά να μοντελοποιούμε χρονοσειρές και να κάνουμε προβλέψεις για αυτές.

- **AR — για AutoRegressive (αυτοπαλίνδρομο)**. Τα αυτοπαλίνδρομα μοντέλα, όπως υποδηλώνει το όνομά τους, κοιτούν προς τα πίσω στον χρόνο για να αναλύσουν προηγούμενες τιμές των δεδομένων σας και να κάνουν υποθέσεις σχετικά με αυτές. Αυτές οι προηγούμενες τιμές ονομάζονται «υστερήσεις». Ένα παράδειγμα είναι δεδομένα που δείχνουν τις μηνιαίες πωλήσεις μολυβιών. Το σύνολο πωλήσεων κάθε μήνα θα θεωρούνταν «μεταβλητή εξέλιξης» στο σύνολο δεδομένων. Αυτό το μοντέλο διαμορφώνεται έτσι ώστε «η μεταβλητή εξέλιξης ενδιαφέροντος να παλινδρομείται ως προς τις δικές της υστερημένες (δηλαδή προηγούμενες) τιμές». [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — για Integrated (ολοκληρωμένο)**. Σε αντίθεση με τα παρόμοια μοντέλα «ARMA», το «I» στο ARIMA αναφέρεται στην *[ολοκληρωμένη](https://wikipedia.org/wiki/Order_of_integration)* διάσταση. Τα δεδομένα είναι «ολοκληρωμένα» όταν εφαρμόζονται βήματα διαφοροποίησης για την εξάλειψη της μη στασιμότητας.

- **MA — για Moving Average (κινητό μέσο όρο)**. Η [κινητού μέσου όρου](https://wikipedia.org/wiki/Moving-average_model) διάσταση αυτού του μοντέλου αναφέρεται στη μεταβλητή εξόδου, η οποία προσδιορίζεται παρατηρώντας τις τρέχουσες και τις προηγούμενες τιμές των υστερήσεων.

Συμπερασματικά: το ARIMA χρησιμοποιείται για να προσαρμόσει ένα μοντέλο όσο το δυνατόν πιο κοντά στην ιδιαίτερη μορφή των δεδομένων χρονοσειράς.

## Άσκηση — κατασκευή μοντέλου ARIMA

Ανοίξτε τον φάκελο [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) σε αυτό το μάθημα και βρείτε το αρχείο [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Εκτελέστε το σημειωματάριο για να φορτώσετε τη `statsmodels` βιβλιοθήκη Python· θα τη χρειαστείτε για τα μοντέλα ARIMA.

1. Φορτώστε τις απαραίτητες βιβλιοθήκες

1. Τώρα, φορτώστε μερικές ακόμη βιβλιοθήκες που είναι χρήσιμες για την απεικόνιση των δεδομένων:

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. Φορτώστε τα δεδομένα από το αρχείο `/data/energy.csv` σε ένα DataFrame της Pandas και ρίξτε μια ματιά:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Σχεδιάστε όλα τα διαθέσιμα δεδομένα ενέργειας από τον Ιανουάριο του 2012 έως τον Δεκέμβριο του 2014. Δεν θα πρέπει να υπάρχουν εκπλήξεις, καθώς είδαμε αυτά τα δεδομένα στο προηγούμενο μάθημα:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Τώρα, ας κατασκευάσουμε ένα μοντέλο!

### Δημιουργία συνόλων δεδομένων εκπαίδευσης και δοκιμής

Διαχωρίστε τις ωριαίες μετρήσεις με βάση τον χρόνο, χωρίς ανακάτεμα. Ξεκινήστε με τις παλαιότερες μετρήσεις για την εκπαίδευση και, στη συνέχεια, ελέγξτε τις προβλέψεις σε σχέση με τις μεταγενέστερες μετρήσεις, οι οποίες δεν ήταν ακόμη διαθέσιμες όταν έγινε κάθε πρόβλεψη.

1. Χρησιμοποιήστε την περίοδο από την 1η Νοεμβρίου έως τις 29 Δεκεμβρίου 2014 για την εκπαίδευση. Κρατήστε τις τελευταίες 48 ώρες, δηλαδή τις 30 και 31 Δεκεμβρίου, για τη δοκιμή:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Οπτικοποιήστε τις διαφορές:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![δεδομένα εκπαίδευσης και δοκιμής](../../../../translated_images/el/train-test.8928d14e5b91fc94.webp)

### Προετοιμασία των δεδομένων για εκπαίδευση

Τώρα πρέπει να προετοιμάσετε τα δεδομένα για εκπαίδευση, φιλτράροντας και κλιμακώνοντάς τα. Φιλτράρετε το σύνολο δεδομένων ώστε να περιλαμβάνει μόνο τις χρονικές περιόδους και τις στήλες που χρειάζεστε και κλιμακώστε τα δεδομένα, ώστε οι τιμές τους να βρίσκονται στο διάστημα 0–1.

1. Φιλτράρετε το αρχικό σύνολο δεδομένων ώστε κάθε σύνολο να περιλαμβάνει μόνο τις προαναφερθείσες χρονικές περιόδους και μόνο την απαραίτητη στήλη «load», μαζί με την ημερομηνία:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Μπορείτε να δείτε τις διαστάσεις των δεδομένων:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Κλιμακώστε τα δεδομένα ώστε να βρίσκονται στο εύρος (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Οπτικοποιήστε τα αρχικά και τα κλιμακωμένα δεδομένα:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![αρχικά](../../../../translated_images/el/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/el/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Τώρα που έχετε προσαρμόσει την κλιμάκωση των δεδομένων, μπορείτε να κλιμακώσετε τα δεδομένα δοκιμής:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Υλοποίηση του ARIMA

Ήρθε η ώρα να υλοποιήσετε το ARIMA! Τώρα θα χρησιμοποιήσετε τη `statsmodels` βιβλιοθήκη που εγκαταστήσατε νωρίτερα.

Τώρα πρέπει να ακολουθήσετε μερικά βήματα

   1. Ορίστε το μοντέλο καλώντας τη `SARIMAX()` και περνώντας τις παραμέτρους του μοντέλου: τις παραμέτρους p, d και q, καθώς και τις παραμέτρους P, D και Q.
   2. Προετοιμάστε το μοντέλο για τα δεδομένα εκπαίδευσης καλώντας τη συνάρτηση fit() συνάρτηση.
   3. Κάντε προβλέψεις καλώντας τη `forecast()` συνάρτηση και καθορίζοντας τον αριθμό των βημάτων (που `horizon`) θα προβλεφθούν.

> 🎓 Σε τι χρησιμεύουν όλες αυτές οι παράμετροι; Σε ένα μοντέλο ARIMA χρησιμοποιούνται 3 παράμετροι για τη μοντελοποίηση των κύριων χαρακτηριστικών μιας χρονοσειράς: της εποχικότητας, της τάσης και του θορύβου. Αυτές οι παράμετροι είναι:

`p`: η παράμετρος που σχετίζεται με την αυτοπαλίνδρομη διάσταση του μοντέλου και ενσωματώνει *προηγούμενες* τιμές.
`d`: η παράμετρος που σχετίζεται με το ολοκληρωμένο μέρος του μοντέλου και επηρεάζει τον βαθμό *διαφοροποίησης* (🎓 θυμάστε τη διαφοροποίηση 👆;) που θα εφαρμοστεί σε μια χρονοσειρά.
`q`: η παράμετρος που σχετίζεται με το μέρος κινητού μέσου όρου του μοντέλου.

> Σημείωση: Αν τα δεδομένα σας έχουν εποχικότητα —όπως συμβαίνει εδώ— χρησιμοποιούμε ένα εποχικό μοντέλο ARIMA (SARIMA). Σε αυτήν την περίπτωση πρέπει να χρησιμοποιήσετε ένα ακόμη σύνολο παραμέτρων: `P`, `D`, και `Q` οι οποίες περιγράφουν τις ίδιες συσχετίσεις με τις `p`, `d`, και `q`, αλλά αντιστοιχούν στα εποχικά στοιχεία του μοντέλου.

1. Ξεκινήστε ορίζοντας την τιμή του ορίζοντα πρόβλεψης που προτιμάτε. Ας δοκιμάσουμε 3 ώρες:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Η επιλογή των καλύτερων τιμών για τις παραμέτρους ενός μοντέλου ARIMA μπορεί να είναι δύσκολη, καθώς είναι κάπως υποκειμενική και χρονοβόρα. Μπορείτε να εξετάσετε το ενδεχόμενο να χρησιμοποιήσετε μια `auto_arima()` συνάρτηση από τη [`pyramid` βιβλιοθήκη](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Προς το παρόν, δοκιμάστε μερικές χειροκίνητες επιλογές για να βρείτε ένα καλό μοντέλο.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Εμφανίζεται ένας πίνακας αποτελεσμάτων.

Δημιουργήσατε το πρώτο σας μοντέλο! Τώρα πρέπει να βρούμε έναν τρόπο να το αξιολογήσουμε.

### Αξιολόγηση του μοντέλου σας

Η παραπάνω σύνοψη περιγράφει την προσαρμογή στα δεδομένα εκπαίδευσης. Για να δείτε πόσο καλά προβλέπει το μοντέλο τις επόμενες ώρες, χρησιμοποιήστε την **αξιολόγηση με κυλιόμενη πρόβλεψη**. Ο παρακάτω βρόχος προσαρμόζει ένα μοντέλο στις πιο πρόσφατες 720 ωριαίες μετρήσεις και προβλέπει τις επόμενες τρεις ώρες, πριν δει τις αντίστοιχες τιμές φορτίου.

Μετά από κάθε πρόβλεψη, προσθέστε μόνο την πρώτη νέα παρατηρημένη τιμή φορτίου και αφαιρέστε την παλαιότερη μέτρηση. Η επόμενη πρόβλεψη ξεκινά μία ώρα αργότερα, όχι τρεις ώρες αργότερα. Έτσι το παράθυρο εκπαίδευσης διατηρεί το ίδιο μέγεθος, αν και η επαναπροσαρμογή σε κάθε βήμα απαιτεί χρόνο.

1. Αρχικά, δημιουργήστε ένα σημείο δεδομένων δοκιμής για κάθε βήμα HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | φορτίο | φορτίο+1 | φορτίο+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Κάντε προβλέψεις για τα δεδομένα δοκιμής σας χρησιμοποιώντας αυτήν την προσέγγιση κυλιόμενου παραθύρου, σε έναν βρόχο με μήκος ίσο με το μήκος των δεδομένων δοκιμής:

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    Μπορείτε να παρακολουθήσετε τη διαδικασία εκπαίδευσης:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Συγκρίνετε τις προβλέψεις με το πραγματικό φορτίο:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Έξοδος
    |     |            | χρονική σήμανση | ώρα   | πρόβλεψη | πραγματική τιμή   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Έλεγχος ακρίβειας μοντέλου

Ελέγξτε την ακρίβεια του μοντέλου σας υπολογίζοντας το μέσο απόλυτο ποσοστιαίο σφάλμα (MAPE) σε όλες τις προβλέψεις.

> **🧮 Δείξτε μου τα μαθηματικά**
>
> ![MAPE](../../../../translated_images/el/mape.fd87bbaf4d346846.webp)
>
>  [Το MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) χρησιμοποιείται για την αποτύπωση της ακρίβειας των προβλέψεων ως λόγου, όπως ορίζεται στον παραπάνω τύπο. Η διαφορά μεταξύ της πραγματικής<sub>τιμής t</sub> και της προβλεπόμενης<sub>τιμής t</sub> διαιρείται με την πραγματική<sub>τιμή t</sub>. «Η απόλυτη τιμή αυτού του υπολογισμού αθροίζεται για κάθε χρονικό σημείο πρόβλεψης και διαιρείται με τον αριθμό των προσαρμοσμένων σημείων n.» [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Γράψτε την εξίσωση σε κώδικα:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Υπολογίστε το MAPE ενός βήματος:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE πρόβλεψης ενός βήματος: 0.5570581332313952 %

1. Εκτυπώστε το MAPE της πρόβλεψης πολλαπλών βημάτων:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Όσο χαμηλότερο είναι το MAPE, τόσο το καλύτερο. Ως σημείο αναφοράς, δοκιμάστε να προβλέψετε το τελευταίο παρατηρημένο φορτίο και για τις τρεις ώρες κάθε πρόβλεψης. Συγκρίνετε το σφάλμα του με το σφάλμα του μοντέλου για τις ίδιες ώρες δοκιμής, έναν ορίζοντα πρόβλεψης κάθε φορά.

1. Όπως πάντα, είναι ευκολότερο να δούμε οπτικά μια τέτοια μέτρηση ακρίβειας, οπότε ας τη σχεδιάσουμε:

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![ένα μοντέλο χρονοσειράς](../../../../translated_images/el/accuracy.2c47fe1bf15f44b3.webp)

Σε ποια σημεία η πρόβλεψη ακολουθεί στενά το φορτίο και σε ποια δεν αποτυπώνει μια κορύφωση;

---

## 🚀Πρόκληση

Ερευνήστε τους τρόπους ελέγχου της ακρίβειας ενός μοντέλου χρονοσειράς. Σε αυτό το μάθημα αναφερθήκαμε στο MAPE, αλλά υπάρχουν άλλες μέθοδοι που θα μπορούσατε να χρησιμοποιήσετε; Αναζητήστε τις και προσθέστε σημειώσεις. Μπορείτε να βρείτε ένα χρήσιμο έγγραφο [εδώ](https://otexts.com/fpp2/accuracy.html)

## [Κουίζ μετά το μάθημα](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Επανάληψη και αυτομελέτη

Αυτό το μάθημα καλύπτει μόνο τα βασικά της πρόβλεψης χρονοσειρών με ARIMA. Αφιερώστε λίγο χρόνο για να εμβαθύνετε τις γνώσεις σας, εξερευνώντας [αυτό το αποθετήριο](https://microsoft.github.io/forecasting/) και τους διάφορους τύπους μοντέλων του, για να μάθετε άλλους τρόπους δημιουργίας μοντέλων χρονοσειρών.

## Εργασία

[Ένα νέο μοντέλο ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Αποποίηση ευθυνών**:
Αυτό το έγγραφο έχει μεταφραστεί χρησιμοποιώντας την υπηρεσία μετάφρασης με τεχνητή νοημοσύνη [Co-op Translator](https://github.com/Azure/co-op-translator). Ενώ επιδιώκουμε την ακρίβεια, παρακαλούμε να έχετε υπόψη ότι οι αυτοματοποιημένες μεταφράσεις ενδέχεται να περιέχουν λάθη ή ανακρίβειες. Το πρωτότυπο έγγραφο στη μητρική του γλώσσα πρέπει να θεωρείται η αυθεντική πηγή. Για κρίσιμες πληροφορίες, συνιστάται επαγγελματική ανθρώπινη μετάφραση. Δεν φέρουμε ευθύνη για τυχόν παρεξηγήσεις ή λανθασμένες ερμηνείες που προκύπτουν από τη χρήση αυτής της μετάφρασης.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->