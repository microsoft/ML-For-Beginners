# Πρόβλεψη χρονοσειρών με Support Vector Regressor

Στο προηγούμενο μάθημα μάθατε πώς να χρησιμοποιείτε το μοντέλο ARIMA για προβλέψεις χρονοσειρών. Τώρα θα εξετάσετε το μοντέλο Support Vector Regressor, ένα μοντέλο παλινδρόμησης που χρησιμοποιείται για την πρόβλεψη συνεχών δεδομένων.

## [Κουίζ πριν από το μάθημα](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Εισαγωγή

Σε αυτό το μάθημα, θα ανακαλύψετε έναν συγκεκριμένο τρόπο δημιουργίας μοντέλων με [**SVM**: **Μ**ηχανή **Δ**ιανυσμάτων **Υ**ποστήριξης](https://en.wikipedia.org/wiki/Support-vector_machine) για παλινδρόμηση, ή **SVR: Support Vector Regressor**. 

### Το SVR στο πλαίσιο των χρονοσειρών [^1]

Πριν κατανοήσετε τη σημασία του SVR στην πρόβλεψη χρονοσειρών, ακολουθούν ορισμένες σημαντικές έννοιες που πρέπει να γνωρίζετε:

- **Παλινδρόμηση:** Τεχνική επιβλεπόμενης μάθησης για την πρόβλεψη συνεχών τιμών από ένα δεδομένο σύνολο εισόδων. Η ιδέα είναι να προσαρμοστεί μια καμπύλη (ή ευθεία) στον χώρο χαρακτηριστικών, η οποία να έχει τον μέγιστο αριθμό σημείων δεδομένων. [Κάντε κλικ εδώ](https://en.wikipedia.org/wiki/Regression_analysis) για περισσότερες πληροφορίες.
- **Μηχανή διανυσμάτων υποστήριξης (SVM):** Ένας τύπος μοντέλου μηχανικής μάθησης με επίβλεψη, που χρησιμοποιείται για ταξινόμηση, παλινδρόμηση και εντοπισμό ακραίων τιμών. Το μοντέλο είναι ένα υπερεπίπεδο στον χώρο χαρακτηριστικών, το οποίο στην ταξινόμηση λειτουργεί ως όριο και στην παλινδρόμηση ως η ευθεία βέλτιστης προσαρμογής. Στο SVM, χρησιμοποιείται γενικά μια συνάρτηση πυρήνα για τη μετατροπή του συνόλου δεδομένων σε έναν χώρο με περισσότερες διαστάσεις, ώστε τα δεδομένα να μπορούν να διαχωριστούν εύκολα. [Κάντε κλικ εδώ](https://en.wikipedia.org/wiki/Support-vector_machine) για περισσότερες πληροφορίες σχετικά με τα SVM.
- **Support Vector Regressor (SVR):** Ένας τύπος SVM, για την εύρεση της ευθείας βέλτιστης προσαρμογής (η οποία στην περίπτωση του SVM είναι ένα υπερεπίπεδο) που έχει τον μέγιστο αριθμό σημείων δεδομένων.

### Γιατί SVR; [^1]

Στο προηγούμενο μάθημα μάθατε για το ARIMA, μια πολύ επιτυχημένη στατιστική γραμμική μέθοδο για την πρόβλεψη δεδομένων χρονοσειρών. Ωστόσο, σε πολλές περιπτώσεις, τα δεδομένα χρονοσειρών παρουσιάζουν *μη γραμμικότητα*, που δεν μπορεί να μοντελοποιηθεί από γραμμικά μοντέλα. Σε αυτές τις περιπτώσεις, η δυνατότητα του SVM να λαμβάνει υπόψη τη μη γραμμικότητα των δεδομένων σε εργασίες παλινδρόμησης καθιστά το SVR αποτελεσματικό στην πρόβλεψη χρονοσειρών.

## Άσκηση - δημιουργία μοντέλου SVR

Τα πρώτα βήματα προετοιμασίας δεδομένων είναι ίδια με εκείνα του προηγούμενου μαθήματος για το [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Ανοίξτε τον [_/φάκελο εργασίας_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) αυτού του μαθήματος και βρείτε το [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) αρχείο.[^2]

1. Εκτελέστε το σημειωματάριο και εισαγάγετε τις απαραίτητες βιβλιοθήκες:  [^2]

   ```python
   import sys
   sys.path.append('../../')
   ```

   ```python
   import os
   import warnings
   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   import datetime as dt
   import math
   
   from sklearn.svm import SVR
   from sklearn.preprocessing import MinMaxScaler
   from common.utils import load_data, mape
   ```

2. Φορτώστε τα δεδομένα από το `/data/energy.csv` αρχείο σε ένα πλαίσιο δεδομένων Pandas και ρίξτε μια ματιά:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Σχεδιάστε όλα τα διαθέσιμα δεδομένα ενέργειας από τον Ιανουάριο του 2012 έως τον Δεκέμβριο του 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![πλήρη δεδομένα](../../../../translated_images/el/full-data.a82ec9957e580e97.webp)

   Τώρα, ας δημιουργήσουμε το μοντέλο SVR.

### Δημιουργία συνόλων εκπαίδευσης και δοκιμής

Διαχωρίστε τις ωριαίες μετρήσεις χρονικά πριν δημιουργήσετε τα παράθυρα εισόδου. Εκπαιδεύστε το μοντέλο με τις παλαιότερες μετρήσεις και δοκιμάστε το με τις νεότερες. Αν ανακατέψετε τις μετρήσεις πριν από τον διαχωρισμό, το μοντέλο μπορεί να μάθει από ημερομηνίες που θα βρίσκονταν ακόμη στο μέλλον τη στιγμή που θα γινόταν μια πρόβλεψη. [^2]

1. Χρησιμοποιήστε την περίοδο από την 1η Νοεμβρίου έως τις 29 Δεκεμβρίου 2014 για την εκπαίδευση. Κρατήστε τις τελευταίες 48 ώρες, δηλαδή την 30ή και την 31η Δεκεμβρίου, για τη δοκιμή: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Οπτικοποιήστε τις διαφορές: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![δεδομένα εκπαίδευσης και δοκιμής](../../../../translated_images/el/train-test.ead0cecbfc341921.webp)



### Προετοιμασία των δεδομένων για εκπαίδευση

Τώρα, πρέπει να προετοιμάσετε τα δεδομένα για εκπαίδευση, εφαρμόζοντας φιλτράρισμα και κλιμάκωση. Φιλτράρετε το σύνολο δεδομένων ώστε να περιλαμβάνει μόνο τις χρονικές περιόδους και τις στήλες που χρειάζεστε και κλιμακώστε τα δεδομένα, ώστε να περιορίζονται στο διάστημα 0,1.

1. Φιλτράρετε το αρχικό σύνολο δεδομένων ώστε να περιλαμβάνει μόνο τις προαναφερθείσες χρονικές περιόδους για κάθε σύνολο και μόνο την απαραίτητη στήλη 'load' μαζί με την ημερομηνία: [^2]

   ```python
   train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
   test = energy.copy()[energy.index >= test_start_dt][['load']]
   
   print('Training data shape: ', train.shape)
   print('Test data shape: ', test.shape)
   ```

   ```output
   Training data shape:  (1416, 1)
   Test data shape:  (48, 1)
   ```
   
2. Κλιμακώστε τα δεδομένα εκπαίδευσης ώστε να κυμαίνονται στο διάστημα (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Τώρα, κλιμακώστε τα δεδομένα δοκιμής: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Δημιουργία δεδομένων με χρονικά βήματα [^1]

Για το SVR, μετασχηματίζετε τα δεδομένα εισόδου ώστε να έχουν τη μορφή `[batch, timesteps]`. Έτσι, αναδιαμορφώνετε τα υπάρχοντα `train_data` και `test_data` ώστε να υπάρχει μια νέα διάσταση που αντιστοιχεί στα χρονικά βήματα. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Σε αυτό το παράδειγμα, επιλέγουμε `timesteps = 5`. Έτσι, οι είσοδοι του μοντέλου είναι τα δεδομένα των πρώτων 4 χρονικών βημάτων και η έξοδος είναι τα δεδομένα του 5ου χρονικού βήματος.

```python
timesteps=5
```

Μετατροπή των δεδομένων εκπαίδευσης σε δισδιάστατο τανυστή με χρήση εμφωλευμένης κατανόησης λίστας:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Μετατροπή των δεδομένων δοκιμής σε δισδιάστατο τανυστή:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Επιλογή εισόδων και εξόδων από τα δεδομένα εκπαίδευσης και δοκιμής:

```python
x_train, y_train = train_data_timesteps[:,:timesteps-1],train_data_timesteps[:,[timesteps-1]]
x_test, y_test = test_data_timesteps[:,:timesteps-1],test_data_timesteps[:,[timesteps-1]]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

```output
(1412, 4) (1412, 1)
(44, 4) (44, 1)
```

### Υλοποίηση του SVR [^1]

Τώρα, ήρθε η ώρα να υλοποιήσετε το SVR. Για περισσότερες πληροφορίες σχετικά με αυτήν την υλοποίηση, μπορείτε να ανατρέξετε στην [τεκμηρίωση αυτή](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Για την υλοποίησή μας, ακολουθούμε τα εξής βήματα:

  1. Ορίστε το μοντέλο καλώντας τη `SVR()` και δίνοντας τις υπερπαραμέτρους του μοντέλου: kernel, gamma, c και epsilon
  2. Προετοιμάστε το μοντέλο για τα δεδομένα εκπαίδευσης καλώντας τη `fit()` συνάρτηση
  3. Κάντε προβλέψεις καλώντας τη `predict()` συνάρτηση

Τώρα δημιουργούμε ένα μοντέλο SVR. Εδώ χρησιμοποιούμε τον [πυρήνα RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), και ορίζουμε τις υπερπαραμέτρους gamma, C και epsilon στις τιμές 0.5, 10 και 0.05 αντίστοιχα.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Προσαρμογή του μοντέλου στα δεδομένα εκπαίδευσης [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Πραγματοποίηση προβλέψεων με το μοντέλο [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` περιέχει προσαρμοσμένες τιμές: προβλέψεις για τα ίδια παράθυρα από τα οποία έμαθε το μοντέλο. `y_test_pred` περιέχει 44 ξεχωριστές προβλέψεις για μία ώρα μπροστά. Καθεμία χρησιμοποιεί τα τέσσερα προηγούμενα **παρατηρημένα** φορτία, επομένως δεν πρόκειται για μία ενιαία πρόβλεψη 44 ωρών.

### Αξιολόγηση του μοντέλου [^1]

Για την αξιολόγηση, πρώτα θα επαναφέρουμε τα δεδομένα στην αρχική τους κλίμακα. Στη συνέχεια, για να ελέγξουμε την απόδοση, θα σχεδιάσουμε τις αρχικές και τις προβλεπόμενες χρονοσειρές και θα εμφανίσουμε επίσης το αποτέλεσμα MAPE.

Επαναφέρετε τις προβλεπόμενες και τις αρχικές εξόδους στην αρχική τους κλίμακα:

```python
# Scaling the predictions
y_train_pred = scaler.inverse_transform(y_train_pred)
y_test_pred = scaler.inverse_transform(y_test_pred)

print(len(y_train_pred), len(y_test_pred))
```

```python
# Scaling the original values
y_train = scaler.inverse_transform(y_train)
y_test = scaler.inverse_transform(y_test)

print(len(y_train), len(y_test))
```

#### Έλεγχος της απόδοσης του μοντέλου στα δεδομένα εκπαίδευσης και δοκιμής [^1]

Εξάγουμε τις χρονικές σημάνσεις από το σύνολο δεδομένων για να τις εμφανίσουμε στον άξονα x του διαγράμματός μας. Σημειώστε ότι χρησιμοποιούμε τις πρώτες ```timesteps-1``` τιμές ως είσοδο για την πρώτη έξοδο, επομένως οι χρονικές σημάνσεις της εξόδου ξεκινούν μετά από αυτές.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Σχεδιάστε τις προβλέψεις για τα δεδομένα εκπαίδευσης:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![πρόβλεψη δεδομένων εκπαίδευσης](../../../../translated_images/el/train-data-predict.3c4ef4e78553104f.webp)

Εμφανίστε το MAPE για τα δεδομένα εκπαίδευσης

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Σχεδιάστε τις προβλέψεις για τα δεδομένα δοκιμής

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![πρόβλεψη δεδομένων δοκιμής](../../../../translated_images/el/test-data-predict.8afc47ee7e52874f.webp)

Εμφανίστε το MAPE για τα δεδομένα δοκιμής

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Θα είχε εξίσου καλή απόδοση μια απλή πρόβλεψη του πιο πρόσφατου φορτίου; Για κάθε παράθυρο δοκιμής, χρησιμοποιήστε το τέταρτο φορτίο του για να προβλέψετε το πέμπτο. Συγκρίνετε το MAPE αυτής της βασικής πρόβλεψης με το MAPE του SVR για τις ίδιες 44 ώρες δοκιμής, χρησιμοποιώντας τις αρχικές μονάδες φορτίου.

### Έλεγχος της απόδοσης του μοντέλου στο πλήρες σύνολο δεδομένων [^1]

```python
# Extracting load values as numpy array
data = energy.copy().values

# Scaling
data = scaler.transform(data)

# Transforming to 2D tensor as per model input requirement
data_timesteps=np.array([[j for j in data[i:i+timesteps]] for i in range(0,len(data)-timesteps+1)])[:,:,0]
print("Tensor shape: ", data_timesteps.shape)

# Selecting inputs and outputs from data
X, Y = data_timesteps[:,:timesteps-1],data_timesteps[:,[timesteps-1]]
print("X shape: ", X.shape,"\nY shape: ", Y.shape)
```

```output
Tensor shape:  (26300, 5)
X shape:  (26300, 4) 
Y shape:  (26300, 1)
```

```python
# Make model predictions
Y_pred = model.predict(X).reshape(-1,1)

# Inverse scale and reshape
Y_pred = scaler.inverse_transform(Y_pred)
Y = scaler.inverse_transform(Y)
```

```python
plt.figure(figsize=(30,8))
plt.plot(Y, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(Y_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![πρόβλεψη πλήρων δεδομένων](../../../../translated_images/el/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Το διάγραμμα ολόκληρης της χρονοσειράς σάς βοηθά να εντοπίσετε περιόδους στις οποίες το μοντέλο δεν αποτυπώνει τις μεταβολές του φορτίου. Το MAPE του περιλαμβάνει δεδομένα εκπαίδευσης, επομένως χρησιμοποιήστε τη ξεχωριστή βαθμολογία δοκιμής για να κρίνετε πόσο καλά προέβλεψε το μοντέλο τις επόμενες ώρες.

---

## 🚀Πρόκληση

- Για να δοκιμάσετε διαφορετικές ρυθμίσεις, κρατήστε το τελευταίο τμήμα της περιόδου εκπαίδευσης για επικύρωση. Εκπαιδεύστε το μοντέλο στο προηγούμενο τμήμα και χρησιμοποιήστε τις ώρες επικύρωσης για να επιλέξετε τις τιμές gamma, C και epsilon. Αφού επιλέξετε τις ρυθμίσεις, κρατήστε την περίοδο δοκιμής για τον τελικό έλεγχο. [Μάθετε περισσότερα για αυτές τις υπερπαραμέτρους](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Δοκιμάστε να χρησιμοποιήσετε διαφορετικές συναρτήσεις πυρήνα για το μοντέλο και να αναλύσετε την απόδοσή τους στο σύνολο δεδομένων. Μπορείτε να βρείτε ένα χρήσιμο έγγραφο [εδώ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Δοκιμάστε να χρησιμοποιήσετε διαφορετικές τιμές για το `timesteps` ώστε το μοντέλο να ανατρέχει σε προηγούμενα δεδομένα κατά την πρόβλεψη.

## [Κουίζ μετά το μάθημα](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Επανάληψη και αυτομελέτη

Σκοπός αυτού του μαθήματος ήταν να παρουσιάσει την εφαρμογή του SVR στην πρόβλεψη χρονοσειρών. Για περισσότερες πληροφορίες σχετικά με το SVR, μπορείτε να ανατρέξετε σε [αυτήν την ανάρτηση ιστολογίου](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Αυτή η [τεκμηρίωση για το scikit-learn](https://scikit-learn.org/stable/modules/svm.html) παρέχει μια πιο ολοκληρωμένη εξήγηση σχετικά με τα SVM γενικά, [τα SVR](https://scikit-learn.org/stable/modules/svm.html#regression) καθώς και άλλες λεπτομέρειες υλοποίησης, όπως τις διάφορες [συναρτήσεις πυρήνα](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) που μπορούν να χρησιμοποιηθούν και τις παραμέτρους τους.

## Εργασία

[Ένα νέο μοντέλο SVR](assignment.md)



## Συντελεστές


[^1]: Το κείμενο, ο κώδικας και το αποτέλεσμα αυτής της ενότητας συνεισφέρθηκαν από τον/την [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Το κείμενο, ο κώδικας και το αποτέλεσμα αυτής της ενότητας προέρχονται από το [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Αποποίηση ευθυνών**:
Αυτό το έγγραφο έχει μεταφραστεί χρησιμοποιώντας την υπηρεσία μετάφρασης με τεχνητή νοημοσύνη [Co-op Translator](https://github.com/Azure/co-op-translator). Ενώ επιδιώκουμε την ακρίβεια, παρακαλούμε να έχετε υπόψη ότι οι αυτοματοποιημένες μεταφράσεις ενδέχεται να περιέχουν λάθη ή ανακρίβειες. Το πρωτότυπο έγγραφο στη μητρική του γλώσσα πρέπει να θεωρείται η αυθεντική πηγή. Για κρίσιμες πληροφορίες, συνιστάται επαγγελματική ανθρώπινη μετάφραση. Δεν φέρουμε ευθύνη για τυχόν παρεξηγήσεις ή λανθασμένες ερμηνείες που προκύπτουν από τη χρήση αυτής της μετάφρασης.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->