# Δημιουργία διαδικτυακής εφαρμογής προτάσεων μαγειρικής

Σε αυτό το μάθημα, θα δημιουργήσετε ένα μοντέλο ταξινόμησης χρησιμοποιώντας ορισμένες τεχνικές που μάθατε σε προηγούμενα μαθήματα και το νόστιμο σύνολο δεδομένων μαγειρικής που χρησιμοποιείται σε όλη αυτή τη σειρά. Επιπλέον, θα δημιουργήσετε μια μικρή διαδικτυακή εφαρμογή που χρησιμοποιεί ένα αποθηκευμένο μοντέλο, αξιοποιώντας το περιβάλλον εκτέλεσης ιστού του Onnx.

Μία από τις πιο χρήσιμες πρακτικές εφαρμογές της μηχανικής μάθησης είναι η δημιουργία συστημάτων συστάσεων, και σήμερα μπορείτε να κάνετε το πρώτο βήμα προς αυτή την κατεύθυνση!

[![Παρουσίαση αυτής της διαδικτυακής εφαρμογής](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Κάντε κλικ στην παραπάνω εικόνα για ένα βίντεο: Η Jen Looper δημιουργεί μια διαδικτυακή εφαρμογή χρησιμοποιώντας ταξινομημένα δεδομένα μαγειρικής

## [Κουίζ πριν από το μάθημα](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Σε αυτό το μάθημα θα μάθετε:

- Πώς να δημιουργήσετε ένα μοντέλο και να το αποθηκεύσετε ως μοντέλο Onnx
- Πώς να χρησιμοποιήσετε το Netron για να επιθεωρήσετε το μοντέλο
- Πώς να χρησιμοποιήσετε το μοντέλο σας σε μια διαδικτυακή εφαρμογή για συμπερασμό

## Δημιουργία του μοντέλου σας

Η δημιουργία συστημάτων εφαρμοσμένης μηχανικής μάθησης αποτελεί σημαντικό μέρος της αξιοποίησης αυτών των τεχνολογιών στα επιχειρηματικά σας συστήματα. Μπορείτε να χρησιμοποιήσετε μοντέλα μέσα στις διαδικτυακές εφαρμογές σας (και έτσι να τα χρησιμοποιήσετε εκτός σύνδεσης, αν χρειαστεί) χρησιμοποιώντας το Onnx.

Σε ένα [προηγούμενο μάθημα](../../3-Web-App/1-Web-App/README.md), δημιουργήσατε ένα μοντέλο παλινδρόμησης σχετικά με εμφανίσεις UFO, το «τουρσίσατε» και το χρησιμοποιήσατε σε μια εφαρμογή Flask. Παρόλο που είναι πολύ χρήσιμο να γνωρίζετε αυτήν την αρχιτεκτονική, πρόκειται για μια εφαρμογή Python πλήρους στοίβας, και οι απαιτήσεις σας ενδέχεται να περιλαμβάνουν τη χρήση μιας εφαρμογής JavaScript. 

Σε αυτό το μάθημα, μπορείτε να δημιουργήσετε ένα βασικό σύστημα συμπερασμού βασισμένο σε JavaScript. Πρώτα, όμως, πρέπει να εκπαιδεύσετε ένα μοντέλο και να το μετατρέψετε ώστε να χρησιμοποιείται με το Onnx.

## Άσκηση - εκπαίδευση μοντέλου ταξινόμησης

Αρχικά, εκπαιδεύστε ένα μοντέλο ταξινόμησης χρησιμοποιώντας το καθαρισμένο σύνολο δεδομένων μαγειρικής που χρησιμοποιήσαμε. 

1. Ξεκινήστε εισάγοντας τις χρήσιμες βιβλιοθήκες:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Χρειάζεστε «[skl2onnx](https://onnx.ai/sklearn-onnx/)» για να μετατρέψετε το μοντέλο Scikit-learn σας στη μορφή Onnx.

1. Στη συνέχεια, επεξεργαστείτε τα δεδομένα σας με τον ίδιο τρόπο όπως στα προηγούμενα μαθήματα, διαβάζοντας ένα αρχείο CSV με τη χρήση του `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Αφαιρέστε τις δύο πρώτες περιττές στήλες και αποθηκεύστε τα υπόλοιπα δεδομένα ως «X»:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Αποθηκεύστε τις ετικέτες ως «y»:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Ξεκινήστε τη διαδικασία εκπαίδευσης

Θα χρησιμοποιήσουμε τη βιβλιοθήκη «SVC», η οποία έχει καλή ακρίβεια.

1. Εισαγάγετε τις κατάλληλες βιβλιοθήκες από το Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Διαχωρίστε τα σύνολα εκπαίδευσης και δοκιμής, διατηρώντας τις αναλογίες των κλάσεων, και στη συνέχεια εξισορροπήστε μόνο το σύνολο εκπαίδευσης:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Η εφαρμογή του SMOTE πριν από τον διαχωρισμό μπορεί να προκαλέσει διαρροή πληροφοριών και να διογκώσει τις βαθμολογίες αξιολόγησης. Αφήστε το σύνολο δοκιμής αμετάβλητο: πρέπει να περιέχει μόνο τις αρχικές συνταγές, με τη φυσική κατανομή των κλάσεών τους.

1. Δημιουργήστε ένα μοντέλο ταξινόμησης SVC όπως κάνατε στο προηγούμενο μάθημα:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Τώρα, δοκιμάστε το μοντέλο σας, καλώντας το `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Εκτυπώστε μια αναφορά ταξινόμησης για να ελέγξετε την ποιότητα του μοντέλου:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Ακολουθεί ένα παράδειγμα αναφοράς για τις αρχικές συνταγές δοκιμής (τα αποτελέσματα ενδέχεται να διαφέρουν ανάλογα με τις εκδόσεις των βιβλιοθηκών):

    ```output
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

### Μετατροπή του μοντέλου σας σε Onnx

Βεβαιωθείτε ότι η μετατροπή γίνεται με τον σωστό αριθμό Tensor. Αυτό το σύνολο δεδομένων περιλαμβάνει 380 συστατικά, επομένως πρέπει να δηλώσετε αυτόν τον αριθμό στο `FloatTensorType`:

1. Κάντε τη μετατροπή χρησιμοποιώντας αριθμό tensor 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Δημιουργήστε το onx και αποθηκεύστε το ως αρχείο **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Σημειώστε ότι μπορείτε να περάσετε [επιλογές](https://onnx.ai/sklearn-onnx/parameterized.html) στο σενάριο μετατροπής σας. Σε αυτήν την περίπτωση, ορίσαμε το «nocl» σε True και το «zipmap» σε False. Επειδή πρόκειται για μοντέλο ταξινόμησης, μπορείτε να αφαιρέσετε το ZipMap, το οποίο δημιουργεί μια λίστα από λεξικά (δεν είναι απαραίτητο). `nocl` αναφέρεται στη συμπερίληψη πληροφοριών κλάσης στο μοντέλο. Μειώστε το μέγεθος του μοντέλου σας ορίζοντας το `nocl` σε «True». 

Η εκτέλεση ολόκληρου του notebook θα δημιουργήσει τώρα ένα μοντέλο Onnx και θα το αποθηκεύσει σε αυτόν τον φάκελο.

## Προβολή του μοντέλου σας

Τα μοντέλα Onnx δεν είναι ιδιαίτερα εύκολο να προβληθούν στο Visual Studio Code, αλλά υπάρχει ένα πολύ καλό δωρεάν λογισμικό που χρησιμοποιούν πολλοί ερευνητές για να απεικονίζουν το μοντέλο και να διασφαλίζουν ότι έχει δημιουργηθεί σωστά. Κατεβάστε το [Netron](https://github.com/lutzroeder/Netron) και ανοίξτε το αρχείο model.onnx. Μπορείτε να δείτε μια απεικόνιση του απλού μοντέλου σας, με τις 380 εισόδους του και τον ταξινομητή:

![Απεικόνιση στο Netron](../../../../translated_images/el/netron.a05f39410211915e.webp)

Το Netron είναι ένα χρήσιμο εργαλείο για την προβολή των μοντέλων σας.

Τώρα είστε έτοιμοι να χρησιμοποιήσετε αυτό το έξυπνο μοντέλο σε μια διαδικτυακή εφαρμογή. Ας δημιουργήσουμε μια εφαρμογή που θα σας φανεί χρήσιμη όταν κοιτάζετε μέσα στο ψυγείο σας και προσπαθείτε να βρείτε ποιον συνδυασμό από τα υλικά που περίσσεψαν μπορείτε να χρησιμοποιήσετε για να μαγειρέψετε ένα συγκεκριμένο είδος κουζίνας, όπως το προσδιορίζει το μοντέλο σας.

## Δημιουργία διαδικτυακής εφαρμογής συστάσεων

Μπορείτε να χρησιμοποιήσετε το μοντέλο σας απευθείας σε μια διαδικτυακή εφαρμογή. Αυτή η αρχιτεκτονική σάς επιτρέπει επίσης να το εκτελείτε τοπικά, ακόμη και εκτός σύνδεσης αν χρειαστεί. Ξεκινήστε δημιουργώντας ένα `index.html` αρχείο στον ίδιο φάκελο όπου αποθηκεύσατε το `model.onnx` αρχείο.

1. Σε αυτό το αρχείο _index.html_, προσθέστε την ακόλουθη σήμανση:

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. Τώρα, μέσα στις ετικέτες `body` προσθέστε λίγη σήμανση για να εμφανίσετε μια λίστα πλαισίων ελέγχου που αντιστοιχούν σε ορισμένα συστατικά:

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    Παρατηρήστε ότι σε κάθε πλαίσιο ελέγχου αντιστοιχεί μια τιμή. Αυτή αντιστοιχεί στον δείκτη της θέσης όπου βρίσκεται το συστατικό στο σύνολο δεδομένων. Για παράδειγμα, σε αυτήν την αλφαβητική λίστα, το μήλο βρίσκεται στην πέμπτη στήλη, επομένως η τιμή του είναι «4», αφού η αρίθμηση ξεκινά από το 0. Μπορείτε να συμβουλευτείτε το [υπολογιστικό φύλλο συστατικών](../../../../4-Classification/data/ingredient_indexes.csv) για να εντοπίσετε τον δείκτη ενός συγκεκριμένου συστατικού.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Αρχικά, εισαγάγετε το [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Το Onnx Runtime επιτρέπει την εκτέλεση των μοντέλων Onnx σε ένα ευρύ φάσμα πλατφορμών υλικού, συμπεριλαμβανομένων βελτιστοποιήσεων, και παρέχει ένα API για χρήση.

1. Μόλις εγκατασταθεί το Runtime, μπορείτε να το καλέσετε:

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

Σε αυτόν τον κώδικα, συμβαίνουν διάφορα πράγματα:

1. Δημιουργήσατε έναν πίνακα με 380 πιθανές τιμές (1 ή 0) που θα οριστούν και θα σταλούν στο μοντέλο για συμπερασμό, ανάλογα με το αν είναι επιλεγμένο το πλαίσιο ελέγχου κάποιου συστατικού.
2. Δημιουργήσατε έναν πίνακα πλαισίων ελέγχου και έναν τρόπο να προσδιορίζετε αν έχουν επιλεγεί, μέσα σε μια `init` συνάρτηση που καλείται κατά την εκκίνηση της εφαρμογής. Όταν επιλέγεται ένα πλαίσιο ελέγχου, ο πίνακας `ingredients` τροποποιείται ώστε να αντικατοπτρίζει το επιλεγμένο συστατικό.
3. Δημιουργήσατε μια `testCheckboxes` συνάρτηση που ελέγχει αν έχει επιλεγεί κάποιο πλαίσιο ελέγχου.
4. Χρησιμοποιείτε τη συνάρτηση `startInference` όταν πατηθεί το κουμπί και, αν έχει επιλεγεί κάποιο πλαίσιο ελέγχου, ξεκινάτε τον συμπερασμό.
5. Η διαδικασία συμπερασμού περιλαμβάνει:
   1. Ρύθμιση ασύγχρονης φόρτωσης του μοντέλου
   2. Δημιουργία μιας δομής Tensor προς αποστολή στο μοντέλο
   3. Δημιουργία «feeds» που αντικατοπτρίζει την `float_input` είσοδο που δημιουργήσατε κατά την εκπαίδευση του μοντέλου σας (μπορείτε να χρησιμοποιήσετε το Netron για να επαληθεύσετε αυτό το όνομα)
   4. Αποστολή αυτών των «feeds» στο μοντέλο και αναμονή για απάντηση

## Δοκιμή της εφαρμογής σας

Ανοίξτε μια συνεδρία τερματικού στο Visual Studio Code, μέσα στον φάκελο όπου βρίσκεται το αρχείο index.html. Βεβαιωθείτε ότι έχετε [http-server](https://www.npmjs.com/package/http-server) εγκατεστημένο καθολικά και πληκτρολογήστε `http-server` στη γραμμή εντολών. Θα πρέπει να ανοίξει μια διεύθυνση localhost και να μπορείτε να δείτε τη διαδικτυακή εφαρμογή σας. Ελέγξτε ποια κουζίνα προτείνεται με βάση διάφορα συστατικά:

![Διαδικτυακή εφαρμογή συστατικών](../../../../translated_images/el/web-app.4c76450cabe20036.webp)

Συγχαρητήρια, δημιουργήσατε μια διαδικτυακή εφαρμογή «συστάσεων» με μερικά πεδία. Αφιερώστε λίγο χρόνο για να επεκτείνετε αυτό το σύστημα!
## 🚀Πρόκληση

Η διαδικτυακή εφαρμογή σας είναι πολύ βασική, γι' αυτό συνεχίστε να την αναπτύσσετε χρησιμοποιώντας συστατικά και τους δείκτες τους από τα [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) δεδομένα. Ποιοι συνδυασμοί γεύσεων ταιριάζουν για να δημιουργήσουν ένα συγκεκριμένο εθνικό πιάτο;

## [Κουίζ μετά το μάθημα](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Επανάληψη και αυτομελέτη

Αυτό το μάθημα αναφέρθηκε μόνο εν συντομία στη χρησιμότητα της δημιουργίας ενός συστήματος συστάσεων για συστατικά φαγητών, αλλά αυτός ο τομέας εφαρμογών της μηχανικής μάθησης είναι πλούσιος σε παραδείγματα. Διαβάστε περισσότερα για τον τρόπο δημιουργίας αυτών των συστημάτων:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Εργασία 

[Δημιουργήστε ένα νέο σύστημα συστάσεων](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Αποποίηση ευθυνών**:
Αυτό το έγγραφο έχει μεταφραστεί χρησιμοποιώντας την υπηρεσία μετάφρασης με τεχνητή νοημοσύνη [Co-op Translator](https://github.com/Azure/co-op-translator). Ενώ επιδιώκουμε την ακρίβεια, παρακαλούμε να έχετε υπόψη ότι οι αυτοματοποιημένες μεταφράσεις ενδέχεται να περιέχουν λάθη ή ανακρίβειες. Το πρωτότυπο έγγραφο στη μητρική του γλώσσα πρέπει να θεωρείται η αυθεντική πηγή. Για κρίσιμες πληροφορίες, συνιστάται επαγγελματική ανθρώπινη μετάφραση. Δεν φέρουμε ευθύνη για τυχόν παρεξηγήσεις ή λανθασμένες ερμηνείες που προκύπτουν από τη χρήση αυτής της μετάφρασης.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->