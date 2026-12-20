# Construiește o aplicație web de recomandare a bucătăriilor

În această lecție, vei construi un model de clasificare folosind câteva dintre tehnicile învățate în lecțiile anterioare și setul de date cu bucătării delicioase folosit de-a lungul acestei serii. În plus, vei construi o mică aplicație web care să folosească un model salvat, valorificând runtime-ul web Onnx.

Una dintre cele mai utile aplicații practice ale învățării automate este construirea sistemelor de recomandare, iar astăzi poți face primul pas în această direcție!

[![Iată această aplicație web](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Fă clic pe imaginea de mai sus pentru a viziona un videoclip: Jen Looper construiește o aplicație web folosind date despre bucătării clasificate

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/25)

În această lecție vei învăța:

- Cum să construiești un model și să-l salvezi ca model Onnx
- Cum să folosești Netron pentru a inspecta modelul
- Cum să folosești modelul într-o aplicație web pentru inferență

## Construiește-ți modelul

Construirea sistemelor de învățare automată aplicată este o parte importantă a valorificării acestor tehnologii în sistemele companiei tale. Poți folosi modele în aplicațiile web (și astfel le poți folosi offline, dacă este necesar) folosind Onnx.

Într-o [lecție anterioară](../../3-Web-App/1-Web-App/README.md), ai construit un model de regresie despre observațiile OZN-urilor, l-ai „serializat” și l-ai folosit într-o aplicație Flask. Deși este util să cunoști această arhitectură, este o aplicație Python full-stack, iar cerințele tale pot include folosirea unei aplicații JavaScript. 

În această lecție, poți construi un sistem de bază bazat pe JavaScript pentru inferență. Mai întâi, însă, trebuie să antrenezi un model și să-l convertești pentru a-l putea folosi cu Onnx.

## Exercițiu - antrenează un model de clasificare

Mai întâi, antrenează un model de clasificare folosind setul de date curățat despre bucătării, pe care l-am folosit. 

1. Începe prin a importa bibliotecile utile:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Ai nevoie de „[skl2onnx](https://onnx.ai/sklearn-onnx/)” pentru a te ajuta să convertești modelul Scikit-learn în formatul Onnx.

1. Apoi, lucrează cu datele în același mod ca în lecțiile anterioare, citind un fișier CSV folosind `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Elimină primele două coloane care nu sunt necesare și salvează datele rămase ca „X”:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Salvează etichetele ca „y”:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Începe procesul de antrenare

Vom folosi biblioteca „SVC”, care are o precizie bună.

1. Importă bibliotecile corespunzătoare din Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Separă seturile de antrenare și de testare, păstrând proporțiile claselor, apoi echilibrează doar setul de antrenare:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Aplicarea SMOTE înainte de împărțire poate duce la scurgerea informațiilor și la umflarea scorurilor de evaluare. Lasă setul de testare neschimbat: acesta trebuie să conțină doar rețete originale, cu distribuția lor naturală pe clase.

1. Construiește un model de clasificare SVC, așa cum ai făcut în lecția anterioară:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Acum, testează modelul apelând `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Afișează un raport de clasificare pentru a verifica performanța modelului:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Iată un exemplu de raport pentru rețetele originale de testare (rezultatele pot varia în funcție de versiunile bibliotecilor):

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

### Convertește-ți modelul în Onnx

Asigură-te că efectuezi conversia cu numărul corect de tensori. Acest set de date conține 380 de ingrediente, așa că trebuie să specifici acest număr în `FloatTensorType`:

1. Convertește folosind numărul de tensori 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Creează fișierul onx și salvează-l ca **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Reține că poți transmite [opțiuni](https://onnx.ai/sklearn-onnx/parameterized.html) în scriptul de conversie. În acest caz, am transmis „nocl” cu valoarea True și „zipmap” cu valoarea False. Deoarece acesta este un model de clasificare, poți alege să elimini ZipMap, care generează o listă de dicționare (nu este necesar). `nocl` se referă la includerea informațiilor despre clase în model. Redu dimensiunea modelului setând `nocl` la „True”. 

Executarea întregului notebook va construi acum un model Onnx și îl va salva în acest folder.

## Vizualizează-ți modelul

Modelele Onnx nu sunt foarte ușor de vizualizat în Visual Studio Code, dar există un program gratuit foarte bun, folosit de mulți cercetători pentru a vizualiza modelul și a se asigura că este construit corect. Descarcă [Netron](https://github.com/lutzroeder/Netron) și deschide fișierul model.onnx. Îți poți vedea modelul simplu vizualizat, cu cele 380 de intrări și clasificatorul afișate:

![Vizualizare Netron](../../../../translated_images/ro/netron.a05f39410211915e.webp)

Netron este un instrument util pentru vizualizarea modelelor.

Acum ești gata să folosești acest model grozav într-o aplicație web. Hai să construim o aplicație care îți va fi de folos când te uiți în frigider și încerci să-ți dai seama ce combinație de ingrediente rămase poți folosi pentru a găti o anumită bucătărie, conform predicției modelului tău.

## Construiește o aplicație web de recomandare

Poți folosi modelul direct într-o aplicație web. Această arhitectură îți permite și să-l rulezi local, chiar și offline, dacă este necesar. Începe prin a crea un `index.html` fișier în același folder în care ai salvat fișierul `model.onnx` fișier.

1. În acest fișier _index.html_, adaugă următorul marcaj:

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

1. Acum, în interiorul etichetelor `body` adaugă puțin marcaj pentru a afișa o listă de casete de selectare corespunzătoare unor ingrediente:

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

    Observă că fiecărei casete de selectare i se atribuie o valoare. Aceasta reflectă indexul la care se găsește ingredientul în setul de date. De exemplu, în această listă alfabetică, Apple ocupă a cincea coloană, așa că valoarea sa este „4”, deoarece începem numărătoarea de la 0. Poți consulta [foaia de calcul cu ingredientele](../../../../4-Classification/data/ingredient_indexes.csv) pentru a afla indexul unui anumit ingredient.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Mai întâi, importă [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime permite rularea modelelor Onnx pe o gamă largă de platforme hardware, oferind optimizări și un API de utilizare.

1. După ce Runtime este configurat, îl poți apela:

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

În acest cod se întâmplă mai multe lucruri:

1. Ai creat o matrice cu 380 de valori posibile (1 sau 0) care vor fi setate și trimise modelului pentru inferență, în funcție de bifarea casetei de selectare a unui ingredient.
2. Ai creat o matrice de casete de selectare și o modalitate de a determina dacă au fost bifate într-o `init` funcție apelată la pornirea aplicației. Când este bifată o casetă de selectare, matricea `ingredients` este modificată pentru a reflecta ingredientul ales.
3. Ai creat o `testCheckboxes` funcție care verifică dacă a fost bifată vreo casetă de selectare.
4. Folosești funcția `startInference` când se apasă butonul și, dacă este bifată vreo casetă de selectare, pornești inferența.
5. Rutina de inferență include:
   1. Configurarea încărcării asincrone a modelului
   2. Crearea unei structuri Tensor care să fie trimisă modelului
   3. Crearea unor „feeds” care reflectă intrarea `float_input` pe care ai creat-o la antrenarea modelului (poți folosi Netron pentru a verifica numele respectiv)
   4. Trimiterea acestor „feeds” către model și așteptarea unui răspuns

## Testează-ți aplicația

Deschide o sesiune de terminal în Visual Studio Code, în folderul în care se află fișierul index.html. Asigură-te că ai [http-server](https://www.npmjs.com/package/http-server) instalat global și tastează `http-server` în prompt. Ar trebui să se deschidă o pagină localhost, unde îți poți vedea aplicația web. Verifică ce bucătărie este recomandată pe baza diferitelor ingrediente:

![Aplicație web cu ingrediente](../../../../translated_images/ro/web-app.4c76450cabe20036.webp)

Felicitări, ai creat o aplicație web de „recomandare” cu câteva câmpuri. Acordă-ți timp să dezvolți acest sistem!
## 🚀Provocare

Aplicația ta web este foarte simplă, așa că dezvolt-o în continuare folosind ingrediente și indexurile acestora din setul de [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) date. Ce combinații de arome pot fi folosite pentru a crea un anumit preparat național?

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Recapitulare și studiu individual

În această lecție am atins doar pe scurt utilitatea creării unui sistem de recomandare pentru ingredientele alimentare; acest domeniu al aplicațiilor de învățare automată este foarte bogat în exemple. Citește mai multe despre modul în care sunt construite aceste sisteme:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Temă 

[Construiește un nou sistem de recomandare](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->