# Introducere în clasificare

În aceste patru lecții, vei explora un domeniu fundamental al învățării automate clasice - _clasificarea_. Vom parcurge utilizarea mai multor algoritmi de clasificare cu ajutorul unui set de date despre toate bucătăriile extraordinare din Asia și India. Sper că ți-e foame!

![doar un praf!](../../../../translated_images/ro/pinch.1b035ec9ba7e0d40.webp)

> Sărbătorește bucătăriile panasiatice în aceste lecții! Imagine de [Jen Looper](https://twitter.com/jenlooper)

Clasificarea este o formă de [învățare supervizată](https://wikipedia.org/wiki/Supervised_learning) care are multe în comun cu tehnicile de regresie. Dacă învățarea automată se ocupă de prezicerea valorilor sau a denumirilor unor lucruri cu ajutorul seturilor de date, atunci clasificarea se încadrează, în general, în două categorii: _clasificare binară_ și _clasificare multiclasă_.

[![Introducere în clasificare](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Dă clic pe imaginea de mai sus pentru un videoclip: John Guttag de la MIT prezintă clasificarea

Ține minte:

- **Regresia liniară** te-a ajutat să prevezi relațiile dintre variabile și să faci predicții precise despre locul în care s-ar situa un nou punct de date în raport cu acea linie. Astfel, puteai prezice _care ar fi prețul unui dovleac în septembrie față de decembrie_, de exemplu.
- **Regresia logistică** te-a ajutat să descoperi „categorii binare”: la acest nivel de preț, _este acest dovleac portocaliu sau nu este portocaliu_?

Clasificarea folosește diverși algoritmi pentru a determina alte modalități de a stabili eticheta sau clasa unui punct de date. Să lucrăm cu aceste date despre bucătării pentru a vedea dacă, observând un grup de ingrediente, putem determina bucătăria de origine.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Această lecție este disponibilă în R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introducere

Clasificarea este una dintre activitățile fundamentale ale cercetătorilor în învățare automată și ale cercetătorilor de date. De la clasificarea simplă a unei valori binare („este acest e-mail spam sau nu?”), până la clasificarea și segmentarea complexă a imaginilor cu ajutorul viziunii computerizate, este întotdeauna util să poți sorta datele în clase și să le adresezi întrebări.

Pentru a descrie procesul într-un mod mai științific, metoda ta de clasificare creează un model predictiv care îți permite să stabilești relația dintre variabilele de intrare și cele de ieșire.

![clasificare binară vs. multiclasă](../../../../translated_images/ro/binary-multiclass.b56d0c86c81105a6.webp)

> Probleme de clasificare binară vs. multiclasă pe care trebuie să le gestioneze algoritmii de clasificare. Infografic de [Jen Looper](https://twitter.com/jenlooper)

Înainte de a începe procesul de curățare a datelor, de vizualizare a acestora și de pregătire pentru sarcinile noastre de învățare automată, să aflăm câte ceva despre diferitele moduri în care învățarea automată poate fi folosită pentru a clasifica datele.

Derivată din [statistică](https://wikipedia.org/wiki/Statistical_classification), clasificarea cu ajutorul învățării automate clasice folosește caracteristici, precum `smoker`, `weight`, și `age` pentru a determina _probabilitatea de a dezvolta boala X_. Fiind o tehnică de învățare supervizată, asemănătoare exercițiilor de regresie pe care le-ai făcut mai devreme, datele tale sunt etichetate, iar algoritmii de învățare automată folosesc aceste etichete pentru a clasifica și a prezice clasele (sau „caracteristicile”) unui set de date și pentru a le atribui unui grup sau unui rezultat.

✅ Ia-ți un moment și imaginează-ți un set de date despre bucătării. La ce întrebări ar putea răspunde un model multiclasă? Dar un model binar? Dacă ai vrea să determini dacă este probabil ca o anumită bucătărie să folosească schinduf? Dacă ai vrea să vezi dacă, primind o pungă de cumpărături plină cu anason stelat, anghinare, conopidă și hrean, ai putea prepara un fel de mâncare tipic indian?

[![Coșuri misterioase nebunești](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Dă clic pe imaginea de mai sus pentru un videoclip. Întregul concept al emisiunii „Chopped” se bazează pe „coșul misterios”, în care bucătarii trebuie să prepare un fel de mâncare dintr-o selecție aleatorie de ingrediente. Cu siguranță, un model de învățare automată le-ar fi fost de ajutor!

## Salut, „clasificatorule”

Întrebarea pe care vrem să o adresăm acestui set de date despre bucătării este, de fapt, o întrebare **multiclasă**, deoarece avem de-a face cu mai multe bucătării naționale posibile. Dat fiind un lot de ingrediente, în care dintre aceste clase multiple se vor încadra datele?

Scikit-learn oferă mai mulți algoritmi diferiți pentru clasificarea datelor, în funcție de tipul problemei pe care vrei să o rezolvi. În următoarele două lecții, vei afla despre câțiva dintre acești algoritmi.

## Exercițiu - curăță și echilibrează datele

Prima sarcină, înainte de a începe acest proiect, este să-ți cureți datele și să afli cum să le **echilibrezi** începe cu fișierul gol _notebook.ipynb_ din rădăcina acestui folder.

Primul lucru de instalat este [imblearn](https://imbalanced-learn.org/stable/). Acesta este un pachet Scikit-learn care îți va permite să echilibrezi mai bine datele (vei afla mai multe despre această sarcină în scurt timp).

1. Pentru a instala `imblearn`, rulează `pip install`, astfel:

    ```python
    pip install imblearn
    ```

1. Importă pachetele necesare pentru a importa și vizualiza datele; importă și `SMOTE` din `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Acum ai totul pregătit pentru a citi și importa datele în continuare.

1. Următoarea sarcină este să imporți datele:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Folosind `read_csv()` vei citi conținutul fișierului CSV _cusines.csv_ și îl vei introduce în variabila `df`.

1. Verifică dimensiunea datelor:

    ```python
    df.head()
    ```

   Primele cinci rânduri arată astfel:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Obține informații despre aceste date apelând `info()`:

    ```python
    df.info()
    ```

    Rezultatul tău arată astfel:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Exercițiu - află mai multe despre bucătării

Acum lucrurile devin mai interesante. Să descoperim distribuția datelor pentru fiecare bucătărie 

1. Reprezintă datele sub formă de bare apelând `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![distribuția datelor despre bucătării](../../../../translated_images/ro/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Află câte date sunt disponibile pentru fiecare bucătărie și afișează-le:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    rezultatul arată astfel:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Descoperirea ingredientelor

Acum poți analiza datele mai în profunzime și poți afla care sunt ingredientele tipice pentru fiecare bucătărie. Ar trebui să elimini datele recurente care creează confuzie între bucătării, așa că hai să aflăm mai multe despre această problemă.

1. Creează o funcție `create_ingredient()` în Python pentru a crea un cadru de date cu ingredientele. Funcția va începe prin eliminarea unei coloane inutile și va sorta ingredientele după numărul lor:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Acum poți folosi acea funcție pentru a afla care sunt cele mai populare zece ingrediente pentru fiecare bucătărie.

1. Apelează `create_ingredient()` și reprezintă-le grafic apelând `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thailandeză](../../../../translated_images/ro/thai.0269dbab2e78bd38.webp)

1. Fă același lucru pentru datele despre bucătăria japoneză:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japoneză](../../../../translated_images/ro/japanese.30260486f2a05c46.webp)

1. Acum, ingredientele chinezești:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![chineză](../../../../translated_images/ro/chinese.e62cafa5309f111a.webp)

1. Reprezintă grafic ingredientele indiene:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indiană](../../../../translated_images/ro/indian.2c4292002af1a1f9.webp)

1. În final, reprezintă grafic ingredientele coreene:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![coreeană](../../../../translated_images/ro/korean.4a4f0274f3d9805a.webp)

1. Acum elimină cele mai comune ingrediente care creează confuzie între bucătării distincte, apelând `drop()`: 

   Toată lumea iubește orezul, usturoiul și ghimbirul!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Echilibrează setul de date

Acum că ai curățat datele, folosește [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) - „Synthetic Minority Over-sampling Technique” (tehnica de supraeșantionare sintetică a clasei minoritare) - pentru a le echilibra.

Aceasta este doar o demonstrație: vom salva datele originale curățate, nu aceste eșantioane sintetice. În lecțiile următoare, împarte mai întâi datele și aplică SMOTE doar setului de antrenare. Reeșantionarea înainte de împărțire transferă informații între eșantioanele de antrenare și cele de testare și poate umfla scorurile de evaluare. Setul de testare ar trebui să conțină numai eșantioane originale, cu distribuția naturală a claselor. Pentru validarea încrucișată, folosește o `imblearn` conductă de procesare, astfel încât SMOTE să ruleze doar în cadrul fiecărui set de antrenare.

1. Apelează `fit_resample()`, această strategie generează eșantioane noi prin interpolare.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Echilibrându-ți datele, vei obține rezultate mai bune la clasificarea lor. Gândește-te la o clasificare binară. Dacă majoritatea datelor tale aparțin unei clase, un model de învățare automată va prezice mai frecvent acea clasă, pur și simplu pentru că există mai multe date pentru ea. Echilibrarea datelor corectează datele dezechilibrate și ajută la eliminarea acestui dezechilibru. 

1. Acum poți verifica numărul de etichete pentru fiecare ingredient:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Rezultatul tău arată astfel:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Datele sunt curate, echilibrate și foarte delicioase! 

1. Ultimul pas este să combini etichetele originale cu caracteristicile curățate, păstrând datele dezechilibrate pentru lecțiile viitoare:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Poți arunca încă o privire asupra datelor folosind `cleaned_df.head()` și `cleaned_df.info()`. Salvează o copie a acestor date pentru a le folosi în lecțiile viitoare:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Acest fișier CSV nou poate fi găsit acum în folderul rădăcină data.

---

## 🚀Provocare

Acest program de învățământ conține mai multe seturi de date interesante. Răsfoiește folderele `data` și vezi dacă vreunul conține seturi de date potrivite pentru clasificarea binară sau multiclasă. Ce întrebări ai adresa folosind acest set de date?

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Recapitulare și studiu individual

Explorează API-ul SMOTE. Pentru ce cazuri de utilizare este cel mai potrivit? Ce probleme rezolvă?

## Temă 

[Explorează metodele de clasificare](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->