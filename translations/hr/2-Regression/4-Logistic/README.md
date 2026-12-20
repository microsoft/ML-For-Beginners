# Logistička regresija za predviđanje kategorija

![Infografika o logističkoj i linearnoj regresiji](../../../../translated_images/hr/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Ova je lekcija dostupna u jeziku R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Uvod

U ovoj posljednjoj lekciji o regresiji, jednoj od osnovnih _klasičnih_ tehnika strojnog učenja, razmotrit ćemo logističku regresiju. Ovu biste tehniku upotrijebili za otkrivanje obrazaca i predviđanje binarnih kategorija. Je li ova slastica čokoladna ili nije? Je li ova bolest zarazna ili nije? Hoće li kupac odabrati ovaj proizvod ili neće? 

U ovoj ćete lekciji naučiti:

- Novu biblioteku za vizualizaciju podataka
- Tehnike logističke regresije

✅ Produbite svoje razumijevanje rada s ovom vrstom regresije u ovom [modulu za učenje](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Preduvjeti

Nakon rada s podacima o bundevama, dovoljno ih dobro poznajemo da možemo uočiti kako postoji jedna binarna kategorija s kojom možemo raditi: `Color`.

Izgradimo model logističke regresije koji će predvidjeti, s obzirom na neke varijable, _koje će boje vjerojatno biti određena bundeva_ (narančasta 🎃 ili bijela 👻).

> Zašto u lekciji koja pripada cjelini o regresiji govorimo o binarnoj klasifikaciji? Samo radi jezične praktičnosti, jer je logistička regresija [zapravo metoda klasifikacije](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), premda se temelji na linearnoj metodi. O drugim načinima klasifikacije podataka učite u sljedećoj cjelini lekcija.

## Odredite pitanje

U našem ćemo slučaju to izraziti kao binarnu kategoriju: „Bijela” ili „Nije bijela”. U našem skupu podataka postoji i kategorija „prugasta”, ali ima vrlo malo primjera, pa je nećemo upotrijebiti. U svakom slučaju, nestaje nakon što iz skupa podataka uklonimo nedostajuće vrijednosti.

> 🎃 Zanimljivost: bijele bundeve ponekad zovemo bundevama duhovima. Nije ih baš lako izrezbariti pa nisu toliko popularne kao narančaste, ali izgledaju zgodno! Stoga bismo pitanje mogli preoblikovati i ovako: „Duh” ili „Nije duh”. 👻

## O logističkoj regresiji

Logistička se regresija u nekoliko važnih aspekata razlikuje od linearne regresije, o kojoj ste učili ranije.

[![Strojno učenje za početnike – razumijevanje logističke regresije za klasifikaciju u strojnom učenju](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Kliknite gornju sliku za kratak videopregled logističke regresije.

### Binarna klasifikacija

Logistička regresija nema iste značajke kao linearna regresija. Prva daje predviđanje za binarnu kategoriju („bijela ili nije bijela”) dok druga može predviđati kontinuirane vrijednosti, primjerice s obzirom na podrijetlo bundeve i vrijeme berbe, _koliko će joj porasti cijena_.

![Model klasifikacije bundeva](../../../../translated_images/hr/pumpkin-classifier.562771f104ad5436.webp)
> Infografika autora [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Druge klasifikacije

Postoje i druge vrste logističke regresije, uključujući multinomnu i ordinalnu:

- **Multinomna regresija**, koja uključuje više od jedne kategorije – „narančasta, bijela i prugasta”.
- **Ordinalna regresija**, koja uključuje poredane kategorije; korisna je ako želimo logički poredati ishode, primjerice naše bundeve koje su poredane prema konačnom broju veličina (mini, sm, srednja, velika, xl, xxl).

![Multinomna i ordinalna regresija](../../../../translated_images/hr/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Varijable NE MORAJU biti korelirane

Sjećate li se da je linearna regresija bolje funkcionirala s varijablama koje su bile više korelirane? Kod logističke regresije vrijedi suprotno – varijable ne moraju biti usklađene. To odgovara ovim podacima koji imaju donekle slabe korelacije.

### Potrebno vam je mnogo čistih podataka

Logistička regresija daje točnije rezultate ako upotrijebite više podataka; naš mali skup podataka nije optimalan za ovaj zadatak, pa imajte to na umu.

[![Strojno učenje za početnike – analiza i priprema podataka za logističku regresiju](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Kliknite gornju sliku za kratak videopregled pripreme podataka za linearnu regresiju

✅ Razmislite o vrstama podataka koje bi bile prikladne za logističku regresiju

## Vježba – uredite podatke

Najprije malo očistite podatke: uklonite nedostajuće vrijednosti i odaberite samo neke stupce:

1. Dodajte sljedeći kod:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Uvijek možete baciti pogled na svoj novi okvir podataka:

    ```python
    pumpkins.info
    ```

### Vizualizacija – kategorički grafikon

Dosad ste već učitali [početnu bilježnicu](./notebook.ipynb) s podacima o bundevama i ponovno ih očistili tako da sačuvate skup podataka s nekoliko varijabli, uključujući `Color`. Vizualizirajmo okvir podataka u bilježnici pomoću druge biblioteke: [Seaborn](https://seaborn.pydata.org/index.html), koja je izgrađena na biblioteci Matplotlib, koju smo ranije upotrijebili. 

Seaborn nudi praktične načine vizualizacije podataka. Primjerice, možete usporediti raspodjele podataka za svaku `Variety` i `Color` u kategoričkom grafikonu.

1. Izradite takav grafikon pomoću funkcije `catplot` , koristeći naše podatke o bundevama `pumpkins`, i navedite preslikavanje boja za svaku kategoriju bundeve (narančasta ili bijela):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Mreža vizualiziranih podataka](../../../../translated_images/hr/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Predobrada podataka: kodiranje značajki i oznaka
Naš skup podataka o bundevama sadrži tekstualne vrijednosti u svim stupcima. Ljudima je intuitivno raditi s kategoričkim podacima, ali strojevima nije. Algoritmi strojnog učenja dobro rade s brojevima. Zato je kodiranje vrlo važan korak u fazi predobrade podataka jer nam omogućuje pretvorbu kategoričkih podataka u numeričke, bez gubitka informacija. Dobro kodiranje pridonosi izradi dobrog modela.

Postoje dvije glavne vrste kodera za kodiranje značajki:

1. Ordinalni koder: prikladan je za ordinalne varijable, odnosno kategoričke varijable čiji su podaci logički poredani, kao što je stupac `Item Size` u našem skupu podataka. Izrađuje preslikavanje u kojem je svaka kategorija predstavljena brojem koji označava njezin redoslijed u stupcu.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorički koder: prikladan je za nominalne varijable, odnosno kategoričke varijable čiji podaci nisu logički poredani, kao što su sve značajke koje se razlikuju od `Item Size` u našem skupu podataka. Riječ je o jednokratnom kodiranju, što znači da je svaka kategorija predstavljena binarnim stupcem: kodirana je varijabla jednaka 1 ako bundeva pripada toj sorti, a inače je jednaka 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Zatim se `ColumnTransformer` upotrebljava za objedinjavanje više kodera u jedan korak i njihovu primjenu na odgovarajuće stupce.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
S druge strane, za kodiranje oznake upotrebljavamo klasu `LabelEncoder` iz biblioteke scikit-learn, pomoćnu klasu koja služi za normalizaciju oznaka tako da sadrže samo vrijednosti od 0 do n_classes-1 (ovdje 0 i 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Nakon što kodiramo značajke i oznaku, možemo ih spojiti u novi okvir podataka `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Koje su prednosti upotrebe ordinalnog kodera za stupac `Item Size` ?

### Analiza odnosa među varijablama

Sada kada smo predobradili podatke, možemo analizirati odnose između značajki i oznake kako bismo stekli dojam o tome koliko će model moći dobro predvidjeti oznaku na temelju značajki.
Najbolji način za ovu vrstu analize jest grafički prikaz podataka. Ponovno ćemo upotrijebiti funkciju `catplot` biblioteke Seaborn kako bismo vizualizirali odnose između `Item Size`,  `Variety` i `Color` u kategoričkom grafikonu. Za bolji grafički prikaz podataka upotrijebit ćemo kodirani stupac `Item Size` i nekodirani stupac `Variety` .

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Kategorijski grafikon vizualiziranih podataka](../../../../translated_images/hr/pumpkins_catplot_2.87a354447880b388.webp)

### Upotrijebite rojni grafikon

Budući da je boja binarna kategorija (bijela ili nije bijela), potreban je „ [poseban pristup](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) vizualizaciji”. Postoje i drugi načini vizualizacije odnosa ove kategorije s drugim varijablama. 

Varijable možete vizualizirati jednu uz drugu pomoću grafikona biblioteke Seaborn.

1. Isprobajte rojni grafikon za prikaz raspodjele vrijednosti:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Roj vizualiziranih podataka](../../../../translated_images/hr/swarm_2.efeacfca536c2b57.webp)

**Oprez**: gornji kod može izazvati upozorenje jer Seaborn ne uspijeva prikazati toliku količinu podatkovnih točaka na rojnome grafikonu. Jedno je od mogućih rješenja smanjiti veličinu oznake pomoću parametra „size”. Ipak, imajte na umu da to utječe na čitljivost grafikona.


> **🧮 Pokažimo matematiku**
>
> Logistička regresija oslanja se na koncept „maksimalne vjerojatnosti” i upotrebljava [sigmoidne funkcije](https://wikipedia.org/wiki/Sigmoid_function). Sigmoidna funkcija na grafikonu izgleda poput slova „S”. Uzima vrijednost i preslikava je na vrijednost između 0 i 1. Njezina se krivulja naziva i logističkom krivuljom. Njezina formula izgleda ovako:
>
> ![logistička funkcija](../../../../translated_images/hr/sigmoid.8b7ba9d095c789cf.webp)
>
> pri čemu se sredina sigmoidne funkcije nalazi na točki x = 0, L je maksimalna vrijednost krivulje, a k označava njezinu strminu. Ako je rezultat funkcije veći od 0,5, predmetnoj će se oznaci dodijeliti klasa „1” binarnog odabira. U suprotnom će biti razvrstana u klasu „0”.

## Izradite model

Izrada modela za pronalaženje tih binarnih klasifikacija u biblioteci Scikit-learn iznenađujuće je jednostavna.

[![Strojno učenje za početnike – logistička regresija za klasifikaciju podataka](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Kliknite gornju sliku za kratak videopregled izrade modela linearne regresije

1. Odaberite varijable koje želite upotrijebiti u modelu klasifikacije i podijelite podatke na skupove za treniranje i testiranje pozivom `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Sada možete istrenirati model pozivom `fit()` s podacima za treniranje te ispisati rezultat:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Pogledajte tablicu rezultata svojeg modela. Nije loše s obzirom na to da imate samo oko 1000 redaka podataka:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Bolje razumijevanje pomoću matrice zabune

Iako možete dobiti izvješće s rezultatima [termina](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) ispisivanjem gornjih stavki, model ćete možda lakše razumjeti pomoću [matrice zabune](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) koja nam pomaže razumjeti kako model radi.

> 🎓 „[matrica zabune](https://wikipedia.org/wiki/Confusion_matrix)' (ili „matrica pogrešaka”) tablica je koja prikazuje istinito pozitivne, lažno pozitivne, istinito negativne i lažno negativne rezultate vašeg modela te tako mjeri točnost predviđanja.

1. Za izradu matrice zabune pozovite `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Pogledajte matricu zabune svojeg modela:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

U biblioteci Scikit-learn, redci matrice zabune (osi 0) predstavljaju stvarne oznake, a stupci (osi 1) predstavljaju predviđene oznake.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Što se ovdje događa? Recimo da naš model treba klasificirati bundeve u dvije binarne kategorije: „bijela” i „nije bijela”.

- Ako vaš model predvidi da bundeva nije bijela, a ona u stvarnosti pripada kategoriji „nije bijela”, to nazivamo istinito negativnim rezultatom, prikazanim gornjim lijevim brojem.
- Ako vaš model predvidi da je bundeva bijela, a ona u stvarnosti pripada kategoriji „nije bijela”, to nazivamo lažno negativnim rezultatom, prikazanim donjim lijevim brojem. 
- Ako vaš model predvidi da bundeva nije bijela, a ona u stvarnosti pripada kategoriji „bijela”, to nazivamo lažno pozitivnim rezultatom, prikazanim gornjim desnim brojem. 
- Ako vaš model predvidi da je bundeva bijela, a ona u stvarnosti pripada kategoriji „bijela”, to nazivamo istinito pozitivnim rezultatom, prikazanim donjim desnim brojem.

Kao što ste vjerojatno već zaključili, poželjno je imati više istinito pozitivnih i istinito negativnih rezultata, a manje lažno pozitivnih i lažno negativnih rezultata, što znači da model radi bolje.

Kako je matrica zabune povezana s preciznošću i odzivom? Prisjetite se da je u gore ispisanom izvješću o klasifikaciji prikazana preciznost (0.85) i odziv (0.67).

Preciznost = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Odziv = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ P: Prema matrici zabune, kako se model pokazao? O: Nije loše; ima mnogo istinski negativnih rezultata, ali i nekoliko lažno negativnih. 

Ponovno pogledajmo pojmove koje smo ranije vidjeli, uz pomoć prikaza TP u matrici zabune/TN i FP/FN:

🎓 Preciznost: TP/(TP + FP) Udio relevantnih primjera među dohvaćenim primjerima (npr. koje su oznake ispravno označene)

🎓 Odziv: TP/(TP + FN) Udio relevantnih primjera koji su dohvaćeni, bez obzira na to jesu li ispravno označeni

🎓 f1-rezultat: (2 * preciznost * odziv)/(preciznost + odziv) Ponderirani prosjek preciznosti i odziva; najbolja je vrijednost 1, a najlošija 0

🎓 Podrška: Broj pojavljivanja svake dohvaćene oznake

🎓 Točnost: (TP + TN)/(TP + TN + FP + FN) Postotak oznaka koje su točno predviđene za neki uzorak.

🎓 Makroprosjek: Izračun neponderiranog prosjeka metrika za svaku oznaku, bez uzimanja u obzir neravnoteže oznaka.

🎓 Ponderirani prosjek: Izračun prosjeka metrika za svaku oznaku, uzimajući u obzir neravnotežu oznaka tako da se one ponderiraju prema svojoj podršci (broj stvarnih primjera za svaku oznaku).

✅ Možeš li zaključiti koju metriku trebaš pratiti ako želiš da tvoj model smanji broj lažno negativnih rezultata?

## Vizualiziraj ROC krivulju ovog modela

[![Strojno učenje za početnike – Analiza uspješnosti logističke regresije pomoću ROC krivulja](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Klikni gornju sliku za kratak pregled ROC krivulja u videu

Napravimo još jednu vizualizaciju kako bismo vidjeli takozvanu krivulju „ROC”:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Pomoću Matplotliba prikaži [karakteristiku rada prijamnika](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) modela, odnosno ROC krivulju. ROC krivulje često se koriste za pregled izlaza klasifikatora u smislu istinski pozitivnih i lažno pozitivnih rezultata. „ROC krivulje obično prikazuju stopu istinski pozitivnih rezultata na osi Y, a stopu lažno pozitivnih rezultata na osi X.” Stoga su važni strmina krivulje i prostor između središnje linije i krivulje: želiš krivulju koja brzo raste i prelazi iznad linije. U našem slučaju u početku ima lažno pozitivnih rezultata, a zatim linija pravilno raste i prelazi iznad nje:

![ROC](../../../../translated_images/hr/ROC_2.777f20cdfc4988ca.webp)

Naposljetku, upotrijebi [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) biblioteke Scikit-learn da izračunaš stvarnu „površinu ispod krivulje” (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Rezultat je `0.9749908725812341`. Budući da se AUC kreće od 0 do 1, želiš visoku vrijednost jer će model koji daje 100 % točna predviđanja imati AUC od 1; u ovom je slučaju model _prilično dobar_. 

U budućim lekcijama o klasifikaciji naučit ćeš kako iterativno poboljšavati rezultate svog modela. No za sada, čestitamo! Završio/la si ove lekcije o regresiji!

---
## 🚀Izazov

Ima još mnogo toga za istražiti kad je riječ o logističkoj regresiji! No najbolji je način učenja eksperimentiranje. Pronađi skup podataka prikladan za ovu vrstu analize i izradi model. Što si naučio/la? Savjet: isprobaj [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) za zanimljive skupove podataka.

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Ponavljanje i samostalno učenje

Pročitaj prvih nekoliko stranica [ovog rada sa Stanforda](https://web.stanford.edu/~jurafsky/slp3/5.pdf) o nekim praktičnim primjenama logističke regresije. Razmisli o zadacima koji su prikladniji za jednu ili drugu vrstu regresije koju smo dosad proučavali. Što bi najbolje funkcioniralo?

## Zadatak 

[Ponovno pokušaj ovu lekciju o regresiji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->