# Logistická regresia na predpovedanie kategórií

![Infografika o logistickej a lineárnej regresii](../../../../translated_images/sk/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Táto lekcia je dostupná v jazyku R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Úvod

V tejto záverečnej lekcii o regresii sa pozrieme na jednu zo základných _klasických_ techník strojového učenia (ML) — logistickú regresiu. Túto techniku môžete použiť na odhalenie vzorcov, ktoré pomáhajú predpovedať binárne kategórie. Je táto cukrovinka čokoládová alebo nie? Je táto choroba nákazlivá alebo nie? Vyberie si tento zákazník tento produkt alebo nie? 

V tejto lekcii sa naučíte:

- Nová knižnica na vizualizáciu údajov
- Techniky logistickej regresie

✅ Prehĺbte si znalosti práce s týmto typom regresie v tomto [výučbovom module](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Predpoklady

Po práci s údajmi o tekviciach ich už dostatočne poznáme na to, aby sme si uvedomili, že obsahujú jednu binárnu kategóriu, s ktorou môžeme pracovať: `Color`.

Vytvorme logistický regresný model, ktorý na základe niekoľkých premenných predpovie, _akú farbu bude mať daná tekvica s najväčšou pravdepodobnosťou_ (oranžovú 🎃 alebo bielu 👻).

> Prečo v lekcii zaradenej medzi regresiu hovoríme o binárnej klasifikácii? Len z dôvodu jazykového zjednodušenia, pretože logistická regresia je [v skutočnosti klasifikačná metóda](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), hoci je založená na lineárnom modeli. O ďalších spôsoboch klasifikácie údajov sa dozviete v nasledujúcej skupine lekcií.

## Definovanie otázky

Na naše účely to vyjadríme binárne: „Biela“ alebo „Nie je biela“. V našej množine údajov sa nachádza aj kategória „pruhovaná“, ale je v nej len niekoľko prípadov, preto ju nepoužijeme. Po odstránení nulových hodnôt z množiny údajov aj tak zmizne.

> 🎃 Zaujímavosť: biele tekvice niekedy nazývame „duchovými“ tekvicami. Vyrezávať ich nie je práve jednoduché, preto nie sú také obľúbené ako oranžové, ale vyzerajú pekne! Našu otázku by sme teda mohli preformulovať aj takto: „Duch“ alebo „Nie je duch“. 👻

## O logistickej regresii

Logistická regresia sa v niekoľkých dôležitých ohľadoch líši od lineárnej regresie, o ktorej ste sa učili predtým.

[![ML pre začiatočníkov – porozumenie logistickej regresii na klasifikáciu v strojovom učení](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátky prehľad logistickej regresie.

### Binárna klasifikácia

Logistická regresia neponúka rovnaké možnosti ako lineárna regresia. Prvá predpovedá binárnu kategóriu („biela alebo nie je biela“) zatiaľ čo druhá dokáže predpovedať spojité hodnoty, napríklad cenu tekvice na základe jej pôvodu a času zberu, _o koľko sa zvýši jej cena_.

![Model klasifikácie tekvíc](../../../../translated_images/sk/pumpkin-classifier.562771f104ad5436.webp)
> Infografika od autora [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Ďalšie typy klasifikácie

Existujú aj ďalšie typy logistickej regresie vrátane multinomickej a ordinálnej:

- **Multinomická**, zahŕňa viac než jednu kategóriu – „oranžová, biela a pruhovaná“.
- **Ordinálna**, zahŕňa usporiadané kategórie. Hodí sa, ak chceme výsledky logicky zoradiť, napríklad ako tekvice rozdelené podľa konečného počtu veľkostí (mini, malé, stredné, veľké, extra veľké, XXL).

![Multinomická a ordinálna regresia](../../../../translated_images/sk/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Premenné NEMUSIA korelovať

Pamätáte si, že lineárna regresia fungovala lepšie pri silnejšie korelovaných premenných? Pri logistickej regresii je to naopak – premenné nemusia byť navzájom prepojené. To sa hodí pri týchto údajoch, v ktorých sú korelácie pomerne slabé.

### Potrebujete veľa čistých údajov

Logistická regresia poskytne presnejšie výsledky, ak použijete viac údajov. Naša malá množina údajov nie je na túto úlohu ideálna, preto na to nezabúdajte.

[![ML pre začiatočníkov – analýza a príprava údajov na logistickú regresiu](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátky prehľad prípravy údajov na lineárnu regresiu

✅ Zamyslite sa, aké typy údajov by sa dali dobre použiť pri logistickej regresii

## Cvičenie – úprava údajov

Najprv údaje trochu vyčistíme, odstránime nulové hodnoty a vyberieme len niektoré stĺpce:

1. Pridajte nasledujúci kód:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Nový dátový rámec si môžete kedykoľvek prezrieť:

    ```python
    pumpkins.info
    ```

### Vizualizácia – kategóriový graf

Už ste znova načítali [úvodný zápisník](./notebook.ipynb) s údajmi o tekviciach a vyčistili ich tak, aby zostala množina údajov s niekoľkými premennými vrátane `Color`. Vizualizujme dátový rámec v zápisníku pomocou inej knižnice: [Seaborn](https://seaborn.pydata.org/index.html), ktorá je postavená na knižnici Matplotlib, ktorú sme použili predtým. 

Seaborn ponúka niekoľko užitočných spôsobov vizualizácie údajov. Môžete napríklad porovnať rozdelenia údajov pre každú `Variety` a `Color` v kategóriovom grafe.

1. Vytvorte takýto graf pomocou funkcie `catplot` , a to s použitím našich údajov o tekviciach `pumpkins`a zadaním farebného mapovania pre každú kategóriu tekvice (oranžovú alebo bielu):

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

    ![Mriežka vizualizovaných údajov](../../../../translated_images/sk/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Predspracovanie údajov: kódovanie príznakov a cieľovej premennej
Všetky stĺpce v našej množine údajov o tekviciach obsahujú textové hodnoty. Práca s kategóriovými údajmi je pre ľudí intuitívna, nie však pre počítače. Algoritmy strojového učenia pracujú dobre s číslami. Preto je kódovanie veľmi dôležitým krokom predspracovania údajov, keďže nám umožňuje previesť kategóriové údaje na číselné bez straty informácií. Kvalitné kódovanie vedie k vytvoreniu kvalitného modelu.

Pri kódovaní príznakov existujú dva hlavné typy kódovacích nástrojov:

1. Ordinálny kódovací nástroj: hodí sa pre ordinálne premenné, teda kategóriové premenné, ktorých údaje majú logické poradie, ako napríklad stĺpec `Item Size` v našej množine údajov. Vytvorí mapovanie, v ktorom je každá kategória reprezentovaná číslom zodpovedajúcim jej poradiu v stĺpci.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategóriový kódovací nástroj: hodí sa pre nominálne premenné, teda kategóriové premenné, ktorých údaje nemajú logické poradie, ako všetky príznaky okrem `Item Size` v našej množine údajov. Ide o kódovanie one-hot, pri ktorom je každá kategória reprezentovaná binárnym stĺpcom: kódovaná premenná má hodnotu 1, ak tekvica patrí do danej odrody, a inak má hodnotu 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Potom sa `ColumnTransformer` používa na spojenie viacerých kódovacích nástrojov do jedného kroku a na ich použitie v príslušných stĺpcoch.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Na zakódovanie cieľovej premennej naopak použijeme triedu scikit-learn `LabelEncoder` ; ide o pomocnú triedu, ktorá normalizuje označenia tak, aby obsahovali len hodnoty od 0 po n_classes-1 (teda 0 a 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Po zakódovaní príznakov aj cieľovej premennej ich môžeme zlúčiť do nového dátového rámca `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Aké sú výhody použitia ordinálneho kódovacieho nástroja pre stĺpec `Item Size` ?

### Analýza vzťahov medzi premennými

Po predspracovaní údajov môžeme analyzovať vzťahy medzi príznakmi a cieľovou premennou a získať predstavu o tom, ako dobre bude model schopný predpovedať cieľovú premennú na základe príznakov.
Najlepším spôsobom takejto analýzy je vykresliť údaje. Opäť použijeme funkciu Seaborn `catplot` na vizualizáciu vzťahov medzi `Item Size`,  `Variety` a `Color` v kategóriovom grafe. Na lepšie vykreslenie údajov použijeme zakódovaný stĺpec `Item Size` a nezakódovaný stĺpec `Variety` .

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
![Kategóriový graf s vizualizovanými údajmi](../../../../translated_images/sk/pumpkins_catplot_2.87a354447880b388.webp)

### Použitie rojového grafu

Keďže farba je binárna kategória (Biela alebo nie), na jej vizualizáciu je potrebný „ [špecializovaný prístup](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) “. Existujú aj iné spôsoby vizualizácie vzťahu tejto kategórie k ostatným premenným. 

Premenné môžete zobraziť vedľa seba pomocou grafov Seaborn.

1. Vyskúšajte rojový graf na zobrazenie rozdelenia hodnôt:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Roj vizualizovaných údajov](../../../../translated_images/sk/swarm_2.efeacfca536c2b57.webp)

**Pozor**: Vyššie uvedený kód môže vyvolať upozornenie, pretože seaborn nedokáže zobraziť také množstvo dátových bodov v rojovom grafe. Jedným z možných riešení je zmenšiť značku pomocou parametra 'size'. Upozorňujeme však, že to ovplyvní čitateľnosť grafu.


> **🧮 Ukážka matematiky**
>
> Logistická regresia vychádza z konceptu „maximálnej vierohodnosti“ a používa [sigmoidné funkcie](https://wikipedia.org/wiki/Sigmoid_function). Graf sigmoidnej funkcie má tvar písmena „S“. Funkcia vezme hodnotu a prevedie ju na hodnotu v rozsahu od 0 do 1. Jej krivka sa nazýva aj logistická krivka. Jej vzorec vyzerá takto:
>
> ![logistická funkcia](../../../../translated_images/sk/sigmoid.8b7ba9d095c789cf.webp)
>
> Stred sigmoidnej funkcie sa nachádza v bode x = 0, L je maximálna hodnota krivky a k vyjadruje jej strmosť. Ak je výsledok funkcie vyšší ako 0,5, danej vzorke sa priradí trieda „1“ z binárnej dvojice. V opačnom prípade sa zaradí do triedy „0“.

## Vytvorenie modelu

Vytvoriť model na binárnu klasifikáciu je v Scikit-learn prekvapivo jednoduché.

[![ML pre začiatočníkov – logistická regresia na klasifikáciu údajov](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátky prehľad vytvárania modelu lineárnej regresie

1. Vyberte premenné, ktoré chcete použiť v klasifikačnom modeli, a rozdeľte údaje na trénovaciu a testovaciu množinu pomocou volania `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Teraz môžete model natrénovať zavolaním `fit()` s trénovacími údajmi a vypísať jeho výsledok:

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

    Pozrite si výsledkovú tabuľu svojho modelu. Nie je to zlé, ak vezmeme do úvahy, že máte len približne 1 000 riadkov údajov:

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

## Lepšie porozumenie pomocou matice zámen

Hoci si môžete vytvoriť prehľad výsledkov [výrazov](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) vypísaním vyššie uvedených položiek, modelu možno ľahšie porozumiete pomocou [matice zámen](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) , ktorá nám pomôže pochopiť, ako sa modelu darí.

> 🎓 „[matica zámen](https://wikipedia.org/wiki/Confusion_matrix)' (“ alebo „matica chýb“) je tabuľka, ktorá zobrazuje pravdivo a nepravdivo pozitívne aj negatívne predikcie vášho modelu, a umožňuje tak posúdiť presnosť predpovedí.

1. Ak chcete použiť metriku matice zámen, zavolajte `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Pozrite si maticu zámen svojho modelu:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

V Scikit-learn predstavujú riadky matíc zámen (os 0) skutočné označenia a stĺpce (os 1) predpovedané označenia.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Čo sa tu deje? Predstavme si, že model má klasifikovať tekvice do dvoch binárnych kategórií: „biela“ a „nie je biela“.

- Ak váš model predpovie, že tekvica nie je biela, a v skutočnosti patrí do kategórie „nie je biela“, nazývame to pravdivo negatívnym výsledkom; znázorňuje ho číslo vľavo hore.
- Ak váš model predpovie, že tekvica je biela, ale v skutočnosti patrí do kategórie „nie je biela“, nazývame to nepravdivo negatívnym výsledkom; znázorňuje ho číslo vľavo dole. 
- Ak váš model predpovie, že tekvica nie je biela, ale v skutočnosti patrí do kategórie „biela“, nazývame to nepravdivo pozitívnym výsledkom; znázorňuje ho číslo vpravo hore. 
- Ak váš model predpovie, že tekvica je biela, a v skutočnosti patrí do kategórie „biela“, nazývame to pravdivo pozitívnym výsledkom; znázorňuje ho číslo vpravo dole.

Ako ste možno uhádli, je lepšie mať viac pravdivo pozitívnych a pravdivo negatívnych výsledkov a menej nepravdivo pozitívnych a nepravdivo negatívnych výsledkov, čo znamená, že model dosahuje lepšie výsledky.

Ako súvisí matica zámen s presnosťou a úplnosťou? Pripomeňme si, že vyššie vypísaná klasifikačná správa uvádzala presnosť (0.85) a úplnosť (0.67).

Presnosť = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Úplnosť = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ Otázka: Ako sa modelu darilo podľa matice zámen? Odpoveď: Nie zle; máme pomerne veľa pravých negatívnych prípadov, ale aj niekoľko falošne negatívnych prípadov. 

Vráťme sa k pojmom, ktoré sme videli predtým, a pomôžme si zobrazením TP/TN a FP/FN:

🎓 Presnosť: TP/(TP + FP) Podiel relevantných prípadov medzi nájdenými prípadmi (napr. ktoré štítky boli správne označené)

🎓 Úplnosť: TP/(TP + FN) Podiel relevantných prípadov, ktoré sa našli, či už boli správne označené, alebo nie

🎓 F1-skóre: (2 * presnosť * úplnosť)/(presnosť + úplnosť) Vážený priemer presnosti a úplnosti, pričom najlepšia hodnota je 1 a najhoršia 0

🎓 Podpora: Počet výskytov každého nájdeného štítka

🎓 Presnosť klasifikácie: (TP + TN)/(TP + TN + FP + FN) Percento štítkov, ktoré boli pre danú vzorku predikované správne.

🎓 Makro priemer: Výpočet neváženého priemeru metrík pre každý štítok bez zohľadnenia nevyváženosti štítkov.

🎓 Vážený priemer: Výpočet priemeru metrík pre každý štítok so zohľadnením nevyváženosti štítkov, ktoré sa vážia podľa podpory (počtu skutočných prípadov pre každý štítok).

✅ Napadá vám, ktorú metriku by ste mali sledovať, ak chcete, aby váš model znížil počet falošne negatívnych prípadov?

## Vizualizácia ROC krivky tohto modelu

[![ML pre začiatočníkov – analýza výkonu logistickej regresie pomocou ROC kriviek](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátke video o ROC krivkách

Ukážme si ešte jednu vizualizáciu takzvanej krivky „ROC“:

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

Pomocou Matplotlib vykreslite [prevádzkovú charakteristiku prijímača](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) alebo ROC. ROC krivky sa často používajú na znázornenie výstupu klasifikátora z hľadiska pravých a falošných pozitívnych prípadov. „Na osi Y ROC kriviek sa zvyčajne zobrazuje miera pravých pozitívnych prípadov a na osi X miera falošných pozitívnych prípadov.“ Dôležitá je teda strmosť krivky a priestor medzi ňou a priamkou v polovici grafu: chceme, aby krivka rýchlo stúpala a dostala sa nad túto priamku. V našom prípade sa najprv objavia falošne pozitívne prípady a potom krivka správne stúpa nad priamku:

![ROC](../../../../translated_images/sk/ROC_2.777f20cdfc4988ca.webp)

Nakoniec použite knižnicu Scikit-learn [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) na výpočet skutočnej „plochy pod krivkou“ (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Výsledok je `0.9749908725812341`. Keďže AUC nadobúda hodnoty od 0 do 1, chcete dosiahnuť vysoké skóre, pretože model, ktorý má v predikciách 100 % úspešnosť, bude mať AUC 1; v tomto prípade je model _celkom dobrý_. 

V budúcich lekciách o klasifikácii sa naučíte opakovane upravovať model a zlepšovať jeho skóre. Zatiaľ vám však blahoželáme! Dokončili ste tieto lekcie o regresii!

---
## 🚀Výzva

V súvislosti s logistickou regresiou je toho ešte veľa, čo treba preskúmať! Najlepšie sa však naučíte experimentovaním. Nájdite súbor údajov vhodný na tento typ analýzy a vytvorte pomocou neho model. Čo ste zistili? tip: skúste [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) nájdete tam zaujímavé súbory údajov.

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Opakovanie a samostatné štúdium

Prečítajte si prvých niekoľko strán [tohto článku zo Stanfordu](https://web.stanford.edu/~jurafsky/slp3/5.pdf) o niektorých praktických využitiach logistickej regresie. Zamyslite sa nad tým, ktoré úlohy sa lepšie hodia pre jeden alebo druhý typ regresie, ktoré sme doteraz preberali. Čo by fungovalo najlepšie?

## Zadanie 

[Zopakujte si túto regresiu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->