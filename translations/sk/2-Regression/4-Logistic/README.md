# Logistická regresia na predpovedanie kategórií

![Infografika: logistická verzus lineárna regresia](../../../../translated_images/sk/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Táto lekcia je dostupná v jazyku R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Úvod

V tejto záverečnej lekcii o regresii sa pozrieme na jednu zo základných _klasických_ techník strojového učenia: logistickú regresiu. Túto techniku použijete na odhaľovanie vzorov a predpovedanie binárnych kategórií. Je táto cukrovinka čokoládová alebo nie? Je táto choroba nákazlivá alebo nie? Vyberie si tento zákazník tento produkt alebo nie? 

V tejto lekcii sa naučíte:

- Nová knižnica na vizualizáciu údajov
- Techniky logistickej regresie

✅ Prehĺbte svoje znalosti práce s týmto [vzdelávacím modulom](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Predpoklady

Po práci s tekvicovými údajmi ich už dostatočne poznáme na to, aby sme si uvedomili, že obsahujú jednu binárnu kategóriu, s ktorou môžeme pracovať: `Color`.

Vytvorme logistický regresný model, ktorý predpovie, vzhľadom na niekoľko premenných, _akú farbu bude daná tekvica pravdepodobne mať_ (oranžovú 🎃 alebo bielu 👻).

> Prečo hovoríme o binárnej klasifikácii v lekcii o regresii? Iba z dôvodu jazykového zjednodušenia, pretože logistická regresia je [v skutočnosti metóda klasifikácie](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), hoci je založená na lineárnom modeli. V ďalšej skupine lekcií sa dozviete o ďalších spôsoboch klasifikácie údajov.

## Definujte otázku

Na naše účely to vyjadríme binárne: „Biela“ alebo „Nie je biela“. V našom súbore údajov je aj kategória „pruhovaná“, no jej výskytov je málo, preto ju nepoužijeme. Po odstránení chýbajúcich hodnôt aj tak zmizne.

> 🎃 Zaujímavosť: biele tekvice niekedy nazývame aj „duchovské“ tekvice. Nedajú sa veľmi ľahko vyrezávať, takže nie sú také obľúbené ako oranžové, ale vyzerajú naozaj skvelo! Našu otázku by sme teda mohli preformulovať aj takto: „Duch“ alebo „Nie je duch“. 👻

## O logistickej regresii

Logistická regresia sa v niekoľkých dôležitých ohľadoch líši od lineárnej regresie, o ktorej ste sa učili predtým.

[![ML pre začiatočníkov – Pochopenie logistickej regresie na klasifikáciu v strojovom učení](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátke video s prehľadom logistickej regresie.

### Binárna klasifikácia

Logistická regresia neponúka rovnaké možnosti ako lineárna regresia. Prvá predpovedá binárnu kategóriu („biela alebo nie je biela“) zatiaľ čo druhá dokáže predpovedať spojité hodnoty, napríklad na základe pôvodu tekvice a času zberu predpovedať, _o koľko stúpne jej cena_.

![Model klasifikácie tekvíc](../../../../translated_images/sk/pumpkin-classifier.562771f104ad5436.webp)
> Infografika od [Dasaniho Madipalliho](https://twitter.com/dasani_decoded)

### Ďalšie klasifikácie

Existujú aj ďalšie typy logistickej regresie vrátane multinomickej a ordinálnej:

- **Multinomická**, zahŕňa viac než jednu kategóriu – „oranžová, biela a pruhovaná“.
- **Ordinálna**, zahŕňa usporiadané kategórie a hodí sa, ak chceme výsledky zoradiť logicky, podobne ako tekvice zoradené podľa konečného počtu veľkostí (mini,sm,med,lg,xl,xxl).

![Multinomická verzus ordinálna regresia](../../../../translated_images/sk/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Premenné spolu NEMUSIA korelovať

Pamätáte si, že lineárna regresia fungovala lepšie pri viac korelovaných premenných? Pri logistickej regresii je to naopak – premenné nemusia byť v súlade. To sa hodí pre tieto údaje, ktoré vykazujú pomerne slabé korelácie.

### Potrebujete veľa čistých údajov

Logistická regresia poskytne presnejšie výsledky, ak použijete viac údajov. Náš malý súbor údajov nie je na túto úlohu ideálny, preto na to pamätajte.

[![ML pre začiatočníkov – Analýza a príprava údajov pre logistickú regresiu](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátke video s prehľadom prípravy údajov pre lineárnu regresiu

✅ Zamyslite sa nad tým, aké typy údajov sa hodia na logistickú regresiu

## Cvičenie – upratanie údajov

Najprv údaje trochu vyčistite: odstráňte chýbajúce hodnoty a vyberte iba niektoré stĺpce:

1. Pridajte nasledujúci kód:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins.dropna(inplace=True)
    ```

    Vždy si môžete prezrieť svoj nový dátový rámec:

    ```python
    pumpkins.info
    ```

### Vizualizácia – kategóriový graf

Teraz ste už načítali [úvodný zápisník](./notebook.ipynb) s tekvicovými údajmi a upravili ste ho tak, aby obsahoval súbor údajov s niekoľkými premennými vrátane `Color`. Vizualizujme si dátový rámec v zápisníku pomocou inej knižnice: [Seaborn](https://seaborn.pydata.org/index.html), ktorá je postavená na knižnici Matplotlib, ktorú sme použili už skôr. 

Seaborn ponúka niekoľko šikovných spôsobov vizualizácie údajov. Môžete napríklad porovnať rozdelenia údajov pre každú hodnotu `Variety` a `Color` v kategóriovom grafe.

1. Vytvorte takýto graf pomocou funkcie `catplot` a použite naše tekvicové údaje `pumpkins`, pričom pre každú kategóriu tekvíc určite farebné mapovanie (oranžová alebo biela):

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

### Predspracovanie údajov: kódovanie príznakov a označení
Náš súbor údajov o tekviciach obsahuje v každom stĺpci reťazcové hodnoty. Ľudia s kategóriovými údajmi pracujú intuitívne, stroje však nie. Algoritmy strojového učenia dobre pracujú s číslami. Preto je kódovanie veľmi dôležitým krokom predspracovania údajov: umožňuje nám previesť kategóriové údaje na číselné bez straty informácií. Kvalitné kódovanie vedie k vytvoreniu kvalitného modelu.

Pri kódovaní príznakov existujú dva hlavné typy kódovačov:

1. Ordinálny kódovač: hodí sa pre ordinálne premenné, teda kategóriové premenné, ktorých hodnoty majú logické poradie, napríklad stĺpec `Item Size` v našom súbore údajov. Vytvorí mapovanie, v ktorom je každá kategória reprezentovaná číslom zodpovedajúcim jej poradiu v stĺpci.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategóriový kódovač: hodí sa pre nominálne premenné, teda kategóriové premenné, ktorých hodnoty nemajú logické poradie, napríklad pre všetky príznaky okrem `Item Size` v našom súbore údajov. Ide o kódovanie one-hot, pri ktorom je každá kategória reprezentovaná binárnym stĺpcom: kódovaná premenná má hodnotu 1, ak tekvica patrí do danej odrody, a inak hodnotu 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Potom sa `ColumnTransformer` používa na spojenie viacerých kódovačov do jedného kroku a ich použitie na príslušné stĺpce.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Na druhej strane pri kódovaní označenia používame triedu scikit-learn `LabelEncoder` ; ide o pomocnú triedu, ktorá normalizuje označenia tak, aby obsahovali iba hodnoty od 0 do n_classes-1 (v tomto prípade 0 a 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Po zakódovaní príznakov a označenia ich môžeme zlúčiť do nového dátového rámca `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Aké sú výhody použitia ordinálneho kódovača pre stĺpec `Item Size` ?

### Analyzujte vzťahy medzi premennými

Teraz, keď sme údaje predspracovali, môžeme analyzovať vzťahy medzi príznakmi a označením a získať predstavu o tom, ako dobre bude model vedieť predpovedať označenie na základe príznakov.
Najlepším spôsobom takejto analýzy je vykresliť údaje. Opäť použijeme funkciu Seaborn `catplot` na vizualizáciu vzťahov medzi premennými `Item Size`,  `Variety` a `Color` v kategóriovom grafe. Na lepšie vykreslenie údajov použijeme zakódovaný stĺpec `Item Size` a nezakódovaný stĺpec `Variety` .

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
![Catplot vizualizovaných údajov](../../../../translated_images/sk/pumpkins_catplot_2.87a354447880b388.webp)

### Použite rojový graf

Keďže farba je binárna kategória (Biela alebo nie), vyžaduje si [špecializovaný prístup](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) k vizualizácii. Existujú aj ďalšie spôsoby, ako vizualizovať vzťah tejto kategórie k iným premenným. 

Premenné môžete zobraziť vedľa seba pomocou grafov Seaborn.

1. Skúste zobraziť rozdelenie hodnôt pomocou rojového grafu:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Roj vizualizovaných údajov](../../../../translated_images/sk/swarm_2.efeacfca536c2b57.webp)

**Pozor**: vyššie uvedený kód môže vyvolať upozornenie, pretože seaborn nedokáže v rojovom grafe zobraziť také množstvo dátových bodov. Jedným z možných riešení je zmenšiť značky pomocou parametra „size“. Majte však na pamäti, že to zhorší čitateľnosť grafu.


> **🧮 Matematika v pozadí**
>
> Logistická regresia sa opiera o koncept „maximálnej vierohodnosti“ a používa [sigmoidné funkcie](https://wikipedia.org/wiki/Sigmoid_function). Sigmoidná funkcia má v grafe tvar písmena „S“. Prevezme hodnotu a prevedie ju na hodnotu v intervale od 0 do 1. Jej krivka sa nazýva aj logistická krivka. Jej vzorec vyzerá takto:
>
> ![logistická funkcia](../../../../translated_images/sk/sigmoid.8b7ba9d095c789cf.webp)
>
> Stred sigmoidnej funkcie sa nachádza v bode x = 0, L je maximálna hodnota krivky a k určuje jej strmosť. Ak je výsledok funkcie väčší ako 0,5, príslušné označenie dostane triedu „1“ binárnej voľby. V opačnom prípade sa zaradí do triedy „0“.

## Vytvorte svoj model

Vytvorenie modelu na vykonávanie binárnej klasifikácie je v Scikit-learn prekvapivo jednoduché.

[![ML pre začiatočníkov – Logistická regresia na klasifikáciu údajov](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátke video s prehľadom vytvárania modelu lineárnej regresie

1. Vyberte premenné, ktoré chcete použiť v klasifikačnom modeli, a rozdeľte údaje na trénovaciu a testovaciu množinu pomocou volania `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Teraz môžete natrénovať model volaním `fit()` s trénovacími údajmi a vypísať jeho výsledok:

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

    Pozrite si prehľad výsledkov svojho modelu. Nie je to zlé, ak vezmeme do úvahy, že máte iba približne 1 000 riadkov údajov:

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

## Lepšie pochopenie pomocou matice zmätkov

Hoci môžete získať prehľad výsledkov [výrazov](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) vypísaním vyššie uvedených položiek, možno svojmu modelu ľahšie porozumiete pomocou [matice zmätkov](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) , ktorá nám pomôže pochopiť, ako si model počína.

> 🎓 „[Matica zmätkov](https://wikipedia.org/wiki/Confusion_matrix)' (alebo „matica chýb“) je tabuľka, ktorá zobrazuje pravdivé a nepravdivé pozitívne a negatívne výsledky vášho modelu, a umožňuje tak posúdiť presnosť predpovedí.

1. Ak chcete použiť metriku matice zmätkov, zavolajte `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Pozrite si maticu zmätkov svojho modelu:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

V knižnici Scikit-learn predstavujú riadky matice zmätkov (os 0) skutočné označenia a stĺpce (os 1) predpovedané označenia.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Čo sa tu deje? Povedzme, že náš model má zaradiť tekvice do jednej z dvoch binárnych kategórií: „biela“ a „nie je biela“.

- Ak model predpovie, že tekvica nie je biela, a v skutočnosti patrí do kategórie „nie je biela“, nazývame to pravdivo negatívnym výsledkom, ktorý znázorňuje číslo vľavo hore.
- Ak model predpovie, že tekvica je biela, no v skutočnosti patrí do kategórie „nie je biela“, nazývame to nepravdivo negatívnym výsledkom, ktorý znázorňuje číslo vľavo dole. 
- Ak model predpovie, že tekvica nie je biela, no v skutočnosti patrí do kategórie „biela“, nazývame to nepravdivo pozitívnym výsledkom, ktorý znázorňuje číslo vpravo hore. 
- Ak model predpovie, že tekvica je biela, a v skutočnosti patrí do kategórie „biela“, nazývame to pravdivo pozitívnym výsledkom, ktorý znázorňuje číslo vpravo dole.

Ako ste už asi uhádli, je lepšie dosiahnuť väčší počet pravdivo pozitívnych a pravdivo negatívnych výsledkov a menší počet nepravdivo pozitívnych a nepravdivo negatívnych výsledkov, pretože to znamená, že model funguje lepšie.

Ako súvisí matica zmätkov s presnosťou (0.85) a úplnosťou? Pamätajte, že vyššie vypísaná klasifikačná správa uvádzala presnosť (0.67).

Presnosť = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Úplnosť = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ O: Podľa matice zámeny, ako si model počínal? O: Nie zle; správne klasifikoval veľa pravých negatívnych prípadov, ale bolo aj niekoľko falošne negatívnych prípadov. 

Vráťme sa k pojmom, ktoré sme si prešli skôr, a pomôžme si označeniami v matici zámeny: TP/TN a FP/FN:

🎓 Presnosť: TP/(TP + FP) Podiel relevantných prípadov medzi získanými prípadmi (napr. ktoré označenia boli správne priradené)

🎓 Úplnosť: TP/(TP + FN) Podiel relevantných prípadov, ktoré sa podarilo získať, bez ohľadu na to, či boli správne označené

🎓 skóre f1: (2 * presnosť * úplnosť)/(presnosť + úplnosť) Vážený priemer presnosti a úplnosti; najlepšie skóre je 1 a najhoršie 0

🎓 Podpora: Počet výskytov každého získaného označenia

🎓 Presnosť klasifikácie: (TP + TN)/(TP + TN + FP + FN) Percento označení, ktoré boli pre danú vzorku predpovedané správne.

🎓 Makro priemer: Výpočet neváženého priemeru metrík pre každé označenie bez zohľadnenia nerovnováhy medzi označeniami.

🎓 Vážený priemer: Výpočet priemeru metrík pre každé označenie so zohľadnením nerovnováhy medzi označeniami; jednotlivé hodnoty sa vážia podľa podpory (počtu skutočných prípadov pre každé označenie).

✅ Viete odhadnúť, ktorú metriku by ste mali sledovať, ak chcete, aby váš model znížil počet falošne negatívnych prípadov?

## Vizualizácia ROC krivky tohto modelu

[![Strojové učenie pre začiatočníkov – analýza výkonnosti logistickej regresie pomocou ROC kriviek](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátke video o ROC krivkách

Vytvorme ešte jednu vizualizáciu, aby sme si pozreli takzvanú krivku „ROC“:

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

Pomocou Matplotlib vykreslite modelovu [charakteristiku prevádzkovej vlastnosti prijímača](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) alebo ROC. ROC krivky sa často používajú na znázornenie výstupu klasifikátora z hľadiska pravých a falošných pozitívnych prípadov. „Na osi Y ROC kriviek sa zvyčajne zobrazuje miera pravých pozitívnych prípadov a na osi X miera falošných pozitívnych prípadov.“ Dôležitá je teda strmosť krivky a vzdialenosť medzi ňou a stredovou čiarou: krivka by mala rýchlo stúpať a dostať sa nad túto čiaru. V našom prípade sa najprv objavia falošné pozitívne prípady a potom krivka správne stúpa nad čiaru:

![ROC](../../../../translated_images/sk/ROC_2.777f20cdfc4988ca.webp)

Nakoniec pomocou [`roc_auc_score` rozhrania API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) knižnice Scikit-learn vypočítajte skutočnú „plochu pod krivkou“ (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Výsledok je `0.9749908725812341`. Keďže hodnota AUC sa pohybuje od 0 do 1, čím je vyššia, tým lepšie. Model, ktorý predpovedá na 100 % správne, bude mať hodnotu AUC 1; v tomto prípade je model _celkom dobrý_. 

V nasledujúcich lekciách o klasifikácii sa naučíte, ako postupným vylepšovaním zvyšovať skóre svojho modelu. Zatiaľ vám však blahoželáme! Dokončili ste tieto lekcie o regresii!

---
## 🚀 Výzva

O logistickej regresii sa dá povedať ešte veľa! Najlepšie sa však naučíte experimentovaním. Nájdite súbor údajov vhodný na tento typ analýzy a vytvorte na jeho základe model. Čo ste zistili? Tip: skúste [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) kde nájdete zaujímavé súbory údajov.

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Opakovanie a samostatné štúdium

Prečítajte si prvých niekoľko strán [tohto článku zo Stanfordu](https://web.stanford.edu/~jurafsky/slp3/5.pdf) o niekoľkých praktických využitiach logistickej regresie. Zamyslite sa nad úlohami, pre ktoré sa viac hodí jeden alebo druhý typ regresie, ktorými sme sa doteraz zaoberali. Ktorý by bol najvhodnejší?

## Zadanie 

[Zopakujte si túto regresiu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->