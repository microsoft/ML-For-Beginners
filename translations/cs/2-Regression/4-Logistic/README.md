# Logistická regrese pro předpovídání kategorií

![Infografika o logistické a lineární regresi](../../../../translated_images/cs/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Tato lekce je dostupná v jazyce R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Úvod

V této závěrečné lekci o regresi se podíváme na jednu ze základních _klasických_ technik ML: logistickou regresi. Tuto techniku použijete k odhalování vzorců, které umožňují předpovídat binární kategorie. Je tato cukrovinka čokoládová, nebo ne? Je tato nemoc nakažlivá, nebo ne? Vybere si tento zákazník tento produkt, nebo ne? 

V této lekci se naučíte:

- novou knihovnu pro vizualizaci dat
- techniky logistické regrese

✅ Prohlubte své znalosti práce s tímto typem regrese v tomto [výukovém modulu](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Předpoklady

Po práci s daty o dýních už je dobře známe a uvědomujeme si, že můžeme pracovat s jednou binární kategorií: `Color`.

Sestavme logistický regresní model, který předpoví, _jakou barvu bude daná dýně pravděpodobně mít_ (oranžovou 🎃, nebo bílou 👻).

> Proč mluvíme o binární klasifikaci v lekci zaměřené na regresi? Jen kvůli jazykovému zjednodušení: logistická regrese je [ve skutečnosti klasifikační metoda](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), byť založená na lineárním modelu. O dalších způsobech klasifikace dat se dozvíte v následující skupině lekcí.

## Vymezte otázku

Pro naše účely to vyjádříme binárně: „Bílá“, nebo „Není bílá“. V naší datové sadě je také kategorie „pruhovaná“, ale vyskytuje se jen zřídka, takže ji nepoužijeme. Po odstranění prázdných hodnot stejně zmizí.

> 🎃 Zajímavost: bílým dýním někdy říkáme „duchovské“ dýně. Nevyřezávají se zrovna snadno, takže nejsou tak oblíbené jako oranžové, ale vypadají skvěle! Naši otázku bychom tedy mohli přeformulovat také takto: „Duch“, nebo „Není duch“. 👻

## O logistické regresi

Logistická regrese se od lineární regrese, o které jste se učili dříve, v několika důležitých ohledech liší.

[![ML pro začátečníky – porozumění logistické regresi pro klasifikaci pomocí strojového učení](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Kliknutím na obrázek výše si pustíte krátký přehled logistické regrese.

### Binární klasifikace

Logistická regrese nenabízí stejné možnosti jako lineární regrese. První z nich předpovídá binární kategorii („bílá, nebo ne bílá“) zatímco druhá dokáže předpovídat spojité hodnoty, například na základě původu dýně a doby sklizně předpovědět, _o kolik se zvýší její cena_.

![Model klasifikace dýní](../../../../translated_images/cs/pumpkin-classifier.562771f104ad5436.webp)
> Infografika od uživatele [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Další typy klasifikace

Existují i další typy logistické regrese, například multinomická a ordinální:

- **Multinomická**, pracuje s více než jednou kategorií – „oranžová, bílá a pruhovaná“.
- **Ordinální**, pracuje s uspořádanými kategoriemi. Hodí se, pokud chceme výsledky logicky seřadit, například naše dýně podle konečného počtu velikostí (mini,sm,med,lg,xl,xxl).

![Multinomická a ordinální regrese](../../../../translated_images/cs/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Proměnné spolu NEMUSÍ korelovat

Vzpomeňte si, že lineární regrese fungovala lépe, když proměnné více korelovaly. U logistické regrese je tomu naopak – proměnné se nemusejí shodovat. To se hodí pro tato data, která vykazují poměrně slabé korelace.

### Potřebujete hodně čistých dat

Logistická regrese poskytne přesnější výsledky, pokud použijete více dat. Naše malá datová sada není pro tento úkol ideální, mějte to proto na paměti.

[![ML pro začátečníky – analýza a příprava dat pro logistickou regresi](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Kliknutím na obrázek výše si pustíte krátký přehled přípravy dat pro lineární regresi

✅ Zamyslete se, jaké typy dat se hodí pro logistickou regresi

## Cvičení – vyčištění dat

Nejprve data trochu vyčistěte: odstraňte prázdné hodnoty a vyberte jen některé sloupce:

1. Přidejte následující kód:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Nový datový rámec si můžete kdykoli prohlédnout:

    ```python
    pumpkins.info
    ```

### Vizualizace – kategoriální graf

Nyní jste znovu načetli [úvodní poznámkový blok](./notebook.ipynb) s daty o dýních a vyčistili je tak, aby zůstala datová sada s několika proměnnými, včetně sloupce `Color`. Vizualizujme datový rámec v poznámkovém bloku pomocí jiné knihovny: [Seaborn](https://seaborn.pydata.org/index.html), která je postavena na knihovně Matplotlib, kterou jsme použili dříve. 

Seaborn nabízí několik šikovných způsobů vizualizace dat. Můžete například porovnat rozložení dat pro každou hodnotu `Variety` a `Color` v kategoriálním grafu.

1. Takový graf vytvořte pomocí `catplot` funkce a našich dat o dýních `pumpkins`, přičemž pro každou kategorii dýní určete barevné mapování (oranžová, nebo bílá):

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

    ![Mřížka vizualizovaných dat](../../../../translated_images/cs/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Předzpracování dat: kódování příznaků a štítků
Naše datová sada dýní obsahuje ve všech sloupcích řetězcové hodnoty. Pro lidi je práce s kategoriálními daty intuitivní, ale pro stroje nikoli. Algoritmům strojového učení vyhovují čísla. Proto je kódování velmi důležitým krokem předzpracování dat, protože umožňuje převést kategoriální data na číselná, aniž bychom ztratili jakékoli informace. Správné kódování vede k vytvoření kvalitního modelu.

Pro kódování příznaků existují dva hlavní typy kodérů:

1. Ordinální kodér: hodí se pro ordinální proměnné, tedy kategoriální proměnné, jejichž hodnoty mají logické pořadí, jako například sloupec `Item Size` v naší datové sadě. Vytvoří mapování, v němž je každá kategorie zastoupena číslem odpovídajícím jejímu pořadí ve sloupci.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategoriální kodér: hodí se pro nominální proměnné, tedy kategoriální proměnné, jejichž hodnoty nemají logické pořadí, jako všechny příznaky kromě `Item Size` v naší datové sadě. Jde o kódování one-hot, což znamená, že každou kategorii zastupuje binární sloupec: zakódovaná proměnná má hodnotu 1, pokud dýně patří do dané hodnoty Variety, a jinak 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Poté se `ColumnTransformer` použije ke sloučení více kodérů do jediného kroku a k jejich aplikaci na příslušné sloupce.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Na druhou stranu ke kódování štítku použijeme třídu scikit-learn `LabelEncoder` , což je pomocná třída, která normalizuje štítky tak, aby obsahovaly pouze hodnoty od 0 do n_classes-1 (zde 0 a 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Po zakódování příznaků a štítku je můžeme sloučit do nového datového rámce `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Jaké jsou výhody použití ordinálního kodéru pro sloupec `Item Size` ?

### Analyzujte vztahy mezi proměnnými

Nyní, když jsme data předzpracovali, můžeme analyzovat vztahy mezi příznaky a štítkem a získat představu o tom, jak dobře bude model schopen předpovědět štítek na základě příznaků.
Nejlépe tento typ analýzy provedeme vykreslením dat. Opět použijeme funkci Seaborn `catplot` , abychom vizualizovali vztahy mezi `Item Size`,  `Variety` a `Color` v kategoriálním grafu. Pro lepší vykreslení dat použijeme zakódovaný sloupec `Item Size` a nezakódovaný sloupec `Variety` .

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
![Kategorický graf vizualizovaných dat](../../../../translated_images/cs/pumpkins_catplot_2.87a354447880b388.webp)

### Použijte swarm graf

Protože Color je binární kategorie (Bílá, nebo ne), vyžaduje „ [specializovaný přístup](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) k vizualizaci“. Vztah této kategorie k ostatním proměnným lze zobrazit i jinými způsoby. 

Proměnné můžete zobrazit vedle sebe pomocí grafů Seaborn.

1. Vyzkoušejte swarm graf, který zobrazí rozložení hodnot:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Roj vizualizovaných dat](../../../../translated_images/cs/swarm_2.efeacfca536c2b57.webp)

**Pozor**: výše uvedený kód může vyvolat varování, protože seaborn nedokáže zobrazit takové množství datových bodů ve swarm grafu. Jedním z možných řešení je zmenšit značky pomocí parametru 'size'. Mějte však na paměti, že tím ovlivníte čitelnost grafu.


> **🧮 Ukážeme si matematiku**
>
> Logistická regrese vychází z konceptu „maximální věrohodnosti“ a používá [sigmoidní funkce](https://wikipedia.org/wiki/Sigmoid_function). „Sigmoidní funkce“ má v grafu tvar písmene „S“. Přijme hodnotu a převede ji na hodnotu mezi 0 a 1. Její křivka se také nazývá logistická křivka. Její vzorec vypadá takto:
>
> ![logistická funkce](../../../../translated_images/cs/sigmoid.8b7ba9d095c789cf.webp)
>
> Střed sigmoidní funkce se nachází v bodě x = 0, L označuje maximální hodnotu křivky a k její strmost. Pokud je výsledek funkce vyšší než 0,5, bude příslušnému štítku přiřazena třída „1“ z binární dvojice. Jinak bude zařazen do třídy „0“.

## Sestavte model

Sestavení modelu pro tuto binární klasifikaci je v knihovně Scikit-learn překvapivě jednoduché.

[![ML pro začátečníky – logistická regrese pro klasifikaci dat](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Kliknutím na obrázek výše si pustíte krátký přehled sestavení modelu lineární regrese

1. Vyberte proměnné, které chcete použít v klasifikačním modelu, a rozdělte data na trénovací a testovací sady zavoláním `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Nyní můžete model natrénovat zavoláním `fit()` s trénovacími daty a vypsat jeho výsledek:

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

    Podívejte se na výsledky svého modelu. Nejsou špatné, když vezmete v úvahu, že máte jen asi 1 000 řádků dat:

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

## Lepší porozumění pomocí matice záměn

Přehled výsledků můžete získat [výrazy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) vypsáním výše uvedených položek, ale modelu možná snáze porozumíte pomocí [matice záměn](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) , která nám pomůže zjistit, jak si model vede.

> 🎓 „[Matice záměn](https://wikipedia.org/wiki/Confusion_matrix)' (neboli „matice chyb“) je tabulka, která vyjadřuje správně a nesprávně určené pozitivní a negativní výsledky modelu, a umožňuje tak posoudit přesnost předpovědí.

1. Chcete-li použít matici záměn, zavolejte `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Podívejte se na matici záměn svého modelu:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

V knihovně Scikit-learn představují řádky matice (osu 0) skutečné štítky a sloupce (osu 1) předpovězené štítky.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Co se tu děje? Představme si, že náš model má za úkol zařadit dýně do jedné ze dvou binárních kategorií: „bílá“ a „není bílá“.

- Pokud model předpoví, že dýně není bílá, a ve skutečnosti patří do kategorie „není bílá“, říkáme tomu pravdivě negativní výsledek, který je znázorněn číslem vlevo nahoře.
- Pokud model předpoví, že dýně je bílá, ale ve skutečnosti patří do kategorie „není bílá“, říkáme tomu falešně negativní výsledek, který je znázorněn číslem vlevo dole. 
- Pokud model předpoví, že dýně není bílá, ale ve skutečnosti patří do kategorie „bílá“, říkáme tomu falešně pozitivní výsledek, který je znázorněn číslem vpravo nahoře. 
- Pokud model předpoví, že dýně je bílá, a ve skutečnosti patří do kategorie „bílá“, říkáme tomu pravdivě pozitivní výsledek, který je znázorněn číslem vpravo dole.

Jak jste asi uhodli, je žádoucí mít více pravdivě pozitivních a pravdivě negativních výsledků a méně falešně pozitivních a falešně negativních výsledků. To znamená, že si model vede lépe.

Jak matice záměn souvisí s přesností a úplností? Vzpomeňte si, že výše vypsaná zpráva o klasifikaci uváděla přesnost (0.85) a úplnost. (0.67).

Přesnost = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Úplnost = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ Q: Jak si model vedl podle matice záměn? A: Ne špatně; má poměrně hodně pravých negativních případů, ale také několik falešně negativních. 

Vraťme se k pojmům, které jsme viděli dříve, s pomocí mapování matice záměn pro TP/TN a FP/FN:

🎓 Přesnost: TP/(TP + FP) Podíl relevantních instancí mezi nalezenými instancemi (např. které štítky byly správně označeny)

🎓 Úplnost: TP/(TP + FN) Podíl relevantních instancí, které byly nalezeny, ať už byly správně označeny, nebo ne

🎓 Skóre F1: (2 * přesnost * úplnost)/(přesnost + úplnost) Vážený průměr přesnosti a úplnosti, kde nejlepší hodnota je 1 a nejhorší 0

🎓 Podpora: Počet výskytů každého nalezeného štítku

🎓 Přesnost: (TP + TN)/(TP + TN + FP + FN) Procento štítků, které byly pro vzorek předpovězeny správně.

🎓 Makro průměr: Výpočet neváženého průměru metrik pro každý štítek bez zohlednění nevyváženosti štítků.

🎓 Vážený průměr: Výpočet průměru metrik pro každý štítek se zohledněním nevyváženosti štítků pomocí jejich vážení podle podpory (počet skutečných instancí pro každý štítek).

✅ Dokážete určit, kterou metriku byste měli sledovat, pokud chcete, aby váš model snížil počet falešně negativních případů?

## Vizualizace ROC křivky tohoto modelu

[![Strojové učení pro začátečníky – analýza výkonu logistické regrese pomocí ROC křivek](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Kliknutím na obrázek výše si přehrajete krátké video s přehledem ROC křivek

Vytvořme ještě jednu vizualizaci a podívejme se na takzvanou křivku „ROC“:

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

Pomocí Matplotlib vykreslete modelovu křivku [Charakteristika provozních vlastností](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) neboli ROC. ROC křivky se často používají k zobrazení výstupu klasifikátoru z hlediska jeho pravých a falešných pozitivních případů. „ROC křivky obvykle zobrazují míru pravých pozitivních případů na ose Y a míru falešných pozitivních případů na ose X.“ Důležitá je tedy strmost křivky a prostor mezi ní a středovou čarou: chcete křivku, která rychle stoupá vzhůru a překoná tuto čáru. V našem případě se nejprve objevují falešně pozitivní případy a poté křivka správně stoupá vzhůru a překonává čáru:

![ROC](../../../../translated_images/cs/ROC_2.777f20cdfc4988ca.webp)

Nakonec pomocí [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) knihovny Scikit-learn vypočítejte skutečnou „plochu pod křivkou“ (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Výsledek je `0.9749908725812341`. Vzhledem k tomu, že AUC nabývá hodnot od 0 do 1, chcete dosáhnout vysokého skóre, protože model, který ve svých předpovědích dosahuje 100% správnosti, bude mít AUC 1; v tomto případě je model _poměrně dobrý_. 

V budoucích lekcích o klasifikaci se naučíte, jak postupným vylepšováním zlepšit skóre svého modelu. Zatím vám ale gratulujeme! Dokončili jste tyto lekce o regresi!

---
## 🚀Výzva

O logistické regresi toho lze probrat ještě mnohem víc! Nejlépe se ale naučíte experimentováním. Najděte datovou sadu vhodnou pro tento typ analýzy a vytvořte pomocí ní model. Co zjistíte? Tip: zkuste [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) a najděte tam zajímavé datové sady.

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Opakování a samostudium

Přečtěte si prvních několik stránek [tohoto článku ze Stanfordu](https://web.stanford.edu/~jurafsky/slp3/5.pdf) o některých praktických využitích logistické regrese. Zamyslete se nad úlohami, pro které je vhodnější jeden či druhý typ regresních úloh, jimiž jsme se dosud zabývali. Co by fungovalo nejlépe?

## Zadání 

[Opakování této regrese](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->