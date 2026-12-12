# Logistická regrese pro predikci kategorií

![Infografika o logistické a lineární regresi](../../../../translated_images/cs/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Tato lekce je dostupná v R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Úvod

V této závěrečné lekci o regresi se podíváme na jednu ze základních _klasických_ technik strojového učení: logistickou regresi. Tuto techniku použijete k odhalování vzorců a predikci binárních kategorií. Je tato sladkost čokoládová, nebo ne? Je tato nemoc nakažlivá, nebo ne? Vybere si zákazník tento produkt, nebo ne? 

V této lekci se naučíte:

- Nová knihovna pro vizualizaci dat
- Techniky logistické regrese

✅ Prohlubte své znalosti práce s tímto typem regrese v tomto [výukovém modulu](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Předpoklady

Po práci s daty o dýních už o nich víme dost na to, abychom zjistili, že můžeme pracovat s jednou binární kategorií: `Color`.

Vytvořme model logistické regrese, který předpoví, _jakou barvu bude mít daná dýně_ (oranžovou 🎃 nebo bílou 👻).

> Proč mluvíme o binární klasifikaci v lekci zařazené mezi regresi? Jen kvůli jazykovému zjednodušení, protože logistická regrese je [ve skutečnosti klasifikační metoda](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), i když je založená na lineárním přístupu. O dalších způsobech klasifikace dat se dozvíte v následující skupině lekcí.

## Vymezení otázky

Pro naše účely to vyjádříme binárně: „Bílá“ nebo „Není bílá“. V našem souboru dat je také kategorie „pruhovaná“, ale vyskytuje se jen v několika případech, takže ji nepoužijeme. Po odstranění prázdných hodnot stejně zmizí.

> 🎃 Zajímavost: bílým dýním někdy říkáme „duchovské“ dýně. Nedají se příliš snadno vyřezávat, takže nejsou tak oblíbené jako oranžové, ale vypadají skvěle! Mohli bychom tedy naši otázku přeformulovat také jako „Duch“ nebo „Není duch“. 👻

## O logistické regresi

Logistická regrese se v několika důležitých ohledech liší od lineární regrese, kterou jste poznali dříve.

[![ML pro začátečníky – Porozumění logistické regresi pro klasifikaci ve strojovém učení](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Kliknutím na obrázek výše si pustíte krátký přehled logistické regrese.

### Binární klasifikace

Logistická regrese nenabízí stejné možnosti jako lineární regrese. První z nich poskytuje predikci binární kategorie („bílá nebo ne bílá“) zatímco druhá dokáže předpovídat spojité hodnoty, například při znalosti původu dýně a doby sklizně předpovědět, _o kolik se zvýší její cena_.

![Model klasifikace dýní](../../../../translated_images/cs/pumpkin-classifier.562771f104ad5436.webp)
> Infografika od [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Další typy klasifikace

Existují i další typy logistické regrese, včetně multinomické a ordinální:

- **Multinomická**, zahrnuje více než jednu kategorii – „oranžová, bílá a pruhovaná“.
- **Ordinální**, zahrnuje uspořádané kategorie. Hodí se, pokud chceme výsledky logicky seřadit, například dýně podle omezeného počtu velikostí (mini,sm,med,lg,xl,xxl).

![Multinomická versus ordinální regrese](../../../../translated_images/cs/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Proměnné NEMUSEJÍ korelovat

Pamatujete, že lineární regrese fungovala lépe s více korelovanými proměnnými? U logistické regrese je to naopak – proměnné spolu nemusejí souviset. To se hodí pro tato data, která mají poměrně slabé korelace.

### Potřebujete hodně čistých dat

Logistická regrese poskytne přesnější výsledky, pokud použijete více dat. Náš malý soubor dat není pro tento úkol ideální, takže na to pamatujte.

[![ML pro začátečníky – Analýza a příprava dat pro logistickou regresi](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Kliknutím na obrázek výše si pustíte krátký přehled přípravy dat pro lineární regresi

✅ Zamyslete se nad typy dat, pro které by se logistická regrese dobře hodila

## Cvičení – vyčištění dat

Nejprve data trochu vyčistěte: odstraňte prázdné hodnoty a vyberte jen některé sloupce:

1. Přidejte následující kód:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins.dropna(inplace=True)
    ```

    Na nový datový rámec se můžete kdykoli podívat:

    ```python
    pumpkins.info
    ```

### Vizualizace – kategoriální graf

Nyní jste načetli [úvodní notebook](./notebook.ipynb) s daty o dýních a znovu je vyčistili tak, aby zůstal soubor dat obsahující několik proměnných, včetně `Color`. Vizualizujme datový rámec v notebooku pomocí jiné knihovny: [Seaborn](https://seaborn.pydata.org/index.html), která je postavená na knihovně Matplotlib, kterou jsme použili dříve. 

Seaborn nabízí několik užitečných způsobů vizualizace dat. Můžete například porovnat rozdělení dat pro každou `Variety` a `Color` v kategoriálním grafu.

1. Vytvořte takový graf pomocí funkce `catplot` , a použijte přitom naše data o dýních `pumpkins`, a pro každou kategorii dýní určete barevné mapování (oranžová nebo bílá):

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
Náš soubor dat o dýních obsahuje ve všech sloupcích řetězcové hodnoty. Práce s kategoriálními daty je pro lidi intuitivní, ale pro počítače nikoli. Algoritmy strojového učení dobře pracují s čísly. Proto je kódování velmi důležitým krokem předzpracování dat, protože nám umožňuje převést kategoriální data na číselná, aniž bychom přišli o jakékoli informace. Kvalitní kódování vede k vytvoření kvalitního modelu.

Pro kódování příznaků existují dva hlavní typy kodérů:

1. Ordinální kodér: hodí se pro ordinální proměnné, tedy kategoriální proměnné, jejichž hodnoty mají logické pořadí, jako například sloupec `Item Size` v našem souboru dat. Vytvoří mapování, v němž je každá kategorie zastoupena číslem odpovídajícím jejímu pořadí ve sloupci.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategoriální kodér: hodí se pro nominální proměnné, tedy kategoriální proměnné, jejichž hodnoty nemají logické pořadí, jako všechny příznaky kromě `Item Size` v našem souboru dat. Jde o kódování one-hot, což znamená, že každou kategorii zastupuje binární sloupec: kódovaná proměnná má hodnotu 1, pokud dýně patří do dané odrůdy, a jinak 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Poté `ColumnTransformer` slouží ke spojení více kodérů do jediného kroku a jejich použití na odpovídající sloupce.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Naproti tomu ke kódování štítku použijeme třídu scikit-learn `LabelEncoder` , což je pomocná třída, která převede štítky tak, aby obsahovaly pouze hodnoty od 0 do n_classes-1 (zde 0 a 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Jakmile zakódujeme příznaky a štítek, můžeme je sloučit do nového datového rámce `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Jaké výhody má použití ordinálního kodéru pro sloupec `Item Size` ?

### Analýza vztahů mezi proměnnými

Nyní, když jsme data předzpracovali, můžeme analyzovat vztahy mezi příznaky a štítkem a získat představu o tom, jak dobře bude model na základě příznaků předpovídat štítek.
Nejlepší způsob, jak tento typ analýzy provést, je vykreslit data. Znovu použijeme funkci Seaborn `catplot` k vizualizaci vztahů mezi `Item Size`,  `Variety` a `Color` v kategoriálním grafu. Pro lepší vykreslení dat použijeme zakódovaný sloupec `Item Size` a nezakódovaný sloupec `Variety` .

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
![Catplot vizualizovaných dat](../../../../translated_images/cs/pumpkins_catplot_2.87a354447880b388.webp)

### Použití bodového grafu swarm

Protože je barva binární kategorie (Bílá nebo ne), je potřeba použít „ [specializovaný přístup](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) k vizualizaci“. Existují i další způsoby, jak vizualizovat vztah této kategorie k ostatním proměnným. 

Proměnné můžete zobrazit vedle sebe pomocí grafů Seaborn.

1. Zkuste zobrazit rozdělení hodnot pomocí grafu „swarm“:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Roj vizualizovaných dat](../../../../translated_images/cs/swarm_2.efeacfca536c2b57.webp)

**Pozor**: výše uvedený kód může vyvolat varování, protože seaborn nedokáže v grafu swarm zobrazit takové množství datových bodů. Jedním z možných řešení je zmenšit značky pomocí parametru „size“. Mějte však na paměti, že to ovlivní čitelnost grafu.


> **🧮 Matematika názorně**
>
> Logistická regrese vychází z konceptu „maximální věrohodnosti“ a používá [sigmoidní funkce](https://wikipedia.org/wiki/Sigmoid_function). „Sigmoidní funkce“ má v grafu tvar písmene „S“. Vezme hodnotu a převede ji na hodnotu v rozmezí od 0 do 1. Její křivka se také nazývá logistická křivka. Její vzorec vypadá takto:
>
> ![logistická funkce](../../../../translated_images/cs/sigmoid.8b7ba9d095c789cf.webp)
>
> kde střed sigmoidní funkce leží v bodě x = 0, L je maximální hodnota křivky a k určuje její strmost. Pokud je výsledek funkce větší než 0,5, bude danému štítku přiřazena třída „1“ binární volby. V opačném případě bude klasifikován jako „0“.

## Vytvoření modelu

Vytvořit model pro tyto binární klasifikace je ve Scikit-learn překvapivě snadné.

[![ML pro začátečníky – Logistická regrese pro klasifikaci dat](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Kliknutím na obrázek výše si pustíte krátký přehled vytváření modelu lineární regrese

1. Vyberte proměnné, které chcete použít v klasifikačním modelu, a rozdělte trénovací a testovací množiny pomocí volání `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Nyní můžete model natrénovat voláním `fit()` s trénovacími daty a vypsat jeho výsledek:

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

    Podívejte se na výsledky svého modelu. Nejsou špatné, když uvážíte, že máte jen asi 1000 řádků dat:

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

Výsledky můžete zobrazit ve výpisu s metrikami [po vypsání](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) výše uvedených položek, ale modelu možná lépe porozumíte pomocí [matice záměn](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) , která nám pomůže pochopit, jak si model vede.

> 🎓 „[matice záměn](https://wikipedia.org/wiki/Confusion_matrix)' (neboli „matice chyb“) je tabulka, která znázorňuje skutečně a chybně klasifikované pozitivní a negativní případy, a tím hodnotí přesnost predikcí modelu.

1. Matici záměn získáte voláním `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Podívejte se na matici záměn svého modelu:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

V knihovně Scikit-learn jsou řádky matice záměn na ose (0) skutečné štítky a sloupce jsou na ose (1) predikované štítky.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Co se tu děje? Představme si, že náš model má za úkol klasifikovat dýně do dvou binárních kategorií: „bílá“ a „není bílá“.

- Pokud model předpoví, že dýně není bílá, a ta ve skutečnosti patří do kategorie „není bílá“, jde o pravdivě negativní výsledek, který znázorňuje číslo vlevo nahoře.
- Pokud model předpoví, že dýně je bílá, ale ta ve skutečnosti patří do kategorie „není bílá“, jde o falešně negativní výsledek, který znázorňuje číslo vlevo dole. 
- Pokud model předpoví, že dýně není bílá, ale ta ve skutečnosti patří do kategorie „bílá“, jde o falešně pozitivní výsledek, který znázorňuje číslo vpravo nahoře. 
- Pokud model předpoví, že dýně je bílá, a ta ve skutečnosti patří do kategorie „bílá“, jde o pravdivě pozitivní výsledek, který znázorňuje číslo vpravo dole.

Jak jste asi uhodli, je žádoucí mít více pravdivě pozitivních a pravdivě negativních výsledků a méně falešně pozitivních a falešně negativních výsledků. To znamená, že model podává lepší výkon.

Jak souvisí matice záměn s přesností a úplností? Připomeňme si, že výše vypsaná zpráva o klasifikaci uváděla přesnost (0.85) a úplnost (0.67).

Přesnost = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Úplnost = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ Otázka: Podle matice záměn, jak si model vedl? Odpověď: Ne špatně; je tu poměrně hodně pravých negativních výsledků, ale také několik falešně negativních výsledků. 

Připomeňme si pomocí mapování v matici záměn pojmy, které jsme viděli dříve: TP/TN a FP/FN:

🎓 Přesnost: TP/(TP + FP) Podíl relevantních instancí mezi nalezenými instancemi (např. které štítky byly správně označeny)

🎓 Úplnost: TP/(TP + FN) Podíl relevantních instancí, které byly nalezeny, ať už byly správně označeny, nebo ne

🎓 skóre f1: (2 * přesnost * úplnost)/(přesnost + úplnost) Vážený průměr přesnosti a úplnosti, kde nejlepší hodnota je 1 a nejhorší 0

🎓 Podpora: Počet výskytů každého nalezeného štítku

🎓 Přesnost: (TP + TN)/(TP + TN + FP + FN) Procento štítků, které byly pro daný vzorek správně předpovězeny.

🎓 Makro průměr: Výpočet neváženého průměru metrik pro každý štítek, který nezohledňuje nevyváženost štítků.

🎓 Vážený průměr: Výpočet průměru metrik pro každý štítek, který zohledňuje nevyváženost štítků tím, že jim přiřazuje váhu podle jejich podpory (počet skutečných instancí pro každý štítek).

✅ Napadá vás, kterou metriku byste měli sledovat, pokud chcete, aby váš model snížil počet falešně negativních výsledků?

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

Pomocí Matplotlib vykreslete [provozní charakteristiku přijímače](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) neboli ROC. ROC křivky se často používají k posouzení výstupu klasifikátoru z hlediska jeho pravých a falešných pozitivních výsledků. „ROC křivky obvykle zobrazují míru pravých pozitivních výsledků na ose Y a míru falešných pozitivních výsledků na ose X.“ Záleží tedy na strmosti křivky a prostoru mezi ní a přímkou uprostřed: chcete, aby křivka rychle stoupala nahoru a překonala tuto přímku. V našem případě jsou zpočátku falešně pozitivní výsledky a poté křivka správně stoupá nahoru a překonává přímku:

![ROC](../../../../translated_images/cs/ROC_2.777f20cdfc4988ca.webp)

Nakonec použijte z knihovny Scikit-learn [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) k výpočtu skutečné „plochy pod křivkou“ (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Výsledek je `0.9749908725812341`. Vzhledem k tomu, že AUC nabývá hodnot od 0 do 1, chcete dosáhnout vysokého skóre, protože model, který předpovídá se 100% přesností, bude mít AUC 1; v tomto případě je model _poměrně dobrý_. 

V dalších lekcích o klasifikaci se naučíte, jak iterativně zlepšovat skóre svého modelu. Zatím vám ale gratulujeme! Dokončili jste tyto lekce o regresi!

---
## 🚀Výzva

O logistické regresi se toho dá probrat ještě mnohem víc! Nejlépe se ale učíte experimentováním. Najděte datovou sadu vhodnou pro tento typ analýzy a vytvořte na jejím základě model. Co jste zjistili? Tip: vyzkoušejte [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) kvůli zajímavým datovým sadám.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Opakování a samostudium

Přečtěte si prvních několik stran [tohoto článku ze Stanfordu](https://web.stanford.edu/~jurafsky/slp3/5.pdf) o některých praktických využitích logistické regrese. Zamyslete se nad tím, které úlohy se lépe hodí pro jeden či druhý typ regresních úloh, které jsme dosud probírali. Co by fungovalo nejlépe?

## Zadání 

[Zopakování této regrese](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->