# Tworzenie modelu regresji za pomocą Scikit-learn: regresja na cztery sposoby

## Informacja dla początkujących

Regresji liniowej używamy, gdy chcemy przewidzieć **wartość liczbową** (na przykład cenę domu, temperaturę lub sprzedaż).
Polega ona na znalezieniu prostej, która najlepiej odzwierciedla zależność między cechami wejściowymi a wynikiem.

W tej lekcji skupimy się na zrozumieniu pojęcia, zanim przejdziemy do bardziej zaawansowanych technik regresji.
![Infografika przedstawiająca regresję liniową i wielomianową](../../../../translated_images/pl/linear-polynomial.5523c7cb6576ccab.webp)
> Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Ta lekcja jest dostępna w języku R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Wprowadzenie 

Dotychczas poznawałeś(-aś) pojęcie regresji na przykładowych danych zebranych ze zbioru danych dotyczącego cen dyń, którego będziemy używać przez całą tę lekcję. Przedstawiałeś(-aś) je również na wykresach za pomocą Matplotlib.

Teraz możesz zagłębić się w regresję w uczeniu maszynowym. Wizualizacja pozwala zrozumieć dane, ale prawdziwa siła uczenia maszynowego wynika z _trenowania modeli_. Modele są trenowane na danych historycznych, aby automatycznie uchwycić zależności w danych. Pozwalają przewidywać wyniki dla nowych danych, których model wcześniej nie widział.

W tej lekcji dowiesz się więcej o dwóch rodzajach regresji: _podstawowej regresji liniowej_ oraz _regresji wielomianowej_, a także poznasz podstawy matematyczne tych technik. Modele te pozwolą nam przewidywać ceny dyń na podstawie różnych danych wejściowych. 

[![Uczenie maszynowe dla początkujących — zrozumienie regresji liniowej](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie regresji liniowej.

> W tym programie nauczania zakładamy minimalną znajomość matematyki i staramy się, aby materiał był przystępny dla osób z innych dziedzin. Zwracaj więc uwagę na notatki, wyróżnione ramki 🧮, diagramy i inne materiały pomagające w nauce.

### Wymagania wstępne

Powinnaś/powinieneś już znać strukturę analizowanych danych dotyczących dyń. Są one wstępnie załadowane i oczyszczone w pliku _notebook.ipynb_ . W pliku cena dyni jest podana za buszel w nowej ramce danych. Upewnij się, że możesz uruchamiać te notatniki w jądrach w Visual Studio Code.

### Przygotowanie

Przypominamy, że ładujesz te dane po to, aby zadawać im pytania. 

- Kiedy najlepiej kupować dynie? 
- Jakiej ceny mogę się spodziewać za skrzynkę miniaturowych dyń?
- Czy kupować je w koszach o pojemności pół buszla, czy w skrzynce o pojemności 1 1/9 buszli?
Przyjrzyjmy się tym danym dokładniej.

W poprzedniej lekcji utworzyłeś(-aś) ramkę danych Pandas i wypełniłeś(-aś) ją częścią oryginalnego zbioru danych, standaryzując ceny w przeliczeniu na buszel. W ten sposób udało się jednak zebrać tylko około 400 punktów danych, i to wyłącznie dla miesięcy jesiennych. 

Przyjrzyj się danym wstępnie załadowanym do dołączonego notatnika. Dane są już wczytane, a początkowy wykres punktowy pokazuje dane dotyczące miesięcy. Być może dokładniejsze oczyszczenie danych pozwoli nam lepiej poznać ich charakter.

## Linia regresji liniowej

Jak dowiedziałeś(-aś) się w lekcji 1, celem ćwiczenia z regresji liniowej jest narysowanie linii, która pozwoli:

- **Pokazać zależności między zmiennymi**. Pokazać zależność między zmiennymi
- **Dokonywać przewidywań**. Dokładnie przewidywać, gdzie względem tej linii znajdzie się nowy punkt danych. 
 
Typowym podejściem w przypadku **regresji najmniejszych kwadratów** jest rysowanie takiej linii. Termin „najmniejszych kwadratów” odnosi się do procesu minimalizowania całkowitego błędu w naszym modelu. Dla każdego punktu danych mierzymy odległość w pionie, (nazywaną resztą,) między rzeczywistym punktem a linią regresji.  

Podnosimy te odległości do kwadratu z dwóch głównych powodów:  

1. **Wartość bezwzględna zamiast kierunku:** Chcemy traktować błąd -5 tak samo jak błąd +5. Podniesienie do kwadratu sprawia, że wszystkie wartości są dodatnie.  

2. **Silniejsze karanie wartości odstających:** Podniesienie do kwadratu nadaje większą wagę większym błędom, przez co linia przebiega bliżej odległych punktów.  

Następnie sumujemy wszystkie te wartości podniesione do kwadratu. Naszym celem jest znalezienie konkretnej linii, dla której ta suma jest najmniejsza (— osiąga najmniejszą możliwą wartość), stąd nazwa „najmniejszych kwadratów”.  

> **🧮 Pokaż mi matematykę** 
> 
> Tę linię, nazywaną _linią najlepszego dopasowania,_ można opisać za pomocą [równania:](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` jest „zmienną objaśniającą”. `Y` jest „zmienną zależną”. Nachylenie linii to `b` a `a` to punkt przecięcia z osią y, czyli wartość `Y` gdy `X = 0`. 
>
>![oblicz nachylenie](../../../../translated_images/pl/slope.f3c9d5910ddbfcf9.webp)
>
> Najpierw oblicz nachylenie `b`. Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)
>
> Innymi słowy, odnosząc się do pierwotnego pytania dotyczącego danych o dyniach: „przewidzieć cenę dyni za buszel na podstawie miesiąca”, `X` oznaczałoby cenę, a `Y` oznaczałoby miesiąc sprzedaży. 
>
>![uzupełnij równanie](../../../../translated_images/pl/calculation.a209813050a1ddb1.webp)
>
> Oblicz wartość Y. Jeśli płacisz około $4, musi być kwiecień! Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)
>
> Obliczenia wyznaczające linię muszą uwzględniać jej nachylenie, które zależy również od punktu przecięcia z osią, czyli miejsca, w którym `Y` znajduje się, gdy `X = 0`.
>
> Metodę obliczania tych wartości możesz zobaczyć na stronie [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Odwiedź też [ten kalkulator metody najmniejszych kwadratów](https://www.mathsisfun.com/data/least-squares-calculator.html) , aby zobaczyć, jak wartości liczbowe wpływają na linię.

## Korelacja

Kolejnym pojęciem, które warto poznać, jest **współczynnik korelacji** między danymi zmiennymi X i Y. Za pomocą wykresu punktowego możesz szybko zobrazować ten współczynnik. Wykres, na którym punkty danych układają się w schludną linię, wskazuje na wysoką korelację, natomiast wykres z punktami rozproszonymi we wszystkich kierunkach między X i Y — na niską korelację.

Dobry model regresji liniowej powinien mieć wysoki (bliższy 1 niż 0) współczynnik korelacji obliczony metodą regresji najmniejszych kwadratów z linią regresji.

✅ Uruchom notatnik dołączony do tej lekcji i przyjrzyj się wykresowi punktowemu zależności ceny od miesiąca. Czy na podstawie wzrokowej oceny wykresu punktowego dane dotyczące miesiąca i ceny sprzedaży dyń wydają się silnie czy słabo skorelowane? Czy to się zmienia, jeśli zamiast `Month`użyjesz dokładniejszej miary, np. *dnia roku* (czyli liczby dni od początku roku?)?

W poniższym kodzie założymy, że oczyściliśmy dane i uzyskaliśmy ramkę danych o nazwie `new_pumpkins`, podobną do następującej:

ID | Miesiąc | Dzień roku | Odmiana | Miasto | Opakowanie | Niska cena | Wysoka cena | Cena
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> Kod oczyszczający dane znajduje się w pliku [`notebook.ipynb`](notebook.ipynb). Wykonaliśmy te same kroki oczyszczania co w poprzedniej lekcji i obliczyliśmy kolumnę `DayOfYear` za pomocą następującego wyrażenia: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Teraz, gdy znasz już podstawy matematyczne regresji liniowej, utwórzmy model regresji i sprawdźmy, czy uda nam się przewidzieć, w którym opakowaniu ceny dyń będą najkorzystniejsze. Osoba kupująca dynie na świąteczne dyniowe pole mogłaby wykorzystać tę informację do optymalizacji zakupów dyń w różnych opakowaniach.

## Poszukiwanie korelacji

[![Uczenie maszynowe dla początkujących — poszukiwanie korelacji: klucz do regresji liniowej](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie korelacji.

Z poprzedniej lekcji prawdopodobnie pamiętasz, że średnia cena w różnych miesiącach wygląda następująco:

<img alt="Average price by month" src="../../../../translated_images/pl/barchart.a833ea9194346d76.webp" width="50%"/>

Sugeruje to, że może istnieć pewna korelacja. Możemy spróbować wytrenować model regresji liniowej, aby przewidywał zależność między `Month` a `Price`, lub między `DayOfYear` a `Price`. Oto wykres punktowy przedstawiający tę drugą zależność:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pl/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Sprawdźmy za pomocą funkcji `corr` , czy istnieje korelacja:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Wygląda na to, że korelacja jest dość słaba i wynosi -0,15 według `Month` oraz -0,17 według `DayOfYear`, ale może istnieć inna istotna zależność. Wygląda na to, że różne odmiany dyń tworzą odrębne skupiska cen. Aby potwierdzić tę hipotezę, narysujmy każdą kategorię dyń innym kolorem. Przekazując parametr `ax` do `scatter` , możemy nanieść wszystkie punkty na ten sam wykres:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pl/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Nasza analiza sugeruje, że odmiana ma większy wpływ na cenę całkowitą niż sama data sprzedaży. Widać to na wykresie słupkowym:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/pl/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Na razie skupmy się tylko na jednej odmianie dyni, „pie type”, i sprawdźmy, jaki wpływ na cenę ma data:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pl/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Jeśli teraz obliczymy korelację między `Price` a `DayOfYear` za pomocą funkcji `corr` , otrzymamy wartość zbliżoną do `-0.27` — co oznacza, że trenowanie modelu predykcyjnego ma sens.

> Przed wytrenowaniem modelu regresji liniowej należy upewnić się, że nasze dane są czyste. Regresja liniowa nie radzi sobie dobrze z brakującymi wartościami, dlatego warto usunąć wszystkie puste komórki:

```python
pie_pumpkins.dropna(inplace=True)
pie_pumpkins.info()
```

Innym podejściem byłoby zastąpienie pustych wartości średnimi wartościami z odpowiedniej kolumny.

## Prosta regresja liniowa

[![Uczenie maszynowe dla początkujących — regresja liniowa i wielomianowa za pomocą Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie regresji liniowej i wielomianowej.

Aby wytrenować nasz model regresji liniowej, użyjemy biblioteki **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Zaczynamy od rozdzielenia wartości wejściowych ((cech)) i oczekiwanego wyniku ((etykiety)) na osobne tablice numpy:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Zwróć uwagę, że musieliśmy wykonać `reshape` na danych wejściowych, aby pakiet regresji liniowej mógł je prawidłowo zinterpretować. Regresja liniowa oczekuje jako danych wejściowych tablicy 2D, w której każdy wiersz odpowiada wektorowi cech wejściowych. W naszym przypadku mamy tylko jedno wejście, więc potrzebujemy tablicy o kształcie N&times;× 1, gdzie N oznacza rozmiar zbioru danych.

Następnie musimy podzielić dane na zbiory treningowy i testowy, aby po trenowaniu móc zweryfikować nasz model:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Na koniec wytrenowanie właściwego modelu regresji liniowej wymaga tylko dwóch wierszy kodu. Definiujemy obiekt `LinearRegression` i dopasowujemy go do naszych danych za pomocą metody `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Obiekt `LinearRegression` po `fit`owaniu zawiera wszystkie współczynniki regresji, do których można uzyskać dostęp za pomocą `.coef_` właściwości. W naszym przypadku jest tylko jeden współczynnik, który powinien wynosić około `-0.017`. Oznacza to, że ceny wydają się nieco spadać z czasem, ale niezbyt mocno — o około 2 centy dziennie. Możemy też uzyskać dostęp do punktu przecięcia regresji z osią Y za pomocą `lin_reg.intercept_` — w naszym przypadku będzie to około `21` , co wskazuje cenę na początku roku.

Aby sprawdzić, jak dokładny jest nasz model, możemy przewidzieć ceny w zbiorze testowym, a następnie zmierzyć, jak bliskie wartościom oczekiwanym są nasze przewidywania. Można to zrobić za pomocą metryki błędu średniokwadratowego (RMSE) , czyli pierwiastka ze średniej kwadratów różnic między wartościami oczekiwanymi i przewidywanymi.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Nasz błąd wynosi około 2 punktów, czyli ~17%. Niezbyt dobrze. Innym wskaźnikiem jakości modelu jest **współczynnik determinacji**, , który można uzyskać w następujący sposób:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Jeśli jego wartość wynosi 0, oznacza to, że model nie uwzględnia danych wejściowych i działa jak *najgorszy predyktor liniowy*, , który po prostu zwraca średnią wartość wyniku. Wartość 1 oznacza, że możemy idealnie przewidzieć wszystkie oczekiwane wyniki. W naszym przypadku współczynnik wynosi około 0,06, co jest dość niską wartością.

Możemy też wykreślić dane testowe razem z linią regresji, aby lepiej zobaczyć, jak regresja działa w naszym przypadku:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/pl/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Regresja wielomianowa

Innym rodzajem regresji liniowej jest regresja wielomianowa. Czasami między zmiennymi występuje zależność liniowa — im większa objętość dyni, tym wyższa cena — ale niekiedy zależności tych nie da się przedstawić za pomocą płaszczyzny ani linii prostej. 

✅ Oto [kilka dodatkowych przykładów](https://online.stat.psu.edu/stat501/lesson/9/9.8) danych, do których można zastosować regresję wielomianową

Przyjrzyj się jeszcze raz zależności między datą a ceną. Czy ten wykres punktowy koniecznie powinien być analizowany za pomocą linii prostej? Czy ceny nie mogą się zmieniać? W takim przypadku możesz wypróbować regresję wielomianową.

✅ Wielomiany to wyrażenia matematyczne, które mogą składać się z jednej lub większej liczby zmiennych i współczynników

Regresja wielomianowa tworzy krzywą, która lepiej dopasowuje się do danych nieliniowych. W naszym przypadku, jeśli uwzględnimy kwadratową `DayOfYear` zmienną w danych wejściowych, będziemy mogli dopasować dane za pomocą krzywej parabolicznej, która osiągnie minimum w pewnym momencie roku.

Scikit-learn zawiera przydatne API [pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) do łączenia różnych etapów przetwarzania danych. Element **pipeline** to łańcuch **estymatorów**. W naszym przypadku utworzymy pipeline, który najpierw doda do modelu cechy wielomianowe, a następnie wytrenuje regresję:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Użycie `PolynomialFeatures(2)` oznacza, że uwzględnimy wszystkie wielomiany drugiego stopnia z danych wejściowych. W naszym przypadku będzie to po prostu `DayOfYear`<sup>2</sup>, ale dla dwóch zmiennych wejściowych X i Y zostaną dodane X<sup>2</sup>, XY i Y<sup>2</sup>. W razie potrzeby możemy też użyć wielomianów wyższych stopni.

Pipeline'ów można używać tak samo jak oryginalnego obiektu `LinearRegression` , czyli możemy `fit` pipeline, a następnie użyć `predict` do uzyskania wyników przewidywania:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Aby wykreślić gładką krzywą aproksymującą, używamy `np.linspace` do utworzenia równomiernego zakresu wartości wejściowych, zamiast bezpośredniego wykreślania nieuporządkowanych danych testowych (co dałoby linię zygzakowatą):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Oto wykres przedstawiający dane testowe i krzywą aproksymującą:

<img alt="Polynomial regression" src="../../../../translated_images/pl/poly-results.ee587348f0f1f60b.webp" width="50%" />

Za pomocą regresji wielomianowej możemy uzyskać nieco niższy RMSE i wyższy współczynnik determinacji, ale poprawa nie jest znacząca. Musimy uwzględnić inne cechy!

> Widać, że najniższe ceny dyni przypadają mniej więcej na Halloween. Jak można to wyjaśnić? 

🎃 Gratulacje! Właśnie utworzono model, który może pomóc przewidywać ceny dyń na placek. Prawdopodobnie można powtórzyć tę samą procedurę dla wszystkich odmian dyń, ale byłoby to żmudne. Nauczmy się teraz uwzględniać odmianę dyni w naszym modelu!

## Cechy kategorialne

W idealnym świecie chcielibyśmy móc przewidywać ceny różnych odmian dyń za pomocą tego samego modelu. Jednak kolumna `Variety` różni się nieco od kolumn takich jak `Month`, ponieważ zawiera wartości nienumeryczne. Takie kolumny nazywamy **kategorialnymi**.

[![Uczenie maszynowe dla początkujących — przewidywanie na podstawie cech kategorialnych za pomocą regresji liniowej](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film z omówieniem wykorzystania cech kategorialnych.

Tutaj widać, jak średnia cena zależy od odmiany:

<img alt="Average price by variety" src="../../../../translated_images/pl/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Aby uwzględnić odmianę, musimy najpierw przekształcić ją na postać numeryczną, czyli ją **zakodować** . Możemy to zrobić na kilka sposobów:

* Proste **kodowanie numeryczne** utworzy tabelę różnych odmian, a następnie zastąpi nazwę odmiany indeksem w tej tabeli. Nie jest to najlepszy pomysł w przypadku regresji liniowej, ponieważ regresja liniowa uwzględnia rzeczywistą wartość liczbową indeksu i dodaje ją do wyniku, mnożąc przez pewien współczynnik. W naszym przypadku zależność między numerem indeksu a ceną jest wyraźnie nieliniowa, nawet jeśli zadbamy o uporządkowanie indeksów w określony sposób.
* **Kodowanie one-hot** zastąpi kolumnę `Variety` 4 różnymi kolumnami, po jednej dla każdej odmiany. Każda kolumna będzie zawierać `1` , jeśli dany wiersz dotyczy określonej odmiany, a `0` w przeciwnym razie. Oznacza to, że regresja liniowa będzie miała cztery współczynniki — po jednym dla każdej odmiany dyni, odpowiadające za „cenę początkową” (a raczej „cenę dodatkową”) dla danej odmiany.

Poniższy kod pokazuje, jak zakodować odmianę metodą one-hot:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Aby wytrenować regresję liniową z odmianą zakodowaną metodą one-hot jako danymi wejściowymi, wystarczy zainicjować `X` i prawidłowo przygotować `y` dane:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Pozostała część kodu jest taka sama jak ta, której używaliśmy powyżej do trenowania regresji liniowej. Jeśli go wypróbujesz, zobaczysz, że błąd średniokwadratowy jest mniej więcej taki sam, ale współczynnik determinacji jest znacznie wyższy (~77%). Aby uzyskać jeszcze dokładniejsze przewidywania, możemy uwzględnić więcej cech kategorialnych, a także cechy numeryczne, takie jak `Month` lub `DayOfYear`. Aby uzyskać jedną dużą tablicę cech, możemy użyć `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Tutaj uwzględniamy również `City` i `Package` typ, co daje RMSE równe 2,84 (10.5%)oraz współczynnik determinacji równy 0,94!

## Podsumowanie

Aby utworzyć najlepszy model, możemy połączyć (dane kategorialne zakodowane metodą one-hot i dane numeryczne) z powyższego przykładu z regresją wielomianową. Oto kompletny kod dla wygody:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Powinno to dać najlepszy współczynnik determinacji — prawie 97% — oraz RMSE = 2,23 (~8% błędu przewidywania).

| Model | RMSE | Współczynnik determinacji |
|-------|-----|---------------|
| `DayOfYear` Liniowy | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Wielomianowy | 2.73 (17.0%) | 0.08 |
| `Variety` Liniowy | 5.24 (19.7%) | 0.77 |
| Liniowy — wszystkie cechy | 2.84 (10.5%) | 0.94 |
| Wielomianowy — wszystkie cechy | 2.23 (8.25%) | 0.97 |

🏆 Świetna robota! W tej lekcji utworzono cztery modele regresji i poprawiono jakość modelu do 97%. W ostatniej części poświęconej regresji poznasz regresję logistyczną, która służy do określania kategorii. 

---
## 🚀Wyzwanie

Przetestuj w tym notatniku kilka różnych zmiennych, aby sprawdzić, jak korelacja wiąże się z dokładnością modelu.

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Powtórka i samodzielna nauka

W tej lekcji poznaliśmy regresję liniową. Istnieją też inne ważne rodzaje regresji. Przeczytaj o metodach Stepwise, Ridge, Lasso i Elasticnet. Dobrym kursem, który pozwoli dowiedzieć się więcej, jest [kurs Stanforda o uczeniu statystycznym](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Zadanie 

[Zbuduj model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->