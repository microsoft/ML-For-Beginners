# Zbuduj model regresji za pomocą Scikit-learn: cztery rodzaje regresji

## Notatka dla początkujących

Regresji liniowej używa się, gdy chcemy przewidzieć **wartość liczbową** (na przykład cenę domu, temperaturę lub wielkość sprzedaży).
Polega ona na znalezieniu prostej, która najlepiej odzwierciedla zależność między cechami wejściowymi a wynikiem.

W tej lekcji skupimy się na zrozumieniu tej koncepcji, zanim przejdziemy do bardziej zaawansowanych technik regresji.
![Infografika porównująca regresję liniową i wielomianową](../../../../translated_images/pl/linear-polynomial.5523c7cb6576ccab.webp)
> Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Ta lekcja jest dostępna w języku R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Wprowadzenie 

Do tej pory na przykładzie danych zebranych ze zbioru danych o cenach dyń, którego będziemy używać przez całą lekcję, poznawałeś(-aś), czym jest regresja. Wizualizowałeś(-aś) je również za pomocą Matplotlib.

Teraz możesz zgłębić temat regresji w uczeniu maszynowym. Wizualizacja pomaga zrozumieć dane, ale prawdziwa moc uczenia maszynowego wynika z _trenowania modeli_. Modele są trenowane na danych historycznych, aby automatycznie uchwycić zależności w danych. Umożliwiają przewidywanie wyników dla nowych danych, których model wcześniej nie widział.

W tej lekcji dowiesz się więcej o dwóch rodzajach regresji: _podstawowej regresji liniowej_ oraz _regresji wielomianowej_, a także o matematycznych podstawach tych technik. Modele te pozwolą nam przewidywać ceny dyń na podstawie różnych danych wejściowych. 

[![Uczenie maszynowe dla początkujących — zrozumienie regresji liniowej](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie regresji liniowej.

> W całym tym programie nauczania zakładamy minimalną znajomość matematyki i staramy się, aby materiał był przystępny dla osób z innych dziedzin. Zwracaj więc uwagę na notatki, ramki 🧮, diagramy i inne narzędzia edukacyjne, które ułatwiają zrozumienie.

### Wymagania wstępne

Powinnaś/powinieneś już znać strukturę danych o dyniach, które analizujemy. Są one wstępnie załadowane i oczyszczone w pliku _notebook.ipynb_ tej lekcji. W pliku cena dyni jest przedstawiona za buszel w nowej ramce danych. Upewnij się, że potrafisz uruchamiać te notebooki w jądrach w Visual Studio Code.

### Przygotowanie

Przypominamy, że wczytujesz te dane po to, aby zadawać im pytania. 

- Kiedy najlepiej kupować dynie? 
- Jakiej ceny mogę się spodziewać za skrzynkę miniaturowych dyń?
- Czy lepiej kupować je w koszach półbuszlowych, czy w skrzynce o pojemności 1 1/9 buszla?
Przyjrzyjmy się tym danym dokładniej.

W poprzedniej lekcji utworzyłeś(-aś) ramkę danych Pandas i wypełniłeś(-aś) ją częścią oryginalnego zbioru danych, ujednolicając ceny w przeliczeniu na buszel. W ten sposób udało się jednak uzyskać jedynie około 400 punktów danych, dotyczących wyłącznie jesiennych miesięcy. 

Przyjrzyj się danym wstępnie załadowanym w dołączonym do tej lekcji notebooku. Dane są już wczytane, a początkowy wykres punktowy przedstawia dane dotyczące miesięcy. Być może dokładniejsze oczyszczenie danych pozwoli nam lepiej poznać ich charakter.

## Prosta regresji liniowej

Jak dowiedziałeś(-aś) się w lekcji 1, celem ćwiczenia z regresji liniowej jest narysowanie prostej, która pozwoli:

- **Pokazać zależności między zmiennymi**. Pokazać zależność między zmiennymi
- **Dokonywać przewidywań**. Dokładnie przewidywać, gdzie względem tej prostej znajdzie się nowy punkt danych. 
 
Typowym podejściem jest **regresja metodą najmniejszych kwadratów** do wyznaczenia tego rodzaju prostej. Termin „metoda najmniejszych kwadratów” odnosi się do procesu minimalizowania całkowitego błędu naszego modelu. Dla każdego punktu danych mierzymy pionową odległość (nazywaną resztą) między rzeczywistym punktem a prostą regresji.  

Podnosimy te odległości do kwadratu z dwóch głównych powodów:  

1. **Ważna jest wartość, nie znak:** Chcemy traktować błąd -5 tak samo jak błąd +5. Podniesienie do kwadratu sprawia, że wszystkie wartości są dodatnie.  

2. **Większa kara za wartości odstające:** Podniesienie do kwadratu nadaje większą wagę większym błędom, przez co prosta przebiega bliżej punktów położonych daleko od pozostałych.  

Następnie dodajemy do siebie wszystkie te wartości podniesione do kwadratu. Naszym celem jest znalezienie konkretnej prostej, dla której ta suma jest najmniejsza (najmniejsza możliwa wartość)— stąd nazwa „metoda najmniejszych kwadratów”.  

> **🧮 Pokaż mi matematykę** 
> 
> Tę prostą, nazywaną _prostą najlepszego dopasowania_ można opisać za pomocą [równania](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` jest „zmienną objaśniającą”. `Y` jest „zmienną zależną”. Nachylenie prostej wynosi `b` a `a` to punkt przecięcia z osią y, czyli wartość `Y` gdy `X = 0`. 
>
>![oblicz nachylenie](../../../../translated_images/pl/slope.f3c9d5910ddbfcf9.webp)
>
> Najpierw oblicz nachylenie `b`. Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)
>
> Innymi słowy, odnosząc się do pierwotnego pytania związanego z naszymi danymi o dyniach: „przewidzieć cenę dyni za buszel na podstawie miesiąca”, `X` oznaczałoby cenę, a `Y` oznaczałoby miesiąc sprzedaży. 
>
>![uzupełnij równanie](../../../../translated_images/pl/calculation.a209813050a1ddb1.webp)
>
> Oblicz wartość Y. Jeśli płacisz około $4, musi być kwiecień! Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)
>
> W obliczeniach wyznaczających prostą trzeba uwzględnić jej nachylenie, które zależy również od punktu przecięcia z osią, czyli od tego, gdzie `Y` znajduje się, gdy `X = 0`.
>
> Metodę obliczania tych wartości możesz zobaczyć w serwisie [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Odwiedź też [ten kalkulator metody najmniejszych kwadratów](https://www.mathsisfun.com/data/least-squares-calculator.html) aby zobaczyć, jak wartości liczb wpływają na przebieg prostej.

## Korelacja

Kolejnym pojęciem, które warto poznać, jest **współczynnik korelacji** między podanymi zmiennymi X i Y. Współczynnik ten można szybko ocenić wizualnie na wykresie punktowym. Punkty układające się w równą linię oznaczają wysoką korelację, natomiast punkty rozproszone na całym wykresie między X a Y — niską korelację.

Dobry model regresji liniowej powinien mieć wysoki (bliższy 1 niż 0) Współczynnik korelacji obliczony metodą regresji najmniejszych kwadratów z linią regresji.

✅ Uruchom notebook dołączony do tej lekcji i przyjrzyj się wykresowi punktowemu zależności ceny od miesiąca. Czy na podstawie własnej interpretacji wykresu wydaje się, że istnieje silna czy słaba zależność między miesiącem a ceną dyń? Czy wynik się zmienia, gdy zamiast `Month`np. *dnia roku* (czyli liczby dni od początku roku)?

W poniższym kodzie założymy, że dane zostały oczyszczone i uzyskaliśmy ramkę danych o nazwie `new_pumpkins`, podobną do poniższej:

ID | Miesiąc | Dzień roku | Odmiana | Miasto | Opakowanie | Cena minimalna | Cena maksymalna | Cena
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/kartony 9-buszlowe | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/kartony 9-buszlowe | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/kartony 9-buszlowe | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/kartony 9-buszlowe | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/kartony 9-buszlowe | 15.0 | 15.0 | 13.636364

> Kod służący do oczyszczania danych znajdziesz w pliku [`notebook.ipynb`](notebook.ipynb). Wykonaliśmy te same kroki oczyszczania co w poprzedniej lekcji i obliczyliśmy `DayOfYear` kolumnę za pomocą następującego wyrażenia: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Teraz, gdy znasz już podstawy matematyczne regresji liniowej, utwórzmy model regresji i sprawdźmy, czy uda się przewidzieć, w jakim opakowaniu dynie będą najtańsze. Osoba kupująca dynie na świąteczną dyniową farmę może potrzebować tych informacji, aby zoptymalizować zakup opakowań dyń na tę farmę.

## Poszukiwanie korelacji

[![Uczenie maszynowe dla początkujących — poszukiwanie korelacji: klucz do regresji liniowej](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie korelacji.

Z poprzedniej lekcji prawdopodobnie pamiętasz, że średnia cena w poszczególnych miesiącach wygląda tak:

<img alt="Average price by month" src="../../../../translated_images/pl/barchart.a833ea9194346d76.webp" width="50%"/>

Sugeruje to, że może istnieć pewna korelacja, więc możemy spróbować wytrenować model regresji liniowej, aby przewidzieć zależność między `Month` a `Price`, lub między `DayOfYear` a `Price`. Oto wykres punktowy przedstawiający tę drugą zależność:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pl/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Sprawdźmy, czy istnieje korelacja, używając funkcji `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Wygląda na to, że korelacja jest dość mała: -0,15 według `Month` i -0,17 według `DayOfYear`, ale może istnieć inna istotna zależność. Wygląda na to, że różnym odmianom dyń odpowiadają odrębne skupiska cen. Aby potwierdzić tę hipotezę, narysujmy każdą kategorię dyń innym kolorem. Przekazując `ax` parametr do funkcji `scatter` rysującej wykres, możemy umieścić wszystkie punkty na tym samym wykresie:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pl/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Nasza analiza sugeruje, że odmiana ma większy wpływ na cenę całkowitą niż faktyczna data sprzedaży. Możemy to zobaczyć na wykresie słupkowym:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/pl/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Na razie skupmy się tylko na jednej odmianie dyni, „pie type”, i sprawdźmy, jak data wpływa na cenę:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pl/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Jeśli teraz obliczymy korelację między `Price` a `DayOfYear` za pomocą funkcji `corr` , otrzymamy wartość zbliżoną do `-0.27` — co oznacza, że trenowanie modelu predykcyjnego ma sens.

> Przed wytrenowaniem modelu regresji liniowej należy się upewnić, że nasze dane są czyste. Regresja liniowa nie radzi sobie dobrze z brakującymi wartościami, dlatego warto usunąć wszystkie puste komórki:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Innym podejściem byłoby zastąpienie pustych wartości średnimi z odpowiednich kolumn.

## Prosta regresja liniowa

[![Uczenie maszynowe dla początkujących — regresja liniowa i wielomianowa z użyciem Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótkie omówienie regresji liniowej i wielomianowej.

Aby wytrenować model regresji liniowej, użyjemy biblioteki **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Zaczynamy od rozdzielenia wartości wejściowych (cech) i oczekiwanego wyniku (etykiety) na osobne tablice numpy:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Zwróć uwagę, że musieliśmy wykonać `reshape` na danych wejściowych, aby pakiet regresji liniowej mógł je poprawnie zinterpretować. Regresja liniowa oczekuje tablicy 2D jako danych wejściowych, w której każdy wiersz odpowiada wektorowi cech wejściowych. W naszym przypadku mamy tylko jedno wejście, więc potrzebujemy tablicy o kształcie N&times;1, gdzie N oznacza rozmiar zbioru danych.

Następnie musimy podzielić dane na zbiory treningowy i testowy, aby po trenowaniu zweryfikować nasz model:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Na koniec wytrenowanie właściwego modelu regresji liniowej wymaga tylko dwóch wierszy kodu. Definiujemy obiekt `LinearRegression` i dopasowujemy go do danych za pomocą metody `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Obiekt `LinearRegression` obiekt po `fit`zawiera wszystkie współczynniki regresji, do których można uzyskać dostęp za pomocą `.coef_` właściwości. W naszym przypadku jest tylko jeden współczynnik, który powinien wynosić około `-0.017`. Oznacza to, że ceny zdają się nieco spadać z upływem czasu, ale niezbyt mocno — o około 2 centy dziennie. Możemy również uzyskać punkt przecięcia prostej regresji z osią Y za pomocą `lin_reg.intercept_` — będzie wynosić około `21` w naszym przypadku, co wskazuje cenę na początku roku.

Aby sprawdzić dokładność naszego modelu, możemy przewidzieć ceny w zbiorze testowym, a następnie zmierzyć, jak bliskie są nasze przewidywania wartościom oczekiwanym. Można to zrobić za pomocą błędu średniokwadratowego (RMSE) , który jest pierwiastkiem ze średniej wszystkich kwadratów różnic między wartościami oczekiwanymi a przewidywanymi.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Nasz błąd wynosi około 2 punktów, czyli ~17%. To niezbyt dobry wynik. Innym wskaźnikiem jakości modelu jest **współczynnik determinacji**, , który można obliczyć w następujący sposób:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Jeśli wartość wynosi 0, oznacza to, że model nie uwzględnia danych wejściowych i działa jak *najgorszy predyktor liniowy*, , czyli po prostu zwraca średnią wartość wyniku. Wartość 1 oznacza, że możemy idealnie przewidzieć wszystkie oczekiwane wyniki. W naszym przypadku współczynnik wynosi około 0,06, czyli jest dość niski.

Możemy również nanieść dane testowe i linię regresji na jeden wykres, aby lepiej zobaczyć, jak działa regresja w naszym przypadku:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/pl/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Regresja wielomianowa

Innym rodzajem regresji liniowej jest regresja wielomianowa. Czasami między zmiennymi występuje zależność liniowa — im większa objętość dyni, tym wyższa cena — ale czasem tych zależności nie da się przedstawić jako płaszczyzny ani prostej. 

✅ Oto [kilka kolejnych przykładów](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) danych, do których można zastosować regresję wielomianową

Przyjrzyj się jeszcze raz zależności między datą a ceną. Czy ten wykres punktowy rzeczywiście powinien być analizowany za pomocą linii prostej? Czy ceny nie mogą się wahać? W takim przypadku możesz spróbować regresji wielomianowej.

✅ Wielomiany to wyrażenia matematyczne, które mogą zawierać jedną lub więcej zmiennych i współczynników

Regresja wielomianowa tworzy krzywą, która lepiej dopasowuje się do danych nieliniowych. W naszym przypadku, jeśli uwzględnimy zmienną podniesioną do kwadratu `DayOfYear` w danych wejściowych, powinniśmy móc dopasować dane za pomocą krzywej parabolicznej, która będzie miała minimum w pewnym punkcie roku.

Scikit-learn zawiera przydatne [API potoków](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) , które pozwala łączyć różne etapy przetwarzania danych. A **potok** to łańcuch **estymatorów**. W naszym przypadku utworzymy potok, który najpierw doda do modelu cechy wielomianowe, a następnie wytrenuje regresję:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Użycie `PolynomialFeatures(2)` oznacza, że uwzględnimy wszystkie wielomiany drugiego stopnia z danych wejściowych. W naszym przypadku będzie to po prostu `DayOfYear`<sup>2</sup>, ale dla dwóch zmiennych wejściowych X i Y zostaną dodane X<sup>2</sup>, XY i Y<sup>2</sup>. Jeśli chcemy, możemy również użyć wielomianów wyższego stopnia.

Potoków można używać tak samo jak pierwotnego `LinearRegression` obiektu, czyli możemy `fit` potok, a następnie użyć `predict` , aby uzyskać wyniki przewidywania:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Aby narysować gładką krzywą aproksymacji, używamy `np.linspace` do utworzenia równomiernego zakresu wartości wejściowych, zamiast rysować wykres bezpośrednio na podstawie nieuporządkowanych danych testowych (co spowodowałoby powstanie zygzakowatej linii):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Oto wykres przedstawiający dane testowe i krzywą aproksymacji:

<img alt="Polynomial regression" src="../../../../translated_images/pl/poly-results.ee587348f0f1f60b.webp" width="50%" />

Regresja wielomianowa pozwala uzyskać nieco niższy RMSE i wyższy współczynnik determinacji, ale różnica nie jest znacząca. Musimy uwzględnić inne cechy!

> Widać, że najniższe ceny dyń obserwuje się mniej więcej w okolicach Halloween. Jak można to wyjaśnić? 

🎃 Gratulacje! Udało Ci się utworzyć model, który może pomóc przewidywać cenę dyń na ciasto. Prawdopodobnie możesz powtórzyć tę samą procedurę dla wszystkich odmian dyni, ale byłoby to żmudne. Zobaczmy teraz, jak uwzględnić odmianę dyni w naszym modelu!

## Cechy kategoryczne

W idealnym świecie chcielibyśmy móc przewidywać ceny różnych odmian dyni za pomocą tego samego modelu. Jednak kolumna `Variety` różni się nieco od kolumn takich jak `Month`, ponieważ zawiera wartości nienumeryczne. Takie kolumny nazywamy **kategorycznymi**.

[![Uczenie maszynowe dla początkujących — przewidywanie na podstawie cech kategorycznych za pomocą regresji liniowej](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film przedstawiający wykorzystanie cech kategorycznych.

Tutaj widać, jak średnia cena zależy od odmiany:

<img alt="Average price by variety" src="../../../../translated_images/pl/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Aby uwzględnić odmianę, najpierw musimy przekształcić ją na postać liczbową, czyli **zakodować** . Możemy to zrobić na kilka sposobów:

* Proste **kodowanie liczbowe** utworzy tabelę różnych odmian, a następnie zastąpi nazwę odmiany indeksem w tej tabeli. Nie jest to najlepsze rozwiązanie w przypadku regresji liniowej, ponieważ regresja liniowa uwzględnia rzeczywistą wartość liczbową indeksu i dodaje ją do wyniku po przemnożeniu przez pewien współczynnik. W naszym przypadku zależność między numerem indeksu a ceną jest wyraźnie nieliniowa, nawet jeśli zadbamy o określoną kolejność indeksów.
* **Kodowanie one-hot** zastąpi kolumnę `Variety` czterema różnymi kolumnami, po jednej dla każdej odmiany. Każda kolumna będzie zawierać `1` jeśli dany wiersz dotyczy określonej odmiany, a `0` w przeciwnym razie. Oznacza to, że regresja liniowa będzie miała cztery współczynniki — po jednym dla każdej odmiany dyni, odpowiadające za „cenę początkową” (czy raczej „dodatkową cenę”) dla danej odmiany.

Poniższy kod pokazuje, jak zakodować odmiany metodą one-hot:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | BAŚNIOWA | MINIATUROWA | MIESZANE ODMIANY RODZINNE | NA CIASTO
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Aby wytrenować regresję liniową, używając zakodowanej metodą one-hot odmiany jako danych wejściowych, wystarczy zainicjować `X` i `y` prawidłowo dane:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Reszta kodu jest taka sama jak w przykładzie powyżej, w którym trenowaliśmy regresję liniową. Jeśli go uruchomisz, zobaczysz, że błąd średniokwadratowy jest mniej więcej taki sam, ale współczynnik determinacji jest znacznie wyższy (~77%). Aby uzyskać jeszcze dokładniejsze przewidywania, możemy uwzględnić więcej cech kategorycznych, a także cechy numeryczne, takie jak `Month` lub `DayOfYear`. Aby uzyskać jedną dużą tablicę cech, możemy użyć `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Tutaj uwzględniamy również `City` i `Package` typ, co daje RMSE równe 2,84 (10.5%)oraz współczynnik determinacji równy 0,94!

## Podsumowanie

Aby utworzyć najlepszy model, możemy połączyć (zakodowane metodą one-hot cechy kategoryczne i cechy numeryczne) z powyższego przykładu z regresją wielomianową. Dla wygody zamieszczamy kompletny kod:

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

Powinno to dać najlepszy współczynnik determinacji, wynoszący niemal 97%, oraz RMSE = 2,23 (~8% błędu przewidywania).

| Model | RMSE | Współczynnik determinacji |
|-------|-----|---------------|
| `DayOfYear` Liniowy | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Wielomianowy | 2.73 (17.0%) | 0.08 |
| `Variety` Liniowy | 5.24 (19.7%) | 0.77 |
| Liniowy — wszystkie cechy | 2.84 (10.5%) | 0.94 |
| Wielomianowy — wszystkie cechy | 2.23 (8.25%) | 0.97 |

🏆 Świetna robota! W jednej lekcji udało Ci się utworzyć cztery modele regresji i poprawić jakość modelu do 97%. W ostatniej części poświęconej regresji poznasz regresję logistyczną, która służy do określania kategorii. 

---
## 🚀Wyzwanie

Przetestuj w tym notatniku kilka różnych zmiennych i sprawdź, jak korelacja wpływa na dokładność modelu.

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Powtórka i samodzielna nauka

W tej lekcji poznaliśmy regresję liniową. Istnieją też inne ważne rodzaje regresji. Przeczytaj o metodach Stepwise, Ridge, Lasso i Elasticnet. Dobrym źródłem do dalszej nauki jest [kurs Stanford Statistical Learning](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Zadanie 

[Zbuduj model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->