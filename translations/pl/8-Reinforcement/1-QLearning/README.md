# Wprowadzenie do uczenia ze wzmocnieniem i Q-learningu

![Podsumowanie uczenia ze wzmocnieniem w uczeniu maszynowym w formie sketchnotki](../../../../translated_images/pl/ml-reinforcement.94024374d63348db.webp)
> Sketchnotka autorstwa [Tomomi Imury](https://www.twitter.com/girlie_mac)

Uczenie ze wzmocnieniem obejmuje trzy ważne pojęcia: agenta, pewne stany oraz zbiór działań dostępnych w każdym stanie. Wykonując działanie w określonym stanie, agent otrzymuje nagrodę. Wyobraź sobie ponownie grę komputerową Super Mario. Jesteś Mario, znajdujesz się na poziomie gry, stojąc obok krawędzi urwiska. Nad tobą jest moneta. To, że jesteś Mario na poziomie gry, w określonym miejscu... definiuje twój stan. Przesunięcie się o krok w prawo (działanie) sprawi, że spadniesz z krawędzi, co dałoby ci niski wynik liczbowy. Naciśnięcie przycisku skoku pozwoliłoby ci jednak zdobyć punkt i przeżyć. To pozytywny wynik, za który należy przyznać dodatnią wartość liczbową.

Korzystając z uczenia ze wzmocnieniem i symulatora (gry), możesz nauczyć się grać, maksymalizując nagrodę, czyli przeżywając i zdobywając jak najwięcej punktów.

[![Wprowadzenie do uczenia ze wzmocnieniem](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kliknij powyższy obraz, aby posłuchać, jak Dmitry opowiada o uczeniu ze wzmocnieniem

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Wymagania wstępne i konfiguracja

Podczas tej lekcji będziemy eksperymentować z kodem w Pythonie. Powinno być możliwe uruchomienie kodu z notatnika Jupyter z tej lekcji — na własnym komputerze lub w chmurze.

Możesz otworzyć [notatnik z lekcją](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) i przejść przez tę lekcję, aby zbudować rozwiązanie.

> **Uwaga:** Jeśli otwierasz ten kod w chmurze, musisz również pobrać [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) plik używany w kodzie notatnika. Umieść go w tym samym katalogu co notatnik.

## Wprowadzenie

Podczas tej lekcji poznamy świat **[Piotrusia i wilka](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, zainspirowany muzyczną baśnią rosyjskiego kompozytora, [Siergieja Prokofiewa](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Wykorzystamy **uczenie ze wzmocnieniem** aby Piotruś mógł eksplorować swoje otoczenie, zbierać smaczne jabłka i unikać spotkania z wilkiem.

**Uczenie ze wzmocnieniem** (RL) to technika uczenia, która pozwala nam poznać optymalne zachowanie **agenta** w pewnym **środowisku** poprzez przeprowadzanie wielu eksperymentów. Agent w tym środowisku powinien mieć określony **cel**, wyznaczany przez **funkcję nagrody**.

## Środowisko

Dla uproszczenia załóżmy, że świat Piotrusia to kwadratowa plansza o rozmiarze `width` x `height`, jak na ilustracji:

![Środowisko Piotrusia](../../../../translated_images/pl/environment.40ba3cb66256c93f.webp)

Każde pole na tej planszy może być:

* **ziemią**, po której Piotruś i inne stworzenia mogą chodzić.
* **wodą**, po której oczywiście nie można chodzić.
* drzewem **drzewo** lub **trawa**, miejsce, w którym można odpocząć.
* jabłkiem **jabłko**, które oznacza coś, co Piotruś chętnie by znalazł, aby się posilić.
* wilkiem **wilk**, który jest niebezpieczny i należy go unikać.

Istnieje osobny moduł Pythona [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), który zawiera kod do obsługi tego środowiska. Ponieważ ten kod nie jest istotny dla zrozumienia omawianych pojęć, zaimportujemy moduł i użyjemy go do utworzenia przykładowej planszy (blok kodu 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Ten kod powinien wyświetlić obraz środowiska podobny do powyższego.

## Działania i strategia

W naszym przykładzie celem Piotrusia jest znalezienie jabłka i unikanie wilka oraz innych przeszkód. W tym celu może po prostu chodzić po okolicy, aż znajdzie jabłko.

Dlatego w każdej pozycji może wybrać jedno z następujących działań: góra, dół, lewo i prawo.

Zdefiniujemy te działania jako słownik i przypiszemy im pary odpowiadających zmian współrzędnych. Na przykład ruch w prawo (`R`) odpowiadałby parze `(1,0)`. (blok kodu 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Podsumowując, strategia i cel w tym scenariuszu są następujące:

- **Strategia**, naszego agenta (Piotrusia) jest określana przez tak zwaną **politykę**. Polityka to funkcja, która zwraca działanie dla danego stanu. W naszym przypadku stan problemu reprezentuje plansza, wraz z aktualną pozycją gracza.

- **Celem**, uczenia ze wzmocnieniem jest ostateczne nauczenie się dobrej polityki, która pozwoli nam skutecznie rozwiązać problem. Na początek rozważmy jednak najprostszą politykę, zwaną **spacerem losowym**.

## Spacer losowy

Najpierw rozwiążmy nasz problem, implementując strategię spaceru losowego. W tym podejściu będziemy losowo wybierać kolejne działanie spośród dozwolonych, aż dotrzemy do jabłka (blok kodu 3).

1. Zaimplementuj spacer losowy za pomocą poniższego kodu:

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    Wywołanie `walk` powinno zwrócić długość odpowiedniej ścieżki, która może się różnić przy każdym uruchomieniu. 

1. Przeprowadź eksperyment ze spacerem kilka razy (na przykład 100 razy), a następnie wypisz uzyskane statystyki (blok kodu 4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    Zwróć uwagę, że średnia długość ścieżki wynosi około 30–40 kroków, co jest dość dużą wartością, biorąc pod uwagę, że średnia odległość do najbliższego jabłka wynosi około 5–6 kroków.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Funkcja nagrody

Aby nasza polityka była bardziej inteligentna, musimy zrozumieć, które ruchy są „lepsze” od innych. W tym celu musimy określić nasz cel.

Cel można określić za pomocą **funkcji nagrody**, która zwróci wartość punktową dla każdego stanu. Im wyższa liczba, tym lepsza nagroda. (blok kodu 5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

Ciekawą cechą funkcji nagrody jest to, że w większości przypadków *znaczącą nagrodę otrzymujemy dopiero na końcu gry*. Oznacza to, że nasz algorytm powinien w jakiś sposób zapamiętywać „dobre” kroki prowadzące do pozytywnej nagrody na końcu i zwiększać ich znaczenie. Podobnie należy zniechęcać do wszystkich ruchów prowadzących do złych wyników.

## Q-learning

Omówimy tutaj algorytm o nazwie **Q-learning**. W tym algorytmie politykę definiuje funkcja (lub struktura danych) nazywana **tablicą Q**. Zapisuje ona „jakość” każdego działania w danym stanie.

Nazywa się ją tablicą Q, ponieważ często wygodnie jest przedstawić ją w postaci tabeli lub wielowymiarowej tablicy. Ponieważ nasza plansza ma wymiary `width` x `height`, tablicę Q możemy przedstawić jako tablicę numpy o kształcie `width` x `height` x `len(actions)`: (blok kodu 6)

```python
Q = np.ones((width,height,len(actions)),dtype=np.float)*1.0/len(actions)
```

Zauważ, że wszystkie wartości tablicy Q inicjalizujemy taką samą liczbą — w naszym przypadku 0,25. Odpowiada to polityce „spaceru losowego”, ponieważ wszystkie ruchy w każdym stanie są jednakowo dobre. Tablicę Q możemy przekazać do `plot` funkcji, aby wyświetlić ją na planszy: `m.plot(Q)`.

![Środowisko Piotrusia](../../../../translated_images/pl/env_init.04e8f26d2d60089e.webp)

Na środku każdego pola znajduje się „strzałka” wskazująca preferowany kierunek ruchu. Ponieważ wszystkie kierunki są równoważne, wyświetlana jest kropka.

Teraz musimy uruchomić symulację, eksplorować środowisko i nauczyć się lepszego rozkładu wartości tablicy Q, dzięki któremu znacznie szybciej znajdziemy drogę do jabłka.

## Istota Q-learningu: równanie Bellmana

Gdy zaczniemy się poruszać, każdemu działaniu będzie odpowiadać nagroda, czyli teoretycznie następne działanie możemy wybrać na podstawie najwyższej natychmiastowej nagrody. Jednak w większości stanów ruch nie pozwoli osiągnąć celu, jakim jest dotarcie do jabłka, więc nie możemy od razu zdecydować, który kierunek jest lepszy.

> Pamiętaj, że liczy się nie natychmiastowy wynik, lecz wynik końcowy, który uzyskamy na koniec symulacji.

Aby uwzględnić tę opóźnioną nagrodę, musimy zastosować zasady **[programowania dynamicznego](https://en.wikipedia.org/wiki/Dynamic_programming)**, które pozwalają nam rozważać problem rekurencyjnie.

Załóżmy, że znajdujemy się teraz w stanie *s*, i chcemy przejść do następnego stanu *s'*. W ten sposób otrzymamy natychmiastową nagrodę *r(s,a)*, określoną przez funkcję nagrody, oraz pewną nagrodę przyszłą. Jeśli założymy, że nasza tablica Q poprawnie odzwierciedla „atrakcyjność” każdego działania, to w stanie *s'* wybierzemy działanie *a* odpowiadające maksymalnej wartości *Q(s',a')*. Zatem najlepsza możliwa przyszła nagroda, jaką możemy uzyskać w stanie *s* będzie określona jako `max`<sub>a'</sub>*Q(s',a')* (maksimum jest tu obliczane dla wszystkich możliwych działań *a'* w stanie *s'*).

Daje to **wzór Bellmana** do obliczania wartości tablicy Q w stanie *s*, dla działania *a*:

<img src="../../../../translated_images/pl/bellman-equation.7c0c4c722e5a6b7c.webp"/>

Tutaj γ to tak zwany **współczynnik dyskontowy** który określa, w jakim stopniu należy preferować nagrodę bieżącą względem przyszłej i odwrotnie.

## Algorytm uczenia

Korzystając z powyższego równania, możemy teraz zapisać pseudokod naszego algorytmu uczenia:

* Zainicjalizuj tablicę Q jednakowymi liczbami dla wszystkich stanów i działań
* Ustaw współczynnik uczenia α ← 1
* Wielokrotnie powtarzaj symulację
   1. Rozpocznij w losowej pozycji
   1. Powtarzaj
        1. Wybierz działanie *a* w stanie *s*
        2. Wykonaj działanie, przechodząc do nowego stanu *s'*
        3. Jeśli napotkamy warunek końca gry lub łączna nagroda będzie zbyt mała — zakończ symulację  
        4. Oblicz nagrodę *r* w nowym stanie
        5. Zaktualizuj funkcję Q zgodnie z równaniem Bellmana: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Zaktualizuj łączną nagrodę i zmniejsz α.

## Eksploatacja a eksploracja

W powyższym algorytmie nie określiliśmy dokładnie, jak wybrać działanie w kroku 2.1. Jeśli wybierzemy działanie losowo, będziemy losowo **eksplorować** środowisko i prawdopodobnie często zginiemy, a także będziemy eksplorować obszary, do których normalnie byśmy się nie udali. Alternatywnym podejściem byłoby **wykorzystanie** znanych już wartości tablicy Q, aby wybrać najlepsze działanie (o wyższej wartości w tablicy Q) w stanie *s*. Może to jednak uniemożliwić nam eksplorację innych stanów, przez co prawdopodobnie nie znajdziemy optymalnego rozwiązania.

Najlepiej zatem zachować równowagę między eksploracją a eksploatacją. Można to osiągnąć, wybierając działanie w stanie *s* z prawdopodobieństwem proporcjonalnym do wartości w tablicy Q. Na początku, gdy wszystkie wartości w tablicy Q są takie same, odpowiada to wyborowi losowemu. W miarę poznawania środowiska agent będzie jednak częściej podążał optymalną trasą, a jednocześnie od czasu do czasu będzie mógł wybrać niezbadany szlak.

## Implementacja w Pythonie

Możemy już zaimplementować algorytm uczenia. Zanim to zrobimy, potrzebujemy jeszcze funkcji, która zamieni dowolne liczby w tablicy Q na wektor prawdopodobieństw odpowiadających im działań.

1. Utwórz funkcję `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Dodajemy kilka `eps` do oryginalnego wektora, aby uniknąć dzielenia przez 0 w początkowym przypadku, gdy wszystkie składowe wektora są identyczne.

Uruchom algorytm uczenia w 5000 eksperymentów, zwanych również **epokami**: (blok kodu 8)
```python
    for epoch in range(5000):
    
        # Pick initial point
        m.random_start()
        
        # Start travelling
        n=0
        cum_reward = 0
        while True:
            x,y = m.human
            v = probs(Q[x,y])
            a = random.choices(list(actions),weights=v)[0]
            dpos = actions[a]
            m.move(dpos,check_correctness=False) # we allow player to move outside the board, which terminates episode
            r = reward(m)
            cum_reward += r
            if r==end_reward or cum_reward < -1000:
                lpath.append(n)
                break
            alpha = np.exp(-n / 10e5)
            gamma = 0.5
            ai = action_idx[a]
            Q[x,y,ai] = (1 - alpha) * Q[x,y,ai] + alpha * (r + gamma * Q[x+dpos[0], y+dpos[1]].max())
            n+=1
```

Po wykonaniu tego algorytmu tablica Q powinna zostać zaktualizowana wartościami określającymi atrakcyjność różnych działań na każdym kroku. Możemy spróbować zwizualizować tablicę Q, rysując na każdym polu wektor wskazujący pożądany kierunek ruchu. Dla uproszczenia zamiast grotu strzałki narysujemy małe kółko.

<img src="../../../../translated_images/pl/learned.ed28bcd8484b5287.webp"/>

## Sprawdzanie polityki

Ponieważ tablica Q zawiera „atrakcyjność” każdego działania w każdym stanie, łatwo ją wykorzystać do wyznaczenia skutecznego sposobu poruszania się po naszym świecie. W najprostszym przypadku możemy wybrać działanie odpowiadające najwyższej wartości w tablicy Q: (blok kodu 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Jeśli kilka razy uruchomisz powyższy kod, możesz zauważyć, że czasami się „zawiesza” i trzeba nacisnąć przycisk STOP w notatniku, aby go przerwać. Dzieje się tak, ponieważ może się zdarzyć, że dwa stany „wskazują” na siebie nawzajem pod względem optymalnej wartości Q. W takiej sytuacji agent bez końca przemieszcza się między tymi stanami.

## 🚀 Wyzwanie

> **Zadanie 1:** Zmodyfikuj `walk` funkcję, aby ograniczyć maksymalną długość ścieżki do określonej liczby kroków (na przykład 100), i obserwuj, jak kod powyżej od czasu do czasu zwraca tę wartość.

> **Zadanie 2:** Zmodyfikuj `walk` funkcję tak, aby nie wracała do miejsc, w których już wcześniej była. Zapobiegnie to `walk` zapętlaniu się, jednak agent nadal może utknąć w miejscu, z którego nie będzie w stanie się wydostać.

## Nawigacja

Lepszą strategią nawigacji byłaby ta, której używaliśmy podczas trenowania, łącząca eksploatację i eksplorację. W ramach tej strategii każde działanie wybieramy z określonym prawdopodobieństwem, proporcjonalnym do wartości w tabeli Q. Ta strategia nadal może sprawić, że agent wróci do pozycji, którą już eksplorował, ale, jak widać w poniższym kodzie, zapewnia bardzo krótką średnią ścieżkę do celu (pamiętaj, że `print_statistics` uruchamia symulację 100 razy): (blok kodu 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Po uruchomieniu tego kodu średnia długość ścieżki powinna być znacznie mniejsza niż poprzednio i wynosić od 3 do 6.

## Analiza procesu uczenia

Jak wspomnieliśmy, proces uczenia polega na zachowaniu równowagi między eksploracją a wykorzystywaniem zdobytej wiedzy o strukturze przestrzeni problemu. Widzieliśmy, że wyniki uczenia (zdolność do pomagania agentowi w znajdowaniu krótkiej ścieżki do celu) uległy poprawie, ale warto również zaobserwować, jak zmienia się średnia długość ścieżki w trakcie procesu uczenia:

<img src="../../../../translated_images/pl/lpathlen1.0534784add58d4eb.webp"/>

Wyniki uczenia można podsumować następująco:

- **Średnia długość ścieżki rośnie**. Widzimy tutaj, że początkowo średnia długość ścieżki rośnie. Wynika to prawdopodobnie z faktu, że gdy nic nie wiemy o środowisku, łatwo trafiamy do niekorzystnych stanów: wody lub wilka. W miarę zdobywania wiedzy możemy dłużej eksplorować środowisko, ale wciąż nie wiemy zbyt dobrze, gdzie znajdują się jabłka.

- **Długość ścieżki maleje w miarę zdobywania wiedzy**. Gdy zdobędziemy wystarczającą wiedzę, agentowi łatwiej osiągnąć cel, a długość ścieżki zaczyna się zmniejszać. Nadal jednak eksplorujemy, więc często zbaczamy z najlepszej ścieżki i sprawdzamy nowe możliwości, przez co ścieżka jest dłuższa od optymalnej.

- **Długość nagle rośnie**. Na tym wykresie obserwujemy również, że w pewnym momencie długość nagle wzrosła. Wskazuje to na stochastyczny charakter procesu i na to, że możemy czasem „zepsuć” współczynniki tabeli Q, nadpisując je nowymi wartościami. Można temu w idealnym przypadku zapobiec, zmniejszając tempo uczenia (na przykład pod koniec treningu zmieniamy wartości tabeli Q jedynie o niewielką wartość).

Ogólnie należy pamiętać, że skuteczność i jakość procesu uczenia w dużej mierze zależą od takich parametrów jak tempo uczenia, spadek tempa uczenia i współczynnik dyskontowania. Parametry te często nazywa się **hiperparametrami**, aby odróżnić je od **parametrów**, które optymalizujemy podczas treningu (na przykład współczynników tabeli Q). Proces znajdowania najlepszych wartości hiperparametrów nazywa się **optymalizacją hiperparametrów**, i zasługuje na osobne omówienie.

## [Test po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Zadanie 
[Bardziej realistyczny świat](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->