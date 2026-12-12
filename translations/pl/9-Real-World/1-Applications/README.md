# Postscriptum: Uczenie maszynowe w praktyce


![Podsumowanie uczenia maszynowego w praktyce w formie notatki wizualnej](../../../../translated_images/pl/ml-realworld.26ee274671615577.webp)
> Notatka wizualna autorstwa [Tomomi Imura](https://www.twitter.com/girlie_mac)

W tym programie nauczania poznano wiele sposobów przygotowywania danych do trenowania i tworzenia modeli uczenia maszynowego. Zbudowano serię klasycznych modeli regresji, grupowania, klasyfikacji, przetwarzania języka naturalnego i szeregów czasowych. Gratulacje! Teraz być może zastanawiasz się, do czego to wszystko służy... jakie są rzeczywiste zastosowania tych modeli?

Choć duże zainteresowanie w branży wzbudziła sztuczna inteligencja, która zwykle wykorzystuje głębokie uczenie, klasyczne modele uczenia maszynowego nadal znajdują cenne zastosowania. Niektóre z nich być może są już dziś wykorzystywane przez Ciebie! W tej lekcji poznasz sposoby, w jakie osiem różnych branż i dziedzin wykorzystuje tego rodzaju modele, aby tworzyć aplikacje wydajniejsze, bardziej niezawodne, inteligentniejsze i wartościowsze dla użytkowników.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanse

Sektor finansowy oferuje wiele możliwości zastosowania uczenia maszynowego. Wiele problemów z tej dziedziny można modelować i rozwiązywać za pomocą ML.

### Wykrywanie oszustw związanych z kartami kredytowymi

Wcześniej w tym kursie poznaliśmy [grupowanie k-średnich](../../5-Clustering/2-K-Means/README.md) — ale jak można je wykorzystać do rozwiązywania problemów związanych z oszustwami przy użyciu kart kredytowych?

Grupowanie k-średnich przydaje się w technice wykrywania oszustw związanych z kartami kredytowymi, zwanej **wykrywaniem wartości odstających**. Wartości odstające, czyli odchylenia w obserwacjach dotyczących zbioru danych, mogą wskazać, czy karta kredytowa jest używana w zwykły sposób, czy dzieje się coś nietypowego. Jak pokazano w artykule podlinkowanym poniżej, dane dotyczące kart kredytowych można uporządkować za pomocą algorytmu grupowania k-średnich i przypisać każdą transakcję do grupy na podstawie tego, jak bardzo jest ona odstająca. Następnie można ocenić, które grupy są najbardziej ryzykowne pod kątem transakcji oszukańczych lub legalnych.
[Źródło](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf)

### Zarządzanie majątkiem

W zarządzaniu majątkiem osoba lub firma zarządza inwestycjami w imieniu swoich klientów. Jej zadaniem jest utrzymanie i pomnażanie majątku w długim okresie, dlatego wybór dobrze rokujących inwestycji ma kluczowe znaczenie.

Jednym ze sposobów oceny wyników konkretnej inwestycji jest regresja statystyczna. [Regresja liniowa](../../2-Regression/1-Tools/README.md) to cenne narzędzie pozwalające zrozumieć, jak fundusz radzi sobie w porównaniu z określonym punktem odniesienia. Można też ustalić, czy wyniki regresji są istotne statystycznie i jak bardzo wpłynęłyby na inwestycje klienta. Analizę można rozszerzyć o regresję wieloraką, uwzględniając dodatkowe czynniki ryzyka. Przykład zastosowania tej metody do konkretnego funduszu znajdziesz w poniższym artykule na temat oceny wyników funduszy za pomocą regresji.
[Źródło](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Edukacja

Sektor edukacyjny to również bardzo interesujący obszar zastosowań ML. Można tu zmierzyć się z ciekawymi problemami, takimi jak wykrywanie oszustw podczas testów lub w esejach, a także przeciwdziałanie stronniczości — zamierzonej lub nie — w procesie oceniania.

### Przewidywanie zachowań uczniów

[Coursera](https://coursera.com), dostawca otwartych kursów online, prowadzi świetny blog techniczny, na którym omawia wiele decyzji inżynieryjnych. W tym studium przypadku przedstawiono linię regresji, aby zbadać ewentualną korelację między niskim wynikiem NPS (wskaźnikiem rekomendacji netto) a utrzymaniem się na kursie lub rezygnacją z niego.
[Źródło](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Ograniczanie stronniczości

[Grammarly](https://grammarly.com), asystent pisania sprawdzający błędy ortograficzne i gramatyczne, wykorzystuje zaawansowane [systemy przetwarzania języka naturalnego](../../6-NLP/README.md) w swoich produktach. Firma opublikowała na swoim blogu technicznym interesujące studium przypadku dotyczące sposobu, w jaki poradziła sobie ze stronniczością ze względu na płeć w uczeniu maszynowym — zagadnieniem omówionym w naszej [lekcji wprowadzającej o sprawiedliwości](../../1-Introduction/3-fairness/README.md).
[Źródło](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Handel detaliczny

Sektor handlu detalicznego zdecydowanie może skorzystać z ML — od tworzenia lepszej ścieżki zakupowej klienta po optymalizację zapasów.

### Personalizacja ścieżki zakupowej klienta

Dla Wayfair, firmy sprzedającej artykuły wyposażenia domu, takie jak meble, kluczowe jest pomaganie klientom w znajdowaniu produktów dopasowanych do ich gustu i potrzeb. W tym artykule inżynierowie firmy opisują, jak wykorzystują ML i NLP, aby „prezentować klientom właściwe wyniki”. Warto zauważyć, że ich Query Intent Engine zaprojektowano z wykorzystaniem ekstrakcji encji, trenowania klasyfikatorów, ekstrakcji informacji o produktach i opinii oraz oznaczania sentymentu w recenzjach klientów. To klasyczny przykład zastosowania NLP w handlu internetowym.
[Źródło](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Zarządzanie zapasami

Innowacyjne, elastyczne firmy, takie jak [StitchFix](https://stitchfix.com), usługa pudełkowa wysyłająca ubrania konsumentom, w dużym stopniu polegają na ML w zakresie rekomendacji i zarządzania zapasami. Zespoły stylistów współpracują z zespołami merchandisingowymi. Jak wyjaśniają: „Jeden z naszych naukowców zajmujących się danymi eksperymentował z algorytmem genetycznym i zastosował go do odzieży, aby przewidzieć, jaka nieistniejąca jeszcze część garderoby odniosłaby sukces. Przedstawiliśmy to zespołowi merchandisingowemu, który może teraz korzystać z tego narzędzia”.
[Źródło](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Opieka zdrowotna

Sektor opieki zdrowotnej może wykorzystywać ML do optymalizacji zadań badawczych, a także problemów logistycznych, takich jak ponowne przyjmowanie pacjentów do szpitala czy powstrzymywanie rozprzestrzeniania się chorób.

### Zarządzanie badaniami klinicznymi

Toksyczność w badaniach klinicznych stanowi poważny problem dla producentów leków. Jaki poziom toksyczności jest dopuszczalny? W tym badaniu analiza różnych metod prowadzenia badań klinicznych doprowadziła do opracowania nowego podejścia do przewidywania prawdopodobnych wyników badań. W szczególności udało się wykorzystać las losowy do stworzenia [klasyfikatora](../../4-Classification/README.md) umożliwiającego rozróżnianie grup leków.
[Źródło](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Zarządzanie ponownymi przyjęciami do szpitala

Opieka szpitalna jest kosztowna, zwłaszcza gdy pacjenci muszą być ponownie przyjmowani do szpitala. W artykule omówiono firmę, która wykorzystuje ML do przewidywania prawdopodobieństwa ponownego przyjęcia za pomocą algorytmów [grupowania](../../5-Clustering/README.md) . Grupy te pomagają analitykom „odkrywać grupy ponownych przyjęć, które mogą mieć wspólną przyczynę”.
[Źródło](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Zarządzanie chorobami

Niedawna pandemia wyraźnie pokazała, w jaki sposób uczenie maszynowe może pomóc w powstrzymywaniu rozprzestrzeniania się chorób. W tym artykule rozpoznasz zastosowanie ARIMA, krzywych logistycznych, regresji liniowej i SARIMA. „Praca ta stanowi próbę obliczenia tempa rozprzestrzeniania się wirusa, a tym samym przewidzenia liczby zgonów, wyzdrowień i potwierdzonych przypadków, aby pomóc nam lepiej się przygotować i przetrwać”.
[Źródło](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7979218/)

## 🌲 Ekologia i zielone technologie

Przyroda i ekologia obejmują wiele wrażliwych systemów, w których ważną rolę odgrywają wzajemne zależności między zwierzętami a środowiskiem. Istotne jest dokładne mierzenie tych systemów i podejmowanie odpowiednich działań, gdy coś się wydarzy, na przykład wybuchnie pożar lasu lub zmniejszy się populacja zwierząt.

### Zarządzanie lasami

W poprzednich lekcjach poznano [uczenie ze wzmocnieniem](../../8-Reinforcement/README.md) . Może być ono bardzo przydatne przy przewidywaniu wzorców występujących w przyrodzie. Można je wykorzystać między innymi do śledzenia problemów ekologicznych, takich jak pożary lasów i rozprzestrzenianie się gatunków inwazyjnych. W Kanadzie grupa badaczy wykorzystała uczenie ze wzmocnieniem do tworzenia modeli dynamiki pożarów lasów na podstawie zdjęć satelitarnych. Stosując innowacyjny „proces rozprzestrzeniania przestrzennego (SSP)”, uznali pożar lasu za „agenta znajdującego się w dowolnej komórce krajobrazu”. „Zestaw działań, jakie pożar może podjąć z danego miejsca w dowolnym momencie, obejmuje rozprzestrzenianie się na północ, południe, wschód lub zachód albo brak rozprzestrzeniania się”.

Takie podejście odwraca typową konfigurację uczenia ze wzmocnieniem, ponieważ dynamika odpowiadającego mu procesu decyzyjnego Markowa (MDP) jest znaną funkcją bezpośredniego rozprzestrzeniania się pożaru”. Więcej o klasycznych algorytmach wykorzystanych przez tę grupę przeczytasz pod poniższym odnośnikiem.
[Źródło](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Monitorowanie ruchu zwierząt

Choć głębokie uczenie zrewolucjonizowało wizualne śledzenie ruchów zwierząt, (możesz samodzielnie zbudować [detektor niedźwiedzi polarnych](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) tutaj), klasyczne ML nadal znajduje zastosowanie w tym zadaniu.

Czujniki do śledzenia ruchów zwierząt hodowlanych oraz urządzenia IoT wykorzystują tego rodzaju przetwarzanie wizualne, ale do wstępnego przetwarzania danych przydatne są też prostsze techniki ML. Na przykład w tym artykule monitorowano i analizowano postawy owiec za pomocą różnych algorytmów klasyfikacyjnych. Na stronie 335 możesz rozpoznać krzywą ROC.
[Źródło](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Zarządzanie energią
  
W naszych lekcjach dotyczących [prognozowania szeregów czasowych](../../7-TimeSeries/README.md)przywołaliśmy koncepcję inteligentnych parkomatów, które pozwalają miastu generować przychody dzięki zrozumieniu podaży i popytu. W tym artykule szczegółowo opisano, jak połączenie grupowania, regresji i prognozowania szeregów czasowych pomogło przewidzieć przyszłe zużycie energii w Irlandii na podstawie danych z inteligentnych liczników.
[Źródło](https://www-cdn.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Ubezpieczenia

Sektor ubezpieczeniowy to kolejna branża wykorzystująca ML do tworzenia i optymalizacji użytecznych modeli finansowych i aktuarialnych. 

### Zarządzanie zmiennością

MetLife, firma ubezpieczeń na życie, otwarcie opowiada o sposobach analizowania i ograniczania zmienności w swoich modelach finansowych. W tym artykule znajdziesz wizualizacje klasyfikacji binarnej i porządkowej. Zobaczysz również wizualizacje prognozowania.
[Źródło](https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf)

## 🎨 Sztuka, kultura i literatura

W sztuce, na przykład w dziennikarstwie, można znaleźć wiele interesujących problemów. Wykrywanie fałszywych wiadomości to ogromne wyzwanie, ponieważ udowodniono, że wpływają one na opinie ludzi, a nawet mogą doprowadzić do upadku demokracji. Muzea również mogą korzystać z ML — od wyszukiwania powiązań między artefaktami po planowanie zasobów.

### Wykrywanie fałszywych wiadomości

Wykrywanie fałszywych wiadomości stało się w dzisiejszych mediach grą w kotka i myszkę. W tym artykule badacze sugerują przetestowanie systemu łączącego kilka poznanych przez nas technik ML i wdrożenie najlepszego modelu: „System ten opiera się na przetwarzaniu języka naturalnego w celu wyodrębnienia cech z danych, a następnie wykorzystuje te cechy do trenowania klasyfikatorów uczenia maszynowego, takich jak naiwny klasyfikator Bayesa, maszyna wektorów nośnych (SVM), las losowy (RF), stochastyczny spadek wzdłuż gradientu (SGD)i regresja logistyczna(LR)."
[Źródło](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Artykuł pokazuje, że łączenie różnych dziedzin ML może przynieść interesujące rezultaty, które pomogą powstrzymać rozprzestrzenianie się fałszywych wiadomości i zapobiec realnym szkodom. W tym przypadku impulsem do badań było szerzenie plotek o metodach leczenia COVID, które podsycały przemoc tłumu.

### ML w muzeach

Muzea stoją u progu rewolucji związanej ze sztuczną inteligencją: wraz z postępem technologicznym coraz łatwiejsze staje się katalogowanie i cyfryzowanie zbiorów oraz wyszukiwanie powiązań między artefaktami. Projekty takie jak [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) pomagają odkrywać tajemnice niedostępnych zbiorów, takich jak Archiwa Watykańskie. Modele ML przynoszą jednak korzyści także w biznesowym aspekcie funkcjonowania muzeów.

Na przykład Art Institute of Chicago stworzył modele przewidujące, czym interesują się odbiorcy i kiedy odwiedzą wystawy. Celem jest tworzenie spersonalizowanych i zoptymalizowanych wrażeń dla odwiedzających podczas każdej wizyty w muzeum. „W roku budżetowym 2017 model przewidywał frekwencję i liczbę sprzedanych biletów z dokładnością do 1 procenta” — mówi Andrew Simnick, starszy wiceprezes Art Institute.
[Źródło](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentacja klientów

Najskuteczniejsze strategie marketingowe kierują różne działania do klientów na podstawie różnych podziałów na grupy. W tym artykule omówiono zastosowania algorytmów grupowania wspierające zróżnicowany marketing. Pomaga on firmom zwiększać rozpoznawalność marki, docierać do większej liczby klientów i zarabiać więcej.
[Źródło](https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/)

## 🚀 Wyzwanie

Wskaż inną branżę, która może skorzystać z technik poznanych w tym programie nauczania, i sprawdź, jak wykorzystuje ML.

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Powtórka i samodzielna nauka

Zespół ds. nauki o danych w Wayfair opublikował kilka interesujących filmów o tym, jak wykorzystuje ML w swojej firmie. Warto [je obejrzeć](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Zadanie

[Poszukiwanie przykładów ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->