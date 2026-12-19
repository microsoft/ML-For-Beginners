# Posłowie: Uczenie maszynowe w prawdziwym świecie


![Podsumowanie uczenia maszynowego w prawdziwym świecie w formie sketchnotki](../../../../translated_images/pl/ml-realworld.26ee274671615577.webp)
> Sketchnotka autorstwa [Tomomi Imura](https://www.twitter.com/girlie_mac)

W tym programie nauczania poznano wiele sposobów przygotowywania danych do trenowania i tworzenia modeli uczenia maszynowego. Zbudowano serię klasycznych modeli regresji, klasteryzacji, klasyfikacji, przetwarzania języka naturalnego i szeregów czasowych. Gratulacje! Być może zastanawiasz się teraz, do czego to wszystko służy… jakie są rzeczywiste zastosowania tych modeli?

Choć duże zainteresowanie w branży wzbudziła sztuczna inteligencja, która zazwyczaj wykorzystuje głębokie uczenie, klasyczne modele uczenia maszynowego wciąż mają cenne zastosowania. Być może już dziś korzystasz z niektórych z nich! W tej lekcji dowiesz się, jak osiem różnych branż i dziedzin wykorzystuje tego rodzaju modele, aby ich aplikacje były wydajniejsze, bardziej niezawodne, inteligentniejsze i cenniejsze dla użytkowników.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finanse

Sektor finansowy oferuje wiele możliwości zastosowania uczenia maszynowego. Wiele problemów z tej dziedziny można modelować i rozwiązywać za pomocą ML.

### Wykrywanie oszustw związanych z kartami kredytowymi

Wcześniej na tym kursie poznaliśmy [klasteryzację k-średnich](../../5-Clustering/2-K-Means/README.md) — ale jak można ją wykorzystać do rozwiązywania problemów związanych z oszustwami dotyczącymi kart kredytowych?

Klasteryzacja k-średnich przydaje się w technice wykrywania oszustw związanych z kartami kredytowymi, nazywanej **wykrywaniem wartości odstających**. Wartości odstające, czyli obserwacje odbiegające od pozostałych danych, mogą wskazać, czy karta kredytowa jest używana w zwykły sposób, czy też dzieje się coś nietypowego. Jak pokazano w artykule podlinkowanym poniżej, dane dotyczące kart kredytowych można pogrupować za pomocą algorytmu klasteryzacji k-średnich, przypisując każdą transakcję do klastra w zależności od tego, jak bardzo odbiega od normy. Następnie można ocenić klastry o najwyższym ryzyku pod kątem transakcji fałszywych i prawidłowych.
[Źródło](https://ijariie.com/manuscript/4783)

### Zarządzanie majątkiem

W zarządzaniu majątkiem osoba lub firma zajmuje się inwestycjami w imieniu swoich klientów. Jej zadaniem jest utrzymywanie i pomnażanie majątku w długim okresie, dlatego istotny jest wybór dobrze radzących sobie inwestycji.

Jednym ze sposobów oceny wyników danej inwestycji jest regresja statystyczna. [Regresja liniowa](../../2-Regression/1-Tools/README.md) to cenne narzędzie pozwalające zrozumieć, jak fundusz radzi sobie w porównaniu z określonym punktem odniesienia. Można także ustalić, czy wyniki regresji są istotne statystycznie i jak bardzo wpłynęłyby na inwestycje klienta. Analizę można jeszcze rozszerzyć, stosując regresję wielokrotną, która uwzględnia dodatkowe czynniki ryzyka. Przykład zastosowania tej metody do konkretnego funduszu znajdziesz w poniższym artykule o ocenie wyników funduszy za pomocą regresji.
[Źródło](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Edukacja

Sektor edukacji to również bardzo interesująca dziedzina zastosowania ML. Można tu rozwiązywać ciekawe problemy, takie jak wykrywanie ściągania na testach lub plagiatów w esejach, a także zarządzanie stronniczością — zamierzoną lub nie — podczas oceniania.

### Przewidywanie zachowań uczniów

[Coursera](https://www.coursera.org/), dostawca bezpłatnych kursów online, prowadzi świetnego bloga technicznego, na którym omawia wiele decyzji inżynieryjnych. W tym studium przypadku wykreślono linię regresji, aby zbadać korelację między niską wartością NPS (wskaźnika Net Promoter Score) a utrzymaniem uczestników kursu lub ich rezygnacją.
[Źródło](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Ograniczanie stronniczości

[Grammarly](https://grammarly.com), asystent pisania sprawdzający błędy ortograficzne i gramatyczne, wykorzystuje zaawansowane [systemy przetwarzania języka naturalnego](../../6-NLP/README.md) w swoich produktach. Firma opublikowała na blogu technicznym interesujące studium przypadku dotyczące sposobu radzenia sobie ze stronniczością ze względu na płeć w uczeniu maszynowym, o której mowa była w naszej [wprowadzającej lekcji o sprawiedliwości](../../1-Introduction/3-fairness/README.md).
[Źródło](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Handel detaliczny

Sektor handlu detalicznego może zdecydowanie skorzystać z ML — od tworzenia lepszych doświadczeń zakupowych po optymalizację poziomu zapasów.

### Personalizacja doświadczeń zakupowych

Dla Wayfair, firmy sprzedającej artykuły wyposażenia domu, takie jak meble, kluczowe jest pomaganie klientom w znajdowaniu produktów odpowiadających ich gustowi i potrzebom. W tym artykule inżynierowie firmy opisują, jak wykorzystują ML i NLP, by „prezentować klientom trafne wyniki”. Warto zauważyć, że ich silnik intencji zapytań został zaprojektowany z myślą o ekstrakcji encji, trenowaniu klasyfikatorów, ekstrakcji informacji o produktach i opinii oraz analizie sentymentu w recenzjach klientów. To klasyczny przykład zastosowania NLP w handlu internetowym.
[Źródło](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Zarządzanie zapasami

Innowacyjne, elastyczne firmy, takie jak [StitchFix](https://stitchfix.com), usługa pudełkowa wysyłająca ubrania do konsumentów, w dużym stopniu polegają na ML przy tworzeniu rekomendacji i zarządzaniu zapasami. Ich zespoły stylistów współpracują z zespołami ds. asortymentu. Jak mówią: „jeden z naszych analityków danych eksperymentował z algorytmem genetycznym i zastosował go do odzieży, aby przewidzieć, jaki nieistniejący jeszcze element garderoby odniósłby sukces. Przedstawiliśmy to zespołowi ds. asortymentu, który może teraz korzystać z tego narzędzia”.
[Źródło](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Opieka zdrowotna

Sektor opieki zdrowotnej może wykorzystywać ML do optymalizacji zadań badawczych, a także rozwiązywania problemów logistycznych, takich jak ponowne przyjmowanie pacjentów do szpitala czy powstrzymywanie rozprzestrzeniania się chorób.

### Zarządzanie badaniami klinicznymi

Toksyczność w badaniach klinicznych stanowi poważny problem dla producentów leków. Jaki poziom toksyczności jest dopuszczalny? W tym badaniu analiza różnych metod prowadzenia badań klinicznych doprowadziła do opracowania nowego podejścia do przewidywania prawdopodobnych wyników badań. W szczególności udało się zastosować las losowy do utworzenia [klasyfikatora](../../4-Classification/README.md) umożliwiającego rozróżnianie grup leków.
[Źródło](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Zarządzanie ponownymi przyjęciami do szpitala

Opieka szpitalna jest kosztowna, zwłaszcza gdy pacjenci muszą być ponownie przyjmowani. W artykule opisano firmę, która wykorzystuje ML do przewidywania prawdopodobieństwa ponownego przyjęcia za pomocą algorytmów [klasteryzacji](../../5-Clustering/README.md) . Klastry te pomagają analitykom „odkrywać grupy ponownych przyjęć, które mogą mieć wspólną przyczynę”.
[Źródło](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Zarządzanie chorobami

Podczas pandemii COVID-19 badacze porównali modele SIR, regresję liniową, funkcję logistyczną i ARIMA, aby prognozować liczbę przypadków.
[Źródło](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekologia i zielone technologie

Przyroda i ekologia obejmują wiele wrażliwych systemów, w których kluczowe znaczenie mają wzajemne oddziaływania między zwierzętami a środowiskiem. Ważne jest, aby dokładnie mierzyć te systemy i odpowiednio reagować, gdy coś się wydarzy — na przykład wybuchnie pożar lasu lub spadnie liczebność populacji zwierząt.

### Zarządzanie lasami

W poprzednich lekcjach poznaliśmy [uczenie ze wzmocnieniem](../../8-Reinforcement/README.md) . Może ono być bardzo przydatne przy próbach przewidywania wzorców występujących w przyrodzie. Można je wykorzystywać zwłaszcza do śledzenia problemów ekologicznych, takich jak pożary lasów i rozprzestrzenianie się gatunków inwazyjnych. W Kanadzie grupa badaczy wykorzystała uczenie ze wzmocnieniem do tworzenia modeli dynamiki pożarów lasów na podstawie zdjęć satelitarnych. Stosując innowacyjny „proces rozprzestrzeniania przestrzennego (SSP)”, potraktowali pożar lasu jako „agenta znajdującego się w dowolnej komórce krajobrazu”. „Zbiór działań, które pożar może podjąć z danego miejsca w dowolnym momencie, obejmuje rozprzestrzenianie się na północ, południe, wschód lub zachód albo pozostanie w miejscu”.

To podejście odwraca typowy schemat uczenia ze wzmocnieniem, ponieważ dynamika odpowiadającego mu procesu decyzyjnego Markowa (MDP) jest znaną funkcją natychmiastowego rozprzestrzeniania się pożaru”. Więcej informacji o klasycznych algorytmach zastosowanych przez tę grupę znajdziesz pod poniższym linkiem.
[Źródło](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Monitorowanie ruchu zwierząt

Choć głębokie uczenie zrewolucjonizowało wizualne śledzenie ruchów zwierząt (możesz stworzyć własny [system śledzenia niedźwiedzi polarnych](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) tutaj), klasyczne ML nadal ma zastosowanie w tym zadaniu.

Czujniki śledzące ruch zwierząt hodowlanych oraz IoT wykorzystują tego rodzaju przetwarzanie obrazu, ale do wstępnego przetwarzania danych przydatne są również prostsze techniki ML. Na przykład w tym artykule monitorowano i analizowano pozycje owiec za pomocą różnych algorytmów klasyfikacyjnych. Możesz rozpoznać krzywą ROC na stronie 335.
[Źródło](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Zarządzanie energią
  
W naszych lekcjach dotyczących [prognozowania szeregów czasowych](../../7-TimeSeries/README.md)przywołaliśmy koncepcję inteligentnych parkometrów, które generują przychody dla miasta na podstawie analizy podaży i popytu. W tym artykule szczegółowo omówiono, jak połączenie klasteryzacji, regresji i prognozowania szeregów czasowych pomogło przewidzieć przyszłe zużycie energii w Irlandii na podstawie danych z inteligentnych liczników.
[Źródło](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Ubezpieczenia

Sektor ubezpieczeń to kolejna branża wykorzystująca ML do tworzenia i optymalizacji realnych modeli finansowych i aktuarialnych. 

### Zarządzanie zmiennością

MetLife, firma oferująca ubezpieczenia na życie, otwarcie opisuje sposób analizowania i ograniczania zmienności w swoich modelach finansowych. W tym artykule można zobaczyć wizualizacje klasyfikacji binarnej i porządkowej. Znajdziesz tam również wizualizacje prognoz.
[Źródło](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (kopia archiwalna)

## 🎨 Sztuka, kultura i literatura

W sztuce, na przykład w dziennikarstwie, istnieje wiele interesujących problemów. Wykrywanie fałszywych wiadomości to poważne wyzwanie, ponieważ udowodniono, że wpływają one na opinie ludzi, a nawet mogą doprowadzić do upadku demokracji. Muzea również mogą korzystać z ML — od znajdowania powiązań między artefaktami po planowanie zasobów.

### Wykrywanie fałszywych wiadomości

Wykrywanie fałszywych wiadomości stało się dziś w mediach grą w kotka i myszkę. W tym artykule badacze sugerują, że można przetestować system łączący kilka poznanych przez nas technik ML, a następnie wdrożyć najlepszy model: „System ten wykorzystuje przetwarzanie języka naturalnego do wyodrębniania cech z danych, a następnie używa tych cech do trenowania klasyfikatorów uczenia maszynowego, takich jak naiwny klasyfikator Bayesa, maszyna wektorów nośnych (SVM), las losowy (RF), stochastyczny spadek wzdłuż gradientu (SGD)i regresja logistyczna(LR)."
[Źródło](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Artykuł pokazuje, że łączenie różnych dziedzin ML może przynieść interesujące wyniki i pomóc powstrzymać rozpowszechnianie fałszywych wiadomości oraz zapobiec wyrządzanym przez nie realnym szkodom. W tym przypadku impulsem do badań było szerzenie plotek na temat terapii COVID, które doprowadziły do aktów przemocy ze strony tłumu.

### ML w muzeach

Muzea stoją u progu rewolucji związanej ze sztuczną inteligencją: wraz z rozwojem technologii łatwiejsze staje się katalogowanie i digitalizowanie zbiorów oraz znajdowanie powiązań między artefaktami. Projekty takie jak [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) pomagają odkrywać tajemnice niedostępnych zbiorów, takich jak Archiwum Watykańskie. Modele ML przynoszą jednak korzyści także w biznesowej działalności muzeów.

Na przykład Art Institute of Chicago zbudował modele przewidujące zainteresowania odbiorców i terminy ich wizyt na wystawach. Celem jest tworzenie spersonalizowanych i optymalnych doświadczeń dla odwiedzających przy każdej wizycie w muzeum. „W roku budżetowym 2017 model przewidział frekwencję i liczbę przyjęć z dokładnością do 1 procenta” — mówi Andrew Simnick, starszy wiceprezes Art Institute.
[Źródło](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Segmentacja klientów

Najskuteczniejsze strategie marketingowe docierają do klientów na różne sposoby, w zależności od ich przynależności do określonych grup. Analiza skupień może pomóc w identyfikowaniu grup klientów, do których można kierować bardziej precyzyjny marketing. Dowiedz się więcej z tego [omówienia analizy skupień w marketingu](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Wyzwanie

Wskaż inną branżę, która może skorzystać z technik poznanych w tym programie nauczania, i dowiedz się, jak wykorzystuje ML.

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Powtórka i samodzielna nauka

Zespół analityki danych Wayfair opublikował kilka interesujących filmów o tym, jak wykorzystuje ML w swojej firmie. Warto [je obejrzeć](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Zadanie

[Poszukiwanie przykładów ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->