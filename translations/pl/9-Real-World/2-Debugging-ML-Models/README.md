# Postscriptum: debugowanie modeli w uczeniu maszynowym za pomocą składników pulpitu nawigacyjnego Responsible AI
 

## [Quiz przed wykładem](https://ff-quizzes.netlify.app/en/ml/)
 
## Wprowadzenie

Uczenie maszynowe wpływa na nasze codzienne życie. Sztuczna inteligencja znajduje zastosowanie w najważniejszych systemach, które oddziałują na nas jako jednostki i na całe społeczeństwo — od opieki zdrowotnej, finansów, edukacji po zatrudnienie. Systemy i modele uczestniczą na przykład w codziennych procesach decyzyjnych, takich jak diagnozowanie chorób czy wykrywanie oszustw. Wraz z postępem AI i jej coraz szybszym wdrażaniem rosną oczekiwania społeczne, a przepisy są stopniowo zaostrzane. Nieustannie obserwujemy sytuacje, w których systemy AI nie spełniają oczekiwań, ujawniają nowe wyzwania, a rządy zaczynają regulować rozwiązania AI. Dlatego ważne jest, aby analizować te modele i zapewniać wszystkim sprawiedliwe, niezawodne, inkluzywne, przejrzyste i rozliczalne wyniki.

W ramach tego programu przyjrzymy się praktycznym narzędziom, które pomagają ocenić, czy model powoduje problemy związane z odpowiedzialną AI. Tradycyjne techniki debugowania uczenia maszynowego opierają się zwykle na obliczeniach ilościowych, takich jak zagregowana dokładność lub średni błąd. Wyobraź sobie, co może się stać, gdy w danych użytych do budowy modelu brakuje określonych grup demograficznych, na przykład ze względu na rasę, płeć, poglądy polityczne lub religię, albo gdy grupy te są w nich nieproporcjonalnie licznie reprezentowane. Co, jeśli wyniki modelu są interpretowane jako faworyzujące określoną grupę demograficzną? Może to prowadzić do nadmiernej lub niedostatecznej reprezentacji tych wrażliwych grup cech, a w rezultacie do problemów ze sprawiedliwością, inkluzywnością lub niezawodnością modelu. Kolejnym czynnikiem jest to, że modele uczenia maszynowego uważa się za czarne skrzynki, przez co trudno zrozumieć i wyjaśnić, co wpływa na ich przewidywania. To właśnie z takimi wyzwaniami mierzą się naukowcy zajmujący się danymi i twórcy AI, gdy brakuje im odpowiednich narzędzi do debugowania oraz oceny sprawiedliwości i wiarygodności modelu.

W tej lekcji dowiesz się, jak debugować modele za pomocą następujących narzędzi:

-	**Analiza błędów**: zidentyfikować obszary rozkładu danych, w których model ma wysoki wskaźnik błędów.
-	**Przegląd modelu**: przeprowadzać analizę porównawczą różnych kohort danych, aby wykrywać różnice w metrykach wydajności modelu.
-	**Analiza danych**: sprawdzić, czy dane są nadmiernie lub niedostatecznie reprezentowane, co może skłaniać model do faworyzowania jednej grupy demograficznej kosztem innej.
-	**Ważność cech**: zrozumieć, które cechy wpływają na przewidywania modelu globalnie lub lokalnie.

## Wymagania wstępne

W ramach przygotowania zapoznaj się z materiałem [Narzędzia Responsible AI dla deweloperów](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![Animacja dotycząca narzędzi Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analiza błędów

Tradycyjne metryki wydajności modelu służące do pomiaru dokładności opierają się głównie na obliczaniu liczby poprawnych i niepoprawnych przewidywań. Na przykład dokładność modelu na poziomie 89% i błąd wynoszący 0,001 można uznać za dobry wynik. Błędy często nie są równomiernie rozłożone w podstawowym zbiorze danych. Model może uzyskać dokładność 89%, a jednocześnie okazać się, że w różnych obszarach danych zawodzi w 42% przypadków. Takie wzorce błędów w określonych grupach danych mogą prowadzić do problemów ze sprawiedliwością lub niezawodnością. Niezbędne jest zrozumienie, w jakich obszarach model działa dobrze, a w jakich nie. Obszary danych, w których model popełnia wiele błędów, mogą okazać się istotnymi grupami demograficznymi.  

![Analizuj błędy modelu i debuguj go](../../../../translated_images/pl/ea-error-distribution.117452e1177c1dd8.webp)

Składnik Analiza błędów na pulpicie nawigacyjnym RAI przedstawia za pomocą wizualizacji drzewa rozkład błędów modelu w różnych kohortach. Ułatwia to identyfikację cech lub obszarów zbioru danych, w których występuje wysoki odsetek błędów. Gdy zobaczysz, skąd pochodzą najczęstsze błędy modelu, możesz zacząć badać ich przyczyny. Możesz także tworzyć kohorty danych do analizy. Pomagają one w debugowaniu i ustaleniu, dlaczego model działa dobrze w jednej kohorcie, a w innej popełnia błędy.   

![Analiza błędów](../../../../translated_images/pl/ea-error-cohort.6886209ea5d438c4.webp)

Wskaźniki wizualne na mapie drzewa pomagają szybciej lokalizować problematyczne obszary. Na przykład im ciemniejszy odcień czerwieni ma węzeł drzewa, tym wyższy jest wskaźnik błędów.  

Mapa cieplna to kolejna funkcja wizualizacji, która pozwala analizować wskaźnik błędów za pomocą jednej lub dwóch cech, aby znaleźć źródło błędów modelu w całym zbiorze danych lub w poszczególnych kohortach.

![Mapa cieplna analizy błędów](../../../../translated_images/pl/ea-heatmap.8d27185e28cee383.webp)

Korzystaj z analizy błędów, gdy chcesz:

* Dogłębnie zrozumieć rozkład błędów modelu w zbiorze danych oraz w wielu wymiarach wejściowych i cechach.
* Rozbić zagregowane metryki wydajności, aby automatycznie wykryć kohorty, w których występują błędy, i zaplanować ukierunkowane działania naprawcze.

## Przegląd modelu

Ocena wydajności modelu uczenia maszynowego wymaga całościowego zrozumienia jego działania. Można to osiągnąć, analizując więcej niż jedną metrykę, na przykład wskaźnik błędów, dokładność, czułość, precyzję lub MAE (średni błąd bezwzględny) aby wykryć różnice między metrykami wydajności. Jedna metryka może wyglądać dobrze, podczas gdy inna ujawni niedokładności. Ponadto porównanie metryk dla całego zbioru danych lub poszczególnych kohort pozwala lepiej zrozumieć, w jakich obszarach model działa dobrze, a w jakich nie. Jest to szczególnie ważne przy ocenie wydajności modelu dla cech wrażliwych i niewrażliwych (np. rasy pacjenta, płci lub wieku) aby wykryć potencjalną niesprawiedliwość modelu. Na przykład stwierdzenie, że model częściej popełnia błędy w kohorcie zawierającej cechy wrażliwe, może ujawnić potencjalną niesprawiedliwość modelu.

Składnik Przegląd modelu na pulpicie nawigacyjnym RAI pomaga nie tylko analizować metryki wydajności dla reprezentacji danych w kohorcie, ale także umożliwia porównywanie działania modelu w różnych kohortach.

![Kohorty zbioru danych — przegląd modelu na pulpicie nawigacyjnym RAI](../../../../translated_images/pl/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Funkcja analizy opartej na cechach tego składnika pozwala użytkownikom zawęzić analizę do podgrup danych w ramach określonej cechy, aby szczegółowo identyfikować anomalie. Na przykład pulpit nawigacyjny automatycznie generuje kohorty dla cechy wybranej przez użytkownika (np. *"time_in_hospital < 3"* lub *"time_in_hospital >= 7"*). Dzięki temu użytkownik może wyodrębnić określoną cechę z większej grupy danych i sprawdzić, czy ma ona istotny wpływ na błędne wyniki modelu.

![Kohorty cech — przegląd modelu na pulpicie nawigacyjnym RAI](../../../../translated_images/pl/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Składnik Przegląd modelu obsługuje dwie klasy metryk różnic:

**Różnica w wydajności modelu**: Te zestawy metryk obliczają różnicę (różnicę) wartości wybranej metryki wydajności między podgrupami danych. Oto kilka przykładów:

* Różnica w dokładności
* Różnica we wskaźniku błędów
* Różnica w precyzji
* Różnica w czułości
* Różnica w średnim błędzie bezwzględnym (MAE)

**Różnica we wskaźniku wyboru**: Ta metryka przedstawia różnicę we wskaźniku wyboru (korzystnego przewidywania) między podgrupami. Przykładem jest różnica we wskaźnikach zatwierdzania kredytów. Wskaźnik wyboru oznacza odsetek punktów danych w każdej klasie sklasyfikowanych jako 1 (w klasyfikacji binarnej) lub rozkład wartości przewidywanych (w regresji).

## Analiza danych

> „Jeśli będziesz wystarczająco długo torturować dane, przyznają się do wszystkiego” — Ronald Coase

To stwierdzenie brzmi skrajnie, ale prawdą jest, że danymi można manipulować tak, by potwierdzały dowolny wniosek. Czasami do takiej manipulacji dochodzi nieumyślnie. Wszyscy jesteśmy ludźmi i mamy uprzedzenia, a często trudno nam świadomie dostrzec, kiedy wprowadzamy je do danych. Zapewnienie sprawiedliwości w AI i uczeniu maszynowym nadal stanowi złożone wyzwanie. 

Dane są ogromnym martwym punktem tradycyjnych metryk wydajności modelu. Możesz uzyskać wysoką dokładność, ale nie zawsze odzwierciedla ona ukryte uprzedzenia obecne w zbiorze danych. Na przykład jeśli w zbiorze danych o pracownikach 27% stanowisk kierowniczych w firmie zajmują kobiety, a 73% mężczyźni, model AI do reklamowania ofert pracy wytrenowany na tych danych może kierować reklamy stanowisk wyższego szczebla głównie do mężczyzn. Ta nierównowaga w danych spowodowała, że przewidywania modelu faworyzują jedną płeć. Ujawnia to problem ze sprawiedliwością — uprzedzenia związane z płcią w modelu AI.  

Składnik Analiza danych na pulpicie nawigacyjnym RAI pomaga identyfikować obszary nadmiernej i niedostatecznej reprezentacji w zbiorze danych. Ułatwia użytkownikom diagnozowanie źródeł błędów i problemów ze sprawiedliwością wynikających z nierównowagi danych lub braku reprezentacji określonej grupy. Umożliwia wizualizację zbiorów danych według przewidywanych i rzeczywistych wyników, grup błędów oraz konkretnych cech. Odkrycie niedostatecznie reprezentowanej grupy danych może czasem również ujawnić, że model nie uczy się prawidłowo, co prowadzi do dużej liczby błędów. Uprzedzenia w danych modelu to nie tylko problem ze sprawiedliwością — wskazują także, że model nie jest inkluzywny ani niezawodny.

![Składnik Analiza danych na pulpicie nawigacyjnym RAI](../../../../translated_images/pl/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Korzystaj z analizy danych, gdy chcesz:

* Poznać statystyki zbioru danych, wybierając różne filtry i dzieląc dane na różne wymiary (zwane także kohortami).
* Zrozumieć rozkład zbioru danych w różnych kohortach i grupach cech.
* Ustalić, czy wnioski dotyczące sprawiedliwości, analizy błędów i przyczynowości (uzyskane z innych składników pulpitu nawigacyjnego) wynikają z rozkładu danych w zbiorze.
* Zdecydować, w których obszarach zebrać więcej danych, aby ograniczyć błędy wynikające z problemów z reprezentacją, szumu etykiet, szumu cech, stronniczości etykiet i podobnych czynników.

## Interpretowalność modelu

Modele uczenia maszynowego są często czarnymi skrzynkami. Ustalenie, które kluczowe cechy danych wpływają na przewidywania modelu, może być trudne. Ważne jest zapewnienie przejrzystości, dzięki której wiadomo, dlaczego model generuje określone przewidywanie. Na przykład jeśli system AI przewiduje, że pacjent chorujący na cukrzycę jest narażony na ponowną hospitalizację w ciągu mniej niż 30 dni, powinien przedstawić dane uzasadniające tę prognozę. Wskaźniki oparte na danych zapewniają przejrzystość i pomagają lekarzom oraz szpitalom podejmować świadome decyzje. Ponadto możliwość wyjaśnienia, dlaczego model wygenerował przewidywanie dotyczące konkretnego pacjenta, zapewnia rozliczalność zgodnie z przepisami dotyczącymi opieki zdrowotnej. Gdy korzystasz z modeli uczenia maszynowego w sposób wpływający na ludzkie życie, kluczowe jest zrozumienie i wyjaśnienie, co kształtuje działanie modelu. Wyjaśnialność i interpretowalność modelu pomagają odpowiadać na pytania w takich sytuacjach jak:

* Debugowanie modelu: Dlaczego mój model popełnił ten błąd? Jak mogę go ulepszyć?
* Współpraca człowieka z AI: Jak zrozumieć decyzje modelu i im zaufać?
* Zgodność z przepisami: Czy mój model spełnia wymogi prawne?

Składnik Ważność cech na pulpicie nawigacyjnym RAI pomaga debugować model i kompleksowo zrozumieć, w jaki sposób generuje przewidywania. Jest także przydatnym narzędziem dla specjalistów uczenia maszynowego i osób podejmujących decyzje, które chcą wyjaśnić i przedstawić dowody na to, jakie cechy wpływają na działanie modelu, aby zapewnić zgodność z przepisami. Użytkownicy mogą następnie zapoznać się z wyjaśnieniami globalnymi i lokalnymi, aby sprawdzić, które cechy wpływają na przewidywania modelu. Wyjaśnienia globalne przedstawiają najważniejsze cechy wpływające na ogólne przewidywania modelu. Wyjaśnienia lokalne pokazują, które cechy doprowadziły do przewidywania modelu w konkretnym przypadku. Możliwość analizowania wyjaśnień lokalnych pomaga również debugować lub audytować konkretny przypadek, aby lepiej zrozumieć, dlaczego model wygenerował poprawne lub błędne przewidywanie. 

![Składnik Ważność cech na pulpicie nawigacyjnym RAI](../../../../translated_images/pl/9-feature-importance.cd3193b4bba3fd4b.webp)

* Wyjaśnienia globalne: Na przykład, które cechy wpływają na ogólne działanie modelu przewidującego ponowną hospitalizację pacjentów z cukrzycą?
* Wyjaśnienia lokalne: Na przykład, dlaczego przewidziano, że pacjent z cukrzycą w wieku powyżej 60 lat i z wcześniejszymi hospitalizacjami zostanie ponownie przyjęty do szpitala w ciągu 30 dni lub nie?

Podczas debugowania polegającego na analizowaniu wydajności modelu w różnych kohortach Ważność cech pokazuje, jak duży wpływ dana cecha ma w poszczególnych kohortach. Pomaga wykrywać anomalie przez porównywanie siły wpływu cechy na błędne przewidywania modelu. Składnik Ważność cech może pokazać, które wartości cechy wpływają pozytywnie lub negatywnie na wynik modelu. Jeśli na przykład model wygenerował błędne przewidywanie, składnik ten umożliwia dokładne sprawdzenie, które cechy lub ich wartości wpłynęły na ten wynik. Taki poziom szczegółowości pomaga nie tylko w debugowaniu, ale także zapewnia przejrzystość i rozliczalność podczas audytów. Składnik ten może również pomóc w identyfikowaniu problemów ze sprawiedliwością. Jeśli na przykład wrażliwa cecha, taka jak pochodzenie etniczne lub płeć, ma duży wpływ na przewidywania modelu, może to wskazywać na uprzedzenia związane z rasą lub płcią.

![Ważność cech](../../../../translated_images/pl/9-features-influence.3ead3d3f68a84029.webp)

Korzystaj z interpretowalności, gdy chcesz:

* Ustalić, na ile wiarygodne są przewidywania systemu AI, dzięki zrozumieniu, które cechy mają na nie największy wpływ.
* Podejść do debugowania modelu od zrozumienia jego działania i ustalić, czy wykorzystuje właściwe cechy, czy jedynie fałszywe korelacje.
* Odkryć potencjalne źródła niesprawiedliwości, sprawdzając, czy model opiera przewidywania na cechach wrażliwych lub silnie z nimi skorelowanych.
* Zbudować zaufanie użytkowników do decyzji modelu, generując wyjaśnienia lokalne, które je ilustrują.
* Przeprowadzić audyt zgodności systemu AI z przepisami, aby zweryfikować modele i monitorować wpływ ich decyzji na ludzi.

## Podsumowanie

Wszystkie składniki pulpitu nawigacyjnego RAI to praktyczne narzędzia, które pomagają tworzyć modele uczenia maszynowego mniej szkodliwe i bardziej godne zaufania społecznego. Pomagają zapobiegać zagrożeniom dla praw człowieka, dyskryminowaniu lub wykluczaniu określonych grup z dostępu do możliwości życiowych oraz ryzyku urazów fizycznych lub psychicznych. Ułatwiają również budowanie zaufania do decyzji modelu poprzez generowanie wyjaśnień lokalnych, które je ilustrują. Potencjalne szkody można podzielić na następujące kategorie:

- **Przydział**, na przykład faworyzowanie jednej płci lub grupy etnicznej kosztem innej.
- **Jakość usług**. Jeśli trenujesz model dla jednego konkretnego scenariusza, podczas gdy rzeczywistość jest znacznie bardziej złożona, usługa będzie działać słabo.
- **Stereotypizacja**. Przypisywanie określonej grupie z góry ustalonych cech.
- **Oczernianie**. Niesprawiedliwe krytykowanie i etykietowanie czegoś lub kogoś.
- **Nadmierna lub niedostateczna reprezentacja**. Chodzi o sytuację, w której dana grupa nie jest reprezentowana w określonym zawodzie, a każda usługa lub funkcja, która nadal to promuje, przyczynia się do wyrządzania szkód.

### Pulpit nawigacyjny Azure RAI
 
[Pulpit nawigacyjny Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) opiera się na narzędziach open source opracowanych przez czołowe instytucje akademickie i organizacje, w tym Microsoft, które pomagają analitykom danych i programistom AI lepiej rozumieć zachowanie modeli oraz wykrywać i ograniczać niepożądane problemy związane z modelami AI.

- Dowiedz się, jak korzystać z różnych składników, sprawdzając [dokumentację pulpitu nawigacyjnego RAI.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Zobacz kilka [przykładowych notebooków pulpitu nawigacyjnego RAI](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) do debugowania bardziej odpowiedzialnych scenariuszy AI w usłudze Azure Machine Learning. 
  
---
## 🚀 Wyzwanie 
 
Aby zapobiec wprowadzaniu uprzedzeń statystycznych lub związanych z danymi już na samym początku, powinniśmy: 

- zadbać o różnorodność doświadczeń i perspektyw osób pracujących nad systemami 
- inwestować w zbiory danych odzwierciedlające różnorodność naszego społeczeństwa 
- opracowywać lepsze metody wykrywania i korygowania uprzedzeń, gdy się pojawią 

Zastanów się nad rzeczywistymi sytuacjami, w których niesprawiedliwość jest widoczna podczas tworzenia i używania modeli. Co jeszcze powinniśmy wziąć pod uwagę? 

## [Test po wykładzie](https://ff-quizzes.netlify.app/en/ml/)
## Powtórka i samodzielna nauka 
 
W tej lekcji poznaliśmy praktyczne narzędzia służące uwzględnianiu zasad odpowiedzialnej AI w uczeniu maszynowym.  

Obejrzyj te warsztaty, aby zgłębić omawiane tematy: 

- Pulpit nawigacyjny odpowiedzialnej AI: kompleksowe rozwiązanie do wdrażania RAI w praktyce — Besmira Nushi i Mehrnoosh Sameki

[![Pulpit nawigacyjny odpowiedzialnej AI: kompleksowe rozwiązanie do wdrażania RAI w praktyce](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: „Pulpit nawigacyjny odpowiedzialnej AI: kompleksowe rozwiązanie do wdrażania RAI w praktyce” — Besmira Nushi i Mehrnoosh Sameki
 
Zapoznaj się z poniższymi materiałami, aby dowiedzieć się więcej o odpowiedzialnej AI i tworzeniu modeli, którym można bardziej zaufać: 

- Narzędzia pulpitu nawigacyjnego RAI firmy Microsoft do debugowania modeli ML: [Materiały dotyczące narzędzi odpowiedzialnej AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Poznaj zestaw narzędzi odpowiedzialnej AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centrum zasobów RAI firmy Microsoft: [Zasoby dotyczące odpowiedzialnej AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupa badawcza FATE firmy Microsoft: [FATE: uczciwość, rozliczalność, przejrzystość i etyka w AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Zadanie

[Poznaj pulpit nawigacyjny RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->