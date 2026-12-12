# Postscriptum: debugowanie modeli uczenia maszynowego z wykorzystaniem komponentów pulpitu nawigacyjnego Responsible AI
 

## [Quiz przed wykładem](https://ff-quizzes.netlify.app/en/ml/)
 
## Wprowadzenie

Uczenie maszynowe wpływa na nasze codzienne życie. Sztuczna inteligencja znajduje zastosowanie w niektórych z najważniejszych systemów, które oddziałują zarówno na nas jako jednostki, jak i na całe społeczeństwo — od opieki zdrowotnej, finansów i edukacji po zatrudnienie. Na przykład systemy i modele uczestniczą w codziennych procesach decyzyjnych, takich jak diagnozowanie chorób czy wykrywanie oszustw. W konsekwencji postęp w dziedzinie sztucznej inteligencji i jej coraz szybsze wdrażanie spotykają się ze zmieniającymi się oczekiwaniami społecznymi oraz zaostrzającymi się regulacjami. Nieustannie obserwujemy obszary, w których systemy sztucznej inteligencji nadal nie spełniają oczekiwań, ujawniają nowe wyzwania, a rządy zaczynają regulować rozwiązania oparte na sztucznej inteligencji. Dlatego ważne jest, aby analizować te modele i zapewniać wszystkim sprawiedliwe, wiarygodne, inkluzywne, przejrzyste i odpowiedzialne rezultaty.

W tym programie przyjrzymy się praktycznym narzędziom, których można użyć do oceny, czy model stwarza problemy związane z odpowiedzialną sztuczną inteligencją. Tradycyjne techniki debugowania modeli uczenia maszynowego opierają się zwykle na obliczeniach ilościowych, takich jak zagregowana dokładność lub średnia strata błędu. Wyobraź sobie, co może się stać, gdy w danych użytych do budowy tych modeli brakuje przedstawicieli niektórych grup demograficznych, takich jak osoby określonej rasy, płci, o określonych poglądach politycznych lub wyznaniu, albo gdy takie grupy są w nich reprezentowane nieproporcjonalnie. A co, jeśli wyniki modelu są interpretowane w sposób faworyzujący określoną grupę demograficzną? Może to prowadzić do nadreprezentacji lub niedoreprezentacji tych wrażliwych grup cech, a w konsekwencji do problemów ze sprawiedliwością, inkluzywnością lub wiarygodnością modelu. Kolejnym czynnikiem jest to, że modele uczenia maszynowego uważa się za czarne skrzynki, przez co trudno zrozumieć i wyjaśnić, co wpływa na ich predykcje. To wyzwania, z którymi mierzą się analitycy danych i twórcy rozwiązań AI, gdy nie dysponują odpowiednimi narzędziami do debugowania modelu i oceny jego sprawiedliwości lub wiarygodności.

W tej lekcji dowiesz się, jak debugować modele za pomocą następujących narzędzi:

-	**Analiza błędów**: identyfikowanie obszarów rozkładu danych, w których model ma wysokie wskaźniki błędów.
-	**Przegląd modelu**: przeprowadzanie analiz porównawczych różnych kohort danych w celu wykrywania rozbieżności w metrykach wydajności modelu.
-	**Analiza danych**: badanie, czy dane są nadmiernie lub niedostatecznie reprezentowane, co może skłaniać model do faworyzowania jednej grupy demograficznej kosztem innej.
-	**Ważność cech**: ustalenie, które cechy wpływają na predykcje modelu w skali globalnej lub lokalnej.

## Wymagania wstępne

W ramach przygotowania zapoznaj się z materiałem [Narzędzia Responsible AI dla deweloperów](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![Animacja GIF przedstawiająca narzędzia Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analiza błędów

Tradycyjne metryki wydajności modelu, używane do pomiaru dokładności, to w większości obliczenia oparte na poprawnych i niepoprawnych predykcjach. Na przykład uznanie modelu za dokładny w 89% przypadków przy stracie błędu wynoszącej 0,001 może świadczyć o dobrej wydajności. Błędy często nie są równomiernie rozłożone w zbiorze danych. Model może uzyskać dokładność 89%, a mimo to okazać się, że w różnych obszarach danych zawodzi w 42% przypadków. Takie wzorce błędów w określonych grupach danych mogą prowadzić do problemów ze sprawiedliwością lub wiarygodnością. Konieczne jest zrozumienie, w których obszarach model działa dobrze, a w których nie. Obszary danych, w których model popełnia wiele błędów, mogą okazać się związane z ważną grupą demograficzną.  

![Analizowanie i debugowanie błędów modelu](../../../../translated_images/pl/ea-error-distribution.117452e1177c1dd8.webp)

Komponent Analiza błędów na pulpicie nawigacyjnym RAI przedstawia za pomocą wizualizacji drzewa, jak błędy modelu rozkładają się między różnymi kohortami. Ułatwia to identyfikację cech lub obszarów zbioru danych, w których występuje wysoki wskaźnik błędów. Gdy widać, skąd pochodzi większość błędów modelu, można rozpocząć badanie ich przyczyn źródłowych. Można również tworzyć kohorty danych do analizy. Pomagają one w debugowaniu i ustaleniu, dlaczego model działa dobrze w jednej kohorcie, a w innej popełnia błędy.   

![Analiza błędów](../../../../translated_images/pl/ea-error-cohort.6886209ea5d438c4.webp)

Wskaźniki wizualne na mapie drzewa pomagają szybciej lokalizować problematyczne obszary. Na przykład im ciemniejszy odcień czerwieni ma węzeł drzewa, tym wyższy jest wskaźnik błędów.  

Mapa cieplna to kolejna forma wizualizacji, którą można wykorzystać do badania wskaźnika błędów w zależności od jednej lub dwóch cech, aby znaleźć przyczynę błędów modelu w całym zbiorze danych lub w poszczególnych kohortach.

![Mapa cieplna analizy błędów](../../../../translated_images/pl/ea-heatmap.8d27185e28cee383.webp)

Korzystaj z analizy błędów, gdy chcesz:

* Dogłębnie zrozumieć rozkład błędów modelu w zbiorze danych oraz w wielu wymiarach wejściowych i cechach.
* Rozłożyć zagregowane metryki wydajności, aby automatycznie wykrywać kohorty, w których występują błędy, i na tej podstawie podejmować ukierunkowane działania naprawcze.

## Przegląd modelu

Ocena wydajności modelu uczenia maszynowego wymaga całościowego zrozumienia jego działania. Można to osiągnąć, analizując więcej niż jedną metrykę, na przykład wskaźnik błędów, dokładność, czułość, precyzję lub MAE (Średni błąd bezwzględny) aby wykryć rozbieżności między metrykami wydajności. Jedna metryka może wyglądać bardzo dobrze, podczas gdy inna ujawni niedokładności. Ponadto porównanie metryk pod kątem rozbieżności w całym zbiorze danych lub między kohortami pozwala ustalić, w których obszarach model działa dobrze, a w których nie. Jest to szczególnie ważne przy analizie wydajności modelu w odniesieniu do cech wrażliwych i niewrażliwych (np. rasy, płci lub wieku pacjenta) aby wykryć potencjalne przejawy niesprawiedliwości modelu. Na przykład stwierdzenie, że model popełnia więcej błędów w kohorcie obejmującej cechy wrażliwe, może ujawnić potencjalne przejawy niesprawiedliwości.

Komponent Przegląd modelu na pulpicie nawigacyjnym RAI pomaga nie tylko analizować metryki wydajności reprezentacji danych w kohorcie, ale także umożliwia porównywanie działania modelu w różnych kohortach.

![Kohorty zbioru danych — przegląd modelu na pulpicie nawigacyjnym RAI](../../../../translated_images/pl/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Funkcja analizy opartej na cechach w tym komponencie pozwala zawęzić dane do podgrup w ramach określonej cechy, aby wykrywać anomalie na szczegółowym poziomie. Na przykład pulpit nawigacyjny może automatycznie generować kohorty dla cechy wybranej przez użytkownika (np. *"time_in_hospital < 3"* lub *"time_in_hospital >= 7"*). Dzięki temu można wyodrębnić określoną cechę z większej grupy danych i sprawdzić, czy ma ona istotny wpływ na błędne wyniki modelu.

![Kohorty cech — przegląd modelu na pulpicie nawigacyjnym RAI](../../../../translated_images/pl/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponent Przegląd modelu obsługuje dwie klasy metryk rozbieżności:

**Rozbieżności w wydajności modelu**: Te zestawy metryk obliczają rozbieżność (różnicę) wartości wybranej metryki wydajności między podgrupami danych. Oto kilka przykładów:

* Rozbieżność współczynnika dokładności
* Rozbieżność wskaźnika błędów
* Rozbieżność precyzji
* Rozbieżność czułości
* Rozbieżność średniego błędu bezwzględnego (MAE)

**Rozbieżność współczynnika wyboru**: Ta metryka określa różnicę we współczynniku wyboru (korzystna predykcja) między podgrupami. Przykładem jest rozbieżność we współczynnikach zatwierdzania pożyczek. Współczynnik wyboru oznacza odsetek punktów danych w każdej klasie sklasyfikowanych jako 1 (w klasyfikacji binarnej) lub rozkład wartości predykcji (w regresji).

## Analiza danych

> „Jeśli wystarczająco długo torturujesz dane, wyznają wszystko” — Ronald Coase

To stwierdzenie brzmi skrajnie, ale dane rzeczywiście można zmanipulować tak, aby uzasadnić dowolny wniosek. Czasami taka manipulacja może nastąpić nieumyślnie. Wszyscy jesteśmy ludźmi i każdy z nas ma uprzedzenia; często trudno świadomie rozpoznać, kiedy wprowadza się je do danych. Zapewnienie sprawiedliwości w sztucznej inteligencji i uczeniu maszynowym pozostaje złożonym wyzwaniem. 

Dane stanowią ogromną ślepą plamkę tradycyjnych metryk wydajności modelu. Model może osiągać wysoką dokładność, ale nie zawsze odzwierciedla to ukryte w zbiorze danych uprzedzenia. Na przykład jeśli w zbiorze danych o pracownikach 27% osób na stanowiskach kierowniczych w firmie stanowią kobiety, a 73% — mężczyźni, model AI do reklamowania ofert pracy wytrenowany na tych danych może kierować reklamy stanowisk wyższego szczebla głównie do mężczyzn. Ta nierównowaga w danych spowodowała, że predykcje modelu faworyzowały jedną płeć. Ujawnia to problem ze sprawiedliwością — uprzedzenia ze względu na płeć w modelu AI.  

Komponent Analiza danych na pulpicie nawigacyjnym RAI pomaga identyfikować obszary nadreprezentacji i niedoreprezentacji w zbiorze danych. Ułatwia użytkownikom diagnozowanie przyczyn źródłowych błędów i problemów ze sprawiedliwością wynikających z nierównowagi danych lub braku reprezentacji określonej grupy. Umożliwia również wizualizowanie zbiorów danych według przewidywanych i rzeczywistych wyników, grup błędów oraz określonych cech. Niekiedy wykrycie niedostatecznie reprezentowanej grupy danych pozwala również ustalić, że model nie uczy się skutecznie, co prowadzi do dużej liczby błędów. Uprzedzenia w danych modelu to nie tylko problem ze sprawiedliwością — świadczą również o tym, że model nie jest inkluzywny ani wiarygodny.

![Komponent Analiza danych na pulpicie nawigacyjnym RAI](../../../../translated_images/pl/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Korzystaj z analizy danych, gdy chcesz:

* Poznać statystyki zbioru danych, wybierając różne filtry i dzieląc dane na różne wymiary (zwane również kohortami).
* Zrozumieć rozkład zbioru danych w różnych kohortach i grupach cech.
* Ustalić, czy wnioski dotyczące sprawiedliwości, analizy błędów i przyczynowości (wynikające z innych komponentów pulpitu nawigacyjnego) są związane z rozkładem danych w zbiorze.
* Zdecydować, w których obszarach zebrać więcej danych, aby ograniczyć błędy wynikające z problemów z reprezentacją, szumu etykiet, szumu cech, stronniczości etykiet i podobnych czynników.

## Interpretowalność modelu

Modele uczenia maszynowego są często czarnymi skrzynkami. Ustalenie, które kluczowe cechy danych wpływają na predykcje modelu, może być trudne. Ważne jest, aby wyjaśnić, dlaczego model dokonuje określonej predykcji. Na przykład jeśli system AI przewiduje, że pacjent z cukrzycą jest zagrożony ponownym przyjęciem do szpitala w ciągu mniej niż 30 dni, powinien wskazać dane uzasadniające tę predykcję. Wskaźniki oparte na danych zapewniają przejrzystość i pomagają lekarzom oraz szpitalom podejmować świadome decyzje. Ponadto możliwość wyjaśnienia, dlaczego model dokonał predykcji dotyczącej konkretnego pacjenta, sprzyja rozliczalności w kontekście przepisów dotyczących opieki zdrowotnej. Korzystając z modeli uczenia maszynowego w sposób wpływający na życie ludzi, należy rozumieć i umieć wyjaśnić, co kształtuje ich działanie. Wyjaśnialność i interpretowalność modeli pomagają odpowiadać na pytania w takich sytuacjach jak:

* Debugowanie modelu: Dlaczego mój model popełnił ten błąd? Jak mogę go ulepszyć?
* Współpraca człowieka ze sztuczną inteligencją: Jak mogę zrozumieć decyzje modelu i zaufać im?
* Zgodność z przepisami: Czy mój model spełnia wymogi prawne?

Komponent Ważność cech na pulpicie nawigacyjnym RAI pomaga debugować model i kompleksowo zrozumieć, w jaki sposób dokonuje on predykcji. Jest również przydatnym narzędziem dla specjalistów uczenia maszynowego i osób podejmujących decyzje, którzy chcą wyjaśnić i udokumentować wpływ cech na działanie modelu w kontekście zgodności z przepisami. Użytkownicy mogą następnie analizować wyjaśnienia globalne i lokalne, aby zweryfikować, które cechy wpływają na predykcje modelu. Wyjaśnienia globalne wskazują najważniejsze cechy, które wpłynęły na ogólne predykcje modelu. Wyjaśnienia lokalne pokazują, które cechy doprowadziły do predykcji modelu w konkretnym przypadku. Możliwość analizowania wyjaśnień lokalnych przydaje się również podczas debugowania lub audytowania konkretnego przypadku, aby lepiej zrozumieć i zinterpretować, dlaczego model dokonał prawidłowej lub nieprawidłowej predykcji. 

![Komponent Ważność cech na pulpicie nawigacyjnym RAI](../../../../translated_images/pl/9-feature-importance.cd3193b4bba3fd4b.webp)

* Wyjaśnienia globalne: Na przykład które cechy wpływają na ogólne działanie modelu przewidującego ponowne przyjęcie do szpitala pacjentów z cukrzycą?
* Wyjaśnienia lokalne: Na przykład dlaczego przewidziano, że pacjent z cukrzycą, który ma ponad 60 lat i był wcześniej hospitalizowany, zostanie ponownie przyjęty do szpitala w ciągu 30 dni albo nie zostanie przyjęty?

Podczas debugowania i analizowania wydajności modelu w różnych kohortach komponent Ważność cech pokazuje, jak silny wpływ dana cecha ma w poszczególnych kohortach. Ułatwia to wykrywanie anomalii przez porównanie wpływu cechy na błędne predykcje modelu. Komponent Ważność cech może wskazać, które wartości cechy pozytywnie lub negatywnie wpłynęły na wynik modelu. Jeśli na przykład model dokonał nieprawidłowej predykcji, komponent pozwala prześledzić jej przyczyny i ustalić, które cechy lub wartości cech na nią wpłynęły. Taki poziom szczegółowości nie tylko ułatwia debugowanie, ale zapewnia również przejrzystość i rozliczalność podczas audytów. Komponent może wreszcie pomóc zidentyfikować problemy ze sprawiedliwością. Jeśli wrażliwa cecha, taka jak pochodzenie etniczne lub płeć, ma duży wpływ na predykcję modelu, może to świadczyć o uprzedzeniach rasowych lub związanych z płcią.

![Ważność cech](../../../../translated_images/pl/9-features-influence.3ead3d3f68a84029.webp)

Korzystaj z interpretowalności, gdy chcesz:

* Określić, na ile wiarygodne są predykcje systemu AI, poznając cechy mające największy wpływ na te predykcje.
* Podejść do debugowania modelu od strony jego zrozumienia i ustalić, czy wykorzystuje on właściwe cechy, czy jedynie pozorne korelacje.
* Wykryć potencjalne źródła niesprawiedliwości, ustalając, czy model opiera predykcje na cechach wrażliwych lub silnie z nimi skorelowanych.
* Budować zaufanie użytkowników do decyzji modelu, generując wyjaśnienia lokalne, które ilustrują ich wyniki.
* Przeprowadzić audyt zgodności systemu AI z przepisami, aby weryfikować modele i monitorować wpływ ich decyzji na ludzi.

## Podsumowanie

Wszystkie komponenty pulpitu nawigacyjnego RAI to praktyczne narzędzia, które pomagają tworzyć modele uczenia maszynowego mniej szkodliwe dla społeczeństwa i bardziej godne zaufania. Ułatwiają one zapobieganie zagrożeniom dla praw człowieka, dyskryminacji lub wykluczaniu określonych grup z dostępu do możliwości życiowych oraz ryzyku urazów fizycznych lub psychicznych. Pomagają także budować zaufanie do decyzji modelu, generując wyjaśnienia lokalne, które ilustrują ich wyniki. Niektóre potencjalne rodzaje szkód można sklasyfikować następująco:

- **Przydział**, na przykład faworyzowanie jednej płci lub grupy etnicznej kosztem innej.
- **Jakość usług**. Jeśli model zostanie wytrenowany dla jednego konkretnego scenariusza, podczas gdy rzeczywistość jest znacznie bardziej złożona, usługa będzie działać słabo.
- **Stereotypizacja**. Przypisywanie danej grupie z góry określonych cech.
- **Oczernianie**. Niesprawiedliwe krytykowanie i etykietowanie czegoś lub kogoś.
- **Nadreprezentacja lub niedoreprezentacja**. Chodzi o to, że pewna grupa nie jest widoczna w określonym zawodzie, a każda usługa lub funkcja, która nadal to promuje, przyczynia się do wyrządzania szkód.

### Pulpit Azure RAI
 
[Pulpit Azure RAI](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) jest oparty na narzędziach open source opracowanych przez wiodące instytucje akademickie i organizacje, w tym Microsoft. Narzędzia te pomagają analitykom danych i twórcom AI lepiej rozumieć zachowanie modeli oraz wykrywać i ograniczać niepożądane problemy powodowane przez modele AI.

- Dowiedz się, jak korzystać z różnych komponentów, zapoznając się z [dokumentacją.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Zobacz kilka [przykładowych notesów](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) dotyczących debugowania scenariuszy związanych z odpowiedzialną AI w usłudze Azure Machine Learning. 
  
---
## 🚀 Wyzwanie 
 
Aby zapobiec wprowadzaniu uprzedzeń statystycznych lub stronniczości danych już na samym początku, powinniśmy: 

- zadbać o różnorodność doświadczeń i perspektyw osób pracujących nad systemami 
- inwestować w zbiory danych odzwierciedlające różnorodność naszego społeczeństwa 
- opracowywać lepsze metody wykrywania i korygowania stronniczości, gdy się pojawi 

Zastanów się nad rzeczywistymi sytuacjami, w których niesprawiedliwość jest widoczna podczas tworzenia i użytkowania modeli. Co jeszcze powinniśmy wziąć pod uwagę? 

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/)
## Powtórka i nauka własna 
 
W tej lekcji poznano praktyczne narzędzia umożliwiające uwzględnianie odpowiedzialnej AI w uczeniu maszynowym.  

Obejrzyj te warsztaty, aby zgłębić te tematy: 

- Pulpit odpowiedzialnej AI: kompleksowe rozwiązanie wspierające wdrażanie odpowiedzialnej AI w praktyce, autorstwa Besmiry Nushi i Mehrnoosh Sameki

[![Pulpit odpowiedzialnej AI: kompleksowe rozwiązanie wspierające wdrażanie odpowiedzialnej AI w praktyce](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: Pulpit odpowiedzialnej AI: kompleksowe rozwiązanie wspierające wdrażanie odpowiedzialnej AI w praktyce, autorstwa Besmiry Nushi i Mehrnoosh Sameki
 
Zapoznaj się z poniższymi materiałami, aby dowiedzieć się więcej o odpowiedzialnej AI i tworzeniu bardziej godnych zaufania modeli: 

- Narzędzia pulpitu RAI firmy Microsoft do debugowania modeli ML: [Zasoby dotyczące narzędzi odpowiedzialnej AI](https://aka.ms/rai-dashboard)

- Poznaj zestaw narzędzi odpowiedzialnej AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Centrum zasobów RAI firmy Microsoft: [Zasoby dotyczące odpowiedzialnej AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupa badawcza FATE firmy Microsoft: [FATE: równość, odpowiedzialność, przejrzystość i etyka w AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Zadanie

[Poznaj pulpit RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->