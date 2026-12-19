# Tworzenie rozwiązań uczenia maszynowego z wykorzystaniem odpowiedzialnej AI
 
![Podsumowanie odpowiedzialnej AI w uczeniu maszynowym w formie notatki graficznej](../../../../translated_images/pl/ml-fairness.ef296ebec6afc98a.webp)
> Notatka graficzna autorstwa [Tomomi Imury](https://www.twitter.com/girlie_mac)

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Wprowadzenie

W tym programie nauczania zaczniesz odkrywać, jak uczenie maszynowe wpływa i może wpływać na nasze codzienne życie. Już teraz systemy i modele biorą udział w podejmowaniu codziennych decyzji, takich jak diagnozy medyczne, zatwierdzanie pożyczek czy wykrywanie oszustw. Dlatego ważne jest, aby modele te działały prawidłowo i zapewniały wiarygodne wyniki. Podobnie jak w przypadku każdej aplikacji, systemy AI mogą nie spełniać oczekiwań lub przynosić niepożądane rezultaty. Dlatego niezbędna jest umiejętność zrozumienia i wyjaśnienia działania modelu AI. 

Wyobraź sobie, co może się stać, gdy w danych wykorzystywanych do tworzenia tych modeli brakuje pewnych grup demograficznych, takich jak osoby określonej rasy, płci, o określonych poglądach politycznych czy wyznaniu, albo gdy takie grupy są nieproporcjonalnie licznie reprezentowane. A co, jeśli wyniki modelu są interpretowane w sposób faworyzujący określoną grupę demograficzną? Jakie będą tego konsekwencje dla aplikacji? Co więcej, co się stanie, gdy model przyniesie niekorzystne rezultaty i zaszkodzi ludziom? Kto ponosi odpowiedzialność za działanie systemów AI? To niektóre z pytań, które omówimy w tym programie nauczania. 

W tej lekcji: 

- Zwiększysz świadomość znaczenia sprawiedliwości w uczeniu maszynowym oraz szkód związanych z jej brakiem.
- Poznasz praktykę analizowania wartości odstających i nietypowych scenariuszy, aby zapewnić niezawodność i bezpieczeństwo.
- Zrozumiesz potrzebę wspierania wszystkich poprzez projektowanie systemów inkluzywnych.
- Dowiesz się, jak istotna jest ochrona prywatności i bezpieczeństwa danych oraz ludzi.
- Poznasz znaczenie podejścia typu „szklane pudełko” w wyjaśnianiu działania modeli AI.
- Dowiesz się, jak ważna jest odpowiedzialność w budowaniu zaufania do systemów AI.

## Wymagania wstępne

Jako przygotowanie obejrzyj ścieżkę szkoleniową „Zasady odpowiedzialnej AI” i film poniżej na ten temat:

Dowiedz się więcej o odpowiedzialnej AI, korzystając z tej [ścieżki szkoleniowej](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Podejście firmy Microsoft do odpowiedzialnej AI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: Podejście firmy Microsoft do odpowiedzialnej AI

## Sprawiedliwość

Systemy AI powinny traktować wszystkich sprawiedliwie i unikać różnego wpływu na podobne grupy ludzi. Na przykład, gdy systemy AI udzielają wskazówek dotyczących leczenia, wniosków o pożyczkę lub zatrudnienia, powinny wydawać takie same zalecenia osobom o podobnych objawach, sytuacji finansowej lub kwalifikacjach zawodowych. Każdy z nas nosi w sobie odziedziczone uprzedzenia, które wpływają na nasze decyzje i działania. Mogą one być widoczne w danych używanych do trenowania systemów AI. Takie manipulacje mogą czasem zachodzić nieumyślnie. Często trudno świadomie rozpoznać, kiedy wprowadza się uprzedzenia do danych. 

**“Niesprawiedliwość”** obejmuje negatywne skutki, czyli „szkody”, dla określonej grupy ludzi, na przykład zdefiniowanej pod względem rasy, płci, wieku lub niepełnosprawności. Główne szkody związane ze sprawiedliwością można podzielić na następujące kategorie: 

- **Alokacja**, na przykład faworyzowanie jednej płci lub grupy etnicznej względem innej.
- **Jakość usług**. Jeśli wytrenujesz model na danych dotyczących jednego konkretnego scenariusza, choć rzeczywistość jest znacznie bardziej złożona, usługa będzie działać słabo. Na przykład dozownik mydła w płynie, który nie potrafił wykrywać osób o ciemnej karnacji. [Źródło](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Dyskredytowanie**. Niesprawiedliwe krytykowanie i etykietowanie czegoś lub kogoś. Na przykład technologia do etykietowania obrazów niesławnie błędnie oznaczała zdjęcia osób o ciemnej karnacji jako przedstawiające goryle.
- **Nadmierna lub niedostateczna reprezentacja**. Chodzi o sytuację, w której pewna grupa nie jest kojarzona z określonym zawodem, a każda usługa lub funkcja, która utrwala ten stan rzeczy, przyczynia się do powstawania szkód.
- **Stereotypizacja**. Przypisywanie określonej grupie z góry ustalonych cech. Na przykład system tłumaczący między angielskim a tureckim może popełniać błędy ze względu na słowa kojarzone stereotypowo z płcią.

![tłumaczenie na turecki](../../../../translated_images/pl/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> tłumaczenie na turecki

![tłumaczenie z powrotem na angielski](../../../../translated_images/pl/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> tłumaczenie z powrotem na angielski

Projektując i testując systemy AI, musimy zadbać o to, aby były sprawiedliwe i nie zostały zaprogramowane tak, by podejmować stronnicze lub dyskryminujące decyzje, czego zabrania się również ludziom. Zapewnienie sprawiedliwości w AI i uczeniu maszynowym pozostaje złożonym wyzwaniem społeczno-technicznym. 

### Niezawodność i bezpieczeństwo

Aby budzić zaufanie, systemy AI muszą być niezawodne, bezpieczne i działać spójnie w normalnych oraz nieprzewidzianych warunkach. Ważne jest, aby wiedzieć, jak systemy AI będą się zachowywać w różnych sytuacjach, zwłaszcza nietypowych. Tworząc rozwiązania AI, należy poświęcić wiele uwagi temu, jak radzić sobie z szeroką gamą okoliczności, z którymi te rozwiązania mogą się zetknąć. Na przykład samochód autonomiczny musi stawiać bezpieczeństwo ludzi na pierwszym miejscu. W związku z tym AI sterująca samochodem musi uwzględniać wszystkie możliwe sytuacje, takie jak jazda nocą, burze i zamiecie śnieżne, dzieci wybiegające na jezdnię, zwierzęta czy roboty drogowe. To, jak dobrze system AI potrafi niezawodnie i bezpiecznie radzić sobie w szerokim zakresie warunków, odzwierciedla stopień przewidywania, jaki uwzględnili analitycy danych lub programiści AI podczas projektowania i testowania systemu.  

> [🎥 Kliknij tutaj, aby obejrzeć film: Niezawodność i bezpieczeństwo AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inkluzywność

Systemy AI powinny być projektowane tak, aby angażować i wspierać wszystkich. Projektując i wdrażając systemy AI, analitycy danych i programiści AI identyfikują potencjalne bariery, które mogłyby nieumyślnie wykluczać ludzi, i starają się im przeciwdziałać. Na przykład na świecie żyje miliard osób z niepełnosprawnościami. Dzięki rozwojowi AI mogą one łatwiej uzyskiwać dostęp do szerokiego zakresu informacji i możliwości w codziennym życiu. Usuwanie barier stwarza możliwości wprowadzania innowacji i opracowywania produktów AI oferujących lepsze doświadczenia, z których korzystają wszyscy. 

> [🎥 Kliknij tutaj, aby obejrzeć film: Inkluzywność w AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Bezpieczeństwo i prywatność 

Systemy AI powinny być bezpieczne i szanować prywatność ludzi. Ludzie mniej ufają systemom, które narażają ich prywatność, informacje lub życie. Podczas trenowania modeli uczenia maszynowego korzystamy z danych, aby uzyskiwać jak najlepsze wyniki. W tym celu należy uwzględnić pochodzenie i integralność danych. Na przykład: czy dane zostały przekazane przez użytkownika, czy były publicznie dostępne? Następnie, pracując z danymi, należy opracowywać systemy AI, które chronią informacje poufne i są odporne na ataki. Wraz z upowszechnianiem się AI ochrona prywatności i zabezpieczanie ważnych danych osobowych oraz biznesowych stają się coraz bardziej istotne i złożone. Kwestie prywatności i bezpieczeństwa danych wymagają szczególnej uwagi w przypadku AI, ponieważ dostęp do danych jest niezbędny, aby systemy AI mogły trafnie i świadomie przewidywać oraz podejmować decyzje dotyczące ludzi. 

> [🎥 Kliknij tutaj, aby obejrzeć film: Bezpieczeństwo w AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Jako branża poczyniliśmy znaczne postępy w zakresie prywatności i bezpieczeństwa, w dużej mierze dzięki regulacjom takim jak RODO (Ogólne rozporządzenie o ochronie danych). 
- Jednak w przypadku systemów AI musimy uznać istnienie napięcia między potrzebą gromadzenia większej ilości danych osobowych, aby systemy były bardziej spersonalizowane i skuteczne, a ochroną prywatności. 
- Podobnie jak po pojawieniu się komputerów połączonych z Internetem, obserwujemy również gwałtowny wzrost liczby problemów związanych z bezpieczeństwem AI. 
- Jednocześnie widzimy, że AI jest wykorzystywana do poprawy bezpieczeństwa. Na przykład większość współczesnych programów antywirusowych korzysta dziś z heurystyk opartych na AI. 
- Musimy zadbać o to, by nasze procesy analizy danych harmonijnie łączyły się z najnowszymi praktykami w zakresie prywatności i bezpieczeństwa. 


### Przejrzystość
Systemy AI powinny być zrozumiałe. Kluczowym elementem przejrzystości jest wyjaśnianie działania systemów AI i ich komponentów. Lepsze zrozumienie systemów AI wymaga, aby zainteresowane strony wiedziały, jak i dlaczego one działają, dzięki czemu mogą identyfikować potencjalne problemy z wydajnością, kwestie bezpieczeństwa i prywatności, uprzedzenia, praktyki wykluczające lub niezamierzone skutki. Uważamy również, że osoby korzystające z systemów AI powinny otwarcie i uczciwie informować o tym, kiedy, dlaczego i w jaki sposób decydują się je wdrażać, a także o ograniczeniach używanych systemów. Na przykład, jeśli bank korzysta z systemu AI wspierającego podejmowanie decyzji o udzielaniu kredytów konsumenckich, ważne jest zbadanie wyników i zrozumienie, które dane wpływają na zalecenia systemu. Rządy zaczynają regulować AI w różnych branżach, dlatego analitycy danych i organizacje muszą wyjaśniać, czy system AI spełnia wymogi regulacyjne, zwłaszcza gdy wystąpi niepożądany rezultat. 

> [🎥 Kliknij tutaj, aby obejrzeć film: Przejrzystość w AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Ze względu na dużą złożoność systemów AI trudno zrozumieć ich działanie i interpretować wyniki. 
- Ten brak zrozumienia wpływa na sposób zarządzania tymi systemami, ich operacjonalizacji i dokumentowania. 
- Co ważniejsze, ten brak zrozumienia wpływa na decyzje podejmowane na podstawie wyników generowanych przez te systemy. 

### Odpowiedzialność 
 
Osoby projektujące i wdrażające systemy AI muszą odpowiadać za ich działanie. Odpowiedzialność jest szczególnie ważna w przypadku technologii wykorzystywanych w wrażliwych obszarach, takich jak rozpoznawanie twarzy. W ostatnim czasie rośnie zapotrzebowanie na technologię rozpoznawania twarzy, zwłaszcza ze strony organów ścigania, które dostrzegają jej potencjał w takich zastosowaniach jak poszukiwanie zaginionych dzieci. Technologie te mogą jednak zostać wykorzystane przez rząd do narażania podstawowych wolności obywateli, na przykład poprzez umożliwienie ciągłego nadzoru nad wybranymi osobami. Dlatego analitycy danych i organizacje muszą brać odpowiedzialność za wpływ swoich systemów AI na jednostki i społeczeństwo.

[![Czołowy badacz AI ostrzega przed masową inwigilacją z wykorzystaniem rozpoznawania twarzy](../../../../translated_images/pl/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: Ostrzeżenia przed masową inwigilacją z wykorzystaniem rozpoznawania twarzy 

Ostatecznie jednym z najważniejszych pytań dla naszego pokolenia — pierwszego, które wprowadza AI do społeczeństwa — jest to, jak zadbać o to, by komputery nadal odpowiadały przed ludźmi oraz by osoby projektujące komputery odpowiadały przed wszystkimi innymi.

## Ocena wpływu 

Przed wytrenowaniem modelu uczenia maszynowego ważne jest przeprowadzenie oceny wpływu, aby zrozumieć cel systemu AI, jego zamierzone zastosowanie, miejsce wdrożenia oraz to, kto będzie z niego korzystać. Informacje te pomagają recenzent(om) lub testerom systemu ustalić, jakie czynniki należy wziąć pod uwagę przy identyfikowaniu potencjalnych zagrożeń i przewidywanych konsekwencji.

Podczas przeprowadzania oceny wpływu należy skupić się na następujących obszarach:

* **Negatywny wpływ na jednostki**.  Ważne jest, aby znać wszelkie ograniczenia lub wymagania, nieobsługiwane zastosowania oraz znane ograniczenia obniżające wydajność systemu. Dzięki temu można mieć pewność, że system nie będzie używany w sposób, który mógłby zaszkodzić ludziom.
* **Wymagania dotyczące danych**.  Zrozumienie tego, jak i gdzie system będzie korzystać z danych, pozwala recenzentom ustalić wymagania dotyczące danych, o których należy pamiętać (np. przepisy dotyczące danych, takie jak RODO lub HIPAA). Ponadto należy sprawdzić, czy źródło lub ilość danych są wystarczające do trenowania modelu.
* **Podsumowanie wpływu**.  Zbierz listę potencjalnych szkód, które mogą wynikać z korzystania z systemu. W całym cyklu życia uczenia maszynowego sprawdzaj, czy zidentyfikowane problemy zostały ograniczone lub rozwiązane.
* **Obowiązujące cele** dla każdej z sześciu podstawowych zasad. Oceń, czy cele każdej z zasad zostały osiągnięte i czy występują jakieś luki.


## Debugowanie z wykorzystaniem odpowiedzialnej AI  

Podobnie jak debugowanie aplikacji, debugowanie systemu AI jest niezbędnym procesem identyfikowania i rozwiązywania problemów w systemie. Istnieje wiele czynników, które mogą sprawić, że model nie będzie działał zgodnie z oczekiwaniami lub odpowiedzialnie. Większość tradycyjnych wskaźników wydajności modelu to ilościowe, zagregowane miary jego działania, które nie wystarczają do analizy tego, w jaki sposób model narusza zasady odpowiedzialnej AI. Co więcej, model uczenia maszynowego jest czarną skrzynką, przez co trudno zrozumieć, co wpływa na jego wynik, lub wyjaśnić, dlaczego popełnił błąd. W dalszej części tego kursu dowiemy się, jak korzystać z pulpitu nawigacyjnego Responsible AI, aby ułatwić debugowanie systemów AI. Pulpit ten zapewnia analitykom danych i programistom AI kompleksowe narzędzie do przeprowadzania:

* **Analizy błędów**.  Pozwala zidentyfikować rozkład błędów modelu, które mogą wpływać na sprawiedliwość lub niezawodność systemu.
* **Przeglądu modelu**. Pozwala odkryć różnice w działaniu modelu w poszczególnych grupach danych.
* **Analizy danych**.  Pozwala zrozumieć rozkład danych i zidentyfikować potencjalne uprzedzenia w danych, które mogą prowadzić do problemów ze sprawiedliwością, inkluzywnością i niezawodnością.
* **Interpretowalności modelu**. Pozwala zrozumieć, co wpływa na przewidywania modelu. Ułatwia to wyjaśnianie jego działania, co jest ważne dla przejrzystości i odpowiedzialności.


## 🚀 Wyzwanie 
 
Aby zapobiec powstawaniu szkód, powinniśmy: 

- zadbać o różnorodność doświadczeń i perspektyw wśród osób pracujących nad systemami 
- inwestować w zbiory danych odzwierciedlające różnorodność naszego społeczeństwa 
- opracowywać lepsze metody wykrywania i korygowania przypadków nieodpowiedzialnego wykorzystania AI w całym cyklu życia uczenia maszynowego 

Zastanów się nad rzeczywistymi sytuacjami, w których brak wiarygodności modelu jest widoczny podczas jego tworzenia i użytkowania. Co jeszcze należy wziąć pod uwagę? 

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Powtórka i samodzielna nauka 
 
W tej lekcji poznano podstawowe pojęcia dotyczące sprawiedliwości i niesprawiedliwości w uczeniu maszynowym.  
 
Obejrzyj te warsztaty, aby pogłębić wiedzę na omawiane tematy: 

- W dążeniu do odpowiedzialnej AI: od zasad do praktyki — Besmira Nushi, Mehrnoosh Sameki i Amit Sharma

[![Zestaw narzędzi Responsible AI: otwarta platforma do tworzenia odpowiedzialnej sztucznej inteligencji](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Kliknij obraz powyżej, aby obejrzeć film: RAI Toolbox: otwarta platforma do tworzenia odpowiedzialnej sztucznej inteligencji — Besmira Nushi, Mehrnoosh Sameki i Amit Sharma

Przeczytaj także: 

- Centrum zasobów Microsoft dotyczących odpowiedzialnej sztucznej inteligencji: [Zasoby dotyczące odpowiedzialnej sztucznej inteligencji – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupa badawcza FATE firmy Microsoft: [FATE: sprawiedliwość, odpowiedzialność, przejrzystość i etyka w sztucznej inteligencji — Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repozytorium Responsible AI Toolbox na GitHubie](https://github.com/microsoft/responsible-ai-toolbox)

Przeczytaj o narzędziach usługi Azure Machine Learning służących do zapewniania sprawiedliwości:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Zadanie

[Poznaj RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->