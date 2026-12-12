# Tworzenie rozwiązań uczenia maszynowego z wykorzystaniem odpowiedzialnej AI
 
![Podsumowanie odpowiedzialnej AI w uczeniu maszynowym w formie notatki graficznej](../../../../translated_images/pl/ml-fairness.ef296ebec6afc98a.webp)
> Notatka graficzna: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Wprowadzenie

W ramach tego programu zaczniesz odkrywać, jak uczenie maszynowe wpływa i może wpływać na nasze codzienne życie. Już teraz systemy i modele uczestniczą w podejmowaniu codziennych decyzji, takich jak diagnozy medyczne, zatwierdzanie pożyczek czy wykrywanie oszustw. Dlatego ważne jest, aby modele te działały prawidłowo i zapewniały wiarygodne wyniki. Podobnie jak w przypadku każdej aplikacji, systemy AI mogą nie spełnić oczekiwań lub przynieść niepożądane rezultaty. Dlatego niezbędna jest umiejętność rozumienia i wyjaśniania działania modelu AI. 

Wyobraź sobie, co może się stać, gdy dane wykorzystywane do tworzenia tych modeli nie obejmują pewnych grup demograficznych, na przykład ze względu na rasę, płeć, poglądy polityczne czy religię, albo gdy grupy te są w nich nadmiernie reprezentowane. Co się stanie, gdy wyniki modelu będą interpretowane tak, by faworyzować pewną grupę demograficzną? Jakie będą tego konsekwencje dla aplikacji? A co, jeśli model przyniesie niekorzystny rezultat i wyrządzi komuś krzywdę? Kto odpowiada za działanie systemów AI? To niektóre z pytań, które omówimy w tym programie. 

W tej lekcji: 

- Zwiększysz świadomość znaczenia sprawiedliwości w uczeniu maszynowym i szkód związanych z brakiem sprawiedliwości.
- Poznasz praktykę badania wartości odstających i nietypowych scenariuszy, aby zapewnić niezawodność i bezpieczeństwo.
- Zrozumiesz potrzebę wzmacniania pozycji wszystkich osób przez projektowanie systemów inkluzywnych.
- Poznasz znaczenie ochrony prywatności i bezpieczeństwa danych oraz ludzi.
- Zobaczysz, jak ważne jest podejście typu „szklana skrzynka”, które pozwala wyjaśniać działanie modeli AI.
- Dowiesz się, dlaczego odpowiedzialność ma kluczowe znaczenie dla budowania zaufania do systemów AI.

## Wymagania wstępne

Jako przygotowanie obejrzyj ścieżkę szkoleniową „Responsible AI Principles” oraz poniższy film na ten temat:

Dowiedz się więcej o odpowiedzialnej AI, korzystając z tej [ścieżki szkoleniowej](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Podejście firmy Microsoft do odpowiedzialnej AI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: Podejście firmy Microsoft do odpowiedzialnej AI

## Sprawiedliwość

Systemy AI powinny traktować wszystkich sprawiedliwie i nie wpływać w różny sposób na podobne grupy osób. Na przykład, gdy systemy AI udzielają wskazówek dotyczących leczenia, wniosków o pożyczkę lub zatrudnienia, powinny przedstawiać takie same zalecenia wszystkim osobom o podobnych objawach, sytuacji finansowej lub kwalifikacjach zawodowych. Każdy z nas ma odziedziczone uprzedzenia, które wpływają na nasze decyzje i działania. Mogą one być widoczne w danych wykorzystywanych do trenowania systemów AI. Czasami takie zniekształcenia pojawiają się niezamierzenie. Często trudno świadomie zauważyć, że wprowadza się uprzedzenia do danych. 

**“Niesprawiedliwość”** obejmuje negatywne skutki, czyli „szkody”, dotyczące grupy osób, na przykład określonej ze względu na rasę, płeć, wiek lub niepełnosprawność. Główne szkody związane ze sprawiedliwością można sklasyfikować jako: 

- **Przydział**, na przykład faworyzowanie jednej płci lub grupy etnicznej kosztem innej.
- **Jakość usługi**. Jeśli wytrenujesz model na danych dotyczących jednego konkretnego scenariusza, podczas gdy rzeczywistość jest znacznie bardziej złożona, usługa będzie działać słabo. Na przykład dozownik mydła w płynie, który nie wykrywał osób o ciemnej karnacji. [Źródło](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Dyskredytowanie**. Niesprawiedliwe krytykowanie i etykietowanie czegoś lub kogoś. Na przykład technologia do opisywania obrazów zasłynęła z błędnego oznaczania zdjęć osób o ciemnej karnacji jako przedstawiających goryle.
- **Nadmierna lub niedostateczna reprezentacja**. Chodzi o sytuację, w której danej grupy nie widać w określonym zawodzie. Każda usługa lub funkcja, która nadal to promuje, przyczynia się do wyrządzania szkód.
- **Stereotypizacja**. Przypisywanie danej grupie z góry określonych cech. Na przykład system tłumaczący między językiem angielskim a tureckim może popełniać błędy ze względu na słowa kojarzone stereotypowo z płcią.

![tłumaczenie na język turecki](../../../../translated_images/pl/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> tłumaczenie na język turecki

![tłumaczenie z powrotem na język angielski](../../../../translated_images/pl/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> tłumaczenie z powrotem na język angielski

Podczas projektowania i testowania systemów AI musimy zadbać o to, by były sprawiedliwe i nie były zaprogramowane do podejmowania uprzedzonych lub dyskryminujących decyzji, których nie wolno podejmować również ludziom. Zapewnienie sprawiedliwości w AI i uczeniu maszynowym pozostaje złożonym wyzwaniem socjotechnicznym. 

### Niezawodność i bezpieczeństwo

Aby budować zaufanie, systemy AI muszą być niezawodne, bezpieczne i działać spójnie zarówno w normalnych, jak i nieoczekiwanych warunkach. Ważne jest, by wiedzieć, jak systemy AI będą działać w różnych sytuacjach, zwłaszcza nietypowych. Tworząc rozwiązania AI, należy poświęcić wiele uwagi temu, jak radzić sobie z różnorodnymi okolicznościami, które mogą napotkać. Na przykład samochód autonomiczny musi stawiać bezpieczeństwo ludzi na pierwszym miejscu. Dlatego AI sterująca samochodem musi uwzględniać wszystkie możliwe sytuacje, które mogą się zdarzyć, takie jak jazda nocą, burze lub zamiecie śnieżne, dzieci wbiegające na jezdnię, zwierzęta, roboty drogowe itp. To, jak dobrze system AI radzi sobie niezawodnie i bezpiecznie w szerokim zakresie warunków, odzwierciedla stopień, w jakim naukowiec zajmujący się danymi lub twórca AI przewidział te warunki podczas projektowania i testowania systemu.  

> [🎥 Kliknij tutaj, aby obejrzeć film: Niezawodność i bezpieczeństwo AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inkluzywność

Systemy AI powinny być projektowane tak, by angażować i wzmacniać pozycję wszystkich osób. Podczas projektowania i wdrażania systemów AI naukowcy zajmujący się danymi oraz twórcy AI identyfikują potencjalne bariery w systemie i usuwają je, aby zapobiec niezamierzonemu wykluczaniu ludzi. Na przykład na świecie żyje miliard osób z niepełnosprawnościami. Dzięki rozwojowi AI mogą one łatwiej uzyskiwać dostęp do szerokiego zakresu informacji i możliwości w codziennym życiu. Usuwanie barier stwarza szanse na innowacje i rozwój produktów AI, które zapewniają lepsze doświadczenia i przynoszą korzyści wszystkim. 

> [🎥 Kliknij tutaj, aby obejrzeć film: Inkluzywność w AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Bezpieczeństwo i prywatność 

Systemy AI powinny być bezpieczne i szanować prywatność ludzi. Ludzie mniej ufają systemom, które narażają ich prywatność, informacje lub życie. Podczas trenowania modeli uczenia maszynowego korzystamy z danych, aby uzyskać jak najlepsze wyniki. W tym celu należy uwzględnić pochodzenie i integralność danych. Na przykład: czy dane zostały przesłane przez użytkownika, czy były publicznie dostępne? Ponadto podczas pracy z danymi kluczowe jest tworzenie systemów AI, które chronią informacje poufne i są odporne na ataki. Wraz z upowszechnianiem się AI ochrona prywatności i zabezpieczanie ważnych informacji osobistych oraz biznesowych stają się coraz istotniejsze i bardziej złożone. Kwestie prywatności i bezpieczeństwa danych wymagają szczególnej uwagi w przypadku AI, ponieważ dostęp do danych jest niezbędny, by systemy AI mogły trafnie i rzetelnie przewidywać oraz podejmować decyzje dotyczące ludzi. 

> [🎥 Kliknij tutaj, aby obejrzeć film: Bezpieczeństwo w AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Jako branża poczyniliśmy znaczne postępy w dziedzinie prywatności i bezpieczeństwa, w dużej mierze dzięki regulacjom takim jak RODO (ogólne rozporządzenie o ochronie danych). 
- Jednak w przypadku systemów AI musimy uznać istnienie napięcia między potrzebą gromadzenia większej ilości danych osobowych, by systemy były bardziej spersonalizowane i skuteczne, a ochroną prywatności. 
- Podobnie jak po pojawieniu się komputerów połączonych z internetem, obserwujemy również ogromny wzrost liczby problemów z bezpieczeństwem związanych z AI. 
- Jednocześnie widzimy, że AI pomaga poprawiać bezpieczeństwo. Na przykład obecnie większość nowoczesnych programów antywirusowych korzysta z heurystyk opartych na AI. 
- Musimy zadbać o to, by nasze procesy z zakresu nauki o danych harmonijnie łączyły się z najnowszymi praktykami dotyczącymi prywatności i bezpieczeństwa. 


### Przejrzystość
Systemy AI powinny być zrozumiałe. Kluczowym elementem przejrzystości jest wyjaśnianie działania systemów AI i ich komponentów. Lepsze zrozumienie systemów AI wymaga, by zainteresowane strony wiedziały, jak i dlaczego działają, dzięki czemu będą mogły identyfikować potencjalne problemy z wydajnością, kwestie bezpieczeństwa i prywatności, uprzedzenia, praktyki wykluczające lub niezamierzone skutki. Uważamy również, że osoby korzystające z systemów AI powinny uczciwie i otwarcie informować o tym, kiedy, dlaczego i w jaki sposób decydują się je wdrażać, a także o ograniczeniach używanych systemów. Na przykład, jeśli bank korzysta z systemu AI, by wspierać podejmowanie decyzji dotyczących kredytów konsumenckich, ważne jest zbadanie wyników i zrozumienie, które dane wpływają na zalecenia systemu. Rządy zaczynają regulować AI w różnych branżach, dlatego naukowcy zajmujący się danymi i organizacje muszą wyjaśniać, czy system AI spełnia wymogi regulacyjne, zwłaszcza gdy pojawia się niepożądany skutek. 

> [🎥 Kliknij tutaj, aby obejrzeć film: Przejrzystość w AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Systemy AI są tak złożone, że trudno zrozumieć, jak działają, i interpretować ich wyniki. 
- Brak zrozumienia wpływa na sposób zarządzania tymi systemami, ich wdrażania i dokumentowania. 
- Co ważniejsze, brak zrozumienia wpływa na decyzje podejmowane na podstawie wyników generowanych przez te systemy. 

### Odpowiedzialność 
 
Osoby projektujące i wdrażające systemy AI muszą odpowiadać za sposób ich działania. Odpowiedzialność jest szczególnie istotna w przypadku technologii wykorzystywanych w delikatnych obszarach, takich jak rozpoznawanie twarzy. W ostatnim czasie wzrosło zapotrzebowanie na technologię rozpoznawania twarzy, zwłaszcza ze strony organów ścigania, które dostrzegają jej potencjał w zastosowaniach takich jak odnajdywanie zaginionych dzieci. Technologie te mogą jednak zostać wykorzystane przez rząd do ograniczania podstawowych wolności obywateli, na przykład poprzez umożliwienie ciągłego nadzoru nad konkretnymi osobami. Dlatego naukowcy zajmujący się danymi i organizacje muszą ponosić odpowiedzialność za wpływ swoich systemów AI na jednostki i społeczeństwo.

[![Czołowy badacz AI ostrzega przed masową inwigilacją za pomocą technologii rozpoznawania twarzy](../../../../translated_images/pl/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: Ostrzeżenia przed masową inwigilacją za pomocą technologii rozpoznawania twarzy 

Ostatecznie jednym z najważniejszych pytań stojących przed naszym pokoleniem — pierwszym, które wprowadza AI do społeczeństwa — jest to, jak zagwarantować, że komputery będą nadal podlegać odpowiedzialności przed ludźmi, a osoby projektujące komputery będą odpowiadać przed wszystkimi pozostałymi.

## Ocena wpływu 

Przed wytrenowaniem modelu uczenia maszynowego ważne jest przeprowadzenie oceny wpływu, aby zrozumieć cel systemu AI, jego zamierzone zastosowanie, miejsce wdrożenia oraz osoby, które będą z niego korzystać. Informacje te pomagają(recenzent) om lub testerom oceniającym system ustalić, jakie czynniki należy wziąć pod uwagę przy identyfikowaniu potencjalnych zagrożeń i przewidywanych konsekwencji.

Podczas przeprowadzania oceny wpływu należy skupić się na następujących obszarach:

* **Niekorzystny wpływ na jednostki**.  Świadomość wszelkich ograniczeń lub wymagań, zastosowań niezgodnych z przeznaczeniem oraz znanych czynników ograniczających wydajność systemu ma kluczowe znaczenie, aby zagwarantować, że nie będzie on używany w sposób mogący wyrządzić krzywdę jednostkom.
* **Wymagania dotyczące danych**.  Zrozumienie, jak i gdzie system będzie korzystał z danych, pozwala osobom oceniającym zbadać wymagania dotyczące danych, o których należy pamiętać, (np. wymogi dotyczące danych wynikające z RODO lub HIPAA). Ponadto należy sprawdzić, czy źródło lub ilość danych są wystarczające do trenowania modelu.
* **Podsumowanie wpływu**.  Zbierz listę potencjalnych szkód, które mogą wynikać z używania systemu. Na wszystkich etapach cyklu życia ML sprawdzaj, czy zidentyfikowane problemy zostały ograniczone lub rozwiązane.
* **Cele dotyczące** każdej z sześciu głównych zasad. Oceń, czy cele poszczególnych zasad zostały osiągnięte i czy występują jakieś braki.


## Debugowanie z uwzględnieniem odpowiedzialnej AI  

Podobnie jak debugowanie aplikacji, debugowanie systemu AI jest niezbędnym procesem identyfikowania i rozwiązywania problemów w systemie. Istnieje wiele czynników, które mogą sprawić, że model nie będzie działać zgodnie z oczekiwaniami lub w sposób odpowiedzialny. Większość tradycyjnych miar wydajności modelu to ilościowe agregaty jego wyników, które nie wystarczają do analizy tego, w jaki sposób model narusza zasady odpowiedzialnej AI. Ponadto model uczenia maszynowego jest czarną skrzynką, przez co trudno zrozumieć, co wpływa na jego wyniki, lub wyjaśnić, dlaczego popełnia błędy. W dalszej części kursu dowiemy się, jak korzystać z pulpitu nawigacyjnego Responsible AI, aby pomagać w debugowaniu systemów AI. Pulpit zapewnia naukowcom zajmującym się danymi i twórcom AI kompleksowe narzędzie do wykonywania następujących zadań:

* **Analiza błędów**.  Pozwala zidentyfikować rozkład błędów modelu, które mogą wpływać na sprawiedliwość lub niezawodność systemu.
* **Przegląd modelu**. Pozwala wykryć różnice w wydajności modelu między grupami danych.
* **Analiza danych**.  Pozwala zrozumieć rozkład danych i zidentyfikować potencjalne uprzedzenia w danych, które mogą prowadzić do problemów ze sprawiedliwością, inkluzywnością i niezawodnością.
* **Interpretowalność modelu**. Pozwala zrozumieć, co wpływa na przewidywania modelu. Ułatwia to wyjaśnianie działania modelu, co jest ważne dla przejrzystości i odpowiedzialności.


## 🚀 Wyzwanie 
 
Aby zapobiec powstawaniu szkód już na samym początku, powinniśmy: 

- zadbać o różnorodność doświadczeń i punktów widzenia wśród osób pracujących nad systemami 
- inwestować w zbiory danych odzwierciedlające różnorodność naszego społeczeństwa 
- opracowywać lepsze metody wykrywania i korygowania nieodpowiedzialnej AI na wszystkich etapach cyklu życia uczenia maszynowego 

Pomyśl o rzeczywistych sytuacjach, w których brak wiarygodności modelu jest widoczny podczas jego tworzenia i używania. Co jeszcze należy wziąć pod uwagę? 

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Powtórka i samodzielna nauka 
 
W tej lekcji poznano podstawowe pojęcia związane ze sprawiedliwością i niesprawiedliwością w uczeniu maszynowym.  
 
Obejrzyj te warsztaty, aby bardziej zgłębić te zagadnienia: 

- Dążenie do odpowiedzialnej AI: od zasad do praktyki — Besmira Nushi, Mehrnoosh Sameki i Amit Sharma

[![Zestaw narzędzi Responsible AI: framework open source do tworzenia odpowiedzialnej AI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Kliknij obraz powyżej, aby obejrzeć film: RAI Toolbox: framework open source do tworzenia odpowiedzialnej AI — Besmira Nushi, Mehrnoosh Sameki i Amit Sharma

Przeczytaj również: 

- Centrum zasobów Microsoftu dotyczących RAI: [Zasoby dotyczące odpowiedzialnej AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grupa badawcza FATE firmy Microsoft: [FATE: sprawiedliwość, odpowiedzialność, przejrzystość i etyka w AI — Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repozytorium RAI Toolbox na GitHubie](https://github.com/microsoft/responsible-ai-toolbox)

Przeczytaj o narzędziach usługi Azure Machine Learning, które pomagają zapewnić sprawiedliwość:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Zadanie

[Poznaj RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->