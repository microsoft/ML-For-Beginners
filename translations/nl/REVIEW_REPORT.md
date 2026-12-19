# Review van de repositorystatus

Reviewdatum: **9 december 2026**. Oorspronkelijke baseline: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Latere fixes en kandidaatvalidaties gebruikten de hieronder afzonderlijk geïdentificeerde branches; dit is **geen** enkele schone certificering na fixes van elke tutorial.

De review volgde `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, en `TROUBLESHOOTING.md`. Sparse checkout sloot gegenereerde `translations/` en `translated_images/`uit. Fixes zijn uitsluitend gericht op Engelse bronnen; gegenereerde curriculumvertalingen moeten opnieuw worden gesynchroniseerd via Co-op Translator. Bestaande auteurs, dankbetuigingen, licenties en placeholders voor leeroefeningen zijn behouden.

## 1. Samenvatting

**Algehele status: 5/10, voorlopig.** Dit is het oordeel van een maintainer, geen statistische kwaliteitsscore. Uitvoering, technische nauwkeurigheid, links, beveiligingsvalidatie en onderhoudsautomatisering krijgen elk een score van 1/2: materiële verbeteringen zijn geverifieerd, maar geen van deze gebieden is volledig vrijgegeven. De score mag niet worden opgevat als goedkeuring voor een release.

Het eerste uitvoeringslogboek bevat **51 notebooks: 20 geslaagd, 22 mislukt en 9 geblokkeerd omdat R niet beschikbaar was**. Van de 42 Python-notebooks werden er aanvankelijk 20 uitgevoerd; lege oefeningen zijn in die ruwe aantallen meegenomen. Gerichte nieuwe runs hebben vervolgens gerepareerde oplossingen, herstelde startersstructuur, echte Flask-voorspellingen, ONNX-inferentie, de quiztoepassing en Docsify-navigatie geverifieerd. Een lege starter die slaagt, is alleen een parser/smokecheck voor uitvoering, geen voltooiing van de les.

Er zijn negen gerichte fix-PR's geopend. GitHub meldde vervolgens dat alle negen waren samengevoegd; die merges vonden plaats buiten de merge-opdrachten van deze sessie. Alle 25 reeds openstaande PR's kregen reviews die de head-guard controleerden; twee uitvoeringsreviews zijn bijgewerkt nadat de lange uitvoeringen waren voltooid. De zeven oorspronkelijke issues blijven open, met hieronder hun afhandeling en opgestelde opmerkingen.

### De 10 belangrijkste resterende risico's en beslissingen

1. **Evaluatielekkage:** classificatiegegevens worden in de oorspronkelijke bron opnieuw gesampled vóór de train/test-splitsing. #1069 bevat de inhoudelijke correctie; de gecombineerde Python-validatie met #1070 is geslaagd, maar vereist nog review door een maintainer.
2. **Onvolledige kwalificatie voor meerdere talen:** negen R-notebooks en negen Rmd-bronnen zijn niet uitgevoerd/of gerenderd. R-pakketcompatibiliteit en door R gegenereerde HTML kunnen niet worden gecertificeerd op basis van Python-runs.
3. **Verouderde reinforcement-API's:** #De Gymnasium-oplossing van 1087 wordt uitgevoerd, maar de migratie blijft een bestaande functionele PR die review vereist. Eén stochastische run behaalde gemiddeld 190.17 beloning; daarmee is niet aangetoond dat CartPole-v1 is opgelost.
4. **Onopgeloste achterstand op beveiligingsgebied:** de baseline bevatte 26 Dependabot- en 60 code-scanningmeldingen. Schone lokale audits van geselecteerde omgevingen sluiten die meldingen niet af en bewijzen evenmin dat de repository als geheel veilig is.
5. **Gegenereerde R-HTML:** 57 code-scanningmeldingen betreffen gegenereerde R-HTML/vendorinhoud. Genereer deze opnieuw met een ondersteunde R-toolchain en voer de scan opnieuw uit; bewerk gebundelde/geminificeerde bibliotheken niet handmatig.
6. **Vereisten voor externe gegevens:** Oplossingen voor hotelreviews vereisen de afzonderlijk verkregen Kaggle-dataset en afgeleide bestanden. Geen vereiste voor authenticatie, licenties of het downloaden van de dataset is omzeild.
7. **ARIMA-semantiek:** compatibiliteit van de uurlijkse/tensor is hersteld, maar de correcties in de README voor de horizon/assen in #1072 blijven een afzonderlijke reviewbeslissing. Voeg de tabel met extra doelen in #1065.
8. **niet samen.:** Resterende achterstand met links/29 unieke externe bestemmingen gaven aanvankelijk 404
9. **410 terug, en 32 konden niet worden geverifieerd. Elf vervallen R-quizbestemmingen zijn vervangen, maar de volledige linkcontrole is niet opnieuw uitgevoerd op één gecombineerde eindrevisie.:** Onvolledige geautomatiseerde gates/huidige buildworkflows kwalificeren niet bij elke PR elke Python-
10. **en R-oplossing, datasetvereiste en link. Automatisch samenvoegen in de repository is uitgeschakeld; dit is niet omzeild.:** Herkomst van releases berust nog op sjabloonartefacten

### de koppeling van de SLSA-uitvoer is hersteld, maar de workflow maakt nog steeds placeholderartefacten aan. Een maintainer moet echte releaseonderdelen selecteren of het ongebruikte sjabloon uitfaseren.

| Omgeving en dekking | Gemeten resultaat |
|---|---|
| Python | Geïsoleerde Python 3.11.14-omgeving; broncode uitgevoerd in wegwerpbare kopieën |
| Geteste kernstack | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Andere geteste runtimes | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` niet beschikbaar; de Linux-engine van Docker was niet beschikbaar. Geen claim dat een R 4.x- of devcontainer-build is uitgevoerd |
| Quizintegriteit | 52 Engelse quiz-ID's, 156 vragen, precies één antwoordsleutel per vraag |
| Linkinventaris | 1.409 gevonden linkvermeldingen; 570 unieke externe URL's: 509 geslaagd, 29 HTTP 404/410, 32 geblokkeerd/niet geverifieerd; vier werkelijk ontbrekende interne bestemmingen |
| Docsify | Versie 4.13.1 gerenderd; de hoofdsidebar had 19 links; de navigatie van de les over regressietools is gerenderd met 15 sidebarlinks en quiz-ID's 9/10 |
| Inhoudsreview | Gerichte technische review van fouten, API's, evaluatievolgorde, voorspellingssemantiek en quizzen; geen uitputtende onafhankelijke verificatie van elke prozabewering, grafiek of auteursvermelding |

Afhankelijkheids-/importinventaris omvat Python-helpers en notebookcellen, het Python-requirementsmanifest, beide npm-manifesten/en lockbestanden, plus R-bibliotheekdeclaraties. De aantallen en verouderde API's hieronder zijn betrouwbaarder dan de aanname dat elke gedeclareerde afhankelijkheid afzonderlijk is vastgezet of getest.

## 2. Resultaten per les

De tabel maakt onderscheid tussen een uitgevoerde oplossing en een starter met oefeningen. **R geblokkeerd** betekent dat noch het R-notebook, noch het overeenkomstige Rmd is gekwalificeerd. **N/A** betekent dat er geen overeenkomstig notebook bij die les hoort, niet dat de bijbehorende tekst onafhankelijk is gecertificeerd.

De kolom met defecte links telt unieke externe bestemmingen die in de oorspronkelijke snapshot binnen de boom van die les 404/410 teruggaven. Nul sluit geblokkeerde verzoeken, soft-404-inhoud, algemene links naar de quizstartpagina of ontbrekende interne bestemmingen niet uit. Alle 26 beoordeelde Engelse les-README-quizparen zijn hersteld en gecontroleerd aan de hand van de actuele titels in #1097.

| Les | Runs (Py/R) | Nauwkeurigheidsproblemen / Beperkingen | Verouderde API's | Defecte links, baseline | Actie |
|---|---|---|---|---:|---|
| 1. Introductie tot ML | N/A / N/A | Drie quizconcepten vereisten een preciezere formulering; er wordt niet beweerd dat alle ML een brein nabootst | Geen vastgesteld bij gerichte review van de tekst | 0 | #1104 wijzigt vier Engelse quizteksten |
| 2. Geschiedenis van ML | N/A / N/A | Geen gericht technisch defect vastgesteld; historische beweringen zijn niet uitputtend opnieuw onderbouwd | N/A | 0 | Quizlinks hersteld; vervolg van de inhoudsreview blijft nodig |
| 3. Eerlijkheid | N/A / N/A | Vervangingen van bronnen over verantwoorde AI zijn onafhankelijk opgelost | Vervallen bestemmingen van bronnen | 0 | #1046 gereviewd; automatisch samenvoegen afgewezen door repositorybeleid |
| 4. ML-technieken | N/A / N/A | Geen gericht defect vastgesteld; geen volledige nauwkeurigheidscertificering | N/A | 0 | Quizlinks hersteld |
| 5. Regressietools | Oplossing geslaagd; smokecheck van de herstelde starter geslaagd / R geblokkeerd | De lege starter moet een oefening blijven, geen gekopieerde oplossing | Geen problemen die de Python-oplossing blokkeren | 1 | #1096 samengevoegd; R-validatie is nog vereist |
| 6. Regressiegegevens | Python-starter/oplossing geslaagd / R geblokkeerd | Geen nieuw uitvoeringsdefect vastgesteld | Geen blokkerende Python-API gevonden | 0 | Behoud het onderscheid tussen uitvoer van de oplossing en de beginnersoefening |
| 7. Lineaire / polynomiale regressie | Python geslaagd / R geblokkeerd | Voorgestelde vervanging in #1057 verwijst naar een sectie over logtransformatie | Bronlink, geen model-API | 3 | Suggestie voor een inline polynoomanker geplaatst; #1048 behandelt verschillende R-links/en afbeeldingen |
| 8. Logistische regressie | Python geslaagd / R geblokkeerd | Geen nieuw uitvoeringsdefect vastgesteld | Voor het verwijderde pandas-documentatiedoel is een correct passende vervanging nodig | 1 | Behoud de modelsemantiek; rond de R-/en linkkwalificatie af |
| 9. UFO-webapp | Oplossing geslaagd; smokecheck van de starter geslaagd / N/A | Tests voor echte voorspellingen/en kenmerkvolgorde geslaagd na validatie/en setupfixes; geen nauwkeurigheidsclaim | Waarschuwingen blijven bestaan in het ongewijzigde trainingsnotebook | 0 | #1096 en #1100 samengevoegd |
| 10. Introductie tot classificatie | Oplossing geslaagd; ook opnieuw uitgevoerd met kandidaatfixes / R geblokkeerd | SMOTE moet na het splitsen van de oorspronkelijke gegevens worden toegepast; het oude gebalanceerde CSV-bestand moet opnieuw worden gegenereerd | Correctie van de evaluatievolgorde, niet alleen van de syntaxis | 2 | #1069 gereviewd; vier gecombineerde uitvoeringen van de Python-oplossing geslaagd |
| 11. Eerste classifiers | Baseline mislukt; kandidaatoplossing geslaagd / R geblokkeerd | Behoud de expliciete OvR-intentie en verwijder tegelijk het verouderde argument | Verwijderd `multi_class` | 3 | #1070 + #gecombineerde run met 1069 geslaagd; geen onafhankelijke CI van de PR-head |
| 12. Meer classifiers | Oplossing geslaagd; nieuwe kandidaat-run ook geslaagd / R geblokkeerd | Erft het probleem met de/evaluatievolgorde van de classificatiegegevens | Geen afzonderlijke blokkerende API vastgesteld | 2 | #1069; R en bronlinks moeten nog worden gekwalificeerd |
| 13. Toegepaste classificatie | Oplossing geslaagd; native en browser-ONNX-inferentie geslaagd / N/A | Dezelfde zorg over gegevenslekkage; een inferentiesmokecheck is geen nauwkeurigheidsvalidatie | De bestaande CDN-runtime in de browser heeft het model ook geladen | 0 | #1069 gereviewd; de vector voor sojasaus leverde `japanese` in beide runtimes resultaten op |
| 14. Clustering visualiseren | Baseline mislukt; volledige gerepareerde oplossing geslaagd / R geblokkeerd | Beperk de correlatieanalyse tot numerieke kenmerken | `corr` gemengde typen; seaborn `FacetGrid(size=...)` | 3 | #1098 samengevoegd; numerieke/plotinvarianten geslaagd |
| 15. K-means | Baseline mislukt; volledige gerepareerde oplossing geslaagd / R geblokkeerd | Het testernotebook classificeert een continue doelvariabele onjuist; dit is bewust niet herontworpen | Positionele seaborn- `lineplot`; tekstcel gemarkeerd als Python | 2 | #1098 samengevoegd; elbow-/clustercontroles geslaagd; voor de tester is een modelleerbeslissing nodig |
| 16. Introductie tot NLP | N/A / N/A | NLTK-resources moeten worden geïnstalleerd naast de Python-pakketten | Corpus-/resourcevereisten | 0 | Beschouw pakketinstallatie niet als corpusinstallatie |
| 17. NLP-taken | N/A / N/A | Geen gerichte uitvoeringsclaim voor voorbeelden die alleen uit tekst bestaan | Vervallen externe corpus-/resourcebestemming | 1 | Selecteer een geschikte vervanging voor de resource |
| 18. Vertaling / sentiment | Baseline bevatte geen lokale tekst; alle zes oplossingscellen zijn later geslaagd nadat aan de vereisten was voldaan / N/A | Boek uit het publieke domein + `punkt_tab` vereist; de vervangende vertaaldienst gaf een melding over snelheidsbegrenzing terug | Verwijderd `TextBlob.translate()` uit de tekst | 0 | #1071/#1062 gereviewd; goedkeuring van afhankelijkheid is nog privé onopgelost |
| 19. Hotelreviews 1 | Smokecheck van de starter geslaagd; oplossing geblokkeerd door vereiste / N/A | Kaggle-dataset vereist; volledige oplossing niet gekwalificeerd | Geen conclusie over de API buiten de gegevensblokkade | 0 | #1096 samengevoegd; toegestane dataset verkrijgen en opnieuw uitvoeren |
| 20. Hotelreviews 2 | Smokecheck van de starter geslaagd; drie oplossingen geblokkeerd door vereiste / N/A | Bron/gefilterde hotelgegevens vereist; nauwkeurigheid van de uitvoer niet geverifieerd | Geen conclusie over de API buiten de gegevensblokkade | 0 | #1096 samengevoegd; voer alle fasen uit na de toegestane gegevensvoorbereiding |
| 21. Introductie tot tijdreeksen | Baseline mislukt; volledige gerepareerde oplossing geslaagd in 46.25s / N/A | Exact behoud van de invoer van 26.304 rijen geverifieerd | Hoofdlettergevoelige uurlijkse frequentie | 0 | #1101 samengevoegd; alle kopieën van de helper opgenomen |
| 22. ARIMA | Baseline mislukt; volledige compatibiliteitsoplossing geslaagd in 581.67s / N/A | Horizon-/tekst/probleem met assen blijft afzonderlijk; gerapporteerde MAPE is afhankelijk van de run | `H` frequentie, verwijderd `as_matrix` | 0 | #1101 samengevoegd; #1072 gereviewd, #1065-wijzigingen aangevraagd |
| 23. SVR | Baseline mislukt; oplossing geslaagd in 45.81s / N/A | Het werkende notebook stopt bewust bij `x_train, y_train = None`; geen defect in een voltooide oplossing | Verwijderd `as_matrix`, standaardinstellingen voor uurlijkse gegevens | 0 | #1101 samengevoegd; waarschuwing over kenmerknamen blijft bestaan |
| 24. Q-learning | Baseline mislukt; beide kandidaatoplossingen geslaagd / N/A | Hoofdnotebook 78.5s, opdracht 156.9s; stochastische timing en uitvoer bieden geen deterministische garanties | Verwijderd `np.float`; inspringing in de README | 0 | #1088 gereviewd met bewijs van de definitieve volledige run |
| 25. Gym | Baseline mislukt; volledige kandidaatoplossing geslaagd in 1,207.9s / N/A | 100,000 trainingsafleveringen; gemiddelde evaluatiebeloning 190.17/100 afleveringen, geen bewering dat de taak is opgelost | Gym naar Gymnasium; reset-/step-/en render-API's | 1 | #1087 gereviewd; voeg samen met #1082; desktop-UI niet gecontroleerd |
| 26. Toepassingen in de praktijk | N/A / N/A | Geen gericht technisch defect vastgesteld | Vervallen implementatie-/en segmentatieresources | 2 | Quizlinks hersteld; selectie van resources blijft nodig |
| Extra naschrift over foutopsporing | N/A / N/A | Geen gedefinieerd Engels quizpaar; verzin geen beoordelings-ID's en hergebruik geen niet-gerelateerde ID's | N/A | 0 | De curriculumverantwoordelijke moet beslissen of dit een beoordeelde les of een niet-beoordeeld naschrift is |
| Aanvulling: PyTorch-beginselen | Volledig notebook geslaagd in 18,6 s / N/A | Uitvoering is geen volledige pedagogische/inhoudsbeoordeling | Geen blokkerende API in de geteste PyTorch | Zie de root-inventaris | Apart houden van de 26 klassieke ML-beoordelingen |

Alle 27 les-/postscript-README-bestanden bevatten opdracht-/uitdagingen/beoordelings- of kenniscontrolemeldingen. Deze structurele controle bewijst niet de kwaliteit of volledigheid van elke oefening. De rootnavigatie vermeldt 25 genummerde lessen en twee postscripts, terwijl de repository 26 beoordeelde lessen beschrijft; verduidelijk die presentatie zonder auteurscredits te wijzigen of beoordelingen te verzinnen.

### Applicatiecontroles

De Flask-reparatie bevat tien gerichte tests die een model gebruiken dat is getraind met het daadwerkelijke oplossingsnotebook in een tijdelijke gegevensboom. Ze behandelen geldige/opnieuw geordende/decimale kenmerken, exacte cardinaliteit, ontbrekende/extra/dubbele/niet-numerieke/niet-eindige/invoer buiten het toegestane bereik, inclusieve grenzen, de modellocatie vanuit een andere werkmap, instructies voor een ontbrekend model en rechtstreeks opstarten zonder debugmodus. Het oude bijgehouden pickle-bestand is niet vervangen of gepresenteerd als een draagbaar model.

Het ONNX-model voor toegepaste classificatie is geladen in ONNX Runtime 1.32.0 en gaf `thai` terug voor een smoke-testinvoer met een float32-nulvector met vorm `(1, 380)`. De echte browserapplicatie heeft ook de CDN-runtime geladen/model: het selecteren van sojasaus gaf `japanese`, overeenkomstig met native inferentie waarbij kenmerk 327 is ingesteld. Een lege selectie gaf het verwachte validatiebericht, zonder vastgelegde inferentiefouten. Dit zijn smoke-tests voor laden,/invoer,/uitvoer en de gebruikersinterface, geen validatie van nauwkeurigheid of alle invoercombinaties.

## 3. Issue-triage

Alle zeven openstaande issues zijn opgehaald met `gh issue list --state open --limit 500` en gestructureerde velden. Alle zeven zijn geldig ten opzichte van de relevante oorspronkelijke baseline; geen ervan is stilzwijgend als verouderd gesloten of als opgelost bestempeld alleen omdat er een kandidaat-PR bestaat.

De volgende opmerkingen zijn concepten en geen geplaatste opmerkingen bij issues. Labels zijn aanbevelingen, geen beweringen dat labels zijn toegepast. Informatie over kwetsbaarheden hoort niet thuis in deze openbare opmerkingen bij issues.

| # | Titel | Categorie | Reproductie / status | Aanbevolen actie |
|---|---|---|---|---|
| #1084 | Link naar de dataset van de opdracht is dood (Poetic license / Emily Dickinson) | Defecte link / vereiste gegevens | Geldig; het vervangende PoetryDB-eindpunt leverde 446 gedichten op en de lokale sentiment-smoketest slaagde | Link #1085; beoordeling door maintainer en daarna sluiten zodra samengevoegd/bevestigd |
| #1081 | 8-Versterking/2-Gym verouderd | Bug / afhankelijkheid | Geldige fout in de oude API; #kandidaat 1087 wordt volledig uitgevoerd | Consolideren #1087/#1082; migratie niet automatisch samenvoegen |
| #1063 | 7-Tijdreeks/2-ARIMA-bugs | Inhoud / juistheid van de voorspelling | Geldige horizon-/plotkwestie, onafhankelijk van de gerepareerde pandas-compatibiliteit | Beoordelen #1072; geef de voorkeur aan #1065; open laten totdat de semantische reparatie is geverifieerd |
| #1061 | translate-functie niet gevonden in textblob | Bug / verwijderde API | Geldig met de huidige TextBlob; voorgestelde vervanging werd beperkt door rate limiting | Consolideren #1071/#1062; beslissing over afhankelijkheid blijft privé |
| #1059 | multi_class gebruikt in tutorial, verouderd in sklearn 1.5 | Bug / verwijderde API | Huidige oplossing mislukt; expliciete OvR-kandidaat geslaagd | Beoordelen #1070 met #1069; geef de voorkeur aan #1060 |
| #1056 | Link naar voorbeeld van polynomiale regressie is verouderd | Defecte link | Geldig; voorgestelde nieuwe pagina werkt, maar de subsectie is onjuist | Inline suggestie toepassen op #1057; geschikte kleine documentatietaak, heeft al een actieve PR |
| #1055 | SMOTE vóór train_test_split verontreinigt de evaluatie | Inhoud / juistheid van de evaluatie | Geldig; synthetische voorbeelden mogen geen deel uitmaken van de testverdeling | Beoordelen #1069, gegevens opnieuw genereren en metrische gegevens beoordelen; geen geschikte modelleringswijziging voor een goede eerste issue |

**Concept voor #1084:** "Bedankt voor het melden hiervan. De corpuslink van de opdracht moet worden vervangen. Ik heb het in #1085 voorgestelde PoetryDB-eindpunt gecontroleerd: de JSON bevat titels en versregels, en het opgeslagen bestand met het/TextBlob-sentimentvoorbeeld wordt uitgevoerd. Beoordeel deze gerichte vervanging; dit issue moet open blijven totdat de opdrachtwijziging is samengevoegd en bevestigd."

**Concept voor #1081:** "Bevestigd met de huidige afhankelijkheden. De volledige oplossing in #1087 wordt nu uitgevoerd met Gymnasium, inclusief de 100.000 trainingsafleveringen en GIF-uitvoer in een headless omgeving. Dit bevestigt de uitvoering, niet een behaalde taakscore of weergave op een desktop. Consolideer de overlappende wijzigingen in #1082 en sluit dit pas nadat de migratie is beoordeeld en samengevoegd."

**Concept voor #1063:** "Bevestigd. De compatibiliteitsreparaties in #1101 lossen op zichzelf de semantiek van het voorspellingsdoel en de grafieken in de README niet op. #1072 behandelt die punten; #1065 voegt daarentegen een extra doel toe voor een horizon van drie stappen. Controleer horizons 1 en 3 en houd de README en de oplossing consistent voordat je dit sluit."

**Concept voor #1061:** "Bevestigd: de huidige TextBlob biedt translate niet langer aan(). #1071 biedt een afzonderlijke vertaalafhankelijkheid, terwijl #1062 de oude aanroep niet-uitvoerbaar maakt. Het live vervangingsverzoek werd tijdens de beoordeling beperkt door rate limiting, dus het wordt niet als volledig gekwalificeerd gerapporteerd. Bepaal een ondersteunde aanpak met een optionele service voordat je dit sluit."

**Concept voor #1059:** "Bevestigd in de huidige scikit-learn-omgeving. Met #1070 en de afzonderlijke correctie van de evaluatievolgorde in #1069 worden alle vier de Python-classificatieoplossingen uitgevoerd. Dit bewijs betreft de gecombineerde patch, niet onafhankelijke CI op de PR-heads. Beoordeel de wijziging met expliciete OneVsRestClassifier in plaats van de verouderde hoofdaanroep te behouden."

**Concept voor #1056:** "Bevestigd. De voorgestelde vervangende pagina in #1057 bestaat, maar de betreffende sectie gaat over logtransformatie in plaats van polynomiale voorbeelden. Een inline suggestie verwijst nu naar de bestaande sectie met voorbeelden van polynomiale regressie. Pas die gerichte correctie toe en laat gegenereerde vertalingen opnieuw synchroniseren vanuit het Engels."

**Concept voor #1055:** "Bevestigd. Splitsen na het resamplen tast de evaluatieverdeling aan. #1069 verplaatst het resamplen naar de trainingsgegevens; alle vier de Python-oplossingsnotebooks worden ermee uitgevoerd, samen met #1070. Genereer de oorspronkelijke, ongebalanceerde opgeschoonde CSV opnieuw in plaats van een eerder gebalanceerd bestand te hergebruiken, en beoordeel de resulterende metrische gegevens op de achtergehouden gegevens voordat je dit sluit."

## 4. Beoordeling van pull requests

De oorspronkelijke inventaris gebruikte `gh pr list --state open --limit 200`. Alle 25 bestaande PR's zijn beoordeeld op scope, head-revisie, controles, CLA, conflicten,/samenvoegstatus, gegenereerde vertalingen en ouderdom. Beoordelingen zijn alleen geplaatst nadat was bevestigd dat de PR op de geïnspecteerde head nog openstond; de onjuiste polynomiale ankerlink kreeg een echte inline GitHub-suggestie.

De CI-kolom hieronder bevat de controles die GitHub in de vastgelegde momentopname rapporteerde. Een geslaagde CLA- of CodeQL-controle betekent niet dat een notebook is uitgevoerd. De oorspronkelijke samenvoegmetadata meldden dat samenvoegen mogelijk was, maar werd geblokkeerd omdat een/beoordeling vereist was; latere antwoorden op lijstverzoeken gaven soms `UNKNOWN`terug, wat niet bewijst dat een conflict of beoordelingsblokkade was verdwenen.

Leeftijd en inactiviteit zijn verschillen in UTC-kalenderdagen tot 9 december 2026, berekend op basis van de aanmaak-/en bijwerktijden die vóór het plaatsen van deze beoordelingen zijn vastgelegd. Het zijn geen metingen in verstreken uren en geen reden om een verder geldige reparatie automatisch te sluiten.

<!-- PR_TABLE -->

| # | Titel | Leeftijd / dagen inactief | CI-momentopname | Risico | Besluit / daadwerkelijke beoordeling |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Herstel np.float en inspringfout in 1-QLearning | 8 / 8 | licentie/cla: GESLAAGD | Functionele wijziging van de les | Volledige kandidaat geslaagd; menselijke beoordeling; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migreer les 2-Gym van legacy Gym naar Gymnasium | 8 / 8 | licentie/cla: GESLAAGD | Functionele migratie; niet-deterministisch leren | Volledige kandidaat geslaagd; consolideren #1082; menselijke beoordeling; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Herstel het laden van uurgegevens met pandas 3 | 8 / 8 | licentie/cla: GESLAAGD | Gedeeltelijke compatibiliteitsdekking | Sluiten aanbevolen; vervangen door samengevoegde #1101; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Herstel een downloadbaar poëziecorpus voor de NLP-sentimentopdracht | 13 / 13 | licentie/cla: GESLAAGD | Kleine wijziging in documentatie van gegevensbronnen | Eindpunt/lokaal sentiment gecontroleerd; besluit van maintainer; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Code in de clustering-README bijgewerkt | 19 / 19 | licentie/cla: GESLAAGD | Gemengde workflowscope; ongeldig notebook | Wijzigingen aangevraagd; splitsen/verwijder vervangen wijzigingen; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migreer Gym-voorbeelden naar Gymnasium | 31 / 18 | licentie/cla: IN DE WACHTRIJ | Overlappende functionele migratie | Consolideren met #1087; afzonderlijke head niet uitgevoerd; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | opschoning(i18n): vertalingen synchroniseren met de meest recente bronwijzigingen | 33 / 32 | Analyseren (acties): GESLAAGD; Analyseren (javascript-typescript): GESLAAGD; Analyseren (python): GESLAAGD; licentie/cla: IN DE WACHTRIJ; CodeQL: GESLAAGD | Gegenereerde vertalingen; buiten de bewerkingsscope | Beoordeling door vertaalmaintainer; niet automatisch samenvoegen; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Herstel ARIMA-voorspellingsdoelen en assen van grafieken | 33 / 0 | Analyseren (acties): GESLAAGD; Analyseren (javascript-typescript): GESLAAGD; Analyseren (python): GESLAAGD; CodeQL: GESLAAGD; licentie/cla: GESLAAGD | Juistheid van de voorspelling | Voorgestelde horizon/validatie van grafieken; menselijke beoordeling; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Vervang de verwijderde TextBlob-vertaal-API | 33 / 0 | Analyseren (acties): GESLAAGD; Analyseren (javascript-typescript): GESLAAGD; Analyseren (python): GESLAAGD; CodeQL: GESLAAGD; licentie/cla: GESLAAGD | Nieuwe service/afhankelijkheid; runtime-rate-limit | Wijzigingen voorgesteld; privébesluit over afhankelijkheid in afwachting; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Vervang verouderde LogisticRegression- multi_class parameter | 33 / 0 | Analyseren (acties): GESLAAGD; Analyseren (javascript-typescript): GESLAAGD; Analyseren (python): GESLAAGD; CodeQL: GESLAAGD; licentie/cla: GESLAAGD | Verwijderde API; OvR-semantiek behouden | Gecombineerde Python-uitvoeringen geslaagd; menselijke beoordeling; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Pas SMOTE pas toe na het splitsen van trainings- en testgegevens | 33 / 0 | Analyseren (acties): GESLAAGD; Analyseren (javascript-typescript): GESLAAGD; Analyseren (python): GESLAAGD; CodeQL: GESLAAGD; licentie/cla: GESLAAGD | Evaluatielekkage / metrische gegevens | Gecombineerde Python-uitvoeringen geslaagd; menselijke/beoordeling [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Herstel uitvoertabel en grafieken van ARIMA-les | 33 / 33 | licentie/cla: GESLAAGD | Onjuist vierde doel | Wijzigingen aangevraagd; geef de voorkeur aan #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Herstel het TextBlob-translate-voorbeeld in 3-Translation-Sentiment | 35 / 33 | licentie/cla: GESLAAGD | Oefening blijft niet-uitvoerbaar | Ondersteunde aanpak consolideren met #1071; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Reparatie: multi_class verouderde parameterbug | 38 / 32 | licentie/cla: GESLAAGD | Verouderde hoofdaanroep behouden | Wijzigingen aangevraagd; geef de voorkeur aan #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Herstel defecte link naar voorbeelden van polynomiale regressie (#1056) | 41 / 33 | licentie/cla: GESLAAGD | Verkeerde bestemming van de subsectie | Wijzigingen aangevraagd; inline vervanging geplaatst; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licentie/cla: IN DE WACHTRIJ | Niet-geïntegreerd, niet-gerelateerd rootproject | Afsluiten of afzonderlijk voorstel met beperkte scope aanbevolen; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Herstel geldige JSON-structuur van leeg notebook (#1010) | 62 / 33 | licentie/cla: IN DE WACHTRIJ | Uitgewerkte oplossing vervangt de oefening voor de leerling | Sluiten aanbevolen; vervangen door #1096; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Herstel defecte afbeeldingspaden en links in R-oplossingsnotebooks | 63 / 33 | licentie/cla: GESLAAGD | Documentatielinks in R-bronbestanden | Rebase voorgesteld; R-rendering niet beschikbaar; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Verwijs de link naar STAT 501 Polynomial Regression Examples naar de huidige pagina | 72 / 33 | licentie/cla: GESLAAGD | Gegenereerde vertalingen; verkeerde subsectie | Wijzigingen aangevraagd; Engelse reparatie consolideren; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Vervang de buiten gebruik gestelde Microsoft Responsible AI-link | 72 / 26 | licentie/cla: GESLAAGD | Triviale wijziging van bronlink | Afgeschermd automatisch samenvoegen afgewezen; besluit van maintainer; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | verouderd pandas- as_matrix gebruik repareren | 88 / 33 | licentie/cla: GESLAAGD | Gedeeltelijk/dubbele helperwijziging | Sluiten aanbevolen; vervangen door #1101; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Voeg een snelstart voor GitHub Codespaces en een roadmap voor leertrajecten toe aan README | 88 / 33 | licentie/cla: GESLAAGD | Aanzienlijke toevoeging aan de installatie-instructies/roadmap | Voorgestelde opsplitsing/verduidelijking van vereisten; beoordeling door eigenaar; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | repareer(documentatie): werk de tekstopmaak bij in het notebook 2-Regression tools | 90 / 33 | licentie/cla: IN WACHTRIJ | Werkend voorbeeld vervangt startsjabloon | Aanbevolen om te sluiten; vervangen door #1096; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Vervang as_matrix() door to_numpy() voor arrays | 121 / 33 | licentie/cla: GESLAAGD | Dubbele wijziging van centrale helper | Aanbevolen om te sluiten; vervangen door #1101; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Vervang as_matrix() door to_numpy() voor compatibiliteit | 121 / 33 | licentie/cla: GESLAAGD | Slechts één lokale helper | Aanbevolen om te sluiten; vervangen door #1101; [OPMERKING](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Samenvoegacties

De enige samenvoegpoging was afgeschermd `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, na controle van de beperkte reikwijdte en de vervangende bestemmingen. GitHub heeft de poging afgewezen omdat automatisch samenvoegen niet is ingeschakeld voor deze repository. Er volgde geen directe samenvoeging, alternatieve samenvoeg-API, force push of omzeiling van beveiligingsregels.

Tijdens deze sessie zijn geen migratie naar een hoofdversie, workflowwijziging, gegenereerde vertaal-PR of inhoudelijke modelwijziging automatisch samengevoegd. GitHub meldde later dat nieuw geopende reparatie-PR's waren samengevoegd; hun actuele statussen staan hieronder vermeld, zonder die externe samenvoegacties aan deze beoordeling toe te schrijven.

## 5. Beveiligingsbevindingen en beperkingen

Gevoelige scannergegevens en onderzoek naar toepasselijkheid zijn bewaard in privé-sessieartefacten. Er zijn geen kwetsbaarheidsdetails ingediend bij openbare issues. Het privé-triagedocument gericht op MSRC is **geen** ingediend beveiligingsadvies en beweert niet dat scannerbevindingen zijn gevalideerd als misbruikbare kwetsbaarheden.

De uitgangssituatie bevatte **26 open Dependabot-waarschuwingen** (3 kritiek, 8 hoog, 13 gemiddeld, 2 laag), **60 open code-scanningswaarschuwingen** (43 hoog, 17 gemiddeld), en in het vastgelegde API-antwoord werden geen records voor waarschuwingen van secretscanning geretourneerd. De aantallen van verschillende scanners overlappen en mogen niet worden opgeteld tot een aantal afzonderlijke misbruikbare kwetsbaarheden. Een leeg antwoord voor secretscanning bewijst niet dat er geen geheimen in de geschiedenis voorkomen.

| Ernst | Gebied | Bevinding / bewijsstatus | Oplossing of volgende actie | PR |
|---|---|---|---|---|
| KRITIEK / HOOG / GEMIDDELD / LAAG, toegekend door scanner | Afhankelijkheidswaarschuwingen | 26 waarschuwingen bij aanvang; impact op de hele repository en afhandeling niet vastgesteld | Scan de samengevoegde dependencygrafieken opnieuw; beoordeel de resterende manifest-specifieke waarschuwingen privé | #1102 vervangt de quizgrafiek, niet alle afhankelijkheden van de repository |
| HOOG / GEMIDDELD, toegekend door scanner | Code scannen | 60 waarschuwingen bij aanvang; 57 betreffen gegenereerde R HTML/vendormateriaal | Genereer opnieuw met een ondersteunde R-toolchain en voer de scan opnieuw uit; beoordeel de resterende eerstepartijrecords privé | Geen algemene afwijzing of handmatige reparatie van geminificeerde bibliotheken |
| Bevinding uit afhankelijkheidsaudit, geen bewering van misbruik | npm-grafiek van de quiz | Oorspronkelijke audit: 41 bevindingen; nieuwe vergrendelde grafiek: nul gerapporteerd | Schone installatie, build, lint, gerichte tests en volledige browserscan geslaagd | #1102 |
| LAAG, verharding | Tokenbereiken van bestaande workflow | Lock/SLSA-build miste expliciete minimale bereiken | Issue-lock-taak beperkt tot schrijven van issues; standaardrechten van build alleen-lezen gemaakt; bestaande provenance-bereiken behouden | #1103 |
| LAAG, correctheid / integriteit | Workflowuitvoer voor provenance | Hashstap produceerde een andere sleutel dan de taakuitvoer verwachtte | Koppel de geproduceerde `digests` sleutel en verifieer de hashes van de daadwerkelijke bestanden | #1103; voor echte releaseonderwerpen is nog steeds een besluit nodig |
| Verharding; geen externe exploit vastgesteld | Lokale Flask-tutorial | Invoer/instelling/debuggedrag was kwetsbaar; alleen vertrouwd lokaal laden van modellen is waargenomen | Benoemd, eindig/bereikgecontroleerde kenmerken, expliciete fouten, deterministisch modelpad en opstarten zonder debug | #1100 |
| Toepasselijkheid niet bevestigd | Optionele afhankelijkheid, alleen voor validatie | Een open bereik in een historisch advies leverde een extra melding op; kwaadaardigheid van latere versies is niet vastgesteld | Toevoeging verwijderd zonder het advies te onderdrukken; audit van herstelde omgeving meldt nul; privé-opvolging behouden | Deze beoordeling heeft geen nieuwe afhankelijkheid uit dat experiment toegevoegd |
| Niet geverifieerd | PDF-tooling op hoofdmapniveau | npm audit in de hoofdmap mislukte met "must provide string spec" via zowel de geconfigureerde als directe registerpogingen | Herstel/reproduceer de audit/toolinggrafiek afzonderlijk; geen schoon resultaat | Opvolging door maintainer |

Alle vijf onderzochte huidige workflows gebruikten al actie-verwijzingen met vastgelegde commit-SHA's. Er is geen `pull_request_target` gebruik of directe interpolatie van niet-vertrouwde eventexpressies in shellopdrachten vastgesteld tijdens de beperkte bronbeoordeling. Dit biedt geen volledige zekerheid voor toekomstige workflowwijzigingen of de interne werking van acties van derden.

De uiteindelijke geïsoleerde omgevingsrapporten `pip-audit` melden nul bekende kwetsbaarheden **na verwijdering van de optionele afhankelijkheid die alleen voor validatie werd gebruikt**. Dit bewijst niet dat eerdere uitvoering veilig was, stelt de herkomst van artefacten niet vast, controleert niet alle mogelijke installaties door cursisten en vervangt de triage van GitHub-waarschuwingen niet. Maak geïsoleerde validatieomgevingen opnieuw aan voordat je verder werkt met niet-vertrouwde afhankelijkheden.

### Indeling van de beveiligingsbeoordelingssamenvatting

De hieronder bevestigde verhardingsobservatie heeft een lage ernst; het betreft geen nieuw aangetoonde misbruikbare kwetsbaarheid. Alleen door scanners gerapporteerde records blijven gescheiden van deze observatie op bronniveau.

| # | Ernst | Bestand | Regels | Kwetsbaarheid | Betrouwbaarheid |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ LAAG | `.github/workflows/lock.yml` | 10-11, bereik vastgezet | Expliciet minimaal tokenbereik ontbrak; gecorrigeerd | 10/10 voor de configuratieobservatie |

De maintainer heeft tijdens de beoordeling "Fix all issues" geselecteerd. De afgebakende oplossingen hierboven zijn geïmplementeerd; onopgeloste toepasselijkheid van scannerbevindingen, regeneratie van R en kwalificatie van de omgeving blijven uitdrukkelijk open en worden niet voorgesteld als opgeloste kwetsbaarheden.

## 6. Geopende reparatie-PR's

Elke reparatie gebruikt een afzonderlijke branch/thema en behoudt het volledige vertaal-PR-sjabloon van de repository met N/A-context. De Engelse quizbron onder `quiz-app/src/assets/translations/en.json` is geen gegenereerde vertaling in de hoofdmap. Bronbestanden van quizzen in andere talen dan het Engels zijn niet bewerkt.

De onderstaande statussen zijn actuele momentopnamen, geen toezeggingen over toekomstige statussen. Volledig bewijs en resterende beperkingen staan in de beschrijving van elke PR; het rapport moet worden bijgewerkt in plaats van elke latere repositorywijziging stilzwijgend als onderdeel van deze beoordeling te behandelen.

<!-- FIX_PR_TABLE -->

| PR | Thema | Actuele status | Validatie |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Herstel vier geldige lege startnotebooks | SAMENGEVOEGD | Vier nbformat/- en/nbconvert-smoketests |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Koppel 26 Engelse README-quizparen | SAMENGEVOEGD | 52 actuele titels/ID's; exacte allowlist van uitsluitend inhoud |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibiliteit van pandas/en seaborn voor clustering | SAMENGEVOEGD | Twee volledige uitwerkingen plus plot/clusterinvarianten |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Herstel verouderde quizlinks in Engelse R-bronbestanden | SAMENGEVOEGD | 14 bestanden / 22 vervangingen; 11 actuele eindpunttitels |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Invoer voor Flask-voorspellingen en lokale installatie | SAMENGEVOEGD | 10 regressietests met het daadwerkelijke model |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Compatibiliteit van/tijdreekshelpers en loader | SAMENGEVOEGD | Vijf helpers, drie gerichte tests, drie volledige uitwerkingen |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Uitlijning van quiz-Vue/runtime/en build | SAMENGEVOEGD | Schone installatie, audit, tests/lint/build en volledige DOM-scan |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Bereiken van workflows en provenance-uitvoer | SAMENGEVOEGD | Daadwerkelijke Bash-hashpipeline en YAML/invarianten voor vastgezette versies |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Nauwkeurigheid van de inleidende Engelse quiz | SAMENGEVOEGD | Uitsluitend vier strings; quizintegriteit/lint/build |

Belangrijkste gecontroleerde resultaten:

- Vier lege startbestanden van nul bytes zijn omgezet in geldige, lege notebooks van formaat 4. Alle vier slaagden voor nbformat- en nbconvert-smoketests; er zijn geen voltooide uitwerkingen of externe datasets naar oefeningen gekopieerd.
- Alle 52 beoordeelde Engelse quiz-eindpunten in README gaven HTTP 200 terug **en de verwachte quiz-H1**, en niet slechts een SPA-fallback. De opvolgende reparatie van R-bronbestanden voerde 22 vervangingen uit in 14 bestanden en controleerde alle 11 unieke eindpunttitels; hiermee wordt niet beweerd dat R is uitgevoerd.
- Beide clusteruitwerkingen zijn uitgevoerd na reparaties voor numerieke correlatie, moderne seaborn en celtypen. Tien niet-stijgende elbow-waarden en een volledige toewijzing aan drie clusters zijn gecontroleerd.
- Alle vijf tijdreeksloader/helpers behielden exacte uurlijkse waarden en tensorinvarianten, waaronder meerdere horizons. De drie volledige uitwerkingen slaagden; bestaande beperkingen van het waarschuwingsfilter voor feature-namen/en covariantie/zijn vastgelegd in #1101.
- De laatste productie-DOM-scan van quizzen voltooide alle 52 Engelse quizzen, 156 klikken op juiste antwoorden, 52 controles van feedback op onjuiste antwoorden, één quiz in elk van de zeven landinstellingen, routeresets, directe initialisatie van de Franse landinstelling, terugval op overgenomen sleutels voor landinstellingen en weergave van onbekende routes. Ook werd bij implementatie in een submap Franse inhoud weergegeven met de juiste basis voor router/en assets.
- De latere correctie van vier quizstrings slaagde voor integriteitstests, lint en build. Er mag niet ten onrechte worden beweerd dat de eerdere browserscan van 52 quizzen is uitgevoerd na die latere tekstwijzigingen.

## 7. Besluiten en vervolgacties voor menselijke maintainers

Deze beoordeling heeft niet stilzwijgend issues gesloten, branches van andere bijdragers verwijderd of auteurschap/en licenties gewijzigd of gegenereerde vertalingen handmatig bewerkt. De resterende punten betreffen werkelijke grenzen aan validatie/en eigenaarschap; ze beweren niet dat een ontbrekende voorwaarde noodzakelijkerwijs een codefout is.

De volgende kwalificatie moet één gecombineerde revisie gebruiken nadat de beoordeelde reparaties zijn samengevoegd. Bereken geen nieuw totaal met alleen geslaagde resultaten door runs van verschillende branches, omgevingen, datasets en uitvoeringsbeleidsregels op te tellen.

| Besluit / werk | Vereist resultaat |
|---|---|
| Classificatiemodellering | Beoordeling #1069/#1070 samen, genereer de ongebalanceerde bron-CSV opnieuw, voer Python en R opnieuw uit en beoordeel metrics op achtergehouden gegevens |
| ARIMA-semantiek | Beoordeling #1072 na #1101; test horizons 1/en 3 en plots; sluit het onjuiste alternatief met extra doelvariabele pas na overeenstemming af |
| Migratie van reinforcement learning | Consolideren #1087/#1082, controleer desktopweergave, documenteer niet-deterministische leerprestaties; overweeg #1088 afzonderlijk |
| Vertaaloefening | Kies een ondersteunde optionele service/afhankelijkheid na privébeoordeling van afhankelijkheden en afhandeling van snelheidslimieten; consolideer #1071/#1062 |
| R-toolchain | Lever R 4.x, CRAN-pakketten en een R Jupyter-kernel; voer negen R-notebooks uit en render alle negen Rmd-bronbestanden |
| Gegenereerde R HTML | Genereer opnieuw en voer de scan opnieuw uit; bewaar bewijs over toepasselijkheid van de scanner privé |
| Hoteldatasets | Verkrijg gegevens onder de bijbehorende voorwaarden, genereer vereiste gefilterde bestanden en voer vervolgens alle stappen van de hotelbeoordeling uit |
| Ontbrekende interne/bronverwijzingen | Beoordeling #1048, pas #de inlinecorrectie van 1057 toe en stel de resterende externe bronnen samen die in de appendix staan |
| Beoordelingsstructuur | Beslis of debuggen wordt beoordeeld; stem 25 genummerde lessen plus naschriften af op de presentatie van 26 beoordelingen; synchroniseer de gelokaliseerde quizbron op bewuste wijze |
| Release/PDF-tooling | Vervang de SLSA-placeholders voor onderwerpen door echte artefacten of verwijder het ongebruikte sjabloon; reproduceer de PDF-build in de hoofdmap/audit voordat je beweert dat deze wordt ondersteund |
| Samenvoegbeleid | Handhaaf het huidige verbod of schakel automatisch samenvoegen expliciet in via het normale beleid van de repository; omzeil het nooit |
| Volledigheid van inhoud | Voltooi een onafhankelijke beoordeling van/grafiektekst/en/beschikbaarheid van Python en R; structurele markeerscans en uitvoering certificeren niet elke uitleg |

### Voorgestelde CI, niet geïmplementeerd of samengevoegd

Stel een afzonderlijke PR voor/voor een wekelijkse kwalificatieworkflow op `pull_request` en een wekelijks schema, met standaard alleen-lezenmachtigingen, acties vastgezet op SHA, begrensde gelijktijdigheid/time-outs en geüpload bewijs van fouten. Deze moet de schone installatie van de quiz uitvoeren/tests/lint/build en controles van gegenereerde assets, linkcontroles, voltooide Python-uitwerkingen via nbconvert en R-notebooks/en Rmd in een geconfigureerde R 4.x-taak.

Classificeer placeholders in startbestanden afzonderlijk van voltooide uitwerkingen. Maak vereisten voor externe datasets expliciet en gebruik toegestane, gecachete fixtures of speciale taken met toegang tot gegevens; creëer nooit kunstmatig een geslaagd resultaat door mislukte codecellen over te slaan, waarschuwingen globaal te onderdrukken of stilzwijgend een andere dataset te gebruiken. Stel geen inloggegevens en afgeschermde datasets bloot bij uitvoering van fork-PR's. Deze overkoepelende workflow is alleen een voorstel; #1103 wijzigt twee bestaande workflows, niet deze voorgestelde controle.

## Appendix met bewijs en afhankelijkheden

Machineleesbaar bewijs is bewaard in privé-sessieartefacten: de inventaris bij aanvang, de resultaten van alle 51 notebooks/tijdsmetingen/logboeken, geëxtraheerde linkresultaten, uiteindelijke browserresultaten, runs van kandidaat-PR's, workflowhashcontroles, versies van afhankelijkheden/verouderde resultaten en geplaatste beoordelings-ID's. Ruwe JSON van beveiligingswaarschuwingen, privé-adviesnotities en gedownloade corpusgegevens zijn **niet** bij dit rapport gevoegd.

De hieronder gegenereerde secties tonen uitsluitend niet-gevoelig uitvoerings-/afhankelijkheids-/en linkbewijs. Een geblokkeerde of mislukte controle blijft bewust behouden en wordt niet vervangen door een samenvatting die de indruk van succes wekt.

<!-- GENERATED_EVIDENCE -->

### A. Inventaris van afhankelijkheden en versiebeleid

Python-imports hieronder zijn waar van toepassing gekoppeld aan distributies. Modules uit de standaardbibliotheek en modules die lokaal bij de repository horen, zijn apart vermeld; een lexicale inventaris van imports kan niet elke mogelijk dynamisch geladen afhankelijkheid vinden. Geïnstalleerde versies beschrijven de geïsoleerde beoordelingsomgeving, niet een universeel lockbestand dat aan de repository is toegevoegd.

De machineleesbare [inventaris van afhankelijkheden](../../REVIEW_DEPENDENCIES.json) bevat importgegevens per bronbestand/toewijzingen van R-pakketten, elk item in beide npm-lockbestanden (zonder inloggegevens voor het register/URL's), directe manifesten, requirements en de geïsoleerde validatieomgeving. SHA-256-waarden van lockbestanden koppelen die inventaris aan de onderzochte bestanden.

| Geïmporteerde hoofdmodule | Distributie / geïnstalleerde versie | Bronbestanden |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python-standaardbibliotheek | 1 |
| `collections` | Python-standaardbibliotheek | 5 |
| `common` | module in de repository | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python-standaardbibliotheek | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python-standaardbibliotheek | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python-standaardbibliotheek | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python-standaardbibliotheek | 2 |
| `random` | Python-standaardbibliotheek | 8 |
| `rlboard` | module in de repository | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python-standaardbibliotheek | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python-standaardbibliotheek | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python-standaardbibliotheek | 4 |
| `zipfile` | Python-standaardbibliotheek | 4 |

Het enige gevonden Python-requirementsbestand dat binnen de scope wordt bijgehouden, is `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, zonder vastgezette versies. Andere lessen vertrouwen op instructies/imports in plaats van een volledig gedeeld lockbestand.

**Directe inventaris van R-pakketten:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versies/en verouderingsstatus zijn niet gecontroleerd zonder R; transitieve pakketten die door deze metapakketten worden geïnstalleerd, zijn hier niet afzonderlijk vastgezet.

| npm-manifest | Directe afhankelijkheid | Opgegeven bereik |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Zowel de root- als quiz-lockbestanden zijn geïnventariseerd. Het PDF-manifest in de root vermeldt docsify-to-pdf 0.0.5; het register meldde eveneens 0.0.5 als nieuwste versie, wat niet bewijst dat de transitieve afhankelijkheidsgrafiek of PDF-uitvoering veilig is. De mislukte audit is nog niet opgelost.

| Quizafhankelijkheid gemeld door npm outdated | Huidig | Gewenst | Nieuwste in het register |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

De/Vue-compiler 3.6 RC en Vue I18n 12 alpha zijn niet overgenomen. Router 5 en ESLint 10 zijn aanvullende kandidaten voor een major-versie-upgrade; ze zijn niet stilzwijgend bijgewerkt en worden niet voorgesteld als getest door de Router 4 / ESLint 9-validatie. Aan alle bestaande opgegeven versiebereiken werd voldaan. Het enige geïnstalleerde Python-pakket dat als verouderd werd gemeld, was mpmath 1.3.0 in vergelijking met 1.4.1; de geïnstalleerde SymPy vereist `mpmath>=1.1.0,<1.4`, dus blind upgraden zou die beperking schenden.

**Verouderde/verwijderde interfaces nagebootst:** sklearn `multi_class`voor uurlijkse pandas-gegevens `H` en `as_matrix`voor NumPy `np.float`voor gemengde typen `corr`voor seaborn `FacetGrid(size=...)` en positionele `lineplot`voor TextBlob `translate`voor de resetcontracten van verouderde Gym/step/render. Er bestond geen `mean_squared_error(squared=...)` aanroep in de geïnspecteerde Engelstalige bronnen voor tijdreeksen, dus er is geen speculatieve vervanging aangebracht.

**Browserafhankelijkheden via/CDN:** Docsify 4.13.1 werd tijdens runtime waargenomen. De HTML-pagina over gerechten verwijst naar ONNX Runtime Web 1.9.0. De daadwerkelijke browserapplicatie laadde die runtime/model, wees een lege selectie af en gaf japanese terug voor sojasaus, in overeenstemming met native ONNX-inferentie. Deze rooktests bewijzen niet dat alle combinaties, nauwkeurigheid, CDN-integriteit of ondersteuning voor toekomstige browserversies in orde zijn.

### B. Uitvoeringslogboek van de oorspronkelijke notebooks

Dit zijn resultaten van de oorspronkelijke baseline, geen bijgewerkte totalen na afzonderlijke oplossingen. De duur is gemeten per notebookproces en betreft geen cumulatieve wandkloktijd.

| Notebook | Baselineresultaat | Seconden |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | mislukt | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | geblokkeerd-R-niet-beschikbaar | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | geslaagd | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | geslaagd | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | geblokkeerd-R-niet-beschikbaar | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | geslaagd | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | geslaagd | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | geblokkeerd-R-niet-beschikbaar | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | geslaagd | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | geslaagd | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | geblokkeerd-R-niet-beschikbaar | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | geslaagd | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | mislukt | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | geslaagd | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | geslaagd | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | geblokkeerd-R-niet-beschikbaar | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | geslaagd | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | geslaagd | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | geblokkeerd-R-niet-beschikbaar | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | mislukt | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | geslaagd | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | geblokkeerd-R-niet-beschikbaar | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | geslaagd | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | geslaagd | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | geslaagd | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | geslaagd | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | geblokkeerd-R-niet-beschikbaar | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | mislukt | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | geslaagd | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | geblokkeerd-R-niet-beschikbaar | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | mislukt | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | mislukt | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | mislukt | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | mislukt | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | mislukt | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | mislukt | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | mislukt | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | mislukt | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | mislukt | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | mislukt | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | geslaagd | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | mislukt | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | geslaagd | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | mislukt | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | mislukt | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | mislukt | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | mislukt | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | mislukt | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | mislukt | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | mislukt | 41.7 |
| `PyTorch_Fundamentals.ipynb` | geslaagd | 18.6 |

De negen Rmd-bronbestanden zijn ook geïnventariseerd, maar niet gerenderd. Ruwe fouten, waarschuwingen en uitgevoerde kopieën blijven privé. Sommige oorspronkelijke notebooks onderdrukken intern waarschuwingen, waardoor het vastleggen van waarschuwingen niet volledig is. Windows/Jupyter-meldingen over de eventloop en niet-fatale modelwaarschuwingen zijn niet ten onrechte aangemerkt als geslaagde oplossingen voor verouderde functies.

### C. Externe bestemmingen die 404 retourneren/410 bij de baseline

De HTTP-status is een momentopname en geen bewijs van permanente buitengebruikstelling. URL's worden als code weergegeven, zodat deze bewijsbijlage bekende ongeldige bestemmingen niet presenteert als aanbevolen leerkoppelingen. Elf buiten gebruik gestelde R-quizbestemmingen zijn vervangen in #1099; de resterende bestemmingen uit de baseline moeten nog worden gecureerd en opnieuw worden/gevalideerd.

| Status | Oorspronkelijke bestemming |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Vier ontbrekende interne verwijzingen waren de twee afbeeldingspaden van de regressie in het R-notebook (`../images/slope.png`, `../images/calculation.png`) en de ontbrekende `https://` op de janitor-URL in het R-notebook en de Rmd. #1048 behandelt deze en verwante paden uit eerdere lessen; deze is niet beschouwd als al samengevoegd.

### D. Reproduceerbare opdrachtfamilies en beperkingen

De bewaarde sessiescripts leggen de exacte argumenten en de voorbereiding van wegwerpkopieën vast. Hieronder staan opdrachtfamilies, geen bewering dat elke optionele aanroep is geslaagd.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

De bovenstaande quizopdrachten slaagden op de nieuwe graaf; de productietest van de assets slaagde tweemaal. De gedocumenteerde `/ml-test/` build met basispad en browserroute slaagden ook. Het oude, bevroren proxy-testharnas van PR-1089 is geen algemene test van Vite en werd niet voorgesteld als geslaagd voor de nieuwe applicatie.

Classificatie van kandidaten/versterkingsuitvoeringen gebruikten wegwerpkopieën. Installatieopdrachten werden uitgesloten om te voorkomen dat de gedeelde validatieomgeving werd gewijzigd; gemengde installatie/importcellen behielden hun imports. Trainingslussen zijn niet ingekort. De aanvankelijke Gym-fout door overgeslagen imports en de time-out van Q-learning met een korte tijdslimiet waren gecorrigeerde problemen met het budget van het testharnas/; de uiteindelijke resultaten van volledige runs zijn afzonderlijk vastgelegd en niet uitgewist.

De sentimentoplossing slaagde later voor alle zes cellen, nadat lokaal boek 1342 van Project Gutenberg uit het publieke domein was klaargezet en de NLTK- `punkt_tab` resource was geïnstalleerd. Deze lokale fixture is niet vastgelegd in de repository en staat los van een geslaagd verzoek aan een externe vertaaldienst, dat door een snelheidslimiet werd beperkt.

De npm audit op hoofdniveau mislukte; de R-rendering/kernelruns, containerbuild, volledige oplossingen voor hotelbeoordelingen en één geïntegreerde rerun van alle inhoud na de reparaties zijn nog niet voltooid. Door deze hiaten kan niet worden beweerd dat alles zonder problemen is verlopen of dat alle beveiligingsproblemen zijn verholpen.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->