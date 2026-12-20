# Gjennomgang av depotets tilstand

Gjennomgangsdato: **9. desember 2026**. Opprinnelig grunnlag: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Senere rettinger og kandidatvalideringer brukte de individuelt identifiserte grenene som beskrives nedenfor; dette er **ikke** én samlet, ren sertifisering etter retting av alle veiledningene.

Gjennomgangen fulgte `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, og `TROUBLESHOOTING.md`. Sparse checkout utelot genererte `translations/` og `translated_images/`. Rettelsene gjelder bare engelske kilder; genererte læreplanoversettelser må synkroniseres på nytt gjennom Co-op Translator. Eksisterende forfattere, takk, lisensiering og plassholdere for elevøvelser ble bevart.

## 1. Sammendrag

**Samlet tilstand: 5/10, foreløpig.** Dette er en vedlikeholders vurdering, ikke en statistisk kvalitetsmåling. Kjøring, teknisk nøyaktighet, lenker, sikkerhetsvalidering og vedlikeholdsautomatisering får hver en vurdering fra 1/2: vesentlige forbedringer er verifisert, men ingen av områdene er fullstendig avklart. Poengsummen må ikke tolkes som en godkjenning for utgivelse.

Den innledende kjørselsloggen inneholder **51 notatbøker: 20 besto, 22 feilet og 9 ble blokkert fordi R ikke var tilgjengelig**. Av 42 Python-notatbøker ble 20 fullført i første omgang; tomme øvelser er inkludert i disse råtallene. Målrettede nye kjøringer verifiserte senere reparerte løsninger, gjenopprettet startstruktur, reelle Flask-prediksjoner, ONNX-inferens, quiz-appen og Docsify-navigasjon. En tom startfil som består, er bare en parser-/røykprøve for kjøring, ikke en fullføring av leksjonen.

Ni målrettede rettings-PR-er ble åpnet. GitHub rapporterte senere at alle ni var flettet inn; disse flettingene skjedde utenfor flettingskommandoene i denne økten. Alle 25 åpne PR-er fra før fikk gjennomganger med kontroll av head-commit; to kjøregjennomganger ble oppdatert etter at de langvarige kjøringene var fullført. De sju opprinnelige sakene er fortsatt åpne, med vurderinger og utkast til kommentarer nedenfor.

### De 10 største gjenværende risikoene og beslutningene

1. **Evalueringslekkasje:** klassifiseringsdata oversamples før delingen i trenings-/og testsett i den opprinnelige kilden. #1069 er den vesentlige korrigeringen; den kombinerte Python-valideringen med #1070 besto, men den trenger fortsatt gjennomgang av en vedlikeholder.
2. **Ufullstendig kvalifisering på tvers av språk:** ni R-notatbøker og ni Rmd-kilder ble ikke kjørt/eller rendret. Kompatibilitet med R-pakker og HTML generert fra R kan ikke sertifiseres ut fra Python-kjøringer.
3. **Foreldede API-er for forsterkningslæring:** #Gymnasium-løsningen i 1087 kjører, men migreringen er fortsatt en eksisterende funksjonell PR som må gjennomgås. Én stokastisk kjøring ga en gjennomsnittlig belønning på 190,17; dette fastslo ikke at CartPole-v1 var løst.
4. **Uavklart sikkerhetsetterslep:** grunnlaget inneholdt 26 Dependabot-varsler og 60 varsler fra kodeanalyse. Lokale, rene revisjoner av utvalgte miljøer lukker ikke disse varslene eller fastslår sikkerhet for hele depotet.
5. **Generert R-HTML:** 57 varsler fra kodeanalyse gjelder generert R-HTML/fra leverandørinnhold. Generer på nytt med en støttet R-verktøykjede og kjør en ny skanning; ikke rediger medfølgende/minifiserte biblioteker for hånd.
6. **Eksterne dataforutsetninger:** Løsningene for hotellomtaler krever Kaggle-datasettet som hentes separat, samt avledede filer. Ingen forutsetninger om autentisering, lisensiering eller nedlasting av datasett ble omgått.
7. **ARIMA-semantikk:** timebasert/kompatibilitet for tensoren er reparert, men README-rettelsene av prognosehorisontens/akser i #1072 er fortsatt en separat gjennomgangsbeslutning. Ikke flett inn tabellen med ekstra mål i #1065.
8. **Gjenstående lenkeetterslep:** 29 unike eksterne mål ga først HTTP 404/410, og 32 kunne ikke verifiseres. Elleve utgåtte endepunkter for R-quizer ble erstattet, men hele lenkegjennomgangen ble ikke kjørt på nytt på én samlet, endelig revisjon.
9. **Ufullstendige automatiserte porter:** gjeldende byggarbeidsflyter kvalifiserer ikke alle Python-/og R-løsninger, dataforutsetninger og lenker i hver PR. Automatisk fletting i depotet er deaktivert; den ble ikke omgått.
10. **Sporbarhet for utgivelser bruker fortsatt malartefakter:** tilkoblingen for SLSA-utdata er reparert, men arbeidsflyten oppretter fortsatt plassholderartefakter. En vedlikeholder må velge faktiske utgivelsesobjekter eller avvikle den ubrukte malen.

### Miljø og dekning

| Område | Målt resultat |
|---|---|
| Python | Isolert Python 3.11.14-miljø; kjøring av kilden i midlertidige kopier |
| Testet kjernestakk | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Andre testede kjøretider | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` utilgjengelig; Dockers Linux-motor var utilgjengelig. Ingen påstand om bygg med R 4.x eller devcontainer |
| Quizintegritet | 52 engelske quiz-ID-er, 156 spørsmål, nøyaktig én svarnøkkel per spørsmål |
| Lenkeoversikt | 1 409 forekomster av uttrukne lenker; 570 unike eksterne URL-er: 509 fungerte, 29 ga HTTP 404/410, 32 blokkert/uverifisert; fire reelt manglende interne mål |
| Docsify | Versjon 4.13.1 ble rendret; sidepanelet på roten hadde 19 lenker; navigasjonen til leksjonen om regresjonsverktøy ble rendret med 15 lenker i sidepanelet og quiz-ID-er 9/10 |
| Innholdsgjennomgang | Målrettet teknisk gjennomgang av feil, API-er, evalueringsrekkefølge, prognosesemantikk og quizer; ikke en uttømmende, uavhengig verifisering av alle prosatekster, diagrammer eller forfatterangivelser |

Avhengighets-/importoversikten omfatter Python-hjelpefunksjoner og notatbokceller, manifestet for Python-krav, begge npm-manifestene,/låsefiler og R-bibliotekerklæringer. Tallene og de foreldede API-ene nedenfor er mer pålitelige enn en antakelse om at hver deklarerte avhengighet er separat låst til en bestemt versjon eller testet.

## 2. Resultater for hver leksjon

Tabellen skiller mellom en kjørt løsning og en startfil som inneholder øvelser. **R blokkert** betyr at verken R-notatboken eller den tilhørende Rmd-filen ble kvalifisert. **I/T** betyr at leksjonen ikke har en tilsvarende notatbok, ikke at prosateksten er sertifisert uavhengig.

Kolonnen for ødelagte lenker teller unike eksterne mål som ga HTTP 404/410 i det opprinnelige øyeblikksbildet innenfor leksjonens tre. Null utelukker ikke blokkerte forespørsler, innhold med soft-404, generiske lenker til quizforsiden eller manglende interne mål. Alle de 26 vurderte parene av engelske leksjons-README-er og quizzer ble reparert og kontrollert mot gjeldende titler i #1097.

| Leksjon | Kjøringer (Py/R) | Nøyaktighetsproblemer / begrensninger | Foreldede API-er | Ødelagte lenker, grunnlag | Tiltak |
|---|---|---|---|---:|---|
| 1. Introduksjon til maskinlæring | I/T / I/T | Tre quizbegreper trengte mer presis ordlyd; ingen påstand om at all maskinlæring simulerer en hjerne | Ingen fastslått i målrettet gjennomgang av prosatekst | 0 | #1104 endrer fire engelske quizstrenger |
| 2. Historien om maskinlæring | I/T / I/T | Ingen målrettet teknisk feil fastslått; historiske påstander ble ikke kildesjekket uttømmende | I/T | 0 | Quizlenker reparert; behold oppfølging av innholdsgjennomgangen |
| 3. Rettferdighet | I/T / I/T | Erstatninger for ressurser om ansvarlig KI ble uavhengig kontrollert og fungerte | Utløpte ressursmål | 0 | #1046 gjennomgått; automatisk fletting avvist av depotets retningslinjer |
| 4. Maskinlæringsteknikker | I/T / I/T | Ingen målrettet feil fastslått; dette er ikke en fullstendig nøyaktighetssertifisering | I/T | 0 | Quizlenker reparert |
| 5. Regresjonsverktøy | Løsningen besto; røykprøven for den gjenopprettede startfilen besto / R blokkert | En tom startfil må fortsatt være en øvelse, ikke en kopiert løsning | Ingen feil som blokkerer Python-løsningen | 1 | #1096 flettet inn; R-validering gjenstår |
| 6. Regresjonsdata | Python-startfilens/løsning besto / R blokkert | Ingen ny kjørefeil fastslått | Ingen blokkerende Python-API funnet | 0 | Oppretthold skillet mellom løsningsutdata og nybegynnerøvelse |
| 7. Lineær / polynomregresjon | Python besto / R blokkert | Foreslått erstatning i #1057 viser til en del om log-transformasjon | Ressurslenke, ikke modell-API | 3 | Forslag til innebygd polynomanker lagt ut; #1048 dekker flere R-lenker/bilder |
| 8. Logistisk regresjon | Python besto / R blokkert | Ingen ny kjørefeil fastslått | Fjernet mål for pandas-dokumentasjon trenger en korrekt tilpasset erstatning | 1 | Bevar modellsemantikken; fullfør kvalifisering av R-/lenker |
| 9. UFO-nettapp | Løsningen besto; røykprøven for startfilen besto / I/T | Tester for reell prediksjon/og funksjonsrekkefølge besto etter validering/av oppsettrettinger; ingen påstand om nøyaktighet | Advarsler står igjen i den uendrede treningsnotatboken | 0 | #1096 og #1100 flettet inn |
| 10. Introduksjon til klassifisering | Løsningen besto; ble også kjørt på nytt med kandidatrettinger / R blokkert | SMOTE må brukes etter deling av de opprinnelige dataene; gammel balansert CSV må genereres på nytt | Korrigering av evalueringsrekkefølge, ikke bare syntaks | 2 | #1069 gjennomgått; fire kombinerte Python-kjøringer av løsningen besto |
| 11. Første klassifikatorer | Grunnversjonen feilet; kandidatløsningen besto / R blokkert | Behold den eksplisitte hensikten med OvR, samtidig som det foreldede argumentet fjernes | Fjernet `multi_class` | 3 | #1070 + #Kombinert kjøring med 1069 besto; ikke uavhengig CI på PR-ens head-commit |
| 12. Flere klassifikatorer | Løsningen besto; ny kjøring av kandidaten besto / R blokkert | Arver problemet med/evalueringsrekkefølgen for klassifiseringsdata | Ingen separat blokkerende API fastslått | 2 | #1069; R og kildelenker må fortsatt kvalifiseres |
| 13. Anvendt klassifisering | Løsningen besto; både innebygd ONNX-inferens og inferens i nettleser besto / I/T | Samme bekymring for datalekkasje; røykprøve av inferens er ikke validering av nøyaktighet | Eksisterende CDN-kjøretid i nettleseren lastet også inn modellen | 0 | #1069 gjennomgått; soyasausvektoren ga resultat `japanese` i begge kjøretidene |
| 14. Visualisering av klyngedannelse | Grunnversjonen feilet; den reparerte, fullstendige løsningen besto / R blokkert | Avgrens korrelasjonen til numeriske egenskaper | `corr` blandede typer; seaborn `FacetGrid(size=...)` | 3 | #1098 flettet inn; numeriske/invarianter for plottet besto |
| 15. K-means | Grunnversjonen feilet; den reparerte, fullstendige løsningen besto / R blokkert | Testernotatboken klassifiserer feilaktig et kontinuerlig mål; med hensikt ikke redesignet | Posisjonell seaborn `lineplot`; celle med prosatekst merket som Python | 2 | #1098 flettet inn; kontroller av knekkpunkt/og klynger besto; testeren trenger en modelleringsbeslutning |
| 16. Introduksjon til NLP | I/T / I/T | NLTK-ressurser må installeres i tillegg til Python-pakkene | Korpus-/ressursforutsetninger | 0 | Ikke behandle pakkeinstallasjon som korpusinstallasjon |
| 17. NLP-oppgaver | I/T / I/T | Ingen målrettet kjørepåstand for eksempler som bare består av prosatekst | Utløpt eksternt korpus-/ressursmål | 1 | Finn en egnet erstatning for ressursen |
| 18. Oversettelse / av sentiment | Grunnversjonen manglet lokal tekst; alle seks løsningscellene besto senere med nødvendige forutsetninger / I/T | Bok i det offentlige domene + `punkt_tab` påkrevd; oversettelsestjenesten som ble brukt som erstatning, svarte med hastighetsbegrensning | Fjernet `TextBlob.translate()` i prosateksten | 0 | #1071/#1062 gjennomgått; godkjenning av avhengigheten er ikke avklart privat |
| 19. Hotellomtaler 1 | Røykprøven for startfilen besto; løsningen ble blokkert av en forutsetning / I/T | Kaggle-datasett kreves; full løsning ikke kvalifisert | Ingen konklusjon om API-er utover datablokkeringen | 0 | #1096 flettet inn; skaff et tillatt datasett og kjør på nytt |
| 20. Hotellomtaler 2 | Røykprøven for startfilen besto; tre løsninger ble blokkert av forutsetninger / I/T | Kilde-/filtrerte hotellopplysninger kreves; nøyaktigheten til utdataene er ubekreftet | Ingen konklusjon om API-er utover datablokkeringen | 0 | #1096 flettet inn; kjør alle stadier etter tillatt dataklargjøring |
| 21. Introduksjon til tidsserier | Grunnversjonen feilet; den fullstendige reparerte løsningen besto på 46,25 s / I/T | Det ble verifisert at de nøyaktig 26 304 radene i inndataene ble bevart | Timefrekvens med store bokstaver | 0 | #1101 flettet inn; alle kopier av hjelpefunksjonen dekket |
| 22. ARIMA | Grunnversjonen feilet; den fullstendige kompatibilitetsløsningen besto på 581,67 s / I/T | Horisont-/tekst/problem med akser gjenstår separat; rapportert MAPE gjelder bare denne kjøringen | `H` frekvens, fjernet `as_matrix` | 0 | #1101 flettet inn; #1072 gjennomgått, #1065 ba om endringer |
| 23. SVR | Grunnversjonen feilet; løsningen besto på 45,81 s / I/T | Notatboken stopper med hensikt ved `x_train, y_train = None`; dette er ikke en feil i en fullført løsning | Fjernet `as_matrix`, timebaserte standardverdier | 0 | #1101 flettet inn; advarsel om funksjonsnavn gjenstår |
| 24. Q-learning | Grunnversjonen feilet; begge kandidatløsningene besto / I/T | Hovedoppgaven tok 78,5 s, oppgaven tok 156,9 s; stokastisk kjøretid og utdata er ingen deterministiske garantier | Fjernet `np.float`; innrykk i README | 0 | #1088 gjennomgått med dokumentasjon fra den siste fullstendige kjøringen |
| 25. Gym | Grunnversjonen feilet; den fullstendige kandidatløsningen besto på 1 207,9 s / I/T | 100 000 treningsepisoder; gjennomsnittlig evalueringsbelønning 190,17/100 episoder, ikke en påstand om at oppgaven er løst | Gym til Gymnasium; tilbakestillings-/trinn-/og renderings-API-er | 1 | #1087 gjennomgått; slå sammen #1082; brukergrensesnitt for skrivebord ikke kontrollert |
| 26. Virkelige anvendelser | I/T / I/T | Ingen målrettet teknisk feil fastslått | Utløpte distribusjons-/og segmenteringsressurser | 2 | Quizlenker reparert; kuratering av ressurser gjenstår |
| Ekstra etterord om feilsøking | I/T / I/T | Ingen definert engelsk quiz-par; ikke finn på eller gjenbruk uvedkommende vurderings-ID-er | I/T | 0 | Læreplaneieren må avgjøre om etterordet skal være en vurdert leksjon eller et ikke-vurdert tillegg |
| Tillegg: Grunnleggende PyTorch | Hele notatboken ble kjørt på 18,6 s / N/A | Kjøring er ikke en fullstendig pedagogisk/innholdsgodkjenning | Ingen blokkerende API-er i testet PyTorch | Se rotoversikten | Holdes atskilt fra de 26 vurderingene i klassisk maskinlæring |

Alle de 27 leksjonenes/README-filer for etterord hadde markører for oppgaver,/utfordringer/gjennomgang eller kunnskapstester. Denne strukturelle kontrollen beviser ikke kvaliteten eller fullstendigheten til hver øvelse. Navigasjonen på rotnivå viser 25 nummererte leksjoner og to etterord, mens repositoriet beskriver 26 vurderte leksjoner; gjør denne presentasjonen tydeligere uten å endre forfatterkrediteringer eller dikte opp vurderinger.

### Applikasjonskontroller

Flask-reparasjonen har ti målrettede tester som bruker en modell trent fra den faktiske løsningsnotatboken i et midlertidig datatre. De dekker gyldige/omordnede/desimale funksjoner, nøyaktig kardinalitet, manglende/ekstra/dupliserte/ikke-numeriske/ikke-endelige/verdier utenfor gyldig område, inklusive grenser, modellplassering fra en fremmed arbeidskatalog, veiledning når modellen mangler og direkte oppstart uten feilsøkingsmodus. Den gamle, versjonskontrollerte pickle-filen ble ikke erstattet eller presentert som en portabel modell.

ONNX-modellen for anvendt klassifisering ble lastet inn med ONNX Runtime 1.32.0 og returnerte `thai` for et smoke-testinndata med nullvektor av typen float32 og formen `(1, 380)`. Den faktiske nettleserapplikasjonen lastet også inn CDN-kjøretiden sin/modell: valg av soyasaus ga `japanese`, i samsvar med opprinnelig inferens med funksjon 327 satt. Tomt valg ga forventet valideringsmelding, uten registrerte inferensfeil. Dette er kontroller av lasting,/inndata,/utdata og brukergrensesnitt, ikke validering av nøyaktighet eller alle kombinasjoner av inndata.

## 3. Sortering av saker

Alle de sju åpne sakene ble hentet med `gh issue list --state open --limit 500` samt strukturerte felt. Alle sju er gyldige med det relevante opprinnelige utgangspunktet; ingen ble i stillhet lukket som foreldet eller merket som løst bare fordi det finnes en mulig PR.

Kommentarene nedenfor er utkast, ikke publiserte sakskommentarer. Etiketter er anbefalinger, ikke påstander om at etikettene er lagt til. Ingen sårbarhetsinformasjon hører hjemme i disse offentlige sakskommentarene.

| # | Tittel | Kategori | Reproduserbarhet / status | Anbefalt tiltak |
|---|---|---|---|---|
| #1084 | Lenken til oppgavedatasettet er død (Poetic license / Emily Dickinson) | Ødelagt lenke / datakrav | Gyldig; PoetryDB-erstatningsendepunktet returnerte 446 diktoppføringer, og lokal sentimenttest besto | Lenke #1085; gjennomgang av vedlikeholder, lukk deretter når den er slått sammen/bekreftet |
| #1081 | 8-Reinforcement/2-Gym Out of Date | Feil / avhengighet | Gyldig feil med eldre API; #kandidat 1087 kjører fullstendig | Slå sammen #1087/#1082; ikke slå sammen migreringen automatisk |
| #1063 | 7-TimeSeries/2-ARIMA Bugs | Innhold / prognosenøyaktighet | Gyldig horisont/plottproblem, uavhengig av reparert pandas-kompatibilitet | Gjennomgå #1072; foretrekk framfor #1065; hold åpen til den semantiske løsningen er verifisert |
| #1061 | translate-funksjonen finnes ikke i textblob | Feil / fjernet API | Gyldig med gjeldende TextBlob; foreslått erstatning ble begrenset av hastighetsgrensen | Slå sammen #1071/#1062; beslutningen om avhengighet forblir privat |
| #1059 | multi_class brukt i veiledningen, foreldet i sklearn 1.5 | Feil / fjernet API | Gjeldende løsning feilet; kandidat med eksplisitt OvR besto | Gjennomgå #1070 med #1069; foretrekk framfor #1060 |
| #1056 | Lenken til polynomregresjonseksempelet er utdatert | Ødelagt lenke | Gyldig; foreslått ny side fungerer, men undersiden er feil | Bruk det innebygde forslaget på #1057; egnet liten dokumentasjonsoppgave, har allerede en aktiv PR |
| #1055 | SMOTE før train_test_split forurenser evalueringen | Innhold / evalueringskorrekthet | Gyldig; syntetiske prøver må ikke inngå i testfordelingen | Gjennomgå #1069, generer data på nytt og gjennomgå måltallene; ikke en god førstesak for en modelleringsendring |

**Utkast til #1084:** «Takk for at du rapporterte dette. Lenken til oppgavens tekstkorpus må erstattes. Jeg kontrollerte PoetryDB-endepunktet foreslått i #1085: JSON-dataene viser titler og diktlinjer, og eksempelet med sentimentanalyse i den lagrede filen/med TextBlob kjører. Vennligst gjennomgå denne avgrensede erstatningen; saken bør forbli åpen til oppgaveoppdateringen er slått sammen og bekreftet.»

**Utkast til #1081:** «Bekreftet med gjeldende avhengigheter. Hele løsningen i #1087 kjører nå med Gymnasium, inkludert 100 000 treningsepisoder og GIF-utdata i et miljø uten grafisk grensesnitt. Dette bekrefter kjøring, ikke en løst-oppgave-skår eller visning på skrivebordet. Vennligst slå sammen de overlappende #1082-endringene, og lukk denne først etter at migreringen er gjennomgått og slått sammen.»

**Utkast til #1063:** «Bekreftet. Kompatibilitetsreparasjonene i #1101 løser ikke i seg selv semantikken for prognosemålet og plotting i README-filen. #1072 tar for seg disse bekymringene; #1065 legger i stedet til et ekstra mål for en horisont på tre trinn. Vennligst verifiser horisontene 1 og 3, og sørg for at README-filen samsvarer med løsningen før du lukker denne.»

**Utkast til #1061:** «Bekreftet: gjeldende TextBlob eksponerer ikke lenger translate(). #1071 tilbyr en separat oversettelsesavhengighet, mens #1062 gjør det gamle kallet ikke-kjørbart. Forespørselen til erstatningstjenesten ble begrenset av hastighetsgrensen under gjennomgangen, så den rapporteres ikke som fullt kvalifisert. Vennligst avklar en støttet tilnærming til den valgfrie tjenesten før saken lukkes.»

**Utkast til #1059:** «Bekreftet i gjeldende scikit-learn-miljø. Med #1070 og den separate korrigeringen av evalueringsrekkefølgen i #1069 brukt sammen, kjører alle fire Python-klassifiseringsløsningene. Dette bygger på kjøring av den kombinerte oppdateringen, ikke CI for hver enkelt PR-branch. Vennligst gjennomgå den eksplisitte OneVsRestClassifier-endringen i stedet for å beholde det foreldede hovedkallet.»

**Utkast til #1056:** «Bekreftet. Den foreslåtte erstatningssiden i #1057 finnes, men avsnittet den viser til, handler om logaritmisk transformasjon i stedet for polynomeksempler. Et innebygd forslag peker nå på den gjeldende delen om eksempler på polynomregresjon. Vennligst bruk denne målrettede korrigeringen, og la genererte oversettelser synkroniseres på nytt fra engelsk.»

**Utkast til #1055:** «Bekreftet. Å dele opp etter resampling svekker evalueringsfordelingen. #1069 flytter resampling til treningsdataene; alle de fire Python-løsningsnotatbøkene kjører med denne og #1070. Vennligst generer den opprinnelige, ubalanserte, rensede CSV-filen på nytt i stedet for å bruke et tidligere balansert resultat, og gjennomgå måltallene fra holdt-av-dataene før du lukker saken.»

## 4. Gjennomgang av pull-forespørsler

Den opprinnelige oversikten brukte `gh pr list --state open --limit 200`. Alle de 25 eksisterende PR-ene ble gjennomgått med hensyn til omfang, head-revisjon, kontroller, CLA, konflikter,/sammenslåingsstatus, genererte oversettelser og alder. Gjennomganger ble publisert først etter at det var bekreftet at PR-en fortsatt var åpen på den undersøkte head-revisjonen; den feilaktige polynomlenken fikk et faktisk innebygd GitHub-forslag.

CI-kolonnen nedenfor viser kontrollene GitHub rapporterte i det registrerte øyeblikksbildet. En bestått CLA- eller CodeQL-kontroll er ikke det samme som kjøring av en notatbok. De opprinnelige sammenslåingsmetadataene viste at PR-ene kunne slås sammen, men var blokkert av/krav om gjennomgang; senere svar fra lister viste noen ganger `UNKNOWN`, noe som ikke er bevis for at en konflikt eller gjennomgangsblokkering er borte.

Alder og inaktivitet er forskjeller i kalenderdager i UTC fram til 9. desember 2026, basert på opprettelses-/og oppdateringstidspunkter registrert før disse gjennomgangene ble publisert. Dette er ikke mål på forløpte timer eller grunn til automatisk å lukke en ellers gyldig rettelse.

<!-- PR_TABLE -->

| # | Tittel | Alder / inaktive dager | CI-øyeblikksbilde | Risiko | Beslutning / faktisk gjennomgang |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Fiks np.float og innrykksfeil i 1-QLearning | 8 / 8 | lisens/cla: SUCCESS | Funksjonell endring i leksjonen | Hele kandidaten besto; menneskelig gjennomgang; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrer 2-Gym-leksjonen fra eldre Gym til Gymnasium | 8 / 8 | lisens/cla: SUCCESS | Funksjonell migrering; ikke-deterministisk læring | Hele kandidaten besto; slå sammen #1082; menneskelig gjennomgang; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Fiks lasting av timedata med pandas 3 | 8 / 8 | lisens/cla: SUCCESS | Delvis kompatibilitetsdekning | Anbefal lukking; erstattet av sammenslått #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Gjenopprett et nedlastbart poesikorpus for NLP-oppgaven om sentimentanalyse | 13 / 13 | lisens/cla: SUCCESS | Liten endring i dokumentasjon av dataressurser | Endepunkt/lokal sentimentanalyse kontrollert; beslutning fra vedlikeholder; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Oppdatering av clustering-README-kode | 19 / 19 | lisens/cla: SUCCESS | Blandet arbeidsflytomfang; ugyldig notatbok | Endringer etterspurt; del opp/fjern erstattede endringer; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrer Gym-eksemplene til Gymnasium | 31 / 18 | lisens/cla: QUEUED | Overlappende funksjonell migrering | Slå sammen med #1087; egen head ikke kjørt; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | chore(i18n): synkroniser oversettelser med de nyeste kildeendringene | 33 / 32 | Analyser (handlinger): SUCCESS; analyser (javascript-typescript): SUCCESS; analyser (python): SUCCESS; lisens/cla: QUEUED; CodeQL: SUCCESS | Genererte oversettelser; utenfor redigeringsomfanget | Gjennomgang av oversettelsesansvarlig; ingen automatisk sammenslåing; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Korriger ARIMA-prognosemål og plottakser | 33 / 0 | Analyser (handlinger): SUCCESS; analyser (javascript-typescript): SUCCESS; analyser (python): SUCCESS; CodeQL: SUCCESS; lisens/cla: SUCCESS | Prognosenøyaktighet | Foreslått horisont/validering av plott; menneskelig gjennomgang; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Erstatt fjernet TextBlob-API for oversettelse | 33 / 0 | Analyser (handlinger): SUCCESS; analyser (javascript-typescript): SUCCESS; analyser (python): SUCCESS; CodeQL: SUCCESS; lisens/cla: SUCCESS | Ny tjeneste/avhengighet; hastighetsbegrensning under kjøring | Foreslåtte endringer; privat avhengighetsbeslutning avventes; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Erstatt foreldet LogisticRegression-parameter multi_class parameter | 33 / 0 | Analyser (handlinger): SUCCESS; analyser (javascript-typescript): SUCCESS; analyser (python): SUCCESS; CodeQL: SUCCESS; lisens/cla: SUCCESS | Fjernet API; bevar OvR-semantikken | Kombinerte Python-kjøringer besto; menneskelig gjennomgang; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Bruk SMOTE først etter at trenings- og testdata er delt | 33 / 0 | Analyser (handlinger): SUCCESS; analyser (javascript-typescript): SUCCESS; analyser (python): SUCCESS; CodeQL: SUCCESS; lisens/cla: SUCCESS | Datatap til evalueringen / måltall | Kombinerte Python-kjøringer besto; menneskelig/gjennomgang; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Fiks ARIMA-leksjonens resultattabell og plotting | 33 / 33 | lisens/cla: SUCCESS | Feil fjerde mål | Endringer etterspurt; foretrekk #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Fiks TextBlob-eksempelet med translate i 3-Translation-Sentiment | 35 / 33 | lisens/cla: SUCCESS | Øvelsen kan fortsatt ikke kjøres | Slå sammen med støttet tilnærming i #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Fiks: multi_class foreldet parameter-feil | 38 / 32 | lisens/cla: SUCCESS | Foreldet hovedkall beholdt | Endringer etterspurt; foretrekk #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Fiks ødelagt lenke til polynomregresjonseksemplene (#1056) | 41 / 33 | lisens/cla: SUCCESS | Feil mål for undersiden | Endringer etterspurt; innebygd erstatning publisert; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | lisens/cla: QUEUED | Uintegrert, urelatert rotprosjekt | Anbefal lukking eller et separat, avgrenset forslag; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Fiks tom notatbok ved å gjenopprette gyldig JSON-struktur (#1010) | 62 / 33 | lisens/cla: QUEUED | Fungerende løsning erstatter studentøvelsen | Anbefal lukking; erstattet av #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Fiks ødelagte bildebaneadresser og lenker i R-løsningsnotatbøker | 63 / 33 | lisens/cla: SUCCESS | Dokumentasjonslenker i R-kildefiler | Foreslått rebase; R-gjengivelse utilgjengelig; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Pek lenken til STAT 501-eksemplene på polynomregresjon mot den gjeldende siden | 72 / 33 | lisens/cla: SUCCESS | Genererte oversettelser; feil underseksjon | Endringer etterspurt; slå sammen den engelske rettelsen; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Erstatt utgått Microsoft Responsible AI-lenke | 72 / 26 | lisens/cla: SUCCESS | Triviell endring av ressurslenke | Vernet automatisk sammenslåing ble avvist; beslutning fra vedlikeholder; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | fiks foreldet pandas- as_matrix bruk | 88 / 33 | lisens/cla: SUCCESS | Delvis/duplisert hjelpefunksjonsendring | Anbefal lukking; erstattet av #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Legg til hurtigstart for GitHub Codespaces og veikart for læreplanløp i README | 88 / 33 | lisens/cla: SUCCESS | Omfattende oppsett/tillegg til veikart | Foreslått oppdeling/avklaring av krav; gjennomgang av ansvarlig; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | rett(docs): oppdater tekstformateringen i 2-Regression-verktøynotatblokken | 90 / 33 | lisens/cla: QUEUED | Arbeidet eksempel erstatter startmalen | Anbefaler å lukke; erstattet av #1096; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Erstatt as_matrix() med to_numpy() for matriser | 121 / 33 | lisens/cla: SUCCESS | Duplisert endring av sentral hjelpefunksjon | Anbefaler å lukke; erstattet av #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Erstatt as_matrix() med to_numpy() for kompatibilitet | 121 / 33 | lisens/cla: SUCCESS | Bare én lokal hjelpefunksjon | Anbefaler å lukke; erstattet av #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Flettingshandlinger

Det eneste forsøket på fletting var avgrenset `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, etter kontroll av det begrensede omfanget og målene for erstatning. GitHub avviste det fordi automatisk fletting ikke er aktivert for dette repositoriet. Ingen umiddelbar fletting, alternativt flette-API, tvungen push eller omgåelse av beskyttelse fulgte.

Ingen migrering av hovedversjon, arbeidsflytendring, generert oversettelses-PR eller vesentlig modelleringsendring ble automatisk flettet i denne økten. GitHub rapporterte senere flettinger av nylig åpnede feilrettings-PR-er; gjeldende status er oppført nedenfor uten at disse eksterne flettehandlingene tilskrives denne gjennomgangen.

## 5. Sikkerhetsfunn og begrensninger

Sensitive skanneroppføringer og undersøkelser av relevans ble oppbevart i private øktartefakter. Ingen sårbarhetsdetaljer ble lagt ut i offentlige saker. Det private triageutkastet rettet mot MSRC er **ikke** et innsendt sikkerhetsvarsel, og det hevder ikke at skannerfunn er bekreftet som utnyttbare sårbarheter.

Utgangspunktet hadde **26 åpne Dependabot-varsler** (3 kritiske, 8 høye, 13 middels, 2 lave), **60 åpne kodeanalysevarsler** (43 høye, 17 middels), og ingen oppføringer fra hemmelighetsskanning i det registrerte API-svaret. Antall fra ulike skannere overlapper og må ikke summeres til et antall unike utnyttbare sårbarheter. Et tomt svar fra hemmelighetsskanning beviser ikke at historikken er fri for hemmeligheter.

| Alvorlighetsgrad | Område | Funn / bevisstatus | Rettelse eller neste handling | PR |
|---|---|---|---|---|
| KRITISK / HØY / MIDDELS / LAV, tildelt av skanner | Avhengighetsvarsler | 26 varsler ved utgangspunktet; omfanget av påvirkningen på hele repositoriet og om varsler er lukket, er ikke fastslått | Skann de flettede avhengighetsgrafene på nytt; triager de gjenværende manifestspesifikke varslene privat | #1102 erstatter quiz-grafen, ikke alle avhengighetene i repositoriet |
| HØY / MIDDELS, tildelt av skanner | Kodeanalyse | 60 varsler ved utgangspunktet; 57 gjelder generert R-HTML/leverandørinnhold | Generer på nytt med en støttet R-verktøykjede og skann på nytt; vurder de gjenværende førstepartsoppføringene privat | Ingen generell avvisning eller manuell oppdatering av minifisert bibliotek |
| Funn fra avhengighetsrevisjon, ikke en påstand om utnyttelse | npm-graf for quiz | Opprinnelig revisjon: 41 funn; ny låst graf: ingen rapportert | Ren installasjon, bygging, linting, fokuserte tester og full nettlesergjennomgang bestått | #1102 |
| HERDING med lav alvorlighetsgrad | Omfang for eksisterende arbeidsflyttoken | Lås/SLSA-byggingen manglet eksplisitte minimumsomfang | issue-lock-jobben begrenset til skriving av saker; standardtilgang for bygging satt til skrivebeskyttet; eksisterende omfang for proveniens beholdt | #1103 |
| KORREKTHET med lav alvorlighetsgrad / integritet | Utdata fra proveniensarbeidsflyt | Hash-trinnet sendte ut en annen nøkkel enn den jobbutdatakonsumenten forventet | Koble til den utsendte `digests` nøkkelen og bekreft de faktiske filhashene | #1103; faktiske utgivelsesobjekter krever fortsatt en avgjørelse |
| Herding; ingen ekstern utnyttelse fastslått | Lokal Flask-veiledning | Inndata/oppsett/feilsøkingsatferden var skjør; bare innlasting av betrodde lokale modeller ble observert | Navngitte, endelige/områdekontrollerte funksjoner, eksplisitte feil, deterministisk modellbane og oppstart uten feilsøkingsmodus | #1100 |
| Ubekreftet relevans | Valgfri avhengighet kun for validering | Et ubegrenset intervall i et historisk sikkerhetsvarsel ga et ekstra treff; skadevirkning fra senere versjoner ble ikke fastslått | Tillegget ble fjernet uten å undertrykke sikkerhetsvarselet; gjenopprettet miljørevisjon rapporterer null; privat oppfølging beholdt | Denne gjennomgangen la ikke til noen ny avhengighet fra dette forsøket |
| Uverifisert | PDF-verktøy i rotkatalogen | npm audit i rotkatalogen mislyktes med «must provide string spec» både via registeret som var konfigurert og direkte forsøk mot registeret | Reparer/reproduser revisjonen/av verktøygrafen separat; dette er ikke et rent resultat | Oppfølging fra vedlikeholder |

Alle fem undersøkte, gjeldende arbeidsflytene brukte allerede referanser til handlinger med commit-SHA. Ingen `pull_request_target` bruk eller direkte interpolering av et ubetrodd hendelsesuttrykk i shell-kommandoer ble fastslått i den avgrensede kildegjennomgangen. Dette er ingen omfattende garanti for framtidige arbeidsflytendringer eller interne detaljer i tredjepartshandlinger.

Den endelige, isolerte miljørapporten `pip-audit` rapporterer null kjente sårbarheter **etter at den valgfrie avhengigheten, som bare brukes til validering, ble fjernet**. Dette beviser ikke at tidligere kjøringer var trygge, fastslår ikke artefaktenes proveniens, reviderer ikke alle mulige installasjoner for lærende og erstatter ikke triage av GitHub-varsler. Opprett nye, midlertidige valideringsmiljøer før videre arbeid med ubetrodde avhengigheter.

### Sammendragsformat for sikkerhetsgjennomgang

Observasjonen om herding nedenfor er bekreftet og har lav alvorlighetsgrad; den er ikke en nyoppdaget, påvist utnyttbar sårbarhet. Skannerbaserte oppføringer holdes atskilt fra denne kildekodeobservasjonen.

| # | Alvorlighetsgrad | Fil | Linjer | Sårbarhet | Konfidens |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ LAV | `.github/workflows/lock.yml` | 10–11, omfang begrenset | Manglet eksplisitt minimumsomfang for token; rettet | 10/10 for konfigurasjonsobservasjon |

Vedlikeholderen valgte «Fix all issues» under gjennomgangen. De avgrensede rettingene ovenfor ble implementert; uavklart relevans for skannerfunn, regenerering av R og miljøkvalifisering står fortsatt uttrykkelig åpne, i stedet for å bli framstilt som rettede sårbarheter.

## 6. Rettings-PR-er åpnet

Hver retting bruker en egen gren/mal og beholder repositoriets fullstendige oversettelses-PR-mal med N/A-kontekst. Den engelske quiz-kilden under `quiz-app/src/assets/translations/en.json` er ikke en generert rotoversettelse. Kilde­filer for quiz på andre språk enn engelsk ble ikke redigert.

Statusene nedenfor er øyeblikksbilder av gjeldende tilstand, ikke løfter om framtidig status. Fullstendige bevis og gjenværende begrensninger finnes i beskrivelsen av hver PR; rapporten bør oppdateres i stedet for at alle senere endringer i repositoriet stilltiende behandles som en del av denne gjennomgangen.

<!-- FIX_PR_TABLE -->

| PR | Tema | Gjeldende status | Validering |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Gjenopprett fire gyldige, tomme startnotatbøker | FLETTET | Fire nbformat-/lenke-/nbconvert-røykprøver |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Koble sammen 26 engelske quiz-par i README | FLETTET | 52 aktive titler/ID-er; nøyaktig tillatelsesliste for innhold |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kompatibilitet for pandas/og seaborn i klyngedannelse | FLETTET | To fullstendige løsninger pluss plotte-/klyngeinvarianter |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Reparer gamle quiz-lenker i engelske R-kildefiler | FLETTET | 14 filer / 22 erstatninger; 11 aktive endepunkttitler |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Prediksjonsinndata og lokalt oppsett for Flask | FLETTET | 10 regresjonstester med faktiske modeller |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Hjelpefunksjon for tidsserier/kompatibilitet for innlaster | FLETTET | Fem hjelpefunksjoner, tre fokuserte tester, tre fullstendige løsninger |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Vue-/kjøretid for quiz/samsvar mellom bygg | FLETTET | Ren installasjon, revisjon, tester/linting/bygging og full DOM-gjennomgang |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Omfang for arbeidsflyter og proveniensutdata | FLETTET | Faktisk Bash-hash-pipeline og YAML-/pinneinvarianter |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Nøyaktighet i innledende engelske quizer | FLETTET | Bare fire strenger; quizintegritet/linting/bygging |

Viktige resultatkontroller:

- Fire tomme startfiler på null byte ble gyldige, tomme notatbøker i format 4. Alle fire bestod røykprøver med nbformat og nbconvert; ingen ferdige løsninger eller eksterne datasett ble kopiert inn i øvelsene.
- Alle 52 vurderte engelske quiz-endepunkter i README returnerte HTTP 200 **og forventet quiz-H1**, ikke bare en SPA-reservevisning. Oppfølgingen av R-kilden rettet 22 erstatninger i 14 filer og kontrollerte alle 11 unike endepunkttitlene; den hevdet ikke at R-kjøring var utført.
- Begge klyngeløsningene ble kjørt etter rettinger for numerisk korrelasjon, moderne seaborn og celletyper. Ti ikke-økende albueverdier og fullstendig tildeling til tre klynger ble kontrollert.
- Alle de fem innlastingshjelpefunksjonene for tidsserier/beholdt eksakte timeverdier og tensorinvarianter, også for flere prediksjonshorisonter. De tre fullstendige løsningene bestod; eksisterende begrensninger for filtrering av advarsler om funksjonsnavn/og kovarians er dokumentert i/; begrensningene for advarselsfiltrering er dokumentert i #1101.
- Den endelige DOM-gjennomgangen av quizene i produksjon fullførte alle 52 engelske quizer, 156 klikk på riktige svar, 52 kontroller av tilbakemelding for feil svar, én quiz på hvert av sju språk, rutetilbakestillinger, direkte initialisering av fransk språkvalg, reserveverdier for arvede språknøkler og visning av ukjent rute. Distribusjon i en undermappe viste også fransk innhold med riktig ruter-/og ressursbane.
- Den senere rettingen av nøyaktigheten i quizene, som omfattet fire strenger, bestod integritetstester, linting og bygging. Den foregående nettlesergjennomgangen av 52 quizer må ikke feilaktig framstilles som om den ble kjørt etter disse senere tekstendringene.

## 7. Avgjørelser og oppfølging for menneskelige vedlikeholdere

Denne gjennomgangen lukket ikke saker stilltiende, slettet ikke andre bidragsyteres grener eller endret forfatterskap/eller lisensiering, og redigerte ikke genererte oversettelser manuelt. De gjenværende punktene er reelle begrensninger for validering/og ansvar, ikke påstander om at en manglende forutsetning nødvendigvis er en kodefeil.

Neste kvalifisering bør bruke én samlet revisjon etter at de gjennomgåtte rettingene er flettet inn. Ikke beregn en ny totalsum der alt er godkjent ved å legge sammen kjøringer fra ulike grener, miljøer, datasett og kjøringsregler.

| Avgjørelse / arbeid | Påkrevd resultat |
|---|---|
| Klassifiseringsmodellering | Gjennomgå #1069/#1070 samlet, generer ubalansert kilde-CSV på nytt, kjør Python og R på nytt, og vurder måleverdier på tilbakeholdte data |
| ARIMA-semantikk | Gjennomgå #1072 etter #1101; test horisontene 1/og 3 samt plottene; lukk alternativet med feilaktig ekstramål først etter enighet |
| Reinforcement-migrering | Samle #1087/#1082, inspiser gjengivelse på datamaskin, dokumenter ikke-deterministisk læringsytelse; vurder #1088 separat |
| Oversettelsesøvelse | Velg en støttet valgfri tjeneste/avhengighet etter privat gjennomgang av avhengigheter og håndtering av hastighetsbegrensninger; samle #1071/#1062 |
| R-verktøykjede | Tilby R 4.x, CRAN-pakker og en R-Jupyter-kjerne; kjør ni R-notatbøker og gjengi alle ni Rmd-kilder |
| Generert R-HTML | Generer på nytt og skann; oppbevar dokumentasjon på skannerrelevans privat |
| Hotell-datasett | Skaff data i samsvar med vilkårene, generer de nødvendige filtrerte filene, og kjør deretter alle trinnene for hotellvurdering |
| Manglende interne/ressurslenker | Gjennomgå #1048, bruk #den innebygde rettingen i 1057, og kurater de gjenværende eksterne ressursene oppført i vedlegget |
| Vurderingsstruktur | Avgjør om feilsøking skal vurderes; avstem 25 nummererte leksjoner + etterord med presentasjonen av 26 vurderinger; synkroniser lokalisert quiz-kilde med hensikt |
| Utgivelse/PDF-verktøy | Erstatt SLSA-plassholderobjektene med faktiske artefakter, eller fjern den ubrukte malen; reproduser PDF-byggingen i rotkatalogen/revider før det hevdes at løsningen støttes |
| Flettepolicy | Behold det gjeldende forbudet, eller aktiver automatisk fletting uttrykkelig gjennom repositoriets normale policy; omgå den aldri |
| Fullstendig innhold | Fullfør uavhengig gjennomgang av/diagrammer/tekstforfatter/tilgjengelighet av Python og R; strukturelle markørsøk og kjøring bekrefter ikke at alle forklaringer er riktige |

### Foreslått CI, ikke implementert eller flettet

Foreslå en separat PR/for en ukentlig kvalifiseringsarbeidsflyt på `pull_request` og en ukentlig tidsplan, med skrivebeskyttede standardtillatelser, SHA-pinnede handlinger, begrenset samtidighet/tidsavbrudd og opplastede bevis på feil. Den bør kjøre ren installasjon av quizene/tester/linting/bygging og kontroller av genererte ressurser, lenkekontroller, ferdige Python-løsninger via nbconvert samt R-notatbøker/og Rmd i en konfigurert R 4.x-jobb.

Skill startmalplassholdere fra ferdige løsninger. Gjør krav til eksterne datasett tydelige, og bruk tillatte hurtigbufrede testdata eller egne jobber med datatilgang; ikke framstill et vellykket resultat ved å hoppe over feilede kodeceller, undertrykke advarsler globalt eller stille bruke et annet datasett. Hold legitimasjon og tilgangsbegrensede datasett utenfor kjøring av pull requests fra forker. Denne samlede arbeidsflyten er kun et forslag; #1103 redigerer to eksisterende arbeidsflyter, ikke denne foreslåtte nye kontrollen.

## Vedleggsdokumentasjon og avhengigheter

Maskinlesbar dokumentasjon oppbevares i private øktartefakter: oversikten ved utgangspunktet, resultater fra alle 51 notatbøker/kjøretider/logger, uttrukne lenkeresultater, endelige nettleserresultater, kjøringer av kandidat-PR-er, kontroller av arbeidsflyt-hasher, versjoner av avhengigheter/utdaterte resultater og publiserte gjennomgangs-ID-er. Rå JSON-data fra sikkerhetsvarsler, private sikkerhetsnotater og nedlastede korpusdata er **ikke** inkludert i denne rapporten.

De genererte delene nedenfor viser bare ikke-sensitive kjøretids-/avhengighets-/og lenkebevis. En blokkert eller mislykket kontroll beholdes med hensikt i stedet for å erstattes med et sammendrag som gir inntrykk av at den bestod.

<!-- GENERATED_EVIDENCE -->

### A. Oversikt over avhengigheter og versjonsvalg

Python-importene nedenfor er koblet til distribusjoner der det er relevant. Standardbiblioteket og moduler som hører til repositoriet, er skilt ut; en leksikalsk importoversikt finner ikke alle mulige dynamisk innlastede avhengigheter. Installerte versjoner beskriver det isolerte gjennomgangsmiljøet, ikke en universell låsefil som er inkludert i repositoriet.

Den maskinlesbare [oversikten over avhengigheter](../../REVIEW_DEPENDENCIES.json) inkluderer import per kilde/koblinger til R-pakker og alle oppføringer i begge npm-låsefiler (uten legitimasjon for registeret/URL-er), direkte manifestfiler, krav og det isolerte valideringsmiljøet. SHA-256-verdiene for låsefilene knytter denne oversikten til de undersøkte filene.

| Importert rotmodul | Distribusjon / installert versjon | Kildefiler |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Pythons standardbibliotek | 1 |
| `collections` | Pythons standardbibliotek | 5 |
| `common` | modul lokalt i repositoriet | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Pythons standardbibliotek | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Pythons standardbibliotek | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Pythons standardbibliotek | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Pythons standardbibliotek | 2 |
| `random` | Pythons standardbibliotek | 8 |
| `rlboard` | modul lokalt i repositoriet | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Pythons standardbibliotek | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Pythons standardbibliotek | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Pythons standardbibliotek | 4 |
| `zipfile` | Pythons standardbibliotek | 4 |

Den eneste sporede Python-kravfilen som ble funnet innenfor omfanget, er `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, og alle er uten versjonsbinding. Andre leksjoner baserer seg på instruksjons/importer i stedet for en komplett, delt låsefil.

**Oversikt over direkte R-pakker:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versjoner/og status for utdaterte pakker ble ikke verifisert uten R; transitive pakker som installeres av disse metapakkene, er ikke uavhengig versjonslåst her.

| npm-manifest | Direkte avhengighet | Deklarert versjonsintervall |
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

Både rotens låsefiler og quizens låsefiler ble kartlagt. Rotens PDF-manifest deklarerer docsify-to-pdf 0.0.5; registeret rapporterte også 0.0.5 som nyeste versjon, men det viser ikke at den transitive avhengighetsgrafen eller PDF-kjøringen er trygg. Revisjonsfeilen er fortsatt uløst.

| Quiz-avhengighet rapportert av npm outdated | Gjeldende | Ønsket | Nyeste i registeret |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC og Vue I18n 12 alpha ble ikke tatt i bruk. Router 5 og ESLint 10 er andre kandidater for større versjonsoppgraderinger, og ble verken oppgradert i det skjulte eller fremstilt som testet i Router 4- / ESLint 9-valideringen. Alle eksisterende deklarerte versjonsintervaller var oppfylt. Den eneste installerte Python-pakken som ble rapportert som utdatert, var mpmath 1.3.0 sammenlignet med 1.4.1; den installerte SymPy-versjonen krever `mpmath>=1.1.0,<1.4`, så en ukritisk oppgradering ville brutt denne begrensningen.

**Foreldede/gjengitte fjernede grensesnitt:** sklearn `multi_class`; pandas hourly `H` og `as_matrix`; NumPy `np.float`; blandede typer `corr`; seaborn `FacetGrid(size=...)` og posisjonelle `lineplot`; TextBlob `translate`; eldre Gym reset/step/render-kontrakter. Ingen `mean_squared_error(squared=...)` kall fantes i de undersøkte engelskspråklige tidsseriekildene, så ingen spekulativ erstatning ble gjort.

**Nettleser/CDN-avhengigheter:** Docsify 4.13.1 ble observert under kjøring. Cuisine-HTML-filen refererer til ONNX Runtime Web 1.9.0. Den faktiske nettleserapplikasjonen lastet inn denne kjøretids/modellen, avviste tomt valg og returnerte japanese for soy sauce, i samsvar med opprinnelig ONNX-inferens. Disse røyketestene beviser ikke at alle kombinasjoner, nøyaktighet, CDN-integritet eller støtte for framtidige nettleserversjoner er ivaretatt.

### B. Opprinnelig logg over kjøring av notatbøker

Dette er opprinnelige grunnlinjeresultater, ikke oppdaterte totaler etter uavhengige rettelser. Varighetene er målinger per notatbokprosess, ikke summerbar veggklokketid.

| Notatbok | Grunnlinjeresultat | Sekunder |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | mislyktes | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blokkert – R ikke tilgjengelig | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | bestått | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | bestått | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blokkert – R ikke tilgjengelig | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | bestått | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | bestått | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blokkert – R ikke tilgjengelig | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | bestått | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | bestått | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blokkert – R ikke tilgjengelig | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | bestått | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | mislyktes | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | bestått | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | bestått | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blokkert – R ikke tilgjengelig | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | bestått | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | bestått | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blokkert – R ikke tilgjengelig | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | mislyktes | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | bestått | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blokkert – R ikke tilgjengelig | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | bestått | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | bestått | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | bestått | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | bestått | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blokkert – R ikke tilgjengelig | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | mislyktes | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | bestått | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blokkert – R ikke tilgjengelig | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | mislyktes | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | mislyktes | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | mislyktes | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | mislyktes | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | mislyktes | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | mislyktes | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | mislyktes | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | mislyktes | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | mislyktes | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | mislyktes | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | bestått | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | mislyktes | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | bestått | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | mislyktes | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | mislyktes | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | mislyktes | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | mislyktes | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | mislyktes | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | mislyktes | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | mislyktes | 41.7 |
| `PyTorch_Fundamentals.ipynb` | bestått | 18.6 |

De ni Rmd-kildefilene ble også kartlagt, men ikke gjengitt. Råfeil, advarsler og kjørte kopier forblir private. Noen av de opprinnelige notatbøkene undertrykker advarsler internt, så innsamlingen av advarsler er ikke uttømmende. Windows-/varsler om Jupyter-hendelsessløyfen og ikke-fatale modelladvarsler ble ikke feilaktig merket som vellykket utbedring av foreldet funksjonalitet.

### C. Eksterne mål som returnerer 404/410 ved grunnlinjen

HTTP-status er et øyeblikksbilde, ikke et bevis på permanent avvikling. URL-er vises som kode, slik at dette dokumentasjonsvedlegget ikke presenterer kjente ugyldige adresser som anbefalte læringslenker. Elleve avviklede R-quizmål ble erstattet i #1099; de gjenværende grunnlinjemålene må fortsatt kvalitetssikres/på nytt.

| Status | Opprinnelig mål |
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

Fire manglende interne referanser var de to bildefilstiene til regresjonsnotatboken i R (`../images/slope.png`, `../images/calculation.png`) og den manglende `https://` på janitor-URL-en i R-notatboken og Rmd. #1048 dekker disse og relaterte stier fra tidligere leksjoner; den er ikke behandlet som allerede innlemmet.

### D. Reproduserbare kommando-grupper og begrensninger

De bevarte øktskriptene dokumenterer nøyaktige argumenter og klargjøring av kopier som kan kastes. Følgende er kommando-grupper, ikke en påstand om at hver valgfri kjøring ble bestått.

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

Quiz-kommandoene ovenfor bestod på den nye grafen; produksjonstesten av ressurser bestod to ganger. Den dokumenterte `/ml-test/` byggingen med base path og nettleserruten bestod også. Det gamle, fastlåste proxy-testoppsettet fra PR-1089 er ikke en generell test av Vite og ble ikke framstilt som bestått for den nye applikasjonen.

Kandidatklassifisering/forsterkningskjøringer brukte kopier som kunne kastes. Installeringskommandoer ble utelatt for å unngå å endre det delte valideringsmiljøet; blandede installasjons-/og importceller beholdt importene sine. Treningsløkker ble ikke forkortet. Den innledende Gym-feilen på grunn av hoppet over import og tidsavbruddet for Q-learning med kort tidsbudsjett skyldtes feil i testoppsettets/budsjett; resultatene av de endelige fullstendige kjøringene er dokumentert separat, ikke utelatt.

Sentimentløsningen bestod senere alle seks cellene etter klargjøring av den lokale Project Gutenberg-boken 1342, som er offentlig eiendom, og installasjon av NLTK `punkt_tab` ressursen. Denne lokale testressursen ble ikke lagt inn i committen og er forskjellig fra en vellykket forespørsel til en ekstern oversettelsestjeneste, som ble begrenset av en forespørselsgrense.

npm audit fra rotkatalogen feilet; R-rendering/og kjernekjøringer, containerbygging, fullstendige løsninger for hotellomtaler og én samlet kjøring av alt innhold etter feilretting er fortsatt ikke fullført. Disse manglene gjør at man ikke kan hevde at alt er grønt eller at alle sikkerhetsproblemer er løst.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->