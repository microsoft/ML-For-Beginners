# Uvod u strojno učenje

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Strojno učenje za početnike – Uvod u strojno učenje za početnike](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Kliknite gornju sliku i pogledajte kratki video u kojem se obrađuje ova lekcija.

Dobro došli na ovaj tečaj klasičnog strojnog učenja za početnike! Bez obzira na to jeste li potpuni početnik u ovoj temi ili iskusan stručnjak za strojno učenje koji želi obnoviti znanje iz nekog područja, drago nam je što ste nam se pridružili! Želimo stvoriti ugodno okruženje za početak vašeg učenja o strojnom učenju i rado ćemo procijeniti, odgovoriti na vaše i uvažiti vaše [povratne informacije](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Uvod u strojno učenje](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Kliknite gornju sliku i pogledajte video u kojem John Guttag s MIT-a predstavlja strojno učenje

---
## Početak rada sa strojnim učenjem

Prije nego što započnete s ovim kurikulumom, trebate pripremiti računalo za lokalno pokretanje bilježnica.

- **Konfigurirajte računalo uz pomoć ovih videozapisa**. Na sljedećim poveznicama saznajte [kako instalirati Python](https://youtu.be/CXZYvNRIAKM) na svom sustavu te [kako postaviti uređivač teksta](https://youtu.be/EU8eayHWoZg) za razvoj.
- **Naučite Python**. Preporučuje se i osnovno poznavanje jezika [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), programskog jezika korisnog za podatkovne znanstvenike, koji koristimo na ovom tečaju.
- **Naučite Node.js i JavaScript**. U ovom tečaju nekoliko puta koristimo i JavaScript pri izradi web-aplikacija, stoga ćete trebati instalirati [node](https://nodejs.org) i [npm](https://www.npmjs.com/) , kao i imati dostupan [Visual Studio Code](https://code.visualstudio.com/) za razvoj u Pythonu i JavaScriptu.
- **Izradite GitHub račun**. Budući da ste nas pronašli ovdje na [GitHubu](https://github.com), možda već imate račun. Ako ga nemate, izradite ga, a zatim izradite fork ovog kurikuluma kako biste ga mogli koristiti. (Slobodno nam dodijelite i zvjezdicu 😊)
- **Istražite Scikit-learn**. Upoznajte se s bibliotekom [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), skupom biblioteka za strojno učenje na koje se pozivamo u ovim lekcijama.

---
## Što je strojno učenje?

Izraz „strojno učenje” danas je jedan od najpopularnijih i najčešće korištenih izraza. Ako ste imalo upoznati s tehnologijom, bez obzira na područje rada, vrlo je vjerojatno da ste ga barem jednom čuli. Međutim, većini ljudi način na koji strojno učenje funkcionira ostaje nepoznanica. Početnicima se ta tema ponekad može činiti zastrašujućom. Zato je važno razumjeti što strojno učenje zapravo jest i učiti o njemu korak po korak, kroz praktične primjere.

---
## Krivulja popularnosti

![krivulja popularnosti strojnog učenja](../../../../translated_images/hr/hype.07183d711a17aafe.webp)

> Google Trends prikazuje nedavnu „krivulju popularnosti” izraza „strojno učenje”

---
## Tajanstveni svemir

Živimo u svemiru punom fascinantnih tajni. Veliki znanstvenici poput Stephena Hawkinga, Alberta Einsteina i mnogih drugih posvetili su život potrazi za vrijednim spoznajama koje otkrivaju tajne svijeta oko nas. Učenje je dio ljudske prirode: ljudsko dijete svake godine, dok odrasta, uči nove stvari i otkriva strukturu svojega svijeta, sve do odrasle dobi.

---
## Dječji mozak

Dječji mozak i osjetila opažaju činjenice iz okoline te postupno uče skrivene obrasce života, što djetetu pomaže oblikovati logična pravila za prepoznavanje naučenih obrazaca. Proces učenja ljudskog mozga čini čovjeka najsloženijim živim bićem na svijetu. Neprestano učenje otkrivanjem skrivenih obrazaca i stvaranjem inovacija na temelju tih obrazaca omogućuje nam da tijekom života postajemo sve bolji. Ta sposobnost učenja i razvoja povezana je s pojmom koji se naziva [plastičnost mozga](https://www.simplypsychology.org/brain-plasticity.html). Na prvi pogled možemo uočiti neke motivirajuće sličnosti između procesa učenja ljudskog mozga i koncepata strojnog učenja.

---
## Ljudski mozak

Ljudski [mozak](https://www.livescience.com/29365-human-brain.html) opaža pojave iz stvarnog svijeta, obrađuje opažene informacije, donosi racionalne odluke i poduzima određene radnje ovisno o okolnostima. To nazivamo inteligentnim ponašanjem. Kada u stroju programiramo oponašanje tog procesa inteligentnog ponašanja, to nazivamo umjetnom inteligencijom (UI).

---
## Neki pojmovi

Iako se ti pojmovi mogu zamijeniti, strojno učenje (SU) važna je podskupina umjetne inteligencije. **Strojno učenje bavi se primjenom specijaliziranih algoritama za otkrivanje vrijednih informacija i skrivenih obrazaca u opaženim podacima, kako bi se potkrijepio proces racionalnog donošenja odluka**.

---
## UI, strojno učenje, duboko učenje

![UI, strojno učenje, duboko učenje, znanost o podacima](../../../../translated_images/hr/ai-ml-ds.537ea441b124ebf6.webp)

> Dijagram koji prikazuje odnose između umjetne inteligencije, strojnog učenja, dubokog učenja i znanosti o podacima. Infografiku je izradila [Jen Looper](https://twitter.com/jenlooper) nadahnuta [ovim prikazom](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Pojmovi koje ćemo obraditi

U ovom ćemo kurikulumu obraditi samo temeljne koncepte strojnog učenja koje bi početnici trebali poznavati. Obrađujemo ono što nazivamo „klasičnim strojnim učenjem”, uglavnom uz pomoć izvrsne biblioteke Scikit-learn, koju mnogi polaznici koriste za učenje osnova. Za razumijevanje širih koncepata umjetne inteligencije ili dubokog učenja neophodno je dobro poznavati osnove strojnog učenja, pa vam ih želimo predstaviti ovdje.

---
## Na ovom ćete tečaju naučiti:

- temeljne koncepte strojnog učenja
- povijest strojnog učenja
- strojno učenje i pravednost
- tehnike regresije u strojnom učenju
- tehnike klasifikacije u strojnom učenju
- tehnike grupiranja u strojnom učenju
- tehnike obrade prirodnog jezika u strojnom učenju
- tehnike predviđanja vremenskih nizova u strojnom učenju
- učenje potkrepljivanjem
- primjene strojnog učenja u stvarnom svijetu

---
## Što nećemo obraditi

- duboko učenje
- neuronske mreže
- umjetna inteligencija

Kako bismo omogućili bolje iskustvo učenja, nećemo se baviti složenostima neuronskih mreža, „dubokim učenjem” – izgradnjom višeslojnih modela pomoću neuronskih mreža – ni umjetnom inteligencijom, o kojoj ćemo govoriti u drugom kurikulumu. Pripremit ćemo i kurikulum o znanosti o podacima koji će se baviti tim dijelom šireg područja.

---
## Zašto učiti strojno učenje?

Iz perspektive sustava, strojno učenje definira se kao izrada automatiziranih sustava koji mogu učiti skrivene obrasce iz podataka kako bi pomogli u donošenju inteligentnih odluka.

Ta je zamisao djelomično nadahnuta načinom na koji ljudski mozak uči određene stvari na temelju podataka koje opaža iz vanjskog svijeta.

✅ Razmislite na trenutak zašto bi neka tvrtka htjela iskušati strategije strojnog učenja umjesto izrade mehanizma koji se temelji na unaprijed programiranim pravilima.

---
## Zašto je kvaliteta podataka važna

Kvalitetni podaci poboljšavaju izvedbu modela. Loši ili šumoviti podaci mogu dovesti do netočnih predviđanja, čak i pri upotrebi naprednih algoritama strojnog učenja.

---
## Primjene strojnog učenja

Strojno učenje danas se primjenjuje gotovo posvuda i jednako je sveprisutno kao i podaci koji kruže našim društvima, a stvaraju ih pametni telefoni, povezani uređaji i drugi sustavi. S obzirom na golem potencijal najsuvremenijih algoritama strojnog učenja, istraživači istražuju njihove mogućnosti rješavanja višedimenzionalnih i multidisciplinarnih problema iz stvarnog života, uz vrlo pozitivne rezultate.

---
## Primjeri primjene strojnog učenja

**Strojno učenje možete koristiti na mnogo načina**:

- Za predviđanje vjerojatnosti bolesti na temelju pacijentove povijesti bolesti ili medicinskih nalaza.
- Za iskorištavanje meteoroloških podataka u predviđanju vremenskih prilika.
- Za utvrđivanje sentimenta teksta.
- Za otkrivanje lažnih vijesti i zaustavljanje širenja propagande.

Financije, ekonomija, znanost o Zemlji, istraživanje svemira, biomedicinsko inženjerstvo, kognitivna znanost, pa čak i humanističke znanosti, prilagodile su strojno učenje za rješavanje zahtjevnih problema svojih područja koji uključuju intenzivnu obradu podataka.

---
## Zaključak

Strojno učenje automatizira otkrivanje obrazaca pronalaženjem vrijednih uvida u stvarnim ili generiranim podacima. Pokazalo se iznimno korisnim u poslovanju, zdravstvu, financijama i drugim područjima.

U bliskoj budućnosti poznavanje osnova strojnog učenja bit će nužno za ljude iz svih područja zbog njegove široke primjene.

---
# 🚀 Izazov

Na papiru ili u mrežnoj aplikaciji kao što je [Excalidraw](https://excalidraw.com/), nacrtajte kako razumijete razlike između umjetne inteligencije, strojnog učenja, dubokog učenja i znanosti o podacima. Dodajte nekoliko primjera problema koje je moguće dobro riješiti svakom od tih tehnika.

# [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Ponovite gradivo i samostalno učite

Želite li saznati više o radu s algoritmima strojnog učenja u oblaku, slijedite ovu [putanju učenja](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Slijedite [putanju učenja](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) o osnovama strojnog učenja.

---
# Zadatak

[Započnite s radom](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->