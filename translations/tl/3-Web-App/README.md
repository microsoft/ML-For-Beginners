# Bumuo ng web app para magamit ang iyong ML model

Sa bahaging ito ng kurikulum, ipakikilala sa iyo ang isang paksang may praktikal na aplikasyon sa ML: kung paano i-save bilang file ang iyong Scikit-learn model na magagamit sa paggawa ng mga prediksyon sa isang web application. Kapag na-save na ang model, matututuhan mo kung paano ito gamitin sa isang web app na binuo gamit ang Flask. Gagawa ka muna ng model gamit ang ilang data tungkol sa mga naiulat na pagkakita ng UFO! Pagkatapos, bubuo ka ng web app na magbibigay-daan sa iyong maglagay ng bilang ng mga segundo, kasama ang latitude at longitude, upang mahulaan kung aling bansa ang nag-ulat na may nakakitang UFO.

![Paradahan ng UFO](../../../translated_images/tl/ufo.9e787f5161da9d4d.webp)

Larawan ni <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> sa <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Mga Aralin

1. [Bumuo ng Web App](1-Web-App/README.md)

## Mga Pagkilala

Isinulat ang “Bumuo ng Web App” nang may ♥️ ni [Jen Looper](https://twitter.com/jenlooper).

♥️ Isinulat ni Rohan Raj ang mga pagsusulit.

Nilalaman ng dataset ang mga pagkakita ng UFO na iniulat sa National UFO Reporting Center (NUFORC). Orihinal itong inilathala sa [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (naka-archive na kopya), at kasama sa repositoryong ito bilang [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Iminungkahi ang arkitektura ng web app, sa isang bahagi, ng [gawa ni Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->