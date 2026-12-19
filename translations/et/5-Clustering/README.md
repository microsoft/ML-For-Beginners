# Masinõppe klasterdamismudelid

Klasterdamine on masinõppe ülesanne, mille käigus otsitakse üksteisega sarnanevaid objekte ja rühmitatakse need klastriteks. Klasterdamine erineb teistest masinõppe lähenemisviisidest selle poolest, et kõik toimub automaatselt. Võib isegi öelda, et see on juhendatud õppe vastand.

## Piirkondlik teema: klasterdamismudelid Nigeeria kuulajaskonna muusikamaitse põhjal 🎧

Nigeeria mitmekesisel kuulajaskonnal on mitmekesine muusikamaitse. Spotify'st kogutud andmeid kasutades (sellest inspireerituna: [see artikkel](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), vaatame, milline muusika on Nigeerias populaarne. See andmestik sisaldab teavet eri laulude „danceability” skoori, „acousticness’i”, valjuse, „speechiness’i”, populaarsuse ja energia kohta. Neid andmeid uurides on huvitav mustreid avastada!

![Vinüülplaadimängija](../../../translated_images/et/turntable.f2b86b13c53302dc.webp)

> Foto autor: <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> veebisaidil <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
Selles õppetundide sarjas avastad uusi viise andmete analüüsimiseks klasterdamistehnikate abil. Klasterdamine on eriti kasulik siis, kui sinu andmestikul puuduvad sildid. Kui sildid on olemas, võivad olla kasulikumad klassifitseerimistehnikad, mida õppisid eelmistes õppetundides. Kui aga soovid rühmitada siltideta andmeid, on klasterdamine suurepärane viis mustrite avastamiseks.

> On olemas kasulikke vähese koodiga tööriistu, mis aitavad sul klasterdamismudelite kasutamist õppida. Proovi [selle ülesande jaoks Azure ML-i](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Õppetunnid

1. [Sissejuhatus klasterdamisse](1-Visualize/README.md)
2. [K-Meansi klasterdamine](2-K-Means/README.md)

## Tänuavaldused

Need õppetunnid kirjutas 🎶 [Jen Looper](https://www.twitter.com/jenlooper) abivalmilt üle vaadanud [Rishit Dagli](https://twitter.com/rishit_dagli) ja [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Andmestik „ [Nigeeria laulud”](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) pärines Kaggle'ist ja põhines Spotify'st kraabitud andmetel.

Selle õppetunni koostamisel olid abiks järgmised K-Meansi näited: [iiriste andmestiku uurimine](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), [sissejuhatav märkmik](https://www.kaggle.com/prashant111/k-means-clustering-with-python)ning Kaggle'i kasutaja ankandashi hüpoteetiline vabaühenduse näide, mis pole enam saadaval.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->