# Crie um aplicativo web para usar seu modelo de ML

Nesta seção do currículo, você conhecerá um tópico aplicado de ML: como salvar seu modelo do Scikit-learn em um arquivo que pode ser usado para fazer previsões em um aplicativo web. Depois de salvar o modelo, você aprenderá a usá-lo em um aplicativo web criado com Flask. Primeiro, você criará um modelo usando dados sobre avistamentos de OVNIs! Em seguida, você criará um aplicativo web que permitirá inserir um número de segundos, uma latitude e uma longitude para prever qual país relatou ter avistado um OVNI.

![Estacionamento de OVNIs](../../../translated_images/pt-BR/ufo.9e787f5161da9d4d.webp)

Foto de <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> no <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Aulas

1. [Criar um aplicativo web](1-Web-App/README.md)

## Créditos

“Criar um aplicativo web” foi escrito com ♥️ por [Jen Looper](https://twitter.com/jenlooper).

♥️ Os questionários foram escritos por Rohan Raj.

O conjunto de dados contém avistamentos de OVNIs relatados ao National UFO Reporting Center (NUFORC). Foi publicado originalmente no [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (cópia arquivada), e este repositório o inclui como [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

A arquitetura do aplicativo web foi sugerida em parte com base no [trabalho de Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->