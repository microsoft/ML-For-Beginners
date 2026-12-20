# Crie uma aplicação web para usar o seu modelo de ML

Nesta secção do currículo, será apresentado um tópico de ML aplicado: como guardar o seu modelo Scikit-learn num ficheiro que possa ser utilizado para fazer previsões numa aplicação Web. Depois de guardar o modelo, aprenderá a utilizá-lo numa aplicação Web criada com Flask. Primeiro, criará um modelo utilizando dados sobre avistamentos de OVNI! Em seguida, criará uma aplicação Web que lhe permitirá introduzir um número de segundos, juntamente com os valores de latitude e longitude, para prever que país comunicou o avistamento de um OVNI.

![Estacionamento de OVNI](../../../translated_images/pt-PT/ufo.9e787f5161da9d4d.webp)

Fotografia de <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> em <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Lições

1. [Criar uma aplicação Web](1-Web-App/README.md)

## Créditos

«Criar uma aplicação Web» foi escrito com ♥️ por [Jen Looper](https://twitter.com/jenlooper).

♥️ Os questionários foram escritos por Rohan Raj.

O conjunto de dados contém avistamentos de OVNI comunicados ao National UFO Reporting Center (NUFORC). Foi publicado originalmente no [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (cópia arquivada), e este repositório inclui-o como [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

A arquitetura da aplicação Web foi sugerida, em parte, pelo [trabalho de Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->