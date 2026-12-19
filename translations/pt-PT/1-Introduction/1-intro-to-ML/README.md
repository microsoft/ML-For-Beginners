# Introdução à aprendizagem automática

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Aprendizagem automática para principiantes — Introdução à aprendizagem automática para principiantes](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Clique na imagem acima para ver um breve vídeo sobre esta lição.

Bem-vindos a este curso de aprendizagem automática clássica para principiantes! Quer seja completamente novo neste tema ou um profissional experiente de aprendizagem automática que queira rever uma área, ficamos muito satisfeitos por se juntar a nós! Queremos criar um ponto de partida acolhedor para o seu estudo de ML e teremos todo o gosto em analisar e integrar o seu [feedback](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Introdução à aprendizagem automática](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Clique na imagem acima para ver um vídeo: John Guttag, do MIT, apresenta a aprendizagem automática

---
## Como começar a aprendizagem automática

Antes de começar este currículo, tem de preparar o seu computador para executar blocos de notas localmente.

- **Configure o seu computador com estes vídeos**. Utilize as seguintes ligações para aprender [a instalar o Python](https://youtu.be/CXZYvNRIAKM) no seu sistema e a [configurar um editor de texto](https://youtu.be/EU8eayHWoZg) para desenvolvimento.
- **Aprenda Python**. Também é recomendável ter conhecimentos básicos de [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), uma linguagem de programação útil para cientistas de dados que utilizamos neste curso.
- **Aprenda Node.js e JavaScript**. Também utilizamos JavaScript algumas vezes neste curso para criar aplicações Web, pelo que terá de ter o [node](https://nodejs.org) e o [npm](https://www.npmjs.com/) instalados, bem como o [Visual Studio Code](https://code.visualstudio.com/) disponível para desenvolvimento em Python e JavaScript.
- **Crie uma conta no GitHub**. Como nos encontrou aqui no [GitHub](https://github.com), talvez já tenha uma conta. Caso contrário, crie uma e depois faça um fork deste currículo para o utilizar por sua conta. (Se quiser, também pode dar-nos uma estrela 😊)
- **Explore o Scikit-learn**. Familiarize-se com o [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), um conjunto de bibliotecas de aprendizagem automática que referimos nestas lições.

---
## O que é a aprendizagem automática?

O termo «aprendizagem automática» é um dos termos mais populares e utilizados atualmente. É bastante provável que já o tenha ouvido pelo menos uma vez, se tiver algum contacto com a tecnologia, independentemente da sua área de trabalho. No entanto, a maioria das pessoas desconhece os mecanismos da aprendizagem automática. Para quem está a começar, o tema pode parecer, por vezes, avassalador. Por isso, é importante compreender o que é realmente a aprendizagem automática e aprender sobre o tema passo a passo, através de exemplos práticos.

---
## A curva de entusiasmo

![curva de entusiasmo da aprendizagem automática](../../../../translated_images/pt-PT/hype.07183d711a17aafe.webp)

> O Google Trends mostra a recente «curva de entusiasmo» associada ao termo «aprendizagem automática»

---
## Um universo misterioso

Vivemos num universo repleto de mistérios fascinantes. Grandes cientistas como Stephen Hawking, Albert Einstein e muitos outros dedicaram a vida a procurar informações significativas que desvendassem os mistérios do mundo que nos rodeia. Esta é a condição humana da aprendizagem: uma criança aprende coisas novas e desvenda a estrutura do seu mundo ano após ano, à medida que cresce até à idade adulta.

---
## O cérebro da criança

O cérebro e os sentidos de uma criança percecionam os factos que a rodeiam e aprendem gradualmente os padrões ocultos da vida, que ajudam a criança a formular regras lógicas para identificar padrões aprendidos. O processo de aprendizagem do cérebro humano torna os seres humanos as criaturas vivas mais sofisticadas deste mundo. Aprender continuamente, descobrindo padrões ocultos e inovando a partir deles, permite-nos melhorar cada vez mais ao longo da vida. Esta capacidade de aprendizagem e de evolução está relacionada com um conceito chamado [plasticidade cerebral](https://www.simplypsychology.org/brain-plasticity.html). À primeira vista, podemos estabelecer algumas semelhanças motivadoras entre o processo de aprendizagem do cérebro humano e os conceitos de aprendizagem automática.

---
## O cérebro humano

O [cérebro humano](https://www.livescience.com/29365-human-brain.html) perceciona o mundo real, processa a informação percecionada, toma decisões racionais e realiza determinadas ações de acordo com as circunstâncias. É a isto que chamamos comportamento inteligente. Quando programamos numa máquina uma reprodução deste processo de comportamento inteligente, chamamos-lhe inteligência artificial (IA).

---
## Alguma terminologia

Embora os termos possam ser confundidos, a aprendizagem automática (ML) é um subconjunto importante da inteligência artificial. **A ML consiste na utilização de algoritmos especializados para descobrir informações significativas e encontrar padrões ocultos nos dados percecionados, de modo a apoiar o processo de tomada de decisões racionais**.

---
## IA, ML e aprendizagem profunda

![IA, ML, aprendizagem profunda e ciência de dados](../../../../translated_images/pt-PT/ai-ml-ds.537ea441b124ebf6.webp)

> Diagrama que mostra as relações entre IA, ML, aprendizagem profunda e ciência de dados. Infografia de [Jen Looper](https://twitter.com/jenlooper) inspirada por [esta imagem](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Conceitos a abordar

Neste currículo, vamos abordar apenas os conceitos fundamentais de aprendizagem automática que um principiante deve conhecer. Abordamos o que chamamos «aprendizagem automática clássica», utilizando principalmente o Scikit-learn, uma excelente biblioteca que muitos estudantes usam para aprender os conceitos básicos. Para compreender conceitos mais abrangentes de inteligência artificial ou de aprendizagem profunda, é indispensável ter conhecimentos sólidos dos fundamentos da aprendizagem automática, por isso queremos disponibilizá-los aqui.

---
## Neste curso, vai aprender:

- os conceitos fundamentais da aprendizagem automática
- a história da ML
- ML e equidade
- técnicas de ML de regressão
- técnicas de ML de classificação
- técnicas de ML de agrupamento
- técnicas de ML de processamento de linguagem natural
- técnicas de ML de previsão de séries temporais
- aprendizagem por reforço
- aplicações de ML no mundo real

---
## O que não vamos abordar

- aprendizagem profunda
- redes neuronais
- IA

Para proporcionar uma melhor experiência de aprendizagem, vamos evitar as complexidades das redes neuronais, da «aprendizagem profunda» — construção de modelos com muitas camadas através de redes neuronais — e da IA, que abordaremos noutro currículo. Também disponibilizaremos em breve um currículo de ciência de dados, dedicado a essa vertente deste campo mais vasto.

---
## Porquê estudar aprendizagem automática?

Do ponto de vista dos sistemas, a aprendizagem automática define-se como a criação de sistemas automatizados capazes de aprender padrões ocultos a partir de dados, para ajudar a tomar decisões inteligentes.

Esta motivação inspira-se, de forma geral, na maneira como o cérebro humano aprende determinadas coisas com base nos dados que perceciona do mundo exterior.

✅ Pense por um minuto porque é que uma empresa poderia querer experimentar estratégias de aprendizagem automática em vez de criar um mecanismo de regras codificadas manualmente.

---
## Porque é importante a qualidade dos dados

Os dados de alta qualidade melhoram o desempenho dos modelos. Dados de má qualidade ou ruidosos podem levar a previsões imprecisas, mesmo quando se utilizam algoritmos avançados de aprendizagem automática.

---
## Aplicações da aprendizagem automática

Hoje em dia, as aplicações da aprendizagem automática estão praticamente em todo o lado e são tão omnipresentes como os dados que circulam nas nossas sociedades, gerados pelos nossos smartphones, dispositivos conectados e outros sistemas. Tendo em conta o enorme potencial dos algoritmos de aprendizagem automática de última geração, os investigadores têm explorado a sua capacidade para resolver problemas da vida real multidimensionais e multidisciplinares, com resultados muito positivos.

---
## Exemplos de ML aplicada

**Pode utilizar a aprendizagem automática de muitas formas**:

- Para prever a probabilidade de uma doença com base no historial clínico ou nos relatórios de um doente.
- Para utilizar dados meteorológicos na previsão de fenómenos meteorológicos.
- Para compreender o sentimento expresso num texto.
- Para detetar notícias falsas e travar a propagação de propaganda.

As áreas das finanças, da economia, das ciências da Terra, da exploração espacial, da engenharia biomédica, das ciências cognitivas e até das humanidades adaptaram a aprendizagem automática para resolver os problemas morosos e exigentes em processamento de dados dos seus domínios.

---
## Conclusão

A aprendizagem automática automatiza o processo de descoberta de padrões, encontrando informações relevantes em dados do mundo real ou gerados. Já demonstrou ser extremamente valiosa em aplicações empresariais, de saúde e financeiras, entre outras.

Num futuro próximo, compreender os conceitos básicos da aprendizagem automática será indispensável para pessoas de qualquer área, devido à sua adoção generalizada.

---
# 🚀 Desafio

Esboce, em papel ou numa aplicação online como o [Excalidraw](https://excalidraw.com/), a sua compreensão das diferenças entre IA, ML, aprendizagem profunda e ciência de dados. Acrescente algumas ideias de problemas que cada uma destas técnicas permite resolver.

# [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Revisão e estudo autónomo

Para saber mais sobre como trabalhar com algoritmos de ML na nuvem, siga este [Percurso de aprendizagem](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Siga um [Percurso de aprendizagem](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) sobre os conceitos básicos de ML.

---
# Trabalho

[Começar a utilizar](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->