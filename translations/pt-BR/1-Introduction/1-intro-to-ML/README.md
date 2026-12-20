# Introdução ao aprendizado de máquina

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML para iniciantes - Introdução ao aprendizado de máquina para iniciantes](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Clique na imagem acima para assistir a um vídeo curto sobre esta lição.

Boas-vindas a este curso de aprendizado de máquina clássico para iniciantes! Seja você completamente novo neste assunto ou um profissional experiente de ML que deseja relembrar algum tema, ficamos felizes por você estar aqui! Queremos criar um ponto de partida acolhedor para seus estudos de ML e teremos prazer em avaliar, responder e incorporar seus [comentários](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Introdução ao ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Clique na imagem acima para assistir a um vídeo: John Guttag, do MIT, apresenta o aprendizado de máquina

---
## Primeiros passos no aprendizado de máquina

Antes de começar este currículo, você precisa configurar seu computador e deixá-lo pronto para executar notebooks localmente.

- **Configure seu computador com estes vídeos**. Use os links a seguir para aprender [como instalar o Python](https://youtu.be/CXZYvNRIAKM) no seu sistema e [configurar um editor de texto](https://youtu.be/EU8eayHWoZg) para desenvolvimento.
- **Aprenda Python**. Também é recomendável ter conhecimentos básicos de [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), uma linguagem de programação útil para cientistas de dados que usamos neste curso.
- **Aprenda Node.js e JavaScript**. Também usamos JavaScript algumas vezes neste curso, ao criar aplicativos Web, então você precisará ter o [node](https://nodejs.org) e o [npm](https://www.npmjs.com/) instalados, além do [Visual Studio Code](https://code.visualstudio.com/) disponível para desenvolvimento em Python e JavaScript.
- **Crie uma conta no GitHub**. Como você nos encontrou aqui no [GitHub](https://github.com), talvez já tenha uma conta; caso contrário, crie uma e depois faça um fork deste currículo para usá-lo por conta própria. (Sinta-se à vontade para também deixar uma estrela 😊)
- **Explore o Scikit-learn**. Familiarize-se com o [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), um conjunto de bibliotecas de ML que usamos como referência nestas lições.

---
## O que é aprendizado de máquina?

O termo 'aprendizado de máquina' é um dos termos mais populares e usados com frequência atualmente. É bem provável que você já tenha ouvido esse termo pelo menos uma vez, caso tenha alguma familiaridade com tecnologia, independentemente da área em que trabalhe. No entanto, para a maioria das pessoas, o funcionamento do aprendizado de máquina é um mistério. Para quem está começando, o assunto às vezes pode parecer assustador. Por isso, é importante entender o que realmente é o aprendizado de máquina e aprender sobre ele passo a passo, por meio de exemplos práticos.

---
## A curva de popularidade

![curva de popularidade do ML](../../../../translated_images/pt-BR/hype.07183d711a17aafe.webp)

> O Google Trends mostra a recente “curva de popularidade” do termo “aprendizado de máquina”

---
## Um universo misterioso

Vivemos em um universo repleto de mistérios fascinantes. Grandes cientistas como Stephen Hawking, Albert Einstein e muitos outros dedicaram suas vidas à busca por informações significativas que desvendassem os mistérios do mundo ao nosso redor. Essa é a condição humana de aprender: uma criança aprende coisas novas e descobre a estrutura do seu mundo ano após ano, enquanto cresce até a idade adulta.

---
## O cérebro da criança

O cérebro e os sentidos de uma criança percebem os fatos ao seu redor e, gradualmente, aprendem os padrões ocultos da vida, que ajudam a criança a formular regras lógicas para identificar os padrões aprendidos. O processo de aprendizagem do cérebro humano faz dos seres humanos as criaturas vivas mais sofisticadas deste mundo. Aprender continuamente, descobrindo padrões ocultos e inovando a partir deles, nos permite melhorar cada vez mais ao longo da vida. Essa capacidade de aprender e evoluir está relacionada a um conceito chamado [plasticidade cerebral](https://www.simplypsychology.org/brain-plasticity.html). De maneira superficial, podemos traçar algumas semelhanças inspiradoras entre o processo de aprendizagem do cérebro humano e os conceitos de aprendizado de máquina.

---
## O cérebro humano

O [cérebro humano](https://www.livescience.com/29365-human-brain.html) percebe coisas do mundo real, processa as informações percebidas, toma decisões racionais e realiza determinadas ações com base nas circunstâncias. É isso que chamamos de comportamento inteligente. Quando programamos em uma máquina uma imitação desse processo de comportamento inteligente, isso é chamado de inteligência artificial (IA).

---
## Alguns termos

Embora os termos possam ser confundidos, o aprendizado de máquina (ML) é um importante subconjunto da inteligência artificial. **O ML se dedica ao uso de algoritmos especializados para descobrir informações significativas e encontrar padrões ocultos nos dados percebidos, corroborando o processo racional de tomada de decisões**.

---
## IA, ML, aprendizado profundo

![IA, ML, aprendizado profundo, ciência de dados](../../../../translated_images/pt-BR/ai-ml-ds.537ea441b124ebf6.webp)

> Um diagrama que mostra as relações entre IA, ML, aprendizado profundo e ciência de dados. Infográfico de [Jen Looper](https://twitter.com/jenlooper) inspirado por [esta imagem](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Conceitos que serão abordados

Neste currículo, abordaremos apenas os conceitos fundamentais de aprendizado de máquina que todo iniciante precisa conhecer. Vamos abordar o que chamamos de “aprendizado de máquina clássico”, usando principalmente o Scikit-learn, uma excelente biblioteca que muitos estudantes usam para aprender o básico. Para compreender conceitos mais abrangentes de inteligência artificial ou aprendizado profundo, é indispensável ter uma sólida base em aprendizado de máquina, e é isso que queremos oferecer aqui.

---
## Neste curso, você aprenderá:

- conceitos fundamentais de aprendizado de máquina
- a história do ML
- ML e equidade
- técnicas de ML para regressão
- técnicas de ML para classificação
- técnicas de ML para agrupamento
- técnicas de ML para processamento de linguagem natural
- técnicas de ML para previsão de séries temporais
- aprendizado por reforço
- aplicações de ML no mundo real

---
## O que não abordaremos

- aprendizado profundo
- redes neurais
- IA

Para proporcionar uma experiência de aprendizagem melhor, vamos evitar as complexidades das redes neurais, do “aprendizado profundo” — a criação de modelos com muitas camadas usando redes neurais — e da IA, que abordaremos em outro currículo. Também ofereceremos futuramente um currículo de ciência de dados para nos concentrarmos nesse aspecto deste campo mais amplo.

---
## Por que estudar aprendizado de máquina?

Do ponto de vista dos sistemas, o aprendizado de máquina é definido como a criação de sistemas automatizados capazes de aprender padrões ocultos a partir de dados para ajudar a tomar decisões inteligentes.

Essa motivação se inspira, de maneira geral, em como o cérebro humano aprende certas coisas com base nos dados que percebe do mundo exterior.

✅ Pense por um minuto por que uma empresa gostaria de usar estratégias de aprendizado de máquina em vez de criar um mecanismo baseado em regras codificadas diretamente.

---
## Por que a qualidade dos dados é importante

Dados de alta qualidade melhoram o desempenho do modelo. Dados ruins ou ruidosos podem levar a previsões imprecisas, mesmo quando se usam algoritmos avançados de aprendizado de máquina.

---
## Aplicações do aprendizado de máquina

Hoje, as aplicações do aprendizado de máquina estão praticamente em toda parte e são tão onipresentes quanto os dados que circulam em nossas sociedades, gerados por nossos smartphones, dispositivos conectados e outros sistemas. Considerando o imenso potencial dos algoritmos de aprendizado de máquina de última geração, pesquisadores têm explorado sua capacidade de resolver problemas multidimensionais e interdisciplinares da vida real, com resultados muito positivos.

---
## Exemplos de ML aplicado

**Você pode usar o aprendizado de máquina de muitas maneiras**:

- Para prever a probabilidade de uma doença com base no histórico médico ou nos exames de um paciente.
- Para usar dados meteorológicos na previsão de eventos climáticos.
- Para compreender o sentimento expresso em um texto.
- Para detectar notícias falsas e impedir a disseminação de propaganda.

Finanças, economia, ciências da Terra, exploração espacial, engenharia biomédica, ciência cognitiva e até áreas das humanidades têm recorrido ao aprendizado de máquina para resolver problemas difíceis de seus campos que exigem muito processamento de dados.

---
## Conclusão

O aprendizado de máquina automatiza o processo de descoberta de padrões ao encontrar informações relevantes em dados do mundo real ou gerados. Ele já se mostrou muito valioso, entre outras áreas, em aplicações empresariais, de saúde e financeiras.

No futuro próximo, compreender os fundamentos do aprendizado de máquina será essencial para pessoas de qualquer área, devido à sua ampla adoção.

---
# 🚀 Desafio

Faça um esboço, no papel ou usando um aplicativo online como o [Excalidraw](https://excalidraw.com/), do que você entende sobre as diferenças entre IA, ML, aprendizado profundo e ciência de dados. Acrescente algumas ideias de problemas que cada uma dessas técnicas é adequada para resolver.

# [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Revisão e estudo individual

Para saber mais sobre como trabalhar com algoritmos de ML na nuvem, siga este [Roteiro de aprendizagem](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Faça um [Roteiro de aprendizagem](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) sobre os fundamentos do ML.

---
# Tarefa

[Comece a usar](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->