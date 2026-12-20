# Introdução ao processamento de linguagem natural

Esta lição aborda um breve histórico e conceitos importantes de *processamento de linguagem natural*, um subcampo da *linguística computacional*.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introdução

O PLN, como é comumente conhecido, é uma das áreas mais conhecidas em que o aprendizado de máquina foi aplicado e usado em softwares de produção.

✅ Você consegue pensar em algum software que usa todos os dias e que provavelmente incorpora PLN? E quanto aos programas de processamento de texto ou aplicativos móveis que você usa regularmente?

Você vai aprender sobre:

- **A ideia de idiomas**. Como os idiomas se desenvolveram e quais foram as principais áreas de estudo.
- **Definições e conceitos**. Você também aprenderá definições e conceitos sobre como os computadores processam textos, incluindo análise sintática, gramática e identificação de substantivos e verbos. Há algumas tarefas de programação nesta lição, além da apresentação de vários conceitos importantes que você aprenderá a programar nas próximas lições.

## Linguística computacional

A linguística computacional é uma área de pesquisa e desenvolvimento que existe há muitas décadas e estuda como os computadores podem trabalhar com idiomas e até mesmo compreendê-los, traduzi-los e se comunicar por meio deles. O processamento de linguagem natural (PLN) é uma área relacionada, com foco em como os computadores podem processar idiomas “naturais”, ou humanos.

### Exemplo: ditado no celular

Se você já ditou algo para o celular em vez de digitar, ou fez uma pergunta a um assistente virtual, sua fala foi convertida em texto e depois processada ou *analisada* a partir do idioma que você falou. Em seguida, as palavras-chave detectadas foram processadas em um formato que o celular ou assistente pudesse compreender e usar para agir.

![compreensão](../../../../translated_images/pt-BR/comprehension.619708fc5959b0f6.webp)
> A compreensão linguística real é difícil! Imagem de [Jen Looper](https://twitter.com/jenlooper)

### Como essa tecnologia é possível?

Isso é possível porque alguém escreveu um programa de computador para fazer isso. Há algumas décadas, alguns escritores de ficção científica previram que as pessoas conversariam principalmente com seus computadores e que os computadores sempre entenderiam exatamente o que elas queriam dizer. Infelizmente, o problema acabou sendo mais difícil do que muitos imaginavam e, embora hoje seja muito mais bem compreendido, ainda há desafios significativos para alcançar um processamento de linguagem natural “perfeito” quando se trata de entender o significado de uma frase. Esse problema é particularmente difícil quando se trata de entender o humor ou detectar emoções, como o sarcasmo, em uma frase.

A esta altura, talvez você esteja se lembrando das aulas na escola em que o professor ensinava as partes da gramática de uma frase. Em alguns países, os alunos aprendem gramática e linguística como uma matéria específica, mas, em muitos, esses tópicos fazem parte do aprendizado de um idioma: seja seu primeiro idioma, no ensino fundamental, enquanto aprendem a ler e escrever (aprendendo a ler e escrever) e talvez um segundo idioma no ensino médio. Não se preocupe se você não souber diferenciar substantivos de verbos ou advérbios de adjetivos!

Se você tem dificuldade para distinguir entre o *presente simples* e o *presente contínuo*, não está sozinho. Isso é difícil para muitas pessoas, até mesmo para falantes nativos de um idioma. A boa notícia é que os computadores são muito bons em aplicar regras formais, e você aprenderá a escrever código capaz de *analisar* uma frase tão bem quanto uma pessoa. O desafio maior, que você examinará mais adiante, é compreender o *significado*, e o *sentimento*, de uma frase.

## Pré-requisitos

O principal pré-requisito para esta lição é saber ler e compreender o idioma em que ela está escrita. Não há problemas de matemática nem equações para resolver. Embora o autor original tenha escrito esta lição em inglês, ela também foi traduzida para outros idiomas, então talvez você esteja lendo uma tradução. Há exemplos que usam vários idiomas diferentes para comparar as regras gramaticais de diferentes idiomas (para comparar as diferentes regras gramaticais de diferentes idiomas). Esses exemplos *não estão* traduzidos, mas o texto explicativo está, então o significado deve ficar claro.

Nas tarefas de programação, você usará Python, e os exemplos usam Python 3.8.

Nesta seção, você precisará usar:

- **Conhecimentos de Python 3**.  Conhecimentos de programação em Python 3. Nesta lição, usaremos entrada de dados, loops, leitura de arquivos e arrays.
- **Visual Studio Code + extensão**. Usaremos o Visual Studio Code e sua extensão do Python. Você também pode usar a IDE Python de sua preferência.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) é uma biblioteca simplificada de processamento de texto para Python. Siga as instruções no site do TextBlob para instalá-la no seu sistema (instale também os corpora, conforme mostrado abaixo):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Dica: você pode executar Python diretamente nos ambientes do VS Code. Consulte a [documentação](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) para obter mais informações.

## Conversando com máquinas

A história das tentativas de fazer os computadores compreenderem a linguagem humana remonta a décadas atrás, e um dos primeiros cientistas a considerar o processamento de linguagem natural foi *Alan Turing*.

### O “teste de Turing”

Quando Turing pesquisava *inteligência artificial* na década de 1950, ele considerou se seria possível submeter um humano e um computador a um teste de conversação (por correspondência digitada) em que a pessoa não soubesse se estava conversando com outro ser humano ou com um computador.

Se, depois de uma conversa com certa duração, a pessoa não conseguisse determinar se as respostas vinham de um computador, seria possível dizer que o computador estava *pensando*?

### A inspiração: “o jogo da imitação”

A ideia veio de um jogo de festa chamado *O Jogo da Imitação* em que um interrogador fica sozinho em uma sala e precisa determinar qual de duas pessoas (em outra sala) é homem e qual é mulher. O interrogador pode enviar bilhetes e deve tentar pensar em perguntas cujas respostas por escrito revelem o gênero da pessoa misteriosa. É claro que os participantes na outra sala tentam enganar o interrogador respondendo às perguntas de maneira a induzi-lo ao erro ou confundi-lo, ao mesmo tempo que aparentam responder com sinceridade.

### Desenvolvimento da Eliza

Na década de 1960, um cientista do MIT chamado *Joseph Weizenbaum* desenvolveu [*Eliza*](https://wikipedia.org/wiki/ELIZA), uma “terapeuta” de computador que fazia perguntas à pessoa e dava a impressão de compreender as respostas. No entanto, embora Eliza pudesse analisar uma frase e identificar certas estruturas gramaticais e palavras-chave para dar uma resposta razoável, não se podia dizer que ela *compreendia* a frase. Se Eliza recebesse uma frase no formato "**Eu estou** <u>triste</u>”, talvez reorganizasse e substituísse palavras na frase para formar a resposta “Há quanto tempo você está **você esteve** <u>triste</u>". 

Isso dava a impressão de que Eliza compreendia a declaração e fazia uma pergunta relacionada, quando, na realidade, ela mudava o tempo verbal e acrescentava algumas palavras. Se Eliza não conseguisse identificar uma palavra-chave para a qual tivesse uma resposta, ela daria uma resposta aleatória que poderia servir para muitas declarações diferentes. Era fácil enganar Eliza; por exemplo, se alguém escrevesse "**Você é** uma <u>bicicleta</u>”, ela poderia responder “Há quanto tempo **eu sou** uma <u>bicicleta</u>?”, em vez de dar uma resposta mais ponderada.

[![Conversando com a Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Clique na imagem acima para assistir a um vídeo sobre o programa ELIZA original

> Observação: você pode ler a descrição original da [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) publicada em 1966, se tiver uma conta da ACM. Como alternativa, leia sobre Eliza na [Wikipédia](https://wikipedia.org/wiki/ELIZA)

## Exercício: programando um bot de conversação básico

Um bot de conversação, como a Eliza, é um programa que solicita a entrada do usuário e parece compreendê-la e responder de forma inteligente. Ao contrário da Eliza, nosso bot não terá várias regras para dar a impressão de manter uma conversa inteligente. Em vez disso, nosso bot terá apenas uma capacidade: manter a conversa em andamento com respostas aleatórias que poderiam funcionar em quase qualquer conversa trivial.

### O plano

Etapas para criar um bot de conversação:

1. Imprima instruções explicando ao usuário como interagir com o bot
2. Inicie um loop
   1. Aceite a entrada do usuário
   2. Se o usuário pedir para sair, encerre o programa
   3. Processe a entrada do usuário e determine uma resposta (neste caso, a resposta é uma escolha aleatória de uma lista de respostas genéricas possíveis)
   4. Imprima a resposta
3. volte à etapa 2

### Criando o bot

Vamos criar o bot agora. Começaremos definindo algumas frases.

1. Crie este bot em Python você mesmo, usando as seguintes respostas aleatórias:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Veja um exemplo de saída para orientar você (a entrada do usuário aparece nas linhas que começam com `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Uma possível solução para a tarefa é [aqui](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀 Desafio

Escolha um dos itens “Pare e considere” acima e tente implementá-lo em código ou escreva uma solução em papel usando pseudocódigo.

Na próxima lição, você aprenderá sobre várias outras abordagens para analisar linguagem natural e usar aprendizado de máquina.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Revisão e estudo individual

Confira as referências abaixo para continuar sua leitura.

### Referências

1. Schubert, Lenhart, “Linguística computacional”, *A Enciclopédia de Filosofia de Stanford* (Edição da primavera de 2020), Edward N. Zalta (org.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Universidade de Princeton, “Sobre o WordNet”. [WordNet](https://wordnet.princeton.edu/). Universidade de Princeton. 2010. 

## Tarefa 

[Pesquise um bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->