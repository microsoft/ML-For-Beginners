# Introdução ao processamento de linguagem natural

Esta lição aborda uma breve história e conceitos importantes de *processamento de linguagem natural*, um subcampo da *linguística computacional*.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introdução

O PLN, como é vulgarmente conhecido, é uma das áreas mais conhecidas em que a aprendizagem automática foi aplicada e utilizada em software de produção.

✅ Consegue lembrar-se de algum software que utilize todos os dias e que provavelmente inclua PLN? E os programas de processamento de texto ou as aplicações móveis que utiliza regularmente?

Vai aprender sobre:

- **A ideia de línguas**. Como as línguas se desenvolveram e quais têm sido as principais áreas de estudo.
- **Definições e conceitos**. Também vai aprender definições e conceitos sobre a forma como os computadores processam texto, incluindo análise sintática, gramática e identificação de substantivos e verbos. Esta lição inclui algumas tarefas de programação e apresenta vários conceitos importantes que aprenderá a programar nas lições seguintes.

## Linguística computacional

A linguística computacional é uma área de investigação e desenvolvimento que existe há muitas décadas e que estuda como os computadores podem trabalhar com as línguas e até compreendê-las, traduzi-las e comunicar através delas. O processamento de linguagem natural (PLN) é uma área relacionada, centrada na forma como os computadores podem processar línguas «naturais», ou humanas.

### Exemplo — ditado no telemóvel

Se alguma vez ditou texto para o telemóvel em vez de o escrever, ou fez uma pergunta a um assistente virtual, a sua fala foi convertida em texto e, depois, processada ou *analisada* a partir da língua que falou. Em seguida, as palavras-chave detetadas foram processadas e convertidas num formato que o telemóvel ou o assistente pudesse compreender e com o qual pudesse agir.

![compreensão](../../../../translated_images/pt-PT/comprehension.619708fc5959b0f6.webp)
> A verdadeira compreensão linguística é difícil! Imagem de [Jen Looper](https://twitter.com/jenlooper)

### Como é que esta tecnologia é possível?

Isto é possível porque alguém escreveu um programa de computador para o fazer. Há algumas décadas, alguns escritores de ficção científica previram que as pessoas falariam sobretudo com os computadores e que estes compreenderiam sempre exatamente o que queriam dizer. Infelizmente, revelou-se um problema mais difícil do que muitos imaginavam e, embora hoje seja muito mais bem compreendido, continuam a existir desafios significativos para alcançar um processamento de linguagem natural «perfeito» no que diz respeito à compreensão do significado de uma frase. Este problema é particularmente difícil quando se trata de compreender o humor ou detetar emoções como o sarcasmo numa frase.

Nesta altura, talvez se esteja a lembrar das aulas em que o professor abordava as partes da gramática de uma frase. Em alguns países, os alunos estudam gramática e linguística como disciplinas específicas, mas em muitos países estes temas fazem parte da aprendizagem de uma língua: quer da língua materna, no ensino básico, ao (aprender a ler e a escrever) quer, eventualmente, de uma segunda língua, no ensino pós-primário ou secundário. Não se preocupe se não for especialista em distinguir substantivos de verbos ou advérbios de adjetivos!

Se tem dificuldade em distinguir o *presente simples* do *presente contínuo*, não está só. É algo que representa um desafio para muitas pessoas, incluindo falantes nativos de uma língua. A boa notícia é que os computadores são muito bons a aplicar regras formais e vai aprender a escrever código capaz de *analisar* uma frase tão bem como um ser humano. O maior desafio, que irá explorar mais tarde, é compreender o *significado*, e o *sentimento*, de uma frase.

## Pré-requisitos

O principal pré-requisito para esta lição é conseguir ler e compreender a língua em que está escrita. Não há problemas de matemática nem equações para resolver. Embora o autor original tenha escrito esta lição em inglês, ela também foi traduzida para outras línguas, pelo que poderá estar a ler uma tradução. Há exemplos em que são utilizadas várias línguas diferentes (para comparar as regras gramaticais das diferentes línguas). Estes exemplos *não estão* traduzidos, mas o texto explicativo está, pelo que o significado deverá ser claro.

Nas tarefas de programação, vai utilizar Python e os exemplos usam Python 3.8.

Nesta secção, vai precisar de utilizar:

- **Conhecimentos de Python 3**.  Conhecimentos de programação em Python 3. Nesta lição, são utilizados dados de entrada, ciclos, leitura de ficheiros e matrizes.
- **Visual Studio Code + extensão**. Vamos utilizar o Visual Studio Code e a respetiva extensão Python. Também pode utilizar o IDE Python que preferir.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) é uma biblioteca simplificada de processamento de texto para Python. Siga as instruções no site do TextBlob para o instalar no seu sistema (instale também os corpora, como indicado abaixo):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Dica: pode executar Python diretamente em ambientes do VS Code. Consulte a [documentação](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) para obter mais informações.

## Falar com máquinas

A história das tentativas de fazer os computadores compreenderem a linguagem humana remonta a várias décadas, e um dos primeiros cientistas a debruçar-se sobre o processamento de linguagem natural foi *Alan Turing*.

### O «teste de Turing»

Quando Turing investigava a *inteligência artificial* na década de 1950, ponderou se seria possível propor um teste de conversação a um ser humano e a um computador (através de correspondência escrita) em que o ser humano não soubesse se estava a conversar com outra pessoa ou com um computador.

Se, após uma conversa de determinada duração, o ser humano não conseguisse perceber se as respostas eram dadas por um computador, poder-se-ia dizer que o computador estava *a pensar*?

### A inspiração — «o jogo da imitação»

A ideia surgiu de um jogo de salão chamado *O Jogo da Imitação* em que um interrogador fica sozinho numa sala e tem de determinar qual de duas pessoas (noutra sala) é homem e qual é mulher. O interrogador pode enviar notas e tem de tentar formular perguntas cujas respostas escritas revelem o género da pessoa misteriosa. Naturalmente, os participantes na outra sala tentam enganar o interrogador, respondendo de forma a induzi-lo em erro ou confundi-lo, ao mesmo tempo que dão a impressão de responder honestamente.

### Desenvolvimento da Eliza

Na década de 1960, um cientista do MIT chamado *Joseph Weizenbaum* desenvolveu [*Eliza*](https://wikipedia.org/wiki/ELIZA), uma «terapeuta» informática que fazia perguntas ao ser humano e dava a impressão de compreender as respostas. No entanto, embora Eliza conseguisse analisar uma frase e identificar determinadas estruturas gramaticais e palavras-chave para dar uma resposta razoável, não se podia dizer que *compreendesse* a frase. Se fosse apresentada a Eliza uma frase no formato "**Estou** <u>triste</u>”, poderia reorganizar e substituir palavras da frase para formular a resposta «Há quanto tempo **tem estado** <u>triste</u>". 

?». Isto dava a impressão de que Eliza compreendia a afirmação e fazia uma pergunta de seguimento, quando, na realidade, alterava o tempo verbal e acrescentava algumas palavras. Se Eliza não identificasse uma palavra-chave para a qual tivesse uma resposta, dava uma resposta aleatória que poderia ser adequada a muitas afirmações diferentes. Era fácil enganar Eliza; por exemplo, se um utilizador escrevesse "**És** uma <u>bicicleta</u>”, poderia responder «Há quanto tempo sou uma **bicicleta** uma <u>bicicleta</u>?», em vez de dar uma resposta mais ponderada.

[![A conversar com a Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Clique na imagem acima para ver um vídeo sobre o programa ELIZA original

> Nota: pode ler a descrição original da [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) publicada em 1966 se tiver uma conta ACM. Em alternativa, leia sobre a Eliza na [Wikipédia](https://wikipedia.org/wiki/ELIZA)

## Exercício — programar um bot de conversação básico

Um bot de conversação, como a Eliza, é um programa que solicita a introdução de texto pelo utilizador e parece compreender e responder de forma inteligente. Ao contrário da Eliza, o nosso bot não terá várias regras que lhe deem a aparência de manter uma conversa inteligente. Em vez disso, o nosso bot terá apenas uma capacidade: manter a conversa em andamento com respostas aleatórias que poderiam servir em quase qualquer conversa trivial.

### O plano

Passos para criar um bot de conversação:

1. Apresente instruções que expliquem ao utilizador como interagir com o bot
2. Inicie um ciclo
   1. Aceite a introdução de texto pelo utilizador
   2. Se o utilizador tiver pedido para sair, saia
   3. Processe a introdução do utilizador e determine a resposta (neste caso, a resposta é escolhida aleatoriamente de uma lista de respostas genéricas possíveis)
   4. Apresente a resposta
3. volte ao passo 2

### Criar o bot

Vamos criar o bot. Começaremos por definir algumas frases.

1. Crie este bot em Python, com as seguintes respostas aleatórias:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Segue-se um exemplo de resultado para servir de orientação (a introdução do utilizador aparece nas linhas que começam por `>`):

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

## 🚀Desafio

Escolha um dos elementos «Pare e reflita» acima e tente implementá-lo em código ou escreva uma solução em papel utilizando pseudocódigo.

Na próxima lição, vai aprender outras abordagens à análise de linguagem natural e à aprendizagem automática.

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Revisão e estudo autónomo

Consulte as referências abaixo para aprofundar o tema.

### Referências

1. Schubert, Lenhart, «Linguística computacional», *A Enciclopédia de Filosofia de Stanford* (Edição da primavera de 2020), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Universidade de Princeton, «Sobre a WordNet». [WordNet](https://wordnet.princeton.edu/). Universidade de Princeton. 2010. 

## Trabalho 

[Pesquise um bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->