# Tarefas e técnicas comuns de processamento de linguagem natural

Para a maioria das *tarefas de processamento de linguagem natural* a ser processado, o texto precisa ser dividido, examinado e ter os resultados armazenados ou cruzados com regras e conjuntos de dados. Essas tarefas permitem que o programador deduza o _significado_ ou a _intenção_ ou apenas a _frequência_ de termos e palavras em um texto.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Vamos descobrir técnicas comuns usadas no processamento de texto. Combinadas ao aprendizado de máquina, essas técnicas ajudam você a analisar grandes volumes de texto com eficiência. No entanto, antes de aplicar o aprendizado de máquina a essas tarefas, vamos entender os problemas encontrados por um especialista em PLN.

## Tarefas comuns de PLN

Há diferentes maneiras de analisar um texto com o qual você está trabalhando. Existem tarefas que você pode realizar e, por meio delas, é possível compreender o texto e tirar conclusões. Geralmente, essas tarefas são realizadas em sequência.

### Tokenização

Provavelmente, a primeira coisa que a maioria dos algoritmos de PLN precisa fazer é dividir o texto em tokens, ou palavras. Embora isso pareça simples, levar em conta a pontuação e os delimitadores de palavras e frases de diferentes idiomas pode ser complicado. Talvez seja necessário usar vários métodos para determinar as separações.

![tokenização](../../../../translated_images/pt-BR/tokenization.1641a160c66cd2d9.webp)
> Tokenização de uma frase de **Orgulho e Preconceito**. Infográfico por [Jen Looper](https://twitter.com/jenlooper)

### Embeddings

[Embeddings de palavras](https://wikipedia.org/wiki/Word_embedding) são uma maneira de converter seus dados de texto em números. Os embeddings são gerados de modo que palavras com significados semelhantes ou usadas em conjunto fiquem agrupadas.

![embeddings de palavras](../../../../translated_images/pt-BR/embedding.2cf8953c4b3101d1.webp)
> “Tenho o maior respeito pelos seus nervos; eles são meus velhos amigos.” — Embeddings de palavras de uma frase de **Orgulho e Preconceito**. Infográfico por [Jen Looper](https://twitter.com/jenlooper)

✅ Experimente [esta ferramenta interessante](https://projector.tensorflow.org/) para explorar embeddings de palavras. Ao clicar em uma palavra, são exibidos grupos de palavras semelhantes: “toy” fica agrupada com “disney”, “lego”, “playstation” e “console”.

### Análise sintática e etiquetagem morfossintática

Toda palavra que foi tokenizada pode receber uma etiqueta de classe gramatical — substantivo, verbo ou adjetivo. A frase `the quick red fox jumped over the lazy brown dog` pode receber as etiquetas morfossintáticas fox = substantivo, jumped = verbo.

![análise sintática](../../../../translated_images/pt-BR/parse.d0c5bbe1106eae8f.webp)

> Análise sintática de uma frase de **Orgulho e Preconceito**. Infográfico por [Jen Looper](https://twitter.com/jenlooper)

A análise sintática identifica quais palavras estão relacionadas entre si em uma frase — por exemplo, `the quick red fox jumped` é uma sequência de adjetivo-substantivo-verbo, diferente da sequência `lazy brown dog` .  

### Frequências de palavras e frases

Um procedimento útil ao analisar um grande conjunto de textos é criar um dicionário com cada palavra ou frase de interesse e a frequência com que aparece. A frase `the quick red fox jumped over the lazy brown dog` tem frequência de palavra igual a 2 para o artigo “the”.

Vamos ver um exemplo de texto em que contamos a frequência das palavras. O poema The Winners, de Rudyard Kipling, contém o seguinte verso:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Como as frequências de frases podem ignorar ou diferenciar maiúsculas e minúsculas, conforme necessário, a frase `a friend` tem frequência igual a 2 e `the` tem frequência igual a 6, e `travels` tem frequência igual a 2.

### N-gramas

Um texto pode ser dividido em sequências de palavras de tamanho fixo: uma palavra (unigrama), duas palavras (bigrama), três palavras (trigrama) ou qualquer quantidade de palavras (n-grama).

Por exemplo, `the quick red fox jumped over the lazy brown dog` com uma pontuação de n-grama igual a 2, produz os seguintes n-gramas:

1. a rápida 
2. rápida raposa 
3. raposa vermelha
4. vermelha saltou 
5. saltou sobre 
6. sobre o 
7. o preguiçoso 
8. preguiçoso cachorro 
9. cachorro marrom

Talvez seja mais fácil visualizar isso como uma caixa deslizante sobre a frase. Veja aqui os n-gramas de 3 palavras, com o n-grama em negrito em cada frase:

1.   <u>**a rápida raposa**</u> vermelha saltou sobre o preguiçoso cachorro marrom
2.   a **<u>rápida raposa vermelha</u>** saltou sobre o preguiçoso cachorro marrom
3.   a rápida **<u>raposa vermelha saltou</u>** sobre o preguiçoso cachorro marrom
4.   a rápida raposa **<u>vermelha saltou sobre</u>** o preguiçoso cachorro marrom
5.   a rápida raposa vermelha **<u>saltou sobre o</u>** preguiçoso cachorro marrom
6.   a rápida raposa vermelha saltou **<u>sobre o preguiçoso</u>** cachorro marrom
7.   a rápida raposa vermelha saltou sobre <u>**o preguiçoso cachorro**</u> marrom
8.   a rápida raposa vermelha saltou sobre o **<u>preguiçoso cachorro marrom</u>**

![janela deslizante de n-gramas](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Valor de n-grama 3: infográfico por [Jen Looper](https://twitter.com/jenlooper)

### Extração de sintagmas nominais

Na maioria das frases, há um substantivo que é o sujeito ou o objeto da frase. Em inglês, muitas vezes é possível identificá-lo porque vem precedido de “a”, “an” ou “the”. Identificar o sujeito ou o objeto de uma frase por meio da “extração do sintagma nominal” é uma tarefa comum em PLN quando se tenta compreender o significado de uma frase.

✅ Na frase “Não consigo me lembrar da hora, nem do lugar, nem do olhar ou das palavras que lançaram os alicerces. Faz tanto tempo. Eu já estava no meio de tudo antes de perceber que havia começado.”, você consegue identificar os sintagmas nominais?

Na frase `the quick red fox jumped over the lazy brown dog` há 2 sintagmas nominais: **raposa vermelha rápida** e **cachorro marrom preguiçoso**.

### Análise de sentimentos

Uma frase ou texto pode ser analisado para determinar o sentimento, ou seja, o quanto é *positivo* ou *negativo* . O sentimento é medido pela *polaridade* e pela *objetividade/subjetividade*. A polaridade é medida de -1,0 a 1,0 (de negativo a positivo) e de 0,0 a 1,0 (de mais objetivo a mais subjetivo).

✅ Mais adiante, você aprenderá que existem diferentes maneiras de determinar o sentimento usando aprendizado de máquina. Uma delas é usar uma lista de palavras e frases classificadas como positivas ou negativas por um especialista humano e aplicar esse modelo ao texto para calcular uma pontuação de polaridade. Você consegue perceber em quais circunstâncias isso funcionaria bem e em quais funcionaria menos?

As ferramentas de PLN aprendem padrões com o texto usado para treiná-las, por isso podem funcionar de maneira diferente entre idiomas, dialetos e contextos culturais. Uma pontuação de sentimento pode não detectar sarcasmo, expressões idiomáticas, negações ou o contexto da conversa. Considere a pontuação uma pista a investigar, não um julgamento sobre uma pessoa.

### Flexão

A flexão permite obter o singular ou o plural de uma palavra.

### Lematização

Um *lema* é a forma básica ou entrada de dicionário de um conjunto de palavras; por exemplo, *voou*, *voa*, *voando* têm como lema o verbo *voar*.

Também existem bancos de dados úteis para quem pesquisa PLN, entre eles:

### WordNet

[WordNet](https://wordnet.princeton.edu/) é um banco de dados de palavras, sinônimos, antônimos e muitos outros detalhes de cada palavra em diversos idiomas. É extremamente útil para criar traduções, corretores ortográficos ou ferramentas linguísticas de qualquer tipo.

## Bibliotecas de PLN

Felizmente, você não precisa criar todas essas técnicas por conta própria, pois há excelentes bibliotecas Python disponíveis que as tornam muito mais acessíveis a desenvolvedores sem especialização em processamento de linguagem natural ou aprendizado de máquina. As próximas lições incluem mais exemplos dessas bibliotecas, mas aqui você aprenderá alguns exemplos úteis para ajudar na próxima tarefa.

### Exercício — usando a biblioteca `TextBlob` library

Vamos usar uma biblioteca chamada TextBlob, que oferece APIs úteis para realizar esse tipo de tarefa. O TextBlob “se apoia nos ombros de gigantes: [NLTK](https://nltk.org) e [pattern](https://github.com/clips/pattern), e funciona bem com ambas”. Sua API incorpora uma quantidade considerável de aprendizado de máquina.

> Observação: há um guia útil de [início rápido](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) disponível para o TextBlob, recomendado para desenvolvedores Python experientes 

Ao tentar identificar *sintagmas nominais*, o TextBlob oferece várias opções de extratores para encontrar sintagmas nominais. 

1. Confira `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > O que está acontecendo aqui? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) é “um extrator de sintagmas nominais que usa análise de constituintes treinada com o corpus de treinamento ConLL-2000”. ConLL-2000 se refere à Conferência de 2000 sobre Aprendizado Computacional de Linguagem Natural. Todos os anos, a conferência promovia um workshop para abordar um problema difícil de PLN e, em 2000, o tema foi a identificação de sintagmas nominais. Um modelo foi treinado com o Wall Street Journal, usando “as seções 15 a 18 como dados de treinamento (211.727 tokens) e a seção 20 como dados de teste (47.377 tokens)”. Você pode ler o [artigo da tarefa compartilhada](https://aclanthology.org/W00-0726/) e os [resultados](https://ifarm.nl/erikt/research/np-chunking.html).

### Desafio — aprimorando seu bot com PLN

Na lição anterior, você criou um bot de perguntas e respostas bem simples. Agora, você vai deixar Marvin um pouco mais empático, analisando o sentimento da entrada do usuário e imprimindo uma resposta correspondente. Você também precisará identificar um `noun_phrase` e perguntar sobre ele.

Etapas para criar um bot de conversa melhor:

1. Imprima instruções que orientem o usuário sobre como interagir com o bot
2. Inicie um loop 
   1. Aceite a entrada do usuário
   2. Se o usuário pedir para sair, encerre o loop
   3. Processe a entrada do usuário e determine uma resposta apropriada ao sentimento
   4. Se um sintagma nominal for detectado no texto, passe-o para o plural e peça mais informações sobre esse assunto
   5. Imprima a resposta
3. volte à etapa 2

Veja aqui um trecho de código para determinar o sentimento usando TextBlob. Observe que há apenas quatro *níveis* de resposta ao sentimento (mas você pode adicionar mais, se quiser):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Veja aqui um exemplo de saída para orientar você (a entrada do usuário aparece nas linhas que começam com >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Uma possível solução para a tarefa é [aqui](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Verificação de conhecimentos

1. Você acha que as respostas empáticas poderiam “enganar” alguém, fazendo essa pessoa pensar que o bot realmente a entendeu?
2. Identificar o sintagma nominal deixa o bot mais “convincente”?
3. Por que seria útil extrair um “sintagma nominal” de uma frase?

---

Implemente o bot da verificação de conhecimentos anterior e teste-o com uma pessoa amiga. Ele consegue enganá-la? Você consegue deixar seu bot mais “convincente”?

## 🚀Desafio

Escolha uma tarefa da verificação de conhecimentos anterior e tente implementá-la. Teste o bot com uma pessoa amiga. Ele consegue enganá-la? Você consegue deixar seu bot mais “convincente”?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Revisão e estudo individual

Nas próximas lições, você aprenderá mais sobre análise de sentimentos. Pesquise essa técnica interessante em artigos como estes, no [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Tarefa 

[Faça um bot responder](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->