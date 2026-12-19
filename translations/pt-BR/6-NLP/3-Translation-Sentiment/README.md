# Tradução e análise de sentimentos com ML

Nas lições anteriores, você aprendeu a criar um bot básico usando `TextBlob`, uma biblioteca que incorpora ML nos bastidores para realizar tarefas básicas de PLN, como a extração de sintagmas nominais. Outro desafio importante na linguística computacional é a tradução precisa _de uma frase_ de um idioma falado ou escrito para outro.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/35)

A tradução é um problema muito difícil, agravado pelo fato de haver milhares de idiomas, cada um com regras gramaticais muito diferentes. Uma abordagem consiste em converter as regras formais da gramática de um idioma, como o inglês, em uma estrutura independente de idioma e, em seguida, traduzi-la convertendo-a de volta para outro idioma. Essa abordagem envolve as seguintes etapas:

1. **Identificação**. Identifique ou classifique as palavras no idioma de entrada como substantivos, verbos etc.
2. **Criar a tradução**. Produza uma tradução direta de cada palavra no formato do idioma de destino.

### Exemplo de frase, do inglês para o irlandês

Em inglês, a frase _Estou feliz_ tem três palavras, nesta ordem:

- **sujeito** (eu)
- **verbo** (sinto)
- **adjetivo** (feliz)

No entanto, no idioma irlandês, a mesma frase tem uma estrutura gramatical bem diferente: emoções como "*feliz*" ou "*triste*" são expressas como estando *sobre* você.

A expressão em inglês `I feel happy` em irlandês seria `Tá athas orm`. Uma *literal* tradução seria `Happy is upon me`.

Um falante de irlandês traduzindo para o inglês diria `I feel happy`, e não `Happy is upon me`, porque entende o significado da frase, mesmo que as palavras e a estrutura da frase sejam diferentes.

A ordem formal da frase em irlandês é:

- **verbo** (Tá, ou é)
- **adjetivo** (áthas, ou feliz)
- **sujeito** (orm, ou sobre mim)

## Tradução

Um programa de tradução ingênuo poderia traduzir apenas as palavras, ignorando a estrutura da frase.

✅ Se você aprendeu um segundo (ou terceiro idioma, ou mais) já adulto, talvez tenha começado pensando no seu idioma nativo, traduzindo mentalmente cada conceito palavra por palavra para o segundo idioma e, então, falando a tradução. É isso que programas de tradução computacional ingênuos fazem. É importante superar essa fase para alcançar a fluência!

A tradução ingênua leva a traduções (ruins e, às vezes, hilárias) : `I feel happy` é traduzido literalmente como `Mise bhraitheann athas` em irlandês. Isso significa (literalmente) `me feel happy` e não é uma frase válida em irlandês. Embora o inglês e o irlandês sejam idiomas falados em duas ilhas vizinhas, são idiomas bem diferentes, com estruturas gramaticais distintas.

> Você pode assistir a alguns vídeos sobre as tradições linguísticas irlandesas, como [este](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Abordagens de aprendizado de máquina

Até agora, você aprendeu sobre a abordagem de processamento de linguagem natural baseada em regras formais. Outra abordagem é ignorar o significado das palavras e _usar o aprendizado de máquina para detectar padrões_. Isso pode funcionar na tradução se você tiver muitos textos (um *corpus*) ou textos (*corpora*) nos idiomas de origem e de destino.

Por exemplo, considere o caso de *Orgulho e Preconceito*, um conhecido romance inglês escrito por Jane Austen em 1813. Se você consultar o livro em inglês e uma tradução humana do livro para *francês*, poderá detectar expressões em um idioma que são traduzidas _idiomaticamente_ para o outro. Você fará isso daqui a pouco.

Por exemplo, quando uma expressão em inglês como `I have no money` é traduzida literalmente para o francês, pode virar `Je n'ai pas de monnaie`. “Monnaie” é um falso cognato complicado em francês, pois “money” e “monnaie” não são sinônimos. Uma tradução melhor, que uma pessoa poderia fazer, seria `Je n'ai pas d'argent`, pois transmite melhor a ideia de que você não tem dinheiro (em vez de “troco”, que é o significado de “monnaie”).

![moeda](../../../../translated_images/pt-BR/monnaie.606c5fa8369d5c3b.webp)

> Imagem de [Jen Looper](https://twitter.com/jenlooper)

Se um modelo de ML tiver traduções humanas suficientes para ser treinado, ele poderá melhorar a precisão das traduções ao identificar padrões comuns em textos previamente traduzidos por falantes especialistas dos dois idiomas.

### Exercício opcional — tradução automática

`TextBlob.translate()` foi removido no TextBlob 0.18.0. Os exercícios locais de análise de sentimentos abaixo usam `TextBlob` e não precisam de um serviço de tradução. Se quiser explorar a tradução automática, você pode opcionalmente usar `GoogleTranslator` da biblioteca `deep-translator` .

A tradução ao vivo é opcional. Se você tiver acesso à internet e o Google Tradutor estiver disponível, instale as bibliotecas no ambiente Python ativo:

```bash
python -m pip install deep-translator textblob
```

Experimente a famosa primeira frase de **Orgulho e Preconceito**. A execução deste exemplo envia a frase ao serviço externo de tradução do Google. Portanto, use somente este texto publicado de Jane Austen; nunca envie textos pessoais, privados ou confidenciais:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

O Google Tradutor pode produzir uma tradução como: “C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Este é um exemplo ilustrativo, não o resultado da sua execução atual; o resultado exato pode mudar conforme o serviço seja atualizado.

Compare-a com a tradução francesa de 1932 do livro, feita por V. Leconte e Ch. Pressoir:

“C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

A versão de 1932 inclui detalhes que não estão na frase original. Use os exemplos para refletir sobre como as escolhas de tradução podem afetar o significado e o contexto; nem a tradução automática nem a humana é sempre melhor.

> O que está acontecendo aqui? Nos bastidores, `GoogleTranslator` usa o Google Tradutor, uma IA sofisticada capaz de analisar milhões de frases para prever as melhores sequências de palavras para cada tarefa. Este exemplo requer conexão com a internet, mas não uma chave de API. O texto é enviado a um serviço externo; portanto, não use textos confidenciais ou privados. A disponibilidade do serviço e os limites de uso podem afetar o exercício.

Se você não conseguir acessar o Google Tradutor, se ele estiver indisponível ou se tiver atingido o limite de uso, pule o exemplo ao vivo e use os dois exemplos acima. Não é necessário saber francês nem instalar uma biblioteca: a frase em inglês diz que se espera que um homem rico e solteiro queira uma esposa. O trecho de 1932 continua descrevendo os vizinhos que o consideram um possível marido para suas filhas. Esse contexto ajuda a discutir o significado, mas o tamanho, por si só, não demonstra precisão nem tom. Em seguida, reflita sobre estas perguntas:

- Quais ideias da frase em inglês aparecem em cada exemplo? Que ideia adicional aparece no trecho de 1932?
- Como esse contexto adicional afeta o significado e a precisão?
- O que você observa sobre o tamanho e a escolha de palavras? Quais avaliações sobre o significado exato ou o tom exigiriam conhecimento de francês?
- Acrescentar detalhes torna automaticamente uma tradução melhor? Por quê?

✅ Se a tradução ao vivo estiver disponível, experimente traduzir mais algumas frases. Compare os resultados com os exemplos fornecidos e discuta em que situações diferentes escolhas de tradução podem ser úteis.

## Análise de sentimentos

Outra área em que o aprendizado de máquina pode funcionar muito bem é a análise de sentimentos. Uma abordagem sem ML para analisar sentimentos consiste em identificar palavras e expressões “positivas” e “negativas”. Depois, diante de um novo texto, calcula-se o valor total das palavras positivas, negativas e neutras para identificar o sentimento geral. 

Essa abordagem pode ser facilmente enganada, como talvez você tenha visto na tarefa do Marvin: a frase `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` expressa sarcasmo e um sentimento negativo, mas o algoritmo simples identifica “great”, “wonderful” e “glad” como positivas, e “waste”, “lost” e “dark” como negativas. O sentimento geral é influenciado por essas palavras conflitantes.

✅ Pare um instante e pense em como nós, falantes, expressamos sarcasmo. A entonação tem um papel importante. Tente dizer a frase “Well, that film was awesome” de diferentes maneiras e perceba como sua voz transmite significado.

### Abordagens de ML

A abordagem de ML seria reunir manualmente textos positivos e negativos — tweets, críticas de filmes ou qualquer material em que uma pessoa tenha atribuído uma nota *e* uma opinião por escrito. Em seguida, técnicas de PLN podem ser aplicadas às opiniões e às notas para que surjam padrões (por exemplo, críticas positivas de filmes tendem a usar a expressão “digno de um Oscar” mais do que as negativas, e críticas positivas de restaurantes usam “gourmet” com muito mais frequência do que “nojento”).

> ⚖️ **Exemplo**: Se você trabalhasse no gabinete de um político e houvesse uma nova lei em debate, as pessoas poderiam enviar e-mails ao gabinete apoiando ou se opondo à lei. Digamos que sua tarefa seja ler os e-mails e separá-los em duas pilhas: *a favor* e *contra*. Se houvesse muitos e-mails, você poderia ficar sobrecarregado tentando ler todos. Não seria bom se um bot pudesse ler todos eles por você, entendê-los e dizer em qual pilha cada e-mail deveria ficar? 
> 
> Uma maneira de fazer isso é usar aprendizado de máquina. Você treinaria o modelo com uma parte dos e-mails *contra* e uma parte dos e-mails *a favor* . O modelo tenderia a associar expressões e palavras ao lado contrário ou ao lado favorável, *mas não entenderia o conteúdo*, apenas que certas palavras e padrões teriam maior probabilidade de aparecer em um e-mail *contrário* ou *favorável* . Você poderia testá-lo com alguns e-mails que não usou para treinar o modelo e verificar se ele chegaria à mesma conclusão que você. Então, quando estivesse satisfeito com a precisão do modelo, poderia processar e-mails futuros sem precisar ler cada um.

✅ Esse processo se parece com algum dos processos que você usou em lições anteriores?

## Exercício — frases e sentimentos

O sentimento é medido por uma *polaridade* de -1 a 1: -1 representa o sentimento mais negativo, e 1, o mais positivo. O sentimento também é medido com uma pontuação de 0 a 1 para objetividade (0) e subjetividade (1).

Dê outra olhada em *Orgulho e Preconceito*. de Jane Austen. O texto está disponível aqui, no [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). O exemplo abaixo mostra um programa curto que analisa o sentimento das primeiras e últimas frases do livro e exibe a polaridade e a subjetividade do sentimento/e a pontuação de objetividade.

Este exercício é executado localmente com TextBlob, incluído nos [requisitos do curso](../../../../requirements.txt). Se você for fazer apenas este exercício, instale-o `python -m pip install textblob` no ambiente ativo. Você não precisa baixar o livro nem `deep-translator` avaliar o sentimento dessas duas frases.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Leia os valores de `polarity` e `subjectivity` impressos ao lado de cada frase. Qual frase o TextBlob considera mais positiva? Compare essa escolha com a sua leitura das expressões *boa fortuna* e *mais calorosa gratidão*.

## Desafio — verifique a polaridade dos sentimentos

Sua tarefa é determinar, usando a polaridade dos sentimentos, se *Orgulho e Preconceito* tem mais frases absolutamente positivas do que absolutamente negativas. Para esta tarefa, você pode considerar que uma pontuação de polaridade igual a 1 ou -1 representa, respectivamente, um sentimento absolutamente positivo ou negativo.

**Etapas:**

1. Escolha **Plain Text UTF-8** na página do livro do [Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Salve o arquivo como `pride.txt` ao lado do notebook que você vai executar. Remova os metadados do início e do fim, deixando somente o texto do livro. Para este exercício com o livro inteiro, o TextBlob também precisa do tokenizador de frases em inglês do NLTK: execute `python -m nltk.downloader punkt_tab` uma vez no ambiente ativo.
2. Abra o arquivo no Python e extraia o conteúdo como uma string
3. Crie um TextBlob usando a string do livro
4. Analise cada frase do livro em um loop
   1. Se a polaridade for 1 ou -1, armazene a frase em um array ou lista de mensagens positivas ou negativas
5. Ao final, imprima todas as frases positivas e negativas (separadamente) e a quantidade de cada tipo.

Veja uma [solução de exemplo](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Verificação de conhecimentos

1. O sentimento se baseia nas palavras usadas na frase, mas será que o código *entende* as palavras?
2. Você acha que a polaridade dos sentimentos é precisa? Em outras palavras, você *concorda* com as pontuações?
   1. Em particular, você concorda ou discorda da polaridade absolutamente **positiva** das frases a seguir?
      * “Que pai excelente você tem, meninas!”, disse ela quando a porta se fechou.
      * “Seu exame do Sr. Darcy terminou, presumo”, disse a Srta. Bingley; “e, por favor, qual é o resultado?” “Estou perfeitamente convencida de que o Sr. Darcy não tem defeito algum.”
      * Como essas coisas acontecem de maneira tão maravilhosa!
      * Tenho a maior aversão do mundo a esse tipo de coisa.
      * Charlotte é uma excelente administradora, imagino.
      * “Isso é realmente encantador”!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. As próximas 3 frases receberam uma pontuação de sentimento absolutamente positivo, mas, ao analisá-las de perto, não são positivas. Por que a análise de sentimento as considerou positivas?
      * Feliz ficarei quando a estadia dele em Netherfield terminar!” “Eu queria poder dizer algo para consolá-la”, respondeu Elizabeth; “mas está totalmente fora do meu alcance.
      * Se ao menos eu pudesse vê-la feliz!
      * Nossa aflição, minha querida Lizzy, é muito grande.
   3. Você concorda ou discorda da polaridade absolutamente **negativa** das frases a seguir?
      - Todos estão enojados com o orgulho dele.
      - “Gostaria de saber como ele se comporta entre desconhecidos.” “Você vai descobrir — mas prepare-se para algo realmente terrível.
      - A pausa foi terrível para os sentimentos de Elizabeth.
      - Seria terrível!

✅ Qualquer admirador de Jane Austen sabe que ela costuma usar seus livros para criticar os aspectos mais ridículos da sociedade inglesa durante a Regência. Elizabeth Bennett, a personagem principal de *Orgulho e Preconceito*, é uma observadora perspicaz da sociedade (como a autora) e sua linguagem costuma ser repleta de nuances. Até o Sr. Darcy (o interesse amoroso da história) observa o uso brincalhão e provocador que Elizabeth faz da linguagem: "Já a conheço há tempo suficiente para saber que você se diverte muito, de vez em quando, expressando opiniões que, na verdade, não são suas."

---

## 🚀Desafio

Você consegue deixar o Marvin ainda melhor extraindo outros recursos da entrada do usuário?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Revisão e estudo individual

Há muitas maneiras de estimar o sentimento de um texto. Pense em aplicações empresariais que poderiam usar essa técnica e em como elas poderiam dar errado. Releia os *Orgulho e Preconceito* exemplos acima: que contexto ou nuances uma pontuação baseada em palavras não capta?

## Tarefa 

[Licença poética](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->