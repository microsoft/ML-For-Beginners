# Revisão da integridade do repositório

Data da revisão: **9 de dezembro de 2026**. Referência original: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. As correções posteriores e as validações candidatas utilizaram os ramos identificados individualmente abaixo; esta **não é** uma certificação única e limpa, após as correções, de todos os tutoriais.

A revisão seguiu `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, e `TROUBLESHOOTING.md`. O checkout esparso excluiu os ficheiros gerados `translations/` e `translated_images/`. As correções visam apenas as fontes em inglês; as traduções geradas do currículo têm de ser sincronizadas novamente através do Co-op Translator. Foram preservados os autores, os agradecimentos, o licenciamento e os marcadores de posição dos exercícios dos alunos existentes.

## 1. Resumo executivo

**Estado geral: 5/10, provisório.** Trata-se de uma avaliação dos responsáveis pela manutenção, não de uma pontuação estatística de qualidade. A execução, a precisão técnica, as ligações, a validação de segurança e a automatização da manutenção recebem, cada uma, 1/2: foram verificadas melhorias materiais, mas nenhuma destas áreas está totalmente aprovada. A pontuação não deve ser interpretada como aprovação de uma versão.

O registo inicial de execução contém **51 notebooks: 20 passaram, 22 falharam e 9 ficaram bloqueados por indisponibilidade de R**. Dos 42 notebooks Python, 20 foram concluídos inicialmente; os exercícios vazios estão incluídos nestas contagens brutas. Reexecuções direcionadas verificaram posteriormente as soluções corrigidas, a estrutura inicial restaurada, previsões reais do Flask, inferência ONNX, a aplicação de questionários e a navegação do Docsify. Um exercício inicial vazio que passa é apenas um teste básico de execução do analisador/e não a conclusão da respetiva lição.

Foram abertas nove PRs com correções específicas. Posteriormente, o GitHub indicou que as nove foram integradas; essas integrações ocorreram fora dos comandos de integração desta sessão. Todas as 25 PRs abertas preexistentes foram revistas com proteção do cabeçalho; duas revisões de execução foram atualizadas depois de terminarem as respetivas execuções longas. Os sete problemas originais continuam abertos, com decisões e comentários redigidos abaixo.

### 10 principais riscos e decisões pendentes

1. **Fuga de dados na avaliação:** os dados de classificação são reamostrados antes da divisão entre treino/e teste na fonte original. #1069 é a correção substancial; a validação Python combinada com #1070 passou, mas ainda requer revisão dos responsáveis pela manutenção.
2. **Qualificação incompleta entre linguagens:** nove notebooks R e nove fontes Rmd não foram executados nem/renderizados. A compatibilidade dos pacotes R e o HTML gerado por R não podem ser certificados com execuções Python.
3. **APIs de reforço obsoletas:** #a solução Gymnasium de 1087 é executada, mas a migração continua a ser uma PR funcional existente que requer revisão. Uma execução estocástica obteve uma recompensa média de 190.17; não demonstrou que o CartPole-v1 foi resolvido.
4. **Pendências de segurança por resolver:** a referência continha 26 alertas do Dependabot e 60 alertas de análise de código. As auditorias locais sem problemas em ambientes selecionados não resolvem esses alertas nem comprovam a segurança de todo o repositório.
5. **HTML R gerado:** 57 alertas de análise de código dizem respeito ao HTML R gerado/e ao conteúdo de fornecedores. Volte a gerar com uma cadeia de ferramentas R suportada e execute novamente a análise; não edite manualmente as bibliotecas/minificadas incluídas.
6. **Pré-requisitos de dados externos:** as soluções das avaliações de hotéis requerem o conjunto de dados Kaggle e os ficheiros derivados obtidos separadamente. Não foram contornados quaisquer requisitos de autenticação, licenciamento ou transferência do conjunto de dados.
7. **Semântica ARIMA:** horária/a compatibilidade dos tensores foi corrigida, mas o horizonte do README e as/correções dos eixos em #1072 continuam a ser uma decisão de revisão separada. Não integre a tabela de destinos extra em #1065.
8. **Pendências de ligações:** 29 destinos externos únicos devolveram inicialmente os códigos 404/410, e não foi possível verificar 32. Foram substituídos onze endpoints desativados de questionários R, mas a verificação integral das ligações não foi repetida numa única revisão final combinada.
9. **Gates automatizados incompletos:** os fluxos de compilação atuais não qualificam todas as soluções Python e/R, pré-requisitos dos conjuntos de dados e ligações em cada PR. A integração automática do repositório está desativada; não foi contornada.
10. **A proveniência das versões continua a usar artefactos de modelo:** a ligação de saída SLSA foi corrigida, mas o fluxo de trabalho continua a criar artefactos de marcador de posição. Um responsável pela manutenção tem de selecionar os conteúdos reais da versão ou desativar o modelo não utilizado.

### Ambiente e cobertura

| Área | Resultado medido |
|---|---|
| Python | Ambiente isolado Python 3.11.14; execução das fontes em cópias descartáveis |
| Pilha principal testada | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Outros ambientes de execução testados | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / contentor | `Rscript` indisponível; o motor Linux do Docker também estava indisponível. Não se afirma que tenha sido feita uma compilação com R 4.x ou devcontainer |
| Integridade dos questionários | 52 IDs de questionários em inglês, 156 perguntas, exatamente uma chave de resposta por pergunta |
| Inventário de ligações | 1 409 ocorrências de ligações extraídas; 570 URLs externas únicas: 509 bem-sucedidas, 29 com HTTP 404/410, 32 bloqueadas/não verificadas; quatro destinos internos realmente inexistentes |
| Docsify | Versão 4.13.1 renderizada; a barra lateral da raiz tinha 19 ligações; a navegação da lição sobre ferramentas de regressão foi renderizada com 15 ligações na barra lateral e IDs de questionários até 9/10 |
| Revisão de conteúdo | Revisão técnica direcionada de falhas, APIs, ordem de avaliação, semântica das previsões e questionários; não é uma verificação independente exaustiva de todas as afirmações em prosa, gráficos ou atribuições de autoria |

Dependências/o inventário de importações inclui auxiliares Python e células dos notebooks, o manifesto de requisitos Python, ambos os manifestos npm/e ficheiros de bloqueio, bem como declarações de bibliotecas R. As contagens e as APIs obsoletas abaixo são mais fiáveis do que presumir que cada dependência declarada está fixada numa versão ou foi testada de forma independente.

## 2. Resultados por lição

A tabela distingue uma solução executada de um exercício inicial que contém exercícios. **R bloqueado** significa que nem o notebook R nem o Rmd correspondente foram qualificados. **N/A** significa que não existe um notebook correspondente nessa lição, não que o respetivo texto tenha sido certificado de forma independente.

A coluna de ligações quebradas conta os destinos externos únicos que devolveram 404/ou 410 na captura original dessa árvore de lições. Zero não exclui pedidos bloqueados, conteúdo com falsos 404, ligações genéricas à página inicial dos questionários ou destinos internos inexistentes. Todos os 26 pares de questionários dos README das lições em inglês foram corrigidos e comparados com os títulos ativos em #1097.

| Lição | Execuções (Py/R) | Problemas de precisão / limitações | APIs desatualizadas | Ligações quebradas, referência | Ação |
|---|---|---|---|---:|---|
| 1. Introdução à aprendizagem automática | N/A / N/A | Três conceitos do questionário precisavam de uma formulação mais precisa; não se afirma que toda a aprendizagem automática simula um cérebro | Nenhum estabelecido na revisão direcionada do texto | 0 | #1104 altera quatro textos de questionários em inglês |
| 2. História da aprendizagem automática | N/A / N/A | Não foi identificado qualquer defeito técnico específico; as afirmações históricas não foram pesquisadas exaustivamente em fontes | N/A | 0 | Ligações dos questionários corrigidas; manter o acompanhamento da revisão de conteúdo |
| 3. Equidade | N/A / N/A | As substituições de recursos de IA responsável foram verificadas de forma independente | Destinos de recursos desativados | 0 | #1046 revisto; integração automática rejeitada pela política do repositório |
| 4. Técnicas de aprendizagem automática | N/A / N/A | Não foi identificado qualquer defeito específico; não constitui uma certificação completa da precisão | N/A | 0 | Ligações dos questionários corrigidas |
| 5. Ferramentas de regressão | A solução passou; o teste básico do exercício inicial restaurado também passou / R bloqueado | O exercício inicial vazio tem de continuar a ser um exercício, não uma solução copiada | Nenhum que bloqueie a solução Python | 1 | #1096 integrada; ainda é necessária validação R |
| 6. Dados de regressão | Exercício inicial Python/solução passou / R bloqueado | Não foi identificado nenhum novo defeito de execução | Não foi encontrada nenhuma API Python que bloqueasse | 0 | Manter a distinção entre o resultado da solução e o exercício para principiantes |
| 7. Regressão / polinomial | Python passou / R bloqueado | A substituição proposta em #1057 aponta para uma secção sobre transformação logarítmica | Ligação a um recurso, não a uma API de modelo | 3 | Foi publicada uma sugestão de âncora para polinómios; #1048 abrange várias ligações R/e imagens |
| 8. Regressão logística | Python passou / R bloqueado | Não foi identificado nenhum novo defeito de execução | O destino da documentação pandas foi removido e precisa de uma substituição correspondente | 1 | Preservar a semântica do modelo; concluir a qualificação de R e das/ligações |
| 9. Aplicação Web UFO | A solução passou; o teste básico do exercício inicial também passou / N/A | Previsão real/os testes da ordem das características passaram após as correções de/validação e configuração; não há qualquer afirmação sobre a precisão | Persistem avisos no notebook de treino inalterado | 0 | #1096 e #1100 integradas |
| 10. Introdução à classificação | A solução passou; também foi novamente executada com as correções candidatas / R bloqueado | O SMOTE tem de ser aplicado depois da divisão dos dados originais; o CSV antigo equilibrado tem de ser gerado novamente | Correção da ordem de avaliação, não apenas da sintaxe | 2 | #1069 revisto; quatro execuções combinadas da solução Python passaram |
| 11. Primeiros classificadores | A referência falhou; a solução candidata passou / R bloqueado | Preservar a intenção explícita de OvR, removendo o argumento obsoleto | Removido `multi_class` | 3 | #1070 + #A execução combinada de 1069 passou; não é CI independente no cabeçalho da PR |
| 12. Mais classificadores | A solução passou; a nova execução candidata também passou / R bloqueado | Herdado dos dados de classificação/problema na ordem de avaliação | Não foi identificada nenhuma API bloqueante separada | 2 | #1069; R e as ligações às fontes ainda precisam de ser qualificadas |
| 13. Classificação aplicada | A solução passou; a inferência ONNX nativa e no navegador passou / N/A | A mesma preocupação com a fuga de dados; o teste básico de inferência não valida a precisão | O ambiente de execução CDN do navegador existente também carregou o modelo | 0 | #1069 revisto; o vetor de molho de soja produziu resultados `japanese` em ambos os ambientes de execução |
| 14. Visualização de agrupamentos | A referência falhou; a solução completa corrigida passou / R bloqueado | Restringir a correlação a características numéricas | `corr` tipos mistos; seaborn `FacetGrid(size=...)` | 3 | #1098 integrada; invariantes numéricos do/gráfico passaram |
| 15. K-means | A referência falhou; a solução completa corrigida passou / R bloqueado | O notebook de teste classifica incorretamente um alvo contínuo; não foi reformulado intencionalmente | seaborn posicional `lineplot`; célula de prosa identificada como Python | 2 | #1098 integrada; verificações do cotovelo e dos/agrupamentos passaram; o notebook de teste requer uma decisão de modelação |
| 16. Introdução ao PLN | N/A / N/A | É necessário instalar os recursos NLTK, além dos pacotes Python | Corpus/pré-requisitos de recursos | 0 | Não confundir a instalação de pacotes com a instalação de um corpus |
| 17. Tarefas de PLN | N/A / N/A | Não se afirma a execução direcionada dos exemplos que contêm apenas prosa | Recurso de corpus externo desativado/destino do recurso | 1 | Selecionar uma substituição para o recurso |
| 18. Tradução / de sentimento | A referência não tinha texto local; as seis células da solução passaram posteriormente com os pré-requisitos / N/A | Livro de domínio público + `punkt_tab` necessário; o serviço de tradução substituto devolveu um erro de limitação de pedidos | Removido `TextBlob.translate()` da prosa | 0 | #1071/#1062 revisto; aprovação da dependência pendente em privado |
| 19. Avaliações de hotéis 1 | O teste básico do exercício inicial passou; a solução ficou bloqueada por pré-requisitos / N/A | É necessário o conjunto de dados Kaggle; a solução completa não foi qualificada | Nenhuma conclusão sobre APIs além do bloqueio por dados | 0 | #1096 integrada; obter um conjunto de dados permitido e repetir a execução |
| 20. Avaliações de hotéis 2 | O teste básico do exercício inicial passou; três soluções ficaram bloqueadas por pré-requisitos / N/A | É necessário o conjunto de dados de hotéis/filtrado da fonte; a precisão do resultado não foi verificada | Nenhuma conclusão sobre APIs além do bloqueio por dados | 0 | #1096 integrada; executar todas as etapas após a preparação permitida dos dados |
| 21. Introdução às séries temporais | A referência falhou; a solução completa corrigida passou em 46,25 s / N/A | Foi verificada a preservação exata das 26 304 linhas de entrada | Frequência horária em maiúsculas | 0 | #1101 integrada; todas as cópias auxiliares incluídas |
| 22. ARIMA | A referência falhou; a solução completa de compatibilidade passou em 581,67 s / N/A | Horizonte/da prosa/o problema dos eixos continua a ser separado; o MAPE comunicado depende da execução | `H` frequência, removida `as_matrix` | 0 | #1101 integrada; #1072 revisto, #1065 com alterações solicitadas |
| 23. SVR | A referência falhou; a solução passou em 45,81 s / N/A | O notebook funcional termina intencionalmente em `x_train, y_train = None`; não é um defeito de uma solução concluída | Removido `as_matrix`, predefinições horárias | 0 | #1101 integrada; mantém-se o aviso sobre os nomes das características |
| 24. Q-learning | A referência falhou; ambas as soluções candidatas passaram / N/A | Principal: 78,5 s; exercício: 156,9 s; os tempos e resultados estocásticos não são garantias determinísticas | Removido `np.float`; indentação do README | 0 | #1088 revisto com evidência da execução completa final |
| 25. Gym | A referência falhou; a solução candidata completa passou em 1 207,9 s / N/A | 100 000 episódios de treino; recompensa média de avaliação: 190.17/100 episódios, não é uma afirmação de que a tarefa foi resolvida | Gym para Gymnasium; APIs de/reset/e renderização | 1 | #1087 revisto; consolidar #1082; interface de ambiente de trabalho não verificada |
| 26. Aplicações do mundo real | N/A / N/A | Não foi identificado qualquer defeito técnico específico | Recursos de implementação desativados e de/segmentação | 2 | Ligações dos questionários corrigidas; a seleção dos recursos continua pendente |
| Pós-escrito adicional de depuração | N/A / N/A | Não existe um par de questionários definido em inglês; não inventar nem reutilizar IDs de avaliação não relacionados | N/A | 0 | O responsável pelo currículo tem de decidir se é uma lição avaliada ou um pós-escrito não avaliado |
| Suplemento: fundamentos de PyTorch | O notebook completo passou em 18,6 s / N/A | A execução não constitui uma certificação pedagógica completa do/conteúdo | Nenhuma API bloqueadora no PyTorch testado | Consultar inventário raiz | Manter separado das 26 avaliações clássicas de aprendizagem automática |

Todos os 27 ficheiros README de/pós-escrito das aulas tinham marcadores de trabalhos/desafio/revisão ou verificação de conhecimentos. Esta verificação estrutural não comprova a qualidade nem a completude de cada exercício. A navegação da raiz apresenta 25 aulas numeradas e dois pós-escritos, enquanto o repositório descreve 26 aulas avaliadas; clarificar essa apresentação sem alterar os créditos dos autores nem inventar avaliações.

### Verificações da aplicação

A correção do Flask tem dez testes específicos que utilizam um modelo treinado a partir do notebook da solução real, numa árvore de dados temporária. Abrangem valores válidos/reordenados/decimais, cardinalidade exata, valores em falta/extra/duplicados/não numéricos/não finitos/e fora do intervalo, limites inclusivos, localização do modelo a partir de um diretório de trabalho diferente, instruções para modelo em falta e arranque direto sem modo de depuração. O antigo ficheiro pickle rastreado não foi substituído nem apresentado como modelo portátil.

O modelo ONNX de classificação aplicada foi carregado no ONNX Runtime 1.32.0 e devolveu `thai` para um teste de entrada de vetor nulo float32 com a forma `(1, 380)`. A aplicação real no browser também carregou o runtime do CDN/modelo: selecionar molho de soja produziu `japanese`, em consonância com a inferência nativa, com a funcionalidade 327 ativada. Uma seleção vazia apresentou a mensagem de validação esperada, sem erros de inferência capturados. Estas são verificações básicas de carregamento,/entrada/saída e interface, não uma validação da precisão nem de todas as combinações de entrada.

## 3. Triagem de problemas

Todos os sete problemas abertos foram obtidos com `gh issue list --state open --limit 500` mais campos estruturados. Todos os sete são válidos tendo em conta a linha de base original relevante; nenhum foi silenciosamente fechado como obsoleto nem assinalado como corrigido apenas por existir uma PR candidata.

Os comentários seguintes são rascunhos, não comentários publicados nos problemas. As etiquetas são recomendações, não afirmações de que foram aplicadas. Não devem ser incluídas informações sobre vulnerabilidades nestes comentários públicos.

| # | Título | Categoria | Reprodução / estado | Ação recomendada |
|---|---|---|---|---|
| #1084 | A ligação ao conjunto de dados do trabalho não funciona (Licença poética / Emily Dickinson) | Ligação quebrada / pré-requisito de dados | Válido; o endpoint de substituição do PoetryDB devolveu 446 registos de poemas e o teste básico de sentimento local passou | Ligação #1085; revisão do responsável pela manutenção e, depois, fechar quando for integrada/confirmado |
| #1081 | 8-Reforço/2-Gym desatualizado | Erro / dependência | Falha válida da API antiga; #a candidata 1087 executa integralmente | Consolidar com #1087/#1082; não integrar automaticamente a migração |
| #1063 | 7-Séries temporais/2-Problemas de ARIMA | Conteúdo / correção da previsão | Horizonte válido/problema do gráfico, independente da compatibilidade reparada com pandas | Rever #1072; preferir em vez de #1065; manter aberto até a correção semântica ser verificada |
| #1061 | função translate não encontrada no textblob | Erro / API removida | Válido com a versão atual do TextBlob; a substituição proposta foi bloqueada por limitação de pedidos | Consolidar com #1071/#1062; a decisão sobre a dependência continua privada |
| #1059 | multi_class utilizado no tutorial, obsoleto no sklearn 1.5 | Erro / API removida | A solução atual falhou; a candidata explícita de OvR passou | Rever #1070 com #1069; preferir em vez de #1060 |
| #1056 | A ligação para o exemplo de regressão polinomial está desatualizada | Ligação quebrada | Válido; a nova página proposta resolve o problema, mas a respetiva subsecção está errada | Aplicar a sugestão em linha em #1057; tarefa de documentação pequena e adequada, já com uma PR ativa |
| #1055 | SMOTE antes de train_test_split contamina a avaliação | Conteúdo / correção da avaliação | Válido; as amostras sintéticas não devem fazer parte da distribuição de teste | Rever #1069, voltar a gerar os dados e rever as métricas; não é uma alteração de modelação adequada para uma primeira contribuição |

**Rascunho para #1084:** «Obrigado por reportar isto. É necessário substituir a ligação ao corpus do trabalho. Verifiquei o endpoint PoetryDB proposto em #1085: o JSON expõe títulos e versos dos poemas, e o exemplo de sentimento TextBlob com o ficheiro guardado/funciona. Pedimos que reveja esta substituição específica; este problema deve continuar aberto até a atualização do trabalho ser integrada e confirmada.»

**Rascunho para #1081:** «Confirmado com as dependências atuais. A solução completa #1087 funciona agora com o Gymnasium, incluindo os seus 100 000 episódios de treino e a saída GIF num ambiente sem interface gráfica. Isto valida a execução, não a pontuação de uma tarefa resolvida nem a apresentação num computador de secretária. Consolide as alterações sobrepostas de #1082 e feche este problema apenas depois de a migração ser revista e integrada.»

**Rascunho para #1063:** «Confirmado. As correções de compatibilidade em #1101 não resolvem, por si só, a semântica do alvo de previsão e dos gráficos do README. #1072 aborda estas questões; #1065 acrescenta, em vez disso, um alvo extra para um horizonte de três passos. Verifique os horizontes 1 e 3 e mantenha o README e a solução coerentes antes de fechar este problema.»

**Rascunho para #1061:** «Confirmado: o TextBlob atual já não disponibiliza translate(). #1071 propõe uma dependência de tradução separada, enquanto #1062 torna a chamada antiga não executável. O pedido à substituição em funcionamento foi sujeito a limitação de pedidos durante a revisão, pelo que não é apresentada como totalmente qualificada. Defina uma abordagem suportada para um serviço opcional antes de fechar este problema.»

**Rascunho para #1059:** «Confirmado no ambiente atual do scikit-learn. Com #1070 e a correção separada da ordem de avaliação em #1069 aplicados em conjunto, as quatro soluções Python de classificação são executadas. Isto constitui evidência da aplicação conjunta das alterações, não CI independente das cabeças das PR. Reveja a alteração explícita de OneVsRestClassifier em vez de manter a chamada principal obsoleta.»

**Rascunho para #1056:** «Confirmado. A página de substituição proposta em #1057 existe, mas o respetivo fragmento aponta para a transformação logarítmica em vez dos exemplos polinomiais. Uma sugestão em linha aponta agora para a secção ativa polynomial-regression-examples. Aplique esta correção específica e permita que as traduções geradas sejam ressincronizadas a partir do inglês.»

**Rascunho para #1055:** «Confirmado. Dividir os dados depois da reamostragem compromete a distribuição de avaliação. #1069 transfere a reamostragem para os dados de treino; todos os quatro notebooks de solução Python são executados com essa alteração e #1070. Volte a gerar o CSV limpo original, não equilibrado, em vez de reutilizar um artefacto anteriormente equilibrado, e reveja as métricas de validação antes de fechar este problema.»

## 4. Revisão de pull requests

O inventário original utilizava `gh pr list --state open --limit 200`. Foram revistas todas as 25 PR existentes quanto ao âmbito, revisão da cabeça, verificações, CLA, conflitos,/estado de integração, traduções geradas e antiguidade. As revisões só foram publicadas depois de confirmar que a PR continuava aberta na cabeça analisada; a âncora polinomial incorreta recebeu uma sugestão em linha efetiva no GitHub.

A coluna CI abaixo contém as verificações comunicadas pelo GitHub no instantâneo capturado. Uma verificação CLA ou CodeQL aprovada não corresponde à execução de um notebook. Os metadados de integração originais indicavam que era possível integrar, mas que estava bloqueada por/revisão obrigatória; respostas posteriores às listas devolveram por vezes `UNKNOWN`, o que não demonstra que um conflito ou uma condição de revisão tenha desaparecido.

A antiguidade e a inatividade correspondem à diferença em dias de calendário UTC até 9 de dezembro de 2026, utilizando as horas de criação/e de atualização capturadas antes da publicação destas revisões. Não são medições em horas decorridas nem motivos para fechar automaticamente uma correção válida.

<!-- PR_TABLE -->

| # | Título | Antiguidade / dias de inatividade | Instantâneo de CI | Risco | Decisão / revisão efetiva |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Corrigir np.float removido e erro de indentação em 1-QLearning | 8 / 8 | licença/cla: SUCCESS | Alteração funcional da aula | A candidata completa passou; revisão humana; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrar a aula 2-Gym do Gym legado para o Gymnasium | 8 / 8 | licença/cla: SUCCESS | Migração funcional; aprendizagem não determinística | A candidata completa passou; consolidar com #1082; revisão humana; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Corrigir o carregamento de dados horários no pandas 3 | 8 / 8 | licença/cla: SUCCESS | Cobertura parcial de compatibilidade | Recomendar o fecho; substituída por #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Restaurar um corpus de poemas descarregável para o trabalho de análise de sentimentos de PLN | 13 / 13 | licença/cla: SUCCESS | Pequena alteração de documentação de recursos de dados | Endpoint/sentimento local verificado; decisão do responsável pela manutenção; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Atualização do código do readme de clustering | 19 / 19 | licença/cla: SUCCESS | Âmbito misto do fluxo de trabalho; notebook inválido | Alterações solicitadas; dividir e/remover alterações substituídas; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrar os exemplos de Gym para Gymnasium | 31 / 18 | licença/cla: QUEUED | Migração funcional sobreposta | Consolidar com #1087; cabeça distinta não executada; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | manutenção(i18n): sincronizar traduções com as alterações mais recentes da fonte | 33 / 32 | Analisar (ações): SUCCESS; Analisar (javascript-typescript): SUCCESS; Analisar (python): SUCCESS; licença/cla: QUEUED; CodeQL: SUCCESS | Traduções geradas; fora do âmbito de edição | Revisão do responsável pelas traduções; não integrar automaticamente; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Corrigir os alvos de previsão ARIMA e os eixos dos gráficos | 33 / 0 | Analisar (ações): SUCCESS; Analisar (javascript-typescript): SUCCESS; Analisar (python): SUCCESS; CodeQL: SUCCESS; licença/cla: SUCCESS | Correção da previsão | Horizonte sugerido/validação dos gráficos; revisão humana; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Substituir a API de tradução removida do TextBlob | 33 / 0 | Analisar (ações): SUCCESS; Analisar (javascript-typescript): SUCCESS; Analisar (python): SUCCESS; CodeQL: SUCCESS; licença/cla: SUCCESS | Novo serviço/dependência; limitação de pedidos em execução | Alterações sugeridas; decisão privada sobre a dependência pendente; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Substituir o LogisticRegression obsoleto multi_class parâmetro | 33 / 0 | Analisar (ações): SUCCESS; Analisar (javascript-typescript): SUCCESS; Analisar (python): SUCCESS; CodeQL: SUCCESS; licença/cla: SUCCESS | API removida; preservar semântica de OvR | Execuções Python combinadas passaram; revisão humana; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Aplicar SMOTE apenas depois de dividir os dados de treino e de teste | 33 / 0 | Analisar (ações): SUCCESS; Analisar (javascript-typescript): SUCCESS; Analisar (python): SUCCESS; CodeQL: SUCCESS; licença/cla: SUCCESS | Fuga de informação na avaliação / métricas | Execuções Python combinadas passaram; revisão humana/de R; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Corrigir a tabela de resultados e os gráficos da aula de ARIMA | 33 / 33 | licença/cla: SUCCESS | Quarto alvo incorreto | Alterações solicitadas; preferir #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Corrigir o exemplo translate do TextBlob em 3-Translation-Sentiment | 35 / 33 | licença/cla: SUCCESS | O exercício continua não executável | Consolidar a abordagem suportada com #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Correção: multi_class problema do parâmetro obsoleto | 38 / 32 | licença/cla: SUCCESS | Chamada principal obsoleta mantida | Alterações solicitadas; preferir #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Corrigir a ligação quebrada para os exemplos de regressão polinomial (#1056) | 41 / 33 | licença/cla: SUCCESS | Destino de subsecção incorreto | Alterações solicitadas; substituição em linha publicada; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licença/cla: QUEUED | Projeto raiz não relacionado e não integrado | Recomendar o fecho ou uma proposta com âmbito separado; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Corrigir o notebook vazio restaurando uma estrutura JSON válida (#1010) | 62 / 33 | licença/cla: QUEUED | A solução preenchida substitui o exercício do aluno | Recomendar o fecho; substituída por #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Corrigir caminhos de imagens e ligações quebrados nos notebooks de solução R | 63 / 33 | licença/cla: SUCCESS | Ligações de documentação nos fontes R | Rebase sugerida; renderização R indisponível; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Apontar a ligação para os exemplos de regressão polinomial de STAT 501 para a página atual | 72 / 33 | licença/cla: SUCCESS | Traduções geradas; subsecção errada | Alterações solicitadas; consolidar correção em inglês; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Substituir a ligação retirada da Microsoft Responsible AI | 72 / 26 | licença/cla: SUCCESS | Alteração trivial de ligação de recurso | Integração automática protegida rejeitada; decisão do responsável pela manutenção; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | corrigir pandas obsoleto as_matrix utilização | 88 / 33 | licença/cla: SUCCESS | Parcial/alteração de função auxiliar duplicada | Recomendar o fecho; substituída por #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Adicionar ao README um guia de início rápido do GitHub Codespaces e um roteiro de percursos curriculares | 88 / 33 | licença/cla: SUCCESS | Adição substancial do guia de configuração/ao roteiro | Divisão sugerida/clarificação dos requisitos; revisão do responsável; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | corrigir(documentação): atualizar a formatação do texto no notebook 2-Regression tools | 90 / 33 | licença/cla: QUEUED | Exemplo prático substitui o ponto de partida | Recomendo fechar; substituído por #1096; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Substituir as_matrix() por to_numpy() para matrizes | 121 / 33 | licença/cla: SUCCESS | Alteração duplicada do auxiliar central | Recomendo fechar; substituído por #1101; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Substituir as_matrix() por to_numpy() por motivos de compatibilidade | 121 / 33 | licença/cla: SUCCESS | Apenas um auxiliar local | Recomendo fechar; substituído por #1101; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Ações de merge

A única tentativa de merge foi protegida por `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, após verificar o seu âmbito restrito e os destinos de substituição. O GitHub rejeitou-a porque o auto-merge não está ativado neste repositório. Não se seguiu qualquer merge imediato, utilização de uma API de merge alternativa, force push ou contorno das proteções.

Esta sessão não fez merge automaticamente de nenhuma migração de versão principal, alteração de workflow, PR de tradução gerada ou alteração substancial de modelação. Mais tarde, o GitHub indicou que foram feitos merges de PRs de correção recentemente abertos; os respetivos estados atuais estão listados abaixo, sem atribuir essas ações externas de merge a esta revisão.

## 5. Constatações e limitações de segurança

Os registos de scanners sensíveis e a investigação sobre aplicabilidade foram mantidos em artefactos privados da sessão. Não foram publicados detalhes de vulnerabilidades em issues públicas. A minuta privada de triagem orientada para o MSRC **não é** um aviso submetido e não afirma que as constatações dos scanners tenham sido validadas como vulnerabilidades exploráveis.

A linha de base tinha **26 alertas abertos do Dependabot** (3 críticos, 8 elevados, 13 médios, 2 baixos), **60 alertas abertos de análise de código** (43 elevados, 17 médios), e a resposta da API capturada não devolveu registos de alertas de análise de segredos. As contagens de diferentes scanners sobrepõem-se e não devem ser somadas como se fossem uma contagem de vulnerabilidades exploráveis distintas. Uma resposta vazia da análise de segredos não prova que não existam segredos no histórico.

| Gravidade | Área | Constatação / estado das evidências | Correção ou próxima ação | PR |
|---|---|---|---|---|
| CRÍTICA / ELEVADA / MÉDIA / BAIXA, atribuída pelo scanner | Alertas de dependências | 26 alertas na linha de base; não foi determinada a aplicabilidade a todo o repositório nem o encerramento | Voltar a analisar os grafos após o merge; fazer a triagem privada dos alertas específicos dos manifestos que restam | #1102 substitui o grafo do questionário, não todas as dependências do repositório |
| ELEVADA / MÉDIA, atribuída pelo scanner | Análise de código | 60 alertas na linha de base; 57 dizem respeito a HTML de R gerado/conteúdo de terceiros | Gerar novamente com uma toolchain de R suportada e voltar a analisar; avaliar em privado os registos restantes do código próprio | Sem rejeição indiscriminada nem correção manual de bibliotecas minificadas |
| Constatação da auditoria de dependências, não uma alegação de exploração | Grafo npm do questionário | Auditoria original: 41 constatações; novo grafo com lockfile: zero reportadas | Instalação limpa, compilação, lint, testes direcionados e varrimento completo no browser aprovados | #1102 |
| Reforço de segurança BAIXO | Âmbitos dos tokens do workflow existente | O/build do SLSA não tinha âmbitos mínimos explícitos | O job de bloqueio de issues foi limitado à escrita de issues; o valor predefinido do build passou a ser só de leitura; os âmbitos de proveniência existentes foram mantidos | #1103 |
| CORREÇÃO BAIXA / integridade | Resultado do workflow de proveniência | O passo de hash emitia uma chave diferente da que consumia o resultado do job | Ligar a chave `digests` emitida e verificar os hashes reais dos ficheiros | #1103; ainda é necessária uma decisão sobre os artefactos reais de lançamento |
| Reforço de segurança; não foi demonstrada exploração remota | Tutorial local de Flask | A entrada/configuração/e o comportamento de depuração eram frágeis; apenas foi observada a carga de modelos locais de confiança | Funcionalidades com/intervalo finito e validado, erros explícitos, caminho determinístico para o modelo e arranque sem modo de depuração | #1100 |
| Aplicabilidade não confirmada | Dependência opcional apenas para validação | Um intervalo aberto de um aviso histórico gerou uma indicação adicional; não foi demonstrada a maliciosidade de versões posteriores | A adição foi removida sem suprimir o aviso; a auditoria do ambiente restaurado indica zero; o acompanhamento privado foi mantido | Esta revisão não adicionou qualquer dependência nova resultante dessa experiência |
| Não verificado | Ferramentas de PDF da raiz | A auditoria npm da raiz falhou com «must provide string spec» tanto através do registo configurado como das tentativas diretas ao registo | Reparar/e reproduzir a auditoria/do grafo das ferramentas separadamente; não é um resultado limpo | Acompanhamento do responsável |

Todos os cinco workflows atuais inspecionados já utilizavam referências de ações por SHA de commit. Não foi comprovado qualquer `pull_request_target` uso nem interpolação direta em comandos shell de expressões de eventos não fidedignos. Isto não constitui uma garantia abrangente para futuras alterações de workflows nem para os detalhes internos de ações de terceiros.

Os relatórios finais do ambiente isolado `pip-audit` indicam zero vulnerabilidades conhecidas **após a remoção da dependência opcional usada apenas para validação**. Isto não prova que a execução anterior tenha sido segura, não estabelece a proveniência dos artefactos, não audita todas as instalações possíveis por parte dos alunos nem substitui a triagem dos alertas do GitHub. Recrie ambientes de validação descartáveis antes de continuar a trabalhar com dependências não fidedignas.

### Formato do resumo da revisão de segurança

A observação de reforço confirmada abaixo é de gravidade baixa; não é uma vulnerabilidade explorável recentemente demonstrada. Os registos provenientes apenas de scanners mantêm-se separados desta observação ao nível do código-fonte.

| # | Gravidade | Ficheiro | Linhas | Vulnerabilidade | Confiança |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ BAIXA | `.github/workflows/lock.yml` | 10-11, âmbito corrigido | Faltava definir explicitamente o âmbito mínimo do token; corrigido | 10/10 para a observação de configuração |

O responsável selecionou «Corrigir todos os problemas» durante a revisão. As correções com âmbito definido acima foram implementadas; as questões por resolver relativas à aplicabilidade dos scanners, à regeneração de R e à qualificação do ambiente continuam explicitamente em aberto, em vez de serem apresentadas como vulnerabilidades corrigidas.

## 6. PRs de correção abertos

Cada correção utiliza um tema de branch separado/e mantém o modelo integral de PR de tradução do repositório com contexto N/A. O código-fonte inglês do questionário em/não é uma tradução gerada na raiz. Os ficheiros de código-fonte do questionário noutros idiomas não foram editados. `quiz-app/src/assets/translations/en.json` As fontes do questionário em inglês não foram editadas.

Os estados abaixo são instantâneos atuais, não garantias de estados futuros. As evidências completas e as limitações restantes estão no corpo de cada PR; o relatório deve ser atualizado, em vez de tratar silenciosamente todas as alterações posteriores do repositório como parte desta revisão.

<!-- FIX_PR_TABLE -->

| PR | Tema | Estado atual | Validação |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Restaurar quatro notebooks de início válidos e vazios | FUNDIDO | Quatro verificações de validação de nbformat/link/nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Associar os 26 pares de questionários do README em inglês | FUNDIDO | 52 títulos atuais/IDs; lista de permissões exata, apenas de conteúdo |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilidade de pandas/com seaborn no clustering | FUNDIDO | Duas soluções completas e um gráfico/invariantes dos clusters |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Corrigir links antigos dos questionários nas fontes de R em inglês | FUNDIDO | 14 ficheiros / 22 substituições; 11 títulos de destino atuais |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Dados de entrada para previsão Flask e configuração local | FUNDIDO | 10 testes de regressão com o modelo real |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Compatibilidade dos auxiliares/de séries temporais | FUNDIDO | Cinco auxiliares, três testes direcionados, três soluções completas |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Alinhamento do build/do runtime Vue do questionário/FUNDIDO | Instalação limpa, auditoria, testes | lint/build e varrimento completo do DOM/build |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Âmbitos dos workflows e resultado da proveniência | FUNDIDO | Pipeline Bash real de hashes e invariantes YAML/de fixação |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Precisão do questionário introdutório em inglês | FUNDIDO | Apenas quatro strings; integridade do questionário/lint/build |

Verificações principais dos resultados:

- Quatro ficheiros de início com zero bytes passaram a ser notebooks válidos, vazios e no formato 4. Todos os quatro passaram as verificações de validação de nbformat e nbconvert; não foram copiadas para os exercícios soluções completas nem conjuntos de dados externos.
- Todos os 52 destinos de questionários avaliados no README em inglês devolveram HTTP 200 **e o H1 esperado do questionário**, e não apenas um fallback da SPA. O acompanhamento das fontes de R corrigiu 22 substituições em 14 ficheiros e verificou os 11 títulos de destino distintos; não afirmou ter executado R.
- As duas soluções de clustering foram executadas após correções na correlação numérica, no seaborn moderno e nos tipos de células. Foram verificados dez valores não crescentes do método do cotovelo e a atribuição completa a três clusters.
- Todos os cinco auxiliares de carregamento/de séries temporais mantiveram os valores horários exatos e os invariantes dos tensores, incluindo vários horizontes. As três soluções completas foram aprovadas; os avisos existentes relativos aos nomes das funcionalidades e à/covariância/e os limites dos filtros de avisos estão registados em #1101.
- O varrimento final do DOM de produção dos questionários concluiu os 52 questionários em inglês, 156 cliques em respostas corretas, 52 verificações de feedback para respostas incorretas, um questionário em cada um dos sete idiomas, reinicializações de rotas, inicialização direta no idioma francês, fallback de idioma para chaves herdadas e renderização de rotas desconhecidas. A implementação num subdiretório também apresentou conteúdo em francês com o router e a base de/recursos corretos.
- A correção posterior de quatro strings na precisão do questionário passou os testes de integridade, lint e build. Não se deve afirmar incorretamente que o varrimento no browser dos 52 questionários foi executado depois dessas alterações de texto posteriores.

## 7. Decisões e acompanhamento pelo responsável humano

Esta revisão não encerrou issues silenciosamente, não eliminou branches de outros contribuidores, não alterou a autoria/nem o licenciamento, nem editou manualmente traduções geradas. Os itens restantes representam limitações reais de validação/e de responsabilidade, não alegações de que um pré-requisito em falta seja necessariamente um defeito de código.

A próxima qualificação deve utilizar uma única revisão combinada após a integração das correções revistas. Não calcule um novo total totalmente aprovado somando execuções de branches, ambientes, conjuntos de dados e políticas de execução diferentes.

| Decisão / trabalho | Resultado necessário |
|---|---|
| Modelação de classificação | Rever #1069/#1070 em conjunto, regenerar o CSV de origem não equilibrado, voltar a executar Python e R e avaliar as métricas em dados reservados para teste |
| Semântica do ARIMA | Rever #1072 após #1101; testar os horizontes 1/e 3 e os gráficos; só encerrar a alternativa incorreta de alvo adicional após acordo |
| Migração de aprendizagem por reforço | Consolidar #1087/#1082, inspecionar a renderização em computador, documentar o desempenho não determinístico da aprendizagem; considerar #1088 separadamente |
| Exercício de tradução | Escolher um serviço opcional suportado/e uma dependência após revisão privada das dependências e gestão dos limites de frequência; consolidar #1071/#1062 |
| Toolchain de R | Disponibilizar R 4.x, pacotes CRAN e um kernel R para Jupyter; executar nove notebooks R e renderizar as nove fontes Rmd |
| HTML de R gerado | Regenerar e voltar a analisar; manter em privado as evidências de aplicabilidade do scanner |
| Conjuntos de dados de hotéis | Obter os dados de acordo com os respetivos termos, gerar os ficheiros filtrados necessários e, em seguida, executar todas as etapas da análise das avaliações dos hotéis |
| Links para recursos/internos em falta | Rever #1048, aplicar #a correção em linha de 1057 e selecionar os restantes recursos externos listados no apêndice |
| Estrutura da avaliação | Decidir se a depuração é avaliada; reconciliar as 25 lições numeradas + pós-escritos com a apresentação de 26 avaliações; sincronizar deliberadamente as fontes dos questionários localizados |
| Lançamento/Ferramentas de PDF | Substituir os temas de marcador de posição do SLSA por artefactos reais ou remover o modelo não utilizado; reproduzir a/auditoria do build de PDF da raiz antes de afirmar que é suportado |
| Política de merge | Manter a proibição atual ou ativar explicitamente o auto-merge através da política normal do repositório; nunca contorná-la |
| Completude do conteúdo | Concluir a revisão independente dos gráficos,/do texto,/da autoria/e da disponibilidade de Python-R; as análises de marcadores estruturais e a execução não certificam todas as explicações |

### CI sugerida, não implementada nem integrada

Propor um PR separado para/um workflow de qualificação semanal em `pull_request` e uma execução semanal, com permissões predefinidas só de leitura, ações fixadas por SHA, concorrência limitada/e limites de tempo, com carregamento das evidências de falha. Deve executar a instalação limpa do questionário,/os testes,/o lint,/o build e as verificações de ativos gerados, verificações de links, soluções Python completas via nbconvert e notebooks R,/e Rmd num job configurado com R 4.x.

Classificar os marcadores de posição dos exercícios de início separadamente das soluções completas. Explicitar os requisitos de conjuntos de dados externos e utilizar dados de teste em cache permitidos ou jobs dedicados com acesso aos dados; nunca fabricar um resultado positivo omitindo células de código com falhas, suprimindo avisos globalmente ou utilizando silenciosamente um conjunto de dados diferente. Não disponibilizar credenciais nem conjuntos de dados com acesso condicionado em execuções de PRs de forks. Este workflow abrangente é apenas uma proposta; #1103 altera dois workflows existentes, não esta nova verificação proposta.

## Apêndice de evidências e dependências

As evidências legíveis por máquina são mantidas em artefactos privados da sessão: o inventário de base, os resultados dos 51 notebooks,/tempos de execução,/registos, resultados extraídos dos links, resultados finais do browser, execuções de PRs candidatos, verificações de hashes dos workflows, versões das dependências,/resultados desatualizados e IDs das revisões publicadas. O JSON bruto dos alertas de segurança, as notas privadas de avisos e os dados de corpus transferidos **não são** incluídos neste relatório.

As secções geradas abaixo expõem apenas evidências não sensíveis de execução,/dependências/e links. Uma verificação bloqueada ou falhada é mantida intencionalmente, em vez de ser substituída por um resumo que aparenta ser positivo.

<!-- GENERATED_EVIDENCE -->

### A. Inventário de dependências e decisões sobre versões

As importações Python abaixo são associadas a distribuições, quando aplicável. Os módulos da biblioteca padrão e os locais do repositório são separados; um inventário lexical de importações não consegue detetar todas as dependências que possam ser carregadas dinamicamente. As versões instaladas descrevem o ambiente isolado da revisão, não um ficheiro de bloqueio universal incluído no repositório.

O [inventário de dependências legível por máquina](../../REVIEW_DEPENDENCIES.json) inclui associações por ficheiro-fonte entre importações/e pacotes R, todas as entradas dos dois ficheiros de bloqueio npm (sem credenciais do registo/e URLs,)manifestos diretos, requisitos e o ambiente de validação isolado. Os valores SHA-256 dos ficheiros de bloqueio associam esse inventário aos ficheiros inspecionados.

| Importação de topo | Distribuição / versão instalada | Ficheiros de origem |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Biblioteca padrão do Python | 1 |
| `collections` | Biblioteca padrão do Python | 5 |
| `common` | módulo local do repositório | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Biblioteca padrão do Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Biblioteca padrão do Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Biblioteca padrão do Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Biblioteca padrão do Python | 2 |
| `random` | Biblioteca padrão do Python | 8 |
| `rlboard` | módulo local do repositório | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Biblioteca padrão do Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Biblioteca padrão do Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Biblioteca padrão do Python | 4 |
| `zipfile` | Biblioteca padrão do Python | 4 |

O único ficheiro de requisitos de Python controlado por versões encontrado no âmbito da análise é `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, sem versões fixadas. As outras lições dependem de instruções/de importação, em vez de um ficheiro de bloqueio partilhado e completo.

**Inventário de pacotes R diretos:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. As versões/e o estado de desatualização não foram verificados sem R; os pacotes transitivos instalados por estes metapacotes não têm versões fixadas individualmente aqui.

| Manifesto npm | Dependência direta | Intervalo declarado |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Foram inventariados os ficheiros de bloqueio da raiz e do quiz. O manifesto PDF da raiz declara docsify-to-pdf 0.0.5; o registo também indicou 0.0.5 como a versão mais recente, o que não demonstra que o respetivo grafo de dependências transitivas ou a execução de PDF sejam seguros. A falha da auditoria continua por resolver.

| Dependência do quiz indicada por npm outdated | Atual | Pretendida | Mais recente no registo |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/O compilador Vue 3.6 RC e o Vue I18n 12 alpha não foram adotados. Router 5 e ESLint 10 são outras opções de atualização para versões principais, não foram atualizados silenciosamente nem apresentados como testados pela validação com Router 4 / e ESLint 9. Todos os intervalos declarados existentes foram respeitados. O único pacote Python instalado indicado como desatualizado foi mpmath 1.3.0, em comparação com 1.4.1; a versão instalada do SymPy requer `mpmath>=1.1.0,<1.4`, pelo que uma atualização sem análise violaria essa restrição.

**Obsoletas/interfaces removidas reproduzidas:** sklearn `multi_class`horária do pandas `H` e `as_matrix`do NumPy `np.float`de tipo misto `corr`do seaborn `FacetGrid(size=...)` e posicionais `lineplot`do TextBlob `translate`de reinicialização do Gym legado/step/renderização. Nenhuma `mean_squared_error(squared=...)` chamada existia nas fontes inspecionadas em inglês sobre séries temporais, pelo que não foi feita qualquer substituição especulativa.

**Navegador/dependências de CDN:** O Docsify 4.13.1 foi observado em tempo de execução. O HTML de cuisine faz referência ao ONNX Runtime Web 1.9.0. A aplicação real do navegador carregou esse/modelo do runtime, rejeitou uma seleção vazia e devolveu japanese para molho de soja, em conformidade com a inferência ONNX nativa. Estas verificações rápidas não demonstram que todas as combinações, a precisão, a integridade da CDN ou a compatibilidade com futuras versões do navegador estejam asseguradas.

### B. Registo de execução dos notebooks originais

Estes são os resultados da linha de base original, não os totais atualizados após correções independentes. As durações correspondem às medições por processo de cada notebook e não são tempos de execução cumulativos.

| Notebook | Resultado de base | Segundos |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | falhou | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | bloqueado — R indisponível | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | concluído com êxito | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | concluído com êxito | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | bloqueado — R indisponível | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | concluído com êxito | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | concluído com êxito | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | bloqueado — R indisponível | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | concluído com êxito | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | concluído com êxito | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | bloqueado — R indisponível | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | concluído com êxito | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | falhou | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | concluído com êxito | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | concluído com êxito | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | bloqueado — R indisponível | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | concluído com êxito | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | concluído com êxito | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | bloqueado — R indisponível | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | falhou | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | concluído com êxito | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | bloqueado — R indisponível | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | concluído com êxito | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | concluído com êxito | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | concluído com êxito | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | concluído com êxito | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | bloqueado — R indisponível | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | falhou | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | concluído com êxito | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | bloqueado — R indisponível | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | falhou | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | falhou | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | falhou | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | falhou | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | falhou | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | falhou | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | falhou | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | falhou | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | falhou | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | falhou | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | concluído com êxito | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | falhou | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | concluído com êxito | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | falhou | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | falhou | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | falhou | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | falhou | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | falhou | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | falhou | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | falhou | 41.7 |
| `PyTorch_Fundamentals.ipynb` | concluído com êxito | 18.6 |

As nove fontes Rmd também foram inventariadas, mas não foram executadas para gerar resultados. Os erros e avisos em bruto, bem como as cópias executadas, permanecem privados. Alguns notebooks originais suprimem avisos internamente, pelo que a recolha de avisos não é exaustiva. As/notificações do ciclo de eventos do Jupyter no Windows e os avisos não fatais dos modelos não foram reclassificados como correções de descontinuações bem-sucedidas.

### C. Destinos externos que devolvem 404/410 na linha de base

O estado HTTP é uma captura pontual, não uma prova de desativação permanente. Os URLs são apresentados como código para que este apêndice de evidências não apresente destinos sabidamente inválidos como ligações de aprendizagem recomendadas. Onze destinos de quizzes R desativados foram substituídos em #1099; os restantes destinos da linha de base ainda precisam de curadoria e/revalidação.

| Estado | Destino original |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Quatro referências internas em falta eram os dois caminhos de imagem do notebook R de regressão (`../images/slope.png`, `../images/calculation.png`) e a ausência de `https://` na URL do janitor no notebook R e no Rmd. #1048 abrange estes e outros caminhos relacionados de aulas anteriores; não foi considerado como já integrado.

### D. Famílias de comandos reproduzíveis e limites

Os scripts de sessão preservados registam os argumentos exatos e a preparação de cópias descartáveis. O que se segue são famílias de comandos, não uma afirmação de que todas as invocações opcionais foram executadas com êxito.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Os comandos do questionário acima foram executados com êxito no novo grafo; o teste do recurso de produção foi aprovado duas vezes. A compilação documentada `/ml-test/` com caminho base e a rota do navegador também foram aprovadas. O antigo harness de proxy congelado do PR-1089 não é um teste genérico do Vite e não foi apresentado como tendo aprovado a nova aplicação.

Classificação dos candidatos/as execuções de reforço usaram cópias descartáveis. Os comandos de instalação foram excluídos para evitar alterações no ambiente de validação partilhado; as células mistas de instalação/e importação mantiveram as respetivas importações. Os ciclos de treino não foram encurtados. A falha inicial do Gym por importações ignoradas e o timeout do Q-learning com um orçamento reduzido eram problemas de orçamento do harness;/os resultados finais das execuções completas estão registados em separado, não foram apagados.

A solução de análise de sentimentos passou posteriormente as seis células, após a preparação local do livro de domínio público do Project Gutenberg 1342 e a instalação do recurso `punkt_tab` do NLTK. Este recurso local não foi incluído no commit e é distinto de um pedido bem-sucedido a um serviço de tradução externo, que foi sujeito a limitação de taxa.

A auditoria npm na raiz falhou; a renderização em R/e as execuções do kernel, a compilação do contentor, as soluções completas de análise das avaliações de hotéis e uma única nova execução unificada de todo o conteúdo após as correções continuam por concluir. Estas lacunas impedem uma afirmação generalizada de que está tudo aprovado ou de que todos os problemas de segurança foram resolvidos.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->