# Fortalecimento do HTML das lições de R gerado

Os arquivos incluídos no repositório `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
e `lesson_12.html` incorporam Bootstrap 3.3.5 e jQuery UI 1.11.4 (lições 1–2) ou
1.13.2 (lições 4, 11–12). São patches locais e direcionados nos fornecedores, não uma
atualização da biblioteca upstream. Os avisos de licença existentes são mantidos.

Após renderizar qualquer um dos arquivos adjacentes `.Rmd` com `rmarkdown::render`, execute
estes comandos a partir da raiz do repositório (Node.js 18 ou posterior):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

O comando processa os cinco caminhos explícitos listados no script. Ele preserva
as terminações de linha, o conteúdo das lições, os estilos, a navegação e o payload incorporado para download do código-fonte.
Aplicações repetidas não fazem alterações. Ele valida todas as entradas antes de
gravar, rejeita código inesperado do Bootstrap ou padrões de patch ausentes ou/duplicados da UI,
e falha, em vez de ignorar silenciosamente um bundle de fornecedor alterado.
Quando as ferramentas de renderização alterarem esses bundles, revise o novo código antes de atualizar
o hash esperado ou os padrões de patch. A impressão digital SHA-256 do Bootstrap é verificada
após normalizar CRLF para LF, para que as terminações de linha da renderização e do checkout funcionem.

## Política de patches locais

- As abas da UI escapam barras invertidas **antes da** pontuação. O agrupamento de rádios da UI legada
  compara literalmente os nomes do DOM, em vez de interpolá-los em seletores,
  mantendo o escopo existente de formulário e ausência de formulário.
- Os alvos de alert, carousel, collapse, dropdown, modal e tab do Bootstrap usam
  buscas somente por seletor, em vez de construir strings jQuery capazes de interpretar HTML.
  As abas ainda aceitam os alvos DOM/jQuery existentes.
- As janelas de visualização de tooltip/e popover, e os alvos de affix tratam strings como seletores, mantendo
  os alvos DOM, jQuery e window padrão. Os callbacks da janela de visualização ainda são executados
  uma vez com o contexto e argumento originais; resultados em string também usam busca
  somente por seletor.
- O posicionamento da UI legada trata alvos em string `of` como seletores, em conformidade com a versão mais recente da UI incluída no bundle. As duas versões da UI também usam busca somente por seletor para
  contêineres em string, preservando os contêineres de elemento, window e document.
  em string `within` contêineres de elemento, window e document.
  O posicionamento legado usa deslocamentos zero para contêineres window/e document,
  evitando uma chamada jQuery exclusiva para elementos `offset()` nesses objetos.
- Os títulos de tooltip e popover, e o conteúdo de popover, são/conteúdo de **somente texto,**, inclusive valores
  de atributos DOM ou callbacks, mesmo quando `html: true` ou `data-html="true"`
  é fornecido. A marcação é exibida literalmente. A construção padrão do template de tooltip/e popover
  do Bootstrap é mantida; os templates personalizados continuam sendo código confiável.

Estas são alterações de defesa em profundidade para as sete descobertas de alta severidade relacionadas à ausência de escape completo e as trinta descobertas de alta severidade relacionadas ao tratamento do DOM pelo Bootstrap, além de doze descobertas de severidade média relacionadas à
janela de visualização, ao affix e ao posicionamento legado. O tratamento de contêineres, estreitamente relacionado,
também é reforçado. Nenhum caminho de entrada controlado por um invasor foi `within`
confirmado nestas páginas estáticas. O tratamento da UI moderna, já protegido,
e o tratamento de navegação por localização limitada a fragmentos `of` não foram alterados; seus oito alertas parecem ser falsos positivos, não motivos para remover código de proteção. Passar nestas verificações
não comprova a resolução dos alertas do CodeQL; execute novamente o CodeQL para confirmar isso
separadamente. Este comando não descarta nenhum alerta.
A suíte de testes do Node, sem dependências, verifica a sintaxe do JavaScript inline real, compara
o conteúdo que não é de fornecedor com o Git

## Validação

e verifica a reaplicação e a rejeição de entradas inesperadas. Com Chrome ou Edge instalado, ela também executa os
scripts de fornecedores incorporados `HEAD`reais no Chromium sem interface gráfica: strings perigosas, nomes de rádio literais em
seletores, navegação normal entre alvos, índice flutuante, política de texto de tooltip e popover, callbacks da janela de visualização, opções de affix, alvos e **contêineres de
posicionamento e o payload do nome de arquivo para download do código-fonte.** Os testes localizam instalações padrão do Chrome para Windows
e do Edge, ou usam o caminho do executável/em
. Os testes do navegador são explicitamente ignorados se nenhum navegador for encontrado;/ignorar os testes não equivale à validação no navegador. Os ambientes de teste do navegador e os perfis isolados são
criados em/e removidos depois. O executor exige um relatório concluído do navegador em até 40 segundos e encerra somente os processos que usam/seu perfil isolado, para que processos de tratamento de falhas do navegador em segundo plano não mantenham

o teste aguardando indefinidamente. R, a renderização de R Markdown e o CodeQL não são/executados por esta suíte.
o caminho `R_HTML_BROWSER`O caminho
o
em `.github\tests` e
o
em segundo plano/o teste aguardando
executados por
.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->