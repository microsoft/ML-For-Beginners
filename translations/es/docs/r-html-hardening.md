# Endurecimiento del HTML generado para las lecciones de R

Los archivos incluidos en el repositorio `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
y `lesson_12.html` incorporan Bootstrap 3.3.5 y jQuery UI 1.11.4 (lecciones 1–2) o
1.13.2 (lecciones 4, 11–12). Estos son parches locales y específicos de los proveedores, no una
actualización de las bibliotecas upstream. Se conservan los avisos de licencia existentes.

Después de renderizar cualquiera de sus archivos adyacentes `.Rmd` con `rmarkdown::render`, ejecuta
estos comandos desde la raíz del repositorio (Node.js 18 o posterior):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

El comando procesa las cinco rutas explícitas enumeradas en el script. Conserva
los finales de línea, el contenido de las lecciones, los estilos, la navegación y la carga útil
de descarga del código fuente incorporada. Las ejecuciones repetidas no realizan cambios. Valida cada entrada antes de
escribir, rechaza código de Bootstrap inesperado o patrones de parches de UI/duplicados que falten,
y termina con un error en lugar de omitir silenciosamente un paquete de proveedor modificado.
Cuando las herramientas de renderizado cambien estos paquetes, revisa el código nuevo antes de actualizar
el hash esperado o los patrones de parches. La huella SHA-256 de Bootstrap se comprueba
después de normalizar CRLF a LF, por lo que funcionan tanto los finales de línea del renderizado como los del checkout.

## Política de parches locales

- Las pestañas de UI escapan las barras invertidas **antes de** la puntuación. La agrupación de botones de opción de la UI heredada
  compara literalmente los nombres del DOM en vez de interpolarlos en selectores,
  y conserva el ámbito existente con y sin formularios.
- Los destinos de alert, carousel, collapse, dropdown, modal y tab de Bootstrap usan
  búsquedas que solo usan selectores, en lugar de construir cadenas de jQuery capaces de interpretar HTML.
  Las pestañas siguen aceptando destinos DOM/de jQuery existentes.
- Las áreas de visualización de los tooltips y/popovers, y los destinos de affix, tratan las cadenas como selectores y conservan los destinos DOM, jQuery y window predeterminados. Las devoluciones de llamada de viewport siguen ejecutándose
  una sola vez, con el contexto y los argumentos originales; los resultados de tipo cadena usan también
  búsquedas que solo usan selectores.
  La ubicación de la UI heredada trata las cadenas como
- destinos `of` selectores, igual que la versión más reciente de la UI incluida. Ambas versiones de UI también usan búsquedas que solo utilizan selectores para los
  contenedores de tipo cadena, y conservan los contenedores element, window y document.
  Los contenedores de window y `within` document. La ubicación heredada usa desplazamientos de cero para los contenedores de window y
  document,/lo que evita una llamada de jQuery exclusiva para elementos a
  esos objetos. `offset()` Los títulos de los tooltips y los títulos de los popovers
- y su contenido son/solo texto, **incluidos los valores**, procedentes de atributos DOM o devoluciones de llamada, incluso cuando se proporciona
  o `html: true` . El marcado se muestra literalmente. Se conserva la construcción predeterminada de plantillas de tooltip y `data-html="true"`
  popover de Bootstrap; las plantillas personalizadas siguen considerándose código de confianza./Estos cambios proporcionan defensa en profundidad frente a los siete hallazgos de escape incompleto y los treinta hallazgos de alta gravedad de gestión del DOM de Bootstrap, además de los doce hallazgos de gravedad media relacionados con viewport, affix y la ubicación heredada. También se refuerza la gestión de contenedores estrechamente relacionada. No se ha confirmado ninguna ruta de entrada controlada por un atacante en estas páginas estáticas. La gestión de UI moderna que ya estaba protegida
  y la navegación de ubicación basada únicamente en fragmentos no cambian; sus ocho alertas parecen ser falsos positivos, no motivos para eliminar código de protección. Superar estas comprobaciones

no demuestra que las alertas de CodeQL se hayan resuelto; vuelve a ejecutar CodeQL para confirmarlo
por separado. Este comando no descarta ninguna alerta.
Validación `within`
Las pruebas de Node sin dependencias comprueban la sintaxis de JavaScript en línea real, comparan
el contenido que no es de proveedores con Git `of` y verifican la aplicación repetida y el rechazo de
entradas inesperadas. Si Chrome o Edge están instalados, también ejecutan los
scripts de proveedores
reales incorporados
en Chromium sin interfaz gráfica: cadenas peligrosas, nombres literales de botones de opción en selectores, navegación normal de destinos, tabla de contenidos flotante, política de texto de tooltips y popovers, devoluciones de llamada de viewport, opciones de affix, destinos de ubicación, contenedores y carga útil del nombre de archivo de descarga del código fuente.

## Las pruebas encuentran instalaciones estándar de Chrome para Windows

y de Edge, o usan la ruta del ejecutable
en `HEAD`. Las pruebas del navegador se omiten explícitamente si no se encuentra ninguno;
omitirlas no equivale a validar en un navegador. Los entornos de prueba del navegador y los perfiles aislados se **crean en
y se eliminan después. El ejecutor requiere un informe completo del navegador en un plazo de 40 segundos y solo termina los procesos que usan** su perfil aislado, para que los procesos en segundo plano del controlador de fallos del navegador no puedan hacer que
la prueba espere indefinidamente. Este conjunto no ejecuta/R, la renderización de R Markdown ni CodeQL.
Los títulos de los tooltips y los títulos de los popovers/y su contenido son
solo texto,/incluidos los valores/procedentes de atributos DOM o devoluciones de llamada, incluso cuando se proporciona

o/. El marcado se muestra literalmente. Se conserva la construcción predeterminada de plantillas de tooltip y
popover de Bootstrap; las plantillas personalizadas siguen considerándose código de confianza. `R_HTML_BROWSER`Estos cambios proporcionan defensa en profundidad frente a los siete hallazgos de escape incompleto y los treinta hallazgos de alta gravedad de gestión del DOM de Bootstrap, además de los doce hallazgos de gravedad media relacionados con viewport, affix y la ubicación heredada. También se refuerza la gestión de contenedores estrechamente relacionada. No se ha confirmado ninguna ruta de entrada controlada por un atacante en estas páginas estáticas. La gestión de UI moderna que ya estaba protegida
y la navegación de ubicación basada únicamente en fragmentos no cambian; sus ocho alertas parecen ser falsos positivos, no motivos para eliminar código de protección. Superar estas comprobaciones
no demuestra que las alertas de CodeQL se hayan resuelto; vuelve a ejecutar CodeQL para confirmarlo `.github\tests` por separado. Este comando no descarta ninguna alerta.
Validación
Las pruebas de Node sin dependencias comprueban la sintaxis de JavaScript en línea real, comparan/el contenido que no es de proveedores con Git
y verifican la aplicación repetida y el rechazo de
entradas inesperadas.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->