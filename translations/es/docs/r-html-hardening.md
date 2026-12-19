# Refuerzo del HTML generado para las lecciones de R

Los archivos incluidos en el repositorio `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
y `lesson_12.html` incluyen Bootstrap 3.3.5 y jQuery UI 1.11.4 (las lecciones 1–2) o
1.13.2 (las lecciones 4, 11–12). Se trata de parches locales y específicos de dependencias, no de una
actualización de las bibliotecas originales. Se conservan los avisos de licencia existentes.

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
de descarga de código fuente incrustada. Las aplicaciones repetidas no realizan cambios. Valida cada entrada antes de
escribir, y rechaza código de Bootstrap inesperado o patrones de parche de UI/duplicados ausentes,
y termina con un error en lugar de omitir silenciosamente un paquete de proveedor modificado.
Cuando las herramientas de renderizado modifiquen estos paquetes, revisa el nuevo código antes de actualizar
el hash o los patrones de parche esperados. La huella SHA-256 de Bootstrap se comprueba
tras normalizar CRLF a LF, de modo que funcionan tanto los finales de línea del renderizado como los del repositorio.

## Política de parches locales

- Las pestañas de UI escapan las barras invertidas **antes** de los signos de puntuación. La agrupación de botones de opción de la UI heredada
  compara literalmente los nombres del DOM en lugar de interpolarlos en selectores,
  y conserva los ámbitos de formulario y de ausencia de formulario existentes.
- Los destinos de alert, carousel, collapse, dropdown, modal y tab de Bootstrap usan
  búsquedas que solo admiten selectores, en lugar de construir cadenas de jQuery capaces de interpretar HTML.
  Las pestañas siguen aceptando destinos existentes del DOM/de jQuery.
- Los viewports de tooltip/y popover, así como los destinos de affix, tratan las cadenas como selectores, aunque
  conservan los destinos DOM, jQuery y window predeterminados. Las funciones de viewport siguen ejecutándose
  una sola vez con el contexto y el argumento originales; los resultados de tipo cadena también se buscan
  solo como selectores.
- El posicionamiento de la UI heredada trata los destinos de tipo cadena `of` como selectores, igual que la
  versión más reciente de la UI incluida. Ambas versiones de UI también usan búsquedas que solo admiten selectores para
  las cadenas de `within` contenedores, al tiempo que conservan los contenedores de elemento, window y document.
  El posicionamiento heredado usa desplazamientos cero para los contenedores window y/document,
  lo que evita una llamada de jQuery exclusiva para elementos `offset()` en esos objetos.
- Los títulos de tooltip y el contenido de popover/son **solo texto,**, incluidos los valores
  procedentes de atributos DOM o funciones de devolución de llamada, incluso cuando se proporciona `html: true` o `data-html="true"`
  . El marcado se muestra literalmente. Se conserva la construcción de plantilla predeterminada de tooltip/y popover
  de Bootstrap; las plantillas personalizadas siguen considerándose código confiable.

Estos cambios son medidas de defensa en profundidad frente a los siete hallazgos de escape incompleto y los treinta hallazgos de gravedad alta relacionados con el manejo del DOM de
Bootstrap, además de doce hallazgos de gravedad media relacionados con viewport, affix y posicionamiento heredado. También se refuerza el manejo de
contenedores, estrechamente relacionado. No se ha confirmado ninguna ruta de entrada controlada por un atacante en estas páginas estáticas. `within`
El manejo de contenedores, estrechamente relacionado, también se refuerza. No se ha confirmado ninguna ruta de entrada controlada por un atacante en estas páginas estáticas.
El manejo de la interfaz de usuario moderna, ya protegido, `of` y el manejo de
la navegación de ubicación basada únicamente en fragmentos no cambian; sus ocho alertas parecen
ser falsos positivos, no motivos para eliminar código de protección. Superar estas comprobaciones
no demuestra que se hayan resuelto las alertas de CodeQL; vuelve a ejecutar CodeQL para confirmarlo
por separado. Este comando no descarta ninguna alerta.

## Validación

Las pruebas de Node, sin dependencias, comprueban la sintaxis del JavaScript en línea real, comparan
el contenido que no pertenece a proveedores con Git `HEAD`y comprueban la aplicación repetida y el rechazo de entradas
inesperadas. Si Chrome o Edge están instalados, también ejecutan los **scripts de proveedor
incrustados reales** en Chromium sin interfaz gráfica: cadenas peligrosas, nombres de botones de opción
literales/de selector, navegación normal de destinos, tabla de contenido flotante, política de texto de
tooltip/y popover, funciones de devolución de llamada de viewport, opciones de affix, destinos de posicionamiento,
contenedores,/y la carga útil del nombre de archivo de descarga del código fuente/.

Las pruebas detectan las instalaciones estándar de Chrome para Windows/y de Edge, o usan la ruta del ejecutable
en `R_HTML_BROWSER`. Las pruebas del navegador se omiten explícitamente si no se encuentra ninguno;
omitirlas no equivale a validar en un navegador. Los entornos de prueba del navegador y los perfiles aislados se
crean en `.github\tests` y se eliminan después. El ejecutor exige un informe del navegador
completo en un plazo de 40 segundos y termina únicamente los procesos que usan
su perfil aislado, por lo que los procesos del navegador en segundo plano encargados de gestionar/los cierres inesperados no pueden mantener
la prueba esperando indefinidamente. Esta suite no ejecuta R, la renderización de R Markdown ni
CodeQL.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->