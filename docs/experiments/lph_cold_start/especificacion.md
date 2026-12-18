# Especificación de investigación e implementación
## Inserción de usuarios completamente nuevos mediante comunidades y Local Pluralistic Homophily (LPH) en redes de difusión inferidas con NetInf

**Tipo:** especificación técnico-científica para un agente de programación  
**Estado:** propuesta de investigación; las decisiones no confirmadas deben validarse antes de implementarse.  
**Objetivo:** diseñar, implementar y evaluar un método de cold start que incorpore un usuario completamente nuevo a una red de usuarios inferida a partir de cascadas de recomendaciones mediante NetInf, utilizando comunidades y Local Pluralistic Homophily (LPH), y estudiar si esa inserción mejora las recomendaciones de un sistema de filtrado colaborativo basado en redes sociales inferidas (MAFPIN).

---

# 0. Instrucciones generales para el agente

Este documento define el problema científico y el trabajo de ingeniería. No debe interpretarse como una orden de implementar inmediatamente una única solución asumida.

El agente debe:

1. Inspeccionar el repositorio, los datos, los scripts, la implementación existente de NetInf, el cálculo de comunidades, LPH y MAFPIN antes de modificar código.
2. Identificar qué componentes ya existen y reutilizarlos cuando sea razonable.
3. Separar hechos comprobados, decisiones de diseño propuestas e hipótesis por contrastar.
4. No inventar detalles de los artículos científicos ni atribuirles métodos que no estén explícitamente descritos.
5. No modificar silenciosamente la implementación original de NetInf, LPH o MAFPIN. Toda adaptación debe estar aislada, documentada y probada.
6. Construir primero una evaluación reproducible con usuarios históricos simulados como usuarios nuevos.
7. Mantener separadas las métricas estructurales y las métricas de recomendación.
8. Evitar fugas de información (*data leakage*) en la inferencia de red, detección de comunidades, inserción, inicialización de ratings y ajuste de hiperparámetros.
9. Medir el coste computacional y la escalabilidad. La propuesta debe poder convertirse eventualmente en una biblioteca Python útil; no debe depender de probar exhaustivamente todos los subconjuntos posibles de aristas.
10. Entregar código modular, pruebas, configuración, resultados tabulares, gráficos y documentación reproducible.

## 0.1. Contexto confirmado del proyecto

- El grafo representa usuarios.
- La red no es una red social observada directamente: es una red inferida a partir de cascadas de recomendaciones de usuarios.
- La inferencia de la red se realiza con **NetInf**, asociado al trabajo de Manuel Gómez-Rodríguez y colaboradores.
- Una cascada representa un patrón de difusión de la recomendación de un ítem entre usuarios.
- Se estudia **Local Pluralistic Homophily (LPH)**, no Locality-Sensitive Hashing ni Label Propagation.
- La investigación pretende combinar:
  - el trabajo de Barraza/Barrasa y Ovalle sobre Local Pluralistic Homophily y comunidades superpuestas (verificar nombres, autores, título y publicación exactos en los documentos originales);
  - el trabajo de Santiago Uribe, Carlos Ovalle y Jorge Finque relacionado con sistemas de recomendación de filtrado colaborativo con redes sociales inferidas, denominado en el proyecto **MAFPIN** (verificar título, autores y definición exacta en el documento original).
- El problema objetivo es **cold start de usuario**: el usuario es completamente nuevo para la red y no aparece en las cascadas históricas utilizadas para inferirla.
- En el planteamiento inicial, el usuario nuevo tiene un vector de ratings vacío.
- La meta es insertarlo en la red inferida aprovechando comunidades y LPH y, posteriormente, utilizar la red resultante en el proceso de filtrado colaborativo.
- Se ha planteado como idea adicional inicializar o estimar el vector de ratings vacío usando información de usuarios de la misma comunidad o usuarios relacionados mediante LPH. Esta idea debe evaluarse como un componente separado, no confundirse con el efecto de la inserción de aristas.
- Una preocupación de diseño es que el proceso no sea excesivamente costoso. Se debe priorizar una estrategia localizada y eficiente, evitando búsquedas combinatorias exhaustivas.

**Importante:** LPH caracteriza patrones de homofilia local en términos de pertenencia/solapamiento de comunidades. No debe asumirse que maximizar LPH equivale a encontrar vecinos con gustos similares, ni que una arista de NetInf representa necesariamente similitud de preferencias. La relación entre difusión, comunidades, homofilia y gustos es precisamente una pregunta empírica de esta investigación.

---

# 1. Planteamiento científico

## 1.1. Problema

Dada una red dirigida o ponderada de usuarios inferida a partir de cascadas de recomendaciones mediante NetInf, se desea incorporar un usuario nuevo \(u\) que no participó en las cascadas históricas usadas para inferirla.

La red existente es:

\[
G=(V,E)
\]

donde:
- \(V\) es el conjunto de usuarios históricos;
- \(E\) es el conjunto de aristas inferidas por NetInf;
- cada arista puede tener dirección, peso y/o parámetros temporales según la implementación concreta;
- las comunidades se calculan sobre \(G\), posiblemente con solapamiento.

Llega un usuario nuevo \(u\notin V\). Se busca producir un conjunto de conexiones candidatas:

\[
E_u = \{(u,v):v\in V\}\cup\{(v,u):v\in V\}
\]

o el subconjunto de direcciones permitido por la semántica de la red. No asumir que las aristas son no dirigidas: comprobarlo en NetInf y MAFPIN.

El resultado de la inserción será:

\[
G'=(V\cup\{u\}, E\cup E_u^*)
\]

donde \(E_u^*\) es el conjunto de aristas seleccionado por el método propuesto.

A continuación, se utiliza \(G'\) dentro del recomendador MAFPIN o de su implementación disponible para generar recomendaciones para \(u\).

## 1.2. Distinción conceptual esencial

La investigación debe distinguir tres afirmaciones:

1. **Compatibilidad estructural:** la posición asignada a \(u\) es coherente con patrones comunitarios y de LPH presentes en la red.
2. **Información relacional predictiva:** las identidades de los vecinos seleccionados aportan información sobre los gustos o ratings de \(u\).
3. **Utilidad para recomendación:** usar esas conexiones produce una mejora medible en las recomendaciones de ítems no observados.

Estas afirmaciones no son equivalentes:

\[
\text{Compatibilidad estructural}\not\Rightarrow\text{Información predictiva}
\]

\[
\text{Homofilia comunitaria}\not\Rightarrow\text{Similitud de preferencias}
\]

\[
\text{Influencia en difusión}\not\Rightarrow\text{Similitud de preferencias}
\]

NetInf infiere una estructura que explica patrones de difusión según su modelo y los datos de cascadas. Eso no convierte automáticamente sus aristas en relaciones de amistad, confianza, homofilia o similitud de gustos. La investigación debe comprobar empíricamente si la estructura inferida resulta útil para el recomendador.

## 1.3. Pregunta principal

> ¿La Local Pluralistic Homophily proporciona información predictiva útil para insertar usuarios completamente nuevos en redes de difusión inferidas, más allá de preservar la estructura comunitaria de la red?

Versión en inglés:

> Does Local Pluralistic Homophily provide predictive information for cold-start user insertion in inferred diffusion networks, beyond preserving their community structure?

## 1.4. Preguntas secundarias

- ¿Puede LPH orientar la selección de conexiones para un nodo completamente nuevo?
- ¿La inserción basada en LPH mejora las propiedades estructurales locales frente a una inserción aleatoria controlada o una inserción guiada solo por comunidades?
- ¿Las conexiones concretas seleccionadas mediante LPH contienen información sobre los gustos del usuario?
- ¿La mejora predictiva se mantiene al compararla con un placebo que conserva propiedades estructurales similares, pero altera la identidad de los vecinos?
- ¿La posible mejora procede de la estructura de la red, de la inicialización del vector de ratings o de la interacción entre ambos componentes?
- ¿Cómo varía el beneficio según la cantidad y el tipo de información inicial disponible?
- ¿Cuál es el coste computacional de insertar un usuario y cómo escala con el tamaño de la red?

---

# 2. Objetivos

## 2.1. Objetivo general

Diseñar y evaluar un método de inserción de usuarios completamente nuevos en redes de difusión inferidas mediante NetInf, utilizando comunidades y Local Pluralistic Homophily, e integrar la red resultante en un sistema de filtrado colaborativo basado en redes sociales inferidas, para determinar si la inserción mejora la calidad predictiva de las recomendaciones.

## 2.2. Objetivos específicos

1. Reproducir y documentar la construcción de la red mediante NetInf.
2. Reproducir y documentar la detección de comunidades y el cálculo de LPH.
3. Definir una estrategia de inserción para un nodo sin conexiones históricas.
4. Diseñar métodos de referencia que permitan aislar el aporte de comunidades y LPH.
5. Diseñar un placebo que conserve propiedades estructurales relevantes, pero destruya o reduzca la asociación específica entre la identidad de los vecinos y sus preferencias.
6. Integrar cada red resultante con el mismo recomendador MAFPIN.
7. Separar el efecto de la inserción de red del efecto de inicializar el vector de ratings del usuario.
8. Evaluar calidad predictiva, calidad estructural, robustez y coste computacional.
9. Formular conclusiones que distingan compatibilidad estructural de utilidad predictiva.

---

# 3. Definiciones y notación

| Símbolo | Definición |
|---|---|
| \(G=(V,E)\) | Red histórica inferida mediante NetInf |
| \(u\) | Usuario nuevo simulado |
| \(G'\) | Red después de insertar a \(u\) |
| \(E_u^*\) | Aristas seleccionadas para conectar a \(u\) |
| \(C\) | Conjunto de cascadas |
| \(c_i\) | Una cascada de recomendaciones |
| \(\mathcal{K}\) | Conjunto de comunidades detectadas |
| \(K_j\) | Comunidad \(j\) |
| \(m(v)\) | Pertenencia comunitaria de un nodo, posiblemente múltiple |
| \(LPH(v)\) | Medida LPH del nodo \(v\), según la definición exacta del artículo |
| \(R\) | Matriz usuario-ítem de ratings |
| \(R_u\) | Vector de ratings del usuario \(u\) |
| \(I_{train}\) | Ratings disponibles para entrenamiento |
| \(I_{test}\) | Ratings ocultos usados como ground truth |
| \(B\) | Presupuesto de conexiones para el usuario nuevo |

No confundir el número de recomendaciones \(K\) con una comunidad \(K_j\). En código utilizar nombres inequívocos.

---

# 4. Revisión obligatoria de los trabajos originales

Antes de implementar, el agente debe localizar y leer los documentos originales disponibles en el repositorio o proporcionados por el investigador.

## 4.1. Trabajo sobre LPH

Verificar:
- título exacto;
- autores y orden;
- año y venue;
- definición matemática exacta de Local Pluralistic Homophily;
- cómo se representan las comunidades;
- si las comunidades pueden solaparse;
- si LPH es una propiedad de un nodo, una arista, una vecindad o una agregación;
- rango y normalización de la medida;
- cómo se tratan nodos sin vecinos;
- cómo se tratan nodos con múltiples pertenencias;
- qué propiedades estructurales se usan en sus experimentos;
- si hay una distribución empírica de LPH reutilizable;
- limitaciones reconocidas por los autores.

No sustituir la definición publicada por una fórmula intuitiva. Implementar una versión fiel y añadir pruebas unitarias basadas en ejemplos del artículo cuando sea posible.

## 4.2. Trabajo MAFPIN

Verificar:
- título exacto, autores, año y publicación;
- qué significa MAFPIN;
- cómo se construye la red inferida;
- cómo se integra la red con el filtrado colaborativo;
- qué algoritmo de factorización o recomendación se usa;
- qué matrices de entrada necesita;
- cómo se utilizan las aristas, pesos y direcciones;
- cómo se trata un usuario sin ratings;
- si hay código disponible;
- cuáles son los baselines y métricas originales;
- qué condiciones experimentales se deben reproducir.

No asumir que cualquier recomendador de factorización de matrices equivale a MAFPIN. Si se utiliza una implementación aproximada, documentar qué partes son fieles y cuáles son extensiones.

## 4.3. NetInf

Verificar la versión concreta usada:
- función objetivo;
- modelo de transmisión;
- tratamiento de cascadas;
- dirección de las aristas;
- pesos;
- parámetros temporales;
- restricciones de grado;
- criterio de parada;
- aproximaciones y garantías;
- preprocesamiento de cascadas.

La red inferida debe reconstruirse de manera reproducible y con los mismos parámetros en todos los métodos comparados.

---

# 5. Datos y protocolo de evaluación sin fuga de información

Esta sección es crítica. Un experimento de cold start no es válido si el usuario de prueba o su información futura participa indirectamente en la construcción de la red o en la selección de sus vecinos.

## 5.1. Formato de cascadas

El formato utilizado anteriormente en el proyecto se ha descrito como líneas que alternan pares:

```text
user_node,timestamp
```

Cada línea representa una cascada de un ítem, con usuarios y marcas temporales en orden de difusión. Confirmar el formato exacto del archivo real antes de implementar el parser.

Se ha considerado que los timestamps están en segundos Unix. Confirmar:
- zona/unidad;
- orden temporal;
- tratamiento de timestamps iguales;
- duplicados de usuario dentro de una cascada;
- cascadas con un solo usuario;
- usuarios desconocidos;
- identificador del ítem asociado a cada cascada.

El código debe validar entradas y producir errores descriptivos ante datos inconsistentes.

## 5.2. Formato de ratings

Se ha trabajado con una matriz de ratings derivada de columnas:

```text
UserId, ItemId
```

Confirmar si existe una columna de rating explícita, timestamp de rating, rating implícito o solamente interacción binaria.

Documentar:
- escala de ratings;
- tratamiento de valores faltantes;
- duplicados;
- usuarios e ítems;
- si las interacciones son explícitas o implícitas;
- cómo se construyen los conjuntos de entrenamiento y prueba.

## 5.3. Separación de usuarios

Crear particiones reproducibles:
- usuarios de referencia/entrenamiento \(U_{train}\);
- usuarios de prueba \(U_{test}\), simulados como nuevos.

Para cada usuario \(u\in U_{test}\), su información debe excluirse de la construcción de la red:
- excluir sus apariciones de las cascadas usadas para NetInf;
- excluir sus aristas incidentes;
- excluirlo de la detección de comunidades;
- excluir sus ratings de cualquier entrenamiento que pudiera revelar sus preferencias de prueba.

**La red base debe reconstruirse usando únicamente la información permitida de \(U_{train}\).**

No basta con borrar el nodo del grafo final si sus cascadas ya influyeron en las aristas inferidas entre otros usuarios.

## 5.4. División de ratings del usuario de prueba

Simular diferentes grados de cold start:
- **Cold start estricto:** cero ratings conocidos.
- **Pocas señales:** un pequeño número de ratings conocidos, por ejemplo 1, 3 o 5, si los datos lo permiten.
- **Cold start parcial:** un número mayor de ratings conocidos.

Los ratings ocultos deben permanecer fuera de:
- construcción de red;
- selección de comunidades;
- selección de vecinos;
- cálculo de LPH;
- inicialización de perfiles;
- ajuste de hiperparámetros;
- selección de presupuesto de aristas.

Si hay ratings de semilla, solo se pueden utilizar los explícitamente permitidos por la condición experimental.

## 5.5. División temporal, si hay timestamps

Cuando existan timestamps confiables, preferir una evaluación temporal:
- usar información anterior al instante de llegada simulado;
- tratar al usuario como nuevo en ese instante;
- evaluar sobre ratings/interacciones posteriores.

Esto aproxima mejor el despliegue real y evita que información futura influya en la inserción.

Si no hay timestamps suficientes, utilizar una partición aleatoria por usuario, pero declararla como simulación retrospectiva y discutir sus limitaciones.

## 5.6. Repeticiones y semillas

- Ejecutar varias semillas de partición.
- Guardar las semillas en configuración y resultados.
- No elegir la semilla que favorezca al método propuesto.
- Mantener las mismas particiones para todos los métodos (comparación emparejada).
- Informar número de usuarios, cascadas, aristas, comunidades, ratings y usuarios evaluables en cada repetición.

---

# 6. Método propuesto: inserción guiada por comunidades y LPH

Nombre provisional: **LPH-CS** (*Local Pluralistic Homophily for Cold-Start insertion*). Es un nombre de trabajo, no un algoritmo previamente publicado.

## 6.1. Idea general

El método debe:
1. caracterizar al usuario nuevo con la información realmente disponible;
2. identificar comunidades candidatas o una distribución de afinidad comunitaria;
3. generar un conjunto acotado de usuarios candidatos;
4. seleccionar conexiones usando una estrategia guiada por comunidades y LPH;
5. construir \(G'\) sin reconstruir toda la red;
6. entregar la red al recomendador;
7. registrar decisiones y métricas.

## 6.2. Restricción fundamental del usuario aislado

Un usuario completamente nuevo no tiene vecinos en la red. Por tanto, no puede calcularse directamente su LPH original como si ya tuviera una vecindad observada.

El algoritmo no debe afirmar que conoce \(LPH(u)\) antes de seleccionar aristas.

En su lugar, debe utilizar LPH de la red existente como:
- estadística de referencia;
- señal para evaluar posibles vecindades;
- distribución objetivo o regularizador;
- criterio para seleccionar conjuntos de vecinos.

Después de insertar aristas, se puede calcular una LPH inducida o resultante para \(u\), siempre que la definición matemática original lo permita. Distinguirla de la LPH observada de un nodo histórico.

## 6.3. Fase A: perfil o señales iniciales

La implementación debe admitir distintas fuentes de información, sin asumir que siempre existen:
1. ratings iniciales;
2. interacciones con ítems;
3. atributos del usuario;
4. metadatos de ítems consumidos;
5. señales externas autorizadas;
6. ninguna señal individual.

Registrar explícitamente qué señales se utilizaron.

Si el usuario no tiene ratings ni atributos ni interacciones, no es posible inferir sus gustos individuales a partir de su identidad desconocida. En ese caso, solo puede generarse una inserción basada en un prior poblacional o una asignación no personalizada. Esta condición debe aparecer como escenario de referencia, no como personalización real.

## 6.4. Fase B: afinidad comunitaria

Cuando existan señales de usuario, estimar una distribución de afinidad sobre comunidades:

\[
q_u(K_j), \quad \sum_j q_u(K_j)=1
\]

La función para estimar \(q_u\) depende de la fuente de información y debe ser modular.

Posibles variantes:
- similitud entre el perfil del usuario y perfiles agregados de comunidades;
- similitud con usuarios representativos de cada comunidad;
- afinidad derivada de atributos o ítems iniciales;
- asignación probabilística a comunidades;
- asignación múltiple cuando la teoría de comunidades superpuestas lo permita.

No utilizar ratings de prueba para estimar \(q_u\).

Si no hay información individual, no inventar una distribución personalizada. Utilizar un prior claramente identificado (por ejemplo, distribución de tamaños de comunidades) o una asignación poblacional, y reportar que el escenario carece de información personalizada.

## 6.5. Fase C: generación de candidatos

Evitar evaluar todos los nodos si la red es grande.

Generar un conjunto \(C_u\subseteq V\) mediante:
- nodos de las comunidades con mayor \(q_u(K_j)\);
- representantes o nodos prototípicos de esas comunidades;
- nodos de comunidades secundarias para permitir diversidad;
- candidatos adicionales para evitar sesgo excesivo hacia comunidades grandes.

Controlar el tamaño máximo de candidatos y registrar:
- número de candidatos;
- comunidades representadas;
- tiempo de generación;
- método de muestreo;
- proporción de candidatos por comunidad.

Si no hay perfil individual, la generación de candidatos debe ser no personalizada y servir como baseline.

## 6.6. Fase D: selección de aristas

El algoritmo debe comparar al menos estas estrategias.

### Variante LPH directa

Evaluar cómo cada conjunto candidato de conexiones modifica la medida LPH relevante, según la definición original.

### Variante basada en distribución de LPH

En vez de maximizar LPH, orientar la inserción hacia una distribución objetivo aprendida de nodos existentes comparables.

Formulación conceptual:

\[
\min_{F\subseteq C_u}
D\left(\widehat{P}_{u,F}(LPH), P_{\text{ref}}(LPH)\right)
\]

donde:
- \(F\) es el conjunto de conexiones seleccionadas;
- \(P_{\text{ref}}\) es una distribución de referencia de LPH;
- \(\widehat{P}_{u,F}\) es una representación de la estructura inducida por la inserción;
- \(D\) es una distancia entre distribuciones.

Esta es una formulación de investigación, no una fórmula publicada de LPH. El agente debe proponer y justificar cómo se construyen ambas distribuciones y qué distancia usar, sin asumir que la fórmula anterior es directamente computable con la definición original.

### Variante con objetivo mixto

Una posible función experimental:

\[
J(F)=
\alpha S_{\text{community}}(u,F)
+\beta S_{\text{LPH}}(u,F)
+\gamma S_{\text{available}}(u,F)
-\lambda |F|
\]

Donde:
- \(S_{\text{community}}\): compatibilidad con la distribución comunitaria estimada;
- \(S_{\text{LPH}}\): compatibilidad con patrones de LPH;
- \(S_{\text{available}}\): señal adicional realmente disponible (por ejemplo, similitud basada en ratings de semilla o atributos);
- \(|F|\): penalización por número de aristas.

Los pesos \(\alpha,\beta,\gamma,\lambda\) deben seleccionarse únicamente con datos de validación, nunca con ratings de prueba.

No incluir \(S_{\text{available}}\) si la señal no está disponible en el escenario. No llamar causal a esta función objetivo: es un criterio de selección de conexiones.

## 6.7. Presupuesto de conexiones

Comparar métodos con presupuestos equivalentes:
- \(B=1\);
- \(B=3\);
- \(B=5\);
- \(B=10\);
- otros valores justificados por el tamaño de la red.

Los valores concretos deben adaptarse al grafo y a la distribución de grados.

No permitir que LPH gane simplemente porque se le permite crear más aristas que a los baselines.

## 6.8. Dirección y peso de aristas

La red de NetInf puede ser dirigida y ponderada. El agente debe:
- respetar la semántica original;
- no convertir automáticamente aristas dirigidas en no dirigidas;
- definir si el usuario nuevo puede ser origen, destino o ambos;
- definir cómo se asigna el peso de una arista nueva;
- comprobar si MAFPIN espera aristas dirigidas, no dirigidas, binarias o ponderadas.

Si no hay evidencia que permita estimar dirección o peso, tratar estas decisiones como variantes experimentales y documentar el supuesto.

## 6.9. Eficiencia

No enumerar todos los subconjuntos de \(C_u\). Utilizar estrategias escalables:
- selección greedy;
- ranking de candidatos;
- búsqueda local limitada;
- muestreo de candidatos;
- top-\(B\);
- caché de estadísticas comunitarias y LPH;
- actualización local de métricas cuando sea matemáticamente válida.

Medir tiempo y memoria por usuario, y el coste de preparar la red base.

---

# 7. Métodos de comparación (baselines)

Todos deben recibir la misma información disponible y el mismo presupuesto de conexiones, salvo que una condición experimental indique expresamente lo contrario.

## A. Inserción aleatoria controlada

Seleccionar vecinos al azar, controlando en lo posible:
- grado de los nodos seleccionados;
- comunidad o tamaño de comunidad;
- dirección;
- número de aristas;
- distribución de pesos.

No utilizar una aleatoriedad ingenua que conecte siempre con nodos de grado bajo o comunidades pequeñas si LPH elige nodos de otra distribución.

Guardar semillas de muestreo.

## B. Inserción guiada solo por comunidades

Usar la afinidad comunitaria \(q_u(K_j)\), sin LPH.

Seleccionar nodos de las comunidades candidatas. Este baseline mide el aporte incremental de LPH sobre la información comunitaria.

## C. Inserción LPH-CS

Método propuesto que utiliza comunidades y LPH para orientar la selección de vecinos.

## D. Placebo estructural

Esta condición es crucial.

Generar conexiones alternativas que mantengan, en la medida posible:
- el mismo presupuesto \(B\);
- la distribución de comunidades de los vecinos;
- grados similares de los vecinos seleccionados;
- dirección y peso comparables;
- estadísticas de LPH o compatibilidad estructural comparables.

Pero alterar la identidad concreta de los vecinos, para reducir la correspondencia específica entre vecinos y preferencias del usuario.

El placebo no debe destruir toda la estructura, porque entonces la comparación sería demasiado fácil. Su propósito es responder:

> Si dos inserciones tienen propiedades estructurales parecidas, ¿la identidad de los vecinos seleccionados por LPH aporta información predictiva adicional?

Implementar varias estrategias placebo y validar que:
1. sus métricas estructurales se parecen a las del método LPH dentro de tolerancias predefinidas;
2. sus vecinos concretos son distintos;
3. su asociación con las preferencias del usuario es menor o no está seleccionada deliberadamente;
4. el procedimiento no usa ratings de prueba para crear el placebo.

Posibles mecanismos:
- permutar identidades de vecinos dentro de estratos de grado y comunidad;
- muestrear vecinos alternativos de las mismas comunidades y rangos de grado;
- reconfigurar conexiones manteniendo secuencias de pertenencia comunitaria y grado.

La implementación debe comprobar las propiedades preservadas y reportar cuánto se preservó realmente. No llamar “placebo equivalente” a uno que no pasa esas comprobaciones.

## E. Sin red para el usuario nuevo

El usuario no recibe aristas nuevas. Ejecutar el baseline de recomendación disponible sin información relacional específica para él.

Este baseline debe definirse con cuidado: si MAFPIN no puede producir recomendaciones para un usuario aislado, usar un fallback documentado (popularidad, promedio, prior de comunidad, etc.) y reportarlo por separado.

## F. Baselines adicionales opcionales

Solo después de tener los anteriores:
- k-nearest neighbors basado en ratings de semilla;
- similitud de perfiles/atributos;
- conexión a representantes comunitarios;
- selección basada en similitud de embeddings, si hay un modelo inductivo válido.

No añadir muchos baselines antes de tener una comparación limpia y reproducible.

---

# 8. Métricas: dos familias que nunca deben confundirse

## 8.1. Métricas estructurales

Medir por separado:
- LPH del usuario después de la inserción, si está definida;
- distribución de LPH en los nodos afectados;
- distancia entre la distribución local y la distribución de referencia;
- modularidad, con advertencia de que una mejora de modularidad no implica mejor recomendación;
- número de comunidades tocadas;
- distribución de pertenencias comunitarias;
- diversidad comunitaria de los vecinos;
- grado de entrada y salida;
- conectividad;
- cambios locales y globales en el grafo;
- estabilidad de las comunidades.

No maximizar todas las métricas sin justificación. Una inserción que maximiza homofilia puede reducir diversidad y eliminar conexiones entre comunidades.

## 8.2. Métricas predictivas

Para recomendaciones top-\(K\):
- Precision@K;
- Recall@K;
- NDCG@K;
- MAP@K, si corresponde;
- Hit Rate@K;
- cobertura de catálogo;
- diversidad de recomendaciones, si es relevante.

Para ratings explícitos:
- RMSE;
- MAE.

Elegir métricas según el tipo de feedback y el objetivo del sistema. No mezclar métricas de ranking y rating sin explicar sus diferencias.

## 8.3. Métricas computacionales

- tiempo de generación de candidatos;
- tiempo de selección de aristas;
- tiempo total de inserción;
- memoria máxima;
- número de candidatos evaluados;
- número de operaciones de cálculo LPH;
- coste de actualización del grafo;
- coste del recomendador;
- coste de preparación de la red base.

Reportar tiempo por usuario y tiempo total para un lote de usuarios.

## 8.4. Robustez

Medir variación según:
- tamaño de red;
- número de comunidades;
- solapamiento comunitario;
- presupuesto \(B\);
- número de ratings de semilla;
- densidad de ratings;
- distribución de grados;
- proporción de usuarios en comunidades pequeñas;
- parámetros de NetInf;
- ruido en cascadas, si es posible simularlo.

---

# 9. Experimento 1: ¿LPH mejora la compatibilidad estructural?

## 9.1. Objetivo

Determinar si la inserción LPH produce una posición estructural más compatible con los patrones comunitarios de la red que los métodos de control.

Este experimento no pretende demostrar utilidad predictiva.

## 9.2. Procedimiento

Para cada usuario \(u\) de prueba:

1. Construir la red base excluyendo al usuario y sus cascadas.
2. Detectar comunidades sobre la red base.
3. Calcular LPH de los nodos de referencia.
4. Construir la información inicial permitida de \(u\).
5. Ejecutar inserción aleatoria controlada.
6. Ejecutar inserción por comunidades.
7. Ejecutar inserción LPH-CS.
8. Ejecutar placebo estructural.
9. Calcular métricas estructurales después de cada inserción.
10. Guardar resultados por usuario y semilla.

## 9.3. Comparaciones principales

- LPH-CS vs aleatorio controlado.
- LPH-CS vs comunidades.
- LPH-CS vs placebo.

## 9.4. Interpretación

Si LPH-CS mejora las métricas estructurales frente a los controles, se obtiene evidencia de compatibilidad estructural.

No se puede concluir que mejore recomendaciones hasta realizar los experimentos predictivos.

---

# 10. Experimento 2: ¿Las conexiones específicas aportan información predictiva?

## 10.1. Objetivo

Comprobar si los vecinos específicos elegidos por LPH aportan información sobre los gustos del usuario, más allá de que la inserción tenga una estructura comunitaria plausible.

## 10.2. Procedimiento

1. Utilizar las mismas particiones y usuarios del Experimento 1.
2. Generar para cada usuario una inserción con cada método.
3. Mantener fijo el recomendador MAFPIN.
4. Mantener fijos los hiperparámetros del recomendador.
5. Mantener fijo el conjunto de ítems candidatos.
6. Mantener fijo el protocolo de ratings conocidos/ocultos.
7. Generar recomendaciones para cada condición.
8. Evaluar contra ratings o interacciones ocultas.
9. Comparar métricas por usuario.

## 10.3. Comparación crucial

LPH-CS vs placebo estructural.

Si ambos tienen métricas estructurales equivalentes, pero LPH-CS obtiene mejores métricas de recomendación, hay evidencia de que la identidad de los vecinos seleccionados aporta información predictiva adicional.

Si LPH-CS y placebo tienen rendimiento similar, no se ha demostrado que la selección específica de vecinos por LPH aporte información predictiva más allá de las propiedades estructurales preservadas.

Si LPH-CS mejora frente al aleatorio, pero no frente al placebo, la mejora puede explicarse por estructura comunitaria o propiedades generales del vecindario, no necesariamente por la selección específica de vecinos basada en LPH.

## 10.4. Precaución interpretativa

El experimento manipula experimentalmente el método de inserción bajo condiciones controladas. Sin embargo, la conclusión depende de:
- asignación aleatoria o comparación emparejada;
- ausencia de fuga de información;
- placebo correctamente validado;
- mismo recomendador y mismo presupuesto;
- tratamiento consistente de usuarios e ítems.

No afirmar causalidad solo porque se observe una diferencia de métricas.

---

# 11. Experimento 3: diseño factorial de inserción de red × uso de vecinos

Este es el experimento factorial principal para separar el efecto de la estructura de inserción del efecto de utilizar información relacional en el recomendador.

## 11.1. Factores

### Factor A: método de inserción

- A0: inserción de control (preferentemente comunidades o un baseline controlado previamente definido).
- A1: inserción LPH-CS.

### Factor B: uso de información de vecinos en el recomendador

- B0: no utilizar la información de las aristas incidentes del usuario nuevo.
- B1: utilizar la información de vecinos mediante el mecanismo definido por MAFPIN.

Esto produce un diseño \(2\times2\).

## 11.2. Matriz factorial

| Condición | Inserción | Información de vecinos |
|---|---|---|
| E1 (A0B0) | Control | Desactivada |
| E2 (A1B0) | LPH-CS | Desactivada |
| E3 (A0B1) | Control | Activada |
| E4 (A1B1) | LPH-CS | Activada |

## 11.3. Interpretación de cada contraste

### E2 − E1: efecto estructural sin uso relacional

Si la información de vecinos está realmente desactivada, las diferencias predictivas entre E2 y E1 no deberían aparecer por las nuevas aristas. Si aparecen, investigar si el recomendador usa indirectamente la red, si cambió otra variable o si existe fuga.

Este contraste funciona también como control de implementación.

### E3 − E1: efecto de usar vecinos bajo inserción de control

Mide si utilizar conexiones de una inserción de control aporta información predictiva frente a no usar esas conexiones.

### E4 − E3: efecto de LPH cuando el recomendador utiliza vecinos

Este es uno de los contrastes centrales. Mide si la inserción LPH mejora las recomendaciones frente al método de control cuando el recomendador aprovecha las conexiones.

### Interacción A×B

La interacción permite comprobar si el efecto de activar la información de vecinos es diferente bajo LPH que bajo el control.

Con una métrica \(Y\), la interacción puede expresarse como:

\[
\Delta_{AB} =
(Y_{A1B1}-Y_{A1B0})
-
(Y_{A0B1}-Y_{A0B0})
\]

Un valor positivo para métricas donde más es mejor indica que el uso de vecinos produce un beneficio mayor cuando la inserción se realiza con LPH.

Para RMSE/MAE, invertir la interpretación del signo o definir una transformación en la que valores mayores sean mejores.

## 11.4. Condición de validez

B0 debe desactivar realmente la contribución de las aristas incidentes del usuario. No debe eliminar la red completa del sistema si se pretende conservar el resto del comportamiento MAFPIN. Documentar exactamente qué componente se desactiva.

Si el recomendador no tiene una opción nativa para desactivar la información de vecinos solo para el usuario nuevo, implementar un adaptador experimental que permita aislar esa contribución sin modificar silenciosamente el algoritmo original.

---

# 12. Experimento 4: separar inserción de red e inicialización del vector de ratings

Este experimento es especialmente importante porque el usuario objetivo tiene inicialmente un vector de ratings vacío.

Una mejora en las recomendaciones podría provenir de:
- la selección de vecinos;
- la forma de inicializar \(R_u\);
- la interacción entre ambas cosas.

No atribuir al método de inserción una mejora causada por una inicialización distinta del vector de ratings.

## 12.1. Factores

### Factor A: inserción de red

- A0: método de control (por ejemplo, comunidades).
- A1: LPH-CS.

### Factor B: inicialización del vector de ratings

- B0: baseline no personalizado o prior global documentado.
- B1: inicialización basada en la comunidad del usuario.
- B2: inicialización basada en vecinos seleccionados por el método de inserción.

Esto es un diseño \(2\times3\), si todas las combinaciones son técnicamente válidas.

Opcionalmente añadir:
- inicialización basada en promedio de comunidad;
- promedio ponderado por afinidad comunitaria;
- promedio ponderado por pesos de aristas;
- promedio de vecinos LPH;
- método original MAFPIN, si ya define una inicialización.

## 12.2. Reglas para inicializar ratings

La inicialización debe usar exclusivamente información disponible en el momento de llegada.

Ejemplos:

### Promedio global por ítem

\[
\hat r_{u,i}=\bar r_i
\]

donde el promedio se calcula únicamente con ratings de entrenamiento.

### Promedio de comunidad

\[
\hat r_{u,i} =
\frac{\sum_{v\in K(u)} w_v r_{v,i}}
{\sum_{v\in K(u)}w_v}
\]

donde:
- \(K(u)\) es la comunidad o conjunto de comunidades asignadas al usuario;
- \(w_v\) puede ser uniforme o derivarse de afinidad disponible;
- \(r_{v,i}\) solo existe si el usuario \(v\) ha valorado el ítem \(i\).

### Promedio de vecinos insertados

\[
\hat r_{u,i} =
\frac{\sum_{v\in N(u)} w_{uv}r_{v,i}}
{\sum_{v\in N(u)}w_{uv}}
\]

donde \(N(u)\) son los vecinos seleccionados y los pesos deben proceder de la inserción o de información admisible.

Manejar denominador cero y falta de ratings de vecinos mediante fallback explícito.

**Advertencia:** una matriz imputada no debe confundirse con ratings realmente observados. Guardar una máscara que distinga:
- ratings observados;
- ratings imputados;
- ratings ocultos de evaluación.

No entrenar ni evaluar como si los valores imputados fueran ground truth.

## 12.3. Diseño factorial

| Condición | Inserción | Inicialización |
|---|---|---|
| R1 | Control | Global |
| R2 | LPH | Global |
| R3 | Control | Comunidad |
| R4 | LPH | Comunidad |
| R5 | Control | Vecinos seleccionados |
| R6 | LPH | Vecinos seleccionados |

Contrastes:
- R2 − R1: efecto de LPH con inicialización global.
- R4 − R3: efecto de LPH con inicialización comunitaria.
- R6 − R5: efecto de LPH con inicialización basada en vecinos.
- R3 − R1 y R5 − R1: efecto de la inicialización por sí misma bajo inserción control.
- R4 − R2 y R6 − R2: efecto de la inicialización cuando la inserción es LPH.
- interacción inserción × inicialización: determina si una inicialización funciona especialmente bien con una estrategia de inserción.

## 12.4. Caso de cero ratings

Para el cold start estricto, \(R_u\) está vacío. La inicialización no debe crear información individual ficticia. Un promedio de comunidad es una predicción basada en la población, no una observación del gusto del usuario.

Evaluar esta condición como un mecanismo de prior. Los ratings ocultos del usuario se usan exclusivamente como ground truth.

Si MAFPIN requiere un vector de ratings no vacío, documentar exactamente cómo se adapta el método. No rellenar el vector con ratings reales ocultos.

---

# 13. Experimento 5: sensibilidad a la cantidad de información inicial

El método puede funcionar de forma distinta según cuántas señales tenga el usuario.

Crear escenarios:
- 0 ratings;
- 1 rating;
- 3 ratings;
- 5 ratings;
- un nivel mayor, si el dataset lo permite.

Para cada escenario:
- usar las mismas reglas de partición;
- revelar solo el número permitido de ratings;
- mantener el resto oculto;
- repetir con varias selecciones de ratings de semilla;
- medir cómo cambian estructura, recomendaciones y coste.

También distinguir:
- ratings de semilla aleatorios;
- ratings de semilla seleccionados temporalmente;
- señales de atributos o metadatos sin ratings.

No comparar escenarios como si tuvieran la misma cantidad de información.

---

# 14. Hipótesis científicas y criterios de aceptación

Las hipótesis deben registrarse antes de analizar los resultados finales. Especificar métricas primarias, secundarias y dirección esperada.

## H1. Compatibilidad estructural

**Enunciado:** la inserción basada en LPH produce una estructura local más compatible con los patrones comunitarios de la red que la inserción de control.

**Evaluación:** Experimento 1.

**Evidencia esperada:** mejora en métricas estructurales predefinidas.

**No demuestra:** mejora en gustos ni recomendaciones.

## H2. Aporte incremental de LPH sobre comunidades

**Enunciado:** incorporar LPH a la selección comunitaria de conexiones mejora la calidad estructural respecto a utilizar únicamente comunidades.

**Evaluación:** LPH-CS vs Community-only.

**Evidencia esperada:** diferencia favorable en métricas estructurales.

## H3. Información predictiva específica de los vecinos

**Enunciado:** las conexiones seleccionadas por LPH proporcionan información predictiva sobre los gustos del usuario más allá de las propiedades estructurales preservadas por el placebo.

**Evaluación:** Experimento 2, LPH-CS vs placebo estructural validado.

**Evidencia esperada:** mejora en métricas predictivas con estructura placebo equivalente.

Esta es una de las hipótesis más importantes de toda la investigación.

## H4. Utilidad de LPH para el recomendador

**Enunciado:** cuando el recomendador aprovecha las aristas incidentes del usuario nuevo, la inserción LPH produce mejores recomendaciones que la inserción de control.

**Evaluación:** contraste E4 − E3 del factorial \(2\times2\).

## H5. Interacción entre inserción y uso de vecinos

**Enunciado:** el efecto de activar la información relacional depende del método usado para insertar al usuario.

**Evaluación:** interacción A×B del Experimento 3.

## H6. Efecto de la inicialización de ratings

**Enunciado:** la inicialización del vector de ratings basada en comunidades o vecinos mejora las recomendaciones frente al prior global, y su efecto puede depender de la estrategia de inserción.

**Evaluación:** Experimento 4.

## H7. Sensibilidad al nivel de información inicial

**Enunciado:** el beneficio relativo de LPH varía según la cantidad de información inicial disponible del usuario.

**Evaluación:** Experimento 5.

## H8. Eficiencia

**Enunciado:** la estrategia localizada puede insertar usuarios con un coste computacional inferior al de reconstruir la red completa, manteniendo una calidad predictiva comparable o superior según el objetivo establecido.

**Evaluación:** mediciones de tiempo y memoria, comparación con reconstrucción completa cuando sea viable.

## 14.1. Resultados nulos o negativos

No considerar un resultado negativo como fallo de implementación automáticamente.

Ejemplos:
- H1 apoyada, H3 no apoyada: LPH mejora compatibilidad estructural, pero no aporta información predictiva específica.
- H1 y H3 apoyadas, H4 no apoyada: la señal puede existir, pero el recomendador no la aprovecha o la integración MAFPIN no es adecuada.
- H3 no apoyada, pero inicialización comunitaria sí mejora: el beneficio puede proceder de la imputación de ratings y no de las conexiones.
- placebo igual a LPH: no se demuestra valor predictivo de la identidad específica de los vecinos.
- LPH mejora solo con más ratings iniciales: el método depende de señales de perfil y no resuelve el cold start estricto.

Reportar estos resultados con honestidad.

---

# 15. Plan estadístico

## 15.1. Unidad de análisis

La unidad primaria es el usuario de prueba. Las recomendaciones individuales de un mismo usuario no deben tratarse como observaciones independientes.

## 15.2. Comparación emparejada

Todos los métodos deben evaluarse sobre los mismos usuarios, particiones, ítems de prueba y semillas cuando sea posible.

Calcular diferencias por usuario:

\[
d_u=Y_u(\text{LPH})-Y_u(\text{control})
\]

Para cada métrica, reportar:
- media;
- mediana;
- desviación estándar;
- intervalo de confianza;
- diferencia absoluta;
- diferencia relativa, si tiene sentido;
- tamaño de efecto.

## 15.3. Intervalos de confianza

Preferir bootstrap emparejado por usuario para estimar intervalos de confianza de las diferencias.

No hacer bootstrap por cada rating individual ignorando la dependencia entre ratings de un mismo usuario.

## 15.4. Pruebas de hipótesis

Elegir la prueba según distribución y diseño:
- t-test emparejado si los supuestos son razonables;
- Wilcoxon signed-rank como alternativa no paramétrica;
- modelos lineales/mixtos para diseños factoriales con múltiples semillas o datasets;
- pruebas de permutación emparejadas cuando sean apropiadas.

Informar:
- valor p;
- intervalo de confianza;
- tamaño de efecto;
- número de usuarios;
- corrección por comparaciones múltiples cuando corresponda.

No basar conclusiones únicamente en significancia estadística. Evaluar también relevancia práctica.

## 15.5. Diseño factorial

Para el \(2\times2\), ajustar un modelo que incluya:
- efecto principal de método de inserción;
- efecto principal de uso de vecinos;
- interacción entre ambos.

Para el diseño inserción × inicialización, usar un modelo factorial equivalente con inicialización como factor categórico.

Incluir efectos aleatorios o agrupación por usuario/semilla cuando el diseño lo requiera.

---

# 16. Controles contra data leakage

Crear una lista de verificación automatizada.

## 16.1. Fuga de cascadas

- ¿Se excluyeron todas las cascadas donde aparece el usuario de prueba de la inferencia base?
- ¿Se reconstruyó NetInf sin esas cascadas?
- ¿Se excluyeron apariciones del usuario en cascadas usadas para estimar parámetros?
- ¿La detección de comunidades se ejecutó sobre la red base sin el usuario?
- ¿Las estadísticas de LPH se calcularon sin información del usuario de prueba?

## 16.2. Fuga de ratings

- ¿Los ratings de prueba están ocultos durante la inserción?
- ¿Se excluyeron de la selección de vecinos?
- ¿Se excluyeron del cálculo de perfiles comunitarios?
- ¿Se excluyeron de la inicialización?
- ¿Se excluyeron del ajuste de hiperparámetros?
- ¿Se excluyeron de la selección del presupuesto \(B\)?

## 16.3. Fuga por normalización o preprocesamiento

- Ajustar normalizadores, escaladores, vocabularios y estadísticas con datos de entrenamiento únicamente.
- No calcular promedios globales usando ratings de prueba.
- No construir embeddings con información de usuarios de prueba si el protocolo los considera completamente desconocidos.
- Documentar si un modelo inductivo fue entrenado con atributos o datos de usuarios que luego aparecen en test.

## 16.4. Pruebas automatizadas

Crear tests que comprueben que:
- el ID del usuario de test no aparece en la red base;
- ninguna cascada de ese usuario se usó para inferir la red;
- los ratings ocultos no están presentes en los objetos de entrada del algoritmo de inserción;
- la selección de vecinos no puede acceder al ground truth;
- el recomendador recibe solo los datos permitidos por la condición experimental.

---

# 17. Arquitectura de software sugerida

Adaptar al repositorio existente; no imponer una estructura nueva sin inspeccionarlo. Una posible organización:

```text
project/
├── configs/
│   ├── data.yaml
│   ├── netinf.yaml
│   ├── communities.yaml
│   ├── lph.yaml
│   ├── insertion.yaml
│   ├── recommender.yaml
│   └── experiments/
│       ├── structural.yaml
│       ├── predictive.yaml
│       ├── factorial_network.yaml
│       ├── factorial_ratings.yaml
│       └── sensitivity.yaml
├── src/
│   ├── data/
│   │   ├── cascade_loader.py
│   │   ├── ratings_loader.py
│   │   └── splitters.py
│   ├── network/
│   │   ├── netinf_adapter.py
│   │   ├── graph_validation.py
│   │   └── graph_store.py
│   ├── communities/
│   │   ├── detector.py
│   │   └── affiliation.py
│   ├── lph/
│   │   ├── metric.py
│   │   ├── distributions.py
│   │   └── validation.py
│   ├── insertion/
│   │   ├── candidate_generation.py
│   │   ├── random_baseline.py
│   │   ├── community_baseline.py
│   │   ├── lph_insertion.py
│   │   ├── placebo.py
│   │   └── edge_budget.py
│   ├── recommendation/
│   │   ├── mafpin_adapter.py
│   │   ├── rating_initialization.py
│   │   └── evaluation.py
│   ├── experiments/
│   │   ├── structural.py
│   │   ├── predictive.py
│   │   ├── factorial_network.py
│   │   ├── factorial_ratings.py
│   │   └── sensitivity.py
│   └── analysis/
│       ├── statistics.py
│       ├── plots.py
│       └── reports.py
├── tests/
├── results/
├── notebooks/
└── README.md
```

## 17.1. Interfaces recomendadas

Definir interfaces estables para poder intercambiar métodos.

Ejemplo conceptual:

```python
class InsertionMethod:
    def fit(self, base_graph, communities, lph_statistics, train_data):
        ...

    def insert(self, user_context, edge_budget, random_state=None):
        # Return:
        # - inserted_edges
        # - diagnostics
        # - runtime
        ...
```

Cada método debe devolver:
- aristas seleccionadas;
- dirección y peso;
- candidatos evaluados;
- comunidades implicadas;
- puntuaciones por candidato;
- diagnóstico de LPH;
- tiempo de ejecución;
- configuración utilizada.

El adaptador MAFPIN debe tener una interfaz que reciba la red y las matrices permitidas para la condición experimental, y produzca scores de ítems.

No acoplar el recomendador a la implementación interna de LPH.

## 17.2. Reproducibilidad

Cada ejecución debe guardar:
- hash o versión del dataset;
- configuración completa;
- commit del código;
- semilla;
- partición;
- versión de NetInf;
- método de comunidades;
- definición/versión de LPH;
- método de inserción;
- presupuesto de aristas;
- versión/configuración de MAFPIN;
- métricas;
- tiempo;
- advertencias y errores.

---

# 18. Salidas y artefactos esperados

El agente debe producir:

1. **Documento de revisión de código y datos:** qué existía, qué se reutilizó y qué faltaba.
2. **Documento de reproducción de métodos originales:** NetInf, LPH y MAFPIN.
3. **Implementación modular:** baselines, LPH-CS, placebo y adaptadores.
4. **Tests unitarios:** parser, LPH, comunidades, inserción, placebo y ausencia de leakage.
5. **Configuraciones reproducibles:** YAML/JSON o el formato existente.
6. **Resultados por usuario:** CSV/Parquet con métricas y diagnósticos.
7. **Resumen agregado:** tablas con medias, medianas, intervalos y tamaños de efecto.
8. **Gráficos:**
   - métricas estructurales por método;
   - NDCG/Recall/Precision por método;
   - LPH frente a rendimiento predictivo;
   - resultados factoriales e interacción;
   - sensibilidad al presupuesto \(B\);
   - rendimiento frente a cantidad de ratings de semilla;
   - tiempo de inserción frente al tamaño de red.
9. **Informe de interpretación:** qué hipótesis reciben apoyo, cuáles no y qué limitaciones permanecen.
10. **README de ejecución:** comandos exactos para reproducir cada experimento.

No entregar solo notebooks exploratorios. El núcleo experimental debe ser ejecutable desde scripts o CLI.

---

# 19. Secuencia de implementación recomendada

No implementar todo simultáneamente. Avanzar por etapas y validar cada una.

## Etapa 0. Auditoría

- Inspeccionar repositorio y datos.
- Identificar implementaciones reales de NetInf, LPH, comunidades y MAFPIN.
- Leer documentos originales.
- Documentar diferencias entre artículo e implementación.
- No cambiar código todavía.

**Criterio de salida:** mapa del proyecto, formatos de datos, supuestos y plan técnico confirmado.

## Etapa 1. Reproducción de baseline

- Ejecutar NetInf sobre datos de entrenamiento.
- Detectar comunidades.
- Calcular LPH.
- Ejecutar MAFPIN como está implementado.
- Reproducir métricas existentes, si las hay.

**Criterio de salida:** baseline reproducible antes de añadir LPH-CS.

## Etapa 2. Evaluación cold-start sin fuga

- Implementar partición por usuario.
- Reconstruir la red sin usuarios de test.
- Separar ratings conocidos y ocultos.
- Añadir tests de leakage.

**Criterio de salida:** demostrar que el usuario de test no influye en la red base ni en la selección de conexiones.

## Etapa 3. Baselines de inserción

Implementar:
- sin red;
- aleatorio controlado;
- comunidades;
- placebo estructural.

**Criterio de salida:** todos generan conexiones con el mismo presupuesto y reportan diagnósticos comparables.

## Etapa 4. LPH-CS mínimo

- Generación de candidatos.
- Selección guiada por LPH.
- Control de presupuesto.
- Actualización local del grafo.
- Diagnósticos.

Comenzar por una versión sencilla y verificable. No optimizar prematuramente.

**Criterio de salida:** inserción reproducible, tests y comparación estructural inicial.

## Etapa 5. Experimentos estructural y predictivo

- Ejecutar Experimento 1.
- Validar placebo.
- Ejecutar Experimento 2.
- Mantener MAFPIN fijo.

**Criterio de salida:** resultados que separen compatibilidad estructural y utilidad predictiva.

## Etapa 6. Factoriales

- Implementar \(2\times2\) inserción × uso de vecinos.
- Implementar inserción × inicialización de ratings.
- Analizar efectos principales e interacciones.

**Criterio de salida:** estimaciones de efectos con intervalos de confianza.

## Etapa 7. Robustez y eficiencia

- variar presupuesto;
- variar cantidad de ratings de semilla;
- variar particiones;
- medir tiempos y memoria;
- analizar casos donde LPH falla.

**Criterio de salida:** caracterización de límites y escalabilidad.

## Etapa 8. Informe final

- tablas y gráficos;
- interpretación por hipótesis;
- limitaciones;
- recomendaciones para la siguiente iteración;
- instrucciones reproducibles.

---

# 20. Decisiones metodológicas que el agente no debe tomar unilateralmente

El agente debe documentar y, si no puede resolverlo a partir de los artículos o del repositorio, presentar alternativas justificadas antes de fijar:

1. definición exacta de LPH;
2. algoritmo de detección de comunidades;
3. tratamiento de comunidades superpuestas;
4. si NetInf produce un grafo dirigido o no dirigido en esta implementación;
5. dirección de las nuevas aristas;
6. asignación de pesos a nuevas aristas;
7. función de afinidad del usuario a comunidades;
8. función objetivo de selección LPH;
9. distribución objetivo de LPH;
10. método de placebo;
11. presupuesto de aristas;
12. forma exacta de integrar la red con MAFPIN;
13. inicialización del vector de ratings;
14. métricas primarias;
15. tamaño de muestra y número de repeticiones.

Si hay varias decisiones plausibles, crear configuraciones separadas y realizar un análisis de sensibilidad en lugar de ocultar la incertidumbre.

---

# 21. Riesgos científicos y técnicos

## 21.1. LPH puede ser estructuralmente correcta pero predictivamente inútil

Es un resultado posible y científicamente relevante. No optimizar la métrica de recomendación a costa de cambiar la definición de LPH sin declararlo.

## 21.2. La red inferida representa difusión, no necesariamente amistad

No describir las aristas como relaciones sociales observadas. Usar expresiones como “aristas inferidas de difusión” o “relaciones de propagación estimadas por NetInf”.

## 21.3. Comunidades grandes pueden dominar

Una estrategia de selección puede preferir comunidades grandes simplemente porque ofrecen más candidatos. Controlar por tamaño y evaluar diversidad.

## 21.4. Placebo mal diseñado

Si el placebo destruye modularidad, grados o LPH, no permite aislar el valor de la identidad de los vecinos. Validar las propiedades preservadas.

## 21.5. Inicialización y red pueden confundirse

Mantenerlas separadas en el diseño factorial. Registrar qué ratings son observados e imputados.

## 21.6. El cold start estricto puede ser imposible de personalizar

Si el usuario no tiene ratings, atributos, interacciones ni ninguna otra señal, el sistema no dispone de información individual sobre sus gustos. Una recomendación basada en promedios comunitarios es una predicción poblacional, no una inferencia personalizada del gusto de ese individuo.

## 21.7. Sobreajuste de hiperparámetros

No seleccionar pesos de LPH, presupuesto de aristas ni parámetros de recomendación mirando el test. Usar validación separada.

## 21.8. Cambios en la red base

Para comparar inserciones, mantener idéntica la red base de cada usuario y cambiar solo las aristas incidentes del usuario nuevo. Si se recalculan comunidades o toda la red después de cada método, documentar esa variante por separado.

---

# 22. Criterios mínimos para considerar que la investigación ha respondido la pregunta

La investigación no debe concluir que LPH mejora recomendaciones solo porque:
- aumenta la LPH;
- mejora modularidad;
- conecta al usuario a comunidades plausibles;
- mejora frente a una inserción aleatoria ingenua.

Para afirmar que LPH aporta valor predictivo específico, se requiere al menos:

1. protocolo de cold start sin leakage;
2. mismo recomendador y mismos datos disponibles;
3. comparación con inserción basada solo en comunidades;
4. placebo estructural validado;
5. mejora en métricas predictivas predefinidas;
6. análisis estadístico emparejado;
7. separación del efecto de inicialización de ratings;
8. reproducibilidad de resultados.

La afirmación más fuerte sería:

> Bajo un protocolo de cold start sin fuga de información, las conexiones seleccionadas mediante LPH mejoran la calidad de recomendación frente a métodos comunitarios y placebos que preservan propiedades estructurales comparables, cuando el recomendador aprovecha esas conexiones.

Si los resultados no sostienen esa afirmación, redactar una conclusión más limitada y precisa.

---

# 23. Entrega inicial que debe producir el agente antes de programar

Antes de implementar el algoritmo, el agente debe entregar un informe con:

1. estructura del repositorio;
2. archivos relevantes;
3. formato real de cascadas;
4. formato real de ratings;
5. implementación exacta de NetInf;
6. implementación exacta de LPH;
7. método de detección de comunidades;
8. implementación exacta de MAFPIN;
9. artículos/documentación disponibles y discrepancias;
10. información que realmente puede conocer el sistema cuando llega el usuario;
11. riesgos de leakage detectados;
12. propuesta concreta de interfaces y experimentos;
13. decisiones que requieren confirmación del investigador.

Después de esa auditoría, puede implementar por etapas, sin esperar una nueva especificación para cada cambio menor. Si encuentra una decisión científica que altere el significado del experimento, debe detenerse, presentar alternativas y explicar sus consecuencias.

---

# 24. Resumen ejecutivo

La investigación no busca simplemente añadir un nodo a un grafo. Busca determinar si una medida de homofilia comunitaria local puede ayudar a ubicar un usuario completamente nuevo en una red de difusión inferida y si esa posición aporta información útil para recomendarle ítems.

La secuencia conceptual es:

1. inferir la red histórica con NetInf;
2. detectar comunidades y calcular LPH;
3. retirar completamente un usuario histórico para simular cold start;
4. insertar ese usuario mediante métodos de control, comunidades, LPH y placebo;
5. comparar la compatibilidad estructural;
6. ejecutar el mismo MAFPIN sobre cada red;
7. evaluar recomendaciones contra ratings ocultos;
8. utilizar un diseño factorial para aislar el efecto de la inserción y el uso de vecinos;
9. utilizar un segundo diseño factorial para separar inserción e inicialización de ratings;
10. medir robustez, eficiencia y límites.

**La pregunta decisiva no es si LPH puede producir una inserción que se parezca a la estructura existente. La pregunta decisiva es si las conexiones específicas que selecciona LPH contienen información sobre las preferencias del usuario que mejore las recomendaciones, más allá de lo que ya explican las comunidades y las propiedades estructurales generales.**

Ese es el criterio que debe guiar la implementación, los experimentos y las conclusiones científicas.
