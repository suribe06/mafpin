# Consenso de comunidades y \(\tilde h_v\): próximos experimentos

**Rama:** `feat/lph-guided-cold-start`  
**Estado:** definidos, no ejecutados.  
**Contexto:** `findings/consenso_comunidades.md`, `findings/htilde_gustos.md`.

La intuición tiene dos partes que hay que probar por separado:

1. **Consenso.** Quien comparte comunidades opina sobre un producto más parecido a esas comunidades que a un grupo cualquiera del mismo tamaño.
2. **\(\tilde h\).** Esa cercanía es mayor en quienes \(\tilde h\) marca como alineados que en quienes marca como borde, y la diferencia no se explica por actividad, grado o número de comunidades.

## Reglas comunes

- **Redes distintas, no índices.** Antes de contar redes, quitar las particiones repetidas: mismo `community_ids` para todos los usuarios. En power law quedan unas 87 de 100. En exponencial, 78. Se reporta sobre las únicas.
- **Una red principal por modelo,** fijada antes de mirar: power law, índice 68. Las demás son análisis de sensibilidad, no réplicas independientes.
- **Inferencia por usuario.** Si la unidad es la arista, el bootstrap remuestrea usuarios y se queda con todas sus aristas, o se usa una permutación de \(\tilde h\) entre usuarios. Las aristas que comparten un extremo no son independientes.
- **Covariables fijas** en todo análisis por usuario: número de valoraciones de train, grado no dirigido, número de comunidades y desviación típica de las notas de train.
- **Residuos.** El "consenso" se mide sobre \(r_{ui} - b_{ui}\), con \(b_{ui} = \mu + b_u + b_i\) ajustado solo con train y regularizado. Así no cuenta como acuerdo que todos pongan notas altas a una película popular, ni que un usuario puntúe alto a todo.
- Semilla 42 y 1000 remuestras, como antes.

## E1. Re-análisis de \(\tilde h\) con ganancia, no error absoluto

**Por qué.** En `lph_community_consensus.py`, el contraste de \(\tilde h\) compara el MAE absoluto contra la predicción de comunidades. El grupo alto tiene casi el doble de valoraciones de train (unas 270 frente a 140), más comunidades (3.2 frente a 1.7) y notas menos dispersas. Es más fácil de predecir con cualquier método. Un diagnóstico rápido en power law 10, 40, 68 y 90 dio esto:

| Red | MAE comunidades, alto − bajo | MAE media del ítem, alto − bajo | Ganancia (ítem − comunidades), alto − bajo |
| --- | ---: | ---: | ---: |
| 10 | +0.005 | −0.002 | −0.007 |
| 40 | +0.002 | −0.005 | −0.007 |
| 68 | −0.049 | −0.055 | −0.006 |
| 90 | +0.011 | +0.004 | −0.007 |

La ventaja del grupo alto se repite igual con la media del ítem, que no usa comunidades. Lo que mide la intuición, cuánto ayudan las comunidades, tiene el signo contrario en las cuatro redes.

**Diseño.**

- Para cada usuario: \(g_u = \text{MAE}_{\text{ítem}} - \text{MAE}_{\text{comunidades}}\) en sus mismas valoraciones de test.
- Contraste primario: \(\bar g_{\text{alto}} - \bar g_{\text{bajo}}\) con cuartiles de \(\tilde h\) fijos y bootstrap por usuario.
- Contraste secundario: regresión \(g_u \sim \tilde h_u + \) covariables, ponderada por el número de valoraciones de test del usuario.

**A favor:** el IC del contraste primario queda entero por encima de 0 en la red principal, y el coeficiente de \(\tilde h\) se mantiene positivo con covariables.  
**En contra:** el IC queda por debajo de 0, o el coeficiente desaparece al poner covariables.

## E2. Comunidad contra grupo al azar del mismo tamaño

**Por qué.** La comparación actual es "media de comunidades" contra "media de todos". La media de comunidades usa unas 22 notas y la del ítem, muchas más. Aunque las comunidades sí concentraran opiniones parecidas, su media podría perder por ruido de muestreo. El +0.009 de RMSE no distingue entre "las comunidades no saben nada" y "las comunidades son pequeñas".

**Diseño.**

- Para cada valoración de test \((u,i)\) y cada comunidad \(c\) de \(u\): residuo medio de \(i\) en \(c \setminus \{u\}\).
- Nulo A: el mismo cálculo en un grupo al azar con el mismo número de personas que puntuaron \(i\), tomado entre usuarios de train que puntuaron \(i\). Se hacen 200 sorteos por valoración.
- Nulo B: comunidades DEMON sobre una red recableada que conserva los grados, con el mismo \(\varepsilon\) y el mismo tamaño mínimo. Separa "la red de NetInf tiene estructura de gusto" de "cualquier partición del mismo tamaño".
- Estadístico: \(|\bar e_c - e_{ui}|\) contra \(|\bar e_{\text{nulo}} - e_{ui}|\), donde \(e\) es el residuo sobre \(b_{ui}\). Diferencia media por usuario y bootstrap por usuario.

**A favor de la parte 1 de la intuición:** la comunidad queda más cerca que los dos nulos y el IC no cruza 0.  
**En contra:** no supera al nulo A. Si no lo supera, la parte 2 (\(\tilde h\)) no tiene sobre qué apoyarse.

## E3. Consenso como corrección encogida sobre un baseline

**Por qué.** Preguntar si la media de una comunidad gana a la media del ítem es una prueba muy exigente para la señal y no se parece a cómo se usaría. La pregunta útil es si el consenso agrega algo a un baseline razonable.

**Diseño.**

- \(\hat r_{ui} = b_{ui} + \frac{1}{|C_u|}\sum_{c} \frac{n_{ci}}{n_{ci}+k}\,\bar e_{ci}\), con el mismo peso por comunidad.
- \(k\) se elige en una validación dentro del train: el último 10 % de train de cada usuario. Después se fija y se evalúa en test.
- Comparaciones: contra \(b_{ui}\) solo; contra la misma fórmula con grupos al azar (nulo A de E2); contra la misma fórmula ponderando cada comunidad por su tamaño.

**A favor:** RMSE por debajo de \(b_{ui}\) con IC por debajo de 0, y por debajo del nulo A.

Este experimento también corrige `lph_profile_prediction.py`. Esa predicción promedia entre 1 y 30 vecinos sin encoger, así que pierde con la media del ítem por varianza, no necesariamente por \(\tilde h\). Además elige vecinos con coseno crudo sobre 5 ítems. Con notas de 1 a 5, ese coseno vale casi 1 para todos, y los empates se rompen por el `UserId` más alto (`sort(reverse=True)` sobre tuplas). Antes de cerrar esa línea, conviene repetirla con coseno centrado, desempate al azar con semilla y la versión encogida.

## E4. ¿Mide \(\tilde h\) alineación con las comunidades?

**Por qué.** \(\tilde h_v = \lambda - \delta_v\), y \(\lambda\) es igual para todos los nodos de una red. Dentro de una red, \(\tilde h\) ordena igual que \(-\delta_v\), la diferencia media entre el **número** de comunidades alineadas de \(v\) y el de sus vecinos. Un usuario con \(s=1\) entre vecinos con \(s=1\) queda tan "alineado" como uno con \(s=5\) entre vecinos con \(s=5\). Un usuario sin comunidades rodeado de usuarios sin comunidades tiene \(\delta=0\) y el \(\tilde h\) más alto posible: el usuario 1 en power law 68 tiene 0 comunidades y \(\tilde h = 1.56\). La métrica señala borde de tamaño de perfil, no necesariamente cercanía al consenso.

**Diseño.** Con la ganancia \(g_u\) de E1 como respuesta, comparar quién ordena mejor a los usuarios:

- \(\tilde h_v\)
- \(s(v)/|C(v)|\): fracción de comunidades propias presentes entre los vecinos.
- LPH Jaccard: media de Jaccard con los vecinos, ya calculada en `compute_local_pluralistic_homophily`.
- Grado, número de comunidades y número de valoraciones de train.
- Un orden al azar.

Estadístico: Spearman de cada medida con \(g_u\), y el aumento de \(R^2\) al añadir cada medida a un modelo que ya tiene las covariables. Bootstrap por usuario.

**A favor de \(\tilde h\):** supera al orden al azar y aporta \(R^2\) por encima de grado y actividad. Si LPH Jaccard o \(s(v)/|C(v)|\) le ganan con claridad, la conclusión es que la intuición pide otra métrica.

## E5. Prueba entre aristas con inferencia por usuario y control de actividad

**Por qué.** En `findings/htilde_gustos.md` hay tres problemas:

- El bootstrap remuestrea aristas, así que los IC salen demasiado estrechos.
- Contar "71 de 100 redes" no es contar 71 réplicas: son 65 particiones distintas sobre los mismos datos.
- Las aristas con \(\tilde h\) parecida comparten muchos más ítems (mediana de 80 frente a 27 en power law 68). La semejanza también sube con los ítems compartidos (Spearman 0.10). Al controlar esa variable, la correlación pasa de −0.096 a −0.072: se reduce, pero no desaparece.

**Diseño.**

- Nulo por permutación: se barajan los valores de \(\tilde h\) entre usuarios y se dejan fijos la red y los gustos. Con 1000 permutaciones se obtiene el p de Spearman(distancia, gusto).
- Spearman parcial controlando ítems compartidos y la suma de valoraciones de train de los dos extremos.
- Bootstrap por usuario para la diferencia de cuartiles.
- Se reporta en la red principal y la proporción de particiones únicas que cumplen, con corrección de Holm si se presentan por separado.

**A favor:** p de permutación < 0.05 en la red principal y Spearman parcial negativo con IC por debajo de 0.

## E6. Leave-user-out en la red

**Por qué.** Los documentos ya lo marcan como limitación. La red y las comunidades de \(u\) se infieren con sus propias valoraciones de train, y la cercanía al consenso puede venir en parte de ahí: NetInf une a \(u\) con quienes puntuaron lo mismo poco después.

**Diseño.** Tomar una muestra de 50 usuarios al azar, con semilla 42, entre los que tienen comunidad en power law 68. Para cada uno, volver a inferir la red sin sus cascadas, usar las mismas comunidades del resto y ubicar a \(u\) solo por sus vecinos en train. Repetir E2 y E1 en esa muestra.

**Decide:** si la ventaja que aparezca en E2 o E1 sobrevive sin que el usuario haya ayudado a formar su propia comunidad. Es el paso previo a cualquier inserción en cold start.

## Orden sugerido

E1 y E4 usan artefactos que ya existen y cuestan minutos. E2 decide si vale la pena seguir. Si E2 sale en contra, E3, E5 y E6 no hacen falta para esta hipótesis.
