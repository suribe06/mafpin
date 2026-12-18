# Consenso de comunidades y \(\tilde h_v\)

**Rama:** `feat/lph-guided-cold-start`  
**Datos:** MovieLens pequeño, 671 usuarios y 100004 valoraciones. El split deja para test el último 20 % de cada usuario. Las redes y las comunidades salen de NetInf con el modelo power law, solo con el train. Hay 100 redes, una por cada α.  
**Qué se midió:** si la opinión de las comunidades de un usuario sobre un producto predice su valoración mejor que la media de todos, y si \(\tilde h\) marca quién se pega más a esa opinión.

## Intuición

Quien comparte comunidades con otras personas debería opinar parecido sobre un mismo producto. Si está en varias, cada comunidad aporta su propio consenso y ninguna se come a las demás por ser más grande. \(\tilde h\) no elige la predicción. Mide, después, si esa cercanía es más fuerte en quienes la métrica señala como alineados con sus comunidades que en quienes señala como borde.

## Predicción

Para cada valoración de test \((u, i)\), y para cada comunidad de \(u\), se promedia la nota de train de \(i\) entre los otros miembros de esa comunidad. Esas medias entran con el mismo peso. Si una comunidad no tiene ninguna nota de train de \(i\), no entra. Si ninguna tiene, esa valoración no se puntúa. La referencia es la media de \(i\) entre todos los usuarios de train, en las mismas valoraciones. Si \(u\) ya había puntuado \(i\) en train, esa nota se resta de ambas medias.

Entran unos 266 usuarios, los que tienen al menos una comunidad, y unas 14500 valoraciones de test de las 20256. Cada media de comunidad junta unas 22 notas.

El criterio, fijado antes de mirar el resultado: la predicción por comunidades va mejor si su RMSE queda por debajo del de la media del ítem y el intervalo de 95 % de esa diferencia queda entero por debajo de 0. El intervalo sale de 1000 remuestras de usuarios, semilla 42. Las valoraciones de un mismo usuario se mantienen juntas.

## Dónde entra \(\tilde h\)

No entra en la predicción. Entre los usuarios que sí tuvieron predicción, el corte bajo es el percentil 25 de \(\tilde h\) y el corte alto es el percentil 75. Se calculan una vez por red y el bootstrap no los mueve. El error de un usuario es la media de sus errores absolutos. La diferencia es el error medio del grupo alto menos el del grupo bajo. A favor de la métrica si esa diferencia queda con el intervalo entero por debajo de 0: el grupo alto está más cerca del consenso de sus comunidades.

Los empates en el corte agrandan los grupos. El bajo queda en torno al 37 % de los usuarios puntuados y el alto en torno al 31 %.

## Resultados

| Pregunta | Resultado en las 100 redes |
| --- | --- |
| RMSE media del ítem | 1.010 |
| RMSE comunidades | 1.019 |
| Diferencia (comunidades − ítem) | +0.009, entre +0.006 y +0.012 |
| Redes en que las comunidades ganan con el IC entero bajo 0 | 0 |
| Redes en que las comunidades quedan peor, IC entero sobre 0 | 98 |
| Error absoluto, \(\tilde h\) alto | 0.787 |
| Error absoluto, \(\tilde h\) bajo | 0.811 |
| Diferencia (alto − bajo) | −0.023 |
| Redes en que el grupo alto queda más cerca, en el estimador | 79 |
| Redes en que esa ventaja tiene el IC entero bajo 0 | 1 |

## Lectura

La opinión de las comunidades no mejora la media del producto. En las 100 redes el RMSE de comunidades es más alto, y en 98 el intervalo queda entero por encima de 0. La brecha es chica, de unas nueve milésimas, y tiene el signo contrario al de la intuición.

El signo de \(\tilde h\) sí coincide con la intuición en el promedio: el grupo alto se equivoca 0.023 menos que el bajo, y eso pasa en 79 redes. El intervalo de cada red es ancho y cruza 0. Solo en una red queda entero por debajo. Con este criterio, \(\tilde h\) no separa de forma fiable a quien representa el consenso de sus comunidades.

Unas pocas α repiten la misma partición, así que las 100 redes no son 100 particiones distintas. Las valoraciones de test no entraron en la red ni en las medias. Las demás valoraciones de train del propio usuario sí formaron la red, porque no se volvió a inferir dejándolas fuera.
