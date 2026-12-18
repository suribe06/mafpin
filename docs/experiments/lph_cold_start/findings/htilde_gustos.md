# Homofilia \(\tilde h_v\) y semejanza de gustos

**Rama:** `feat/lph-guided-cold-start`  
**Datos:** MovieLens pequeño, 671 usuarios y 100004 valoraciones. El split deja para test el último 20 % de cada usuario. Las redes, las comunidades y la semejanza de gustos usan solo el train.  
**Qué se midió:** entre usuarios que ya están en la red, si una \(\tilde h\) parecida coincide con valoraciones parecidas. No es una inserción de un usuario nuevo.

## Prueba

NetInf produce 100 redes por modelo de transmisión. En cada arista se calcula la distancia \(|\tilde h_u - \tilde h_v|\). La semejanza de gustos es el coseno de las valoraciones en los ítems que ambos puntuaron, después de restar la media de cada usuario. Hacen falta al menos 5 valoraciones de train por extremo y al menos 2 ítems en común.

El grupo de homofilia parecida es el 25 % de aristas con menor distancia. El de homofilia distinta es el 25 % con mayor distancia. La diferencia es la semejanza media del primer grupo menos la del segundo. El intervalo de 95 % sale de 1000 remuestras de aristas, con la semilla 42 y con los dos cortes fijos. Una red cuenta a favor si ese intervalo queda entero por encima de 0.

## Las 100 redes de cada modelo

| Modelo | Redes con IC por encima de 0 | Diferencia media | Spearman medio |
| --- | ---: | ---: | ---: |
| Exponencial | 45 de 100 | 0.022 | −0.035 |
| Power law | 71 de 100 | 0.039 | −0.067 |
| Rayleigh | 27 de 100 | 0.014 | −0.019 |

Power law es donde la asociación aparece con más frecuencia y con la diferencia media más grande. En exponencial y Rayleigh se concentra en los α pequeños. No es exclusiva de power law.

Power law, en este experimento, es el modelo del tiempo de espera entre valoraciones. No es la distribución de grados de una red natural.

## Power law contra α

Cada punto es una de las 100 redes. La franja es el intervalo de 95 %. Los puntos rojos son las redes cuyo intervalo no queda por encima de cero.

![Diferencia de gustos contra α en power law](figures/lph_powerlaw_ci_vs_alpha.png)

La correlación de Spearman entre α y la diferencia es 0.29 (p = 0.003). A α más alto, la diferencia tiende a ser un poco mayor. No es una recta: la diferencia se mueve entre 0.02 y 0.06, y la franja del intervalo a menudo cruza cero. Los puntos que no cumplen el criterio se concentran sobre todo entre α ≈ 1.6 y 2.4. Desde α ≈ 2.5 la mayoría de las redes sí lo cumple.

## Predicción con unas pocas valoraciones

Power law es el modelo principal. Exponencial y Rayleigh entran solo en las redes donde la asociación de la sección anterior ya había quedado por encima de cero: 45 y 27 redes.

A cada usuario con al menos 5 valoraciones de train se le toman las 5 más antiguas. Con esas se eligen los 30 usuarios más parecidos, por el coseno en los ítems que ambos puntuaron. Hacen falta al menos 2 ítems en común. El perfil de comunidad es la media, sin ponderar, de las valoraciones de train de esos vecinos que comparten al menos una comunidad con el usuario y que puntuaron el ítem. El perfil con \(\tilde h\) usa a los mismos vecinos y les da peso \(\exp(-|\tilde h_u-\tilde h_v|)\). Los dos predicen las valoraciones de test. La media del ítem, calculada con todo el train, se evalúa en los mismos ítems. Entran unas 11000 valoraciones de test por red, de las 20256.

| Modelo | Redes | RMSE media del ítem | RMSE comunidad | RMSE con \(\tilde h\) | Redes en que \(\tilde h\) gana a las dos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Power law | 100 | 0.971 | 1.098 | 1.106 | 0 |
| Exponencial | 45 | 0.970 | 1.097 | 1.104 | 0 |
| Rayleigh | 27 | 0.971 | 1.100 | 1.106 | 0 |

El perfil con \(\tilde h\) predice peor que los otros dos. En power law el RMSE es 0.971 para la media del ítem, 1.098 para la media sin ponderar de los vecinos de la misma comunidad, y 1.106 cuando esos mismos vecinos se ponderan por lo cerca que está su \(\tilde h\). Dar más peso a quien tiene un \(\tilde h\) parecido empeora esa media. Pasa en las 100 redes power law, y también en las 45 exponenciales y las 27 Rayleigh en las que, entre usuarios ya conocidos, un \(\tilde h\) parecido iba unido a gustos un poco más parecidos. Esa semejanza no alcanza para predecir las valoraciones que faltan. Aquí se cierra esta línea.

Las valoraciones de test no se usaron ni para armar la red ni para armar el perfil. Las demás valoraciones de train del propio usuario sí entraron en la red: no se volvió a inferir dejándolas fuera.
