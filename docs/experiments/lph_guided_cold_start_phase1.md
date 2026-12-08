# Cold start guiado por la distribución de LPH

## Qué se quiere hacer

Hay una red de usuarios ya inferida, con comunidades superpuestas y un valor de homofilia pluralista local para cada usuario que ya está en ella. Llega un usuario nuevo sin valoraciones, sin historial y sin relaciones. No aparece en las cascadas, así que no se puede volver a correr NetInf para descubrir a quién debería conectarse, y no se quiere reconstruir la red entera.

La propuesta es usar la distribución de esa homofilia en la red existente como guía para inventar unas pocas conexiones del usuario nuevo: elegir un vecindario candidato cuya homofilia resultante se parezca a la que ya se observa en la red. Con esas conexiones se le asigna una posición en las comunidades y, a partir de las valoraciones de esos vecinos, se le arma un perfil inicial. Ese perfil entra al recomendador y produce recomendaciones aunque el usuario no haya valorado nada.

La hipótesis es que insertarlo así mejora las recomendaciones frente a insertarlo solo con la estructura de comunidades, o al azar, y que esto puede hacerse sin recomputar la red por cada usuario nuevo.

## Objeción

El usuario nuevo no aporta ningún dato propio. La decisión de a quién conectarlo sale únicamente de la red que ya existe, así que es la misma para todos los usuarios nuevos. Sin información de la persona, la mejor predicción de una valoración es la media de ese ítem.

Conectarlo para que su homofilia encaje en la distribución de la red no recupera sus gustos: solo le asigna un perfil de alguna comunidad, elegido a ciegas. En promedio, ese perfil predice peor que la media del ítem. Comparar esta inserción con una inserción por comunidades o con una inserción aleatoria es comparar priors ciegos entre sí. Ninguno puede superar a la media del ítem.

La homofilia del usuario nuevo tampoco existe todavía. Hay que inventarle vecinos y comunidades para poder calcularla. Ajustar esos vecinos hasta que el número se parezca al de la red no añade información sobre lo que quiere ver.

Mientras el usuario no traiga ninguna señal propia, la hipótesis no tiene por dónde cumplirse. La versión en la que la inserción sí dependería de la persona exige usar algunas valoraciones suyas para elegir vecinos, y eso es otro problema, no el que está planteado aquí.

La intuición de fondo sí se puede probar aparte: si compartir comunidades de verdad acerca los gustos, eso tiene que verse entre los usuarios que ya están en la red. Esa prueba está en [lph_guided_cold_start_protocol.md](lph_guided_cold_start_protocol.md). Si sale en contra, no hay base para insertar a nadie con esta señal.
