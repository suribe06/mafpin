# Decisiones fijadas para la implementación LPH-CS

**Fecha:** 2026-12-15  
**Especificación:** [especificacion.md](especificacion.md)  
**Alcance entregable:** Experimentos 1 y 2 (+ ablación 0 ratings). Exp 3–5 cableados en el `.sh`, no implementados.

| # | Decisión | Valor |
| --- | --- | --- |
| 1 | Dataset | MovieLens pequeño |
| 2 | NetInf | Power law, índice 68 (α = linspace(1.1, 5.0, 100)[68]) |
| 3 | Leave-user-out | Re-inferir NetInf sin cascadas del usuario; guardar en `data/<ds>/lph_insertion/leave_out/` (**no** toca `inferred_networks/` ni `communities/`) |
| 4 | Comunidades / LPH | DEMON ε=0.25, min=3, seed=42; `lph_hv` = Eq. 2 \(h_v\) on \(m_v\) (no pisa `lph_score`/\(\tilde h\)) |
| 5 | Ratings de semilla | 5 más antiguas de train; ablación con 0 |
| 6 | Ratings ocultos | Resto de train del usuario + todo su test |
| 7 | Presupuesto B | Grado medio no dirigido de la red leave-out (mín. 1) |
| 8 | Dirección | Bidireccional (u→v y v→u), peso 1 |
| 9 | LPH-CS | Objetivo mixto: afinidad comunitaria + cercanía de \(h_u\) (`lph_hv`) a la mediana de la red |
| 10 | Placebo | Misma afinidad; permutar identidades entre candidatos |
| 11 | MAFPIN | Congelado: sin refit por inserción; predicción por media de ítem / media de vecinos (residuos sobre baseline μ+b_u+b_i) |
| 12 | Semilla | 42 |

Integración MAFPIN: se eligió el modo congelado porque el Experimento 2 pide el mismo recomendador y los mismos hiperparámetros, y porque reentrenar el social-CMF por usuario × método con leave-user-out NetInf es prohibitivo. El aporte de las aristas se mide por el perfil de vecinos, no por un refit.

**Glosario LPH en CSV:** `local_pluralistic_hom` = Jaccard; `lph_score` = \(\tilde h_v\) (fronteras); `lph_hv` = \(h_v\) Eq. 2 (membresías).
