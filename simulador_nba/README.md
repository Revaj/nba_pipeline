# Simulador NBA por generaciones (Godot 4)

Tres monitos, uno por generación (2005-07, 2015-17, 2022-24), tiran al mismo tiempo los mismos tiros reales de 2024-25. Cada uno usa la probabilidad que predijo el modelo de su generación (`PROB_ACIERTO`).

## Abrir y correr

1. Abre Godot 4 → **Import** → elige `project.godot` de esta carpeta.
2. **F5** (o el botón ▶). Aparece la cancha con los monitos y el botón **START**.

Probado con Godot 4.7.2; funciona en cualquier Godot 4.3 o más reciente.

## Controles

- **START**: empieza el reloj de 8:00 y los tiros.
- **F**: velocidad x1 / x8 (para no esperar 8 minutos en la demo).
- **H**: muestra u oculta el heatmap (azul = probabilidad baja, rojo = alta).
- **Reiniciar**: al final, para volver a empezar.

## Cómo decide si un tiro entra

Para cada tiro *i* se sortea un número `u_i` entre 0 y 1, **el mismo para los tres monitos**. El tiro entra si `u_i < p`, donde `p` es la probabilidad del modelo de esa generación. Así, la única diferencia entre monitos es su modelo, no la suerte (números aleatorios comunes). Con la misma `semilla` la simulación sale idéntica cada vez, así que es reproducible.

En el marcador:
- **aciertos**: lo que salió en la simulación (tiene azar).
- **esperado**: suma de las probabilidades del modelo, o sea, cuántos aciertos esperaba el modelo. Es la comparación justa entre generaciones.
- **Realidad 2024-25**: cuántos de esos mismos tiros entraron de verdad. Comparar el esperado contra la realidad es una prueba de calibración en vivo.

## Ajustes (en el Inspector, seleccionando el nodo `Main`)

- `minutos_partido` (8), `semilla` (2025), `velocidad_rapida` (8), `mostrar_heatmap` (sí).

## Cambiar los datos

Reemplaza los CSV de `data/` con los que genera el script de Python, con los mismos nombres. Deben tener las columnas `LOC_X, LOC_Y, SHOT_DISTANCE, BASIC_ZONE, ACTION_FAMILY, SHOT_MADE, PROB_ACIERTO` y los tiros en el mismo orden en los tres archivos. Los archivos `.csv.import` evitan que Godot intente importar los CSV como traducciones; no los borres.
