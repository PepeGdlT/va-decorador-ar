# Evaluación en otras viviendas

Las 20 vistas de ZInD son de una sola casa. Para comprobar si el método generaliza usamos [ARKitScenes](https://github.com/apple/ARKitScenes) (Baruch et al., 2021), grabado con iPad en viviendas y medido con un escáner láser.

    python scripts/preparar_arkit.py
    python scripts/evaluar_viviendas.py

El primer comando recorre los 107 espacios de validación del subconjunto con láser y guarda una foto de cada uno en `data/raw/arkitscenes`. Lee solo los fotogramas necesarios, sin bajar los vídeos completos. De 107 espacios, 66 tienen una foto con suelo y pared suficientes. El dataset identifica espacios y no casas, así que no sabemos cuántas viviendas distintas hay. Los datos tienen licencia de Apple para uso no comercial y no se redistribuyen en este repositorio.

La referencia usa la profundidad del láser y la vertical del dispositivo. El estimador recibe la foto y su focal.

| 66 espacios | Mediana | Percentil 90 |
|---|---:|---:|
| Profundidad, AbsRel | 0,133 | 0,294 |
| Inclinación del suelo (°) | 1,33 | 6,24 |
| Tamaño del mueble (%) | 13,9 | 25,3 |
| Ángulo de pared, RANSAC (°) | 8,70 | 28,99 |
| Ángulo de pared con ejes perpendiculares (°) | 4,41 | 27,43 |
| Distancia a la pared con ejes (%) | 10,6 | 33,8 |

El ajuste perpendicular mejora 44 fotos, deja igual 13 y empeora 9. Los muebles tienden a salir un 12 % pequeños. Un factor fijo que lo corrigiera empeoraría NYU, donde el sesgo es del −1,9 %, así que no se aplica.

La pared de referencia puede incluir frentes de armarios, porque se detecta por su geometría.

## Pruebas descartadas

- **Dirección de la luz.** Se estimó a partir de ventanas y lámparas. Solo 27 de las 66 fotos tienen una zona brillante suficiente. En ellas, la correlación entre el sombreado previsto y la luminancia fue de −0,03 de media, como con una luz fija. No se incorporó.
- **Ancho de paso de 60 cm.** Se probó un aviso cuando un mueble parte en dos el suelo visible. En 466 colocaciones dio 93 avisos y solo uno coincidía con el láser. Depende demasiado de huecos en la máscara de suelo y de la escala. No se incorporó.
- **Más resolución de entrada.** Pasar de 518 a 770 o 1036 píxeles no mejoró los recortes en las escenas de desarrollo.
