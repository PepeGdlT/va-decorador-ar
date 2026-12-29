# Comparación de modelos de profundidad

Cuatro modelos métricos reciben las mismas 52 fotos (20 de ZInD y 32 de NYU Depth V2), las mismas máscaras de SegFormer y la misma cámara. Solo cambia el mapa de profundidad.

    python scripts/vision_paredes.py zind
    python scripts/vision_paredes.py nyu --count 32
    python scripts/comparar_profundidad.py predecir small   # y base, zoe, pro
    python scripts/comparar_profundidad.py evaluar
    python scripts/comparar_profundidad.py oclusiones small # y base, zoe, pro
    python scripts/comparar_profundidad.py figura

Si se interrumpe una predicción, `--continuar` salta las fotos ya calculadas. Los resultados quedan en `results/profundidad`.

## Resultados (medianas)

| | Small | Base | ZoeDepth | Depth Pro |
|---|---:|---:|---:|---:|
| **NYU, 32 fotos** | | | | |
| AbsRel | 0,112 | 0,108 | 0,118 | **0,077** |
| AbsRel de forma (escala alineada) | 0,061 | 0,052 | 0,036 | **0,034** |
| Error de tamaño del mueble (%) | **5,7** | 6,5 | 10,9 | 8,4 |
| Ángulo de pared (°) | 3,60 | 3,22 | 3,74 | **3,04** |
| Distancia a la pared (%) | 10,7 | 9,4 | 8,7 | **6,9** |
| Error de recorte (%, sin oclusión 4,36) | 2,27 | 1,78 | **1,33** | 1,35 |
| **ZInD, 20 vistas** | | | | |
| AbsRel | 0,113 | 0,141 | **0,102** | 0,106 |
| AbsRel de forma | 0,046 | 0,040 | 0,049 | **0,022** |
| Error de tamaño del mueble (%) | 7,7 | 8,0 | **5,3** | 8,1 |
| Distancia a la pared (%) | 5,9 | 5,4 | 7,5 | **3,0** |
| **Coste en CPU** | | | | |
| Parámetros (millones) | 25 | 98 | 344 | 952 |
| Segundos por foto, aproximados | 1 | 3 | 5 | 60 |
| Memoria máxima (GB) | 0,9 | 1,3 | 2,7 | 8,7 |

**El editor sigue usando Small.** Es el más rápido y ningún otro reduce el error de tamaño en los dos conjuntos. Para recortes finos sin conexión convienen Base o Depth Pro.

## Cautelas

- ZoeDepth se ajustó con NYU: 14 de las 32 fotos están en su entrenamiento. En las 18 de prueba su error de recorte es del 1,73 %, frente al 1,79 % de Depth Pro, el 2,25 % de Base y el 3,19 % de Small.
- Todos se corrigen con la focal conocida. Depth Pro también estima la focal: su error mediano es del 0,2 % en NYU y del 33 % en ZInD, cuyas vistas proceden de un panorama.
- Kinect apenas mide patas y barrotes. ZoeDepth los difumina y la tabla no lo penaliza.
- Los tiempos se tomaron con otras tareas abiertas. Sirven para comparar órdenes de magnitud.
- Licencias: Depth Anything V2 Small, Apache 2.0. Base, CC BY-NC 4.0. ZoeDepth, MIT. Depth Pro, licencia de investigación de Apple.
