# Geometría a partir de una sola foto

Responde a la indicación del profesor: centrarse en la parte de visión, con cámara métrica, ArUco como referencia en interiores y profundidad monocular para detectar suelo y paredes.

## Cómo funciona

1. **Cámara.** `K` sale de la focal equivalente del EXIF o de una calibración con ajedrez (`decorador_ar calibrate`, que además corrige la distorsión). Si falta el EXIF, `focal.py` la estima con los puntos de fuga.
2. **Profundidad.** Depth Anything V2 Metric Indoor. La escala métrica de una red depende de la focal con la que se entrenó (Hypersim), así que se multiplica por `(f / lado corto) / (886,81 / 768)`.
3. **Vertical.** Punto de fuga de las líneas verticales (LSD + mínimos cuadrados reponderados). No depende de cuánto suelo se vea.
4. **Planos.** SegFormer da las máscaras. RANSAC ajusta la altura del suelo y después paredes verticales como rectas en la vista de planta. Las láminas paralelas casi coincidentes se fusionan.
5. **Editor.** Cada plano se convierte en una homografía, igual que con las anotaciones de ZInD, así que cuadros, alfombras y muebles no cambian.
6. **ArUco (opcional).** La pose de un marcador de lado conocido corrige la escala de la profundidad.

Código: `src/decorador_ar/planes.py` y `photo_room.py`.

```powershell
$env:PYTHONPATH = 'src'
python scripts/evaluar_planos.py zind
python scripts/evaluar_planos.py nyu --count 60
python scripts/evaluar_planos.py own
python scripts/prova_editor.py --lado-marcador 0.20   # las opciones son opcionales
```

## Resultados (medianas)

`base` usa la profundidad tal cual y la normal del suelo; `focal` y `fuga` añaden cada corrección.

**ZInD**

| Métrica | base | focal | fuga | focal+fuga |
| --- | --- | --- | --- | --- |
| Profundidad, AbsRel | 0,642 | 0,113 | 0,642 | 0,113 |
| Altura de cámara, error % | 82,4 | 21,2 | 62,9 | 8,1 |
| Suelo, ángulo (°) | 6,3 | 6,4 | 0,4 | 0,4 |
| Pared, ángulo (°) | 8,3 | 8,3 | 4,7 | 3,7 |
| Pared, distancia % | 15,0 | 14,5 | 7,4 | 7,9 |

**NYU Depth V2**

| Métrica | base | focal | fuga | focal+fuga |
| --- | --- | --- | --- | --- |
| Profundidad, AbsRel | 0,179 | 0,127 | 0,179 | 0,127 |
| Altura de cámara, error % | 15,6 | 9,6 | 12,9 | 7,9 |
| Suelo, ángulo (°) | 3,4 | 3,4 | 1,9 | 1,9 |
| Pared, ángulo (°) | 9,4 | 9,3 | 7,1 | 7,4 |
| Pared, distancia % | 13,3 | 13,1 | 16,7 | 16,7 |

La focal arregla la escala y el punto de fuga la orientación. En NYU el punto de fuga empeora la distancia a las paredes.

- En NYU se recortan 16 px de marco blanco antes de buscar líneas: sin recorte, sus bordes sesgaban el punto de fuga.
- **ZInD** (20 vistas de una vivienda): la referencia es el contorno anotado. El umbral de fusión de paredes (0,03) se eligió aquí, así que es un conjunto de desarrollo.
- **NYU Depth V2** (55 de 60 imágenes; en 5 no hay referencia por falta de suelo o pared): la referencia es el mismo ajuste sobre la profundidad de Kinect con las mismas máscaras. No mide los errores de segmentación.
- Las distancias a las paredes se expresan en alturas de cámara, para separarlas del error de escala.

## Dos puntos de vista

`scripts/experimento_traslacion.py` compara cómo llevar un cuadro a otra foto. Error medio de esquina en los pares con solución:

| Método | Pares con estimación de 8 evaluables (9 propuestos) | Errores (px) |
| --- | --- | --- |
| Matriz esencial + escala anotada | 1 | 4 |
| Profundidad estimada + PnP (nuevo) | 4 | 5,49, 63,85, 32,80 y 221,96 |

El método nuevo no usa anotaciones y resuelve más pares, pero solo el de la cocina es utilizable. El límite son las coincidencias SIFT en paredes lisas; un marcador visible en ambas fotos las evitaría.

## Límites

- Se proyectó un ArUco de 17 cm en 19 vistas de ZInD. La validación física de escala sigue pendiente. Ver [experimento](ARUCO_REAL.md).
- Las fotos de `data/own` no tienen referencia métrica; son una prueba cualitativa.
- En las fotos propias casi no se ve suelo y la altura de cámara estimada (unos 2 m o más) es poco creíble.
- El EXIF no informa de la distorsión ni del punto principal.
- Con muebles que tapan el suelo, el editor rechaza alfombras y muebles aunque el plano sea correcto.
- Profundidad en CPU: unos segundos por foto.
