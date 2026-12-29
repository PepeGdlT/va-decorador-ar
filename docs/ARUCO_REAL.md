# Escala de cámara con ArUco

## Experimentos de la memoria

Desde la raíz, con el intérprete de requirements-pycharm.txt, ejecuta:

    python scripts/aruco_opencv.py
    python scripts/aruco_zind.py

El primero usa [tableros de OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data) y una [fotografía distinta con seis marcadores](https://github.com/opencv/opencv/blob/4.x/doc/tutorials/objdetect/aruco_detection/images/singlemarkersoriginal.jpg). Los parámetros de esa calibración se conservan aparte.

El segundo proyecta un marcador virtual de 17 cm sobre una pared de [ZInD](https://github.com/zillow/zind/tree/main/sample_tour/000) usando la geometría de referencia. Se compara la misma imagen con y sin corrección. La estimación recibe la cámara de la vista. Los datos se guardan en results/aruco-opencv y results/aruco-zind. El notebook muestra los informes y ejemplos.

En la ejecución de referencia pasillo_02 no ofreció espacio. Se detectaron 19 de 19 marcadores. Mejoró la altura en 13 casos y la distancia a la pared en 15. La mediana del error de altura bajó de 15,58 a 10,79 cm, aunque en salon_04 subió de 18,28 a 431,58 cm. La media del error absoluto de altura subió de 21,39 a 33,02 cm. La pared participa en la corrección. Falta validar la escala físicamente.

## Extensión opcional con cámara propia

La cinta métrica sirve de referencia independiente. Comparamos dos cálculos sobre los mismos píxeles. La hoja aparece en las dos variantes y solo una usa su tamaño. No se necesita una segunda foto sin hoja.

Crea data/own/calibracion/ antes de empezar.

1. Imprime en A4 al 100 % un ArUco 4x4_50 de ID 0 (170 mm de lado negro) y un tablero de 10 × 7 casillas (24 mm, 9 × 6 esquinas interiores). Comprueba ambos ejes con una regla. Si hay deformación, vuelve a imprimir.
2. Usa la cámara trasera principal a 1×, horizontal, sin modo retrato, zoom, recortes ni cambios de resolución. Guarda JPEG originales. Mantén la misma lente y, si el móvil lo permite, el mismo enfoque.
3. Fija el tablero a una base plana. Haz 15–20 fotos nítidas, variando distancia, posición en el encuadre e inclinación horizontal y vertical. Incluye el borde blanco. Guarda en data/own/calibracion/. El calibrador exige 10 vistas detectadas. Un error RMS bajo no garantiza una calibración válida con poses repetidas.
4. Retira el tablero. Pega el ArUco plano en una pared despejada a unos 120 cm del suelo, lejos de esquinas, con luz uniforme. Deja blanco alrededor. Fotografía pared y suelo, con su unión visible y líneas verticales. Apoya el móvil y mide hasta el centro de la lente activa.
5. Prueba tres distancias (150, 200 y 250 cm) a dos alturas (100 y 140 cm) en ese orden por distancia. Son objetivos aproximados. Anota siempre la medida real en cm. La distancia a la pared es horizontal y perpendicular desde la vertical de la lente, no la diagonal al papel. La altura es la variable principal. La pared del marcador es una comprobación secundaria porque participa en la corrección.
6. Guarda 01.jpg a 06.jpg en data/own/ y crea medidas.csv allí. Usa el formato siguiente, sin inventar valores. Las columnas vacías se omiten en el cálculo de errores.

```csv
foto;altura_real_cm;pared_real_cm
01.jpg;;
02.jpg;;
03.jpg;;
04.jpg;;
05.jpg;;
06.jpg;;
```

Usa el Python del entorno con `python scripts/evaluar_aruco.py --lado-mm 170 --casilla-mm 24`. Si el tamaño impreso cambió uniformemente, usa el lado negro medido y el ancho total del tablero dividido entre diez, ambos en mm.

Cada ejecución guarda en results/aruco-*/ la calibración, imágenes, comparacion.csv y resumen.txt. Rojo indica marcador detectado incluso en la visualización sin corrección. Blanco indica puntos de la pared asociada localmente, verde suelo y amarillo encuentros pared-suelo. Comprueba visualmente la asociación antes de interpretar distancias. Se ajustan los planos dos veces con idénticas máscaras y vertical. El umbral de RANSAC incluye un término fijo de 2 cm, así que los puntos aceptados pueden cambiar al escalar.

Informa del total, fallos y pares completos, incluso si empeora el error. La mediana del error absoluto en centímetros se calcula sobre los mismos casos para ambos métodos. La escala global no corrige paredes mal segmentadas ni una vertical errónea. Las fotos y resultados quedan fuera de Git.

## Control de escala del editor

Si la razón propuesta queda fuera de [0,5, 2], el editor avisa por consola y conserva la profundidad inicial. El resumen de ZInD compara los límites 1,25, 1,5, 2 y 3 en las mismas 19 vistas. El límite 2 se eligió tras examinar estos datos y necesita validación independiente. Con él, el error medio de altura baja a 11,26 cm, pero el de pared sube de 42,14 a 54,20 cm frente a corregir siempre. El CSV conserva ambas estimaciones originales.
