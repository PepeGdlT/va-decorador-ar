# Paredes y oclusiones en interiores amueblados

## Abrir el editor

En Windows, **EDITOR_GALERIA.bat** abre 16 fotos de interiores de Pexels y 32 vistas de NYU si se han preparado ambos conjuntos. EDITOR_NYU.bat abre las vistas preparadas en el navegador usando .venv. En PyCharm, ejecuta la sección 8 del cuaderno principal después de cargar las escenas. En **Ajustes** activa **Oclusión de muebles 3D**. El cálculo se conserva por vista durante la sesión. La primera activación en una imagen sin profundidad guardada puede tardar varios segundos.

Para la prueba de la silla, elige nyu_0900, estantería a escala 0,85 y giro 0. Coloca el centro de apoyo en (384, 428) sobre la imagen de 640 × 480. Alterna la opción para ver el efecto de la silla de la derecha. Es una prueba de solapamiento, no una recomendación de colocación.

## Reproducción

Con el entorno de INSTALL.txt, guarda el [archivo de NYU Depth V2](https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat) en data/raw/nyu_depth_v2_labeled.mat. El archivo tiene 2.972.037.809 bytes. Desde la raíz:

    python scripts/vision_paredes.py zind
    python scripts/vision_paredes.py nyu --count 32
    python scripts/vision_sun.py
    python scripts/vision_oclusiones.py
    python scripts/preparar_galeria.py
    python scripts/validar_espacio.py
    python scripts/prova_editor.py --galeria --abrir

La primera ejecución calcula y almacena predicciones en data/processed/vision. Si cambias los pesos o el preprocesado, aparta esa caché y vuelve a ejecutar los dos primeros comandos. Las carpetas results/vision-* contienen las comparaciones. Para incorporar más vistas cambia --count y vuelve a abrir el editor. Los 32 casos de esta prueba ya se han examinado, por lo que habrá que reservar otros para contrastar futuras modificaciones.

## Ajuste de paredes

Cada segmento largo define un plano de rayos. Proyectamos su normal sobre la horizontal y buscamos consenso módulo 90 grados. Requerimos cinco votos y el 40 % del peso. Solo cambiamos paredes a 15 grados o menos de un eje, manteniendo sus puntos y reajustando distancia y extensión. Esto presupone una habitación aproximadamente ortogonal. El editor usa este ajuste para NYU. En el cuaderno se puede cambiar ALINEAR_PAREDES. Las vistas anotadas de ZInD conservan sus planos originales.

| Conjunto | Error angular mediano | Error mediano de distancia normalizada | Mejoran / igual / empeoran en ángulo |
|---|---|---|---|
| ZInD, 20 vistas de desarrollo | 3,70° → 0,73° | 7,86 % → 5,88 % | 16 / 0 / 4 |
| NYU, 32 escenas | 6,83° → 3,60° | 11,33 % → 10,72 % | 19 / 9 / 4 |

ZInD usa el contorno anotado. En NYU excluimos los identificadores de escena de las 60 tomas anteriores. Con semilla 42 elegimos una vista por escena con al menos un 5 % de suelo y otro 5 % de pared anotados y ajuste de referencia válido. Usamos etiquetas humanas y profundidad completada de Kinect para estimar la referencia con RANSAC. El estimador recibe RGB e intrínsecos. Se comparan paredes con 20 o más puntos compartidos y se toma la mediana por vista. La métrica no cuenta paredes omitidas. Algunas asociaciones son dudosas, especialmente pasillo_02 de ZInD, donde el ángulo pasa de 84,33° a 90°. No se puede interpretar una mediana baja como garantía de colocación.

La muestra [SUN RGB-D de Open3D](https://www.open3d.org/docs/latest/python_api/open3d.data.SampleSUNRGBDImage.html) comprueba la forma del mapa en un pasillo. El error relativo absoluto medio de 0,0725 usa el 81,8 % de píxeles válidos y alinea la escala por mediana con la referencia. No evalúa escala absoluta.

## Espacio libre

Elige **Ventanal → Suelo → Sofá · 3D** y ajusta el giro a −90°. El verde indica dónde poner el centro de la base. Prueba después una silla. Al añadir o retirar muebles se recalcula la zona, que no aparece en la exportación.

En free_space.py proyectamos el suelo visto desde arriba, restamos bases ya colocadas y proyectamos obstáculos visibles a la altura del mueble. Reducimos el suelo disponible por la mitad de la base en cada dirección más dos celdas de margen. Cada celda equivale a 1/64 de la altura de cámara. Ocultamos también los centros tapados por muebles virtuales. Fuera de la guía se puede intentar la colocación manual con los controles habituales de apoyo.

En nyu_1248, prueba una estantería a escala 0,85 y giro 0 en (528, 404). El aviso de choque con la silla o la mesa aparece si al menos ocho puntos observados ocupan cuatro celdas distintas dentro del volumen aproximado del mueble. Puede fallar con patas, huecos, reflejos y objetos ocultos. Tampoco garantiza espacio de paso (ver las pruebas descartadas en [VIVIENDAS.md](VIVIENDAS.md)).

validar_espacio.py prueba hasta diez centros por combinación de foto y mueble, con tres configuraciones y semilla 42. El editor acepta 672 de 690 en las 23 vistas. De los otros 18, 14 están detrás de un objeto que taparía casi todo el mueble y 4 chocarían con un objeto real. Mide coherencia interna. Las fotos de Pexels, como [Ventanal](https://www.pexels.com/photo/spacious-empty-room-with-large-window-39383570/), carecen de medidas de referencia. La focal y la altura del horizonte se estiman en cada foto (`focal.py`) con los puntos de fuga de las paredes y, si las líneas no bastan, con Depth Pro. Antes se suponía 0,62 veces el ancho en todas; muchas son de gran angular (0,40-0,50), y los muebles salían pequeños y torcidos. `evaluar_focal.py` mide el error. Los identificadores están en gallery.py.

## Pegar a la pared

Con **Pegar a la pared** (activado por defecto en sofás, estanterías, aparadores y muebles de TV), wall_snap.py elige la pared más cercana al cursor en planta, coloca el respaldo paralelo a ella y separa la pieza entre 2 y 30 cm hasta que toda la base queda sobre suelo visible. Al desmarcarlo vuelven el giro manual y la guía verde. La línea de cada pared se corrige antes con el borde visible del suelo (`wall_lines`), que coincide con el rodapié. Si un objeto lo tapa se usa la línea estimada con la profundidad, y la pieza heredará su error.

SegFormer marca además ventanas, puertas, pantallas, chimeneas y radiadores. Si la pieza va a tapar uno (más del 6 % de su silueta, `MAX_COVERED` en composition.py), se prueba con las posiciones válidas a menos de 80 cm. Si todas lo tapan, se respeta la elegida y el editor avisa. Las galerías preparadas antes se completan al volver a ejecutar preparar_galeria.py.

Si el punto elegido no sirve, `Composition.prepare_near` busca el sitio válido más cercano en un radio de 80 cm. En validar_espacio.py, 821 de 920 peticiones aleatorias encuentran sitio. De las otras 99, 52 chocarían con un objeto de la foto, 42 no tienen suelo libre suficiente y 5 caen en una pared más estrecha que el mueble.

## Visibilidad

Comparamos la profundidad estimada en la foto y la del mueble en alturas de cámara. En principio, los píxeles que SegFormer llama suelo o pared no tapan nada. SegFormer incluye ahí a menudo patas de silla y huecos de respaldos, así que ahora también cuentan como objeto si su profundidad es menor que el 80 % de la del plano ajustado (`STRUCTURE_MARGIN` en raised_surfaces.py). Los demás píxeles cuentan si están por debajo del 93 % (`FLAT_MARGIN`), lo que descarta alfombras, ventanas y televisores.

### Contornos y suelo oculto

`python scripts/preparar_galeria.py --contornos` guarda la profundidad de Depth Pro de cada foto de la galería. Solo se usa para recortar. Los planos y la escala siguen saliendo de Depth Anything V2 Small, y `match_floor` ajusta el mapa nítido para que el suelo coincida con el plano. Tarda cerca de un minuto por foto y usa unos 9 GB de memoria. Sin ese archivo, el editor usa el mapa pequeño.

Con las oclusiones activas, un mueble puede apoyarse en el suelo que tapa un objeto real (`usable_floor`). Al objeto se le supone un grosor de 35 cm. Se rechaza la posición si la base no se ve entera y el mueble invade ese volumen, o si quedaría tapado en más del 65 %. En las fotos con mapa nítido las oclusiones están activadas al abrir el editor.

Las fotos Palacete, Chimenea y Comedor clásico son las mejores para probarlo.

| Conjunto | Colocaciones | Sin recortes | Etiquetas | Planos | Depth Pro | Precisión | Cobertura |
|---|---:|---:|---:|---:|---:|---:|---:|
| NYU, desarrollo | 72 | 2,10 % | 1,13 % | 0,90 % | **0,79 %** | 96,1 % | 64,8 % |
| NYU, reserva | 75 | 6,77 % | 4,00 % | 3,67 % | **1,71 %** | 97,4 % | 76,8 % |
| ARKitScenes, desarrollo | 295 | 2,78 % | **2,46 %** | 2,47 % | sin calcular | 71,3 % | 19,2 % |
| ARKitScenes, reserva | 176 | 1,12 % | 0,43 % | 0,23 % | **0,22 %** | 96,2 % | 84,2 % |

La precisión y la cobertura son las del mejor criterio de cada fila.

Un píxel de suelo solo tapa si está por delante del plano ajustado y del que dibuja el propio mapa (`_own_plane`). Sin esa condición, un error suave de profundidad recortaba muebles en rincones lejanos. A cambio, el error en la reserva de NYU pasa del 1,68 al 1,71 %.

Depth Pro invierte cerca y lejos en muchas fotos de ARKitScenes. Sin filtrar, su error en la reserva sería del 2,50 %. `sharp_units` descarta el mapa si la correlación de 1/z con el modelo pequeño baja de 0,7 (`MIN_AGREEMENT`, el mínimo en las fotos de desarrollo de NYU es 0,71). Pasan 15 de 33 mapas y las 21 fotos de la galería. El filtro se añadió después de ver esos fallos, así que la última fila no es una prueba independiente para Depth Pro.

El umbral se eligió entre cinco valores con las dos filas de desarrollo. Probamos 40 posiciones por escena con una estantería a escala 0,85, contra rawDepths de Kinect o el láser, sin profundidades inválidas ni empates de ±5 %. La profundidad del sensor se divide por la altura de cámara medida. Versiones anteriores de esta tabla la dividían por la altura estimada y mezclaban el error de escala con el de recorte, por eso sus cifras eran mayores. Los píxeles se repiten entre colocaciones.

Fuentes: [NYU Depth V2, Silberman et al.](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), [ZInD, Cruz et al.](https://github.com/zillow/zind), [SUN RGB-D](https://rgbd.cs.princeton.edu/).
