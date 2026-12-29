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
| ZInD, 20 vistas de desarrollo | 4,56° → 0,73° | 8,18 % → 6,11 % | 15 / 0 / 5 |
| NYU, 32 escenas | 6,83° → 3,60° | 11,33 % → 10,72 % | 19 / 9 / 4 |

ZInD usa el contorno anotado. En NYU excluimos los identificadores de escena de las 60 tomas anteriores. Con semilla 42 elegimos una vista por escena con al menos un 5 % de suelo y otro 5 % de pared anotados y ajuste de referencia válido. Usamos etiquetas humanas y profundidad completada de Kinect para estimar la referencia con RANSAC. El estimador recibe RGB e intrínsecos. Se comparan paredes con 20 o más puntos compartidos y se toma la mediana por vista. La métrica no cuenta paredes omitidas. Algunas asociaciones son dudosas, especialmente pasillo_02 de ZInD, donde el ángulo pasa de 84,33° a 90°. No se puede interpretar una mediana baja como garantía de colocación.

La muestra [SUN RGB-D de Open3D](https://www.open3d.org/docs/latest/python_api/open3d.data.SampleSUNRGBDImage.html) comprueba la forma del mapa en un pasillo. El error relativo absoluto medio de 0,0725 usa el 81,8 % de píxeles válidos y alinea la escala por mediana con la referencia. No evalúa escala absoluta.

## Espacio libre

Elige **Ventanal → Suelo → Sofá · 3D** y ajusta el giro a −90°. El verde indica dónde poner el centro de la base. Prueba después una silla. Al añadir o retirar muebles se recalcula la zona, que no aparece en la exportación.

En free_space.py proyectamos el suelo visto desde arriba, restamos bases ya colocadas y proyectamos obstáculos visibles a la altura del mueble. Reducimos el suelo disponible por la mitad de la base en cada dirección más dos celdas de margen. Cada celda equivale a 1/64 de la altura de cámara. Ocultamos también los centros tapados por muebles virtuales. Fuera de la guía se puede intentar la colocación manual con los controles habituales de apoyo.

En nyu_1248, prueba una estantería a escala 0,85 y giro 0 en (528, 404). El aviso de choque con la silla o la mesa aparece si al menos ocho puntos observados ocupan cuatro celdas distintas dentro del volumen aproximado del mueble. Puede fallar con patas, huecos, reflejos y objetos ocultos. Tampoco garantiza espacio de paso.

validar_espacio.py prueba hasta diez centros por combinación de foto y mueble, con tres configuraciones y semilla 42. El editor aceptó 470 de 470 en las 16 vistas. Mide coherencia interna. Las fotos de Pexels, como [Ventanal](https://www.pexels.com/photo/spacious-empty-room-with-large-window-39383570/), carecen de medidas de referencia. Se usa una focal aproximada de 0,62 veces el ancho y predicciones a media resolución. Los identificadores están en gallery.py.

## Visibilidad

Comparamos la profundidad estimada en la foto y la del mueble en alturas de cámara. Excluimos el suelo y la pared predichos. La versión anterior alejaba artificialmente un 5 % el resto de objetos. Al quitar ese margen recuperamos más recortes reales a costa de ocultar algunos píxeles de más.

| NYU | Colocaciones | Error anterior → actual | Precisión al ocultar | Píxeles que debían ocultarse y se ocultaron |
|---|---:|---:|---:|---:|
| Desarrollo, 15 de 16 escenas con colocaciones | 72 | 3,641 % → 3,270 % | 97,55 % → 91,54 % | 24,15 % → 34,52 % |
| Reserva, 13 de 16 escenas con colocaciones | 75 | 6,607 % → 5,800 % | 99,42 % → 96,34 % | 33,61 % → 43,19 % |

Probamos 40 posiciones por escena con una estantería a escala 0,85 y orientación inicial. Contrastamos los píxeles del mueble con rawDepths de Kinect, excluyendo profundidades inválidas y empates de ±5 %. La posición métrica virtual usa la altura estimada. Las 781.952 y 1.108.151 observaciones incluyen píxeles repetidos entre colocaciones. Las imágenes de ejemplo provienen de otra cuadrícula más densa. Para futuras decisiones, reservar escenas nuevas.

Fuentes: [NYU Depth V2, Silberman et al.](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), [ZInD, Cruz et al.](https://github.com/zillow/zind), [SUN RGB-D](https://rgbd.cs.princeton.edu/).
