# Muebles reales con textura y medidas

El editor incluye 51 productos de [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) (ABO): sofás, sillones, sillas, mesas, escritorio, estanterías, aparadores, cómodas, muebles de televisión, camas, lámparas y pufs. Abre **EDITOR_GALERIA.bat**, elige **Suelo** y busca las piezas que llevan medidas en el nombre. Las que terminan en «geométrico» son los modelos anteriores.

    python scripts/muestra_muebles.py     # siete habitaciones decoradas en results/muebles-reales
    python scripts/validar_escala.py      # error de tamaño en ZInD y NYU
    python scripts/preparar_muebles.py    # solo para añadir productos (descarga las fichas y las mallas de ABO)

## Selección y medidas

`preparar_muebles.py` lee la malla GLB, compara sus dimensiones con las de la ficha del producto y rechaza diferencias mayores del 3 %. La diferencia máxima de los 51 es del 2,84 % y está en [medidas.csv](../assets/muebles/medidas.csv). Como algunas fichas intercambian ancho y fondo, se comparan las medidas ordenadas. El recurso guardado conserva la malla y reduce las texturas a 1024 píxeles. Ocupan 31,5 MB en total.

En mesas y estanterías se buscan superficies horizontales mediante el área de las caras que miran hacia arriba. Sirven de apoyo para los objetos pequeños.

## De centímetros a píxeles

La geometría de la escena se expresa en alturas de cámara. Un mueble de L metros mide L / h en esas unidades, donde h es la altura de la cámara en metros. En ZInD h procede de la escala publicada con el plano (1,435 m). En las demás fotos la estima Depth Anything con el plano del suelo. Se puede corregir en **Ajustes → Altura de la cámara** antes de colocar productos.

Si h se estima mal, el mueble se dibuja con h real / h estimada veces su tamaño:

| Conjunto | Fotos | Error de tamaño mediano | Percentil 90 | Sesgo mediano |
|---|---:|---:|---:|---:|
| ZInD | 20 | 7,7 % | 22,7 % | −7,5 % |
| NYU | 32 | 5,7 % | 15,0 % | −1,9 % |

La referencia es el plano publicado en ZInD y el suelo ajustado sobre Kinect en NYU. En un sofá de 204 cm, la mediana equivale a unos 12-16 cm. En las fotos de Pexels no hay referencia y la focal se estima con la propia foto, por lo que su error es desconocido. No se debe usar para decidir si un mueble cabe con pocos centímetros de margen.

## Dibujo

`textured.py` rasteriza la malla con NumPy:

1. Proyecta los vértices y descarta las caras traseras.
2. Calcula el tramo de píxeles que cubre cada triángulo en cada fila y resuelve la visibilidad con un búfer de 1/z, que es lineal en la imagen.
3. Interpola las coordenadas de textura con corrección de perspectiva y elige el nivel de la pirámide según el tamaño del píxel sobre la textura.
4. Perturba la normal con el mapa de relieve y suma luz ambiental, difusa y brillo según la rugosidad.
5. Usa 2 × 2 muestras por píxel para suavizar bordes. El mismo búfer sirve para las oclusiones con objetos de la foto.

La sombra de contacto se calcula desde arriba con cortes de la malla a cuatro alturas, cada uno más difuso cuanto más alto. Se proyecta con la homografía del suelo. El tono general se toma de las zonas claras de la foto.

Limitaciones: la dirección de la luz es fija respecto al mueble, no se proyectan sombras sobre paredes ni entre muebles y no hay reflejos en el suelo.

## Licencia

El README del conjunto distribuye los datos con [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). El [artículo original](https://arxiv.org/abs/2110.06199) indicaba CC BY-NC 4.0. Atribución: datos, imágenes y modelos 3D de Amazon.com. Conjunto preparado por Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Jasmine Collins y Jitendra Malik. Se han cambiado los ejes, la resolución de las texturas y el formato.
