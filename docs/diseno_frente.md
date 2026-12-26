# Imagen a imagen: dos runs frente a frente

> Diseño del 26/12/2026, a petición del autor. En *Comparar* → *Imagen a imagen*, con dos o más runs con `--monitor` que sigan las
> mismas imágenes, también los antiguos.

## 1. Qué contesta

Dos runs con un acierto parecido pueden ser muy distintos por dentro. Esta vista sirve para decidir:

- **Cuál elegir.** Con unos cientos de imágenes, dos o tres puntos pueden ser casualidad, y lo dice.
- **Si merece la pena juntarlos.** Dos redes que fallan en imágenes distintas mejoran al promediar sus respuestas; dos que fallan
  en las mismas, no.
- **Si cada una sirve para algo distinto,** con las fotos en las que una gana a la otra.

## 2. Qué se ve

- **El mapa** junta las imágenes que se parecen para una de las dos redes; un control cambia a la otra. Es el mismo mapa que el del
  [relieve de errores](diseno_relieve.md).
- **La altura** es la diferencia entre los errores de los dos runs. Hacia arriba, el primero está más cerca de la respuesta; hacia
  abajo, el segundo; a cero, igual. El suelo toma el color del que gana en esa zona.
- **El panel:** quién acierta cada imagen, cuál acierta más, si las diferencias van por zonas, las imágenes donde cada uno gana y el
  acierto por clase. Al pulsar una foto se ve qué dijo cada run, con enlace a sus *Errores*.

Con más de dos runs, dos selectores eligen cuáles se enfrentan.

## 3. Cómo se calcula (`src/analysis/duel.py`)

- **Mismas imágenes:** se comprueba que coinciden los índices, las etiquetas, las clases y el tipo de problema. Si hay varios
  grupos de runs, se usa el mayor.
- **Época:** la mejor de cada run. Los mapas son de la última que conserva los *embeddings*.
- **Error:** el del relieve, lo que le falta a la probabilidad de la clase correcta para llegar a 1. Una ventaja es clara a partir
  de 25 puntos.
- **Casualidad:** prueba exacta de McNemar ([1947](https://doi.org/10.1007/BF02295996)). Cuenta solo las imágenes que acierta uno y
  el otro no: con dos redes igual de buenas se repartirían como una moneda. Por debajo del 5 % se dice que no parece casualidad.
- **Los dos juntos:** la media de sus probabilidades, y la de sus umbrales si los hay. Se compara con el mejor de los dos con la
  misma prueba.
- **Zonas:** cuánto se parece la ventaja en cada imagen a la de sus 10 vecinas (correlación). Hay zonas si llega a 0,2 y supera lo
  que sale 19 de cada 20 veces al barajar las imágenes. Se mide con el vector completo, no con el dibujo.

## 4. Qué se ha visto

512 imágenes de validación en todos los casos.

| Runs | Acierto | Casualidad | Juntos | Zonas (correlación) |
|---|---|---|---|---|
| DermaMNIST, Swin-T y ViT-B (`24122026_162709`, `_165044`) | 72 % y 75 % | 15 %: puede serlo | 74 %, no mejora | sí (0,23 y 0,27) |
| DermaMNIST, ViT-Ti y XCiT-S (`22122026_195256`, `24122026_163754`) | 72 % y 70 % | 41 %: puede serlo | **75 %**, tres puntos más (2 %) | no (0,08 y 0,06) |
| PANDA, DeiT3 y ResNet50 (`24122026_184811`, `_183351`) | 54 % y 40 % | < 1 % | 53 %, no mejora | no (0,19 y 0,12) |
| BigEarthNet, ViT-S y ConvNeXt-S (`24122026_170159`, `_171720`) | 13 % y 21 % | < 1 % | 17 %, peor que el mejor | no (0,18 y 0,19) |

La segunda fila es el caso útil: dos redes empatadas que, juntas, mejoran a cualquiera de las dos. En la primera, Swin-T va mejor
con los lunares (95 % frente a 90 %) y ViT-B con las demás clases.

## 5. Datos, API y límites

- Usa lo que ya guarda el monitor: no hace falta volver a entrenar. Con `paravit inspect` sirve también para runs terminados sin
  `--monitor` que conserven sus pesos.
- `GET /api/compare/duel?runs=&first=&second=` (`src/api/duel.py`). La primera vez tarda de 1 a 6 s, según los runs.
- Web: `components/compare/DuelSection.tsx`, `Duel3D.tsx` y `lib/duel.ts`; la escena amplía la del relieve
  (`lib/relief3d/scene.ts`). Estado en la URL: `first`, `second`, `map`, `only` y `pos`.
- **Son las imágenes que sigue el monitor, no toda la validación.** Para decidir un resultado que se vaya a publicar está
  `scripts/compare_predictions.py`, con el test completo y varias semillas.
- Dos runs con distinta semilla ya difieren algo. Esta prueba dice si *estos dos* runs aciertan distinto en imágenes como estas, no
  si una arquitectura es mejor que otra: para eso hacen falta varias semillas.
- Con varias etiquetas por imagen, acertar es dar todas y ninguna de más, y por eso los porcentajes son bajos. Las clases se cuentan
  etiqueta a etiqueta.
- La tabla de clases enseña diferencias sobre pocas imágenes (12 de dermatofibroma en DermaMNIST): sirve para saber dónde mirar.
