# Imagen a imagen: dos runs frente a frente

> Diseño del 26/12/2026, a petición del autor. En *Comparar* → *Imagen a imagen*, con dos o más runs con `--monitor` que sigan las
> mismas imágenes, también los antiguos.

## 1. Qué contesta

Dos runs con un acierto parecido pueden ser muy distintos por dentro. Esta vista sirve para decidir:

- **Cuál elegir.** Con unos cientos o miles de imágenes, dos o tres puntos pueden ser casualidad, y lo dice.
- **Si merece la pena juntarlos.** Dos redes que fallan en imágenes distintas mejoran al promediar sus respuestas; dos que fallan
  en las mismas, no.
- **Si cada una sirve para algo distinto,** con las fotos en las que una gana a la otra.

## 2. Qué se ve

- **El mapa** junta las imágenes que se parecen para una de las dos redes; un control cambia a la otra. Es el mismo mapa que el del
  [relieve de errores](diseno_relieve.md).
- **La altura** es la diferencia entre los errores de los dos runs. Hacia arriba, el primero está más cerca de la respuesta; hacia
  abajo, el segundo; a cero, igual. El suelo toma el color del que va por delante en esa zona. Se puede estar más cerca de la
  respuesta y fallar, así que la altura y el color de un punto (quién acierta) no siempre coinciden.
- **El panel:** quién acierta cada imagen, cuál acierta más, si las diferencias van por zonas, las imágenes donde cada uno está más
  cerca y el acierto por clase. Al pulsar una foto se ve qué dijo cada run, con enlace a sus *Errores*.

Con más de dos runs, dos selectores eligen cuáles se enfrentan.

## 3. Cómo se calcula (`src/analysis/duel.py`)

- **Mismas imágenes:** se comprueba que coinciden los índices, las etiquetas, las clases y el tipo de problema. Si hay varios
  grupos de runs, se usa el mayor.
- **Qué imágenes cuentan.** El mapa y quién acierta cada una son de las que sigue el monitor (512 por omisión), que se eligen para
  que haya de todas las clases: las raras pesan más que en la validación. Por eso cuál acierta más, los dos juntos y la tabla por
  clase salen de **toda la validación**, si los dos runs guardaron sus respuestas (`val_probs`). La página dice cuál de las dos es.
- **Época:** la mejor de cada run. Los mapas son de la última que conserva los *embeddings*.
- **Error:** el del relieve, lo que le falta a la probabilidad de la clase correcta para llegar a 1. Una ventaja es clara a partir
  de 25 puntos.
- **Casualidad:** prueba exacta de McNemar ([1947](https://doi.org/10.1007/BF02295996)). Cuenta solo las imágenes que acierta uno y
  el otro no: con dos redes igual de buenas se repartirían como una moneda. Por debajo del 5 % se dice que no parece casualidad.
- **Los dos juntos:** la media de sus probabilidades, y la de sus umbrales si los hay. Se compara con el mejor de los dos con la
  misma prueba; si empatan, con el que dé más opción a la casualidad.
- **Zonas:** cuánto se parece la ventaja en cada imagen a la de sus 10 vecinas (correlación), medido con el vector completo y no
  con el dibujo. En cada mapa se compara con lo que sale 19 de cada 20 veces al barajar las imágenes. **Va por zonas** si los dos
  mapas lo superan y llegan a 0,2; **un poco**, si lo superan sin llegar; en otro caso, **no se aprecian**. Con menos de 10
  imágenes de ventaja clara no se dice nada.

## 4. Qué se ha visto

| Runs | Validación | Acierto | Casualidad | Juntos | Zonas (correlación) |
|---|---|---|---|---|---|
| DermaMNIST, Swin-T y ViT-B (`24122026_162709`, `_165044`) | 1003 | 79,3 % y 79,7 % | 79 %: puede serlo | 80,6 %, puede ser casualidad (32 %) | sí (0,23 y 0,27) |
| DermaMNIST, ViT-Ti y XCiT-S (`22122026_195256`, `24122026_163754`) | 1003 | 78,1 % y 78,6 % | 74 %: puede serlo | **80,8 %**, 2,2 puntos más (3 %) | no (0,08 y 0,06) |
| PANDA, DeiT3 y ResNet50 (`24122026_184811`, `_183351`) | 1593 | 59,9 % y 49,2 % | < 1 % | 58,9 %, no mejora | un poco (0,19 y 0,12) |
| BigEarthNet, ViT-S y ConvNeXt-S (`24122026_170159`, `_171720`) | 1500 | 13,6 % y 20,1 % | < 1 % | 16,9 %, peor que el mejor | un poco (0,18 y 0,19) |

La segunda fila es el caso útil: dos redes empatadas que, juntas, mejoran a cualquiera de las dos. En la primera, Swin-T va mejor
con los lunares (95 % frente a 90 %) y ViT-B con las demás clases.

## 5. Datos, API y límites

- Usa lo que ya guarda el monitor: no hace falta volver a entrenar. Con `paravit inspect` sirve también para runs terminados sin
  `--monitor` que conserven sus pesos.
- `GET /api/compare/duel?runs=&first=&second=` (`src/api/duel.py`). La primera vez tarda hasta unos 3 s, según los runs.
- Web: `components/compare/DuelSection.tsx`, `Duel3D.tsx` y `lib/duel.ts`; la escena amplía la del relieve
  (`lib/relief3d/scene.ts`). Estado en la URL: `first`, `second`, `map`, `only` y `pos`.
- **Es la validación, con la que se eligió la mejor época.** Para decidir un resultado que se vaya a publicar está
  `scripts/compare_predictions.py`, con el test completo y varias semillas.
- Dos runs con distinta semilla ya difieren algo. Esta prueba dice si *estos dos* runs aciertan distinto en imágenes como estas, no
  si una arquitectura es mejor que otra: para eso hacen falta varias semillas.
- Con varias etiquetas por imagen, acertar es dar todas y ninguna de más, y por eso los porcentajes son bajos. Las clases se cuentan
  etiqueta a etiqueta.
- La tabla de clases enseña diferencias sobre pocas imágenes (12 de dermatofibroma en DermaMNIST): sirve para saber dónde mirar.
