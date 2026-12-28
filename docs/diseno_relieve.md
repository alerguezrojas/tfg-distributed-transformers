# Relieve de errores: dónde falla la red

> Diseño del 26/12/2026, a petición del autor. En *Dentro del modelo* → *Cómo aprende* → *Relieve de errores*, en los runs con
> `--monitor`, también en los antiguos.

## 1. Qué contesta

- **Si los fallos están juntos o sueltos,** que piden cosas distintas. Un grupo entero que se queda alto es algo que la red no
  distingue: faltan datos de ese tipo, resolución o una clase mejor definida. Una imagen alta entre otras que se aciertan es un
  caso raro o una etiqueta dudosa: conviene mirarla.
- **Qué se confunde con qué** en las zonas difíciles.

## 2. Qué se ve

- **El mapa** junta las imágenes que se parecen para la red en la última época, y es el mismo en todas: solo cambian las
  alturas (mientras entrena, el mapa también, [lo menos posible](diseno_nube.md#3-cómo-se-calcula-srcanalysiscloudpy)). Así se ve qué zonas se hunden al entrenar y cuáles no.
- **La altura** de cada imagen es su error (§3), de 0 a 100 %. A partir del 50 % lleva un poste que la une al suelo.
- **El suelo** entre imágenes es la media de las de alrededor, con curvas de nivel cada 10 %. Una sola imagen no levanta una
  montaña: hacen falta varias altas juntas. Donde no hay imágenes no hay suelo.
- **El panel:** cuántas imágenes tienen un error alto, las que están en zonas difíciles, con sus confusiones más comunes, y los
  fallos sueltos. Al pulsar una foto se sigue esa imagen, con enlace a su ficha en *Errores*.

## 3. Cómo se calcula (`src/analysis/relief.py`)

- **Error:** lo que le falta a la probabilidad de la clase correcta para llegar a 1. Con varias etiquetas por imagen, o una de sí
  o no, el de la etiqueta peor respondida. Se usa en lugar de la pérdida porque tiene tope y significa lo mismo en cualquier
  problema.
- **Vecinas:** las 10 imágenes más parecidas en la última época, con el vector completo. El mapa son solo dos ejes, y dos
  imágenes que se ven juntas pueden no serlo.
- **En zona difícil:** error de 50 % o más y vecinas con una media de 50 % o más. **Fallo suelto:** error de 50 % o más y
  vecinas con una media de 25 % o menos. Las que quedan entre medias no se listan en ninguno.

## 4. Qué se ha visto

| Run (última época, 512 imágenes) | Con error alto | En zonas difíciles | Sueltas |
|---|---|---|---|
| EuroSAT, ViT-S (`26122026_102848`) | 4 | 0 | 4 |
| EuroSAT, ConvNeXt-T (`26122026_103249`) | 6 | 0 | 6 |
| PANDA, ViT-S (`24122026_172525`) | 302 | 252 | 1 |
| BigEarthNet, ViT-S (`24122026_170159`) | 407 | 402 | 2 |

En EuroSAT lo que queda son casos sueltos. En PANDA, tras tres épocas, son zonas enteras, y las confusiones más comunes son
entre grados contiguos (ISUP 2 respondida como 1 o como 3, e ISUP 4 como 3).

## 5. Datos, API y límites

- Usa las probabilidades del monitor (en todas las épocas) y los *embeddings* de la última época que los conserva. La época 0 es la
  red antes de entrenar, con la capa final recién iniciada: casi todo sale alto, y es solo el punto de partida.
- `GET /api/runs/{id}/relief` (`src/api/relief.py`). Se ofrece si hay nube (`RunDetail.has_cloud`).
- Web: `components/inside/Relief3D.tsx` y `lib/relief3d/`. Estado en la URL: `epoch`, `pos`, `by` y `only`.
- Con varias etiquetas basta con que una se responda mal para que la imagen salga alta: con las 19 de BigEarthNet, la mayoría.
- El panel dice qué parte de las diferencias recogen los dos ejes del mapa (24 % en EuroSAT con ViT-S, 72 % en PANDA).
