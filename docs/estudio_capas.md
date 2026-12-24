# Estudio por capas: qué pasa dentro del modelo durante el ajuste fino

> Primer estudio de la línea "activaciones por capa y modo deep" del roadmap (propuesta del autor,
> 30/11/2026). Fecha: 01/12/2026. Código: `src/analysis/layer_study.py` (puro, NumPy) y
> `scripts/layer_study.py` (tabla y figuras). Tabla por run:
> [`research/datos/estudio_capas.csv`](research/datos/estudio_capas.csv).

## Pregunta

El monitor de arquitectura (`--monitor`, [inspeccion.md](inspeccion.md)) mide en cada batch
capturado, bloque a bloque, el tamaño de las activaciones y de los gradientes, cuánto cambia cada
bloque su entrada, el rango efectivo de su salida y la entropía de cada cabeza de atención. Hasta
ahora eso solo se miraba run a run en la web. Aquí se juntan los runs para contestar cuatro cosas:

1. ¿Hace el LLRD (tasa de aprendizaje decreciente por capa) lo que se pretende?
2. ¿Cuánto y dónde cambia el interior de la red durante el ajuste fino?
3. ¿Hay colapso (de rango o de atención) en algún run?
4. ¿Avisa alguna medida por capa de un problema antes que las curvas de validación?

## Datos

Los ocho runs de PANDA con monitor (V100 de VERODE, 29-30/11/2026), todos con la **misma receta**:
15 épocas, lote 16, lr 0,0001 con coseno y una época de calentamiento, LLRD 0,75, AMP, recorte de
gradiente a 1, mosaicos de 16 trozos a 512 px, semilla 42. Modelos: ViT-S, ViT-B, Swin-T (dos
runs), SwinV2-T, ConvNeXt-T, ResNet-50 y EfficientNet-B0. El monitor captura un batch de cada diez
(unas 47 capturas por época); cada estadística se resume por época con la mediana (geométrica en
las que abarcan órdenes de magnitud).

Los dos runs de Swin-T, independientes pero con la misma semilla y configuración, dan perfiles
casi idénticos (rango efectivo mínimo al final 0,542 y 0,524; entropía mínima 0,546 y 0,545): las
medidas son **reproducibles**, y las diferencias entre modelos que siguen no son ruido de medida.

## Resultados

### 1. El LLRD se cumple casi exactamente en ViT

En un ViT cada bloque es un grupo de parámetros del mismo tamaño y el programa le asigna
`lr · 0,75^(12 − i)`. Si el tamaño del paso del optimizador (‖Δw‖, que sale de `update_ratio ×
weight_norm`) sigue a la tasa de aprendizaje, su logaritmo debe subir en línea recta con el
bloque, con pendiente `−log10(0,75) = 0,125`.

![LLRD](img/estudio_capas/llrd.png)

| Modelo | Pendiente medida / prevista | R² |
|---|---|---|
| ViT-S | 96 % | 1,00 |
| ViT-B | 92 % | 0,99 |

**Lectura:** el paso real sigue al programa: entre el primer bloque y el último el paso crece un
factor de 15 a 18, como se diseñó. Solo los dos últimos bloques de ViT-B se quedan algo por debajo de
la recta. En Swin, ConvNeXt y EfficientNet los eventos `layers` agrupan por etapa (cada grupo mezcla
bloques con tasas distintas) y en ResNet los bloques crecen de 70 mil a 4,5 millones de parámetros,
así que ‖Δw‖ mezcla la tasa con el tamaño del bloque. Para comprobarlo también ahí, los eventos
`layers` tendrían que llevar el número de parámetros de cada grupo (pendiente, abajo).

### 2. El ajuste fino apenas cambia el interior; lo poco que cambia está arriba

![Rango efectivo](img/estudio_capas/rango_efectivo.png)

- **Rango efectivo** (cuántas direcciones distintas usan los tokens, de 0 a 1): sube en media
  +0,02 (ViT-B) a +0,07 (Swin-T) por bloque en los transformers, y no se mueve en las CNN (−0,005
  a +0,02). La forma del perfil a lo largo de la profundidad, que viene del preentrenamiento, se
  conserva en todos.
- **Entropía de la atención:** cambio medio entre −0,05 (ViT-B) y 0 (Swin).
- **Dónde cambia:** en ViT-B, el RMS de la activación del último bloque sube un factor ~3 en las
  épocas 2-6 y luego vuelve, y la atención de los bloques 8-10 (numerados desde 0) se concentra
  (entropía −0,08 a −0,10); la del último bloque apenas se mueve (+0,04). En
  Swin-T y SwinV2-T, la etapa que más cambia es la tercera (rango 0,39 → 0,54) o la última
  (0,25 → 0,41).

![ViT-B capa × época](img/estudio_capas/vit_b_capa_epoca.png)

**Lectura:** con LLRD el ajuste fino toca sobre todo los bloques de arriba y deja casi intactas
las representaciones del preentrenamiento, que es lo que se busca con LLRD. El mapa capa × época
(figura de arriba, cambio respecto a la época 1) es la vista que se llevará a la web.

### 3. No hubo colapso

| | Mínimo en los 8 runs | Umbral del monitor |
|---|---|---|
| Rango efectivo (fracción) | 0,25 (SwinV2-T, última etapa, época 1) | 0,05 |
| Entropía media de la atención | 0,47 (SwinV2-T, último bloque) | 0,2 |

Los mínimos ya estaban en la época 1 (vienen del preentrenamiento). En los transformers suben con
el ajuste; en ConvNeXt-T (tercera etapa, 0,49 → 0,44) y EfficientNet-B0 (0,53 → 0,49) bajan un
poco, lejos aún del umbral. Ningún
run se acerca a los umbrales. **Consecuencia:** con estos datos no se pueden calibrar los umbrales
de la alerta de colapso, porque no hay ningún caso de colapso; se mantienen como regla práctica.
El 24/12/2026 se provocó a propósito, con la tasa alta y sin calentamiento, y de ahí salen los de
las alertas ([inspeccion.md](inspeccion.md#de-dónde-salen-los-umbrales-de-colapso-24122026)).

### 4. Las medidas por capa no avisan antes que las curvas

El caso más claro es ViT-B, el único run que divergió:

![ViT-B: curvas y alertas](img/estudio_capas/vit_b_alertas.png)

| Época | Qué pasa |
|---|---|
| 5 | mínimo de la pérdida de validación |
| 9 | la pérdida de validación sube con fuerza; empieza a caer el gradiente de los bloques |
| 10 | alerta de divergencia de la pérdida (2,1 veces la mejor) |
| 11 | alerta de sobreajuste |
| 13-15 | 101 alertas de "explosión del gradiente" |

- La caída del gradiente por bloque llega **a la vez** que la subida de la validación, no antes.
  En ViT sigue casi exactamente a la pérdida de entrenamiento (correlación entre épocas de 0,96 en
  ViT-B y 0,89 en ViT-S): cuando el modelo memoriza el entrenamiento (pérdida 0,02), los gradientes
  se apagan. No dice nada que no diga ya la curva de entrenamiento.
- Las "explosiones" de las épocas 13-15 son picos de entre 100 y 2.400 veces la mediana reciente,
  pero esa mediana es ya diminuta y el recorte a 1 los limita: son un síntoma tardío de la memorización, no
  un aviso.
- En las CNN y en Swin la relación es la contraria (correlación entre −0,55 y −0,98: el gradiente
  crece al bajar la pérdida). Una explicación posible es la invariancia de escala que dan las
  capas de normalización junto con el *weight decay*, pero **no está comprobada**.

**Respuesta a la pregunta 4:** en estos ocho runs, no. Las medidas por capa explican qué pasa
dentro (dónde cambia la red, si el LLRD actúa, si hay colapso), pero no adelantan el sobreajuste
ni la divergencia respecto a las curvas.

### 5. Hallazgo lateral: la alerta de sobreajuste salta mientras el QWK sigue mejorando

| Modelo | Mínimo de la pérdida de validación | Mejor QWK | Alerta de sobreajuste |
|---|---|---|---|
| ViT-S | época 6 | época 15 (0,807) | época 11 |
| ViT-B | 5 | 14 (0,828) | 11 |
| Swin-T | 8 | 14 (0,826) | 13 |
| SwinV2-T | 8 | 15 (0,825) | no |
| ConvNeXt-T | 10 | 9 (0,792) | no |
| ResNet-50 | 13 | 13 (0,730) | no |
| EfficientNet-B0 | 7 | 15 (0,783) | 13 |

En 5 de los 7 modelos la pérdida de validación toca fondo entre 6 y 9 épocas antes que el mejor
QWK.
El modelo se vuelve demasiado seguro (la entropía cruzada castiga eso) pero sigue ordenando mejor
los grados, que es lo que mide el QWK. La alerta de sobreajuste solo mira la pérdida, así que en
cuatro modelos (cinco runs, contando los dos de Swin-T) avisa de un problema cuando el criterio con el que se elige el modelo sigue mejorando. La
selección por QWK (`select_by: qwk`) es la correcta; la alerta debería mirar también la métrica de
selección. **Hecho en este mismo cambio:** el veredicto de la web la cuenta como informativa en
ese caso y el mensaje de la alerta lo dice cuando ya lo sabe en ese momento
([inspeccion.md](inspeccion.md), apartado del veredicto).

## Limitaciones

Ocho runs, una semilla, un dataset y una receta. Las conclusiones valen para ajuste fino con
LLRD desde pesos preentrenados; un entrenamiento desde cero o sin LLRD puede comportarse distinto.

## Siguientes pasos

- [x] Llevar el mapa capa × época y la comprobación del LLRD a la web nueva (página Run; 01/12,
      pestañas *Layer x epoch* y *LLRD check* de *Inside the model*, [web_v2.md](web_v2.md)).
- [ ] Añadir el número de parámetros de cada grupo a los eventos `layers`, para comprobar el LLRD
      en ResNet y repartir el de Swin y ConvNeXt por bloque.
- [x] Alerta de sobreajuste que tenga en cuenta la métrica de selección (informativa si esa
      métrica sigue mejorando; 01/12/2026).
- [x] Provocar un colapso a propósito para calibrar los umbrales de rango y entropía (24/12/2026).
- [ ] Activaciones muertas o saturadas por capa (nueva medida en el monitor).
- [x] Inventario del modo deep (`--trace deep`) y su sobrecoste medido ([inspeccion.md](inspeccion.md)).

## Reproducir

```bash
uv run python scripts/layer_study.py            # los 8 runs de PANDA; o pasar events_*.jsonl
```
