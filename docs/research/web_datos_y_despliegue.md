# La web: base de datos y alojamiento

> Evaluación del 23/12/2026, a petición del autor: si conviene pasar a una base de datos para que la
> web vaya más rápida y cómo se podría alojar en el futuro. Medidas en el PC del autor con los logs
> locales (277 runs); los precios y límites externos son de la fecha y hay que volver a mirarlos.

> **Hecho el 23/12/2026:** el índice en SQLite ([`web_v2.md`](../web_v2.md), "Índice de runs"). Con los 277
> runs, el servidor tarda 1,3 s en tener la lista (antes 12) y los datos son idénticos a los de los logs. En
> lugar de un número de versión del cálculo se guarda una huella del código. Lo de abajo es la evaluación previa.

## Resumen

1. **La web ya es rápida una vez cargada.** Lo lento es la primera lectura: 7 s para leer los registros
   de 277 runs. Hoy se hace en segundo plano al arrancar.
2. **Base de datos: sí, pero como índice, no como almacén.** SQLite (viene con Python, un fichero, sin
   servidor) guardaría lo ya calculado de cada run. Los logs siguen siendo la fuente. En la prueba, la
   carga de esos datos pasa de 7 s a unos 6 ms.
3. **PostgreSQL o similar no aporta nada ahora.** Tendría sentido con varias personas escribiendo a la
   vez o decenas de miles de runs.
4. **Alojarla:** para uso propio, una red privada (Tailscale) hacia el PC que tiene la GPU. Para
   enseñarla, una copia **de solo lectura** en un servidor pequeño, mejor si es de la Universidad.
   Nunca publicar la web que lanza entrenamientos.

## Qué se ha medido

| Operación | Tiempo |
|---|---|
| Leer los 277 runs por primera vez | 6,8-7,1 s |
| La lista de runs con todo ya leído (`GET /api/runs`) | 20-46 ms |
| Buscar runs nuevos en `logs/` (cada 5 s como mucho) | 160 ms |
| `GET /api/datasets` | 130 ms |
| `GET /api/live` | 6 ms |

Tener leídos los eventos de todos los runs ocupa alrededor de 1 GB de memoria; con el índice solo se
leerían los del run que se abre.

De los 7 s, algo más de la mitad es leer los eventos (160 000 líneas JSON) y un tercio, los logs de texto
(92 000 fechas). Es trabajo repetido: un run terminado no cambia.

**Prueba con SQLite:** guardar el resumen de los 277 runs ocupa 236 KiB y se escribe en 8 ms. Al arrancar,
leerlo son 3 ms y comprobar que ningún fichero ha cambiado, otros 3 ms. Los 277 resúmenes leídos son idénticos a
los calculados.

**Ya hecho con esta evaluación:** las respuestas viajan comprimidas (la lista de runs, de 173 a 24 kB) y el
navegador guarda los ficheros de la aplicación. En local apenas se nota; alojada, sí.

## Base de datos: propuesta

| Opción | A favor | En contra |
|---|---|---|
| Como ahora: memoria | Nada que mantener | 7 s de lectura en cada arranque; crece con los runs |
| **Índice en SQLite (recomendada)** | Arranque inmediato, sin servidor ni paquetes nuevos, se puede borrar y se rehace | Hay que versionarlo: si cambia el cálculo, se recalcula |
| SQLite como almacén en lugar de los logs | Consultas directas | Rompe lo que hace al proyecto reproducible: los logs se leen, se versionan y se copian entre máquinas |
| PostgreSQL | Varias personas escribiendo | Un servidor que instalar, asegurar y copiar, para 277 filas |

Cómo se haría:

- `src/api/index_store.py`: una tabla con el id del run, la versión de sus ficheros (fecha y tamaño, la
  misma clave de hoy), la versión del cálculo y el resumen en JSON (no `pickle`: leer uno manipulado
  ejecuta código). En `~/.cache/paravit/`, fuera del repositorio.
- `RunStore.summary` mira memoria, luego índice y luego los logs. Los runs en marcha no se guardan.
- Un índice dañado o de otra versión se borra y se rehace. Un test compara índice y logs run a run.
- En la misma base caben las **notas y etiquetas** de los runs que están en la lista de ideas. Eso sí es
  un dato propio y no una copia: iría en otro fichero, con copia de seguridad.

Con miles de runs, lo siguiente sería buscar runs nuevos sin recorrer `logs/` entero y paginar la lista.

## Alojarla

### Lo que hay que respetar

- **Lanzar entrenamientos es ejecutar programas.** La web escucha solo en 127.0.0.1 y pide un token para
  escribir. Abierta a internet, un fallo en ese control daría acceso a la máquina. Lo público va siempre
  con `--read-only`.
- **PANDA es material médico:** ni imágenes ni identificadores fuera del PC. El servidor no debe tener el
  dataset, y hay que revisar las miniaturas de los casos que guardan los runs.
- **Los logs llevan rutas y nombres de máquinas.** Hay que revisarlos antes de copiarlos a un sitio público.
- **No hace falta GPU ni torch** para mostrar runs: el servidor puede ser pequeño.

### Opciones

| Opción | Para qué | Coste | Comentario |
|---|---|---|---|
| Túnel SSH | Entrar desde el portátil | 0 | Funciona ya, sin cambios |
| **Tailscale Serve** | Usarla entera desde el portátil o el móvil | Comprobar el plan gratuito | Solo la ven los equipos propios, con HTTPS. El PC debe estar encendido |
| **Servidor de la Universidad** | Enseñarla, de solo lectura | 0 | La mejor para una publicación: dominio de la institución. Hay que preguntarlo |
| Servidor alquilado (Hetzner y similares) | Lo mismo | Unos 6 € al mes más impuestos | Control total; hay que mantenerlo. Disponibilidad irregular en 2026 |
| Hugging Face Spaces | Demostración en el sitio de la comunidad | 0 en la documentación | Se duerme sin visitas y hay quejas en 2026 de que la capa gratuita pide plan de pago |
| GitHub Pages | Copia fija de la web | 0 | No ejecuta Python: habría que exportar las respuestas; *Predictor* y *Comparar* quedarían recortados |

### Camino recomendado

1. **Ahora:** nada nuevo; en casa, `paravit web`; fuera, túnel SSH.
2. **Uso propio desde cualquier sitio:** opción `--allowed-host` en `paravit web` (hoy la API rechaza
   cualquier nombre que no sea localhost, a propósito) y Tailscale Serve. Medio día de trabajo.
3. **Demostración pública:** una imagen de contenedor sin torch, con el frontend construido, una selección
   de runs revisada y `--read-only`; delante, un proxy con HTTPS y límite de peticiones. Comprobar qué
   páginas piden torch (`src/api/profile_worker.py`) y que digan que no está. Uno o dos días.
4. **Varias personas con cuenta:** solo si el proyecto llega ahí. Pide usuarios, permisos y, entonces sí,
   PostgreSQL.

## Decisiones pendientes del autor

- Para qué quiere alojarla: uso propio, enseñarla o las dos cosas.
- Preguntar al tutor si la Universidad puede dar un servidor pequeño y un nombre.

## Fuentes

Consultadas el 23/12/2026 por buscador, sin abrir cada página; comprobar antes de contratar nada.

- Tailscale: [Serve](https://tailscale.com/docs/features/tailscale-serve) (solo la red propia) y
  [Funnel](https://tailscale.com/docs/features/tailscale-funnel) (público).
- Hugging Face: [Spaces](https://huggingface.co/docs/hub/en/spaces-overview),
  [precios](https://huggingface.co/pricing) y el
  [hilo sobre la capa gratuita](https://discuss.huggingface.co/t/can-hugging-face-pro-run-a-docker-space-on-the-free-cpu-basic-tier/177957).
- Hetzner: [ajuste de precios de 2026](https://docs.hetzner.com/general/infrastructure-and-availability/price-adjustment/)
  y [disponibilidad](https://www.bitdoze.com/hetzner-cloud-cost-optimized-plans/) (tercero).
- GitHub: [límites de Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).
