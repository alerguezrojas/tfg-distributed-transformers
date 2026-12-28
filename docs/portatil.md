# La web en otro equipo

Cómo tener la web completa en un segundo equipo (un portátil, por ejemplo con WSL) a partir de un clon del repositorio. Una
vez hecho, funciona sin internet y sin el primer equipo.

## Pasos

En el equipo nuevo, clonar el repositorio o ponerlo al día:

```bash
git clone https://github.com/alerguezrojas/tfg-distributed-transformers.git && cd tfg-distributed-transformers
# o, si ya estaba clonado:  git switch main && git pull
```

En el equipo que tiene los datos:

```bash
./paravit share                          # muestra la dirección y un código, y se queda esperando
```

En el nuevo, con los dos en la misma red:

```bash
./paravit receive <dirección> <código>   # una vez; al repetirlo trae solo lo que falta
./paravit web --check                    # pide a la web todo lo que enseña y dice si algo falla
./paravit web                            # la abre en el navegador
```

`./paravit` no necesita nada instalado: si falta [`uv`](https://docs.astral.sh/uv/), lo instala. La primera vez crea
`.venv-web`, un entorno de unos 400 MB sin PyTorch, y trae la web construida de esa versión (no hacen falta Node ni pnpm).
Si el entorno completo (`.venv`, `uv sync`) está instalado, usa ese.

## Qué hay con el clon y qué se copia

| | Qué se ve |
|---|---|
| Con el clon | Los runs con sus métricas y curvas, *Comparar*, el predictor, los modelos y las fichas de los datasets |
| Con `receive` | *Dentro del modelo* y sus vistas en 3D, los errores con sus imágenes, los mapas de los datasets y sus imágenes de ejemplo |

`share` ofrece lo que hay en `logs/` y no está en git, los mapas guardados (`jobs/maps/saved/`), la web construida si es
de la misma versión y unas pocas imágenes de cada dataset: las que abre alguna página (`src/portable/samples.py`). MedMNIST
y los datasets de Hugging Face van enteros si no pasan de 600 MB. No van los pesos (`checkpoints/`) ni PANDA o BigEarthNet
completos. Las imágenes van a `data/shared/`, y `receive` escribe el perfil `configs/machines/shared.local.yaml`, que
las sitúa. Nada de esto se versiona.

## Qué no se puede hacer sin PyTorch

Entrenar, medir la máquina, *Probar una imagen*, *Explicar*, completar un run, hacer el mapa de un dataset y descargar los de
MedMNIST. La web lo dice en cada sitio. Para tenerlo, `uv sync` (unos 5 GB) y volver a abrirla; probar una imagen necesita además los pesos del run.

## Sin red entre los dos equipos

Con un pendrive o un disco:

```bash
./paravit share --zip /ruta/paravit.zip      # en el que tiene los datos
./paravit receive /ruta/paravit.zip          # en el nuevo
```

## Si algo falla

| Qué pasa | Qué mirar |
|---|---|
| `receive` dice que no contesta | Que `share` siga abierto y que los dos estén en la misma red. Si el primer equipo tiene cortafuegos, abrir el puerto 8601 (`sudo ufw allow 8601/tcp`) y cerrarlo después (`sudo ufw delete allow 8601/tcp`) |
| Se cortó a medias | Repetir la orden: sigue por donde iba |
| Dice que hay ficheros que han cambiado | Un entrenamiento los estaba escribiendo. Al terminar, volver a abrir `share` y repetir `receive` |
| Hay ficheros de runs con otro contenido | Se quedan como estaban en el equipo nuevo; `receive` dice cuántos |
| El puerto 8600 está ocupado | La web ya está abierta en `http://127.0.0.1:8600`, o usar `--port 8601` |
| En WSL no se abre el navegador | Abrir en Windows el enlace que sale en la terminal (`http://localhost:8600/?token=...`) |

## Seguridad

`share` solo lee, y solo los ficheros de su lista, que se piden por su número: ninguna ruta llega en la petición. Pide un
código distinto cada vez y deja de contestar tras 20 códigos equivocados. Va por HTTP sin cifrar: es para la red de casa, no
para una red pública ni para internet. Se cierra con Ctrl+C.

`receive` no se fía de los nombres que le llegan: solo escribe en `logs/`, `jobs/maps/saved/`, `frontend/dist/` y
`data/shared/`, comprueba el SHA-256 de cada fichero antes de darle su nombre y nunca pisa un fichero de un run.

## Para mantenerlo

- El entorno pequeño es el grupo `web` de `pyproject.toml`. La CI abre la web de un clon limpio con él (`./paravit web --check`).
- Sin PyTorch no se puede medir una red: las que usa la web están medidas en `src/api/known_profiles.json`. Al añadir un dataset o
  una red, `python scripts/build_web_profiles.py` mide lo que falte (un test avisa si el catálogo de datasets no está al día).
- `.github/workflows/release.yml` adjunta la web construida a cada versión publicada.
