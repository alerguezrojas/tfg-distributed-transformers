# Política de seguridad

ParaViT-Lab es un proyecto académico de código abierto. Solo recibe
correcciones la última versión publicada: se corrige en `develop` y llega a `main` con la siguiente.

## Cómo informar de una vulnerabilidad

Por favor, **no abran una incidencia pública**. Usen el aviso privado de seguridad de GitHub:
pestaña *Security* del repositorio, *Report a vulnerability*. Incluyan los pasos para reproducirlo
y la versión o el commit afectado. Se responderá en cuanto sea posible, sin plazos garantizados.

## Qué está en alcance

- El código de `src/` y `scripts/`: carga de checkpoints, lectura de configuración, ejecución de
  comandos y manejo de ficheros.
- La web (`src/api/`, `frontend/`), en especial el código de escritura que protege el lanzamiento de
  entrenamientos (`src/jobs/`), la importación de runs (`src/run_import.py`) y el borrado de
  checkpoints (`src/disk_usage.py`): no deben leer ni escribir fuera de `logs/`, `jobs/` y
  `checkpoints/`.
- Los flujos de CI (`.github/`).

Fuera de alcance: vulnerabilidades en dependencias de terceros que ya tengan aviso público (las
vigilan Dependabot y la auditoría de CI), y el uso de la web expuesta en una red no confiable (está
pensada para uso local y solo escucha en `127.0.0.1`).

## Reglas del proyecto

- **Nada de credenciales en el repositorio:** ni tokens de Kaggle o Hugging Face ni claves de
  ningún tipo, tampoco en logs, configs o notebooks. Se pasan por entorno o por ficheros fuera
  del repo. Un hook de gitleaks (`.pre-commit-config.yaml`) lo comprueba antes de cada commit.
- **`torch.load` siempre con `weights_only=True`.** No se cargan pickles de origen desconocido;
  `np.load` va con `allow_pickle=False`.
- **YAML solo con `yaml.safe_load`**, y subprocesos con lista de argumentos (nunca `shell=True`
  con entrada externa).
- **Los datos médicos no se suben al repositorio** (imágenes, metadatos ni identificadores de
  pacientes). Solo se commitean métricas agregadas de los runs.
- Si se filtra una credencial, se revoca de inmediato en el servicio de origen; borrarla del
  historial de git no basta.

## Datos personales en logs

Los `logs/` se commitean, así que no deben llevar rutas con el nombre de usuario ni el nombre de la
máquina. El entrenamiento anonimiza lo que escribe en `run_*.json` y `events_*.jsonl`: las rutas
bajo un `data_roots` de `configs/machines/` pasan a `<data_root:NOMBRE>/resto`, lo que cuelga del `$HOME` a `~/resto`, cualquier otra ruta
absoluta personal (`/home/`, `/media/`, `/mnt/`, `/Users/`) a `<abs>/<nombre>`, y el
campo `env.host` guarda la etiqueta del entorno (`output.env`) en vez del nombre de la máquina
(`src/run_manifest.py`, `anonymize_paths`). Para limpiar runs antiguos o traídos de otra máquina:
`python scripts/anonymize_logs.py --dry-run` y, si todo cuadra, sin `--dry-run` (es idempotente;
`--root NOMBRE=RUTA` añade raíces de otras máquinas). Las rutas de la máquina van solo en
`configs/machines/`, no en las configs de experimento.

## Medidas automáticas

CodeQL (análisis estático), Dependabot (actualizaciones semanales), auditoría de dependencias con
`pip-audit` en CI, gitleaks en `pre-commit` y un job de gitleaks sobre todo el historial
(`.github/workflows/gitleaks.yml`).
