# Infraestructura: máquinas, entornos y lanzamiento

> Hardware disponible, configuración del clúster VERODE, cómo lanzar en cada sitio y errores
> conocidos con su solución. Para el uso general del CLI, ver [`guia_de_uso.md`](guia_de_uso.md).

## Hardware

### Local (desarrollo)
- **GPU:** NVIDIA RTX 3060 Ti (8 GB VRAM)
- **Driver:** nvidia-driver-580-open, kernel 6.8
- **Datos y checkpoints:** SSD externo de 2 TB en `/ruta/a/` (ext4): datasets (PANDA ocupa ~420 GB) y `paravit-checkpoints/`
- **Gestión de paquetes:** `uv`

### Kaggle (2 × T4) — entrenamientos que no caben en local

GPU gratuitas (2 × NVIDIA T4 de 16 GB, ~30 h a la semana, sesiones de hasta 12 h) con los datos
de PANDA ya montados. Se usa para lo que no cabe en la RTX 3060 Ti (8 GB), como PANDA a 1024 px.
Los kernels están en [`kaggle/`](../kaggle/README.md) y se lanzan con `scripts/kaggle_push.sh`.
Los checkpoints locales viven en el SSD (`checkpoints/local` y `checkpoints/runs` son enlaces a
`/ruta/a/paravit-checkpoints/`): la partición `/home` es de solo 59 GB.

### Clúster VERODE (ULL) — entrenamiento
- **Login:** `ssh <usuario>@<nodo-login>` (el nodo de login lo da el servicio de cálculo de la universidad)
- **Nodos de cómputo:** verode[16-21] — hardware heterogéneo, solo verode21 es compatible con PyTorch 2.x
  - **verode16:** Tesla M2090 (2011, CC 2.0, 6 GB) — driver no activo + CC < 3.7 → incompatible
  - **verode18:** Tesla K40m (2013, CC 3.5, 11 GB) — CUDA 11.2 + CC < 3.7 → incompatible
  - **verode21:** Tesla V100-PCIE (2017, CC 7.0, 32 GB) — operativo
- **CUDA:** 12.0 como máximo (driver antiguo de verode21; condiciona la rueda de PyTorch, ver más abajo)
- **CPUs por nodo:** 16
- **RAM por nodo:** ~112 GB
- **Sistema de colas:** Slurm
- **Almacenamiento:** `~/` (NFS)

#### Configuración del clúster (hacer en cada sesión SSH)
```bash
module add slurm/client/<versión>   # ver `module avail slurm`; o añadir al ~/.bashrc
```

#### Entorno en el clúster
- **Miniconda:** instalado en `~/miniconda3`, `auto_activate_base=false` — solo para zstd
- **zstd:** instalado via conda (`~/miniconda3/bin/zstd`) — necesario para extraer el dataset
- **uv:** instalado en `~/.local/bin/uv`
- **Entorno Python:** `~/tfg-distributed-transformers/.venv` creado con `uv sync`
- **PyTorch:** `2.7.1+cu118` — instalado con cu118 para compatibilidad con el driver del clúster (CUDA 12.0 máx.)
  - `uv sync` instala cu13 por defecto → incompatible. Después de sync, ejecutar:
  ```bash
  uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118 --force-reinstall
  ```
  - `python -m pip` no está disponible en el venv del clúster → usar siempre `uv pip` en su lugar

#### Problemas conocidos del clúster
- `sbatch` falla con "I/O error writing script/environment to file" — bug de configuración de Slurm, no reparable por el usuario
- Alternativa: usar `tmux` + `srun` para jobs que sobrevivan a desconexiones SSH
- El login node no soporta instrucciones AVX2 → "Illegal instruction" al ejecutar Python con numpy/torch. Usar siempre nodo de cómputo (`srun`) para ejecutar código
- `srun` es el único mecanismo que funciona; ver sección de comandos

## Una máquina, un perfil

El proyecto se usa en cuatro sitios: el PC del autor (RTX 3060 Ti), Kaggle (2 × T4), VERODE (V100,
Slurm) y el equipo de quien se incorpora. Lo que cambia entre ellos (rutas de los datasets, carpeta
de checkpoints, `output.env`; `num_workers` solo si falta en la config) está en `configs/machines/<nombre>.yaml`, no en cada
config de experimento.

| Máquina | Perfil | Cómo se activa |
|---|---|---|
| PC del autor | `local.yaml` | automático por el nombre del host (patrón `hosts` del perfil) |
| VERODE | `verode.yaml` | automático por el host (`verode*`); si no, `export PARAVIT_MACHINE=verode` |
| Kaggle | `kaggle.yaml` | `--machine kaggle` o `PARAVIT_MACHINE=kaggle` (el host no es estable); solo fija `env`: el kernel de entrenamiento construye su propia config y no usa perfil |
| Equipo nuevo | copia de `example.yaml` | `PARAVIT_MACHINE=<nombre>` (los `*.local.yaml` no se commitean) |

Orden de selección: `--machine` > `PARAVIT_MACHINE` > `hosts` > ninguno (la config tal cual). El
primer comando en una máquina es `uv run paravit.py doctor [--config ...]`: comprueba Python,
torch/CUDA, GPUs (y si el predictor las conoce), AVX2 (el nodo de login de VERODE no lo tiene),
rutas y espacio para checkpoints. Detalle en la [guía de uso](guia_de_uso.md).

## Gestión de dependencias

### Local (uv)
```bash
uv sync                   # instalar entorno
uv run python ...         # ejecutar
uv add <paquete>          # añadir dependencia
```

### Clúster
El entorno `.venv` ya está creado. Si se reinstala desde cero:
```bash
cd ~/tfg-distributed-transformers
uv sync
# Después, reinstalar PyTorch con cu118 (cu13 por defecto no es compatible con el driver del clúster):
# OJO: usar uv pip, NO python -m pip (el módulo pip no está disponible en el venv del clúster)
uv pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cu118 --force-reinstall
```

Dependencias principales: `torch`, `timm`, `torchvision`, `torchinfo`, `tqdm`, `rasterio`, `pandas`, `pyarrow`, `pyyaml`, `matplotlib`, `nvidia-ml-py`, `streamlit`, `streamlit-option-menu`, `plotly`

## Lanzamiento en VERODE


```bash
# Smoke test local (1 GPU, usa DDPTrainer real — distributed=True siempre activo en train_ddp.py):
torchrun --nproc_per_node=1 scripts/train_ddp.py \
  --model vit_tiny_patch16_224 --epochs 1 \
  --config configs/train.yaml --trace simple
# → Val F1=0.4353, completado sin errores (verificado 20/05/26)
```

**En Verode — GPU real (NCCL, cuando haya 2 nodos operativos):**
Usar el sistema de colas (Slurm) como recomienda el cotutor. Sin `--gres` si la especificación gres falla.
`--launcher slurm` calcula el rendezvous `c10d` (primer nodo de `SLURM_JOB_NODELIST`) y deja el
mismo comando en todos los nodos, sin `--node_rank` ni `--master_addr` a mano
([`cluster/README.md`](../cluster/README.md)):
```bash
# Desde login node en tmux:
/opt/soft/slurm/<versión>/bin/srun --partition=batch \
  --nodes=2 --nodelist=verode16,verode21 \
  --ntasks-per-node=1 --cpus-per-task=8 --time=72:00:00 \
  bash -c '
    cd ~/tfg-distributed-transformers
    .venv/bin/python paravit.py train --strategy ddp --launcher slurm --n-gpus 1 \
      --config configs/train_ddp_verode.yaml --trace simple
  '
# Equivalente con la plantilla: srun ... env NO_SRUN=1 bash cluster/slurm/ddp_multinode.sbatch
```
Antes de `--launcher slurm` se lanzaba a mano `torchrun --nnodes=2 --node_rank=$SLURM_NODEID
--master_addr=verode16 ...` en cada nodo; sigue valiendo (`--launcher local`, por defecto) para los
nodos accesibles solo por SSH como en los tests CPU de abajo. La imagen Apptainer con torch cu118
(`cluster/apptainer/paravit.def`) evita reinstalar cu118 sobre el `.venv`.

**En Verode — test funcional CPU (gloo, nodos down en Slurm):**
verode16 y verode18 aparecen como `down*` en Slurm y no son asignables por el sistema de colas,
pero sí son accesibles via SSH directo. Para el test CPU se usa SSH en dos terminales tmux:
```bash
# Terminal 1 — SSH a verode16 (nodo 0, master):
ssh verode16
cd ~/tfg-distributed-transformers && git pull origin develop   # o la rama que se esté probando
.venv/bin/torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \
  --master_addr=verode16 --master_port=29500 \
  scripts/train_ddp.py --config configs/train_ddp_cpu_test.yaml --trace simple

# Terminal 2 — SSH a verode21 (nodo 1):
ssh verode21
cd ~/tfg-distributed-transformers
.venv/bin/torchrun --nnodes=2 --nproc_per_node=1 --node_rank=1 \
  --master_addr=verode16 --master_port=29500 \
  scripts/train_ddp.py --config configs/train_ddp_cpu_test.yaml --trace simple
```
Extremadamente lento (CPU vs V100 ~100x). Solo para confirmar que la comunicación
multi-nodo y la sincronización de gradientes funcionan antes de tener hardware homogéneo.

### DDP heterogéneo — verode21 (GPU) + verode16 (CPU)

```bash
# Primero hacer git pull en ambos nodos (rama develop o la que se esté probando):
# ssh verode21 && cd ~/tfg-distributed-transformers && git pull origin develop
# ssh verode16 && cd ~/tfg-distributed-transformers && git pull origin develop

# Terminal 1 — verode21 (V100, rank 0):
ssh verode21
cd ~/tfg-distributed-transformers
.venv/bin/torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \
  --master_addr=verode21 --master_port=29500 \
  scripts/train_heterogeneous_ddp.py \
  --config configs/train_heterogeneous_ddp.yaml \
  --trace simple --layers confusion batch-monitor --fn energy

# Terminal 2 — verode16 (CPU, rank 1):
ssh verode16
cd ~/tfg-distributed-transformers
.venv/bin/torchrun --nnodes=2 --nproc_per_node=1 --node_rank=1 \
  --master_addr=verode21 --master_port=29500 \
  scripts/train_heterogeneous_ddp.py \
  --config configs/train_heterogeneous_ddp.yaml \
  --trace simple --layers confusion batch-monitor --fn energy
```

**Cómo funciona:**
- `HeterogeneousDistributedSampler` da a rank 0 (GPU) ≈94% del dataset y a rank 1 (CPU) ≈6%, proporcionalmente a sus compute_weights (16:1)
- `HeterogeneousDDPTrainer` normaliza los gradientes por el batch global real: `loss = criterion_sum / global_batch_size` → gradiente matemáticamente correcto aunque los batch sizes sean distintos
- Solo rank 0 (GPU) escribe logs, CSVs y checkpoints
- Los artefactos van a `logs/verode/ddp_hetero/vit_base_patch16_224/`

### Acceso a GitHub desde el clúster (una sola vez)
El repo es público: para clonar y actualizar (`git fetch`/`pull`) no hace falta ninguna clave. Si hay
que **empujar** desde el clúster, no se ponga en él la clave SSH personal sin contraseña (cualquiera
con acceso a la cuenta del clúster podría usarla para entrar en todos los repos de su dueño). Use una
**deploy key** de un solo repo, con permiso de escritura solo si hace falta:
```bash
ssh-keygen -t ed25519 -C "deploy-verode" -f ~/.ssh/id_ed25519_deploy -N ""
cat ~/.ssh/id_ed25519_deploy.pub   # github.com → repo → Settings → Deploy keys (marcar escritura solo si empuja)
git remote set-url origin git@github.com:alerguezrojas/tfg-distributed-transformers.git
```
(con un `~/.ssh/config` que apunte `github.com` a esa clave con `IdentityFile`).

## Errores conocidos y soluciones

| Error | Causa | Solución |
|-------|-------|----------|
| `lr '<=' not supported between float and str` | `1e-4` en YAML se parsea como string | Usar `0.0001` en el YAML |
| `CUDA not available` en el clúster | `uv sync` instala torch cu13, incompatible con el driver del clúster (CUDA 12.0 máx.) | Reinstalar con `--index-url .../cu118` tras el sync |
| `Illegal instruction` en login node | Login node sin AVX2; numpy/torch usan AVX2 | Ejecutar siempre en nodo de cómputo via `srun` |
| `sbatch` I/O error | Bug de configuración de Slurm en VERODE | Usar `tmux` + `srun` |
| `CUDA out of memory` batch_size=64 (local) | ViT-B necesita ~11.5 GB para batch 64 | Usar batch_size=32 en local (4.95 GB) |
| `CUDA out of memory` en hooks | Tensores grandes copiados a RAM | Calcular en GPU con `.detach().float()`, solo `.item()` para el escalar |
| `FileNotFoundError` metadata.parquet | `configs/train.yaml` tiene rutas del SSD local | Usar `configs/train_cluster.yaml` en el clúster |
| `nvidia driver` no funciona con kernel 6.8 | Driver 470 incompatible | Actualizar a `nvidia-driver-580-open` |
| `[energy] GPU no disponible (pynvml no instalado)` en Verode | `uv sync` antes de añadir `nvidia-ml-py` al pyproject.toml | `uv sync` + reinstall torch cu118 |
| `srun --gres=gpu:1` falla en Verode | El recurso GPU se llama `gpu:tesla` en este clúster | Usar `--gres=gpu:tesla:1` |
| `libcudnn.so.9` en srun no-interactivo | `LD_LIBRARY_PATH` vacío en shells no-interactivos; cu13 instalado por `uv sync` | Reinstalar cu118: `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118 --force-reinstall` |
| `ZeroDivisionError` en cosine scheduler | `epochs ≤ warmup_epochs` → `T_max = 0` | `builder.py` usa `max(1, epochs - warmup_epochs)` |
| `Duplicate GPU detected: rank X and rank Y both on CUDA device` (NCCL) | NCCL exige 1 rank = 1 GPU física; no se pueden 2 procesos en la misma GPU | Usar 2 GPUs reales (Kaggle 2×T4) o gloo CPU. `train_ddp.py` mapea `cuda:(local_rank % device_count)` para multi-GPU real |
| `Cannot use ReduceOp.AVG with Gloo` | gloo no soporta AVG en all_reduce (sí NCCL) | `ddp_trainer.py` usa `ReduceOp.SUM` y divide por `world_size` |
| `git clone` pide usuario en Kaggle/CI | Se usó una URL de un repo privado | El repo es público: `git clone https://github.com/alerguezrojas/tfg-distributed-transformers.git`, sin token |
| El benchmark estimaba ~47× de más para un subset | `dataset_train` hardcodeado a 237871 | Corregido: lee el conteo real del metadata del config y escribe bloque `#sizes` |
| Run `--trace deep` invisible en el dashboard (0 epochs) | Regex posicional no casaba el orden de campos de la línea RESUMEN | Corregido: `_parse_deep` extrae cada campo por nombre |

## Comandos útiles

### Local
```bash
# Benchmark empírico (genera .log + .csv en logs/{env}/benchmark/)
uv run python scripts/benchmark.py --batch-sizes 16 32 --epochs 5
uv run python scripts/benchmark.py --model resnet50 --batch-sizes 32 64

# Test rápido single-GPU (1 epoch)
uv run python scripts/train_single_gpu.py --model vit_tiny_patch16_224 --epochs 1 --trace simple

# Entrenamiento completo con config v3
uv run python scripts/train_single_gpu.py --config configs/train_v3.yaml --trace simple --layers plot

# Smoke test DDP local (1 proceso, valida sin 2 GPUs)
torchrun --nproc_per_node=1 scripts/train_ddp.py \
  --model vit_tiny_patch16_224 --epochs 1 --config configs/train.yaml --trace simple

# Dashboard web (7 secciones)
uv run streamlit run src/web/app.py

# Ver log en tiempo real (ajusta la ruta al modelo concreto)
tail -f logs/local/single/vit_base_patch16_224/train_*.log   # logs/{env}/[{dataset}/]{mode}/{modelo}/
```

### Clúster VERODE
```bash
# Conectar
ssh <usuario>@<nodo-login>

# Cargar Slurm
module add slurm/client/<versión>

# Ver estado
sinfo -N
squeue -a

# Abrir sesión tmux (para que el job sobreviva a desconexiones)
tmux new-session -s training   # nueva sesión
tmux attach -t training        # reconectar a sesión existente
# Ctrl+B, D → desconectarse sin matar la sesión

# Entrar al nodo de cómputo (interactivo)
/opt/soft/slurm/<versión>/bin/srun --partition=batch --nodelist=verode21 --gres=gpu:tesla:1 --time=72:00:00 --pty bash

cd ~/tfg-distributed-transformers

# Verificar CUDA
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"

# Benchmark previo al entrenamiento (usar --config para que guarde en logs/verode/)
.venv/bin/python scripts/benchmark.py \
  --config configs/train_cluster_v3.yaml \
  --batch-sizes 32 64 128 --epochs 30 --nfs-factor 1.3

# Entrenamiento completo
.venv/bin/python scripts/train_single_gpu.py \
  --config configs/train_cluster_v3.yaml \
  --trace simple \
  --layers plot confusion batch-monitor \
  --fn energy

# Ver log en tiempo real
tail -f logs/verode/single/vit_base_patch16_224/train_*.log

# Al terminar: subir resultados desde una rama que salga de develop (nunca directo a main)
git switch -c chore/runs-verode
git add logs/verode/
git commit -m "chore: resultados de entrenamiento en Verode"
git push -u origin chore/runs-verode   # y PR a develop
```
