# Contribuir a ParaViT-Lab

Gracias por el interés en el proyecto. Esta guía resume cómo proponer un cambio; las reglas de
diseño completas están en [AGENTS.md](AGENTS.md). Se aceptan incidencias y *pull requests* en español
o en inglés.

## Antes de empezar

- **Un fallo:** abran una [incidencia](https://github.com/alerguezrojas/tfg-distributed-transformers/issues)
  con el comando ejecutado, lo que esperaban, lo que ocurrió y la salida de
  `uv run paravit.py doctor`.
- **Una idea o un cambio grande:** abran antes una incidencia para acordar el enfoque. El
  [roadmap](docs/roadmap.md) recoge lo que ya está previsto.
- **Una vulnerabilidad:** no abran una incidencia pública; sigan [SECURITY.md](SECURITY.md).

## Preparar el entorno

```bash
git clone https://github.com/alerguezrojas/tfg-distributed-transformers.git
cd tfg-distributed-transformers
uv sync
uvx pre-commit install --hook-type pre-commit --hook-type commit-msg
```

Para trabajar en la interfaz web, además, Node 24 y pnpm:

```bash
cd frontend
pnpm install --frozen-lockfile
```

[Primeros pasos](docs/primeros_pasos.md) recorre el proyecto con un entrenamiento pequeño.

## Hacer un cambio

1. Creen una rama desde `develop` (`feat/…`, `fix/…`, `docs/…`). `main` solo recibe versiones.
2. Añadan pruebas para la lógica nueva. Si arreglan un fallo, una que falle sin el arreglo.
3. Comprueben lo mismo que la integración continua:

   ```bash
   uv run ruff check src scripts tests
   uv run pytest -q                        # solo CPU; usa unos 4,5 GB de RAM
   cd frontend && pnpm typecheck && pnpm lint && pnpm test && pnpm build
   pnpm test:e2e                           # la web construida, en Google Chrome
   ```

4. Actualicen la documentación afectada y la sección *Unreleased* de [CHANGELOG.md](CHANGELOG.md).
5. Abran el *pull request* contra `develop` y completen la plantilla.

Los mensajes de commit siguen [Conventional Commits](https://www.conventionalcommits.org/es/v1.0.0/)
en español, por ejemplo `fix(web): la leyenda no tapa la curva`. Un control previo rechaza los
commits con líneas de atribución a herramientas de IA.

## Reglas que no se rompen

- **Un solo bucle de entrenamiento,** en `EpochController.fit()`. Un comportamiento transversal se
  añade como decorador.
- **`tests/integration/test_behaviour_golden.py` fija números exactos.** Si falla, el entrenamiento
  ha cambiado: se busca la causa, no se reescriben los valores.
- **El predictor no predice lo que no se puede contrastar.** Cada constante indica la medida de la
  que sale, y los datos de calibración no se usan para validar.
- **El formato de los registros es un contrato con la web.** Si cambia, cambian a la vez los
  lectores y sus pruebas.
- **Ni credenciales ni datos médicos en el repositorio.** De PANDA solo se publican métricas
  agregadas: ni imágenes, ni metadatos, ni identificadores.

## Guías por tipo de cambio

| Cambio | Guía |
|---|---|
| Añadir un dataset | [docs/datasets/README.md](docs/datasets/README.md) |
| Añadir un modelo | [docs/modelos/README.md](docs/modelos/README.md) |
| Cambiar la web | [docs/web_v2.md](docs/web_v2.md) e [idiomas](docs/web_idiomas.md) |
| Cambiar el predictor | [docs/performance_model.md](docs/performance_model.md) |
| Aportar medidas de otra GPU | [cluster/README.md](cluster/README.md), «Medidas del predictor» |

## Licencia

Al contribuir, aceptan que su aportación se distribuya bajo la [licencia GPLv3](LICENSE) del
proyecto.
