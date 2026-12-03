# Skills de terceros para Claude Code: revisión de seguridad y decisión

> Revisión del 03/12/2026, a petición del autor, de skills de diseño y de seguridad vistas en
> redes. Se descargaron en una carpeta aislada y se leyeron sus instrucciones y scripts **sin
> ejecutarlos**. Las versiones revisadas son las del commit indicado; una versión posterior puede
> cambiar lo que se dice aquí.

## Por qué hace falta revisarlas

Una skill son instrucciones que el agente sigue y, a veces, scripts que ejecuta. Instalarla en
`~/.claude/skills/` o como plugin cambia el comportamiento de Claude Code en todas las sesiones.
Los riesgos que se buscaron: saltarse confirmaciones del usuario, tocar la configuración (hooks,
permisos), descargar y ejecutar código, enviar datos por red, leer secretos o escribir fuera del
proyecto.

## Resultado

| Skill | Fuente y commit | Licencia | Riesgo | Encaje con la web v2 | Decisión |
|---|---|---|---|---|---|
| frontend-design | anthropics/skills `6e83444` | Apache-2.0 | Bajo: solo texto | 2/5: identidad visual y páginas "hero" | No hace falta: Impeccable la contiene |
| Impeccable | pbakaus/impeccable `afcd57f` | Apache-2.0 | Medio: su SKILL.md manda ejecutar en cada sesión un binario que, si falta, descarga de las *releases* de GitHub (verificado con sha256 del propio repo); `hooks on` y `live` (opcionales) tocan la configuración e inyectan un script | 5/5: tiene un modo **Operate** para herramientas que se escanean (tablas densas, color restringido, estados completos) y auditoría con puntuación | **Usar como texto** (guías `reference/`), sin ejecutar su motor |
| Hallmark | Nutlope/hallmark `04977e1` | MIT | Bajo-medio: hook y generación de imágenes con API externa solo si se piden | 3/5: orientada a webs nuevas; exige gráficas en SVG a mano, choca con ECharts | No por ahora |
| UI UX Pro Max | nextlevelbuilder/ui-ux-pro-max-skill `eceaaca` | MIT | Bajo: buscador en Python sobre CSV locales, sin red ni dependencias | 3/5: consulta de tipos de gráfica, accesibilidad y densidad | **Usar** como consulta (sin `--persist`) |
| Taste | Leonxlnx/taste-skill `952435f` | MIT | Medio-alto: su frontmatter instala un **hook Stop** automático que lanza Chrome sin pedirlo | 1/5: webs con fotografía, una sección por pantalla | **Descartada** |
| Hue | dominikmartn/hue `6bdb937` | MIT | Medio: escribe skills en `~/.claude/skills/` y ejecuta `npx --yes` | 1/5: copia la estética de una marca ajena | **Descartada** |
| differential-review | trailofbits/skills `149d7b2` | CC BY-SA 4.0 | Bajo | 3/5: revisión de seguridad de PR; patrones pensados para Solidity | Opcional, solapa con el agente revisor |
| insecure-defaults | ídem | CC BY-SA 4.0 | Bajo: solo agentes, sin red ni scripts | 4/5: secretos de respaldo, CORS, depuración, fail-open | **Usar** (guías como texto mientras no se instale) |
| supply-chain-risk-auditor | ídem | CC BY-SA 4.0 | Bajo-medio: consulta APIs públicas con la lista de dependencias; usa el token de `gh` solo contra api.github.com | 3/5: no lee `pnpm-lock.yaml` | Pasada puntual antes de una versión |
| static-analysis | ídem | CC BY-SA 4.0 | Medio: `git clone` de reglas de terceros; necesita semgrep y codeql | 2/5: CodeQL y SonarCloud ya están en la CI | No |
| sharp-edges | ídem | CC BY-SA 4.0 | Bajo: solo lectura | 3/5: diseño de APIs propensas al mal uso | **Usar** (guías como texto) |

Ninguna contiene instrucciones para saltarse permisos, exfiltrar datos o ejecutar código oculto.

## Cómo se usan en el proyecto

- **Sin instalar.** Instalar una skill modifica Claude Code y lo decide el autor (el control de
  permisos lo bloquea si lo intenta un agente). Mientras tanto, los agentes leen las guías
  revisadas como material de referencia y no ejecutan sus scripts.
- **Diseño de la web v2:** criterios del modo Operate de Impeccable (`mode-operate.md`,
  `operate.md`, `craft-floor.md`, `typeset.md`, `layout.md`, `colorize.md`, `distill.md`,
  `polish.md`, `harden.md`) y su auditoría (`audit.md`, `critique-rubric.md`: accesibilidad,
  rendimiento, temas, responsive y anti-patrones, de 0 a 4). La paleta de las gráficas sigue la
  guía de visualización de datos y está validada para daltonismo ([web_v2.md](../web_v2.md)).
- **Seguridad:** listas de `insecure-defaults` y `sharp-edges` para revisar `src/api/` y el
  frontend, además de `/security-review` (de Anthropic, ya incluido en Claude Code), CodeQL y
  SonarCloud en la CI.
- **Si se instalan más adelante:** desde el repositorio oficial y fijadas a un commit, sin activar
  `hooks on` ni `live` de Impeccable sin decidirlo antes. Si se copia texto de las de Trail of Bits
  al repositorio, la licencia CC BY-SA obliga a atribuir y a mantener la misma licencia.
