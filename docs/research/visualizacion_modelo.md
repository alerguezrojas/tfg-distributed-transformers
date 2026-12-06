# Visualización del modelo por dentro: referencias, librerías y propuesta

Fecha de consulta de todas las fuentes y de las mediciones: 05/12/2026. Navegador de las pruebas: Chrome 158.0.8127.36 con Playwright (ventana de 1440 x 900).

Convención: "Fuente dice" es lo comprobado en la página, el repositorio o el paquete citados. "Observado" es lo visto en una captura propia. "Interpretación" es lo que el proyecto deduce o propone. Lo que no se pudo comprobar se marca como **no verificado**.

Condición de partida del autor: todo elemento visual debe aportar información. Por eso cada referencia se clasifica en útil o decorativa, y cada idea final dice qué pregunta responde y con qué datos reales.

## 1. Alcance y límites

- Se visitaron unas 25 páginas con capturas a varias alturas de scroll (las capturas viven fuera del repositorio, en la carpeta temporal de la sesión; no se suben).
- **Godly** (godly.website) no respondió en dos intentos (tiempo de espera agotado). Se consultó **recent.design**, que se identifica como "Recent" y muestra la misma clase de galería curada ("A daily curation of exceptional design, websites and tools"). Que Recent sea el nuevo nombre de Godly lo dice un listado de terceros (UI/UX Showcase) y **no se pudo confirmar en una fuente primaria**.
- **CNN Explainer** cargó de forma incompleta en el navegador automatizado y no hay captura útil; solo hay datos de su artículo y su repositorio.
- **ViT-Explainer** (arXiv 2604.02182) se cita por su artículo; su demo pública solo mostró una pantalla de un estudio con usuarios ("The assigned condition is missing or invalid"), así que no se pudo ver. No se afirma nada de su interfaz más allá del resumen del artículo.
- De Spline y de Rive no se pudo verificar la parte de producto (planes, editor); solo lo que contienen los paquetes de npm.
- El soporte de las animaciones CSS ligadas al scroll en Firefox y Safari **no se verificó**; solo se sabe que Chrome 158 las ejecuta por la documentación de MDN, no por una prueba propia.

## 2. Referencias de visualización de redes

| Referencia | Qué enseña y técnica (fuente / observado) | Útil frente a decorativo | Idea con nuestros datos |
|---|---|---|---|
| [LLM Visualization](https://bbycroft.net/llm) (repositorio `bbycroft/llm-viz`, MIT; consultado 05/12/2026) | Observado: columna izquierda con capítulos y texto, derecha escena 3D del modelo (nano-gpt, 85 584 parámetros) que se anima al avanzar con Espacio o "Continue"; al pasar el cursor por una celda muestra la operación con números reales (`dot(...) = -0.26`). Cambia entre nano-gpt, GPT-2 y GPT-3 con las mismas tarjetas. | Muy útil: el texto manda y la escena obedece; cada número de la escena se puede inspeccionar. Lo 3D en sí es costoso y para un ViT-B (12 bloques) no hace falta. | Copiar el patrón "texto a un lado, escena fija al otro, cada paso destaca una parte" con una escena 2D de nuestra arquitectura real (datos de `arch_spec`). Copiar también el tooltip con el valor exacto. |
| [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) (Cho et al., CHI 2026; v1 en IEEE VIS 2024, [arXiv 2408.04619](https://arxiv.org/abs/2408.04619); repositorio MIT; consultado 05/12/2026) | Observado: diagrama de flujo con bandas (Q, K, V) entre embeddings y salida, una sola cabeza ampliada con el selector "Head 1 of 12", el resto de bloques colapsado ("11 more identical Transformer Blocks"), y un panel de explicación por pasos (1/20). Al hacer scroll baja a texto con las fórmulas y las matrices con sus formas, por ejemplo (768, 2304). | Muy útil: colapsar lo repetido y mostrar una unidad con sus dimensiones reales. Las bandas animadas son útiles porque siguen las conexiones reales. | La misma jerarquía: un bloque desplegado (patch embedding, 12 bloques, 12 cabezas, 768 de dimensión) y "11 más iguales" plegados, con las formas de tensor del modelo cargado. |
| [CNN Explainer](https://poloclub.github.io/cnn-explainer/) (Wang et al., [arXiv 2004.15004](https://arxiv.org/abs/2004.15004), IEEE VIS 2020; repositorio MIT; sin captura) | Fuente dice (artículo): visualización interactiva de una CNN en el navegador, con vista general y detalle de cada operación. | Útil como precedente de "vista general y detalle", sin más datos propios. | Ya cubierto por Transformer Explainer; no añade. |
| [Netron](https://netron.app) (repositorio `lutzroeder/netron`, MIT; consultado 05/12/2026) | Observado: grafo vertical de nodos coloreados por tipo (Conv, BatchNormalization, Relu, Add) con los pesos y sus formas dentro del nodo (`W (64x3x7x7)`) y las formas de tensor sobre las aristas (`Nx3x224x224`). Zoom y panel lateral. | Muy útil: cada nodo es información verificable (forma, tipo, parámetros). Pesado para 12 bloques iguales: Transformer Explainer lo resuelve mejor. | Etiquetar las aristas de nuestra figura con la forma del tensor (`B x 1025 x 768` si el modelo tiene 1024 tokens más el CLS; comprobar con el modelo real) y el nodo con sus parámetros por grupo. |
| [Embedding Projector](https://projector.tensorflow.org) (Smilkov et al., [arXiv 1611.05469](https://arxiv.org/abs/1611.05469), NIPS 2016 Workshop) | Observado: nube 3D de 10 000 puntos con PCA, UMAP y t-SNE intercambiables, búsqueda por etiqueta, color por metadato y "Total variance described: 8.5%". | Útil: el porcentaje de varianza explicada avisa de cuánto de la nube es real. El 3D giratorio es secundario; 2D basta. | Embeddings por época de nuestras muestras, coloreados por clase ISUP, con la varianza explicada visible. |
| [Activation Atlas](https://distill.pub/2019/activation-atlas/) (Carter et al., Distill, 06/03/2019, DOI 10.23915/distill.00015) | Observado: mosaico enorme de imágenes de características, con selector de capa a la izquierda (`mixed3a` ... `mixed5a`), minimapa con zoom y tooltip con las clases que más influye. Fuente dice: depende de la distribución de imágenes con que se muestrean las activaciones (un millón de imágenes de ImageNet en su caso). | Útil como interfaz (capa a la izquierda, zoom y tooltip). La imagen "feature visualization" necesita optimización por neurona que **no registramos**. | Tomar solo el selector de capa lateral con una miniatura por capa. No se puede replicar el contenido. |
| [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/) (Olah et al., Distill, 06/03/2018, DOI 10.23915/distill.00010) | Observado: selector de imagen de entrada arriba, un cuadrado naranja sobre la imagen que se arrastra y barras con las activaciones más fuertes de ese punto. | Útil: ligar un punto de la imagen con lo que activa. | Ligar un mosaico de PANDA con su Grad-CAM: pasar el cursor por una tesela y ver su valor de Grad-CAM. |
| [Transformer Circuits Thread](https://transformer-circuits.pub) | Observado: índice cronológico de artículos de texto con figuras interactivas puntuales. | Referencia de rigor editorial, no de interfaz de producto. | Ninguna directa. |
| [Neuronpedia](https://www.neuronpedia.org) (consultado 05/12/2026) | Observado: portal con tarjetas de herramientas (Jacobian Lens, Circuit Tracer, Gemma Scope 2) y capturas de cada una. | Referencia de ordenar muchas herramientas por pregunta; el contenido es de modelos de lenguaje. | Ninguna directa. |
| [AttentionViz](https://catherinesyeh.github.io/attention-viz/) (Yeh et al., [arXiv 2305.03210](https://arxiv.org/abs/2305.03210), 2023; repositorio MIT) | Observado (demo con BERT): nube t-SNE de vectores query y key con selectores de capa y cabeza ("view all"), color por posición normalizada y búsqueda de token. Fuente dice: embebe query y key en un espacio conjunto para ver patrones globales en lenguaje y en visión. | Útil: ver todas las cabezas a la vez. | Una vista que compare todas las cabezas de un vistazo, aunque con entropía (lo que sí registramos) en vez de vectores. |
| [Attention Visualization (Hugging Face Space)](https://huggingface.co/spaces/webml-community/attention-visualization) (Xenova, enero de 2025; código en `huggingface/transformers.js-examples`, Apache-2.0) | Fuente dice (publicación del autor): "Vision Transformer Explorer", explora mapas de autoatención de ViT en el navegador con transformers.js. Observado: escena 3D oscura con una foto que atraviesa una pila de capas; no se pudo ver el resto de estados. | Interesante como idea (imagen atravesando las capas); sin comprobar qué muestra por cabeza. | Ver idea 2. |
| [ViT Attention Explorer](https://github.com/ItsMacto/ViT-Visualization) (consultado solo por un espejo; no abierto en su origen) | Fuente dice (descripción del repositorio): subir imagen, elegir capa y cabeza, vista global de attention rollout, clic en un parche para ver quién le atiende. | Útil como catálogo de funciones. **No verificado en su origen.** | Elegir capa y cabeza en el Grad-CAM, si algún día se guardan mapas de atención (hoy solo se guarda la entropía). |
| [BertViz](https://github.com/jessevig/bertviz) (Apache-2.0) y [Probing ViTs](https://keras.io/examples/vision/probing_vits/) (Keras) | Referencias clásicas de atención por cabeza y de rollout; ya analizadas en `herramientas_comparables.md`. No se capturaron. | Ver ese documento. | Ver ese documento. |

## 3. Referencias de scrollytelling de producto

Observado salvo indicación. El objetivo es el lenguaje de animación, no copiar la estética.

| Sitio | Qué hace | Útil frente a decorativo | Qué aprender |
|---|---|---|---|
| [Linear](https://linear.app) | Secciones oscuras con titular a la izquierda y descripción a la derecha; la maqueta del producto aparece con gráficas reales (calendario de proyectos, "Cycle time by agent", diff de código) que van apareciendo al hacer scroll (observado en las capturas; la animación exacta no se analizó). | Útil: la maqueta es una pantalla real del producto con datos plausibles, no un adorno. | Cada sección enseña una pantalla de datos, no una ilustración. |
| [Apple AirPods Pro 3](https://www.apple.com/airpods-pro/) | Secciones a pantalla completa con titular enorme y un visual por tema; lista de características con botones "+" (que se despliegan, se supone; no se pulsó). | Útil: el despliegue por botón da detalle bajo demanda. El visual de ondas de color es decoración pura. | Detalle bajo demanda y una frase corta por pantalla. |
| [Stripe](https://stripe.com) | Observado: mosaico de maquetas (tarjeta, mapa de puntos, tabla de cuentas). Un contador vivo en la cabecera ("PIB mundial procesado desde Stripe: 1,76133667 %"). | Mixto: la tabla de cuentas y el contador informan; el degradado de color y la tarjeta son decoración. | Un número que cambia en vivo transmite "esto está funcionando ahora"; encaja con el modo en directo. |
| [Vercel](https://vercel.com) | Tarjetas con ilustraciones animadas (pila de ventanas para "Sandbox"). | Mayormente decorativo. | Poco. |
| [Raycast](https://www.raycast.com) | Hero con barra de iconos que cambia el contenido de la escena; secciones que se iluminan según se hace scroll (texto que pasa de atenuado a pleno). | Útil: el texto que se resalta marca "dónde estoy" en la narración. | Resaltar el paso activo y atenuar el resto. |
| [Resend](https://resend.com) | Selector de lenguaje con el código cambiante debajo. | Útil: un control cambia el contenido real. | Selector de capa que cambia el panel de datos. |
| [Arc / Dia](https://arc.net) | Pestañas fijas sobre el contenido ("Spaces, Themes, Folders...") y bloques alternos imagen-texto. | Útil como navegación. | Barra de pestañas fija por sección. |
| [Lusion](https://lusion.co) | Piezas 3D renderizadas a pantalla completa. | Decorativo (portafolio de estudio). | Nada para datos. |
| [Framer Marketplace, plantillas](https://www.framer.com/marketplace/templates/) | Catálogo de plantillas por categoría (Software, Fintech, SaaS...). | Referencia de variedad; son sitios de marketing. | Nada directo. |
| [Recent](https://recent.design) | Galería curada con filtros Web, Interface, Motion... | Fuente de inspiración, no de datos. | Buscar en la categoría "Interface" y "Motion". |
| Apple MacBook Pro | Captura tomada con demasiado salto de scroll (llegó al pie); no se analiza. | | |

Interpretación común: lo que separa lo bueno de lo decorativo es que **el scroll (o un control) cambia una variable real** (capa, época, cabeza) y el visual refleja un dato; los visuales que solo se mueven no informan. Y siempre hay que poder pararlo: respetar `prefers-reduced-motion`.

## 4. Librerías

Licencia comprobada en el paquete de npm (campo `license`) y en el repositorio con la API de GitHub el 05/12/2026, salvo GSAP, cuya licencia se comprobó en su página oficial. Tamaño: **medido por nosotros** con esbuild (minificado, y gzip entre paréntesis) importando solo lo típico; no incluye React (React 19 más ReactDOM miden 217 KB, 67 KB en gzip). CSP del proyecto (`src/api/app.py`): `script-src 'self'` más hashes, `img-src 'self' data:`, sin `worker-src` ni `wasm-unsafe-eval`. Se probó en Chrome qué permite esa política exacta: WebGL2 sí; `new Function`/`eval` no; compilar WebAssembly no; workers del mismo origen sí; workers desde `blob:` no; imágenes desde `blob:` no; `createImageBitmap` sí.

| Librería (versión) | Licencia | React 19 | Peso medido | CSP del proyecto | Accesibilidad y movimiento reducido | Para qué sirve aquí |
|---|---|---|---|---|---|---|
| GSAP 3.15.1 + ScrollTrigger | "Standard no charge license" de GreenSock/Webflow, gratis también comercial e incluidos los plugins; **no es de código abierto** y prohíbe usarlo en herramientas que compitan con el constructor de animaciones de Webflow ([licencia](https://gsap.com/standard-license/)) | Independiente de framework; hook `useGSAP` **no verificado en esta sesión** | 70 KB (27 KB) núcleo; 114 KB (45 KB) con ScrollTrigger | Sin `eval` ni `new Function` en los ficheros de `dist` (comprobado con búsqueda de texto) | `gsap.matchMedia()` con `(prefers-reduced-motion: reduce)` (fuente: su documentación) | Escenas fijadas con scrub por scroll (pin) y líneas de tiempo. Es el estándar para scrollytelling. |
| Motion 15.0.1 (antes framer-motion) | MIT | Peer `react ^18 \|\| ^19` | `animate` solo: 80 KB (30 KB); `motion/react` con `LazyMotion`: 104 KB (39 KB); completo con `useScroll`: 170 KB (60 KB) | No se comprobó con búsqueda de texto | `MotionConfig reducedMotion="user"` quita transformaciones y deja opacidad y color (fuente: su documentación) | Transiciones de entrada, layout animado y `useScroll` para ligar el scroll a valores. |
| Lenis 1.3.30 | MIT | Paquete `lenis/react`; peer `react >=17` | 21 KB (6 KB) | Sin `eval` | `respectReducedMotion` activo por defecto: sin suavizado si el usuario lo pide (fuente: su README); usa scroll nativo | Scroll suave. Interpretación: **no recomendable** en un panel de datos; secuestra la sensación de scroll sin informar. |
| three.js 0.187.0 | MIT | No aplica | Escena básica: 521 KB (130 KB) | WebGL2 sí (probado); sin `eval`. Texturas desde `blob:` fallarían con `img-src` actual; usar `fetch` más `createImageBitmap` | Hay que añadir descripción alternativa y respetar el movimiento a mano | Solo si se aprueba una escena 3D (ver idea 5). |
| @react-three/fiber 9.8.2 + drei 10.7.9 | MIT | fiber: peer `react >=19 <19.4` (el proyecto usa 19.3.1, dentro); drei: peer `react ^19` | `Canvas` de fiber: 927 KB (249 KB), sin contar drei | Como three | Como three | Componer escenas three en JSX. |
| Theatre.js 0.7.2 | `@theatre/core` Apache-2.0; `@theatre/studio` AGPL-3.0-only | Sin peer de React en el núcleo | Núcleo: 104 KB (34 KB) | No se comprobó | No se comprobó | Editor visual de animaciones. Último cambio del repositorio: 14/08/2024, por lo que parece poco mantenido. No aporta aquí. |
| D3 7.9.2 | ISC | No aplica (solo cálculo) | `d3-scale` + `d3-shape` + `d3-scale-chromatic`: 42 KB (16 KB) | Sin problemas | No dibuja nada solo | Escalas, interpoladores de color y generadores de línea para dibujar con SVG o canvas propios. |
| visx 4.0.0 | MIT | Peer `react ^18 \|\| ^19` | scale + shape + group: 52 KB (19 KB) | Sin problemas | SVG accesible por diseño del lector | Gráficas SVG en React; solapa con D3 y ECharts. |
| ECharts 6.1.0 (ya presente) | Apache-2.0 | No aplica (se usa por envoltorio propio) | Entero: 1141 KB (386 KB); con importaciones por módulos baja | Ya funciona con la CSP actual | `aria` propio de ECharts **no verificado** | Mapas de calor, líneas y dispersión que ya existen. |
| echarts-gl 2.1.0 | MIT | Peer `echarts ^5.1.2 \|\| ^6` | No medido (7 MB desempaquetado) | WebGL2 sí | No verificado | Dispersión 3D de embeddings; solo si se quiere 3D. |
| deck.gl 9.4.2 | MIT | Peer `react >=16.3` | No medido (6,5 MB desempaquetado) | No verificado | No verificado | Millones de puntos; sobredimensionado para nuestros datos. |
| regl 2.1.1 | MIT | No aplica | 120 KB (40 KB) | WebGL; sin `eval` | Manual | Mapa de calor propio a muy gran escala; ECharts basta para el tamaño actual. |
| PixiJS 8.23.0 + @pixi/react 9.0.0 | MIT | `@pixi/react` peer `react >=19` | `Application` + `Sprite`: 532 KB (153 KB) | **Usa `new Function`** (5 apariciones en `dist`); el paquete ofrece una variante `unsafe-eval` en su `package.json` para la CSP estricta, sin comprobar su uso real | Manual | 2D acelerado; sobredimensionado. |
| Rive (`@rive-app/react-canvas` 4.42.0) | Runtime MIT; editor y planes **no verificados** | Peer incluye `react ^19` | 401 KB (103 KB) sin el `.wasm` | **No funciona tal cual**: por defecto el runtime carga el `.wasm` desde unpkg y jsDelivr (visto en el código) y nuestra CSP bloquea compilar WebAssembly (probado). Habría que alojarlo en local y añadir `'wasm-unsafe-eval'` | Manual | Animaciones diseñadas a mano en su editor; no se alimentan de nuestros datos. Descartada. |
| Spline (`@splinetool/react-spline` 4.2.0, runtime 2.0.229) | Campo de licencia de npm vacío (propietario, **no verificado**) | Peer `react *` | Runtime 36 MB desempaquetado; no medido | **No verificado**; escenas creadas en un editor en la nube | Manual | Escenas 3D de diseño; no se alimentan de datos. Descartada. |
| CSS nativo: `animation-timeline: scroll()` / `view()` | Estándar web | No aplica | 0 KB | Sin JS, compatible con la CSP | Se puede envolver en `@media (prefers-reduced-motion: no-preference)` | Animaciones ligadas al scroll sin librería. Soporte fuera de Chrome **no verificado**. |
| Intersection Observer (nativo) | Estándar web | No aplica | 0 KB | Compatible | Compatible | Marcar el paso activo del recorrido. |

### Combinación mínima recomendada (interpretación)

1. **ECharts, ya presente**, para todo lo que sean gráficas de datos (mapas de calor, líneas, dispersión de embeddings en 2D).
2. **D3 por módulos** (`d3-scale`, `d3-interpolate`, `d3-scale-chromatic`, `d3-shape`; unos 16 KB en gzip) para escalas de color perceptuales y trazados propios (por ejemplo, las conexiones del diagrama de arquitectura).
3. **Motion con `LazyMotion`** (unos 39 KB en gzip) para transiciones y ligar valores al scroll, con `MotionConfig reducedMotion="user"` activado globalmente.
4. **Intersection Observer más CSS** para el recorrido guiado (paso activo, escena fija con `position: sticky`). Esto da el efecto de "texto a un lado, escena fija al otro" de LLM Visualization sin GSAP.

Solo se añadiría **GSAP con ScrollTrigger** (unos 45 KB en gzip) si hace falta fijar una escena y reproducir una línea de tiempo con scrub exacto; su licencia es gratuita, pero no de código abierto, lo que conviene que decida el autor si hay publicación. **three.js** solo con una idea 3D aprobada y cargado en un trozo (`chunk`) aparte. Se descartan Lenis, Spline, Rive, Theatre.js, PixiJS y deck.gl por no aportar información o por chocar con la CSP.

## 5. Propuesta: ideas ordenadas por utilidad

Los datos son los que el entrenamiento ya registra según el encargo. Antes de implementar hay que comprobar la granularidad exacta en `docs/eventos.md` y en los ficheros de `logs/`.

### Idea 1. Columna de arquitectura con salud por capa y en el tiempo (la más útil)

- **Qué es:** una columna vertical con la arquitectura real (patch embedding, 12 bloques con sus cabezas, norma final, cabeza de clasificación). Cada fila lleva las métricas de la capa: RMS de activaciones, norma de gradiente, norma de pesos, ratio actualización/peso y fracción de activaciones muertas, como pequeñas gráficas o color. Un control de tiempo (arrastrar) o el modo en directo (la columna nueva entra por la derecha cada pocos lotes). Las alertas de gradientes que explotan o desaparecen marcan la fila.
- **Datos:** especificación de la arquitectura, métricas por capa cada pocos lotes, alertas.
- **Pregunta:** ¿en qué capa y en qué momento se rompe o se atasca el entrenamiento?
- **Inspiración:** Netron (nodo con datos), Transformer Explainer (bloque desplegado y "11 iguales" plegados), Activation Atlas (selector de capa lateral), Linear (la gráfica es un dato real).
- **Nota:** la página ya tiene mapas de calor por capa y tiempo; la mejora es alinearlos con la columna de arquitectura y añadir el modo vivo.

### Idea 2. Recorrido de una muestra de validación, de la entrada a la predicción

- **Qué es:** vista con scroll en la que se fija a un lado el mosaico de 16 teselas y al otro van cambiando los pasos: la entrada, el Grad-CAM superpuesto, las probabilidades por clase (ISUP 0 a 5) y la etiqueta real. Un control de época permite ver cómo cambia el Grad-CAM de esa muestra al avanzar el entrenamiento.
- **Datos:** Grad-CAM de 16 muestras de validación por época, probabilidades por muestra, etiqueta.
- **Pregunta:** ¿en qué zonas se fija el modelo para decidir y se vuelve más concreto con las épocas?
- **Inspiración:** LLM Visualization (guion con la escena fija), Building Blocks (cursor sobre la imagen con valor exacto).
- **Límite:** no se guarda la trayectoria por capa de una muestra, así que **no** se puede mostrar cómo cambia su representación a través de las capas.

### Idea 3. Cuadrícula de cabezas de atención (12 x 12)

- **Qué es:** una cuadrícula de capas por cabezas con la entropía de atención de cada cabeza (color) y, al pulsar, su evolución en el tiempo. Una línea de referencia marca el máximo teórico (el logaritmo natural del número de tokens), de modo que se vea de un vistazo qué cabezas son difusas (cerca del máximo) y cuáles se han concentrado en uno o pocos tokens (cerca de cero).
- **Datos:** entropía de atención por cabeza en el tiempo, para el modelo concreto (ViT-B/16: 12 capas y 12 cabezas).
- **Pregunta:** ¿hay cabezas colapsadas o inútiles?
- **Inspiración:** AttentionViz (todas las cabezas a la vez), Transformer Explainer (selector "Head x of 12").
- **Límite:** sin mapas de atención por cabeza no se puede enseñar hacia dónde mira cada una, solo cuánto se concentra.

### Idea 4. Espacio de embeddings por época

- **Qué es:** proyección en 2D (PCA, o UMAP si se calcula en el servidor) de los embeddings de validación, con color por clase ISUP y marca de acierto o fallo; selector de época con transición entre ellas; porcentaje de varianza explicada visible.
- **Datos:** embeddings por época, etiqueta y probabilidades por muestra.
- **Pregunta:** ¿se van separando las clases con las épocas y qué muestras quedan en la frontera?
- **Inspiración:** Embedding Projector (varianza explicada), AttentionViz.
- **Riesgo técnico (interpretación):** para que la transición entre épocas sea comparable, hay que ajustar una única proyección (por ejemplo, con la última época) y aplicarla a todas; si no, los puntos se mueven por la proyección y no por el modelo.

### Idea 5. Distribuciones de pesos y gradientes por capa (cresta de montañas)

- **Qué es:** un histograma por capa apilado en vertical ("ridgeline"), con control de tiempo, para ver cómo se desplazan o engordan las colas.
- **Datos:** histogramas de pesos y gradientes.
- **Pregunta:** ¿hay capas cuyo gradiente tiene colas anormales o cuyos pesos se desplazan?
- **Inspiración:** los histogramas por capa de TensorBoard (ya analizados en `herramientas_comparables.md`); es la menos novedosa y la que menos pregunta nueva responde que la idea 1.
- **Sobre lo 3D:** ninguna idea necesita three.js. Una escena 3D como la de LLM Visualization solo se justificaría con datos por capa de una muestra que hoy no se guardan.

## 6. Qué haría falta decidir

1. Si se acepta GSAP (licencia propia gratuita) o se queda con Motion y CSS (código abierto).
2. Si interesa registrar a futuro mapas de atención por cabeza o activaciones por capa de unas pocas muestras fijas: sin eso, las ideas 2 y 3 se quedan cortas.
3. Si se amplía la CSP (`wasm-unsafe-eval`, `worker-src`, `blob:`): ninguna de las ideas propuestas lo necesita, por lo que se recomienda no tocarla.

## Fuentes

- Artículos y repositorios: [arXiv 2408.04619](https://arxiv.org/abs/2408.04619), [arXiv 2004.15004](https://arxiv.org/abs/2004.15004), [arXiv 1611.05469](https://arxiv.org/abs/1611.05469), [arXiv 2305.03210](https://arxiv.org/abs/2305.03210), [arXiv 2604.02182](https://arxiv.org/abs/2604.02182), [Distill Activation Atlas](https://distill.pub/2019/activation-atlas/), [Distill Building Blocks](https://distill.pub/2018/building-blocks/), [publicación de Xenova](https://huggingface.co/posts/Xenova/481580539559527).
- Librerías: [licencia de GSAP](https://gsap.com/standard-license/), [GSAP matchMedia](https://gsap.com/docs/v3/GSAP/gsap.matchMedia()/), [Motion y accesibilidad](https://motion.dev/docs/react-accessibility), [Lenis](https://github.com/darkroomengineering/lenis), [MDN sobre animaciones ligadas al scroll](https://developer.mozilla.org/en-US/docs/Web/CSS/CSS_scroll-driven_animations), [documentación de Rive para web](https://rive.app/docs/runtimes/web/web-js), y el registro de npm y la API de GitHub para versiones, licencias y fechas.
