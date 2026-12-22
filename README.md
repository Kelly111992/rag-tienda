# rag-tienda

RAG de estudio sobre los documentos de una tienda ficticia. Todo el contenido es inventado.

| Paso | Qué | Estado |
|---|---|---|
| 1 | Documentos y preguntas con respuesta correcta | Hecho |
| 2 | Partir por encabezado | Hecho |
| 3 | Embeddings y búsqueda por significado | Hecho |
| 4 | Responder con cita o "no lo sé" | Hecho |
| 5 | Contexto en cada fragmento | Hecho: se eligió título y sección |
| 6 | Búsqueda híbrida | Hecho: medida y no adoptada por ahora |
| 7 | Rerank | En pausa: medido, falta decidir si se queda |
| 8 | Evaluación final y comparación | Pendiente |

## Punto de partida (22-dic-2026)

RAG básico, `gemini-embedding-2` y `gemini-3.5-flash-lite`, 3 fragmentos por pregunta. Cada mejora se compara contra esto.

| Medida | Básicas | Difíciles | Total |
|---|---|---|---|
| Búsqueda, recall@1 | 76% | 50% | 64% |
| Búsqueda, recall@3 | 100% | 81% | 91% |
| Respuestas correctas | 25 de 25 | 16 de 20 | 41 de 45 |

MRR: 0.807. Fallan P26, P28, P34 y P41, las mismas que no traen el fragmento correcto entre los primeros 3.

## Paso 5: contexto en cada fragmento

| Texto que se busca | recall@1 | recall@3 | MRR |
|---|---|---|---|
| Solo el fragmento | 64% | 91% | 0.807 |
| **Título y sección + fragmento** (elegido) | 92% | 100% | 0.987 |
| Frase escrita por Gemini + fragmento | 87% | 100% | 0.962 |

El máximo posible de recall@1 es 95%: 4 preguntas necesitan dos fragmentos.

## Paso 6: búsqueda híbrida

Examen ampliado a 52 preguntas (46 con respuesta), por eso no se compara directo con las tablas de arriba.

| Búsqueda | recall@1 | recall@3 | MRR |
|---|---|---|---|
| **Significado** (se queda) | 91% | 98% | 0.970 |
| Palabras (BM25) | 61% | 70% | 0.680 |
| Híbrida con RRF | 72% | 93% | 0.845 |
| Significado + palabras solo para códigos | 91% | 96% | 0.963 |

Respuestas correctas: 50 de 52. P51 falla por búsqueda (lugar 9). P52 falla por respuesta: el fragmento
correcto llegó en primer lugar y Gemini dijo que no lo sabía.

## Paso 7: rerank (en pausa)

Gemini lee la pregunta con 20 candidatos y los reordena. Aún no está conectado al chat.

| Búsqueda | Examen: primer lugar | Nuevas: primer lugar |
|---|---|---|
| Sin rerank | 91% | 80% |
| Con rerank | 93% | 100% |

| Respuestas correctas | Examen (52) | Nuevas (24) |
|---|---|---|
| Regla anterior, sin rerank | 50 | 18 |
| Regla nueva, sin rerank | 48 | 21 |
| Regla nueva, con rerank | 48 | 22 |

La regla nueva dice que una política general aplica a cualquier modelo. Arregla preguntas nuevas, pero el examen
bajó de 50 a 48 (P40, P48 y P49 fallan y antes no). Falta repetir las dudosas para saber si fue la regla o la suerte.

## Pruebas automáticas

GitHub corre `mypy` y `pytest` en cada cambio (`.github/workflows/pruebas.yml`). No usa la llave de Gemini.

## Archivos

- `datos/documentos/`: 18 documentos, 72 secciones.
- `datos/preguntas.jsonl`: 52 preguntas (25 básicas y 27 difíciles); cada una dice en qué documento y sección está la respuesta.
- `src/rag_tienda/datos.py`: lee los datos y revisa su forma.
- `src/rag_tienda/fragmentos.py`: parte los documentos por encabezado.
- `scripts/comparar_cortes.py`: compara contra cortar cada N caracteres.
- `scripts/guardar_llave.sh`: guarda tu llave de AI Studio en `.env`.
- `scripts/evaluar_busqueda.py`: mide la búsqueda (recall@k y MRR).
- `scripts/ver_busqueda.py`: muestra qué fragmentos trae una pregunta.
- `src/rag_tienda/respuesta.py`: Gemini contesta con cita o dice "no lo sé".
- `scripts/evaluar_respuestas.py`: contesta y califica el examen.
- `src/rag_tienda/contexto.py`, `scripts/generar_contextos.py`, `datos/contextos.json`: la frase de contexto de Gemini.
- `scripts/comparar_modos.py`: compara las tres formas del paso 5.
- `src/rag_tienda/hibrida.py`: BM25 y la combinación RRF.
- `scripts/comparar_busquedas.py`: compara las cuatro búsquedas del paso 6.
- `datos/preguntas_nuevas.jsonl`: 24 preguntas aparte del examen (20 con respuesta y 4 trampas).
- `src/rag_tienda/rerank.py`, `scripts/comparar_rerank.py`: el rerank y su medición.
- `src/rag_tienda/api.py`, `scripts/api.py` y `chat.html`: la API y el chat en http://localhost:8010, con documentación en `/docs`. Se enciende con `uv run --env-file .env python scripts/api.py`.
- `scripts/preguntar.py`: hazle una pregunta.
- `Dockerfile` y `.dockerignore`: el paquete de la API. Se construye con `docker build -t rag-tienda:local .` y se enciende con `docker run --rm -p 127.0.0.1:8011:8080 --env-file .env rag-tienda:local`.
- `scripts/guardar_embeddings.py`: córrelo si cambias un documento; actualiza `datos/embeddings_documentos.json`, que va dentro del paquete.

Pruebas: `uv run pytest`
