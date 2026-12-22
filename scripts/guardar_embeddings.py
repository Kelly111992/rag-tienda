"""Guarda los documentos ya convertidos en datos/embeddings_documentos.json.

Córrelo cada vez que cambies un documento; solo le pide a Gemini lo que cambió.
Uso: uv run --env-file .env python scripts/guardar_embeddings.py
"""

import json

from rag_tienda.busqueda import MODO, preparar_documento
from rag_tienda.datos import leer_documentos
from rag_tienda.embeddings import GUARDADOS, clave, embeber_con_gemini
from rag_tienda.fragmentos import partir_todos

embeber = embeber_con_gemini()
textos = [preparar_documento(f, MODO) for f in partir_todos(leer_documentos())]
GUARDADOS.write_text(json.dumps({clave(t): embeber(t) for t in textos}))
print(f"Guardados {len(textos)} fragmentos en {GUARDADOS.name}")
