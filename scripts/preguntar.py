"""Pregúntale al asistente.

Uso: uv run --env-file .env python scripts/preguntar.py "tu pregunta"
"""

import sys

from rag_tienda.busqueda import MODO, buscar, crear_indice
from rag_tienda.datos import leer_documentos
from rag_tienda.embeddings import embeber_con_gemini
from rag_tienda.fragmentos import partir_todos
from rag_tienda.respuesta import generar_con_gemini, responder

if len(sys.argv) < 2:
    raise SystemExit('Escribe tu pregunta entre comillas: preguntar.py "¿...?"')

embeber = embeber_con_gemini()
generar = generar_con_gemini()
indice = crear_indice(partir_todos(leer_documentos()), embeber, MODO)
for pregunta in sys.argv[1:]:
    r = responder(pregunta, buscar(pregunta, indice, embeber, k=3), generar)
    print(f"\n{pregunta}\n  {r.respuesta}")
    for cita in r.citas:
        print(f"  fuente: {cita}")
