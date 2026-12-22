"""Muestra los 3 fragmentos que trae la búsqueda.

Uso: uv run --env-file .env python scripts/ver_busqueda.py "tu pregunta"
Sin pregunta, muestra los códigos y las que no tienen respuesta.
"""

import sys

from rag_tienda.busqueda import MODO, buscar, crear_indice
from rag_tienda.datos import leer_documentos, leer_preguntas
from rag_tienda.embeddings import embeber_con_gemini
from rag_tienda.fragmentos import partir_todos

embeber = embeber_con_gemini()
indice = crear_indice(partir_todos(leer_documentos()), embeber, MODO)
preguntas = sys.argv[1:] or [
    p.pregunta for p in leer_preguntas() if p.tipo in ("codigo", "sin_respuesta")
]
for pregunta in preguntas:
    print(f"\n{pregunta}")
    for r in buscar(pregunta, indice, embeber, k=3):
        print(f"  {r.puntaje:.3f}  {r.fragmento.id}")
