"""Enciende la API y el chat: http://localhost:8010 (documentación en /docs)

Uso: uv run --env-file .env python scripts/api.py   (Ctrl+C para apagarla)
"""

import os
import threading

import uvicorn

from rag_tienda.api import Contestacion, FragmentoUsado, crear_app
from rag_tienda.busqueda import MODO, buscar, crear_indice
from rag_tienda.datos import leer_documentos
from rag_tienda.embeddings import embeber_con_gemini
from rag_tienda.fragmentos import partir_todos
from rag_tienda.respuesta import generar_con_gemini, responder

# En tu Mac no hace falta poner nada. En la nube se cambian con variables de entorno.
# 127.0.0.1: solo esta computadora puede entrar.
HOST = os.environ.get("HOST", "127.0.0.1")
PUERTO = int(os.environ.get("PORT", "8010"))
ANFITRIONES = os.environ.get("ANFITRIONES", "localhost,127.0.0.1").split(",")

embeber = embeber_con_gemini()
generar = generar_con_gemini()
indice = crear_indice(partir_todos(leer_documentos()), embeber, MODO)
origenes = {f.id: f"{f.titulo} > {f.seccion}" for f, _ in indice}
candado = threading.Lock()  # los cachés se escriben en disco: una pregunta a la vez


def contestar(pregunta: str) -> Contestacion:
    with candado:
        encontrados = buscar(pregunta, indice, embeber, k=3)
        r = responder(pregunta, encontrados, generar)
    return Contestacion(
        respuesta=r.respuesta,
        citas=[origenes[c] for c in r.citas],
        fragmentos=[
            FragmentoUsado(
                origen=origenes[e.fragmento.id], texto=e.fragmento.texto, puntaje=e.puntaje
            )
            for e in encontrados
        ],
    )


uvicorn.run(crear_app(contestar, ANFITRIONES), host=HOST, port=PUERTO)
