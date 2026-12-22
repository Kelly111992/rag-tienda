"""Chat en el navegador: http://localhost:8010

Uso: uv run --env-file .env python scripts/chat.py   (Ctrl+C para apagarlo)
"""

import threading

from rag_tienda.busqueda import MODO, buscar, crear_indice
from rag_tienda.chat import crear_servidor
from rag_tienda.datos import leer_documentos
from rag_tienda.embeddings import embeber_con_gemini
from rag_tienda.fragmentos import partir_todos
from rag_tienda.respuesta import generar_con_gemini, responder

PUERTO = 8010

embeber = embeber_con_gemini()
generar = generar_con_gemini()
indice = crear_indice(partir_todos(leer_documentos()), embeber, MODO)
origenes = {f.id: f"{f.titulo} > {f.seccion}" for f, _ in indice}
candado = threading.Lock()  # los cachés se escriben en disco: una pregunta a la vez


def contestar(pregunta: str) -> dict[str, object]:
    with candado:
        encontrados = buscar(pregunta, indice, embeber, k=3)
        r = responder(pregunta, encontrados, generar)
    return {
        "respuesta": r.respuesta,
        "citas": [origenes[c] for c in r.citas],
        "fragmentos": [
            {"origen": origenes[e.fragmento.id], "texto": e.fragmento.texto, "puntaje": e.puntaje}
            for e in encontrados
        ],
    }


servidor = crear_servidor(contestar, PUERTO)
print(f"Chat listo en http://localhost:{PUERTO}", flush=True)
try:
    servidor.serve_forever()
except KeyboardInterrupt:
    print("\nChat apagado")
