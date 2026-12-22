"""Pide a Gemini el contexto de cada sección, una petición por documento.

Uso: uv run --env-file .env python scripts/generar_contextos.py
Los documentos que ya tienen contexto se saltan; para rehacerlos, borra datos/contextos.json.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

from google import genai
from google.genai import types

from rag_tienda.contexto import (
    ARCHIVO,
    INSTRUCCIONES,
    ContextosDocumento,
    leer_contextos,
    revisar,
)
from rag_tienda.datos import leer_documentos
from rag_tienda.fragmentos import partir_por_encabezado
from rag_tienda.respuesta import MODELO

cliente = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(
        timeout=60_000,
        retry_options=types.HttpRetryOptions(attempts=4, initial_delay=3, max_delay=20),
    ),
)
documentos = leer_documentos()
contextos = leer_contextos() if ARCHIVO.exists() else {}


def generar(nombre: str) -> dict[str, str] | Exception:
    try:
        r = cliente.models.generate_content(
            model=MODELO,
            contents=documentos[nombre],
            config=types.GenerateContentConfig(
                system_instruction=INSTRUCCIONES,
                response_mime_type="application/json",
                response_json_schema=ContextosDocumento.model_json_schema(),
            ),
        )
        secciones = ContextosDocumento.model_validate_json(r.text or "").secciones
        fragmentos = partir_por_encabezado(nombre, documentos[nombre])
        return revisar(documentos[nombre], fragmentos, secciones)
    except Exception as error:
        return error


faltan = [
    nombre
    for nombre, texto in documentos.items()
    if any(f.id not in contextos for f in partir_por_encabezado(nombre, texto))
]
with ThreadPoolExecutor(max_workers=3) as grupo:
    for nombre, resultado in zip(faltan, grupo.map(generar, faltan)):
        if isinstance(resultado, Exception):
            print(f"[ERROR] {nombre}: {str(resultado)[:150]}")
        else:
            contextos |= resultado

ARCHIVO.write_text(
    json.dumps(dict(sorted(contextos.items())), ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(f"{len(contextos)} fragmentos con contexto")
