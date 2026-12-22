"""Convierte texto en embeddings con Gemini, guardando lo ya pedido."""

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

from google import genai
from google.genai import types

from rag_tienda.datos import CARPETA

MODELO = "gemini-embedding-2"
DIMENSIONES = 768
VERSION = f"{MODELO}-{DIMENSIONES}"
CACHE = CARPETA / "cache_embeddings.json"
# Los documentos ya convertidos; este sí se sube a GitHub y va dentro del paquete de Docker.
GUARDADOS = CARPETA / "embeddings_documentos.json"

Embeber = Callable[[str], list[float]]


def clave(texto: str, version: str = VERSION) -> str:
    return hashlib.sha256(f"{version}\n{texto}".encode()).hexdigest()


def con_cache(
    embeber: Embeber, archivo: Path, version: str = VERSION, base: Path | None = None
) -> Embeber:
    """No vuelve a pedir un texto ya convertido con la misma versión del modelo."""

    def leer(ruta: Path | None) -> dict[str, list[float]]:
        return json.loads(ruta.read_text()) if ruta and ruta.exists() else {}

    guardados = leer(base) | leer(archivo)

    def embeber_con_cache(texto: str) -> list[float]:
        k = clave(texto, version)
        if k not in guardados:
            guardados[k] = embeber(texto)
            archivo.write_text(json.dumps(guardados))
        return guardados[k]

    return embeber_con_cache


def embeber_con_gemini() -> Embeber:
    llave = os.environ.get("GEMINI_API_KEY")
    if not llave:
        raise SystemExit(
            "Falta GEMINI_API_KEY. Corre scripts/guardar_llave.sh y usa "
            "'uv run --env-file .env ...'"
        )
    cliente = genai.Client(
        api_key=llave,
        http_options=types.HttpOptions(
            # Si Google se satura (429 o 5xx), espera y reintenta.
            retry_options=types.HttpRetryOptions(
                attempts=6, initial_delay=2, max_delay=60
            )
        ),
    )

    def embeber(texto: str) -> list[float]:
        # De uno en uno: con una lista, este modelo regresa UN solo embedding mezclado.
        respuesta = cliente.models.embed_content(
            model=MODELO,
            contents=texto,
            config=types.EmbedContentConfig(output_dimensionality=DIMENSIONES),
        )
        if not respuesta.embeddings or not respuesta.embeddings[0].values:
            raise RuntimeError("Gemini no regresó el embedding")
        return respuesta.embeddings[0].values

    return con_cache(embeber, CACHE, base=GUARDADOS)
