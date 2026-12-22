"""Paso 3: buscar por significado y medir qué tan bien encuentra."""

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from rag_tienda.embeddings import Embeber
from rag_tienda.fragmentos import Fragmento


class Resultado(BaseModel):
    fragmento: Fragmento
    puntaje: float


# Qué texto se convierte en embedding. A Gemini siempre se le da el mismo fragmento.
Modo = Literal["solo_texto", "titulo", "contexto"]

# El elegido: empató con "contexto" en la medición y no cuesta ninguna petición extra.
MODO: Modo = "titulo"

Indice = list[tuple[Fragmento, list[float]]]


def preparar_documento(fragmento: Fragmento, modo: Modo = "solo_texto") -> str:
    """Formato "title: ... | text: ..." que pide gemini-embedding-2."""
    f = fragmento
    if modo == "titulo":
        return f"title: {f.titulo} > {f.seccion} | text: {f.texto}"
    if modo == "contexto":
        if not f.contexto:
            raise ValueError(f"{f.id} no tiene contexto")
        return f"title: none | text: {f.contexto}\n{f.texto}"
    return f"title: none | text: {f.texto}"


def preparar_pregunta(pregunta: str) -> str:
    return f"task: question answering | query: {pregunta}"


def coseno(a: Sequence[float], b: Sequence[float]) -> float:
    """1 = mismo significado, 0 = nada que ver."""
    if len(a) != len(b):
        raise ValueError("los vectores deben medir lo mismo")
    producto = sum(x * y for x, y in zip(a, b))
    largo_a = math.sqrt(sum(x * x for x in a))
    largo_b = math.sqrt(sum(y * y for y in b))
    if largo_a == 0 or largo_b == 0:
        return 0.0
    return producto / (largo_a * largo_b)


def crear_indice(
    fragmentos: list[Fragmento], embeber: Embeber, modo: Modo = "solo_texto"
) -> Indice:
    return [(f, embeber(preparar_documento(f, modo))) for f in fragmentos]


def buscar(pregunta: str, indice: Indice, embeber: Embeber, k: int) -> list[Resultado]:
    vector = embeber(preparar_pregunta(pregunta))
    resultados = [
        Resultado(fragmento=f, puntaje=coseno(vector, v)) for f, v in indice
    ]
    return sorted(resultados, key=lambda r: r.puntaje, reverse=True)[:k]


def recall(correctos: list[str], encontrados: list[str], k: int) -> float:
    """De los fragmentos correctos, ¿qué parte salió entre los primeros k?"""
    return sum(c in encontrados[:k] for c in correctos) / len(correctos)


def posicion(correctos: list[str], encontrados: list[str]) -> int | None:
    """Lugar del primer fragmento correcto (1 = arriba de todo)."""
    return next((i for i, e in enumerate(encontrados, 1) if e in correctos), None)
