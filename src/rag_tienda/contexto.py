"""Paso 5: agregarle a cada fragmento una frase que diga de dónde viene."""

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from rag_tienda.datos import CARPETA
from rag_tienda.fragmentos import Fragmento

ARCHIVO = CARPETA / "contextos.json"

INSTRUCCIONES = """\
Vas a preparar un documento para un buscador. El documento se parte por sección y
cada sección se guarda sola, así que pierde de dónde viene.

Para cada sección escribe una frase, de 30 palabras como máximo, que la ubique:
- de qué documento es y a qué producto, modelo exacto o tipo de compra aplica;
- de qué trata, con palabras que usaría un cliente al preguntar.

No repitas los datos de la sección (plazos, montos, códigos) ni agregues nada que
no esté en el documento. Usa el nombre de cada sección tal como aparece.
"""


class ContextoSeccion(BaseModel):
    seccion: str = Field(description="Nombre exacto de la sección, sin ##")
    contexto: str = Field(description="Una frase que ubica la sección")


class ContextosDocumento(BaseModel):
    secciones: list[ContextoSeccion]


def revisar(
    documento: str, fragmentos: list[Fragmento], contextos: list[ContextoSeccion]
) -> dict[str, str]:
    """Regresa {id del fragmento: contexto}, o falla si Gemini omitió o inventó algo."""
    por_seccion = {c.seccion.strip(): " ".join(c.contexto.split()) for c in contextos}
    if set(por_seccion) != {f.seccion for f in fragmentos}:
        raise ValueError(f"las secciones no coinciden: {sorted(por_seccion)}")
    en_documento = set(re.findall(r"\d+", documento))
    for contexto in por_seccion.values():
        inventados = set(re.findall(r"\d+", contexto)) - en_documento
        if inventados:
            raise ValueError(f"números que no están en el documento: {sorted(inventados)}")
    return {f.id: por_seccion[f.seccion] for f in fragmentos}


def leer_contextos(archivo: Path = ARCHIVO) -> dict[str, str]:
    contextos: dict[str, str] = json.loads(archivo.read_text(encoding="utf-8"))
    return contextos


def aplicar(fragmentos: list[Fragmento], contextos: dict[str, str]) -> list[Fragmento]:
    return [f.model_copy(update={"contexto": contextos.get(f.id, "")}) for f in fragmentos]
