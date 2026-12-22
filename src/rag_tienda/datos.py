"""Lee los documentos y las preguntas de prueba, y revisa su forma con Pydantic."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

CARPETA = Path(__file__).resolve().parents[2] / "datos"

Tipo = Literal[
    "directa",  # usa casi las mismas palabras que el documento
    "otras_palabras",  # dice lo mismo de otra forma
    "codigo",  # depende de un código exacto
    "parecidos",  # hay fragmentos casi iguales que confunden
    "dos_fuentes",  # necesita juntar dos documentos
    "sin_respuesta",  # lo correcto es decir "no lo sé"
]


class Fuente(BaseModel):
    documento: str
    seccion: str
    evidencia: str  # frase copiada tal cual del documento


class Pregunta(BaseModel):
    id: str
    tipo: Tipo
    pregunta: str
    respuesta: str
    fuentes: list[Fuente]
    nivel: Literal["basico", "dificil"]
    claves: list[str]  # datos que la respuesta debe traer, sin acentos


def leer_documentos() -> dict[str, str]:
    """Regresa {nombre del archivo: texto completo}."""
    return {
        ruta.name: ruta.read_text(encoding="utf-8")
        for ruta in sorted((CARPETA / "documentos").glob("*.md"))
    }


def leer_preguntas(archivo: str = "preguntas.jsonl") -> list[Pregunta]:
    """El archivo preguntas_nuevas.jsonl trae las que no se usaron para construir el RAG."""
    lineas = (CARPETA / archivo).read_text(encoding="utf-8").splitlines()
    return [Pregunta.model_validate_json(linea) for linea in lineas if linea.strip()]
