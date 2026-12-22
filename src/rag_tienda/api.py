"""La API del asistente: otra app manda una pregunta y recibe la respuesta en JSON."""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

PAGINA = Path(__file__).with_name("chat.html")
MAXIMO = 500  # caracteres por pregunta

registro = logging.getLogger(__name__)


class Entrada(BaseModel):
    pregunta: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAXIMO)
    ]


class FragmentoUsado(BaseModel):
    origen: str
    texto: str
    puntaje: float


class Contestacion(BaseModel):
    respuesta: str
    citas: list[str]
    fragmentos: list[FragmentoUsado]


Contestar = Callable[[str], Contestacion]


def crear_app(contestar: Contestar, anfitriones: list[str]) -> FastAPI:
    """`anfitriones`: las direcciones desde las que se acepta usar la API."""
    app = FastAPI(title="Asistente de la tienda", version="0.1.0")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=anfitriones)

    @app.exception_handler(RequestValidationError)
    def pregunta_invalida(_: Request, __: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {"error": f"Escribe una pregunta de hasta {MAXIMO} caracteres."}, status_code=422
        )

    @app.get("/", include_in_schema=False)
    def pagina() -> FileResponse:
        return FileResponse(PAGINA)

    @app.get("/salud")
    def salud() -> dict[str, str]:
        """Para saber si la API está viva."""
        return {"estado": "ok"}

    @app.post("/preguntar", response_model=Contestacion)
    def preguntar(entrada: Entrada) -> Contestacion | JSONResponse:
        """Contesta con los documentos de la tienda, o dice que no lo sabe."""
        try:
            return contestar(entrada.pregunta)
        except Exception:
            registro.exception("No se pudo contestar")  # el detalle queda aquí, no en la respuesta
            return JSONResponse(
                {"error": "Gemini no contestó. Espera un minuto y vuelve a intentar."},
                status_code=502,
            )

    return app
