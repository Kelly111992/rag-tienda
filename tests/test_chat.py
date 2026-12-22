import json
import threading
from collections.abc import Iterator
from http.client import HTTPConnection

import pytest

from rag_tienda.chat import crear_servidor


def contestar(pregunta: str) -> dict[str, object]:
    if pregunta == "falla":
        raise RuntimeError("detalle interno")
    return {"respuesta": f"eco: {pregunta}"}


@pytest.fixture
def puerto() -> Iterator[int]:
    servidor = crear_servidor(contestar, 0)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    yield servidor.server_port
    servidor.shutdown()
    servidor.server_close()


def pedir(
    puerto: int, metodo: str, ruta: str, cuerpo: str = "", **encabezados: str
) -> tuple[int, str]:
    c = HTTPConnection("127.0.0.1", puerto, timeout=5)
    tipo = encabezados.pop("tipo", "application/json")
    c.request(metodo, ruta, cuerpo.encode(), {"Content-Type": tipo, **encabezados})
    r = c.getresponse()
    return r.status, r.read().decode()


def test_sirve_la_pagina(puerto: int) -> None:
    estado, html = pedir(puerto, "GET", "/")
    assert estado == 200 and "<form" in html
    assert pedir(puerto, "GET", "/.env")[0] == 404


def test_contesta_una_pregunta(puerto: int) -> None:
    estado, texto = pedir(puerto, "POST", "/preguntar", json.dumps({"pregunta": " ¿E2? "}))
    assert (estado, json.loads(texto)) == (200, {"respuesta": "eco: ¿E2?"})


@pytest.mark.parametrize("cuerpo", ["", "no es json", "[]", '{"pregunta": "  "}', '{"pregunta": 5}'])
def test_rechaza_preguntas_mal_formadas(puerto: int, cuerpo: str) -> None:
    assert pedir(puerto, "POST", "/preguntar", cuerpo)[0] == 400


def test_rechaza_preguntas_muy_largas(puerto: int) -> None:
    assert pedir(puerto, "POST", "/preguntar", json.dumps({"pregunta": "a" * 501}))[0] == 400


def test_otra_pagina_web_no_puede_usarlo(puerto: int) -> None:
    cuerpo = json.dumps({"pregunta": "hola"})
    assert pedir(puerto, "POST", "/preguntar", cuerpo, tipo="text/plain")[0] == 403
    assert pedir(puerto, "POST", "/preguntar", cuerpo, Host="malo.com")[0] == 403


def test_un_error_no_muestra_detalles(puerto: int) -> None:
    estado, texto = pedir(puerto, "POST", "/preguntar", '{"pregunta": "falla"}')
    assert estado == 502 and "detalle interno" not in texto
