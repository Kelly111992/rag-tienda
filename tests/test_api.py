import pytest
from fastapi.testclient import TestClient

from rag_tienda.api import Contestacion, FragmentoUsado, crear_app


def contestar(pregunta: str) -> Contestacion:
    if pregunta == "falla":
        raise RuntimeError("detalle interno")
    usado = FragmentoUsado(origen="Garantía > Plazo", texto="12 meses", puntaje=0.9)
    return Contestacion(respuesta=f"eco: {pregunta}", citas=["Garantía > Plazo"], fragmentos=[usado])


@pytest.fixture
def cliente() -> TestClient:
    app = crear_app(contestar, anfitriones=["localhost"])
    return TestClient(app, base_url="http://localhost")


def test_sirve_la_pagina(cliente: TestClient) -> None:
    r = cliente.get("/")
    assert r.status_code == 200 and "<form" in r.text
    assert cliente.get("/.env").status_code == 404


def test_dice_que_esta_viva(cliente: TestClient) -> None:
    assert cliente.get("/salud").json() == {"estado": "ok"}


def test_contesta_una_pregunta(cliente: TestClient) -> None:
    r = cliente.post("/preguntar", json={"pregunta": " ¿E2? "})
    assert r.status_code == 200
    assert r.json() == {
        "respuesta": "eco: ¿E2?",
        "citas": ["Garantía > Plazo"],
        "fragmentos": [{"origen": "Garantía > Plazo", "texto": "12 meses", "puntaje": 0.9}],
    }


@pytest.mark.parametrize(
    "cuerpo", ["", "no es json", "[]", '{"pregunta": "  "}', '{"pregunta": 5}', "{}"]
)
def test_rechaza_preguntas_mal_formadas(cliente: TestClient, cuerpo: str) -> None:
    r = cliente.post(
        "/preguntar", content=cuerpo, headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422 and "500 caracteres" in r.json()["error"]


def test_limite_de_largo(cliente: TestClient) -> None:
    assert cliente.post("/preguntar", json={"pregunta": "a" * 500}).status_code == 200
    assert cliente.post("/preguntar", json={"pregunta": "a" * 501}).status_code == 422


def test_otra_pagina_web_no_puede_usarla(cliente: TestClient) -> None:
    texto = '{"pregunta": "hola"}'
    r = cliente.post("/preguntar", content=texto, headers={"Content-Type": "text/plain"})
    assert r.status_code == 422
    r = cliente.post("/preguntar", json={"pregunta": "hola"}, headers={"Host": "malo.com"})
    assert r.status_code == 400


def test_un_error_no_muestra_detalles(cliente: TestClient) -> None:
    r = cliente.post("/preguntar", json={"pregunta": "falla"})
    assert r.status_code == 502 and "detalle interno" not in r.text


def test_la_documentacion_describe_la_api(cliente: TestClient) -> None:
    rutas = cliente.get("/openapi.json").json()["paths"]
    assert set(rutas) == {"/preguntar", "/salud"}
