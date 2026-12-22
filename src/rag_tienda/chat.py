"""Página de chat local: recibe la pregunta y muestra respuesta, cita y fragmentos."""

import json
import sys
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGINA = Path(__file__).with_name("chat.html")
MAXIMO = 500  # caracteres por pregunta

Contestar = Callable[[str], dict[str, object]]


def leer_pregunta(cuerpo: bytes) -> str | None:
    try:
        datos = json.loads(cuerpo)
    except ValueError:
        return None
    pregunta = datos.get("pregunta") if isinstance(datos, dict) else None
    if not isinstance(pregunta, str) or not 0 < len(pregunta.strip()) <= MAXIMO:
        return None
    return pregunta.strip()


def crear_servidor(contestar: Contestar, puerto: int) -> ThreadingHTTPServer:
    class Manejador(BaseHTTPRequestHandler):
        def enviar(self, estado: int, tipo: str, cuerpo: bytes) -> None:
            self.send_response(estado)
            self.send_header("Content-Type", f"{tipo}; charset=utf-8")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def enviar_json(self, estado: int, datos: dict[str, object]) -> None:
            self.enviar(estado, "application/json", json.dumps(datos).encode())

        def do_GET(self) -> None:
            if self.path == "/":
                self.enviar(200, "text/html", PAGINA.read_bytes())
            else:
                self.enviar_json(404, {"error": "No existe."})

        def do_POST(self) -> None:
            largo = self.headers.get("Content-Length", "0")
            cuerpo = self.rfile.read(min(int(largo), 10_000) if largo.isdigit() else 0)
            # Que otra página abierta en el navegador no gaste tu cuota de Gemini.
            anfitrion = self.headers.get("Host", "").rsplit(":", 1)[0]
            es_json = self.headers.get_content_type() == "application/json"
            if anfitrion not in ("localhost", "127.0.0.1") or not es_json:
                return self.enviar_json(403, {"error": "No permitido."})
            if self.path != "/preguntar":
                return self.enviar_json(404, {"error": "No existe."})
            pregunta = leer_pregunta(cuerpo)
            if pregunta is None:
                return self.enviar_json(
                    400, {"error": f"Escribe una pregunta de hasta {MAXIMO} caracteres."}
                )
            try:
                datos = contestar(pregunta)
            except Exception as error:
                print(f"Error al contestar: {error}", file=sys.stderr)
                return self.enviar_json(
                    502, {"error": "Gemini no contestó. Espera un minuto y vuelve a intentar."}
                )
            self.enviar_json(200, datos)

        def log_message(self, format: str, *args: object) -> None:
            pass

    # 127.0.0.1: solo esta computadora puede entrar.
    return ThreadingHTTPServer(("127.0.0.1", puerto), Manejador)
