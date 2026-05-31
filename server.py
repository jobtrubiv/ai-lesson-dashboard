#!/usr/bin/env python3
"""
Стенд для курса «Как работают нейросети».

Запуск:
    python server.py            # http://localhost:8000
    python server.py 9000       # свой порт стенда

Стенд отдаёт одну HTML-страницу с 5 вкладками. На странице сверху общий для
всего проекта адрес/порт нейросети (OpenAI-совместимый API). Каждая вкладка —
отдельная форма с промптом, кнопкой отправки и статистикой ответа.

Браузер шлёт запрос не напрямую в нейросеть, а на этот Python-сервер
(эндпоинт POST /api/chat), а сервер уже проксирует его в нейросеть. Так нет
проблем с CORS и адрес можно менять прямо в интерфейсе.
"""

import json
import sys
import time
import traceback
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX_FILE = HERE / "index.html"
AGENTS_DIR = HERE / "agents"
TOOLS_DIR  = HERE / "tools"


def log(msg: str) -> None:
    """Печатает строку лога с отметкой времени в консоль сервера."""
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def normalize_base_url(address: str) -> str:
    """Приводит введённый адрес к виду http://host:port (без хвостового /)."""
    address = (address or "").strip()
    if not address:
        raise ValueError("Не указан адрес нейросети")
    if not address.startswith(("http://", "https://")):
        address = "http://" + address
    return address.rstrip("/")


def load_folder(folder: "Path") -> list:
    """Читает все .md файлы из папки и возвращает список {name, title, content}."""
    files = []
    if folder.is_dir():
        for path in sorted(folder.glob("*.md")):
            try:
                content = path.read_text(encoding="utf-8")
            except OSError:
                continue
            title = next(
                (line[2:].strip() for line in content.splitlines() if line.startswith("# ")),
                path.stem,
            )
            files.append({"name": path.stem, "title": title, "content": content})
    return files


def call_neural_network(payload: dict) -> dict:
    """Проксирует чат-запрос в OpenAI-совместимый эндпоинт и собирает статистику."""
    base_url = normalize_base_url(payload.get("address", ""))
    model = (payload.get("model") or "").strip() or "default"
    api_key = (payload.get("api_key") or "").strip()
    temperature = payload.get("temperature", 0.7)

    messages = payload.get("messages")
    if not messages:
        prompt = payload.get("prompt", "")
        messages = [{"role": "user", "content": prompt}]

    url = base_url + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    data = json.dumps(body).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        raw = resp.read().decode("utf-8")
    elapsed = time.perf_counter() - started

    result = json.loads(raw)

    # Текст ответа
    choices = result.get("choices") or []
    answer = ""
    if choices:
        answer = (choices[0].get("message") or {}).get("content", "") or ""

    # Статистика по токенам
    usage = result.get("usage") or {}

    return {
        "ok": True,
        "answer": answer,
        "elapsed_seconds": round(elapsed, 3),
        "model": result.get("model", model),
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        },
        "url": url,
        "request": {
            "method": "POST",
            "url": url,
            "body": body,
        },
    }


def list_models(payload: dict) -> dict:
    """Запрашивает список доступных моделей у OpenAI-совместимого эндпоинта."""
    base_url = normalize_base_url(payload.get("address", ""))
    api_key = (payload.get("api_key") or "").strip()

    url = base_url + "/v1/models"
    headers = {}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    req = urllib.request.Request(url, headers=headers, method="GET")

    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
    elapsed = time.perf_counter() - started

    result = json.loads(raw)
    items = result.get("data") if isinstance(result, dict) else result
    if not isinstance(items, list):
        items = []

    models = []
    for it in items:
        if isinstance(it, dict):
            mid = it.get("id") or it.get("name")
            if mid:
                models.append(str(mid))
        elif isinstance(it, str):
            models.append(it)

    return {
        "ok": True,
        "models": models,
        "elapsed_seconds": round(elapsed, 3),
        "url": url,
        "request": {
            "method": "GET",
            "url": url,
            "headers": headers,
        },
    }


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/agents":
            self._send_json({"ok": True, "files": load_folder(AGENTS_DIR)})
            return
        if self.path == "/api/tools":
            self._send_json({"ok": True, "files": load_folder(TOOLS_DIR)})
            return
        if self.path in ("/", "/index.html"):
            try:
                html = INDEX_FILE.read_bytes()
            except FileNotFoundError:
                self.send_error(500, "index.html не найден рядом с server.py")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        else:
            self.send_error(404, "Не найдено")

    def do_POST(self):
        if self.path not in ("/api/chat", "/api/models"):
            self.send_error(404, "Не найдено")
            return

        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json({"ok": False, "error": "Некорректный JSON"}, status=400)
            return

        log(f"→ {self.path}  адрес={payload.get('address')!r}  модель={payload.get('model')!r}")

        try:
            if self.path == "/api/models":
                result = list_models(payload)
            else:
                result = call_neural_network(payload)
            log(f"  ✓ {result.get('url')}  за {result.get('elapsed_seconds')} с")
            self._send_json(result)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")
            except Exception:
                pass
            log(f"  ✗ HTTP {e.code} {e.reason} от нейросети\n{detail}")
            self._send_json(
                {"ok": False, "error": f"Нейросеть вернула HTTP {e.code}: {e.reason}", "detail": detail},
                status=200,
            )
        except urllib.error.URLError as e:
            log(f"  ✗ Не достучались до нейросети: {e.reason}")
            self._send_json(
                {"ok": False, "error": f"Не удалось подключиться к нейросети: {e.reason}"},
                status=200,
            )
        except Exception as e:
            log("  ✗ Внутренняя ошибка:\n" + traceback.format_exc())
            self._send_json({"ok": False, "error": str(e)}, status=200)

    def log_message(self, fmt, *args):
        # Короткий лог в консоль
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main():
    port = 8000
    if len(sys.argv) > 1:
        port = int(sys.argv[1])
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Стенд запущен:  http://localhost:{port}")
    print("Останов: Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
        server.shutdown()


if __name__ == "__main__":
    main()
