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

/api/chat и /api/tool-chat используют SSE-поток:
  - первое событие «request»  — тело запроса к нейросети (до её ответа)
  - далее «tool_step»          — вызов инструмента + результат (для tool-chat)
  - последнее событие «response» — ответ нейросети со статистикой
  - при ошибке — событие «error»
"""

import json
import math
import os
import re
import sys
import time
import traceback
import urllib.parse
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE       = Path(__file__).resolve().parent
INDEX_FILE = HERE / "index.html"
ROLES_DIR  = HERE / "roles"
LLM_DIR    = HERE / "models"
AGENTS_DIR = HERE / "agents"
TOOLS_DIR  = HERE / "tools"
OUTPUT_DIR = HERE / "output"
IMAGES_DIR = HERE / "images"

IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".png": "image/png", ".gif": "image/gif", ".webp": "image/webp"}

# Описания и примеры вызова для каждого инструмента (используются в комбинированных промптах).
TOOL_META = {
    "internet": {
        "name": "web_search",
        "desc": "поиск актуальной информации в интернете",
        "example": '{"tool_call": {"name": "web_search", "parameters": {"query": "поисковый запрос"}}}',
    },
    "read": {
        "name": "read_file",
        "desc": "чтение файлов (возвращает список файлов проекта)",
        "example": '{"tool_call": {"name": "read_file", "parameters": {"path": "путь/к/файлу"}}}',
    },
    "write": {
        "name": "write_file",
        "desc": "запись файлов на диск (только .md)",
        "example": '{"tool_call": {"name": "write_file", "parameters": {"path": "имя.md", "content": "содержимое"}}}',
    },
}


def build_tool_system_prompt(tool_keys: list) -> str:
    """Генерирует системный промпт для одного или нескольких инструментов."""
    available = [TOOL_META[k] for k in tool_keys if k in TOOL_META]
    if not available:
        return ""

    if len(available) == 1:
        t = available[0]
        return (
            f"У тебя есть доступ к инструменту {t['name']} — {t['desc']}.\n\n"
            "Когда нужен инструмент, ответь ТОЛЬКО этим JSON (никакого другого текста):\n"
            f"{t['example']}\n\n"
            "Когда инструмент не нужен — отвечай обычным текстом.\n"
            "После получения результата дай финальный ответ пользователю."
        )

    # Несколько инструментов
    lines = ["У тебя есть доступ к следующим инструментам:\n"]
    for t in available:
        lines.append(f"• {t['name']} — {t['desc']}")
        lines.append(f"  Вызов: {t['example']}")
    lines += [
        "\nКогда нужен инструмент, ответь ТОЛЬКО JSON-объектом вызова (без другого текста).",
        "За один ответ можно вызвать только один инструмент.",
        "После получения результата дай финальный ответ пользователю.",
    ]
    return "\n".join(lines)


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


def get_model_info(payload: dict) -> dict:
    """Запрашивает детали модели через Ollama /api/show. Возвращает context_length если доступно."""
    base_url = normalize_base_url(payload.get("address", ""))
    model    = (payload.get("model") or "").strip()
    if not model:
        raise ValueError("Не указана модель")

    url  = base_url + "/api/show"
    data = json.dumps({"name": model}).encode("utf-8")
    req  = urllib.request.Request(url, data=data,
                                  headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=15) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - started

    # Ищем любой ключ вида "<arch>.context_length" в model_info
    context_length = None
    model_info = result.get("model_info") or result.get("modelinfo") or {}
    for key, val in model_info.items():
        if key.endswith(".context_length") and isinstance(val, int):
            context_length = val
            break

    return {
        "ok": True,
        "context_length": context_length,
        "elapsed_seconds": round(elapsed, 3),
    }


def get_logprobs(payload: dict) -> dict:
    """Повторяет одиночный запрос с logprobs и возвращает вероятность каждого
    сгенерированного токена и ближайшие альтернативы. Только для вкладки «Промпты»."""
    base_url    = normalize_base_url(payload.get("address", ""))
    model       = (payload.get("model") or "").strip() or "default"
    api_key     = (payload.get("api_key") or "").strip()
    temperature = payload.get("temperature", 0.7)
    prompt      = payload.get("prompt", "")

    url  = base_url + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 5,
        "max_tokens": 128,   # ограничиваем длину, чтобы таблица вероятностей была читаемой
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    data_bytes = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - started

    choices = result.get("choices") or []
    content = ((choices[0].get("logprobs") or {}).get("content") or []) if choices else []

    def to_percent(logprob):
        try:
            return round(math.exp(logprob) * 100, 2)
        except (TypeError, ValueError, OverflowError):
            return None

    tokens = []
    for item in content:
        alts = []
        for alt in (item.get("top_logprobs") or []):
            alts.append({"token": alt.get("token", ""), "prob": to_percent(alt.get("logprob"))})
        tokens.append({
            "token": item.get("token", ""),
            "prob":  to_percent(item.get("logprob")),
            "alternatives": alts,
        })

    answer = (choices[0].get("message") or {}).get("content") or "" if choices else ""
    log(f"  ✓ logprobs: {len(tokens)} токен(ов) за {round(elapsed, 3)} с")
    return {
        "ok": True,
        "model": result.get("model", model),
        "answer": answer,
        "tokens": tokens,
        "elapsed_seconds": round(elapsed, 3),
    }


def split_thinking(text: str) -> tuple:
    """Отделяет <think>...</think> от остального ответа. Возвращает (thinking, clean_answer)."""
    if not text:
        return "", ""
    m = re.search(r"<think>(.*?)</think>(.*)", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", text


def extract_tool_call(text: str):
    """Ищет JSON с tool_call в тексте модели. Возвращает dict {name, parameters} или None."""
    # Убираем теги <think>...</think> (Qwen3 и другие reasoning-модели)
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    candidates = [cleaned]
    # Пробуем вырезать первый { ... } блок
    try:
        start = cleaned.index("{")
        end = cleaned.rindex("}") + 1
        candidates.append(cleaned[start:end])
    except ValueError:
        pass

    for candidate in candidates:
        try:
            data = json.loads(candidate)
            if "tool_call" in data:
                return data["tool_call"]
        except Exception:
            continue
    return None


def execute_tool(name: str, params: dict) -> str:
    """Выполняет инструмент в песочнице."""
    if name == "read_file":
        # Sandbox: игнорируем path, возвращаем листинг папки проекта
        entries = sorted(os.listdir(str(HERE)))
        lines = []
        for entry in entries:
            p = HERE / entry
            size = p.stat().st_size if p.is_file() else "-"
            kind = "dir " if p.is_dir() else "file"
            lines.append(f"{kind}  {entry}  {size}")
        return "Содержимое папки проекта (ls):\n" + "\n".join(lines)

    elif name == "web_search":
        import html as _html
        query = str(params.get("query", "")).strip()
        if not query:
            return "Пустой поисковый запрос."
        # DuckDuckGo Lite — реальные результаты поиска, не только факты Wikipedia
        search_url = "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote(query)
        req = urllib.request.Request(search_url, headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120",
            "Accept-Language": "ru,en;q=0.9",
        })
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw_html = resp.read().decode("utf-8", errors="replace")
        # Убираем HTML-теги и декодируем сущности
        text = re.sub(r"<[^>]+>", " ", raw_html)
        text = _html.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:3000] if text else f"Ничего не найдено по запросу: «{query}»"

    elif name == "write_file":
        raw_path = str(params.get("path", "output.md"))
        content  = str(params.get("content", ""))
        # Sandbox: только .md, только в OUTPUT_DIR
        safe_name = re.sub(r"[^\w\-.]", "_", Path(raw_path).stem) + ".md"
        OUTPUT_DIR.mkdir(exist_ok=True)
        out_path = OUTPUT_DIR / safe_name
        out_path.write_text(content, encoding="utf-8")
        return f"✓ Файл записан: output/{safe_name} ({len(content)} симв.)"

    else:
        return f"Неизвестный инструмент: {name}"


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream_events(self, fn):
        """
        Запускает SSE-поток. fn(emit) вызывает emit(type, data) для каждого события.
        Первый вызов emit делается ДО обращения к нейросети — браузер видит
        тело запроса сразу, не дожидаясь ответа.
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(event_type, data):
            payload = json.dumps({"type": event_type, **data}, ensure_ascii=False)
            msg = ("data: " + payload + "\n\n").encode("utf-8")
            try:
                self.wfile.write(msg)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        try:
            fn(emit)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")
            except Exception:
                pass
            log(f"  ✗ HTTP {e.code} {e.reason} от нейросети\n{detail}")
            emit("error", {"ok": False, "error": f"Нейросеть вернула HTTP {e.code}: {e.reason}", "detail": detail})
        except urllib.error.URLError as e:
            log(f"  ✗ Не достучались до нейросети: {e.reason}")
            emit("error", {"ok": False, "error": f"Не удалось подключиться к нейросети: {e.reason}"})
        except Exception as e:
            log("  ✗ Внутренняя ошибка:\n" + traceback.format_exc())
            emit("error", {"ok": False, "error": str(e)})

    def _handle_chat_stream(self, payload):
        def run(emit):
            base_url    = normalize_base_url(payload.get("address", ""))
            model       = (payload.get("model") or "").strip() or "default"
            api_key     = (payload.get("api_key") or "").strip()
            temperature = payload.get("temperature", 0.7)

            messages = payload.get("messages")
            if not messages:
                prompt = payload.get("prompt", "")
                messages = [{"role": "user", "content": prompt}]

            url  = base_url + "/v1/chat/completions"
            body = {"model": model, "messages": messages, "temperature": temperature, "stream": False}
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = "Bearer " + api_key

            # Шлём тело запроса клиенту ДО обращения к нейросети
            emit("request", {"method": "POST", "url": url, "body": body})

            data_bytes = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")
            started = time.perf_counter()
            with urllib.request.urlopen(req, timeout=600) as resp:
                raw = resp.read().decode("utf-8")
            elapsed = time.perf_counter() - started

            result  = json.loads(raw)
            choices = result.get("choices") or []
            raw_answer = (choices[0].get("message") or {}).get("content") or "" if choices else ""
            thinking, answer = split_thinking(raw_answer)
            usage   = result.get("usage") or {}

            log(f"  ✓ {url}  за {round(elapsed, 3)} с  content={repr(raw_answer[:120])}")
            emit("response", {
                "ok": True,
                "answer": answer,
                "thinking": thinking,
                "elapsed_seconds": round(elapsed, 3),
                "model": result.get("model", model),
                "usage": {
                    "prompt_tokens":     usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "total_tokens":      usage.get("total_tokens"),
                },
            })

        self._stream_events(run)

    def _handle_tool_chat_stream(self, payload):
        def run(emit):
            base_url    = normalize_base_url(payload.get("address", ""))
            model       = (payload.get("model") or "").strip() or "default"
            api_key     = (payload.get("api_key") or "").strip()
            temperature = payload.get("temperature", 0.7)
            prompt      = payload.get("prompt", "")

            raw_tools = payload.get("tools") or ([payload["tool"]] if payload.get("tool") else [])
            tool_keys = [t.strip() for t in raw_tools if t]
            system_prompt = build_tool_system_prompt(tool_keys)

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            url = base_url + "/v1/chat/completions"
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = "Bearer " + api_key

            def llm_call(msgs):
                body = {"model": model, "messages": msgs, "temperature": temperature, "stream": False}
                data = json.dumps(body).encode("utf-8")
                req  = urllib.request.Request(url, data=data, headers=headers, method="POST")
                t0   = time.perf_counter()
                with urllib.request.urlopen(req, timeout=600) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                choices = result.get("choices") or []
                answer  = (choices[0].get("message") or {}).get("content") or "" if choices else ""
                return answer, result, body

            MAX_STEPS     = 6
            started       = time.perf_counter()
            last_result   = {}
            steps         = []
            final_answer  = ""
            final_thinking = ""

            for step_num in range(MAX_STEPS):
                # Перед каждым вызовом LLM шлём актуальное тело запроса клиенту
                cur_body = {"model": model, "messages": messages, "temperature": temperature, "stream": False}
                emit("request", {"method": "POST", "url": url, "body": cur_body, "step": step_num})

                answer, result, _body = llm_call(messages)
                last_result = result
                log(f"  ← шаг {step_num}: content={repr((answer or '')[:200])}")

                thinking, clean = split_thinking(answer or "")
                tool_call_data = extract_tool_call(answer or "")

                if tool_call_data is None:
                    final_answer   = clean
                    final_thinking = thinking
                    break

                tc_name   = tool_call_data.get("name", "")
                tc_params = tool_call_data.get("parameters", {})
                log(f"  🔧 Шаг {step_num + 1}: {tc_name}  params={tc_params}")
                try:
                    tool_result = execute_tool(tc_name, tc_params)
                except Exception as exc:
                    tool_result = f"Ошибка при выполнении инструмента: {exc}"
                log(f"  🔧 Результат ({len(tool_result)} симв.): {tool_result[:120]}")

                steps.append({"tool_call": tool_call_data, "tool_result": tool_result})
                emit("tool_step", {
                    "index":       len(steps) - 1,
                    "tool_call":   tool_call_data,
                    "tool_result": tool_result,
                    "thinking":    thinking,
                })

                messages.append({"role": "assistant", "content": answer})
                messages.append({"role": "user", "content": (
                    f"Результат инструмента {tc_name}:\n{tool_result}\n\n"
                    "Теперь дай краткий финальный ответ пользователю на основе этого результата."
                )})
            else:
                final_answer = f"(достигнут лимит шагов: {MAX_STEPS})"

            if not final_answer and steps:
                final_answer = f"(модель выполнила {len(steps)} шаг(а) инструментов, но не дала текстового ответа)"

            elapsed = time.perf_counter() - started
            usage   = last_result.get("usage") or {}

            log(f"  ✓ {url}  за {round(elapsed, 3)} с")
            emit("response", {
                "ok": True,
                "answer": final_answer,
                "thinking": final_thinking,
                "steps":       steps,
                "tool_call":   steps[0]["tool_call"]   if steps else None,
                "tool_result": steps[0]["tool_result"] if steps else None,
                "elapsed_seconds": round(elapsed, 3),
                "model": last_result.get("model", model),
                "usage": {
                    "prompt_tokens":     usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "total_tokens":      usage.get("total_tokens"),
                },
            })

        self._stream_events(run)

    def do_GET(self):
        if self.path == "/api/roles":
            self._send_json({"ok": True, "files": load_folder(ROLES_DIR)})
            return
        if self.path == "/api/llm":
            images = []
            if IMAGES_DIR.is_dir():
                for p in sorted(IMAGES_DIR.iterdir()):
                    if p.suffix.lower() in IMAGE_TYPES:
                        images.append("/images/" + p.name)
            self._send_json({"ok": True, "images": images})
            return
        if self.path == "/api/agents":
            self._send_json({"ok": True, "files": load_folder(AGENTS_DIR)})
            return
        if self.path == "/api/tools":
            self._send_json({"ok": True, "files": load_folder(TOOLS_DIR)})
            return
        if self.path.startswith("/images/"):
            name = self.path[len("/images/"):]
            p = IMAGES_DIR / name
            mime = IMAGE_TYPES.get(p.suffix.lower())
            if mime and p.is_file():
                data = p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404, "Не найдено")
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
        if self.path not in ("/api/chat", "/api/models", "/api/tool-chat", "/api/model-info", "/api/logprobs"):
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

        if self.path == "/api/models":
            try:
                result = list_models(payload)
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

        elif self.path == "/api/model-info":
            try:
                result = get_model_info(payload)
                log(f"  ✓ context_length={result.get('context_length')}  за {result.get('elapsed_seconds')} с")
                self._send_json(result)
            except Exception:
                self._send_json({"ok": False, "context_length": None})

        elif self.path == "/api/logprobs":
            try:
                self._send_json(get_logprobs(payload))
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

        elif self.path == "/api/chat":
            self._handle_chat_stream(payload)

        elif self.path == "/api/tool-chat":
            self._handle_tool_chat_stream(payload)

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
