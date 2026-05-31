# Инструмент: write_file

**Описание:** записывает строку в файл на диске. Если файл существует —
перезаписывает его.

**Схема вызова (JSON):**

```json
{
  "name": "write_file",
  "parameters": {
    "path": "string",
    "content": "string"
  }
}
```

**Пример вызова:**

```json
{
  "name": "write_file",
  "parameters": {
    "path": "exchange_rate.txt",
    "content": "USD: 89.25 руб. (31.05.2026)"
  }
}
```

**Пример результата:**

```json
{ "ok": true, "bytes_written": 28 }
```
