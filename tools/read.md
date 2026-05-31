# Инструмент: read_file

**Описание:** читает содержимое файла с диска и возвращает его как строку.

**Схема вызова (JSON):**

```json
{
  "name": "read_file",
  "parameters": {
    "path": "string"
  }
}
```

**Пример вызова:**

```json
{
  "name": "read_file",
  "parameters": {
    "path": "data/notes.txt"
  }
}
```

**Пример результата:**

```
Привет, мир!
Это содержимое файла notes.txt.
```
