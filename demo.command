#!/bin/bash
# Показ V5 на macOS. Запуск из корня проекта через bash demo.command.
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export PATENT_RADAR_SEARCH=grounded_rag LLM_PROVIDER=ollama LLM_BASE_URL=http://127.0.0.1:11434/v1
py=${PYTHON_BIN:-"$PWD/.venv/bin/python"}
if ! test -x "$py"; then echo 'Не найден Python. Выполните установку по README или задайте PYTHON_BIN.'; exit 1; fi
if ! curl -fsS --max-time 5 http://127.0.0.1:11434/api/tags | "$py" -c '
import sys,json
needed={"patent-radar:7b","qwen3-embedding:0.6b","qwen3-embedding:4b",
"hf.co/QuantFactory/Qwen3-Reranker-0.6B-GGUF:Q8_0","hf.co/QuantFactory/Qwen3-Reranker-4B-GGUF:Q5_K_M"}
missing=needed-{m["name"] for m in json.load(sys.stdin)["models"]}
if missing:sys.exit("Отсутствуют модели "+", ".join(sorted(missing)))'; then
 echo 'Проверьте Ollama и список весов в README.'; exit 1
fi
if ! test -x frontend/node_modules/.bin/vite; then (cd frontend && npm ci --no-audit); fi
"$py" -c 'import socket
listeners=[]
for port in (18504,15504):
 s=socket.socket()
 s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
 s.bind(("127.0.0.1",port))
 listeners.append(s)'
"$py" -m uvicorn app.api.main:app --host 127.0.0.1 --port 18504 &
api=$!
cfg="$PWD/frontend/demo-$$.config.ts"
cleanup() {
 kill "$api" 2>/dev/null || true
 if [[ -n ${web:-} ]]; then kill "$web" 2>/dev/null || true; fi
 rm -f "$cfg"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for i in {1..30}; do
 kill -0 "$api"
 if curl -fsS http://127.0.0.1:18504/health 2>/dev/null | grep -q grounded_rag; then break; fi
 sleep 1
done
curl -fsS http://127.0.0.1:18504/health | grep grounded_rag
cd frontend
sed 's/127.0.0.1:8000/127.0.0.1:18504/g' vite.config.ts > "$cfg"
node_modules/.bin/vite --mode api --host 127.0.0.1 --port 15504 --strictPort --config "$cfg" &
web=$!
echo 'Прогреваем модели и индекс. Первый запуск может занять несколько минут.'
if curl --max-time 600 -fsS http://127.0.0.1:18504/search -H 'Content-Type: application/json' -d '{"query":"Чтобы телефон заряжался, если просто положить его на подставку, без провода и разъёма."}' | grep -q 'Аналог\.'; then
 echo 'Прогрев завершён'
else
 echo 'Проверьте доступность моделей, прогрев не подтверждён'
fi
curl -fsS http://127.0.0.1:15504/api/health | grep grounded_rag
echo 'Откройте http://127.0.0.1:15504/ · Остановка Ctrl+C'
wait "$web"
