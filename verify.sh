#!/usr/bin/env bash
# elcbrain 一键验证：先核对四 ONNX 权重包 sha256，再跑全部原生架构测试。
set -uo pipefail
cd "$(dirname "$0")"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

PY="${ELCBRAIN_PY:-python3.11}"
if ! "$PY" -c "import numpy, onnxruntime" >/dev/null 2>&1; then
    echo "需要 Python 3.11 + numpy + onnxruntime：pip install -r requirements.txt"
    exit 1
fi

echo "════════════════════════════════════════════════"
echo "  1/2  四 ONNX 权重包 sha256 核对"
echo "════════════════════════════════════════════════"
"$PY" - <<'PY'
import hashlib, json
from pathlib import Path
m = Path("models")
for name in ("enc_v4", "w_pred_v4", "s_gauge_v4", "o_gauge_v4"):
    man = json.loads((m / f"{name}.manifest.json").read_text(encoding="utf-8"))
    f = m / man["file"]
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    assert h == man["sha256"], f"{name}: sha256 mismatch"
    print(f"OK  {name:12s} {man['file']:20s} sha256={h[:12]}…  epoch={man['epoch_id']}")
PY
[ $? -eq 0 ] || exit 1

echo "════════════════════════════════════════════════"
echo "  2/2  原生架构测试套件"
echo "════════════════════════════════════════════════"
TMP=$(mktemp)
PASS=0
FAIL=0
for f in tests/test_*.py; do
    # 原生测试脚本个别情况下打印 "N failed" 却以 0 退出，因此同时查退出码与输出
    if "$PY" "$f" >"$TMP" 2>&1 && ! grep -qE '([1-9][0-9]* failed|^FAIL )' "$TMP"; then
        PASS=$((PASS + 1))
        printf 'PASS  %s\n' "$f"
    else
        FAIL=$((FAIL + 1))
        printf 'FAIL  %s\n' "$f"
        tail -8 "$TMP"
    fi
done
rm -f "$TMP"
echo "════════════════════════════════════════════════"
echo "  结果：$PASS passed, $FAIL failed"
echo "════════════════════════════════════════════════"
[ "$FAIL" -eq 0 ]
