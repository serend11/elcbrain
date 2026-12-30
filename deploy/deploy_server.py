"""服务器部署脚本（2026-11-25）—— 一条命令把"家"搬上香港服务器。

用法：python3 deploy/deploy_server.py --host <HOST> [--password <PASSWORD>] \
        [--user root] [--skip-web]（优先使用 SSH 密钥认证）

步骤：
  1. 探环境（OS/python/node/内存/磁盘）
  2. 装 python3-pip numpy onnxruntime node（缺啥装啥）
  3. 打包上传：大脑 core/（含嵌入模型）+ 交易复盘 Web standalone + journal.db 骨架
  4. journal.db 骨架 = 本地 schema + 默认文件夹，**零数据**（不要测试数据）
  5. systemd 双服务：mk-resident（大脑+交易） + mk-journal-web（网页看账）
  6. 首拍验证：手动跑 1 拍 resident → persona 引导 + 账户出现在 journal.db
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]
TJ = Path(os.environ.get("TJ_DIR") or (ROOT.parent / "trade-journal"))
CORE_SRC = ROOT / "core"
STANDALONE = TJ / "apps/web/.next/standalone"
LOCAL_JOURNAL = Path(
    os.environ.get("TRADING_JOURNAL_DB")
    or os.environ.get("LOCAL_JOURNAL")
    or (Path.home() / "Library/Application Support/交易复盘/data/journal.db")
)


def run(ssh: paramiko.SSHClient, cmd: str, timeout: int = 120,
        show: bool = True) -> tuple[int, str, str]:
    _, out, err = ssh.exec_command(cmd, timeout=timeout)
    o = out.read().decode(errors="ignore").strip()
    e = err.read().decode(errors="ignore").strip()
    code = out.channel.recv_exit_status()
    if show:
        print(f"  [{cmd[:60]}] exit={code}" + (f" :: {o[:120]}" if o else "")
              + (f" ERR:{e[:120]}" if e and code else ""), flush=True)
    return code, o, e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default=None,
                    help="可选；省略时优先使用 SSH 密钥认证")
    ap.add_argument("--skip-web", action="store_true")
    args = ap.parse_args()

    print("═" * 50, flush=True)
    print("① 连接与探环境", flush=True)
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(args.host, username=args.user, password=args.password,
                timeout=15)
    code, osinfo, _ = run(ssh, "cat /etc/os-release | head -2; uname -m; free -h | head -2; df -h / | tail -1", show=False)
    print(osinfo, flush=True)
    code, py, _ = run(ssh, "python3 --version 2>&1; pip3 --version 2>&1 | head -1", show=False)
    print("python:", py, flush=True)
    code, nd, _ = run(ssh, "node --version 2>&1", show=False)
    print("node:", nd, flush=True)

    print("═" * 50, flush=True)
    print("② 服务器装依赖", flush=True)
    is_yum = ("Alibaba" in osinfo or "Anolis" in osinfo or "CentOS" in osinfo
              or "Red Hat" in osinfo)
    if is_yum:
        run(ssh, "dnf install -y -q python3.11 python3.11-pip sqlite curl || "
                 "yum install -y -q python3.11 python3.11-pip sqlite curl",
            timeout=600)
        run(ssh, "python3.11 -m pip install -q --upgrade pip", timeout=300)
        run(ssh, "python3.11 -m pip install -q numpy onnxruntime", timeout=600)
        code, pv, _ = run(ssh, "python3.11 --version", show=False)
        print("python3.11:", pv, flush=True)
        PY = "/usr/bin/python3.11"
        if not args.skip_web and not nd.startswith("v"):
            # Node 20（Next 15 需要 >=18.18）：nodesource 支持 RHEL 系
            run(ssh, "curl -fsSL https://rpm.nodesource.com/setup_20.x | bash -",
                timeout=300)
            run(ssh, "dnf install -y -q nodejs || yum install -y -q nodejs",
                timeout=300)
    else:
        run(ssh, "apt-get update -qq", timeout=300)
        run(ssh, "apt-get install -y -qq python3-pip sqlite3 curl", timeout=600)
        run(ssh, "pip3 install -q numpy onnxruntime", timeout=600)
        PY = "/usr/bin/python3"
        if not args.skip_web and not nd.startswith("v"):
            run(ssh, "curl -fsSL https://deb.nodesource.com/setup_20.x | bash -",
                timeout=300)
            run(ssh, "apt-get install -y -qq nodejs", timeout=300)

    print("═" * 50, flush=True)
    print("③ 本地打包", flush=True)
    tmp = Path(tempfile.mkdtemp())
    core_tgz = tmp / "brain_core.tgz"
    with tarfile.open(core_tgz, "w:gz") as tf:
        for p in CORE_SRC.rglob("*"):
            if "__pycache__" in str(p) or p.name.endswith(".pyc"):
                continue
            tf.add(p, arcname=str(p.relative_to(CORE_SRC.parent)))
    print(f"  大脑包：{core_tgz.stat().st_size/1e6:.1f} MB", flush=True)

    web_tgz = None
    if not args.skip_web and STANDALONE.exists():
        web_tgz = tmp / "tj_web.tgz"
        import subprocess
        # standalone + 静态资源（.next/static 与 public 必须放回 .next/ 与顶层）
        staging = tmp / "web_stage"
        subprocess.run(["cp", "-R", str(STANDALONE), str(staging)], check=True)
        static_src = TJ / "apps/web/.next/static"
        if static_src.exists():
            subprocess.run(["mkdir", "-p", str(staging / ".next")], check=True)
            subprocess.run(["cp", "-R", str(static_src),
                            str(staging / ".next/static")], check=True)
        pub = TJ / "apps/web/public"
        if pub.exists():
            subprocess.run(["cp", "-R", str(pub), str(staging / "public")],
                           check=True)
        with tarfile.open(web_tgz, "w:gz") as tf:
            tf.add(staging, arcname="web")
        print(f"  Web 包：{web_tgz.stat().st_size/1e6:.1f} MB", flush=True)

    # journal.db 骨架：schema + 默认文件夹，零业务数据
    import sqlite3
    skeleton = tmp / "journal.db"
    src = sqlite3.connect(str(LOCAL_JOURNAL))
    dst = sqlite3.connect(str(skeleton))
    for row in src.execute(
            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%'"):
        dst.execute(row[0])
    cols = [r[1] for r in src.execute("PRAGMA table_info(folders)")]
    qmarks = ",".join("?" * len(cols))
    for row in src.execute("SELECT * FROM folders"):
        dst.execute(f"INSERT INTO folders VALUES({qmarks})", tuple(row))
    dst.commit()
    tables = [r[0] for r in dst.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")]
    n = {t: dst.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}
    dst.close()
    src.close()
    print(f"  journal 骨架（零业务数据）：{sum(n.values())} 行 / {len(n)} 表",
          flush=True)

    print("═" * 50, flush=True)
    print("④ 上传", flush=True)
    sftp = ssh.open_sftp()
    try:
        run(ssh, "mkdir -p <BRAIN_HOME>/core /opt/trade-journal/web", show=False)
        sftp.put(str(core_tgz), "/tmp/brain_core.tgz")
        run(ssh, "cd <BRAIN_HOME> && tar xzf /tmp/brain_core.tgz && rm /tmp/brain_core.tgz")
        if web_tgz:
            sftp.put(str(web_tgz), "/tmp/tj_web.tgz")
            run(ssh, "cd /opt/trade-journal && tar xzf /tmp/tj_web.tgz && "
                     "rm /tmp/tj_web.tgz")
            # 关键修复（2026-11-26）：monorepo standalone 的 static 必须同时
            # 放在 standalone 根与应用目录两处——Next 从应用目录读静态。
            # cp -R 到已存在的目录会嵌套 static/static（2026-11-26 抓到的根因）——
            # 必须先删后拷，dst 不存在时 cp -R 才是"放进去"语义。
            run(ssh, "rm -rf /opt/trade-journal/web/Desktop/*/trade-journal/apps/web/.next/static && "
                     "cp -R /opt/trade-journal/web/.next/static "
                     "/opt/trade-journal/web/Desktop/*/trade-journal/apps/web/.next/static")
        sftp.put(str(skeleton), "/opt/trade-journal/journal.db")
    finally:
        sftp.close()

    print("═" * 50, flush=True)
    print("⑤ systemd 服务", flush=True)
    units = {
        "mk-resident.service": f"""[Unit]
Description=Electron person resident (memory + trading)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=<BRAIN_HOME>/core
ExecStart=PYTHON_BIN -m mk.resident --db <BRAIN_HOME>/core/memory.db --tick 60 --max-minutes 43200
Environment=TRADING_ON=1
Environment=AUTONOMY_GOAL=1
Environment=TRADING_JOURNAL_DB=/opt/trade-journal/journal.db
Restart=always
RestartSec=10
StandardOutput=append:/var/log/mk-resident.log
StandardError=append:/var/log/mk-resident.err

[Install]
WantedBy=multi-user.target
""",
        "mk-journal-web.service": """[Unit]
Description=Trade journal web (交易复盘网页版)
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/trade-journal/web
ExecStart=/usr/bin/node server.js
Environment=PORT=3000
Environment=HOSTNAME=0.0.0.0
Environment=JOURNAL_DATA_DIR=/opt/trade-journal
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
""",
    }
    sftp = ssh.open_sftp()
    for name, body in units.items():
        body = body.replace("PYTHON_BIN", PY)
        with sftp.open(f"/etc/systemd/system/{name}", "w") as f:
            f.write(body)
    sftp.close()
    run(ssh, "systemctl daemon-reload")
    run(ssh, "systemctl enable mk-resident mk-journal-web")

    print("═" * 50, flush=True)
    print("⑥ 环境开关 + 首拍验证", flush=True)
    # 开关写进 memory.db（resident 首启读）
    init_py = (
        "import sys; sys.path.insert(0,'<BRAIN_HOME>/core');"
        "from mk.kernel import MiniKernel;"
        "k = MiniKernel('<BRAIN_HOME>/core/memory.db');"
        "k.kv_set('autonomy.goal','1');"
        "k.kv_set('trading.on','1');"
        "k.kv_set('homeo.on','1');"
        "k.kv_set('idle.night','1');"
        "k.kv_set('goal.on','1');"
        "print('switches on')"
    )
    run(ssh, f"cd <BRAIN_HOME>/core && {PY} -c \"{init_py}\"", timeout=120)
    # 手动一拍：persona 引导 + 交易写账户
    boot_script = (
        "import sys; sys.path.insert(0,'.');"
        "from mk.kernel import MiniKernel;"
        "from mk import trading, persona;"
        "k = MiniKernel('<BRAIN_HOME>/core/memory.db');"
        "print('persona:', persona.boot(k));"
        "import json;"
        "r = trading.cycle(k);"
        "print('trading:', json.dumps({x: r.get(x) for x in "
        "('src','price','action','skipped')}, ensure_ascii=False))"
    )
    code, o, e = run(ssh, f"cd <BRAIN_HOME>/core && timeout 150 {PY} -c "
                     f"'{boot_script}'", timeout=180, show=False)
    print(o or e, flush=True)
    code, o, _ = run(ssh, "sqlite3 /opt/trade-journal/journal.db "
                     "\"SELECT id,name FROM accounts;\" 2>/dev/null", show=False)
    print("journal.db 账户:", o or "（首笔成交后出现）", flush=True)

    print("═" * 50, flush=True)
    print("⑦ 启动常驻", flush=True)
    run(ssh, "systemctl start mk-journal-web", timeout=60)
    time.sleep(3)
    code, o, _ = run(ssh, "curl -s -o /dev/null -w '%{http_code}' "
                     "http://127.0.0.1:3000", show=False)
    print(f"Web 本机探活：HTTP {o}", flush=True)
    run(ssh, "systemctl start mk-resident", timeout=60)
    time.sleep(3)
    run(ssh, "systemctl is-active mk-resident mk-journal-web", show=False)
    code, o, _ = run(ssh, "systemctl is-active mk-resident; systemctl is-active mk-journal-web", show=False)
    print("服务状态：", o.replace("\n", " / "), flush=True)

    print("═" * 50, flush=True)
    print(f"完成。访问：http://{args.host}:3000（需在阿里云安全组放行 3000 端口）",
          flush=True)
    print("日志：/var/log/mk-resident.log · journalctl -u mk-journal-web", flush=True)
    print("提醒：改掉 SSH 密码 / 换成密钥登录。", flush=True)
    ssh.close()


if __name__ == "__main__":
    main()
