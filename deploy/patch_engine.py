"""容器内一次性补丁：引擎日志落盘 + 支持无 RL bot（人当玩家）。

改 /app/openra_env/server/openra_process.py（容器内实际生效的那份）：
  1) Popen 的 stdout/stderr 从 PIPE 改成 /tmp/engine.out|.err —— 否则引擎输出
     全被吞，死因无从排查。
  2) bots 构造改为条件式：config.game.rl_slot 为空 → 不下发 rl-agent，
     那个 slot 就没有 bot，VNC 里的真人可以接手（0.4.1 原代码写死 rl-agent）。
"""
P = "/app/openra_env/server/openra_process.py"

s = open(P, encoding="utf-8").read()

# ① 日志落盘
s = s.replace(
    "stdout=subprocess.PIPE,",
    "stdout=open('/tmp/engine.out','ab'),")
s = s.replace(
    "stderr=subprocess.PIPE,",
    "stderr=open('/tmp/engine.err','ab'),")

# ② bots 条件化
bots_old = 'bots = f"{self.config.rl_slot}:rl-agent"'
bots_new = (
    '_parts = []\n'
    '        if self.config.rl_slot:\n'
    '            _parts.append(f"{self.config.rl_slot}:rl-agent")'
)
assert bots_old in s, "bots line not found"
s = s.replace(bots_old, bots_new)

ai_old = '            bots += f",{self.config.ai_slot}:{actual_type}"'
ai_new = ('            _parts.append(f"{self.config.ai_slot}:{actual_type}")')
assert ai_old in s, "ai append line not found"
s = s.replace(ai_old, ai_new)

# bots 在 if 块之后合一次（放 args 构造前）
args_anchor = "        args = ["
assert args_anchor in s, "args anchor not found"
s = s.replace(args_anchor, '        bots = ",".join(_parts)\n\n' + args_anchor, 1)


# ③ MultiSession：0.4.1 漏了这个参数 → 引擎从不监听 gRPC 端口 →
#    桥永远连不上 → reset 永远返回合成空观察（今天全部空观察的总根因）
if "Launch.MultiSession" not in s:
    anchor = 'f"Game.Mod={self.config.mod}",'
    if anchor in s:
        s = s.replace(anchor, anchor + '\n            f"Launch.MultiSession={self.config.grpc_port}",', 1)
        print("MultiSession added")
    else:
        print("WARN: anchor not found")

open(P, "w", encoding="utf-8").write(s)
print("patch ok")
