"""image_search：合并转发超时策略 + 可配置 timeout。

    KIRA_FW=/path/to/KiraAI python3 tests/test_forward_timeout.py
"""
import asyncio
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

_TMP = tempfile.mkdtemp(prefix="is_test_")
os.chdir(_TMP)
os.makedirs(os.path.join(_TMP, "data"), exist_ok=True)

CORE = os.environ.get("KIRA_FW", "")
if not CORE or not Path(CORE).exists():
    for cand in (os.getcwd(), "/app", "/opt/KiraAI"):
        if Path(cand, "core").exists():
            CORE = cand
            break
if not CORE or not Path(CORE).exists():
    print("SKIP: 需要设置 KIRA_FW=/path/to/KiraAI")
    sys.exit(0)
if CORE not in sys.path:
    sys.path.insert(0, CORE)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import types

src = (ROOT / "main.py").read_text(encoding="utf-8")
mod = types.ModuleType("is_mod")
exec(compile(src, "main.py", "exec"), mod.__dict__)

FAILS = []


def check(label, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + label + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(label)
    return cond


class FakeClient:
    def __init__(self, mode="ok"):
        self.calls = []
        self.timeouts = []
        self.mode = mode

    async def send_action(self, action, params, timeout=10.0):
        self.calls.append((action, params))
        self.timeouts.append(timeout)
        if self.mode == "timeout":
            raise asyncio.TimeoutError(f"请求 {action} 超时")
        if self.mode == "conn":
            raise ConnectionError(f"NapCat WebSocket 未连接，无法执行 {action}")
        if self.mode == "failed":
            return {"status": "failed", "retcode": 100, "message": "bad"}
        return {"status": "ok", "retcode": 0, "data": {"message_id": 1}}


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class _Sess:
    sid = "qq:gm:12345"


class FakeEvent:
    session_type = "group"
    group_id = 12345
    user_id = 999
    message_id = "m1"
    session = _Sess()
    message = type("M", (), {"self_id": "10001", "message_id": "m1"})()
    reply = None
    adapter = type("A", (), {"name": "qq", "platform": "qq"})()


class FakeProcessor:
    def __init__(self):
        self.sent = []

    async def send_message_chain(self, sid, chain):
        self.sent.append(chain)
        return {"status": "ok", "retcode": 0}


class _Adapter:
    def __init__(self, client):
        self._client = client

    def get_client(self):
        return self._client


class _AdapterMgr:
    def __init__(self, client):
        self._adapter = _Adapter(client)

    def get_adapter(self, name):
        return self._adapter


class FakeCtx:
    def __init__(self, client):
        self.message_processor = FakeProcessor()
        self.adapter_mgr = _AdapterMgr(client)

    async def send_message_chain(self, sid, chain):
        return await self.message_processor.send_message_chain(sid, chain)


def make_plugin(client, forward_timeout=60.0, fallback=True):
    p = mod.ImageSearchPlugin.__new__(mod.ImageSearchPlugin)
    p.ctx = FakeCtx(client)
    p.forward_timeout = forward_timeout
    p.forward_timeout_fallback = fallback
    p.send_thumbnail = False
    p.send_forward = True
    p._forward_uncertain = False
    return p


def make_items():
    return [
        {"title": "测试标题一", "url": "https://example.com/1", "source": "pixiv", "thumb": ""},
        {"title": "测试标题二", "url": "https://example.com/2", "source": "danbooru", "thumb": ""},
    ]


print("═══ 1) 正常：转发成功，只调一次，带 60s")
c = FakeClient("ok")
p = make_plugin(c)
ok = run(p._send_qq_forward(FakeEvent(), make_items(), ""))
check("返回 True", ok is True, repr(ok))
check("只调用 1 次", len(c.calls) == 1, str([a for a, _ in c.calls]))
check("★ 显式传 60s", c.timeouts == [60.0], str(c.timeouts))

print()
print("═══ 2) 超时：只试 1 次，不换 action/fmt 重试，返回 False + uncertain")
c2 = FakeClient("timeout")
p2 = make_plugin(c2)
ok2 = run(p2._send_qq_forward(FakeEvent(), make_items(), ""))
check("超时返回 False", ok2 is False, repr(ok2))
check("★ 只尝试 1 个 action（不重试）", len(c2.calls) == 1, str([a for a, _ in c2.calls]))
check("★ 标记 uncertain", p2._forward_uncertain is True)

print()
print("═══ 3) 超时 + 默认兜底：_send_command_result 发一次纯文本")
c3 = FakeClient("timeout")
p3 = make_plugin(c3, fallback=True)
p3.send_thumbnail = False
run(p3._send_command_result(FakeEvent(), {"user_text": "hello", "thumb": ""}))
check("纯文本兜底 1 次", len(p3.ctx.message_processor.sent) == 1, str(len(p3.ctx.message_processor.sent)))

print()
print("═══ 4) 超时 + 关闭兜底：不重发")
c4 = FakeClient("timeout")
p4 = make_plugin(c4, fallback=False)
run(p4._send_command_result(FakeEvent(), {"user_text": "hello", "thumb": ""}))
check("不发送任何兜底", len(p4.ctx.message_processor.sent) == 0, str(len(p4.ctx.message_processor.sent)))

print()
print("═══ 5) 明确失败（连接断开）→ 换 action 重试后仍失败")
c5 = FakeClient("conn")
p5 = make_plugin(c5)
ok5 = run(p5._send_qq_forward(FakeEvent(), make_items(), ""))
check("返回 False", ok5 is False, repr(ok5))
check("明确失败可以换 action", len(c5.calls) > 1, str([a for a, _ in c5.calls]))

print()
print("═══ 6) forward_timeout 可配置")
c6 = FakeClient("ok")
p6 = make_plugin(c6, forward_timeout=25)
run(p6._send_qq_forward(FakeEvent(), make_items(), ""))
check("传入 25s", c6.timeouts == [25.0], str(c6.timeouts))
c7 = FakeClient("ok")
p7 = make_plugin(c7, forward_timeout=0)
run(p7._send_qq_forward(FakeEvent(), make_items(), ""))
check("0 ⇒ 用框架默认 10s", c7.timeouts == [10.0], str(c7.timeouts))

print()
print("═══ 7) 老核心（无 timeout 形参）自动退回 / 显式 failed 重试")
class OldClient:
    def __init__(self):
        self.calls = []
    async def send_action(self, action, params):
        self.calls.append(action)
        return {"status": "ok", "retcode": 0}

c8 = OldClient()
p8 = make_plugin(c8)
ok8 = run(p8._send_qq_forward(FakeEvent(), make_items(), ""))
check("老核心下仍发送成功", ok8 is True, repr(ok8))

c9 = FakeClient("failed")
p9 = make_plugin(c9)
ok9 = run(p9._send_qq_forward(FakeEvent(), make_items(), ""))
check("显式 failed 返回 False", ok9 is False, repr(ok9))
check("显式 failed 会换 action 重试", len(c9.calls) > 1, str(len(c9.calls)))

print()
if FAILS:
    print(f"✗ 失败 {len(FAILS)} 项: {FAILS}")
    sys.exit(1)
print("✓ 全部通过")
