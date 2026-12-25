"""image_search v2.5.0 离线回归（不访问外网）。

    KIRA_FW=/path/to/KiraAI python3 tests/test_v250_audit.py
"""
import asyncio
import base64
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

_TMP = tempfile.mkdtemp(prefix="is_v250_")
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

from core.chat import MessageChain
from core.chat.message_elements import Image, Sticker, Text, Reply
from core.chat.message_utils import KiraIMMessage, KiraMessageEvent, KiraMessageBatchEvent
from core.chat.session import Session, User
from core.adapter.adapter_info import AdapterInfo
from core.agent.tool import ToolSet, BaseTool
from core.prompt_manager import Prompt
from core.provider import LLMRequest
from core.utils import path_utils
from PIL import Image as PILImage

def _make_test_image(path):
    buf = io.BytesIO()
    PILImage.new("RGB", (64, 48), (180, 40, 40)).save(buf, format="JPEG", quality=90)
    Path(path).write_bytes(buf.getvalue())
    return buf.getvalue()


spec = importlib.util.spec_from_file_location("is_v250", ROOT / "main.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

FAILS = []


def check(label, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + label + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(label)
    return cond


def load_cfg(overrides=None):
    schema = json.loads((ROOT / "schema.json").read_text(encoding="utf-8"))
    cfg = {}
    for k, v in schema.items():
        if isinstance(v, dict) and v.get("type") == "section":
            cfg[k] = {fk: fv.get("default") for fk, fv in (v.get("fields") or {}).items()}
    for sec, vals in (overrides or {}).items():
        cfg.setdefault(sec, {}).update(vals)
    return cfg


class Ctx:
    def __init__(self, data_dir):
        self._d = Path(data_dir)
        self.sent = []
        self.config = None

    def get_plugin_data_dir(self):
        self._d.mkdir(parents=True, exist_ok=True)
        return self._d

    async def send_message_chain(self, sid, chain):
        self.sent.append((sid, chain))
        return None


def make_plugin(overrides=None, data_dir=None):
    ctx = Ctx(data_dir or os.path.join(_TMP, "pdata"))
    p = mod.ImageSearchPlugin(ctx, load_cfg(overrides))
    return p


class FakeResp:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload or {}
        self.text = json.dumps(self._payload)
        self.headers = {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"http {self.status_code}")


class FakeHttp:
    def __init__(self, payload=None, status=200):
        self.payload = payload or {}
        self.status = status

    async def post(self, *a, **kw):
        return FakeResp(self.status, self.payload)

    async def get(self, *a, **kw):
        return FakeResp(self.status, self.payload)


async def main():
    print("═══ 1) schema / manifest / 默认配置")
    schema = json.loads((ROOT / "schema.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    check("manifest version 2.5.0", manifest.get("version") == "2.5.0", manifest.get("version"))
    ds = schema["section_deepseek"]["fields"]
    for key in ("deepseek_search_enabled", "deepseek_search_base_url", "deepseek_search_timeout", "deepseek_search_in_tool", "deepseek_search_top_n"):
        check(f"schema deepseek.{key}", key in ds)
    check("schema basic.fast_engines_first", "fast_engines_first" in schema["section_basic"]["fields"])
    check("schema basic.tool_search_budget", "tool_search_budget" in schema["section_basic"]["fields"])
    check("schema baidu.baidu_fetch_titles", "baidu_fetch_titles" in schema["section_baidu"]["fields"])
    check("schema command.forward_timeout_fallback", "forward_timeout_fallback" in schema["section_command"]["fields"])
    check("no deepseek_search_synthesize", "deepseek_search_synthesize" not in ds)
    p = make_plugin()
    await p.initialize()
    check("default top_n=5", p.deepseek_search_top_n == 5)
    check("default enable search", p.enable_deepseek_search is True)
    check("default cache 0", p.cache_days == 0)
    check("default fast_engines_first False", p.fast_engines_first is False)
    check("default baidu_fetch_titles True", p.baidu_fetch_titles is True)
    # 存量用户旧配置：缺新键时迁移补默认，不覆盖已有值
    old_cfg = load_cfg()
    for k in ("fast_engines_first", "tool_search_budget"):
        old_cfg["section_basic"].pop(k, None)
    for k in ("deepseek_search_enabled", "deepseek_search_base_url", "deepseek_search_timeout", "deepseek_search_in_tool", "deepseek_search_top_n"):
        old_cfg["section_deepseek"].pop(k, None)
    old_cfg["section_baidu"].pop("baidu_fetch_titles", None)
    old_cfg["section_command"].pop("forward_timeout_fallback", None)
    p_old = mod.ImageSearchPlugin(Ctx(os.path.join(_TMP, "old_data")), old_cfg)
    check("旧配置迁移默认值", p_old.enable_deepseek_search is True and p_old.deepseek_search_top_n == 5 and p_old.baidu_fetch_titles is True and p_old.forward_timeout_fallback is True and p_old.fast_engines_first is False)

    print()
    print("═══ 2) 输出格式：命名/无置信措辞/top_n/条目/百度 URL")
    p = make_plugin({"section_deepseek": {"deepseek_search_top_n": 3}})
    results = {
        "deepseek_search": {"results": [
            {"score": 1.2, "title": "LowOne", "url": "https://a.example/1", "snippet": "s1", "summary": "", "site": "A", "date": "2026-01-01", "authority": 1, "thumb": ""},
            {"score": 0.9, "title": "LowTwo", "url": "https://a.example/2", "snippet": "s2", "summary": "", "site": "A", "date": "", "authority": 1, "thumb": ""},
            {"score": 0.5, "title": "LowThree", "url": "https://a.example/3", "snippet": "s3", "summary": "", "site": "A", "date": "", "authority": 1, "thumb": ""},
            {"score": 0.4, "title": "LowFour", "url": "https://a.example/4", "snippet": "s4", "summary": "", "site": "A", "date": "", "authority": 1, "thumb": ""},
        ]},
        "saucenao": {"results": [
            {"sim": 40.0, "title": "NoLinkTitle", "member": "m", "url": "", "urls": [], "part": "", "source": "WorkName", "characters": "", "material": "", "thumb": ""},
            {"sim": 70.0, "title": "LinkTitle", "member": "m2", "url": "https://sauce.example/1", "urls": ["https://sauce.example/1", "https://sauce.example/2"], "part": "Ch. 1", "source": "LinkTitle", "characters": "c", "material": "mat", "thumb": ""},
        ], "raw_count": 2, "top_sim": 70.0},
        "baidu": {"guesses": ["guess"], "sources": [], "matches": [
            {"url": "https://b.example/1?utm_source=x", "thumb": "", "domain": "b.example", "page_title": "Page Title"},
            {"url": "https://b.example/2", "thumb": "", "domain": "b.example", "page_title": ""},
        ], "page_url": ""},
    }
    txt = p._format_llm(results)
    for bad in ("置信", "无外链", "强相关", "优质"):
        check(f"不含「{bad}」", bad not in txt)
    check("DeepSeek 图搜块存在", "[DeepSeek 图搜] 3条（score 0-3）:" in txt, txt)
    check("top_n=3 截断", "LowThree" in txt and "LowFour" not in txt)
    check("无 URL SauceNAO 条目保留", "NoLinkTitle" in txt and "条目: WorkName" in txt)
    check("SauceNAO 重复条目跳过", "条目: LinkTitle" not in txt)
    check("SauceNAO 多 URL", "sauce.example/2" in txt)
    check("百度页面标题+URL", "Page Title" in txt and "https://b.example/1" in txt and "utm_source" not in txt)
    check("尾部仅为线索", "以上仅为搜索线索" in txt)
    edge = {"iqdb": {"matches": [{"site": None, "sim": None, "url": None}]},
            "tracemoe": {"results": [{"sim": None, "title": None, "episode": None}]}}
    try:
        p._format_llm(edge)
        p._format_user(edge)
        ok_edge = True
    except Exception as e:
        ok_edge = False
        print("edge error:", e)
    check("空字段/None 格式化不崩溃", ok_edge)

    print()
    print("═══ 3) SauceNAO 排序 + 不丢无 URL 条目")
    p = make_plugin({"section_basic": {"max_results": 3}})
    sau_payload = {"header": {"status": 0, "similarity": "0"}, "results": [
        {"header": {"similarity": "40.0", "index_id": 18, "index_name": "nhentai", "thumbnail": ""}, "data": {"source": "Low", "eng_name": "Low Title", "creator": ["a"]}},
        {"header": {"similarity": "70.0", "index_id": 37, "index_name": "MangaDex2", "thumbnail": ""}, "data": {"title": "High", "ext_urls": ["https://md.example/1", "https://mu.example/2"], "artist": "art"}},
        {"header": {"similarity": "60.0", "index_id": 18, "index_name": "nhentai", "thumbnail": ""}, "data": {"source": "Mid", "eng_name": "Mid Title", "creator": ["b"]}},
    ]}
    r = await p._saucenao(FakeHttp(sau_payload), b"x", "x.jpg")
    check("最高相似度排第一", r["results"][0]["sim"] == 70.0 and r["results"][0]["title"] == "High")
    check("无 URL 条目保留", any(not x["urls"] for x in r["results"]))
    check("多 URL 保留", len(r["results"][0]["urls"]) >= 2)
    check("max_results=3", len(r["results"]) == 3)

    print()
    print("═══ 4) DeepSeek Search API 请求体/解析")
    p = make_plugin({"section_deepseek": {"deepseek_key": "k", "deepseek_search_top_n": 4}})
    captured = {}
    class FakePost(FakeHttp):
        async def post(self, url, **kw):
            captured.update({"url": url, **kw})
            return FakeResp(200, {"results": [
                {"rerank_score": 2.1, "title": "T1", "url": "https://x.example/1?utm_source=z", "snippet": "snip1", "summary": "sum1", "site_name": "S1", "date": "2026-01-02T00:00:00+08:00", "authority": 3, "image": {"thumbnail_url": "https://img.example/t.jpg"}},
                {"rerank_score": 1.0, "title": "T2", "url": "https://x.example/2", "snippet": "snip2", "summary": "", "site_name": "S2", "date": None, "authority": -1},
            ]})
    p._deepseek_key = "k"
    res = await p._deepseek_search(FakePost(), b"x", "x.jpg", prepared={"bytes": b"x", "mime": "image/jpeg", "changed": False})
    check("endpoint /v1/tools/search", captured["url"].endswith("/v1/tools/search"), captured.get("url"))
    body = captured.get("json") or {}
    check("type=image_to_image", body.get("type") == "image_to_image")
    check("need_content=False", body.get("need_content") is False)
    check("count=10 (top_n 4 -> max(10,8))", body.get("count") == 10, str(body.get("count")))
    check("base64 无 data 前缀", "base64" in body.get("image", {}) and not str(body["image"]["base64"]).startswith("data:"))
    check("解析 title/score/url", res["results"][0]["title"] == "T1" and res["results"][0]["score"] == 2.1 and "utm_source" not in res["results"][0]["url"])
    check("thumb 解析", res["results"][0]["thumb"] == "https://img.example/t.jpg")

    print()
    print("═══ 5) Sticker / 路径安全 / 自定义 data 目录")
    p = make_plugin()
    await p.initialize()
    img_path = os.path.join(_TMP, "data", "media", "x.jpg")
    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    raw = _make_test_image(img_path)
    st = Sticker(sticker="base64://" + base64.b64encode(raw).decode())
    im = Image(img_path)
    check("_images_in_chain 识别 Sticker", len(p._images_in_chain([st])) == 1)
    check("_images_in_chain 识别 Reply 内 Image", len(p._images_in_chain([Reply("1", chain=MessageChain([im]))])) == 1)
    msg = KiraIMMessage(message_id="m", self_id="1", chain=MessageChain([st]), timestamp=int(time.time()), sender=User("42"), group=None)
    ev = KiraMessageBatchEvent(supported_elements=[], timestamp=int(time.time()), session=Session("qq", "dm", "42"), messages=[msg])
    got, err = await p._resolve_tool_image(ev, 1, "")
    check("Sticker 解析成功", isinstance(got, Sticker), err)
    open(os.path.join(_TMP, "secret.txt"), "w").write("SECRET")
    got, err = await p._resolve_tool_image(ev, 1, os.path.join(_TMP, "secret.txt"))
    check("file_path 非图片拒绝", got is None and ("不允许" in err or "格式" in err or "找不到" in err), err)
    got, err = await p._resolve_tool_image(ev, 1, img_path)
    check("file_path data 内图片接受", isinstance(got, Image), err)
    outside_img = os.path.join(_TMP, "outside_dir", "z.jpg")
    os.makedirs(os.path.dirname(outside_img), exist_ok=True)
    _make_test_image(outside_img)
    got, err = await p._resolve_tool_image(ev, 1, outside_img)
    check("file_path data 外图片也接受", isinstance(got, Image) and got.image == outside_img, err)
    got, err = await p._resolve_tool_image(ev, 1, "data/../secret.txt")
    check("file_path 非图片拒绝（即使路径可达）", got is None, err)
    custom = os.path.join(_TMP, "custom_data")
    os.makedirs(os.path.join(custom, "media"), exist_ok=True)
    shutil.copy(img_path, os.path.join(custom, "media", "y.jpg"))
    path_utils.init_paths(custom)
    got, err = await p._resolve_tool_image(ev, 1, "data/media/y.jpg")
    check("自定义 data 目录 file_path", isinstance(got, Image) and got.image == os.path.join(custom, "media", "y.jpg"), err)
    path_utils.init_paths(None)

    print()
    print("═══ 6) 缓存：部分失败不写 / 成功写 / 指纹 / 坏缓存")
    p = make_plugin({"section_basic": {"cache_days": 7, "timeout": 5}, "section_deepseek": {"deepseek_key": "dummy"}})
    p._cache_file = Path(_TMP) / "cache.json"
    p._cache = {}
    calls = {"s": 0, "b": 0}
    async def ok_search(client, b, f, budget=None, prepared=None):
        calls["s"] += 1
        return {"results": [{"score": 2.5, "title": "X", "url": "https://x.example/a", "snippet": "snip", "summary": "", "site": "s", "date": "", "authority": 2, "thumb": ""}]}
    async def bad_baidu(client, b, f):
        calls["b"] += 1
        raise TimeoutError("baidu")
    p._deepseek_search = ok_search
    p._baidu = bad_baidu
    p.enable_saucenao = p.enable_iqdb = p.enable_tracemoe = p.enable_gemini = False
    p.enable_yandex = p.enable_qwen = p.enable_deepseek = p.enable_serpapi = False
    p.enable_baidu = True
    im = Image(img_path)
    await p._do_search(im, only={"deepseek_search", "baidu"}, channel="command")
    check("部分失败不写缓存", len(p._cache) == 0, str(p._cache))
    async def ok_baidu(client, b, f):
        calls["b"] += 1
        return {"guesses": ["g"], "sources": [], "matches": [], "page_url": ""}
    p._baidu = ok_baidu
    await p._do_search(im, only={"deepseek_search", "baidu"}, channel="command")
    c_before = dict(calls)
    await p._do_search(im, only={"deepseek_search", "baidu"}, channel="command")
    check("完整结果命中缓存", calls == c_before and len(p._cache) == 1, f"{c_before} -> {calls}")
    p.max_results = 3
    await p._do_search(im, only={"deepseek_search", "baidu"}, channel="command")
    check("配置指纹变化未命中", calls["s"] == c_before["s"] + 1)
    p._cache["bad"] = {"v": 2, "ts": "bad", "result": {"llm_text": "a", "user_text": "b"}}
    check("坏 ts 条目被丢弃", p._cache_get("bad") is None)
    p._cache_file.write_text("{bad", encoding="utf-8")
    p._load_cache()
    check("坏缓存文件不崩溃", p._cache == {})

    print()
    print("═══ 7) 命令后台化不阻塞 / 两阶段")
    p = make_plugin({"section_command": {"enable_command": True, "send_forward": False, "command_words": ["/搜图"]}})
    p.ctx = Ctx(os.path.join(_TMP, "cmd_data"))
    await p.initialize()
    stage_calls = []
    async def fake_search(image, only=None, channel="tool", _loaded=None):
        stage_calls.append(tuple(sorted(only)) if only else None)
        await asyncio.sleep(0.05)
        if only and "yandex" in only:
            return {"llm_text": "[Yandex] slow", "user_text": "🔍 以图搜图结果：\n【Yandex识图】\n· slow", "thumb": ""}
        return {"llm_text": "[DeepSeek 图搜] fast", "user_text": "🔍 以图搜图结果：\n【DeepSeek 图搜】fast", "thumb": ""}
    p._do_search = fake_search
    msg = KiraIMMessage(message_id="m1", self_id="1", chain=MessageChain([Text("/搜图"), Image(img_path)]), timestamp=int(time.time()), sender=User("42"), group=None)
    ev = KiraMessageEvent(supported_elements=[], timestamp=int(time.time()), message=msg, adapter=AdapterInfo(enabled=True, adapter_id="a", name="tg", platform="telegram"))
    t0 = time.time()
    await p._handle_im_message(ev)
    check("hook 立刻返回", time.time() - t0 < 0.05, f"{time.time() - t0:.3f}s")
    check("事件 discard/stop", ev.is_stopped and ev.process_strategy == "discard")
    for _ in range(40):
        if not p._bg_tasks:
            break
        await asyncio.sleep(0.05)
    check("两阶段执行", len(stage_calls) == 2, str(stage_calls))
    check("两阶段发送", len(p.ctx.sent) == 2, str(len(p.ctx.sent)))
    await p.terminate()
    check("terminate 清理后台任务", len(p._bg_tasks) == 0)
    # 工具全局 deadline：慢引擎必须被取消
    slow_tasks = {"slow": asyncio.create_task(p._guarded_engine("slow", asyncio.sleep(5), 5))}
    res = await p._run_engine_tasks(slow_tasks, time.monotonic() + 0.15)
    check("全局 deadline 取消慢引擎", isinstance(res.get("slow"), Exception) and "TimeoutError" in str(res["slow"]), str(res))

    print()
    print("═══ 8) inject：工具存在才注入、persist=False、不重复")
    class T(BaseTool):
        name = "search_image"
        description = "x"
        parameters = {}
        async def execute(self, *a, **k):
            return ""
    p = make_plugin()
    await p.initialize()
    req = LLMRequest(messages=[], tool_set=ToolSet())
    req.system_prompt = [Prompt("BASE", "tools", "system")]
    await p.inject(None, req, None)
    check("无工具不注入", req.system_prompt[0].content == "BASE" and req.system_prompt[0].persist is True)
    req2 = LLMRequest(messages=[], tool_set=ToolSet(tools=[T()]))
    req2.system_prompt = [Prompt("BASE", "tools", "system")]
    await p.inject(None, req2, None)
    await p.inject(None, req2, None)
    check("有工具注入一次", req2.system_prompt[0].content.count("必须调用 search_image") == 1, req2.system_prompt[0].content)
    check("tools Prompt persist=False", req2.system_prompt[0].persist is False)

    print()
    print("═══ 9) 压缩不放大（小图保持原样）")
    raw_small = raw
    prep = p._prepare_for_vision(raw_small)
    check("小图不重编码", prep["changed"] is False and prep["bytes"] is raw_small, str(prep["changed"]))

    print()
    if FAILS:
        print(f"✗ 失败 {len(FAILS)} 项: {FAILS}")
        sys.exit(1)
    print("✓ 全部通过")


asyncio.run(main())
