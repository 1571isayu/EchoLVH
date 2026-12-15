"""「問 AI」對話：帶著完整量測結果、報告與最近幾輪對話，讓 Gemini 能針對「這一份結果」回答追問。

v1 只送「問題 + 三個數字」，150 字、沒有對話記憶 → 只能回答名詞解釋。
v2（本檔）：
  1. 對話記憶：App 送最近幾輪對話，可以追問「那這樣要怎麼辦？」
  2. 完整脈絡：門檻、哪道牆超過、比例尺、信心度、型態分類、白話版報告
  3. 衛教知識：正常範圍、肥厚型態、常見原因、常見後續檢查、回診可問的問題
  4. 數字檢查：回答裡的小數必須來自量測結果或衛教知識；不一致重寫一次，再失敗改用保守回覆
"""
import json
import time

from . import config, report

MAX_TURNS = 8          # 最多帶最近 8 則訊息（約 4 輪）
MAX_CHARS = 800        # 每則訊息最多字數
REPORT_CHARS = 500     # 白話報告只帶前面一段（太長會拖慢回應）

# 盡量少「思考」：gemini-3.5-flash-lite 不接受 thinking_budget=0，但可能接受 thinking_level。
# 第一次被拒（400）就記住，之後不再送，避免每題多一次失敗的請求。
_LEVEL_OK: bool | None = None

KNOWLEDGE = """【衛教知識（一般知識，可引用；不是針對使用者的診斷）】
- 量的是胸骨旁長軸切面、舒張末期（心臟最放鬆、最大的時候）。
- IVSd 心室中隔：左右心室中間的牆。LVPWd 左心室後壁：左心室後面的牆。LVIDd 左心室內徑：左心室腔室的寬度。
- RWT 相對壁厚 = 2 × LVPWd ÷ LVIDd，代表牆相對於腔室有多厚；本系統以 0.42 為界。
- 本系統的牆厚門檻 1.1 cm 參考 ASE/EACVI 2015 指引：成人心壁厚度正常範圍約男性 0.6–1.0 cm、女性 0.6–0.9 cm。
  指引中左心室內徑正常範圍約男性 4.2–5.8 cm、女性 3.8–5.2 cm。
- 醫師正式判斷左心室肥大看的是「左心室質量」（需要身高體重換算體表面積），本 App 沒有計算，只用牆厚初步篩檢。
- 型態（一般分類）：牆厚 + RWT 偏高 → 向心型增厚；牆不厚但 RWT 偏高 → 向心型重塑；
  腔室變大、RWT 正常 → 離心型（本 App 無法判斷，需要左心室質量）。
- 心壁變厚常見原因（一般知識，不代表使用者就是）：長期高血壓、主動脈瓣狹窄、肥厚型心肌病變、
  類澱粉沉積症、運動員心臟（長期高強度訓練）。
- 醫師常見的後續安排（一般而言，實際由醫師決定）：量血壓、心電圖、完整心臟超音波（含其他切面與左心室質量）、
  抽血檢查，必要時心臟磁振造影；並定期追蹤。
- 回診時可以問醫師：我的牆厚是哪一種型態？需要計算左心室質量嗎？可能的原因是什麼？多久要追蹤一次？
- 出現胸痛、呼吸困難、暈倒、心悸明顯時，應盡快就醫。"""

# 衛教知識裡出現的數字（允許在回答中引用）
KNOWLEDGE_NUMBERS = {0.6, 1.0, 0.9, 1.1, 0.42, 4.2, 5.8, 3.8, 5.2, 0.32}

RULES = """你是 EchoLVH 小助手的心臟超音波衛教助理，用繁體中文回答使用者對「這一份量測結果」的追問。
規則：
1. 先直接回答問題，再補充重點；可以條列（用「•」開頭），不要用 Markdown 符號（例如 **、*、#），全文 200 字以內，用一般人聽得懂的話，專有名詞第一次出現時加括號解釋。
2. 提到使用者的數字時，只能照抄【量測結果】裡的數字；一般知識的數字只能用【衛教知識】裡的。不可自行計算新數字。
3. 可以根據對話紀錄回答追問（例如「那這樣要怎麼辦」「剛剛說的原因」）。
4. 不做診斷、不推測「你就是某種病」、不給用藥或治療建議；可以說明一般常見原因與醫師常見的後續檢查，並建議回診詢問醫師。
5. 若比例尺是估計值或信心度偏低，回答涉及公分數值時要提醒僅供參考。
6. 問題與心臟或這份結果無關時，禮貌說明你只能回答這份量測結果相關的問題。"""


def geometry(result: dict) -> str:
    thick = bool(result.get("thick_walls"))
    high = bool(result.get("rwt_increased"))
    if thick and high:
        return "牆厚超過門檻且 RWT 偏高（型態上屬於向心型增厚）"
    if thick:
        return "牆厚超過門檻，RWT 未偏高"
    if high:
        return "牆厚未超過門檻，但 RWT 偏高（型態上屬於向心型重塑）"
    return "牆厚與 RWT 都沒有超過本系統門檻"


def build_context(result: dict) -> str:
    keep = ("measurements_cm", "rwt", "lvh_suspected", "thick_walls", "rwt_increased",
            "thresholds", "scale_source", "low_confidence")
    data = {k: result[k] for k in keep if k in result}
    data["型態"] = geometry(result)
    parts = ["【量測結果】", json.dumps(data, ensure_ascii=False)]
    plain = (result.get("report") or {}).get("plain")
    if plain:
        parts += ["【已提供給使用者的白話報告（節錄）】", plain[:REPORT_CHARS]]
    return "\n".join(parts)


def check_answer(text: str, result: dict) -> list[str]:
    try:
        base = report.allowed_numbers(result)
    except (KeyError, TypeError, ValueError):
        base = set()
    ok = base | {round(v, 2) for v in KNOWLEDGE_NUMBERS} \
        | {round(v * 10, 1) for v in KNOWLEDGE_NUMBERS}
    return [n for n in report.NUM_RE.findall(text) if round(float(n), 2) not in ok]


def _contents(types, history: list[dict], question: str):
    msgs = []
    for m in (history or [])[-MAX_TURNS:]:
        text = str(m.get("text", ""))[:MAX_CHARS].strip()
        if not text:
            continue
        role = "user" if m.get("role") == "user" else "model"
        msgs.append(types.Content(role=role, parts=[types.Part(text=text)]))
    while msgs and msgs[0].role != "user":      # Gemini 要求第一則是 user
        msgs.pop(0)
    msgs.append(types.Content(role="user", parts=[types.Part(text=question[:MAX_CHARS])]))
    return msgs


def answer(question: str, result: dict | None, history: list[dict] | None) -> dict:
    if not config.GEMINI_API_KEY:
        return {"answer": "目前沒有設定 Gemini API key，暫時無法回答問題。", "source": "none"}
    result = result or {}
    from google import genai
    from google.genai import types
    sys = "\n\n".join([RULES, build_context(result) if result.get("measurements_cm") else "（沒有量測結果）", KNOWLEDGE])
    client = genai.Client(api_key=config.GEMINI_API_KEY,
                          http_options=types.HttpOptions(timeout=config.GEMINI_TIMEOUT_S * 1000))
    contents = _contents(types, history, question)
    global _LEVEL_OK
    t0 = time.time()
    try:
        for attempt in range(2):
            kw = {"system_instruction": sys, "temperature": 0.4, "max_output_tokens": 600}
            if _LEVEL_OK is not False:
                kw["thinking_config"] = types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
            cfg = report.gemini_config(types, **kw)
            resp, mode, model = report.call_gemini(client, types, contents, cfg)
            if "thinking_config" in kw:
                _LEVEL_OK = (mode == "full")
            text = (resp.text or "").strip()
            bad = check_answer(text, result) if result.get("measurements_cm") else []
            secs = round(time.time() - t0, 2)
            print(f"[chat] {secs}s model={model} mode={mode} attempt={attempt + 1} "
                  f"check={'pass' if not bad else 'fail'}", flush=True)
            if not bad:
                return {"answer": text, "source": "gemini", "model": model, "number_check": "pass",
                        "seconds": secs, "attempts": attempt + 1}
            contents = contents + [
                types.Content(role="model", parts=[types.Part(text=text)]),
                types.Content(role="user", parts=[types.Part(text=(
                    f"你的回答出現了量測結果與衛教知識裡沒有的數字：{', '.join(bad)}。"
                    "請重新回答剛剛的問題，數字只能照抄提供的資料。"))]),
            ]
        return {"answer": "這題我沒辦法確保數字正確，建議以報告內容為準，並直接詢問醫師。",
                "source": "fallback", "number_check": "fail", "seconds": round(time.time() - t0, 2)}
    except Exception as e:
        print(f"[chat] error after {round(time.time() - t0, 2)}s: {type(e).__name__}", flush=True)
        return {"answer": "AI 暫時無法回應，請稍後再試。", "source": "error", "error": f"{type(e).__name__}"}


def suggestions(result: dict | None) -> list[str]:
    """依結果給建議問題（App 也有同樣邏輯，這裡給 API 使用者參考）"""
    r = result or {}
    out = []
    if r.get("thick_walls"):
        out += ["心壁變厚常見的原因有哪些？", "回診時可以問醫師什麼？"]
    if r.get("rwt_increased"):
        out.append("RWT 偏高代表什麼？")
    if r.get("scale_source") == "estimated":
        out.append("為什麼公分數值只能參考？")
    if not r.get("lvh_suspected"):
        out.append("這個結果算正常嗎？")
    out += ["什麼是心室中隔？", "醫生通常會再做哪些檢查？"]
    seen, uniq = set(), []
    for q in out:
        if q not in seen:
            seen.add(q); uniq.append(q)
    return uniq[:4]
