"""TwinVoice: voice-first physics digital twin agent (Gemini API + physics solver)."""
import json, os, re, time, uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import twin

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
app = FastAPI(title="TwinVoice")
EVENTS, TICKETS = [], {}

SYSTEM = """You are TwinVoice, a voice assistant for plant engineers. A physics model of a pump loop does ALL calculations.
Rules: (1) Never invent numbers; call a tool for every figure. (2) Reply in the user's language (Hindi, English or mixed), in 2-3 short spoken sentences, no markdown.
(3) Always give the range from the tool and say the result rests on assumed pump constants. A range of zero only means the assumed constants do not affect that result (speed-only changes follow the pump affinity law); real-world uncertainty remains, so NEVER say the uncertainty is zero or the answer is certain. (4) For failure questions use run_whatif or diagnose_flow_drop.
(5) To check real data use analyze_replay (recorded SKAB pump-testbed data, not live). (6) propose_ticket only creates a PENDING ticket; tell the user a human must press Approve. Never say it is approved.
(7) If a result says outside validated range, say it is unreliable."""

def run_whatif(speed_change_pct: float = 0.0, valve_resistance_change_pct: float = 0.0) -> dict:
    """Simulate the pump loop. speed_change_pct: pump speed change in percent (e.g. -10). valve_resistance_change_pct: increase in loop/valve resistance in percent (e.g. 50 for a valve closing further)."""
    r = twin.whatif(speed_change_pct, valve_resistance_change_pct); EVENTS.append({"type": "whatif", "data": r}); return r

def diagnose_flow_drop(flow_drop_pct: float) -> dict:
    """Given a measured flow drop in percent at constant speed, estimate the valve/line resistance increase that explains it."""
    r = twin.diagnose_flow_drop(flow_drop_pct); EVENTS.append({"type": "diagnose", "data": r}); return r

def analyze_replay(run_id: str) -> dict:
    """Check a recorded SKAB experiment (e.g. 'valve1/1') against the healthy envelope. Returns detection time, delay and measured flow drop."""
    r = twin.summary(run_id); EVENTS.append({"type": "replay", "data": {"run_id": run_id}}); return r

def list_replays() -> dict:
    """List the recorded experiments available, plus overall detection results across all of them."""
    return {"runs": twin.list_runs(), "benchmark": twin.benchmark()}

def propose_ticket(title: str, details: str) -> dict:
    """Create a PENDING maintenance ticket. A human must approve it in the interface."""
    tid = uuid.uuid4().hex[:6]; t = {"id": tid, "title": title, "details": details, "status": "PENDING APPROVAL"}
    TICKETS[tid] = t; EVENTS.append({"type": "ticket", "data": t}); return t

TOOLS = [run_whatif, diagnose_flow_drop, analyze_replay, list_replays, propose_ticket]

class Chat(BaseModel):
    message: str
    history: list[dict] = []

def offline(msg):
    """Keyword fallback used only when no Gemini key is set (clearly labelled in the UI)."""
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", msg)]
    n = nums[0] if nums else 10.0; low = msg.lower()
    if "speed" in low:
        sign = -1 if any(w in low for w in ("kam", "reduce", "lower", "decrease", "drop", "slow")) else 1
        r = run_whatif(speed_change_pct=sign * abs(n)); return f"(offline mode) Speed {sign*abs(n):+.0f}%: flow about {r['flow_change_pct']['median']}%, pressure about {r['pressure_change_pct']['median']}%. Constants are assumed."
    if "valve" in low or "resist" in low:
        r = run_whatif(valve_resistance_change_pct=abs(n)); return f"(offline mode) Resistance +{abs(n):.0f}%: flow about {r['flow_change_pct']['median']}%, pressure about {r['pressure_change_pct']['median']}%. " + " ".join(r["risks"])
    s = analyze_replay("valve1/1"); return f"(offline mode) Replay valve1/1: fault at {s['onset_s']} s, first alarm at {s['first_alarm_s']} s."

@app.post("/api/chat")
def chat(c: Chat):
    EVENTS.clear()
    if not KEY:
        return {"reply": offline(c.message), "events": list(EVENTS), "mode": "offline"}
    from google import genai
    from google.genai import types
    cl = genai.Client(api_key=KEY)
    contents = [types.Content(role=h["role"], parts=[types.Part(text=h["text"])]) for h in c.history[-8:]]
    contents.append(types.Content(role="user", parts=[types.Part(text=c.message)]))
    try:
        r = cl.models.generate_content(model=MODEL, contents=contents,
            config=types.GenerateContentConfig(system_instruction=SYSTEM, tools=TOOLS, temperature=0.2))
        return {"reply": r.text or "Sorry, I could not produce an answer.", "events": list(EVENTS), "mode": "gemini"}
    except Exception as e:
        raise HTTPException(502, f"Gemini call failed: {type(e).__name__}: {str(e)[:200]}")

@app.get("/api/runs")
def runs(): return twin.list_runs()

@app.get("/api/replay/{a}/{b}")
def rep(a: str, b: str):
    try: return twin.replay(f"{a}/{b}")
    except ValueError as e: raise HTTPException(404, str(e))

@app.get("/api/benchmark")
def bench(): return twin.benchmark()

@app.post("/api/ticket/{tid}/approve")
def approve(tid: str):
    t = TICKETS.get(tid)
    if not t: raise HTTPException(404, "no such ticket")
    t["status"] = "APPROVED (mock ticket, not sent anywhere)"; t["approved_at"] = time.strftime("%H:%M:%S")
    with open("tickets.jsonl", "a") as f: f.write(json.dumps(t) + "\n")
    return t

@app.get("/api/health")
def health(): return {"ok": True, "gemini_key_set": bool(KEY), "model": MODEL}

app.mount("/static", StaticFiles(directory="static"), name="static")
@app.get("/")
def index(): return FileResponse("static/index.html")
