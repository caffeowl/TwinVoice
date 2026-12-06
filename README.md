# TwinVoice by TerminalIQ

Voice-first physics digital twin agent for the *Build with Gemini* hackathon (Open Innovation: Real-World Voice AI with Google Gemini).

Engineers ask "what if" questions about a pump loop by voice or text (English, Hindi or mixed). **Gemini** understands the question, calls tools and explains the result; a **physics solver** computes every number, with an uncertainty range. The twin also checks real recorded sensor data against a learned healthy envelope and flags faults.

## What works in this prototype
| Feature | Status |
|---|---|
| Pump-loop physics model (pump curve + loop resistance), Monte Carlo uncertainty | Working |
| Healthy envelope learned from the first 300 s of each recording; fault alarm on flow | Working, evaluated on 20 SKAB valve-fault recordings |
| What-if tool: speed and valve-resistance changes, flow/pressure impact, risk flags | Working (simulation only) |
| Diagnosis: infer valve-resistance increase from a measured flow drop | Working |
| Gemini agent with tool calling, replies in the user's language | Working when `GEMINI_API_KEY` is set |
| Voice in/out | Browser speech recognition and speech synthesis (Chrome/Edge). **Not** the Gemini Live API |
| Maintenance ticket | Mock; stays PENDING until a person clicks Approve; not sent anywhere |
| Offline mode | Without a key, a keyword parser answers what-ifs so the UI still runs (labelled in the app) |

## Measured result (run `python -c "import twin; print(twin.benchmark())"`)
20 SKAB valve-fault files: **19 detected**, mean false-flag fraction before the fault **0.1%**, median detection delay **44 s**. Calibration uses the start of the same recording, and thresholds were chosen on this data, so treat it as a prototype result, not a general accuracy claim.

## Honest limits
- Pump-curve slope is an **assumed range**, not fitted. Minimum-flow and maximum-pressure limits are assumptions.
- SKAB has no speed changes, so speed what-ifs are **not verified** against data. Only fault detection is.
- Replay uses recorded data; there is no live sensor feed.
- Built with the Gemini API. We did not use Gemini Enterprise features.
- Planned, not built: machine-sound add-on, other assets (motors, compressors, HVAC), multi-agent split, Gemini Live API.

## Run locally
```
pip install -r requirements.txt
export GEMINI_API_KEY=your_key      # from aistudio.google.com; never commit it
uvicorn app:app --port 8000
```
## Deploy (Render, free)
New > Web Service > connect this repo > Runtime: Docker > add environment variable `GEMINI_API_KEY` > Deploy. (Free services sleep; open the link a minute before a demo.)

## Data and licence
Data: Skoltech Anomaly Benchmark (SKAB), valve1 and valve2 recordings, GPL-3.0, by Katser and Kozitsin, https://github.com/waico/SKAB. This project is released under GPL-3.0 accordingly.
