import re
from playwright.sync_api import sync_playwright
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

def sim_t(txt):
    m = re.search(r"t\s*=?\s*([0-9.]+)", txt or "")
    return float(m.group(1)) if m else None

with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=EDGE, headless=True,
        args=["--no-proxy-server"], timeout=60000)
    p = b.new_page(viewport={"width": 900, "height": 950})
    errs = []
    p.on("pageerror", lambda e: errs.append(str(e)[:150]))
    p.goto("http://127.0.0.1:8765/", wait_until="domcontentloaded", timeout=15000)

    chip = ""
    for _ in range(40):
        chip = p.evaluate("document.getElementById('link')?.textContent || ''")
        if "LIVE" in chip or "LOCAL" in chip: break
        p.wait_for_timeout(500)
    print("CHIP:", chip, flush=True)
    assert "LIVE" in chip, repr(chip)

    # ensure unpaused (previous runs may leave pause=true in the hub)
    p.evaluate("""fetch('/ctrl',{method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({ctrl:[0,0,0,0,0,0],pause:false})})""")
    p.wait_for_timeout(1200)
    t0 = sim_t(p.evaluate("document.getElementById('clock').textContent"))
    print("T0:", t0, flush=True)
    assert t0 is not None

    # command elbow +0.3 rad via keyboard
    p.keyboard.press("3")
    for _ in range(15):
        p.keyboard.press("ArrowRight")
    p.wait_for_timeout(2000)
    cmd = p.evaluate("document.getElementById('cmdq').textContent")
    t1 = sim_t(p.evaluate("document.getElementById('clock').textContent"))
    print("CMD:", cmd, "| T1:", t1, flush=True)

    # pause: time must freeze
    p.click("#bPause")
    p.wait_for_timeout(600)
    tp1 = sim_t(p.evaluate("document.getElementById('clock').textContent"))
    p.wait_for_timeout(1500)
    tp2 = sim_t(p.evaluate("document.getElementById('clock').textContent"))
    print("PAUSE t:", tp1, "->", tp2, flush=True)

    p.screenshot(path="web_viewer/_verify_remote.png", full_page=True)

    assert t1 is not None and t1 > t0 + 1.0, f"sim time not advancing {t0}->{t1}"
    assert "0.30" in cmd or "0.3" in cmd, f"elbow cmd not sent: {cmd}"
    assert tp2 is not None and abs(tp2 - tp1) < 0.05, f"pause failed {tp1}->{tp2}"
    assert not errs, errs
    print("REMOTE_VERIFY_OK", flush=True)
    b.close()
