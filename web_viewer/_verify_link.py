from playwright.sync_api import sync_playwright
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=EDGE, headless=True,
        args=["--no-proxy-server"], timeout=60000)
    p = b.new_page(viewport={"width": 1360, "height": 820})
    errs = []
    p.on("pageerror", lambda e: errs.append(str(e)[:120]))
    p.goto("http://127.0.0.1:8765/", wait_until="domcontentloaded", timeout=20000)

    # wait for LIVE (bridge connected)
    live = False
    for _ in range(60):
        chip = p.evaluate("document.getElementById('modeChip')?.textContent || ''")
        if chip == "LIVE":
            live = True; break
        p.wait_for_timeout(500)
    print("MODE:", chip, "| live:", live, flush=True)
    assert live, f"bridge not live, chip={chip}"

    q0 = p.evaluate("document.getElementById('info').textContent")
    print("QPOS0:", q0, flush=True)

    # move slider 2 (shoulder_lift) via JS input event
    p.evaluate("""() => {
        const sl = document.getElementById('s1');
        sl.value = -60;
        sl.dispatchEvent(new Event('input', {bubbles:true}));
    }""")
    p.wait_for_timeout(1500)

    ctrl_http = p.evaluate("fetch('/ctrl').then(r=>r.json())")
    q1 = p.evaluate("document.getElementById('info').textContent")
    print("CTRL sent:", ctrl_http, flush=True)
    print("QPOS1:", q1, flush=True)

    # native viewer should have executed: lift qpos moves away from 0
    p.screenshot(path="web_viewer/_verify_link.png")

    assert abs(ctrl_http[1]) > 0.1, "ctrl not delivered"
    assert q0 != q1, "native qpos did not change after command"
    page_errs = [e for e in errs if 'pageerror' in e or True]
    assert not errs, errs
    print("LINK_VERIFY_OK", flush=True)
    b.close()
