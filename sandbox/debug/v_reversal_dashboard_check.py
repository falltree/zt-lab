"""
Debug script: inspect V型反转 experiment page on local web dashboard.
Uses Playwright to drive the browser, take a screenshot, and dump table HTML.
Output is printed to stdout (no project data files written).
"""
import sys
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:50168"
SHOT_DIR = Path("/home/falltree/zt-lab/sandbox/debug")
SHOT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[step] {msg}", flush=True)


def dump_html_snippet(node, label, max_len=2000):
    try:
        inner = node.inner_html()
    except Exception as e:
        print(f"[dump:{label}] error: {e}", flush=True)
        return
    print(f"[dump:{label}] len={len(inner)}", flush=True)
    print(inner[:max_len], flush=True)


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1600, "height": 1000})
        page = ctx.new_page()

        # Collect console errors
        console_msgs = []
        page.on("console", lambda m: console_msgs.append(f"{m.type}: {m.text}"))
        page.on("pageerror", lambda e: console_msgs.append(f"pageerror: {e}"))

        log(f"Navigating to {URL}")
        page.goto(URL, wait_until="networkidle", timeout=30000)
        page.wait_for_timeout(1500)

        # Save landing page snapshot for diagnosis
        page.screenshot(path=str(SHOT_DIR / "01_landing.png"), full_page=True)
        log("Saved 01_landing.png")

        # Find sidebar link to experiment page. Try multiple selectors.
        exp_link = None
        candidates = [
            "text=实验页面",
            "text=实验",
            "a:has-text('实验页面')",
            "a:has-text('实验')",
            "nav a:has-text('实验')",
            "[href*='experiment']",
            "[href*='exp']",
        ]
        for sel in candidates:
            try:
                el = page.locator(sel).first
                if el.count() > 0 and el.is_visible():
                    exp_link = el
                    log(f"Found experiment link via selector: {sel}")
                    break
            except Exception:
                continue

        if exp_link is None:
            # Dump nav HTML for diagnosis
            log("Could not find experiment link. Dumping body text.")
            print("--- BODY TEXT (first 3000 chars) ---", flush=True)
            print(page.inner_text("body")[:3000], flush=True)
            browser.close()
            return

        exp_link.click()
        page.wait_for_timeout(2000)
        page.screenshot(path=str(SHOT_DIR / "02_experiment_page.png"), full_page=True)
        log("Saved 02_experiment_page.png")

        # Print current URL
        log(f"Current URL: {page.url}")

        # Find version switch buttons. Look for buttons containing the texts.
        target_texts = ["V4", "V8", "Range v1.1", "跨周期", "V型反转"]
        found_buttons = {}
        for t in target_texts:
            sel = f"button:has-text('{t}')"
            try:
                el = page.locator(sel).first
                if el.count() > 0:
                    found_buttons[t] = el
                    log(f"Found button: {t}")
            except Exception:
                pass

        if "V型反转" not in found_buttons:
            # Try generic role=button / clickable elements
            log("V型反转 button not found via button selector. Trying broader search.")
            for sel in [f"text=V型反转", f"[role='button']:has-text('V型反转')", f"*:has-text('V型反转')"]:
                try:
                    el = page.locator(sel).first
                    if el.count() > 0:
                        found_buttons["V型反转"] = el
                        log(f"Found V型反转 via selector: {sel}")
                        break
                except Exception:
                    continue

        if "V型反转" not in found_buttons:
            log("Still no V型反转 button. Dumping experiment page HTML snippet.")
            print("--- EXPERIMENT PAGE BODY TEXT (first 4000 chars) ---", flush=True)
            print(page.inner_text("body")[:4000], flush=True)
            browser.close()
            return

        # Click V型反转
        log("Clicking V型反转 button")
        found_buttons["V型反转"].click()
        page.wait_for_timeout(2500)
        page.screenshot(path=str(SHOT_DIR / "03_after_v_reversal_click.png"), full_page=True)
        log("Saved 03_after_v_reversal_click.png")

        # Inspect calendar module
        log("Looking for calendar module")
        calendar_sel_candidates = [
            ".calendar",
            "[class*='calendar']",
            "[class*='Calendar']",
            "[data-testid*='calendar']",
            "table:has-text('2026')",
        ]
        cal_node = None
        for sel in calendar_sel_candidates:
            try:
                el = page.locator(sel).first
                if el.count() > 0:
                    cal_node = el
                    log(f"Calendar found via: {sel}")
                    break
            except Exception:
                continue

        # Print calendar text
        try:
            cal_text = cal_node.inner_text() if cal_node else page.inner_text("body")
            print("--- CALENDAR/AREA TEXT (first 2500 chars) ---", flush=True)
            print(cal_text[:2500], flush=True)
        except Exception as e:
            log(f"calendar text error: {e}")

        # Look for green date cells. Try to locate date cells with 2026-07-08 / 2026-07-13
        # Approach: find clickable elements whose text is the day number, in July 2026 area.
        green_target_dates = ["2026-07-08", "2026-07-13", "07-08", "07-13", "8", "13"]
        clicked_date = None

        # Try data attributes / aria-labels first
        for date_str in ["2026-07-13", "2026-07-08"]:
            for sel in [
                f"[data-date='{date_str}']",
                f"[aria-label*='{date_str}']",
                f"[title*='{date_str}']",
                f"[data-full='{date_str}']",
            ]:
                try:
                    el = page.locator(sel).first
                    if el.count() > 0:
                        log(f"Clicking date cell via {sel}")
                        el.click()
                        clicked_date = date_str
                        break
                except Exception:
                    continue
            if clicked_date:
                break

        if not clicked_date:
            # Fallback: find all date-like cells with green styling
            log("Falling back to scanning for green-styled date cells")
            # Evaluate in page to find cells with green background / class
            info = page.evaluate(
                """
                () => {
                  const out = [];
                  const candidates = document.querySelectorAll('[class*="day"], [class*="date"], [class*="cell"], td, .react-calendar__tile');
                  candidates.forEach(el => {
                    const txt = (el.textContent || '').trim();
                    const style = window.getComputedStyle(el);
                    const bg = style.backgroundColor;
                    const cls = el.className || '';
                    if (txt && /^\d{1,2}$/.test(txt)) {
                      out.push({text: txt, bg: bg, class: typeof cls === 'string' ? cls : '', title: el.getAttribute('title')||'', ariaLabel: el.getAttribute('aria-label')||'', dataDate: el.getAttribute('data-date')||''});
                    }
                  });
                  return out;
                }
                """
            )
            print("--- DATE CELLS INFO ---", flush=True)
            print(json.dumps(info, ensure_ascii=False, indent=2)[:4000], flush=True)

            # Try clicking day=13 then day=8 in July
            for day in ["13", "8"]:
                # Filter candidates that look "green" or have data-date matching July
                try:
                    sel = f".react-calendar__tile:has-text('{day}')"
                    el = page.locator(sel).first
                    if el.count() > 0:
                        log(f"Clicking react-calendar tile day={day}")
                        el.click()
                        clicked_date = f"2026-07-{day.zfill(2)}"
                        break
                except Exception:
                    pass
                try:
                    sel = f"td:has-text('{day}')"
                    el = page.locator(sel).first
                    if el.count() > 0:
                        log(f"Clicking td day={day}")
                        el.click()
                        clicked_date = f"2026-07-{day.zfill(2)}"
                        break
                except Exception:
                    pass

        page.wait_for_timeout(3000)
        page.screenshot(path=str(SHOT_DIR / "04_after_date_click.png"), full_page=True)
        log(f"Saved 04_after_date_click.png (clicked_date={clicked_date})")

        # Inspect main area for top20 table
        log("Looking for top20 table in main area")
        table_candidates = [
            "table",
            "[class*='top20']",
            "[class*='Top20']",
            "[class*='table']",
        ]
        table_node = None
        for sel in table_candidates:
            try:
                el = page.locator(sel).first
                if el.count() > 0:
                    table_node = el
                    log(f"Table found via: {sel}")
                    break
            except Exception:
                continue

        if table_node:
            try:
                table_text = table_node.inner_text()
                print("--- TABLE TEXT ---", flush=True)
                print(table_text[:5000], flush=True)
            except Exception as e:
                log(f"table text error: {e}")

            # Extract table structure via JS
            table_struct = page.evaluate(
                """
                () => {
                  const t = document.querySelector('table');
                  if (!t) return null;
                  const headers = Array.from(t.querySelectorAll('thead th, thead td, tr:first-child th, tr:first-child td')).map(e=>e.textContent.trim());
                  const rows = Array.from(t.querySelectorAll('tbody tr')).slice(0,25).map(tr => Array.from(tr.querySelectorAll('td,th')).map(td=>td.textContent.trim()));
                  return {headers, rows};
                }
                """
            )
            print("--- TABLE STRUCT ---", flush=True)
            print(json.dumps(table_struct, ensure_ascii=False, indent=2)[:6000], flush=True)

            # Also extract column headers from any table-like grid
            headers_alt = page.evaluate(
                """
                () => {
                  const out = [];
                  document.querySelectorAll('[class*="header"], [class*="Header"], th').forEach(e => {
                    const t = (e.textContent||'').trim();
                    if (t && t.length < 60) out.push(t);
                  });
                  return out;
                }
                """
            )
            print("--- HEADER-LIKE ELEMENTS ---", flush=True)
            print(json.dumps(headers_alt, ensure_ascii=False)[:2000], flush=True)
        else:
            log("No <table> element found. Dumping main area text.")
            print("--- MAIN BODY TEXT (first 5000 chars) ---", flush=True)
            print(page.inner_text("body")[:5000], flush=True)

        # Take a focused screenshot of main area only
        try:
            main_area = page.locator("main, [role='main'], .main, #main, .content").first
            if main_area.count() > 0:
                main_area.screenshot(path=str(SHOT_DIR / "05_main_area_table.png"))
                log("Saved 05_main_area_table.png")
            else:
                page.screenshot(path=str(SHOT_DIR / "05_main_area_table.png"), full_page=False)
                log("Saved 05_main_area_table.png (viewport)")
        except Exception as e:
            log(f"main area screenshot error: {e}")

        # Dump console messages
        print("--- CONSOLE MESSAGES (last 30) ---", flush=True)
        print("\n".join(console_msgs[-30:]), flush=True)

        browser.close()
        log("Done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
