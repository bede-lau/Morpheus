"""Verify the portable scan report at phone and laptop widths using local Chromium."""
from pathlib import Path

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1] / ".morpheus/training/scan-diffusion"


def check(browser, width):
    page = browser.new_page(viewport=dict(width=width, height=900))
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto((ROOT / "comparison.html").as_uri())
    # Exercise every combination in the browser without a network round trip
    # between changes. The same proposal must survive changing measurements.
    count = page.evaluate("""() => {
      const $ = q => document.querySelector(q)
      let checks = 0
      for (const area of ['25','50']) for (let n=1; n<=16; n++) {
        let proposal = null
        for (const extra of [false,true]) for (const {value:mode} of $('#survey').options) {
          $('#area').value = area
          $('#sample').value = n
          $('#extra').checked = extra
          $('#survey').value = mode
          $('#survey').dispatchEvent(new Event('input',{bubbles:true}))
          const svg = document.querySelectorAll('svg')[1].innerHTML
          if (!svg || proposal!==null && proposal!==svg) throw Error('Proposal changed')
          proposal = svg
          const msg = $('#guidance').textContent
          if (mode.startsWith('stale')) {
            const expected = extra ? (mode==='stale_all' ? 'Unsafe result' : 'Stop.') : 'The views agree'
            if (!msg.startsWith(expected) || document.querySelectorAll('[data-view]').length<2
                || $('#camera').hidden) throw Error(msg)
          }
          if (!msg || document.documentElement.scrollWidth>innerWidth) throw Error('Layout')
          checks++
        }
      }
      return checks
    }""")
    assert count == 448
    page.select_option("#survey", "stale_all")
    page.reload()
    assert page.input_value("#survey") == "stale_all"
    assert "Unsafe result" in page.inner_text("#guidance")
    page.select_option("#survey", "stale_once")
    assert "contradicts" in page.inner_text("#guidance") and not errors
    page.screenshot(path=str(ROOT / f"faults-{width}.png"), full_page=True)
    page.close()
    print(width, count, "combinations, reload and conflict verified")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width in (390, 1250):
            check(browser, width)
        browser.close()
