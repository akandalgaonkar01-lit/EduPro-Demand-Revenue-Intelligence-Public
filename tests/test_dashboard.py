"""Runs every dashboard page in real Streamlit (the stub test cannot catch bad widget arguments)."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

def test_every_page_renders():
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, [e.message for e in at.exception])
        print("OK", page)
        for radio in [r for r in at.main.radio]:
            for option in radio.options:
                next(r for r in at.main.radio if r.label == radio.label).set_value(option).run()
                assert not at.exception, (page, option, [e.message for e in at.exception])

if __name__ == "__main__":
    test_every_page_renders()
