from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


def test_app_answers_and_every_attention_view_works():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert app.subheader[2].value.startswith("Answer: ")
    app.sidebar.selectbox[0].select("ship-1").run()
    app.sidebar.radio[0].set_value("One block").run()
    app.sidebar.slider[0].set_value(1).run()
    app.sidebar.selectbox[1].select(2).run()
    assert not app.exception
