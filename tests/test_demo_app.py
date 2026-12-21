from streamlit.testing.v1 import AppTest


def test_streamlit_demo_built_in_mode():
    at = AppTest.from_file("../app/demo.py", default_timeout=60).run()
    assert not at.exception
    assert len(at.metric) == 4
    assert len(at.echarts_chart) == 1
    assert at.echarts_chart[0].spec["series"][0]["type"] == "bar"

    at.selectbox(key="stress_mode").select("mixed_lighting_noise").run()
    assert not at.exception
    assert len(at.metric) == 4