from streamlit.testing.v1 import AppTest


def _comparison_app():
    import os

    from qbed.experiments import ComparisonStore
    from qbed.web.method_comparison_page import render_method_comparison

    render_method_comparison(ComparisonStore(os.environ["QBED_COMPARISON_TEST_ROOT"]))


def test_method_comparison_page_runs_and_saves_local_results(tmp_path, monkeypatch):
    root = tmp_path / "comparisons"
    monkeypatch.setenv("QBED_COMPARISON_TEST_ROOT", str(root))
    app = AppTest.from_function(_comparison_app)

    app.run()
    assert not app.exception
    app.button[0].click().run()

    assert not app.exception
    assert any("Measured comparison results" in item.value for item in app.subheader)
    app.button[1].click().run()

    assert not app.exception
    from qbed.experiments import ComparisonStore

    assert len(ComparisonStore(root).list_comparisons()) == 1
