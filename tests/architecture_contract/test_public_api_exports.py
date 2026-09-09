"""Public API export contracts that must survive wheel installation."""


def test_chart_spec_is_curated_semantic_export():
    from tensoratlas.api.semantics import ChartSpec, chart_spec

    assert ChartSpec.__module__ == "tensoratlas.semantics.charts"
    assert callable(chart_spec)
