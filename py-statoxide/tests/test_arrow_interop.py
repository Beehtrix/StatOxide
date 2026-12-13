"""Zero-copy Arrow PyCapsule & tabular interoperability tests for `statoxide`.

Verifies identical zero-copy ingestion across NumPy dicts, Polars DataFrames/LazyFrames,
PyArrow Tables/RecordBatches (including multi-chunk, sliced offsets, and Utf8View),
and Pandas DataFrames (including Categorical and nullable/missing columns) straight
into `ingest_table_summary`, `formula.materialize_formula`, and `linalg.hdfe_demean`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import statoxide as so


def _build_complete_tables() -> dict[str, object]:
    y = np.array([10.5, 13.0, 16.5, 19.0, 22.5, 25.0], dtype=np.float64)
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    count = np.array([10, 20, 30, 40, 50, 60], dtype=np.int64)
    flag = np.array([True, False, True, False, True, False], dtype=np.bool_)
    region = ["west", "east", "north", "east", "west", "north"]
    firm = ["f1", "f1", "f2", "f2", "f3", "f3"]
    year = [2021, 2022, 2021, 2022, 2021, 2022]

    np_dict = {
        "y": y,
        "x": x,
        "count": count,
        "flag": flag,
        "region": region,
        "firm": firm,
        "year": np.array(year, dtype=np.int64),
    }
    pl_df = pl.DataFrame(np_dict)
    pl_lf = pl_df.lazy()
    pa_tbl = pa.table(
        {
            "y": pa.array(y, type=pa.float64()),
            "x": pa.array(x, type=pa.float64()),
            "count": pa.array(count, type=pa.int64()),
            "flag": pa.array(flag, type=pa.bool_()),
            "region": pa.array(region, type=pa.string()),
            "firm": pa.array(firm, type=pa.large_string()),
            "year": pa.array(year, type=pa.int64()),
        }
    )
    pa_rb = pa.RecordBatch.from_pydict(
        {
            "y": pa.array(y, type=pa.float64()),
            "x": pa.array(x, type=pa.float64()),
            "count": pa.array(count, type=pa.int64()),
            "flag": pa.array(flag, type=pa.bool_()),
            "region": pa.array(region, type=pa.string_view()),
            "firm": pa.array(firm, type=pa.string()),
            "year": pa.array(year, type=pa.int64()),
        }
    )
    pd_df = pd.DataFrame(np_dict)

    return {
        "dict": np_dict,
        "polars_df": pl_df,
        "polars_lf": pl_lf,
        "pyarrow_table": pa_tbl,
        "pyarrow_batch": pa_rb,
        "pandas_df": pd_df,
    }


def test_ingest_table_summary_parity_across_all_frontends() -> None:
    tables = _build_complete_tables()
    expected = so.ingest_table_summary(tables["dict"])

    assert expected["nrows"] == 6
    assert expected["ncols"] == 7
    assert expected["columns"] == ["y", "x", "count", "flag", "region", "firm", "year"]
    assert expected["dtypes"] == {
        "y": "f64",
        "x": "f64",
        "count": "i64",
        "flag": "bool",
        "region": "categorical",
        "firm": "categorical",
        "year": "i64",
    }
    assert expected["null_counts"] == {col: 0 for col in expected["columns"]}
    assert expected["categories"]["region"] == ["east", "north", "west"]
    assert expected["categories"]["firm"] == ["f1", "f2", "f3"]

    for name, obj in tables.items():
        got = so.ingest_table_summary(obj)
        assert got == expected, f"ingest_table_summary mismatch for `{name}`"


def test_materialize_formula_parity_across_all_frontends() -> None:
    tables = _build_complete_tables()
    formula = "y ~ x + flag + C(region) | firm + year"

    ref_y, ref_x, ref_cols, ref_fe, ref_kept = so.formula.materialize_formula(
        formula, tables["dict"]
    )
    assert ref_y is not None
    # With absorbed FE (`| firm + year`), the FE span the intercept (matching `fixest::feols`),
    # so `C(region)` drops its reference level (`east`) to remain full-rank after FE projection.
    assert ref_cols == ["x", "flag", "region[T.north]", "region[T.west]"]
    assert list(ref_fe.keys()) == ["firm", "year"]
    assert ref_kept == [0, 1, 2, 3, 4, 5]

    for name, obj in tables.items():
        y, x, cols, fe, kept = so.formula.materialize_formula(formula, obj)
        assert y is not None
        assert cols == ref_cols, f"col_names mismatch for `{name}`"
        assert kept == ref_kept, f"kept_rows mismatch for `{name}`"
        assert np.allclose(y, ref_y, atol=1e-15), f"y mismatch for `{name}`"
        assert np.allclose(x, ref_x, atol=1e-15), f"x mismatch for `{name}`"
        assert list(fe.keys()) == list(ref_fe.keys())
        for k in ref_fe:
            assert np.array_equal(fe[k], ref_fe[k]), f"fe `{k}` mismatch for `{name}`"


def test_utf8_view_inline_outline_and_unicode_strings() -> None:
    labels = [
        "short",
        "this_label_exceeds_twelve_bytes_for_variadic_buffer",
        "",
        "another_very_long_category_name_with_utf8_αβγ",
        "short",
    ]
    pl_df = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0], "cat": labels})
    pa_tbl = pa.table(
        {
            "y": pa.array([1.0, 2.0, 3.0, 4.0, 5.0], type=pa.float64()),
            "cat": pa.array(labels, type=pa.string_view()),
        }
    )

    s_pl = so.ingest_table_summary(pl_df)
    s_pa = so.ingest_table_summary(pa_tbl)
    assert s_pl == s_pa
    assert set(s_pl["categories"]["cat"]) == set(labels)

    y_pl, x_pl, cols_pl, _, _ = so.formula.materialize_formula("y ~ cat", pl_df)
    y_pa, x_pa, cols_pa, _, _ = so.formula.materialize_formula("y ~ cat", pa_tbl)
    assert cols_pl == cols_pa
    assert np.allclose(y_pl, y_pa)
    assert np.allclose(x_pl, x_pa)


def test_dictionary_categorical_and_multichunk_sliced_arrow() -> None:
    # Explicit Categorical / Dictionary across Polars, PyArrow, and Pandas
    pl_cat = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "grp": pl.Series(["b", "a", "c", "a"], dtype=pl.Enum(["a", "b", "c"])),
        }
    )
    pa_dict = pa.table(
        {
            "y": pa.array([1.0, 2.0, 3.0, 4.0]),
            "grp": pa.DictionaryArray.from_arrays(
                pa.array([1, 0, 2, 0], type=pa.int8()),
                pa.array(["a", "b", "c"], type=pa.string()),
            ),
        }
    )
    pd_cat = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "grp": pd.Categorical(["b", "a", "c", "a"], categories=["a", "b", "c"]),
        }
    )

    s_pl = so.ingest_table_summary(pl_cat)
    s_pa = so.ingest_table_summary(pa_dict)
    s_pd = so.ingest_table_summary(pd_cat)
    assert s_pl == s_pa == s_pd
    assert s_pl["categories"]["grp"] == ["a", "b", "c"]

    # Multi-chunk PyArrow Table with different chunk-local dictionary tables + non-zero slice offset
    b1 = pa.RecordBatch.from_pydict(
        {
            "y": pa.array([10.0, 20.0, 30.0]),
            "grp": pa.DictionaryArray.from_arrays(
                pa.array([0, 1, 0], type=pa.int32()),
                pa.array(["alpha", "beta"], type=pa.string()),
            ),
        }
    )
    b2 = pa.RecordBatch.from_pydict(
        {
            "y": pa.array([40.0, 50.0, 60.0]),
            "grp": pa.DictionaryArray.from_arrays(
                pa.array([0, 1, 2], type=pa.int32()),
                pa.array(["gamma", "beta", "alpha"], type=pa.string()),
            ),
        }
    )
    multi_tbl = pa.Table.from_batches([b1, b2]).slice(offset=1, length=4)
    summary = so.ingest_table_summary(multi_tbl)
    assert summary["nrows"] == 4
    assert summary["categories"]["grp"] == ["alpha", "beta", "gamma"]

    y_m, x_m, cols_m, _, kept_m = so.formula.materialize_formula("y ~ grp", multi_tbl)
    assert kept_m == [0, 1, 2, 3]
    assert np.allclose(y_m, [20.0, 30.0, 40.0, 50.0])
    assert cols_m == ["(Intercept)", "grp[T.beta]", "grp[T.gamma]"]
    # Rows are: beta, alpha, gamma, beta
    expected_x = np.array(
        [
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ]
    )
    assert np.allclose(x_m, expected_x)


def test_missing_and_null_handling_across_all_frontends() -> None:
    # Row 1 has null in y; row 3 has null in grp; row 4 has null in x -> kept rows = [0, 2, 5]
    np_dict = {
        "y": np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0], dtype=np.float64),
        "x": np.array([10.0, 20.0, 30.0, 40.0, np.nan, 60.0], dtype=np.float64),
        "grp": ["a", "b", "b", None, "a", "a"],
    }
    pl_df = pl.DataFrame(
        {
            "y": [1.0, None, 3.0, 4.0, 5.0, 6.0],
            "x": [10.0, 20.0, 30.0, 40.0, None, 60.0],
            "grp": ["a", "b", "b", None, "a", "a"],
        }
    )
    pa_tbl = pa.table(
        {
            "y": pa.array([1.0, None, 3.0, 4.0, 5.0, 6.0], type=pa.float64()),
            "x": pa.array([10.0, 20.0, 30.0, 40.0, None, 60.0], type=pa.float64()),
            "grp": pa.array(["a", "b", "b", None, "a", "a"], type=pa.string()),
        }
    )
    pd_df = pd.DataFrame(
        {
            "y": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
            "x": [10.0, 20.0, 30.0, 40.0, np.nan, 60.0],
            "grp": pd.Categorical(["a", "b", "b", None, "a", "a"], categories=["a", "b"]),
        }
    )

    for name, obj in [
        ("dict", np_dict),
        ("polars", pl_df),
        ("pyarrow", pa_tbl),
        ("pandas", pd_df),
    ]:
        summary = so.ingest_table_summary(obj)
        assert summary["null_counts"] == {"y": 1, "x": 1, "grp": 1}, f"nulls mismatch for `{name}`"

        y, x, cols, _, kept = so.formula.materialize_formula("y ~ x + grp", obj, missing="omit")
        assert kept == [0, 2, 5], f"kept_rows mismatch for `{name}`"
        assert cols == ["(Intercept)", "x", "grp[T.b]"]
        assert np.allclose(y, [1.0, 3.0, 6.0])
        assert np.allclose(x, [[1.0, 10.0, 0.0], [1.0, 30.0, 1.0], [1.0, 60.0, 0.0]])

        with pytest.raises(so.StatOxideError):
            so.formula.materialize_formula("y ~ x + grp", obj, missing="raise")

        y_p, x_p, _, _, kept_p = so.formula.materialize_formula(
            "y ~ x + grp", obj, missing="propagate"
        )
        assert kept_p == [0, 1, 2, 3, 4, 5]
        assert np.isnan(y_p[1])
        assert np.isnan(x_p[4, 1])


def test_nullable_int_and_bool_arrow_columns_promote_without_corruption() -> None:
    pl_df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "k": pl.Series([10, None, 30, 40], dtype=pl.Int64),
            "b": pl.Series([True, False, None, True], dtype=pl.Boolean),
        }
    )
    s = so.ingest_table_summary(pl_df)
    assert s["dtypes"] == {"y": "f64", "k": "f64", "b": "f64"}
    assert s["null_counts"] == {"y": 0, "k": 1, "b": 1}

    y, x, _, _, kept = so.formula.materialize_formula("y ~ k + b", pl_df, missing="omit")
    assert kept == [0, 3]
    assert np.allclose(y, [1.0, 4.0])
    assert np.allclose(x[:, 1], [10.0, 40.0])
    assert np.allclose(x[:, 2], [1.0, 1.0])


def test_end_to_end_arrow_formula_hdfe_fwl_slope() -> None:
    # Exact two-way FE DGP: y = 3.25 * x + alpha_firm + gamma_year
    alpha = {"f1": 10.0, "f2": 25.0, "f3": 40.0}
    gamma = {2020: 1.0, 2021: 5.0}
    rows = [
        ("f1", 2020, 1.0),
        ("f1", 2021, 3.0),
        ("f2", 2020, 4.0),
        ("f2", 2021, 1.0),
        ("f3", 2020, 2.0),
        ("f3", 2021, 6.0),
    ]
    pl_df = pl.DataFrame(
        {
            "y": [3.25 * x + alpha[f] + gamma[yr] for f, yr, x in rows],
            "x": [x for _, _, x in rows],
            "firm": [f for f, _, _ in rows],
            "year": [yr for _, yr, _ in rows],
        }
    )

    y, x, cols, fe, kept = so.formula.materialize_formula("y ~ x | firm + year", pl_df)
    assert cols == ["x"]
    assert kept == [0, 1, 2, 3, 4, 5]

    hdfe = so.linalg.hdfe_demean([y, x[:, 0]], list(fe.values()))
    hdfe_2d = so.linalg.hdfe_demean(np.column_stack([y, x[:, 0]]), list(fe.values()))
    assert hdfe["absorbed_dof"] == 4
    dm = hdfe["demeaned"]
    assert np.allclose(dm, hdfe_2d["demeaned"], atol=1e-14)
    ols = so.linalg.col_piv_qr_ls(dm[:, 1:2], dm[:, 0])
    assert abs(ols["beta"][0] - 3.25) < 1e-11


def test_invalid_table_inputs_raise_clean_errors() -> None:
    with pytest.raises(TypeError):
        so.ingest_table_summary(12345)

    with pytest.raises(so.StatOxideError):
        so.ingest_table_summary({"a": np.array([1.0, 2.0]), "b": np.array([1.0])})
