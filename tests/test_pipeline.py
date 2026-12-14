from src.pipeline import clean_and_engineer_dispatches, load_raw_dispatches


def test_pipeline_cleaning_and_features():
    raw = load_raw_dispatches(n_rows=120, seed=7)
    clean, audit = clean_and_engineer_dispatches(raw)
    assert audit["remaining_nans"] == 0
    assert clean.duplicated().sum() == 0
    assert {"days_of_cover", "sla_delay_hrs", "sla_breached", "low_cover_flag"}.issubset(clean.columns)
    assert (clean["actual_delivery_hrs"] > 0).all()
    assert (clean["days_of_cover"] >= 0).all()