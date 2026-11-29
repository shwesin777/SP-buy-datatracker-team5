import argparse
import os
import sys
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

from clean_data import prepare_batch
from validate_batch import validate_batch


def prepare_batch_from_urls(customers_url, orders_url, labels_url):
    urls = {
        "customers": customers_url,
        "orders": orders_url,
        "labels": labels_url,
    }

    with TemporaryDirectory() as temp_dir:
        folder = Path(temp_dir)

        for table, url in urls.items():
            path = folder / f"{table}_incoming.csv"
            with urlopen(url, timeout=30) as response, path.open("wb") as file:
                copyfileobj(response, file)

        validate_batch(folder, "incoming")
        print("Downloaded batch passed validation.")

        return prepare_batch(folder, "incoming")


def count_existing_orders(cleaned):
    from sqlalchemy import column, func, select, table, tuple_

    from database.db_config import get_db_engine

    keys = list(
        cleaned[["country_code", "order_id"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    fraud_data = table(
        "cleaned_fraud_data",
        column("country_code"),
        column("order_id"),
    )
    query = select(func.count()).select_from(fraud_data).where(
        tuple_(fraud_data.c.country_code, fraud_data.c.order_id).in_(keys)
    )

    engine = get_db_engine()
    try:
        with engine.connect() as connection:
            return connection.execute(query).scalar_one()
    finally:
        engine.dispose()



def load_batch_to_rds(cleaned):
    from database.db_config import get_db_engine
    from sqlalchemy.dialects.mysql import insert

    def upsert_rows(table, conn, keys, data_iter):
        data = [dict(zip(keys, row)) for row in data_iter]

        stmt = insert(table.table).values(data)

        update_columns = {
            key: stmt.inserted[key]
            for key in keys
            if key not in ["country_code", "order_id"]
        }

        stmt = stmt.on_duplicate_key_update(**update_columns)

        return conn.execute(stmt).rowcount

    rows = cleaned.copy()

    # MySQL DATETIME stores values without a timezone.
    for column in ("order_date", "first_order_datetime"):
        rows[column] = rows[column].dt.tz_convert(None)

    # Store boolean flags as 0 or 1.
    for column in rows.select_dtypes(include=["bool", "boolean"]):
        rows[column] = rows[column].astype("Int8")

    engine = get_db_engine()

    try:
        with engine.begin() as connection:
            rows.to_sql(
                "cleaned_fraud_data",
                con=connection,
                if_exists="append",
                index=False,
                method=upsert_rows,
                chunksize=2000,
            )
    finally:
        engine.dispose()

    return len(rows)


def load_historical_sample(sample_size=10000):
    import pandas as pd
    from sqlalchemy import text
    from database.db_config import get_db_engine

    started = perf_counter()
    engine = get_db_engine()

    try:
        query = text("""
            SELECT *
            FROM cleaned_fraud_data
            ORDER BY RAND(42)
            LIMIT :sample_size
        """)

        df = pd.read_sql(
            query,
            con=engine,
            params={"sample_size": sample_size}
        )
    finally:
        engine.dispose()

    print(f"Retrieved {len(df):,} records from RDS.")
    print(f"Retrieval took {perf_counter() - started:.1f}s.")

    return df

def _run_model_module(module_name, func_name, df, batch_tag):
    import importlib

    mod = importlib.import_module(f"models.{module_name}")
    fn = getattr(mod, func_name, None) or getattr(mod, "main")
    fn(df, batch_tag)


def retrain_models(df, batch_tag="batch_etl"):
    os.environ["DATA_BATCH_TAG"] = batch_tag
    os.environ["PYTHONUTF8"] = "1"

    
    import numpy as np
    import pandas as pd

    model_df = df.copy()

    non_numeric = {
        "country_code",
        "order_id",
        "customer_id",
        "collect_type",
        "payment_method",
        "order_date",
        "first_order_datetime",
    }

    for col in model_df.columns:
        if col not in non_numeric:
            model_df[col] = pd.to_numeric(
                model_df[col], errors="raise"
            ).astype("float64")
        elif col not in {"order_date", "first_order_datetime"}:
            model_df[col] = model_df[col].astype(object)
            model_df[col] = model_df[col].where(
                model_df[col].notna(), np.nan
            )

    model_df = model_df.replace([np.inf, -np.inf], np.nan)


    models_to_run = [
        ("train_ernest", "train_ernest"),
        ("train_jaime", "train_jaime"),
        ("train_shwesin", "train_shwesin"),
    ]

    for module_name, func_name in models_to_run:
        started = perf_counter()
        print(f"Running {module_name}.py (batch_tag={batch_tag})...", flush=True)
        _run_model_module(module_name, func_name, model_df, batch_tag)
        print(f"{module_name}.py finished in {perf_counter() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers-url", required=True)
    parser.add_argument("--orders-url", required=True)
    parser.add_argument("--labels-url", required=True)
    parser.add_argument("--batch-tag", default="test")
    parser.add_argument("--load-rds", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    pipeline_started = perf_counter()
    cleaned = prepare_batch_from_urls(
        args.customers_url, args.orders_url, args.labels_url
    )
    print(f"Cleaned {len(cleaned):,} rows.")

    if args.load_rds:
        inserted = load_batch_to_rds(cleaned)
        print(f"Inserted {inserted:,} rows into RDS.")

    existing_orders = count_existing_orders(cleaned)
    print(f"Orders already in RDS: {existing_orders:,}")

    if args.retrain:
        if cleaned.empty or existing_orders != len(cleaned):
            raise SystemExit("Retraining requires a nonempty batch already loaded in RDS.")

        import pandas as pd

        historical = load_historical_sample()

        training_data = pd.concat(
            [historical, cleaned],
            ignore_index=True
        ).drop_duplicates(
            subset=["country_code", "order_id"],
            keep="last"
        )

        print(f"Training on {len(training_data):,} combined records.")

        retrain_models(training_data, batch_tag=args.batch_tag)
        print(f"Pipeline finished in {perf_counter() - pipeline_started:.1f}s.")