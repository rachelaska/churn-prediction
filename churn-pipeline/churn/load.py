"""Load the competition's v1 CSV files into a fresh database."""
import argparse
import os

import psycopg

parser = argparse.ArgumentParser()
parser.add_argument("--transactions", required=True)
parser.add_argument("--labels", required=True)
args = parser.parse_args()

with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    with conn.cursor() as cur:
        cur.execute("SELECT EXISTS(SELECT 1 FROM transactions), EXISTS(SELECT 1 FROM churn_labels)")
        if any(cur.fetchone()):
            raise SystemExit("Expected an empty database. Use a fresh database for this initial import.")
        cur.execute("""CREATE TEMP TABLE raw_transactions (
            msno text, payment_method_id text, payment_plan_days text,
            plan_list_price text, actual_amount_paid text, is_auto_renew text,
            transaction_date text, membership_expire_date text, is_cancel text
        ) ON COMMIT DROP""")
        cur.execute("CREATE TEMP TABLE raw_labels (msno text, is_churn text) ON COMMIT DROP")
        for table, path in [("raw_transactions", args.transactions), ("raw_labels", args.labels)]:
            with open(path, "rb") as source:
                with cur.copy(f"COPY {table} FROM STDIN WITH (FORMAT CSV, HEADER TRUE)") as copy:
                    while chunk := source.read(1024 * 1024):
                        copy.write(chunk)
        cur.execute("""INSERT INTO transactions
            SELECT msno, payment_method_id::int, payment_plan_days::int,
                   plan_list_price::int, actual_amount_paid::int, is_auto_renew::int,
                   to_date(transaction_date, 'YYYYMMDD'),
                   to_date(nullif(membership_expire_date, ''), 'YYYYMMDD'), is_cancel::int
            FROM raw_transactions""")
        cur.execute("""INSERT INTO churn_labels
            SELECT msno, DATE '2017-02-28', is_churn::int, DATE '2017-04-01'
            FROM raw_labels""")
        cur.execute("ANALYZE transactions")
        cur.execute("SELECT count(*) FROM churn_labels")
        print("Loaded labeled customers:", cur.fetchone()[0])
