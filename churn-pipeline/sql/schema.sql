CREATE TABLE IF NOT EXISTS transactions (
    msno text NOT NULL,
    payment_method_id integer,
    payment_plan_days integer,
    plan_list_price integer,
    actual_amount_paid integer,
    is_auto_renew integer,
    transaction_date date NOT NULL,
    membership_expire_date date,
    is_cancel integer
);
CREATE INDEX IF NOT EXISTS transactions_customer_date_idx
    ON transactions (msno, transaction_date);
CREATE TABLE IF NOT EXISTS churn_labels (
    msno text NOT NULL,
    snapshot_date date NOT NULL,
    is_churn integer NOT NULL CHECK (is_churn IN (0,1)),
    label_ready_at date NOT NULL,
    PRIMARY KEY (msno, snapshot_date)
);
