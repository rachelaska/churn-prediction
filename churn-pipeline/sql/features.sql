WITH cohort AS (
    SELECT msno, is_churn
    FROM churn_labels
    WHERE snapshot_date = %(snapshot)s AND label_ready_at <= CURRENT_DATE
), recent AS (
    SELECT t.*
    FROM transactions t
    JOIN cohort c USING (msno)
    WHERE t.transaction_date <= %(snapshot)s::date
      AND t.transaction_date > %(snapshot)s::date - INTERVAL '90 days'
), aggregates AS (
    SELECT msno, count(*) AS transactions_90d,
           sum(actual_amount_paid) AS paid_90d,
           sum(is_cancel) AS cancellations_90d,
           max(transaction_date) AS last_transaction
    FROM recent GROUP BY msno
), latest AS (
    SELECT DISTINCT ON (msno) msno, is_auto_renew, payment_plan_days,
           membership_expire_date
    FROM recent
    ORDER BY msno, transaction_date DESC, is_cancel DESC NULLS LAST,
             membership_expire_date DESC NULLS LAST,
             payment_plan_days DESC NULLS LAST, is_auto_renew DESC NULLS LAST
)
SELECT c.msno, c.is_churn,
       coalesce(a.transactions_90d, 0) AS transactions_90d,
       coalesce(a.paid_90d, 0) AS paid_90d,
       coalesce(a.cancellations_90d, 0) AS cancellations_90d,
       (%(snapshot)s::date - a.last_transaction) AS days_since_transaction,
       l.is_auto_renew AS latest_auto_renew,
       l.payment_plan_days AS latest_plan_days,
       (l.membership_expire_date - %(snapshot)s::date) AS days_to_expiry
FROM cohort c
LEFT JOIN aggregates a USING (msno)
LEFT JOIN latest l USING (msno)
