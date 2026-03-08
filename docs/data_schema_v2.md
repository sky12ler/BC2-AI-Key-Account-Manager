# BC2 Data Schema V2

This schema extends the MVP to support richer Dealer 360, risk explainability, and measurable AI outcomes.

## Core Tables

### dealer_map.csv
- bu
- client_name
- mock_dealer_id
- scenario_note

### dealer_metrics.csv
- dealer_id
- recency_days
- frequency_90d
- monetary_90d
- drop_pct
- health
- tier
- last_purchase_date
- ref_date
- late_payment_count_90d
- credit_limit_utilization
- lost_quote_count_90d
- price_gap_pct
- visit_frequency_30d

### transactions.csv
- txn_id
- dealer_id
- txn_date
- sku
- qty
- unit_price
- amount
- discount_pct
- gross_margin_pct
- cost_amount
- profit_amount
- project_type
- holiday_period

### engagements.csv
- engagement_id
- dealer_id
- engagement_date
- channel
- note_type
- note_text
- outcome
- response_time_hours
- sentiment_score
- campaign_name
- promo_redeemed

### engagement_tasks.csv
- task_id
- dealer_id
- task_type
- due_date
- status
- notes
- priority
- owner
- sla_days

### products.csv
- sku
- category
- unit_price
- product_name
- weight_kg

### action_feedback.csv
- timestamp
- dealer_id
- action_what
- decision (`accepted`/`rejected`)
- comment

## Derived Metrics
- risk_score: weighted risk across recency, drop_pct, payment behavior, lost quotes, and sentiment.
- wallet_opportunity_score: gap and upsell potential across missing categories + margin potential.
- action_adoption_rate: accepted actions / total logged actions.
- alert_precision_proxy: accepted_at_risk_actions / all_at_risk_actions.
