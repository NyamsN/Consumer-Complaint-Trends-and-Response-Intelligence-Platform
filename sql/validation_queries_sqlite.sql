-- Independent validation queries (SQLite). Table: complaints (one row per complaint)
-- Columns: complaint_id, submitted_via, date_submitted, date_received, state, product, issue, company_response, timely

-- total_complaints
SELECT COUNT(*) FROM complaints;

-- distinct_complaint_ids
SELECT COUNT(DISTINCT complaint_id) FROM complaints;

-- complaints_2022
SELECT COUNT(*) FROM complaints WHERE substr(date_submitted,1,4)='2022';

-- top_product_count
SELECT COUNT(*) c FROM complaints GROUP BY product ORDER BY c DESC LIMIT 1;

-- top_issue_count
SELECT COUNT(*) c FROM complaints GROUP BY issue ORDER BY c DESC LIMIT 1;

-- timely_rate_pct
SELECT ROUND(100.0*SUM(timely='Yes')/SUM(timely IN ('Yes','No')),2) FROM complaints;

-- in_progress
SELECT COUNT(*) FROM complaints WHERE company_response='In progress';

-- monetary_relief
SELECT COUNT(*) FROM complaints WHERE company_response='Closed with monetary relief';

-- mean_forwarding_days
SELECT ROUND(AVG(julianday(date_received)-julianday(date_submitted)),4) FROM complaints;

-- same_day_forwarded
SELECT COUNT(*) FROM complaints WHERE date_received=date_submitted;

-- median_forwarding_days
SELECT julianday(date_received)-julianday(date_submitted) d FROM complaints ORDER BY d LIMIT 1 OFFSET (SELECT COUNT(*)/2 FROM complaints);

-- negative_intervals
SELECT COUNT(*) FROM complaints WHERE date_received<date_submitted;

