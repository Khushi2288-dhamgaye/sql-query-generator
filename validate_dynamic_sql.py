import app

app.get_available_models = lambda: ['phi3']


def fake(prompt, model, timeout=120):
    q = prompt.rsplit('User Question: ', 1)[1].strip() if 'User Question: ' in prompt else prompt
    ql = q.lower()
    if 'list active employees' in ql:
        return 'SELECT first_name, last_name FROM employees WHERE is_active = 1;'
    if 'monthly revenue' in ql:
        return "SELECT strftime('%Y-%m', sale_date) AS month, SUM(total_amount) AS monthly_revenue FROM sales WHERE strftime('%Y', sale_date) = '2025' GROUP BY month ORDER BY month;"
    if 'top 5 sales by amount' in ql:
        return 'SELECT total_amount FROM sales ORDER BY total_amount DESC LIMIT 5;'
    if 'highest total salary' in ql:
        return 'SELECT department, SUM(salary) AS total_salary FROM employees GROUP BY department ORDER BY total_salary DESC;'
    if 'find the most recent project by budget' in ql:
        return 'SELECT project_name, budget FROM projects ORDER BY budget DESC LIMIT 1;'
    return 'SELECT COUNT(*) AS total FROM employees;'


app.ollama_generate = fake
schema = app.get_full_schema()
queries = [
    'List active employees',
    'Monthly revenue for 2025',
    'Show top 5 sales by amount',
    'Which departments have the highest total salary?',
    'Find the most recent project by budget',
]

for q in queries:
    sql, is_safe, errors, warnings, confidence, models_used, pipeline = app.generate_sql_pipeline(q, schema, ['phi3'], mode='full')
    assert is_safe, (q, errors)
    assert sql.strip().upper().startswith('SELECT'), (q, sql)
    print('QUERY_OK:', q)
    print(sql)

print('dynamic_sql_generation_validation=PASS')
