import app

samples = [
    "SELECT first_name, last_name FROM employees WHERE is_active = 1;",
    "SELECT strftime('%Y-%m', sale_date) AS month, SUM(total_amount) AS monthly_revenue FROM sales WHERE strftime('%Y', sale_date) = '2025' GROUP BY month ORDER BY month;",
    "SELECT department, SUM(salary) AS total_salary FROM employees GROUP BY department ORDER BY total_salary DESC;",
    "SELECT e.department, COUNT(*) AS employee_count FROM employees e JOIN departments d ON e.department = d.department_name GROUP BY e.department ORDER BY employee_count DESC;",
]

for idx, sql in enumerate(samples, 1):
    explanation = app.explain_sql_locally(sql)
    lines = [line for line in str(explanation).splitlines() if line.strip()]
    assert 5 <= len(lines) <= 7, (idx, len(lines), explanation)
    print(f'CASE_{idx}_OK: {len(lines)} lines')
    print(explanation)
    print('---')

print('sql_explanation_validation=PASS')
