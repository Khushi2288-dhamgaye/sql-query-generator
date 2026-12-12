# Enterprise Text-to-SQL System (Ollama-Only)

## Overview

This project is a fully local, enterprise-grade Text-to-SQL system that converts natural language queries into SQL, executes them on a dynamically managed database, and returns validated results.

The system is powered entirely by Ollama-based local large language models, ensuring complete data privacy, zero dependency on external APIs, and efficient on-device inference.

---

## Key Features

### Natural Language to SQL

* Converts user queries into SQL statements
* Handles ambiguous and incomplete inputs
* Uses schema-aware prompting for improved accuracy

### Multi-LLM Validation

* Primary model generates SQL queries
* Secondary model validates and corrects queries
* Escalation mechanism for uncertain or conflicting outputs
* Reduces hallucinations and improves reliability

### Schema Learning System

* Automatically reads and understands database schema
* Adapts dynamically when new tables are added
* Uses schema context to improve query generation

### Memory and Context Awareness

* Stores past queries, generated SQL, and results
* Supports follow-up and context-aware queries
* Improves performance over repeated usage

### Query History Tracking

* Maintains a persistent log of all queries
* Allows re-execution of previous queries
* Enables comparison of past and current results

### Dynamic Database Creation

* Upload Excel (.xlsx) or CSV files
* Automatically creates tables and infers schema
* Inserts data into SQLite database
* Enables immediate querying of new data

### SQL Validation and Safety

* Detects and prevents unsafe queries (DROP, DELETE without conditions, etc.)
* Validates SQL syntax before execution
* Automatically corrects invalid queries when possible

### Confidence Scoring

* Assigns a score (0–100) to each generated query
* Based on correctness, consistency, and execution success

### Comparison Module

* Compares:

  * Raw SQL generation
  * SQL with single-model validation
  * SQL with multi-LLM validation
* Evaluates performance using:

  * Error detection
  * Execution success
  * Confidence scores

---

## System Architecture
```
Natural Language Input
→ LLM SQL Generation (Ollama)
→ LLM Validation (Ollama)
→ SQL Execution (SQLite)
→ Result + Confidence + Logs
```
---

## Technology Stack

* Python
* SQLite
* Streamlit
* Ollama (local LLM inference)
* Pandas (data handling)
* Requests (API communication)

---

## Requirements

* Python 3.9 or higher
* Ollama installed and running at:
  http://127.0.0.1:11434
* Recommended models:

  * mistral (primary validation)
  * llama3 or mixtral (secondary validation)

---

## Installation and Setup

1. Ensure Ollama is running locally:
   ollama serve

2. Install required models:
   ollama pull mistral
   ollama pull llama3

3. Install dependencies:
   pip install -r requirements.txt

4. Run the application:
   streamlit run app.py

---

## Usage

* Enter a natural language query in the interface
* View generated SQL query
* Execute and view results
* Upload Excel/CSV files to create new tables
* Explore database schema
* Review query history and comparisons

---

## Example Queries

* Show all customers who purchased in the last 30 days
* Get total sales by region
* List top 5 products by revenue
* Find employees with salary greater than 50,000

---

## Security and Constraints

* No external APIs are used
* All processing is local via Ollama
* Unsafe SQL operations are blocked or flagged
* System prioritizes correctness over assumptions

---

## Future Enhancements

* Role-based access control
* Query optimization layer
* Support for larger databases (PostgreSQL, MySQL)
* Advanced schema embeddings
* Real-time collaboration features

---

## License

This project is released under the MIT License.
