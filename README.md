\# LLM Test Lab



An AI customer-support chatbot ("ShopEasy") plus an automated test suite that checks its answers for accuracy, hallucination, over-refusal and prompt injection.



\## What it does so far (Week 1)

\- `support\_bot.py` — support bot built on a local LLM (Ollama, Llama 3) with a system prompt of store rules

\- `test\_bot.py` — automated tests: required/forbidden keywords per question, PASS/FAIL report

\- `hello\_llm.py` — temperature experiment showing why AI answers vary



\## Key finding: model comparison

| Model | Size | Score | Failures |

|---|---|---|---|

| llama3.2 | 3B | 3/5 | Hallucinated a return condition; refused a valid question |

| llama3.1 | 8B | 5/5 | None |



\## Run it

1\. Install \[Ollama](https://ollama.com) and run `ollama pull llama3.1`

2\. `pip install ollama`

3\. `python test\_bot.py` (set `MODEL=llama3.2` to compare models)



\## Roadmap

RAG over store documents, DeepEval scoring, security tests, Playwright UI tests, GitHub Actions CI.

