# Lab 6: AI Agents, Memory, RAG & Workflow Automation (`n8n`)

Implementation of **Lab Sheet 6** using local Ollama (`llama3.2:3b`), LangChain, SQLite persistent memory, Google Calendar API, and `n8n` visual workflow automation on macOS (`Asia/Colombo`).

## Contents
- `mem_agent.py` — Conversational CLI agent with SQLite persistent memory (`student_memory.db`)
- `rag_mem_agent.py` — Retrieval-Augmented Generation (RAG) + persistent memory agent over local `data/` documents
- `calendar_agent.py` — Tool-calling agent integrated with Google Calendar API (`get_todays_schedule`, `create_calendar_event`)
- `n8n` workflow — Visual AI Agent workflow using `Ollama Chat Model` (`llama3.2:3b`), `Simple Memory`, and Google Calendar tools (`Get Many` & `Create`)
