import ast
import datetime
import operator
import sqlite3
from pathlib import Path

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

DB_PATH = Path(__file__).resolve().parent / "student_memory.db"

SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def init_db(db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _eval_expr(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPS:
        return SAFE_OPS[type(node.op)](_eval_expr(node.left), _eval_expr(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPS:
        return SAFE_OPS[type(node.op)](_eval_expr(node.operand))
    raise ValueError("Unsupported math expression")


@tool
def calculator_tool(expression: str) -> str:
    """Evaluate a mathematical expression such as '12 * 8' or '(100 + 25) / 5'."""
    cleaned = expression.replace("×", "*").strip()
    result = _eval_expr(ast.parse(cleaned, mode="eval").body)
    return f"{cleaned} = {result}"


@tool
def save_memory(fact: str) -> str:
    """Save an important user fact or preference (such as name, degree, or project) to SQLite long-term memory."""
    now = datetime.datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute("SELECT id FROM memories WHERE lower(fact) = lower(?)", (fact.strip(),))
        if cur.fetchone():
            return f"Already stored in memory: {fact.strip()}"
        conn.execute("INSERT INTO memories (fact, created_at) VALUES (?, ?)", (fact.strip(), now))
        conn.commit()
    return f"Saved to SQLite memory: {fact.strip()}"


@tool
def search_memory(query: str = "") -> str:
    """Search saved user facts from SQLite long-term memory. Pass a keyword or leave empty to list recent memories."""
    with sqlite3.connect(DB_PATH) as conn:
        if query.strip():
            rows = conn.execute(
                """
                SELECT fact, created_at FROM memories
                WHERE lower(fact) LIKE ?
                ORDER BY id DESC LIMIT 20
                """,
                (f"%{query.strip().lower()}%",),
            ).fetchall()
        else:
            rows = conn.execute("SELECT fact, created_at FROM memories ORDER BY id DESC LIMIT 20").fetchall()

    if not rows:
        return "No matching memories found."
    return "\n".join(f"- {fact} (saved {created_at})" for fact, created_at in rows)


tools = [calculator_tool, save_memory, search_memory]
tool_map = {t.name: t for t in tools}
llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)


def run_agent(user_query: str, chat_history: list) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI assistant with long-term SQLite memory and a calculator. "
                "When the user shares personal info or asks you to remember something, call save_memory. "
                "When the user asks about past info or preferences, call search_memory first. "
                "When math is requested, call calculator_tool."
            ),
        },
        *chat_history,
        HumanMessage(content=user_query),
    ]

    while True:
        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)

        if not ai_msg.tool_calls:
            chat_history.append(HumanMessage(content=user_query))
            chat_history.append(ai_msg)
            return ai_msg.content

        for tc in ai_msg.tool_calls:
            tool_name = tc["name"]
            tool_args = tc.get("args", {})
            print(f"[TOOL SELECTED] {tool_name} | args: {tool_args}")
            tool_fn = tool_map.get(tool_name)
            result = tool_fn.invoke(tool_args) if tool_fn else f"Unknown tool: {tool_name}"
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))


if __name__ == "__main__":
    init_db()
    session_history = []
    print("SQLite Memory + Calculator Agent ready. Type 'exit' to quit (or 'reset' to clear DB).\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input.lower() == "reset":
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("DELETE FROM memories")
                conn.commit()
            session_history.clear()
            print("[MEMORY] Cleared all stored memories.\n")
            continue

        reply = run_agent(user_input, session_history)
        print(f"Agent: {reply}\n")
