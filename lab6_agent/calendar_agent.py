import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_PATH = BASE_DIR / "credentials.json"
TOKEN_PATH = BASE_DIR / "token.json"
SCOPES = ["https://www.googleapis.com/auth/calendar"]
LOCAL_TZ = ZoneInfo("Asia/Colombo")


def get_calendar_service():
    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not CREDENTIALS_PATH.exists():
                raise FileNotFoundError(
                    f"Missing {CREDENTIALS_PATH}. Download your OAuth Desktop client JSON from Google Cloud Console."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    return build("calendar", "v3", credentials=creds)


@tool
def get_todays_schedule() -> str:
    """Check and list all events scheduled for today in Google Calendar."""
    service = get_calendar_service()
    now = datetime.datetime.now(LOCAL_TZ)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    end_of_day = now.replace(hour=23, minute=59, second=59, microsecond=999999).isoformat()

    events_result = (
        service.events()
        .list(
            calendarId="primary",
            timeMin=start_of_day,
            timeMax=end_of_day,
            singleEvents=True,
            orderBy="startTime",
        )
        .execute()
    )
    events = events_result.get("items", [])
    if not events:
        return f"No events scheduled for today ({now.strftime('%Y-%m-%d')})."

    lines = []
    for ev in events:
        start = ev["start"].get("dateTime", ev["start"].get("date"))
        end = ev["end"].get("dateTime", ev["end"].get("date"))
        summary = ev.get("summary", "(No title)")
        lines.append(f"- {summary} | {start} -> {end}")
    return "\n".join(lines)


@tool
def create_calendar_event(
    summary: str,
    start_iso: str,
    end_iso: str,
    description: str = "",
) -> str:
    """Create a new Google Calendar event. Provide start_iso and end_iso in ISO format with timezone offset (e.g., '2026-12-03T18:00:00+05:30')."""
    service = get_calendar_service()
    event_body = {
        "summary": summary,
        "description": description,
        "start": {"dateTime": start_iso, "timeZone": "Asia/Colombo"},
        "end": {"dateTime": end_iso, "timeZone": "Asia/Colombo"},
    }
    created = service.events().insert(calendarId="primary", body=event_body).execute()
    return f"Created event '{created.get('summary')}' (ID: {created.get('id')}) at {created['start'].get('dateTime')}."


tools = [get_todays_schedule, create_calendar_event]
tool_map = {t.name: t for t in tools}
llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)


def run_agent(user_query: str, chat_history: list) -> str:
    now_str = datetime.datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    messages = [
        {
            "role": "system",
            "content": (
                f"You are a helpful scheduling assistant. Current local time: {now_str}. "
                "Use get_todays_schedule to check today's events, and create_calendar_event to create new events "
                "with ISO-8601 timestamps in +05:30 (Asia/Colombo)."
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
    session_history = []
    print("Google Calendar Agent ready. Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        reply = run_agent(user_input, session_history)
        print(f"Agent: {reply}\n")
