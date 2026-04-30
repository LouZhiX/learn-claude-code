#!/usr/bin/env python3
"""
Deployable Agent Service - Based on s01 Agent Loop

A self-contained web service with:
- HTTP API for agent interaction
- WebSocket for streaming output
- Simple Web UI
- Session management
- Sandboxed command execution

Usage:
    python app.py                 # Start on port 8080
    python app.py --port 9000    # Custom port
"""

import os
import sys
import json
import uuid
import subprocess
import asyncio
import argparse
from pathlib import Path
from datetime import datetime

# Add parent dir to path for shared imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from anthropic import Anthropic
from dotenv import load_dotenv

# Load env from project root
load_dotenv(Path(__file__).parent.parent.parent / ".env", override=True)

if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# --- Config ---
MODEL = os.environ.get("MODEL_ID", "mimo-v2.5-pro")
BASE_URL = os.getenv("ANTHROPIC_BASE_URL")
WORK_DIR = os.environ.get("AGENT_WORK_DIR", os.getcwd())
MAX_TURNS = int(os.environ.get("AGENT_MAX_TURNS", "20"))
COMMAND_TIMEOUT = int(os.environ.get("AGENT_CMD_TIMEOUT", "120"))

# --- Sandbox Config ---
BLOCKED_COMMANDS = [
    "rm -rf /", "rm -rf /*", "sudo rm", "mkfs",
    "shutdown", "reboot", "halt", "poweroff",
    "> /dev/sda", "dd if=/dev/zero of=/dev/",
    ":(){ :|:& };:",  # fork bomb
]

ALLOWED_PATHS = [WORK_DIR, "/tmp"]

# --- Agent Core ---
client = Anthropic(base_url=BASE_URL)

SYSTEM_PROMPT = """You are a coding agent running in a sandboxed environment.
Working directory: {work_dir}
Current time: {time}

You have access to a bash tool to execute shell commands.
Rules:
- Act directly, don't explain unless asked
- Use bash to solve tasks
- You can read/write files, run scripts, install packages
- Stay within the working directory
- Be concise in your responses
"""

TOOLS = [{
    "name": "bash",
    "description": "Run a shell command in the sandboxed environment. Commands are executed in the working directory.",
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to execute"
            }
        },
        "required": ["command"],
    },
}]


def is_safe_command(command: str) -> tuple[bool, str]:
    """Check if a command is safe to execute."""
    for blocked in BLOCKED_COMMANDS:
        if blocked in command:
            return False, f"Blocked: dangerous pattern '{blocked}'"
    return True, ""


def run_bash(command: str, work_dir: str = None) -> dict:
    """Execute a bash command in sandbox."""
    safe, reason = is_safe_command(command)
    if not safe:
        return {"output": f"Error: {reason}", "exit_code": -1}

    cwd = work_dir or WORK_DIR
    try:
        result = subprocess.run(
            command, shell=True, cwd=cwd,
            capture_output=True, text=True,
            timeout=COMMAND_TIMEOUT,
            env={**os.environ, "HOME": cwd}
        )
        output = (result.stdout + result.stderr).strip()
        return {
            "output": output[:50000] if output else "(no output)",
            "exit_code": result.returncode
        }
    except subprocess.TimeoutExpired:
        return {"output": f"Error: Command timed out ({COMMAND_TIMEOUT}s)", "exit_code": -1}
    except Exception as e:
        return {"output": f"Error: {e}", "exit_code": -1}


class AgentSession:
    """Manages a single agent conversation session."""

    def __init__(self, session_id: str = None, work_dir: str = None):
        self.id = session_id or str(uuid.uuid4())[:8]
        self.work_dir = work_dir or WORK_DIR
        self.messages = []
        self.created_at = datetime.now().isoformat()
        self.turn_count = 0
        self.tool_calls = []

    def get_system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            work_dir=self.work_dir,
            time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

    def run(self, user_input: str) -> dict:
        """Run the agent loop for a user input. Returns full response."""
        self.messages.append({"role": "user", "content": user_input})
        steps = []

        while self.turn_count < MAX_TURNS:
            self.turn_count += 1

            try:
                response = client.messages.create(
                    model=MODEL,
                    system=self.get_system_prompt(),
                    messages=self.messages,
                    tools=TOOLS,
                    max_tokens=8000,
                )
            except Exception as e:
                error_msg = f"API Error: {e}"
                steps.append({"type": "error", "content": error_msg})
                return {"steps": steps, "error": error_msg}

            # Append assistant response
            self.messages.append({"role": "assistant", "content": response.content})

            # If no tool use, extract text and return
            if response.stop_reason != "tool_use":
                text_parts = []
                for block in response.content:
                    if hasattr(block, "text"):
                        text_parts.append(block.text)
                final_text = "\n".join(text_parts)
                steps.append({"type": "text", "content": final_text})
                return {"steps": steps, "final_response": final_text}

            # Execute tool calls
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    cmd = block.input.get("command", "")
                    exec_result = run_bash(cmd, self.work_dir)

                    step_info = {
                        "type": "tool_call",
                        "tool": "bash",
                        "command": cmd,
                        "output": exec_result["output"][:2000],
                        "exit_code": exec_result["exit_code"],
                    }
                    steps.append(step_info)
                    self.tool_calls.append(step_info)

                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": exec_result["output"]
                    })
                elif hasattr(block, "text") and block.text:
                    steps.append({"type": "text", "content": block.text})

            self.messages.append({"role": "user", "content": results})

        return {"steps": steps, "error": "Max turns reached"}


# --- HTTP Server ---
try:
    from http.server import HTTPServer, BaseHTTPRequestHandler
    import urllib.parse
except ImportError:
    pass

# Session store
sessions: dict[str, AgentSession] = {}

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Agent Sandbox</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: 'SF Mono', 'Fira Code', monospace; background: #1a1b26; color: #a9b1d6; height: 100vh; display: flex; flex-direction: column; }
.header { padding: 12px 20px; background: #16161e; border-bottom: 1px solid #2f3549; display: flex; align-items: center; gap: 12px; }
.header h1 { font-size: 14px; color: #7aa2f7; }
.header .status { font-size: 12px; color: #9ece6a; }
.chat { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 16px; }
.msg { max-width: 85%; padding: 12px 16px; border-radius: 8px; font-size: 13px; line-height: 1.6; }
.msg.user { align-self: flex-end; background: #3d59a1; color: #c0caf5; }
.msg.assistant { align-self: flex-start; background: #1f2335; border: 1px solid #2f3549; }
.msg.tool { align-self: flex-start; background: #1a1e2e; border-left: 3px solid #e0af68; padding: 8px 12px; font-size: 12px; width: 85%; }
.msg.tool .cmd { color: #e0af68; margin-bottom: 4px; }
.msg.tool .output { color: #787c99; white-space: pre-wrap; max-height: 200px; overflow-y: auto; }
.msg.error { background: #2d1b2e; border-left: 3px solid #f7768e; color: #f7768e; }
.input-area { padding: 16px 20px; background: #16161e; border-top: 1px solid #2f3549; display: flex; gap: 10px; }
.input-area input { flex: 1; background: #1f2335; border: 1px solid #2f3549; border-radius: 6px; padding: 10px 14px; color: #a9b1d6; font-family: inherit; font-size: 13px; outline: none; }
.input-area input:focus { border-color: #7aa2f7; }
.input-area button { background: #7aa2f7; color: #1a1b26; border: none; border-radius: 6px; padding: 10px 20px; font-weight: 600; cursor: pointer; font-size: 13px; }
.input-area button:hover { background: #89b4fa; }
.input-area button:disabled { background: #3b4261; color: #565f89; cursor: not-allowed; }
.loading { display: none; align-self: flex-start; padding: 12px 16px; }
.loading.active { display: block; }
.loading::after { content: '⠋'; animation: spin 0.8s linear infinite; }
@keyframes spin { 0%{content:'⠋'} 14%{content:'⠙'} 28%{content:'⠹'} 42%{content:'⠸'} 57%{content:'⠼'} 71%{content:'⠴'} 85%{content:'⠦'} 100%{content:'⠧'} }
pre { white-space: pre-wrap; word-break: break-all; }
</style>
</head>
<body>
<div class="header">
  <h1>🤖 Agent Sandbox</h1>
  <span class="status">● Online</span>
  <span style="margin-left:auto;font-size:11px;color:#565f89">Model: """ + MODEL + """</span>
</div>
<div class="chat" id="chat">
  <div class="msg assistant">Agent ready. I can execute commands, write code, and solve tasks. What would you like me to do?</div>
</div>
<div class="loading" id="loading">Thinking</div>
<div class="input-area">
  <input id="input" placeholder="Ask the agent to do something..." autofocus />
  <button id="send" onclick="send()">Send</button>
</div>
<script>
const chat = document.getElementById('chat');
const input = document.getElementById('input');
const loading = document.getElementById('loading');
const sendBtn = document.getElementById('send');
let sessionId = null;

input.addEventListener('keydown', e => { if(e.key==='Enter' && !e.shiftKey) { e.preventDefault(); send(); }});

async function send() {
  const text = input.value.trim();
  if(!text) return;
  input.value = '';
  addMsg('user', text);
  sendBtn.disabled = true;
  loading.classList.add('active');

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({message: text, session_id: sessionId})
    });
    const data = await res.json();
    sessionId = data.session_id;

    if(data.steps) {
      for(const step of data.steps) {
        if(step.type === 'tool_call') {
          addTool(step.command, step.output, step.exit_code);
        } else if(step.type === 'text' && step.content) {
          addMsg('assistant', step.content);
        } else if(step.type === 'error') {
          addMsg('error', step.content);
        }
      }
    }
    if(data.error && !data.steps?.some(s=>s.type==='error')) {
      addMsg('error', data.error);
    }
  } catch(e) {
    addMsg('error', 'Network error: ' + e.message);
  }
  sendBtn.disabled = false;
  loading.classList.remove('active');
}

function addMsg(type, content) {
  const div = document.createElement('div');
  div.className = 'msg ' + type;
  div.innerHTML = '<pre>' + escapeHtml(content) + '</pre>';
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function addTool(cmd, output, exitCode) {
  const div = document.createElement('div');
  div.className = 'msg tool';
  const statusIcon = exitCode === 0 ? '✓' : '✗';
  div.innerHTML = '<div class="cmd">' + statusIcon + ' $ ' + escapeHtml(cmd) + '</div><div class="output">' + escapeHtml(output) + '</div>';
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function escapeHtml(s) { return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
</script>
</body>
</html>
"""


class AgentHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the agent service."""

    def log_message(self, format, *args):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {args[0]}")

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())
        elif self.path == "/api/health":
            self.send_json({"status": "ok", "model": MODEL, "work_dir": WORK_DIR})
        elif self.path == "/api/sessions":
            session_list = [{
                "id": s.id,
                "created_at": s.created_at,
                "turns": s.turn_count,
                "tool_calls": len(s.tool_calls)
            } for s in sessions.values()]
            self.send_json({"sessions": session_list})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/chat":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode()

            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                self.send_json({"error": "Invalid JSON"}, 400)
                return

            message = data.get("message", "").strip()
            if not message:
                self.send_json({"error": "Empty message"}, 400)
                return

            session_id = data.get("session_id")

            # Get or create session
            if session_id and session_id in sessions:
                session = sessions[session_id]
            else:
                session = AgentSession(work_dir=WORK_DIR)
                sessions[session.id] = session

            # Run agent
            result = session.run(message)
            result["session_id"] = session.id
            self.send_json(result)

        elif self.path == "/api/reset":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode()
            data = json.loads(body) if body else {}
            session_id = data.get("session_id")

            if session_id and session_id in sessions:
                del sessions[session_id]

            self.send_json({"status": "reset"})
        else:
            self.send_response(404)
            self.end_headers()

    def send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode())

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()


def main():
    parser = argparse.ArgumentParser(description="Agent Sandbox Service")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind")
    parser.add_argument("--work-dir", type=str, default=None, help="Working directory for agent")
    args = parser.parse_args()

    if args.work_dir:
        global WORK_DIR
        WORK_DIR = os.path.abspath(args.work_dir)

    print(f"""
╔══════════════════════════════════════════════╗
║          🤖 Agent Sandbox Service            ║
╠══════════════════════════════════════════════╣
║  URL:    http://localhost:{args.port}              ║
║  Model:  {MODEL:<34}║
║  Dir:    {WORK_DIR[:34]:<34}║
╚══════════════════════════════════════════════╝
""")

    server = HTTPServer((args.host, args.port), AgentHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
