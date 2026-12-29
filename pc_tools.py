"""Local Windows PC automation & tool suite attached to Ollama (qwen3.5:4b).

Provides full-computer capabilities (apps, files, PowerShell, system stats,
media/volume, clipboard, screenshots, web/URLs) with a safety gate for
destructive commands so misheard voice transcripts never wipe data silently.
"""

from __future__ import annotations

import ctypes
import datetime
import json
import os
import re
import subprocess
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable

import config


# Virtual key codes for Windows media/volume control
_VK_CODES = {
    "volume_mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
    "next_track": 0xB0,
    "prev_track": 0xB1,
    "stop_media": 0xB2,
    "play_pause": 0xB3,
}

# Friendly app aliases -> Windows launch target
_APP_ALIASES = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "browser": "https://www.google.com",
    "edge": "msedge",
    "notepad": "notepad",
    "calculator": "calc",
    "calc": "calc",
    "explorer": "explorer",
    "file explorer": "explorer",
    "files": "explorer",
    "cmd": "cmd",
    "command prompt": "cmd",
    "powershell": "powershell",
    "terminal": "wt",
    "windows terminal": "wt",
    "vscode": "code",
    "vs code": "code",
    "code": "code",
    "task manager": "taskmgr",
    "taskmgr": "taskmgr",
    "settings": "ms-settings:",
    "paint": "mspaint",
    "spotify": "spotify:",
    "arduino": "arduino-ide",
    "arduino ide": "arduino-ide",
}

_DANGEROUS_PATTERNS = re.compile(
    r"(remove-item\b.*(-recurse|-force)|del\s+/s|rmdir\s+/s|rd\s+/s|"
    r"format-volume|format\s+[a-z]:|diskpart|bcdedit|reg\s+delete|"
    r"stop-computer|restart-computer|shutdown\s+|clear-content|"
    r"rm\s+-rf|takeown|icacls\s+.*\/grant)",
    re.IGNORECASE,
)

_SYSTEM_PATHS = (
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
)

_confirm_callback: Callable[[str], bool] | None = None


def set_confirm_callback(cb: Callable[[str], bool] | None) -> None:
    """Optional callback returning True if user approved a destructive action."""
    global _confirm_callback
    _confirm_callback = cb


def is_dangerous_command(cmd: str) -> bool:
    return bool(_DANGEROUS_PATTERNS.search(cmd or ""))


def _is_system_path(path_str: str) -> bool:
    try:
        resolved = str(Path(path_str).expanduser().resolve()).lower()
        return any(resolved.startswith(p) for p in _SYSTEM_PATHS)
    except Exception:
        return False


def _press_vk(vk_code: int, times: int = 1) -> None:
    user32 = ctypes.windll.user32
    KEYEVENTF_KEYUP = 0x0002
    for _ in range(max(1, min(20, times))):
        user32.keybd_event(vk_code, 0, 0, 0)
        time.sleep(0.02)
        user32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)
        time.sleep(0.02)


def get_current_time() -> str:
    now = datetime.datetime.now()
    return now.strftime("Current local time is %A, %B %d, %Y at %I:%M %p.")


def get_system_status() -> str:
    info: dict[str, Any] = {"time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    try:
        ps = (
            "$cpu=(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average;"
            "$os=Get-CimInstance Win32_OperatingSystem;"
            "$ramPct=[math]::Round((($os.TotalVisibleMemorySize-$os.FreePhysicalMemory)/$os.TotalVisibleMemorySize)*100,1);"
            "$disk=Get-PSDrive C;"
            "$diskFreeGB=[math]::Round($disk.Free/1GB,1);"
            "$bat=Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty EstimatedChargeRemaining;"
            "Write-Output \"CPU=${cpu}% RAM=${ramPct}% DiskCFree=${diskFreeGB}GB Battery=${bat}%\""
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=6,
        )
        if res.stdout.strip():
            info["system"] = res.stdout.strip()
    except Exception as exc:
        info["system_error"] = str(exc)

    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if gpu.returncode == 0 and gpu.stdout.strip():
            info["gpu"] = gpu.stdout.strip()
    except Exception:
        pass

    return json.dumps(info)


def open_app(name: str) -> str:
    raw = (name or "").strip()
    if not raw:
        return "Error: app name is empty."
    target = _APP_ALIASES.get(raw.lower(), raw)
    try:
        if target.startswith(("http://", "https://", "ms-settings:", "spotify:")):
            os.startfile(target)
        else:
            # Use Start-Process so Windows resolves PATH and App Paths cleanly
            subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", f'Start-Process "{target}"'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return f"Opened {raw}."
    except Exception as exc:
        return f"Failed to open {raw}: {exc}"


def open_url(url: str) -> str:
    target = (url or "").strip()
    if not target:
        return "Error: URL is empty."
    if not target.startswith(("http://", "https://")):
        target = "https://" + target
    try:
        webbrowser.open(target)
        return f"Opened URL {target}."
    except Exception as exc:
        return f"Failed to open URL: {exc}"


def web_search(query: str, site: str = "google") -> str:
    q = (query or "").strip()
    if not q:
        return "Error: query is empty."
    from urllib.parse import quote_plus

    enc = quote_plus(q)
    if site.lower() == "youtube":
        url = f"https://www.youtube.com/results?search_query={enc}"
    else:
        url = f"https://www.google.com/search?q={enc}"
    try:
        webbrowser.open(url)
        return f"Searched {site} for '{q}'."
    except Exception as exc:
        return f"Failed to search {site}: {exc}"


def list_files(path: str = ".") -> str:
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"Path not found: {p}"
        if not p.is_dir():
            return f"Not a directory: {p}"
        entries = []
        for item in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:60]:
            tag = "[DIR]" if item.is_dir() else f"{item.stat().st_size}B"
            entries.append(f"{tag:8} {item.name}")
        return f"Directory {p} ({len(entries)} shown):\n" + "\n".join(entries)
    except Exception as exc:
        return f"Error listing {path}: {exc}"


def read_file(path: str, max_chars: int = 3500) -> str:
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists() or not p.is_file():
            return f"File not found: {p}"
        data = p.read_text(encoding="utf-8", errors="replace")
        if len(data) > max_chars:
            return data[:max_chars] + f"\n...[truncated {len(data) - max_chars} chars]"
        return data
    except Exception as exc:
        return f"Error reading {path}: {exc}"


def write_file(path: str, content: str, append: bool = False) -> str:
    try:
        p = Path(path).expanduser().resolve()
        if _is_system_path(str(p)):
            if config.PC_TOOLS_CONFIRM_DESTRUCTIVE and (not _confirm_callback or not _confirm_callback(f"Write system path {p}")):
                return f"Blocked: writing to system path {p} requires confirmation."
        p.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with p.open(mode, encoding="utf-8") as fh:
            fh.write(content)
        return f"{'Appended to' if append else 'Wrote'} {p} ({len(content)} chars)."
    except Exception as exc:
        return f"Error writing {path}: {exc}"


def search_files(directory: str, pattern: str = "*") -> str:
    try:
        root = Path(directory).expanduser().resolve()
        if not root.exists():
            return f"Directory not found: {root}"
        matches = []
        for item in root.rglob(pattern):
            if ".venv" in item.parts or "node_modules" in item.parts or ".git" in item.parts:
                continue
            matches.append(str(item))
            if len(matches) >= 30:
                break
        if not matches:
            return f"No files matching '{pattern}' in {root}."
        return "\n".join(matches)
    except Exception as exc:
        return f"Error searching files: {exc}"


def run_powershell(command: str, timeout: int = 20) -> str:
    cmd = (command or "").strip()
    if not cmd:
        return "Error: command is empty."
    if is_dangerous_command(cmd) and config.PC_TOOLS_CONFIRM_DESTRUCTIVE:
        if not _confirm_callback or not _confirm_callback(f"Run dangerous command: {cmd}"):
            return f"Needs confirmation before running potentially destructive command: {cmd}"
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=max(3, min(60, int(timeout))),
            cwd=str(config.BASE_DIR.parent),
        )
        out = (res.stdout or "").strip()
        err = (res.stderr or "").strip()
        combined = "\n".join(part for part in (out, f"STDERR: {err}" if err else "") if part)
        if not combined:
            combined = f"(exit code {res.returncode}, no output)"
        return combined[:3500]
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout}s."
    except Exception as exc:
        return f"PowerShell error: {exc}"


def media_control(action: str, steps: int = 3) -> str:
    key = (action or "").strip().lower().replace(" ", "_")
    aliases = {
        "mute": "volume_mute",
        "unmute": "volume_mute",
        "louder": "volume_up",
        "quieter": "volume_down",
        "pause": "play_pause",
        "play": "play_pause",
        "next": "next_track",
        "previous": "prev_track",
        "prev": "prev_track",
    }
    key = aliases.get(key, key)
    vk = _VK_CODES.get(key)
    if vk is None:
        return f"Unknown media action '{action}'. Use: volume_up, volume_down, volume_mute, play_pause, next_track, prev_track."
    try:
        repeat = int(steps) if key in ("volume_up", "volume_down") else 1
        _press_vk(vk, times=repeat)
        return f"Media action '{key}' done."
    except Exception as exc:
        return f"Media control error: {exc}"


def get_clipboard() -> str:
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        text = res.stdout.strip()
        return text[:2000] if text else "(clipboard is empty)"
    except Exception as exc:
        return f"Clipboard read error: {exc}"


def set_clipboard(text: str) -> str:
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value $input"],
            input=text,
            text=True,
            timeout=5,
        )
        return f"Copied {len(text)} chars to clipboard."
    except Exception as exc:
        return f"Clipboard write error: {exc}"


def take_screenshot(save_path: str = "") -> str:
    target = save_path.strip() or str(config.DATA_DIR / f"screenshot_{int(time.time())}.png")
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    escaped = target.replace("'", "''")
    ps = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "Add-Type -AssemblyName System.Drawing; "
        "$b=[System.Windows.Forms.SystemInformation]::VirtualScreen; "
        "$bmp=New-Object System.Drawing.Bitmap $b.Width,$b.Height; "
        "$g=[System.Drawing.Graphics]::FromImage($bmp); "
        "$g.CopyFromScreen($b.Location,[System.Drawing.Point]::Empty,$b.Size); "
        f"$bmp.Save('{escaped}',[System.Drawing.Imaging.ImageFormat]::Png); "
        "$g.Dispose(); $bmp.Dispose();"
    )
    try:
        res = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=10)
        if res.returncode == 0 and Path(target).exists():
            return f"Screenshot saved to {target}"
        return f"Screenshot failed: {res.stderr.strip()}"
    except Exception as exc:
        return f"Screenshot error: {exc}"


# Dispatch table
_TOOL_FUNCS: dict[str, Callable[..., str]] = {
    "get_current_time": get_current_time,
    "get_system_status": get_system_status,
    "open_app": open_app,
    "open_url": open_url,
    "web_search": web_search,
    "list_files": list_files,
    "read_file": read_file,
    "write_file": write_file,
    "search_files": search_files,
    "run_powershell": run_powershell,
    "media_control": media_control,
    "get_clipboard": get_clipboard,
    "set_clipboard": set_clipboard,
    "take_screenshot": take_screenshot,
}


# Ollama native tool-calling schemas
OLLAMA_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the user's current local date, day of week, and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": "Check CPU load, RAM usage, free disk space, battery %, and NVIDIA GPU VRAM/utilization.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Open an installed Windows application (chrome, edge, notepad, calc, explorer, vscode, cmd, powershell, terminal, spotify, settings, taskmgr, arduino, etc.).",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "App name or executable"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Open a specific website URL in the user's default browser.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Full URL or domain name"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Open a Google or YouTube search in the browser.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "site": {"type": "string", "enum": ["google", "youtube"], "description": "Where to search"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and folders inside a directory on the user's computer.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Directory path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the text contents of a file on the user's computer.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Absolute or relative file path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create, overwrite, or append text to a file on the user's computer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path"},
                    "content": {"type": "string", "description": "Text content to write"},
                    "append": {"type": "boolean", "description": "True to append instead of overwrite"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for files matching a glob pattern inside a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "Folder to search"},
                    "pattern": {"type": "string", "description": "Glob pattern like *.py or *notes*"},
                },
                "required": ["directory", "pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_powershell",
            "description": "Run a Windows PowerShell command to automate tasks, inspect processes/ports/network/files, run scripts, or manage the PC.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "PowerShell command to execute"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "media_control",
            "description": "Control Windows volume and media playback.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["volume_up", "volume_down", "volume_mute", "play_pause", "next_track", "prev_track"],
                    },
                    "steps": {"type": "integer", "description": "Steps for volume_up/volume_down (default 3)"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_clipboard",
            "description": "Read current text from the Windows clipboard.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_clipboard",
            "description": "Copy text to the Windows clipboard.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "take_screenshot",
            "description": "Capture a screenshot of the user's desktop and save it as a PNG.",
            "parameters": {
                "type": "object",
                "properties": {"save_path": {"type": "string", "description": "Optional output PNG path"}},
                "required": [],
            },
        },
    },
]


def execute_tool(name: str, arguments: dict[str, Any] | str | None) -> str:
    """Safely invoke a registered PC tool by name."""
    fn = _TOOL_FUNCS.get(name)
    if fn is None:
        return f"Unknown tool: {name}"
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except Exception:
            args = {}
    elif isinstance(arguments, dict):
        args = arguments
    else:
        args = {}

    print(f"[Tools] -> {name}({args})")
    try:
        result = str(fn(**args))
    except Exception as exc:
        result = f"Tool '{name}' failed: {exc}"
    preview = result.replace("\n", " ")[:140]
    print(f"[Tools] <- {name}: {preview}")
    return result
