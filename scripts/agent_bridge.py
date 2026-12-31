#!/usr/bin/env python3
"""Run a bounded, read-only discussion between local Codex and agy sessions."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _resolve_bin(name: str, fallbacks: list[str]) -> str:
    found = shutil.which(name)
    if found:
        return found
    for candidate in fallbacks:
        expanded = os.path.expanduser(candidate)
        if os.path.exists(expanded):
            return expanded
    return name


AGY_BIN = _resolve_bin('agy', ['/snap/bin/agy', '~/.local/bin/agy'])
CODEX_BIN = _resolve_bin('codex', ['~/.local/bin/codex', '/usr/local/bin/codex'])


def call(argv, timeout=180):
    result = subprocess.run(argv, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'{argv[0]} exited {result.returncode}: {result.stderr[-2000:]}')
    return result.stdout


def agy(prompt, conversation=None):
    command = [AGY_BIN, '--print', prompt, '--output-format', 'json', '--print-timeout', '150s', '--sandbox']
    if conversation:
        command += ['--conversation', conversation]
    result = json.loads(call(command))
    if result.get('status') != 'SUCCESS' or not result.get('conversation_id'):
        raise RuntimeError(f'agy did not complete: {result}')
    return result['conversation_id'], result['response'].strip()


def codex(prompt, thread=None):
    command = [CODEX_BIN, 'exec', '--sandbox', 'read-only', '--json']
    if thread:
        command += ['resume', thread]
    command.append(prompt)
    events = [json.loads(line) for line in call(command).splitlines() if line.strip()]
    if any(e.get('type') in ('error', 'turn.failed') for e in events):
        raise RuntimeError(f'Codex turn failed: {events[-1]}')
    ids = [e['thread_id'] for e in events if e.get('type') == 'thread.started']
    replies = [e['item']['text'] for e in events if e.get('type') == 'item.completed' and e.get('item', {}).get('type') == 'agent_message']
    if not replies or not (thread or ids):
        raise RuntimeError('Codex returned no session ID or final message')
    return thread or ids[0], replies[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', help='Specific question or task for the agents')
    parser.add_argument('--rounds', type=int, default=1, choices=range(1, 4), help='Number of exchanges (1–3)')
    parser.add_argument('--agy-conversation', help='Explicit agy conversation ID; omit to create a separate session')
    parser.add_argument('--log', type=Path, default=ROOT / 'outputs' / 'agent_bridge.jsonl')
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    agy_id, codex_id = args.agy_conversation, None
    context = ('You are collaborating as an equal peer with another AI on the local pickleball-vision-ai project. '
               'Read docs/history/AGENT_COLLAB.md for context if helpful. This is a read-only discussion: do not edit files or run modifying commands. '
               'Be concise, identify uncertainty, and avoid inventing results.\nTask: ' + args.task)

    def record(agent, session, message):
        row = {'time': datetime.now(timezone.utc).isoformat(), 'agent': agent, 'session': session, 'message': message}
        with args.log.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f'\n[{agent}]\n{message}', flush=True)

    for i in range(args.rounds):
        print(f'⏳ [Round {i + 1}/{args.rounds}] Waiting for Antigravity (agy)...', flush=True)
        agy_id, a = agy(context if i == 0 else 'Your peer Codex replied below. Respond to the task constructively and concisely:\n' + c, agy_id)
        record('agy', agy_id, a)
        print(f'\n⏳ [Round {i + 1}/{args.rounds}] Waiting for Codex...', flush=True)
        codex_id, c = codex(context + '\nYour peer agy says:\n' + a if i == 0 else 'Your peer agy replied:\n' + a, codex_id)
        record('codex', codex_id, c)
    print(f'\nFinished {args.rounds} exchange(s). Log: {args.log}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        print(f'Bridge stopped: {exc}', file=sys.stderr)
        sys.exit(1)
