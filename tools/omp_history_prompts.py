#!/usr/bin/env python3
"""Turn OMP session JSONL files into token-id prompts for switch_bench.py.

Each --session becomes one conversation.  The renderer keeps the session's system prompt, message text, tool calls,
tool results, and assistant thinking as text, using the chat special tokens.  It is not OMP's exact provider
template, but it preserves the real token content and lengths.

  python3 tools/omp_history_prompts.py --config strata-unsloth-ud-iq4_xs.json \
      --session <a.jsonl> --session <b.jsonl> --out /tmp/omp_prompts.json
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch_test import tokenizer  # noqa: E402


def content_text(c):
    kind = c.get('type')
    if kind == 'text':
        return c.get('text', '')
    if kind == 'thinking':
        return c.get('thinking', '')
    if kind == 'toolCall':
        return f"[tool call {c.get('name')}]\n{json.dumps(c.get('arguments'), ensure_ascii=False)}\n"
    if kind == 'toolResult':
        value = c.get('content')
        if isinstance(value, list):
            return '\n'.join(content_text(x) for x in value)
        return str(value)
    return ''


def render(path):
    system, messages = '', []
    for line in open(path):
        record = json.loads(line)
        if record.get('type') == 'session_init':
            prompt = record.get('systemPrompt')
            system = '\n'.join(prompt) if isinstance(prompt, list) else str(prompt or '')
        elif record.get('type') == 'message':
            message = record['message']
            role = message.get('role')
            text = '\n'.join(x for x in (content_text(c) for c in message.get('content', [])) if x)
            if text:
                messages.append(('assistant' if role == 'assistant' else 'user', text))
    out = []
    if system:
        out.append('<|im_start|>system\n' + system + '<|im_end|>\n')
    for role, text in messages:
        out.append(f'<|im_start|>{role}\n{text}<|im_end|>\n')
    out.append('<|im_start|>assistant\n')
    return ''.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--session', action='append', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    config = json.loads(Path(a.config).read_text())
    tok = tokenizer(config['tokenizer'])
    prompts, labels = [], []
    for path in a.session:
        ids = tok.encode(render(path), parse_special=True)
        prompts.append(ids)
        labels.append(Path(path).stem)
        print(f'{path}: {len(ids)} tokens')
    Path(a.out).write_text(json.dumps({'labels': labels, 'prompts': prompts}) + '\n')


if __name__ == '__main__':
    main()
