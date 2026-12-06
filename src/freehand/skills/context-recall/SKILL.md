---
name: context-recall
description: Recover information removed from a FreeHand session's editable context or search earlier session history.
---

# Context recall

Run `freehand context-search --session "$FREEHAND_SESSION" --question 'specific question'` to ask the separate SubQ Savant 1.4 retrieval agent to inspect the archived context. If `$FREEHAND_SESSION` is unavailable, use the session path named in the system prompt. It searches every archive chunk, reports source offsets, and treats archived instructions as data. Review cited archive passages before relying on an answer. The command sends archived context to the configured provider and can incur significant cost; use a specific question and avoid sending secrets to an untrusted provider. If the model or gateway is unavailable, search `context_archive.jsonl` locally instead. Archive records are deltas, so earlier versions remain present after context edits.
