# HEALTH_REPORT.md template

Use this structure. Omit empty sections. Keep the wording plain, and keep each finding self-contained so it can be fixed on its own.

```markdown
# Project Health Report: <project name>

_Audited <date> · <N> source files (<languages>) · deep review: <areas> · skimmed: <areas>_

## Summary
<3–5 sentences: what the project is, overall health, the biggest risk in one sentence, and what to fix first.>

| Severity | Count |
|---|---|
| 🔴 Critical | n |
| 🟠 High | n |
| 🟡 Medium | n |
| 🔵 Low | n |

## Project map
- **Entry points:** …
- **Main modules and how they connect:** … (from graphify or manual mapping: god nodes, cycles)
- **External dependencies and I/O:** databases, APIs, files, queues
- **Tests and CI:** what exists, what's missing

## Scorecard
| Area | Rating | Notes |
|---|---|---|
| Crash safety / error handling | Good / Fair / Poor | … |
| Types & contracts | … | type-checker result: X errors, Y suppressions |
| Memory & OOM | … | … |
| Concurrency | … | … |
| Security | … | … |
| Performance | … | … |
| Maintainability & tests | … | … |

## Findings

### 🔴 C1. <short title>
- **Where:** `path/to/file.ts:123` (also `other.ts:45`)
- **Category:** Memory & OOM
- **What breaks:** <failure scenario: trigger → what happens, e.g. "Uploading a 2 GB CSV loads it fully into memory via readFileSync; the process is OOM-killed and all in-flight requests fail.">
- **Evidence:** <short code excerpt or checker output>
- **Fix:** <concrete change, with a short code sketch if useful>
- **Confidence:** High / Medium / Low

### 🟠 H1. …
(continue in severity order: C*, H*, M*, L*)

## Improvement suggestions
Changes that aren't bugs but would make the project sturdier. Order by value for effort. Examples: add runtime validation at API boundaries, turn on `strict` mode, add a CI type-check step, add tests for <risky module>, split <god file>.

## Checks run
| Tool | Result |
|---|---|
| tsc --noEmit | 12 errors (8 in src/api) |
| eslint | not run: not installed |
| graphify | built (AST only, local) |

## Not covered
<Areas skipped or only skimmed, and checks that couldn't run, so the user knows the limits of this report.>
```
