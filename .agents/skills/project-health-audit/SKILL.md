---
name: project-health-audit
description: Whole-project health check that maps a codebase and finds where it can break — crashes and runtime errors, out-of-memory (OOM) and memory leaks, type mismatches, swallowed errors, race conditions, security holes and performance traps — then writes one ranked HEALTH_REPORT.md with file:line, how it fails, and a suggested fix. Use this whenever the user asks to audit, health-check, stress-test or "find what's wrong with" a project or repo, asks where their code could crash, leak memory, run out of memory or hit type errors, wants a detailed overview of a codebase plus improvement suggestions, or is about to ship and wants to know the risks — even if they don't say "audit". Not for reviewing a single small diff or PR (use code review for that).
---

# Project Health Audit

Produce a detailed picture of a project and a ranked list of the places where it can realistically break, each backed by evidence from the code and paired with a concrete fix. The value is in **verified, specific** findings — a short report of real problems beats a long list of generic advice, because the user will act on it.

## Ground rules

- **Read-only by default.** Don't edit project code, config, lockfiles or git state. Only write `HEALTH_REPORT.md` (and graphify's `graphify-out/` if graphify is used). Fix things only if the user asks after seeing the report.
- **No new downloads.** Use tools already installed on the machine or in the project. If a useful checker or graphify is missing, note it in the report (or ask once) instead of installing it. For Node tools use `npx --no-install …` so nothing is fetched.
- **Running the project's own checkers executes project config** (e.g. ESLint configs, mypy plugins, `cargo` build scripts). That's fine for the user's own code; if the project came from somewhere untrusted, ask before running anything and fall back to reading code only.
- Never send project code to external services.

## Workflow

### 1. Scope and map the project

Find out what you're auditing before judging it:

- Languages, frameworks, entry points (main files, servers, CLIs, handlers, jobs), package manifests, test setup, CI config, and roughly how big it is.
- If the user named a folder or area to focus on, stay there.
- **Graphify (optional, local only):** if `graphify-out/graph.json` already exists, use it (`graphify query "…"`, `GRAPH_REPORT.md`) to find god nodes (most-connected files), import cycles and cross-module links. If graphify is installed but no graph exists and the project is large or unfamiliar, build one following the `graphify` skill with `GRAPHIFY_BACKEND=none` (code-only AST pass — no LLM, nothing leaves the machine). If graphify isn't installed, skip it and map manually with Glob/Grep; mention in the report that a graph could add more structure.
- For large projects (> ~300 source files), pick hot spots to go deep on: entry points, god nodes / most-imported modules, the largest and most-changed files (`git log --format= --name-only | sort | uniq -c | sort -rn | head -30` if it's a git repo), and code handling I/O, user input, money, auth or concurrency. Say in the report which areas got a deep look and which only a skim.

### 2. Run the project's own checkers (read-only)

Static tools catch whole classes of type and runtime errors cheaply, and their output is hard evidence. See `references/tooling.md` for detection and exact commands per ecosystem (TypeScript, Python, Go, Rust, Java/Kotlin, C#, etc.). Run only what is configured or installed, never with `--fix`/`--write`, and cap noisy output (summarize counts by rule; keep the worst examples). Record which tools ran, which were missing, and which failed to run.

### 3. Analyze through focused lenses (in parallel when possible)

Each lens is a different way a program breaks; looking through one at a time finds far more than one generic pass. Full checklists are in `references/lenses.md`.

| Lens | Looks for |
|---|---|
| **Crashes & runtime errors** | null/undefined access, unchecked indexing, unhandled promise rejections/exceptions, bad parsing, missing env/config, resource cleanup |
| **Silent failures** | swallowed errors, empty catch, catch-all fallbacks that hide bugs, ignored return values |
| **Types & contracts** | type mismatches, unsafe casts/`any`, unchecked external data (JSON, DB rows, API responses), schema drift between layers |
| **Memory & OOM** | unbounded caches/maps/queues, loading whole files or tables into memory, leaks via listeners/timers/closures, unbounded recursion or concurrency, missing pagination/streaming |
| **Concurrency & state** | races, shared mutable state, missing awaits, non-atomic read-modify-write, deadlocks, retry storms |
| **Security** | injection, auth gaps, secrets in code, unsafe deserialization, SSRF, path traversal |
| **Performance** | N+1 queries, quadratic loops on growing data, blocking I/O on hot paths, missing indexes/timeouts |
| **Maintainability & tests** | god files, cycles, dead code, duplicated logic, untested risky paths |

**In Claude Code, dispatch these as parallel subagents** in a single message so they run concurrently. Use the installed specialist agents where they fit and give each one the project map from step 1, the files/areas to focus on, the matching section of `references/lenses.md`, and the instruction to return findings as `severity | file:line | what breaks and how | evidence | suggested fix | confidence`:

- `silent-failure-hunter` → silent failures (+ crash lens)
- `type-design-analyzer` → types & contracts (give it the type-checker output too)
- `security-auditor` → security
- `code-reviewer` → concurrency & state, performance, maintainability
- a general-purpose agent with the **Memory & OOM** checklist (no specialist agent covers it)
- `web-performance-auditor` only if there is a web frontend

Tell each agent the audit is read-only. If agents aren't available (e.g. another CLI), work through the lenses yourself one at a time.

### 4. Verify, dedupe, rank

Agents and linters produce false positives; the report is only trustworthy if every finding was checked. For each candidate:

- Open the cited code and confirm the problem is real and reachable (who calls it, with what data). Drop it if a guard elsewhere already prevents it, or mark confidence *Low* if you can't tell.
- Merge duplicates reported by several lenses into one finding.
- Write a concrete **failure scenario**: the input/state that triggers it and what the user would see (crash, wrong data, OOM kill, hang, leak).
- Rank by severity:
  - **Critical** — likely in normal use and causes data loss, security breach, crash of the whole service, or OOM.
  - **High** — realistic trigger; crashes a request/feature, corrupts data, or leaks memory over time.
  - **Medium** — needs unusual input/load, or degrades rather than breaks.
  - **Low** — code smell or hardening that would make future bugs less likely.

### 5. Write HEALTH_REPORT.md

Write it at the project root (or where the user asked) using the template in `references/report-template.md`. Keep it scannable: overview and scorecard first, then findings ordered Critical → Low, then improvement suggestions and what wasn't covered. Every finding needs a `file:line`, the failure scenario, and a fix (a short code sketch when it helps).

Then reply in chat with a short summary: counts by severity, the top 3–5 issues in one line each, and the report path. Offer to fix specific findings — don't start fixing on your own.

## Scaling the effort

- **Small project or one folder:** skip graphify and parallel agents if they'd cost more than they add; do the lenses yourself.
- **Medium/large project:** full workflow; spend most time on hot spots.
- **User asked about one concern only** (e.g. "where could this OOM?"): run just that lens plus verification, and use the same report format with only that section.
