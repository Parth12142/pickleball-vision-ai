# Analysis lenses

Each section is a checklist for one way software breaks. Give the relevant section to the agent (or yourself) working that lens. Treat items as prompts for where to look, then confirm against the real code. Report only problems that are reachable.

## Contents
1. Crashes & runtime errors
2. Silent failures
3. Types & contracts
4. Memory & OOM
5. Concurrency & state
6. Security
7. Performance
8. Maintainability & tests

---

## 1. Crashes & runtime errors
- Property/method access on values that can be `null`/`undefined`/`None`: results of `find`, `get`, `dict.get`, regex matches, DB lookups, optional config, optional chaining missing.
- Array/list indexing and destructuring without length checks (`items[0]`, `split(",")[1]`).
- Parsing that can throw: `JSON.parse`, `int()`, `parseInt` returning `NaN`, date parsing, `decode`.
- Unhandled async errors: promises without `await`/`.catch`, `async` callbacks passed to `forEach`/event emitters, fire-and-forget tasks, missing global handlers in servers/workers.
- Exceptions crossing boundaries where nothing catches them (HTTP handler, queue consumer, CLI main), so one bad input kills the process.
- Required env vars/config read at use time with no validation at startup.
- Division by zero, integer overflow, recursion without a base case for some input.
- Resources not released on error paths (files, sockets, DB connections, locks): missing `finally`/`with`/`using`/`defer`.
- Version/platform assumptions: Node/Python APIs used that the declared engine version doesn't have; path separators; case-sensitive file names.

## 2. Silent failures
- Empty `catch`/`except: pass`, or catch blocks that only log at debug level.
- Broad catches (`catch (e)`, `except Exception`) that also swallow programming errors.
- Fallback values that hide failure (`return []` or a default config on error) where callers can't tell something went wrong.
- Ignored return values / error codes (Go `err` dropped, `subprocess` return code unchecked, `fetch` without `res.ok` check).
- Retries that give up quietly; background jobs whose failures go nowhere.
- Validation that logs and continues instead of rejecting.

## 3. Types & contracts
- Type-checker errors and suppressions (`@ts-ignore`, `@ts-expect-error`, `# type: ignore`, `as any`, `as unknown as T`, `cast(...)`), each a place where types and reality may disagree.
- External data trusted without runtime validation: `JSON.parse(...) as T`, `response.json()` typed by assertion, DB rows, env vars, query params, message payloads. Suggest schema validation (zod/pydantic/etc.) at the boundary.
- Mismatches between layers: API response shape vs. frontend types, DB schema vs. models, function called with arguments in the wrong order/units (ms vs s, cents vs dollars), optional vs. required fields.
- Implicit coercion bugs (`==` in JS, string + number, truthiness of `0`/`""`).
- Nullable returns typed as non-null; non-exhaustive switches over unions/enums.
- Python without type hints in core modules, or `Any` spreading through them.

## 4. Memory & OOM
- Unbounded in-memory collections that grow with traffic or time: module-level dicts/maps/arrays used as caches, memo tables, session stores, dedupe sets, queues. Look for a max size or TTL; none means a slow leak.
- Reading whole inputs into memory: `readFile`/`read()` of user-sized files, `SELECT *` without `LIMIT`, `.all()`/`fetchall()`/`toArray()` on big tables, loading a whole API pagination into one list, building big strings/arrays in loops. Suggest streaming, pagination, batching or generators.
- Leaks via references: event listeners/subscriptions/intervals added without removal (React effects without cleanup, `setInterval`, `on(...)` in request paths), closures capturing large objects, global registries, caches keyed by request objects.
- Unbounded concurrency: `Promise.all` over user-sized arrays, spawning a thread/goroutine/task per item, unbounded worker pools, so memory scales with input size.
- Unbounded recursion or deeply nested data (stack overflow), regexes with catastrophic backtracking on user input (CPU and memory).
- Large buffers per request (image/video processing, zip extraction with no size limit, compression bombs).
- Runtime limits: Node default heap, container memory limits vs. expected data size, Python processes per worker.
For each, estimate what input size or uptime triggers the problem ("~1M rows", "after ~N requests") when the code makes it possible.

## 5. Concurrency & state
- Read-modify-write on shared state without locks/transactions (counters, balances, inventory, files).
- Missing `await` causing work to run out of order; async code assuming sequential execution.
- Check-then-act races (exists → create; TOCTOU on files).
- Shared mutable module-level state in servers handling concurrent requests.
- Retries without backoff/jitter (retry storms), missing idempotency for retried operations.
- Timeouts missing on network/DB calls (hangs pile up and exhaust pools).
- Deadlock risk: inconsistent lock ordering, holding locks across awaits/I/O.

## 6. Security
- Injection: SQL/NoSQL built by string concatenation, shell commands with user input, `eval`/`new Function`, template injection.
- AuthN/AuthZ: endpoints without auth checks, object access without ownership checks (IDOR), JWT verification skipped/misconfigured.
- Secrets in code, config committed to git, secrets logged.
- XSS (`innerHTML`, `dangerouslySetInnerHTML` with user data), CSRF on cookie-auth state-changing routes, permissive CORS.
- SSRF (fetching user-supplied URLs), path traversal (user input in file paths), unsafe deserialization (`pickle`, `yaml.load`).
- Vulnerable or abandoned dependencies (only from lockfiles/audit output already available; don't fetch).

## 7. Performance
- N+1 queries (query inside a loop), missing DB indexes for frequent filters, unbounded queries.
- Quadratic or worse work on data that grows (nested loops over the same list, `array.includes` inside loops, repeated sorting).
- Blocking/synchronous I/O or CPU-heavy work on request paths / the event loop / UI thread.
- Missing caching of repeated expensive work, or caches with no invalidation.
- Frontend: huge bundles, render loops, unvirtualized long lists, layout thrash (use `web-performance-auditor` for depth).

## 8. Maintainability & tests
- God files/modules (very large, imported everywhere), import cycles, layers reaching into each other.
- Duplicated logic that will drift; dead code; TODO/FIXME/HACK in risky paths.
- Risky code with no tests: payment, auth, data migration, parsing, concurrency. Tests that assert nothing or are skipped.
- Missing CI checks (no type check, no lint, no tests in CI).
- Error messages/logging insufficient to debug production failures (no request IDs, swallowed stack traces).
