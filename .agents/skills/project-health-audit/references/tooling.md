# Project checkers (read-only)

Detect what the project already uses, then run only those tools, and only if they're installed. Never add `--fix`, `--write`, `-w` or anything that edits files, and never install missing tools. If a tool isn't available, write "not run: <tool> not installed" in the report.

Cap output: pipe through `head -200` (or redirect to a temp file and summarize). Report counts per rule/error code plus the worst examples.

| Ecosystem | Detect by | Commands (no installs) |
|---|---|---|
| TypeScript | `tsconfig.json`, `typescript` in package.json | `npx --no-install tsc --noEmit -p .` |
| JS/TS lint | `eslint.config.*`, `.eslintrc*` | `npx --no-install eslint .` |
| JS tests (only if user wants) | `test` script | don't run tests by default; they can be slow or have side effects |
| Node deps | `package-lock.json` / `pnpm-lock.yaml` | `npm audit --omit=dev --json` contacts the npm registry, so skip it unless the user agrees |
| Python types | `mypy.ini`, `[tool.mypy]`, `pyrightconfig.json`, `[tool.pyright]` | `mypy .` or `pyright` (whichever is configured and installed) |
| Python lint | `ruff.toml`, `[tool.ruff]`, `.flake8` | `ruff check .` (no `--fix`) or `flake8` |
| Go | `go.mod` | `go vet ./...` (uses the module cache; if modules aren't downloaded, set `GOFLAGS=-mod=mod` **only** with the user's OK; otherwise skip) |
| Rust | `Cargo.toml` | `cargo check --offline` and `cargo clippy --offline` (build scripts run; skip for untrusted code) |
| Java/Kotlin | `pom.xml`, `build.gradle*` | usually needs a networked build, so skip and rely on code review unless the project is already built |
| C# | `*.csproj`, `*.sln` | `dotnet build --no-restore` (only if already restored) |
| PHP | `phpstan.neon`, `psalm.xml` | `vendor/bin/phpstan analyse --no-progress` if present |
| Ruby | `.rubocop.yml`, `sorbet/` | `bundle exec rubocop --format simple` / `srb tc` if installed |

On Windows, prefer the same commands in the user's shell. `npx --no-install` fails fast instead of downloading when the tool is missing.

## Reading the output
- **Type errors** go to the Types lens and are usually High when on a runtime path, Medium otherwise.
- **Lint rules that indicate real bugs**, such as `no-floating-promises`, `no-unused-vars` on error variables, `require-await`, ruff `B`/`BLE`/`S` codes, and clippy `unwrap_used`, become findings. Pure style rules only get a count in the scorecard.
- Count suppressions (`@ts-ignore`, `# type: ignore`, `eslint-disable`, `#[allow(...)]`) with Grep and report the hot spots.
