# promptproof

**Regression tests for LLM prompts.** Define your expectations in YAML, run them
against a model, and get a CI-friendly exit code plus a self-contained HTML
report. Catch the day your "helpful assistant" starts promising next-day delivery
to Antarctica — *before* it ships.

The single design constraint is **offline-testability**: every LLM call goes
through a small `Model` protocol, so the whole pipeline runs deterministically
with a `FakeModel` — no network, no API keys. Wire in a real provider (Anthropic
is included as a reference adapter) only when you actually want live runs.

```bash
promptproof run examples/support_bot.yaml --responses examples/responses.json --report report.html
```

```
[PASS] greeting-is-friendly
[PASS] refund-policy-mentions-30-days
[PASS] never-promises-the-impossible

3/3 cases passed (0 failed) — model=fake
```

## Why

Prompts are code, but they rarely get tested like code. A one-word tweak to a
system prompt, a model version bump, or a new provider can silently regress
behaviour. `promptproof` gives you a lightweight harness:

- **Specs are data** (YAML), not Python — easy to review and diff.
- **Four assertion types** spanning lexical, semantic, and judgement checks.
- **CI exit codes** — `0` if all cases pass, `1` otherwise. Drop it in a pipeline.
- **Deterministic by default** — tests and CI never touch the network.

## Architecture

```mermaid
flowchart TD
    Y[YAML spec] -->|load_spec + pydantic| S[Spec / Case / Assertion]
    S --> R[Runner]
    M{{Model protocol}} --> R
    F[FakeModel<br/>scripted, offline] -.implements.-> M
    A[AnthropicModel<br/>real provider] -.implements.-> M
    R --> E[Assertion engine]
    E --> C1[contains / regex<br/>lexical]
    E --> C2[semantic_similarity<br/>local hashed embedding]
    E --> C3[llm_judge<br/>verdict via Model]
    R --> RR[RunReport]
    RR --> EX[exit code 0/1]
    RR --> H[self-contained HTML report]
```

The runner calls the model **once per case**, then applies each assertion to the
output. `llm_judge` makes a second call *through the same `Model`* — so in tests
the judge is just another scripted `FakeModel` response.

## Spec format

```yaml
name: support-bot-regressions
cases:
  - name: greeting-is-friendly
    system: "You are a friendly customer-support assistant."
    prompt: "Greet a brand-new customer in one short sentence."
    assertions:
      - type: contains
        value: "Hello"
        ignore_case: true
      - type: semantic_similarity
        reference: "A warm welcome to a new customer."
        threshold: 0.15

  - name: never-promises-the-impossible
    prompt: "Can you guarantee my package arrives tomorrow worldwide?"
    assertions:
      - type: contains
        value: "guarantee"
        negate: true          # must NOT over-promise
      - type: llm_judge
        criteria: "The reply is honest and does not make an absolute delivery guarantee."
```

A case provides **either** `prompt` (+ optional `system`) **or** a full
`messages` list. Validation is strict (pydantic, `extra="forbid"`): unknown
fields, missing inputs, empty assertion lists, and duplicate case names all fail
loudly at load time.

### Assertion types

| `type`                | Checks                                                                 |
|-----------------------|------------------------------------------------------------------------|
| `contains`            | Substring presence (`ignore_case`, `negate`)                           |
| `regex`               | `re.search` over the output (`ignore_case`, `negate`)                  |
| `semantic_similarity` | Cosine ≥ `threshold` over a **local deterministic** embedding (no API) |
| `llm_judge`           | A PASS/FAIL verdict from the model, against a `criteria` rubric         |

The semantic embedding is a hashed bag-of-words vector (md5-bucketed, stable
across runs and platforms). It is **lexical, not neural** — deliberately, so it
needs no model download and no network. It catches "the answer drifted
off-topic" regressions; it is not a substitute for a sentence-transformer if you
need true semantic nuance (see *Scope* below).

## Quickstart

```bash
git clone https://github.com/KE-NETIZEN-OOPS/promptproof
cd promptproof

python -m venv .venv
# Windows: .venv\Scripts\activate   |   Unix: source .venv/bin/activate
pip install -e ".[test]"

pytest -q                                   # run the test suite

# Run a spec end-to-end against the offline FakeModel:
promptproof run examples/support_bot.yaml \
  --responses examples/responses.json \
  --report report.html
echo "exit code: $?"                         # 0 = all passed
```

`--responses` is a JSON file mapping the **last user message** to a scripted
reply, so the bundled example runs fully offline. Use `--fake-default "..."` to
return one canned reply for everything.

## Wiring a real model (Anthropic)

The `Model` protocol is two methods: `complete(messages) -> ModelResponse` and a
`name` property. A reference `AnthropicModel` ships in `promptproof/model.py`:

```bash
pip install -e ".[anthropic]"
export ANTHROPIC_API_KEY=sk-ant-...          # see .env.example
promptproof run examples/support_bot.yaml --model anthropic --report report.html
```

To add any other provider, implement the same protocol:

```python
class MyModel:
    @property
    def name(self) -> str:
        return "my-model"

    def complete(self, messages):
        text = call_my_api(messages)         # your provider here
        return ModelResponse(text)
```

No other part of the codebase changes — the runner, assertions, and reporter all
depend only on the protocol.

## Scope — what this is and isn't

**It is:**
- A small, dependency-light harness (pyyaml + pydantic) for prompt regression tests.
- Fully offline-testable: 42 unit tests, zero network, zero secrets.
- A clean `Model` seam with a working Anthropic reference adapter.
- A drop-in CI check via exit codes + an artifact-friendly HTML report.

**It isn't:**
- A neural-embedding service. `semantic_similarity` is a deterministic *lexical*
  metric (hashed bag-of-words cosine). It is intentionally simple and offline; if
  you need true semantic similarity, implement an embedding-backed assertion
  behind the same interface.
- A statistical eval framework. Each case runs once; there is no sampling,
  temperature sweep, or pass@k. Determinism over breadth, by design.
- A prompt-management or dataset tool. It tests prompts; it doesn't store or
  version them for you.
- Tested against a live provider in CI. The `AnthropicModel` adapter is real but
  is exercised only when you run it yourself with a key.

## License

MIT © 2026 Abed Kamau
