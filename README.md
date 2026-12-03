# deep-method-critic

Test-time deliberation over a study design. The model's step-by-step written critique is the product.

CPR Phase II, Frame A (Test-Time Deliberation), tool 1. It critiques a study *design*, not results, and surfaces a written critique for a researcher to weigh. It never issues a verdict. The human is the epistemic ground.

## What it does

deep-method-critic reads a study design (research questions, method, sample, claims, instruments) and produces two things:

1. A set of deterministic findings from a methodological linter. Encoded pitfalls fire as severity-chipped critique items with evidence and a suggested fix. This runs with no model.
2. A written critique from a reasoning model: ordered steps, each arguing one of the most consequential methodological risks, in priority order. Each step is the model's written justification, produced as part of its answer. It is not a transcript of the model's internal reasoning, and it is not evidence.

The point is that you review the argument, not a verdict. So the critique, not a score, is what the tool foregrounds.

## Verification-chain mode

The model layer can wander into confident invention. Verification-chain mode is the guard: the engine, not the model, grades each critique step against the deterministic findings.

- `verified`: the step is anchored to a linter finding that actually fired.
- `extends`: a substantive concern the linter did not catch (useful, treat as a lead).
- `unverified`: the step claims an anchor that did not fire (treat with caution).

The model does not get to grade its own critique. The engine checks its claimed anchors against what the deterministic core actually found. This is the same discipline the rest of CPR applies to synthetic data, turned onto a model's own output.

## AI paradigm

LLM (reasoning / test-time deliberation).

Critiquing a study design is open-ended work, not a lookup: weighing competing methodological concerns, following their consequences, and arguing why a design might mislead. A reasoning model spending deliberate test-time compute is the right fit, and its written critique, step by step, is the product the researcher reviews. The critique is the model's justification, written as part of its answer, not a record of how it reached it. A deterministic linter runs first and always, and verification-chain mode anchors each step to the linter's findings, so the critique stays tied to known facts.

Run `dmc paradigm` to print this at the tool level.

## No synthetic data, no Provenance Hash

deep-method-critic produces no synthetic data. It reads a design and emits critique text. There is no `_cpr_synthetic` block and no Synthetic Provenance Hash, by design. Provenance theatre where there is nothing synthetic to track would be noise. Tools that generate participants, personas or transcripts carry the hash; this one does not.

## Install

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -e ".[dev,ui]" --no-build-isolation
```

The model layer uses `litellm`, a core dependency, so any provider works. If a model call fails, the tool keeps the deterministic findings and shows a note that names the error, in the report, the JSON export and on stderr.

### Choosing a model

The model is picked in this order: the `--model` flag (or the Streamlit model field), then the `CPR_LLM_MODEL` environment variable, then the default `anthropic/claude-opus-5-5`. The written critique is the product, so the default is a strong reasoning model. Each provider needs its own key:

```bash
export ANTHROPIC_API_KEY=...   # dmc critique design.json --model anthropic/claude-opus-5-5
export OPENAI_API_KEY=...      # dmc critique design.json --model openai/gpt-6.2-astra
export GEMINI_API_KEY=...      # dmc critique design.json --model gemini/gemini-4-carbon
ollama pull llama3.1           # dmc critique design.json --model ollama/llama3.1   (local, no key)
```

Reasoning effort is picked the same way: the `--effort` flag (or the Streamlit select), then `CPR_LLM_EFFORT`, then `medium`. It takes `low`, `medium`, `high`, `xhigh` or `max`, and is sent only to models that support reasoning; litellm maps it to each provider's own setting. A provider that does not accept a level returns an error, and the note shows it. The export records the effort sent and the reasoning tokens used.

Each model call has a hard time limit: `--timeout` (seconds), then `CPR_LLM_TIMEOUT`, then 300.
It is a wall-clock limit, so a provider connection that stalls while still open is cut too.
On timeout the rule-based result stands and the note says the call timed out.

### Tested models

On 2026-12-03 the ship check ran this tool once per provider with `critique examples/checkout_survey.json --verify` at the default effort (medium):

| Model | Effort | Completed | Reasoning tokens | Output tokens | Cost | Time |
|---|---|---|---|---|---|---|
| `anthropic/claude-opus-5-5` | medium | yes | 0 | 968 | $0.025 | 11 s |
| `gemini/gemini-4-carbon` | medium | yes | 805 | 1349 | $0.031 | 36 s |
| `openai/gpt-6.2-astra` | medium | yes | 0 | 545 | $0.029 | 16 s |

At the default effort, Opus 5.5 did no reasoning on this tool in testing: 0 reasoning tokens in all three repeats and in the check above. `--effort high` gave a small amount, 188 to 530 reasoning tokens over three repeats. GPT-6.2 Astra also reported 0 reasoning tokens at medium in this check.

In wider testing the same day, this tool was run on its main example with `anthropic/claude-opus-5-5`, `gemini/gemini-4-carbon` and `openai/gpt-6.2-astra`, as part of testing across the Frame A tools. Gemini 4 Carbon stalled for 10 to 17 minutes and returned no result on 5 of its 25 runs across those tools, about one in five. The 5-minute time limit (`--timeout`) now cuts such a call, and the rule-based result stands.

## CLI

```bash
dmc critique examples/checkout_survey.json               # linter + model critique
dmc critique examples/checkout_survey.json --no-llm      # deterministic core only
dmc critique examples/checkout_survey.json --verify      # verification-chain mode
dmc critique examples/checkout_survey.json --effort low  # less reasoning, faster and cheaper
dmc critique examples/checkout_survey.json --timeout 120  # per-call time limit in seconds (default 300)
dmc deliberate examples/checkout_survey.json             # critique foregrounded
dmc report examples/checkout_survey.json                 # full text report
dmc export examples/checkout_survey.json -o out.json     # versioned JSON (cpr.dmc.export/1)
dmc paradigm                                             # paradigm + rationale
```

Every command that can call a model accepts `--no-llm`, `--verify`, `--model`, `--effort` and `--timeout`.

## Streamlit

```bash
streamlit run deep_method_critic/app.py
```

Frame A visual language: deep violet accent `#4f3d8f`, set once in `ui_state.py`, light theme only, DM Sans and DM Mono, three-column layout, cream main, card rows with severity chips. The model's critique renders as ordered step cards, with verification chips in verification-chain mode.

## The rule library

The deterministic core is a linter, honest about being one. It fires on textual and structural heuristics over the design, so it is fast, reproducible, and cheap, and it is not an oracle. The model layer adds the depth.

- R01 depth question answered by a breadth method
- R02 prevalence question answered by a small-n depth method
- R03 population claim from a small sample
- R04 sample size not specified
- R05 population claim from a non-probability sample
- R06 causal claim from a non-experimental design
- R07 comparative claim without a comparison
- R08 self-report only (say/do gap risk)
- R09 single method carrying actionable claims
- R10 leading or loaded instrument wording
- R11 no saturation or adequacy rationale for a qualitative n
- R12 no pilot or pretest mentioned
- R13 analysis approach not stated
- R14 analysis strategy mismatched to method
- R15 claims exceed the recruitment frame
- R16 demand characteristics in a moderated, evaluative session

## Input format

A study design is a JSON or YAML object. All fields are optional except `title`.

```json
{
  "title": "Do users prefer the redesigned checkout?",
  "research_questions": ["Why do users abandon the checkout?"],
  "method": "Unmoderated survey with a satisfaction rating",
  "sample_size": 8,
  "sampling_strategy": "convenience sample from our mailing list",
  "recruitment": "existing customers only",
  "data_collection": "self-report survey",
  "analysis_approach": "",
  "claims": ["Most users prefer the new checkout."],
  "instruments": ["Don't you find the new checkout easier to use?"],
  "notes": "Evaluating our own prototype."
}
```

See `examples/` for a flawed design, a small-n usability test, and a clean design.

## Build

- Rule-based deterministic core and an additive model layer. A failed model call keeps the findings and names the error.
- `paradigm` command and `--no-llm` flag, per the Phase II conventions.
- pytest suite, CI on Python 3.10, 3.11, 3.12.
- Versioned export `cpr.dmc.export/1`.

## IP

Clean. A pure critique tool: no synthetic data, no agents, no orchestration, no causal auto-linkage. It composes nothing and mediates nothing. Not on any constraint list.

## License

MIT.
