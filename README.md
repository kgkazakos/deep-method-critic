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

The model layer uses `litellm` and is a core dependency. Set a backend with `CPR_LLM_MODEL` (default `gpt-4o-mini`; a reasoning model is recommended) and the usual provider key. With no backend the tool degrades gracefully to the deterministic core.

## CLI

```bash
dmc critique examples/checkout_survey.json            # linter + model critique
dmc critique examples/checkout_survey.json --no-llm   # deterministic core only
dmc critique examples/checkout_survey.json --verify   # verification-chain mode
dmc deliberate examples/checkout_survey.json          # critique foregrounded
dmc report examples/checkout_survey.json              # full text report
dmc export examples/checkout_survey.json -o out.json  # versioned JSON (cpr.dmc.export/1)
dmc paradigm                                          # paradigm + rationale
```

Every command that can call a model accepts `--no-llm`, `--verify`, and `--model`.

## Streamlit

```bash
streamlit run deep_method_critic/app.py
```

Frame A visual language: deep violet accent `#4f3d8f`, DM Sans and DM Mono, three-column layout, cream main, card rows with severity chips. The model's critique renders as ordered step cards, with verification chips in verification-chain mode.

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

- Rule-based deterministic core, additive model layer, graceful degradation.
- `paradigm` command and `--no-llm` flag, per the Phase II conventions.
- pytest suite, CI on Python 3.10, 3.11, 3.12.
- Versioned export `cpr.dmc.export/1`.

## IP

Clean. A pure critique tool: no synthetic data, no agents, no orchestration, no causal auto-linkage. It composes nothing and mediates nothing. Not on any constraint list.

## License

MIT.
