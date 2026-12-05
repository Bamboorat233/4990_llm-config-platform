"""End-to-end test: generated inference script -> stdout log -> parser -> verdicts -> score.

torch / numpy / transformers are replaced by tiny fakes so the generated
script's main() really runs on CPU without any ML dependency. The model
fake answers with a scripted sequence of verdict strings.
"""

from __future__ import annotations

import json
import runpy
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.codegen import generate_bundle
from app.parsing import parse_log_file
from app.parsing.verdicts import extract_verdicts_with_source
from app.registry import DEEPSEEK_ID, MISTRAL_ID, defaults_for
from app.schemas import ConfigRecord
from app.scoring import score_verdicts

ANSWERS = ["True", "False", "Conflicting", "True</s>", "banana", "Mostly True", ""]
GOLD = ["True", "False", "Conflicting", "True", "False", "True", "Conflicting"]


class FakeEncoding(dict):
    def to(self, device):
        self["device"] = device
        return self


def install_fakes(monkeypatch, answers):
    state = SimpleNamespace(counter=0, model_kwargs=None, tok_kwargs=None, generate_kwargs=[], prompts=[])

    numpy = types.ModuleType("numpy")
    numpy.random = SimpleNamespace(seed=lambda seed: None)

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.cuda = SimpleNamespace(
        is_available=lambda: False, empty_cache=lambda: None, manual_seed_all=lambda s: None
    )
    torch.distributed = SimpleNamespace(
        is_available=lambda: False, is_initialized=lambda: False,
        init_process_group=lambda **k: None, destroy_process_group=lambda: None,
    )

    @contextmanager
    def no_grad():
        yield

    torch.no_grad = no_grad

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            state.model_kwargs = {"model_id": model_id, **kwargs}
            return cls()

        def eval(self):
            return self

        def generate(self, input_ids, attention_mask, **kwargs):
            state.generate_kwargs.append(kwargs)
            out = []
            for prompt in input_ids:
                answer = answers[state.counter % len(answers)]
                state.counter += 1
                out.append(f"{prompt}\n### Response: Verdict: <verdict>\n### Response: Verdict: {answer}")
            return out

    class FakeTokenizer:
        pad_token = None

        @classmethod
        def from_pretrained(cls, tokenizer_id, **kwargs):
            state.tok_kwargs = {"tokenizer_id": tokenizer_id, **kwargs}
            return cls()

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            text = "|".join(f"{m['role']}:{m['content']}" for m in messages)
            state.prompts.append(text)
            return text

        def __call__(self, prompts, **kwargs):
            return FakeEncoding(input_ids=list(prompts), attention_mask=[1] * len(prompts))

        def decode(self, seq, **kwargs):
            return seq

    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = FakeModel
    transformers.AutoTokenizer = FakeTokenizer
    transformers.set_seed = lambda seed: None
    transformers.BitsAndBytesConfig = lambda **kw: SimpleNamespace(**kw)

    for name, module in (("numpy", numpy), ("torch", torch), ("transformers", transformers)):
        monkeypatch.setitem(sys.modules, name, module)
    return state


def write_dataset(path: Path, records: int = len(GOLD)) -> None:
    data = []
    for i in range(records):
        data.append({
            "claim": f"claim number {i}",
            "label": GOLD[i % len(GOLD)],
            "evidences": [
                {"questions": f"question {i}a?", "top_k_doc": [f"answer {i}a1", f"answer {i}a2"]},
                {"questions": f"question {i}b?", "top_k_doc": []},
            ],
        })
    path.write_text(json.dumps(data), encoding="utf-8")


def run_generated(tmp_path, monkeypatch, capsys, cfg: ConfigRecord, answers=ANSWERS, records=len(GOLD)):
    state = install_fakes(monkeypatch, answers)
    bundle = generate_bundle(cfg)
    script = tmp_path / bundle["script_filename"]
    script.write_text(bundle["script_code"], encoding="utf-8")
    data = tmp_path / "test.json"
    write_dataset(data, records)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [str(script), "--testDataFile", str(data), "--outputDir", str(out_dir)])
    runpy.run_path(str(script), run_name="__main__")
    stdout = capsys.readouterr().out
    log = tmp_path / "slurm-run.out"
    log.write_text(stdout, encoding="utf-8", newline="\n")
    return state, log, out_dir, bundle


def make(model=MISTRAL_ID, **overrides) -> ConfigRecord:
    payload = defaults_for(model, "inference")
    for dotted, value in overrides.items():
        node = payload
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    if model == DEEPSEEK_ID:
        payload["p"]["system_prompt"] = ""
    return ConfigRecord(**payload)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 7])
def test_generated_script_runs_and_log_round_trips_through_parser_and_scorer(
    tmp_path, monkeypatch, capsys, batch_size
):
    cfg = make(**{"f.batch_size": batch_size})
    state, log, out_dir, bundle = run_generated(tmp_path, monkeypatch, capsys, cfg)

    parsed = parse_log_file(log)
    assert parsed["family"] == "inference"
    assert parsed["status"] == "success"
    assert parsed["output_format"] == "banner"
    assert parsed["failed_phase"] is None
    assert all(p["outcome"] == "succeeded" for p in parsed["phases"])
    assert parsed["progress"]["records_done"] == len(GOLD)

    source, verdicts = extract_verdicts_with_source(
        log, marker=cfg.p.verdict_parse_marker, labels=cfg.c.label_values, layout="banner"
    )
    assert source == "parsed"
    assert [v["kind"] for v in verdicts] == [
        "exact", "exact", "exact", "recovered", "unparsed", "out_of_set", "empty",
    ]
    report = score_verdicts(verdicts, GOLD, marker=cfg.p.verdict_parse_marker,
                            labels=cfg.c.label_values, source=source)
    assert report["complete"] is True
    assert report["exact"] == 3 and report["recovered"] == 1
    assert report["accuracy"] == 1.0  # the three exact answers match gold

    saved = json.loads((out_dir / "verdicts.json").read_text(encoding="utf-8"))
    assert [row["index"] for row in saved] == list(range(len(GOLD)))
    assert saved[0]["verdict"] == "True" and saved[6]["verdict"] == "No response"

    assert len(state.generate_kwargs) == -(-len(GOLD) // batch_size)
    assert state.model_kwargs["local_files_only"] is True
    assert state.tok_kwargs["fix_mistral_regex"] is True


def test_default_run_uses_config_values_for_generate(tmp_path, monkeypatch, capsys):
    cfg = make(**{"f.temperature": 0.4, "f.top_k": None, "f.max_new_tokens": 33})
    state, *_ = run_generated(tmp_path, monkeypatch, capsys, cfg, records=2)
    kwargs = state.generate_kwargs[0]
    assert kwargs["max_new_tokens"] == 33 and kwargs["temperature"] == 0.4
    assert "top_k" not in kwargs
    assert kwargs["pad_token_id"] == cfg.f.pad_token_id and kwargs["eos_token_id"] == cfg.f.eos_token_id


@pytest.mark.parametrize(
    "mode, expect_in_prompt, expect_absent",
    [
        ("with_evidence", ["question 0a?", "answer 0a1", "No answer could be found !"], []),
        ("without_evidence", ["claim number 0"], ["question 0a?", "answer 0a1"]),
        ("question_only", ["question 0a?", "question 0b?"], ["answer 0a1"]),
        ("answer_only", ["answer 0a1"], ["question 0a?"]),
        ("all_questions_last_answer", ["question 0a?", "question 0b?", "No answer could be found !"], ["answer 0a1"]),
        ("all_questions_all_but_last_answer", ["question 0a?", "answer 0a1", "question 0b?"], ["No answer could be found !"]),
    ],
)
def test_evidence_modes_shape_the_prompt_the_model_sees(
    tmp_path, monkeypatch, capsys, mode, expect_in_prompt, expect_absent
):
    cfg = make(**{"c.evidence_config": mode})
    state, *_ = run_generated(tmp_path, monkeypatch, capsys, cfg, records=1)
    prompt = state.prompts[0]
    assert prompt.startswith("system:") and "|user:" in prompt
    for fragment in expect_in_prompt:
        assert fragment in prompt, (mode, fragment, prompt)
    for fragment in expect_absent:
        assert fragment not in prompt, (mode, fragment, prompt)


def test_random_evidence_mode_runs_and_uses_every_question_once(tmp_path, monkeypatch, capsys):
    cfg = make(**{"c.evidence_config": "random_evidence"})
    state, log, *_ = run_generated(tmp_path, monkeypatch, capsys, cfg, records=3)
    assert len(state.prompts) == 3
    assert parse_log_file(log)["status"] == "success"


def test_deepseek_script_omits_empty_system_prompt_and_appends_forced_prefix(tmp_path, monkeypatch, capsys):
    cfg = make(DEEPSEEK_ID, **{"f.forced_prefix": "<think>\n"})
    state, log, _, bundle = run_generated(tmp_path, monkeypatch, capsys, cfg, records=2)
    assert not state.prompts[0].startswith("system:")
    assert state.prompts[0].startswith("user:")
    generated_prompts = state.model_kwargs  # model was loaded with DeepSeek id
    assert generated_prompts["model_id"] == DEEPSEEK_ID
    assert "fix_mistral_regex" not in state.tok_kwargs
    assert parse_log_file(log)["status"] == "success"


def test_log_with_only_default_answers_has_no_unfinished_records(tmp_path, monkeypatch, capsys):
    cfg = make()
    _, log, *_ = run_generated(tmp_path, monkeypatch, capsys, cfg, answers=["False"], records=5)
    _, verdicts = extract_verdicts_with_source(log, marker=cfg.p.verdict_parse_marker, labels=cfg.c.label_values)
    assert [v["parsed"] for v in verdicts] == ["False"] * 5


def test_max_samples_limits_the_records(tmp_path, monkeypatch, capsys):
    cfg = make(**{"c.max_samples": 2})
    state, log, out_dir, _ = run_generated(tmp_path, monkeypatch, capsys, cfg, records=6)
    assert len(state.prompts) == 2
    assert len(json.loads((out_dir / "verdicts.json").read_text(encoding="utf-8"))) == 2


def test_script_without_test_file_fails_cleanly(tmp_path, monkeypatch, capsys):
    cfg = make(**{"c.test_data_file": None})
    install_fakes(monkeypatch, ANSWERS)
    bundle = generate_bundle(cfg)
    script = tmp_path / bundle["script_filename"]
    script.write_text(bundle["script_code"], encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(script)])
    with pytest.raises(ValueError, match="testDataFile"):
        runpy.run_path(str(script), run_name="__main__")


def test_help_flag_exits_zero_and_lists_overrides(tmp_path, monkeypatch, capsys):
    install_fakes(monkeypatch, ANSWERS)
    bundle = generate_bundle(make())
    script = tmp_path / bundle["script_filename"]
    script.write_text(bundle["script_code"], encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(script), "--help"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script), run_name="__main__")
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--modelId", "--testDataFile", "--outputDir", "--temperature"):
        assert flag in out
