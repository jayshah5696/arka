import json
from pathlib import Path

import pytest
import yaml

from arka.studio_builder import builder, serialize, validate_editor


@pytest.mark.parametrize("path", sorted(Path("examples").glob("*.yaml")), ids=str)
def test_editing_path_keeps_comments_and_semantics(path):
    text = path.read_text()
    data = json.loads(json.dumps(builder(text)))
    draft = data["draft"]
    assert serialize(draft, text) == text
    draft["output"]["path"] = "edited.jsonl"
    changed = serialize(draft, text)
    expected = yaml.safe_load(text)
    expected["output"]["path"] = "edited.jsonl"
    assert yaml.safe_load(changed) == expected
    assert text.splitlines()[0] in changed
    validate_editor(changed)


def test_browser_round_trip_repetition_keys_and_multiline_prompt():
    text = Path("examples/01-minimal.yaml").read_text()
    draft = json.loads(json.dumps(builder(text)))["draft"]
    prompt = next(s for s in draft["pipeline"] if s["type"] == "prompt_based_generator")
    prompt["prompt_template"] += "\nAdditional instruction.\n"
    draft["pipeline"].append(
        {"type": "repetition", "top_ngram_thresholds": {"2": 0.25}}
    )
    changed = serialize(draft, text)
    validate_editor(changed)
    stages = yaml.safe_load(changed)["pipeline"]
    assert stages[-1]["top_ngram_thresholds"] == {2: 0.25}
    assert prompt in stages
    assert "\n" in prompt["prompt_template"]


def test_nested_stage_and_union_schemas():
    text = Path("examples/09-decision-models.yaml").read_text()
    packet = builder(text)
    nested = packet["schemas"]["prompt_based_generator"]["properties"]["best_of_n"]
    assert (
        "keep_per_seed" in packet["defs"][nested["$ref"].split("/")[-1]]["properties"]
    )
    panel = next(
        s for s in packet["draft"]["pipeline"] if s["type"] == "decision_panel"
    )
    panel["include"] = ["a", "b"]
    changed = serialize(packet["draft"], text)
    assert panel in yaml.safe_load(changed)["pipeline"]


def test_validation_checks_hidden_stages_without_credentials():
    text = Path("examples/00-local-chat.yaml").read_text()
    with pytest.raises(ValueError, match="path"):
        validate_editor(text.replace("path: ./seeds/00-chat.jsonl", ""))


def test_visual_edit_quotes_cli_ambiguous_strings():
    text = Path("examples/00-local-chat.yaml").read_text()
    draft = builder(text)["draft"]
    draft["pipeline"].extend(
        [
            {"id": "lang", "config": {"type": "language", "allowed": ["en", "no"]}},
            {
                "id": "yes",
                "config": {
                    "type": "canary",
                    "phrases": ["on", "OFF", "Yes", "1:20", "NO"],
                },
            },
        ]
    )
    changed = serialize(draft, text)
    assert yaml.safe_load(changed) == draft
    assert changed.startswith(text.splitlines()[0])
    validate_editor(changed)


def test_duplicate_stage_id_keeps_both_configs_editable_in_yaml():
    text = Path("examples/00-local-chat.yaml").read_text()
    draft = builder(text)["draft"]
    draft["pipeline"][1]["id"] = "source"
    changed = serialize(draft, text)
    assert yaml.safe_load(changed) == draft
    with pytest.raises(ValueError, match="unique"):
        validate_editor(changed)


def test_clearing_commented_list_preserves_following_field():
    original = """pipeline:
  - type: filter
    words:
      # example
      - apple
    enabled: true
"""
    draft = yaml.safe_load(original)
    draft["pipeline"][0]["words"] = []
    assert yaml.safe_load(serialize(draft, original)) == draft
