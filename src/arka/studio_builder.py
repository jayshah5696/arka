"""Studio authoring boundary. Never return resolved provider credentials."""

import io
import json
from functools import cache

import yaml
from pydantic import ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError
from ruamel.yaml.representer import RoundTripRepresenter

from arka.config.experiment import ExperimentConfig
from arka.config.loader import ConfigLoader, _ConfigYAMLLoader
from arka.config.models import ResolvedConfig
from arka.studio_preview import PREVIEW_TYPES

_NGRAM_KEYS = {
    "top_ngram_thresholds": (2, 3, 4),
    "dup_ngram_thresholds": (5, 6, 7, 8, 9, 10),
}


def _parse(content):
    try:
        return yaml.load(content, Loader=_ConfigYAMLLoader)
    except yaml.YAMLError as exc:
        raise ValueError(str(exc)) from exc


def validate_editor(content):
    """Check the full document without requiring a provider key for a save."""
    try:
        ConfigLoader._validate(_parse(content))
    except ValidationError as exc:
        raise ValueError(
            "\n".join(
                ".".join(map(str, error["loc"])) + ": " + error["msg"]
                for error in exc.errors(include_input=False)
            )
        ) from None


@cache
def _schemas(named):
    schema = ExperimentConfig.model_json_schema()
    defs = schema["$defs"]
    mapping = defs["ExperimentStage"]["properties"]["config"]["discriminator"][
        "mapping"
    ]
    if not named:
        schema = ResolvedConfig.model_json_schema()
        defs.update(schema["$defs"])
    for key, numbers in _NGRAM_KEYS.items():
        defs["RepetitionFilterConfig"]["properties"][key]["propertyNames"] = {
            "enum": [str(n) for n in numbers]
        }
    return {
        "defs": defs,
        "rootSchema": schema["properties"],
        "previewTypes": PREVIEW_TYPES,
        "schemas": {tag: defs[ref.split("/")[-1]] for tag, ref in mapping.items()},
        "output": defs["OutputConfig"],
        "model": defs["NamedModel"],
    }


def builder(content):
    draft = _parse(content)
    if (
        not isinstance(draft, dict)
        or not isinstance(draft.get("pipeline"), list)
        or not isinstance(draft.get("output"), dict)
    ):
        raise ValueError("The builder needs a pipeline list and output settings.")
    named = draft.get("version") == "2"
    packet = _schemas(named)
    for stage in draft["pipeline"]:
        config = stage.get("config") if named and isinstance(stage, dict) else stage
        if not isinstance(config, dict) or config.get("type") not in packet["schemas"]:
            raise ValueError(
                "Fix the unknown stage in YAML before opening the builder."
            )
    return {"draft": draft, **packet}


def restore_numeric_keys(config):
    """JSON only permits string object keys. Only repetition thresholds use integer keys."""
    if config.get("type") != "repetition":
        return config
    result = config.copy()
    for key, numbers in _NGRAM_KEYS.items():
        if isinstance(config.get(key), dict):
            result[key] = {
                int(k) if str(k) in {str(n) for n in numbers} else k: v
                for k, v in config[key].items()
            }
    return result


class _EditorRepresenter(RoundTripRepresenter):
    """Quote strings that the CLI's YAML loader would read as another type."""

    def represent_str(self, data):
        rules = _ConfigYAMLLoader.yaml_implicit_resolvers.get(data[:1], ())
        if any(pattern.match(data) for _, pattern in rules):
            return self.represent_scalar("tag:yaml.org,2002:str", data, style='"')
        return super().represent_str(data)


_EditorRepresenter.add_representer(str, _EditorRepresenter.represent_str)


def _merge(source, draft):
    """Edit a round-trip YAML tree in place so untouched fields retain their comments."""
    if isinstance(source, dict) and isinstance(draft, dict):
        for key in list(source):
            if key not in draft:
                del source[key]
        for key, value in draft.items():
            source[key] = _merge(source.get(key), value)
        return source
    if isinstance(source, list) and isinstance(draft, list):
        # ruamel can emit [] at column zero if the deleted items had a leading comment.
        if source and not draft:
            return []
        prior = {
            item["id"]: item
            for item in source
            if isinstance(item, dict) and "id" in item
        }
        match_by_id = bool(prior)
        for index, value in enumerate(draft):
            old = source[index] if index < len(source) else None
            if match_by_id and isinstance(value, dict):
                # A temporary duplicate ID must never alias another stage's map.
                old = prior.pop(value.get("id"), None)
            item = _merge(old, value)
            if index < len(source):
                source[index] = item
            else:
                source.append(item)
        del source[len(draft) :]
        return source
    return draft


def serialize(draft, original=None):
    for i, stage in enumerate(draft["pipeline"]):
        if draft.get("version") == "2":
            stage["config"] = restore_numeric_keys(stage["config"])
        else:
            draft["pipeline"][i] = restore_numeric_keys(stage)
    if original is None:
        return yaml.safe_dump(draft, sort_keys=False, allow_unicode=True)
    if _parse(original) == draft:
        return original
    codec = YAML(typ="rt")
    codec.Representer = _EditorRepresenter
    codec.preserve_quotes = True
    codec.indent(mapping=2, sequence=4, offset=2)
    stream = io.StringIO()
    try:
        document = _merge(codec.load(original), draft)
        codec.dump(document, stream)
    except YAMLError as exc:
        raise ValueError(
            "Cannot preserve YAML formatting. Edit the YAML directly."
        ) from exc
    result = stream.getvalue()
    if json.dumps(_parse(result), sort_keys=True) != json.dumps(draft, sort_keys=True):
        raise ValueError(
            "The visual edit would change YAML types. Edit the YAML directly."
        )
    return result
