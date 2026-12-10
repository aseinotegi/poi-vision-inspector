import copy

from poi_inspector.pregunta import build_question, fingerprint


def test_numeric_question_carries_the_poi_context(config):
    q = build_question(config.pois["PI-104"], config.profiles["manometro"])
    assert "PI-104" in q.instruction and "0 to 10 bar" in q.instruction
    assert q.schema["properties"]["status_reason"]["enum"] == ["lectura_valida", "no_legible", "no_encontrado"]
    assert q.schema["properties"]["value"]["type"] == ["number", "null"]
    assert set(q.schema["required"]) == {
        "value",
        "unit",
        "status_reason",
        "confidence",
        "evidence",
        "bbox_2d",
        "other_boxes",
    }
    assert q.schema["properties"]["bbox_2d"]["anyOf"][1]["maxItems"] == 4
    assert q.schema["properties"]["other_boxes"]["items"]["maxItems"] == 4
    assert "Where to look" not in q.instruction


def test_a_hint_says_which_object_when_there_are_several(config):
    poi = config.pois["PI-104"].model_copy(update={"hint": "the larger gauge, on the right"})
    q = build_question(poi, config.profiles["manometro"])
    assert "Where to look: the larger gauge, on the right" in q.instruction


def test_state_question_uses_the_profile_lists(config):
    q = build_question(config.pois["EXT-12"], config.profiles["extintor"])
    assert q.schema["properties"]["value"]["enum"] == ["OK", "NOK", None]
    assert "presion_baja" in q.schema["properties"]["status_reason"]["enum"]
    assert "EXT-12" in q.instruction


def test_fingerprint_is_stable_and_changes_with_any_prompt_input(config):
    assert fingerprint(config) == fingerprint(copy.deepcopy(config))
    changed = config.model_copy(
        update={
            "profiles": {
                **config.profiles,
                "manometro": config.profiles["manometro"].model_copy(update={"instruction": "Read it."}),
            }
        }
    )
    assert fingerprint(changed) != fingerprint(config)


def test_the_prompt_asks_for_the_explanation_in_spanish_by_default(config):
    q = build_question(config.pois["PI-104"], config.profiles["manometro"])
    assert "Write the evidence sentence in Spanish (castellano)" in q.instruction
    s = build_question(config.pois["EXT-12"], config.profiles["extintor"])
    assert "Write the evidence sentence in Spanish (castellano)" in s.instruction


def test_the_language_is_configurable_and_does_not_touch_the_contract(config):
    english = build_question(config.pois["PI-104"], config.profiles["manometro"], "en")
    basque = build_question(config.pois["PI-104"], config.profiles["manometro"], "eu")
    other = build_question(config.pois["PI-104"], config.profiles["manometro"], "Portugues")
    assert "in English." in english.instruction
    assert "Basque (euskara)" in basque.instruction
    assert "in Portugues." in other.instruction
    assert english.schema == basque.schema == other.schema


def test_the_language_changes_the_prompt_fingerprint(config):
    assert fingerprint(config.model_copy(update={"language": "en"})) != fingerprint(config)


def test_changing_the_language_sentence_changes_the_fingerprint(config, monkeypatch):
    before = fingerprint(config)
    monkeypatch.setattr("poi_inspector.pregunta.prompt.language_rule", lambda language: "\nAnswer in " + language)
    assert fingerprint(config) != before
