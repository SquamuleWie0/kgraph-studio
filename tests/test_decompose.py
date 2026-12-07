"""Rule decomposition is deterministic, so it is safe to pin with exact strings.
The LLM path is not tested here — it depends on a key that may not exist."""

from kgrag.decompose import entities, rule_decompose


def test_two_named_entities_split():
    q = "Are director of film Auto Driver and director of film Kahani Hum Sab Ki both from the same country?"
    assert rule_decompose(q) == ["Auto Driver", "Kahani Hum Sab Ki"]


def test_comma_inside_title_survives():
    q = "Which film has the director died first, To Mary – With Love or Five Little Peppers And How They Grew?"
    subs = rule_decompose(q)
    assert "To Mary – With Love" in subs
    assert "Five Little Peppers And How They Grew" in subs


def test_lowercase_and_is_a_boundary():
    q = "Do both films King Uncle and Kanyaka (Film) have the directors from the same country?"
    assert rule_decompose(q) == ["King Uncle", "Kanyaka"]


def test_lowercase_particle_kept_in_name():
    assert "Femmes De Sade" in entities("Which film has the director born later, Femmes De Sade or La Carapate?")


def test_generic_parenthetical_dropped():
    subs = entities("Did the movies Souls Triumphant and The Workshop (Film), originate from the same country?")
    assert "Film" not in subs


def test_single_hop_falls_back_to_original():
    q = "Which country the director of film Lilli'S Marriage is from?"
    assert rule_decompose(q) == [q]


def test_no_entity_falls_back_to_original():
    q = "what is the capital?"
    assert rule_decompose(q) == [q]


def test_seed_vocab_not_rebuilt():
    """A prebuilt vocab must be used as-is; treating it as an adjacency dict
    silently drops every phrase seed."""
    from kgrag.graph.seed import make_seeds, phrase_vocab

    adj = {"q:rashomon": {"p:a": 0.5}, "p:a": {"q:rashomon": 1.0}}
    vocab = phrase_vocab(adj)
    assert make_seeds("Who directed Rashomon?", vocab, []) == {"q:rashomon": 1.0}


def test_alternatives_two_sided():
    """Comparison questions name two entities; both need their own walk."""
    from kgrag.decompose import alternatives

    assert alternatives("Which film has the director born earlier, Chungking Express or Rashomon?") \
        == ["Chungking Express", "Rashomon"]
    assert alternatives("Were Pavel and The Great Artiste both flown by the same unit?") \
        == ["Pavel", "The Great Artiste"]
    # one-sided questions must return [], otherwise the caller does an extra walk
    assert alternatives("Who is the paternal grandmother of the director of the film "
                        "that stars the actor born in Graz?") == []
