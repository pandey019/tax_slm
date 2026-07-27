"""The corpus builder decides what your model knows. Test it like it matters."""
import json

from taxslm.data.build_corpus import Source, build


def _write(tmp_path, name, texts):
    p = tmp_path / name
    with p.open("w") as f:
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")
    return str(p)


def _src(tmp_path, name, n, weight, word):
    texts = [f"doc {i} " + f"{word} " * 100 for i in range(n)]
    return Source(name=name, kind="local", licence="test", weight=weight,
                  path=_write(tmp_path, f"{name}.jsonl", texts))


def test_weights_control_the_mix(tmp_path):
    """A 3:1 weight must produce a 3:1 token split. This IS the domain/general balance."""
    srcs = [_src(tmp_path, "general", 400, 3.0, "alpha"),
            _src(tmp_path, "domain", 400, 1.0, "beta")]
    r = build(srcs, tmp_path / "out", target_tokens=40_000)
    g = r["sources"]["general"]["tokens"]
    d = r["sources"]["domain"]["tokens"]
    assert 2.7 < g / d < 3.3, (g, d)


def test_duplicates_are_dropped(tmp_path):
    """Duplicated training data makes a model memorise. It must be removed."""
    same = ["identical " * 100] * 50
    s = Source(name="dupes", kind="local", licence="test",
               path=_write(tmp_path, "d.jsonl", same))
    r = build([s], tmp_path / "out", target_tokens=100_000)
    assert r["sources"]["dupes"]["documents"] == 1
    assert r["sources"]["dupes"]["skipped_duplicates"] == 49


def test_short_junk_is_dropped(tmp_path):
    s = Source(name="junk", kind="local", licence="test", min_chars=200,
               path=_write(tmp_path, "j.jsonl", ["tiny"] * 20 + ["ok " * 200]))
    r = build([s], tmp_path / "out", target_tokens=100_000)
    assert r["sources"]["junk"]["skipped_too_short"] == 20
    assert r["sources"]["junk"]["documents"] == 1


def test_provenance_is_always_recorded(tmp_path):
    """If you cannot say where every token came from, you cannot publish."""
    s = _src(tmp_path, "src", 50, 1.0, "x")
    out = tmp_path / "out"
    build([s], out, target_tokens=10_000)
    stats = json.loads((out / "corpus_stats.json").read_text())
    assert stats["sources"]["src"]["licence"] == "test"
    assert stats["sources"]["src"]["tokens"] > 0


def test_missing_source_does_not_crash(tmp_path):
    s = Source(name="gone", kind="local", licence="test", path=str(tmp_path / "nope.jsonl"))
    r = build([s], tmp_path / "out", target_tokens=1000)
    assert r["sources"]["gone"]["documents"] == 0
