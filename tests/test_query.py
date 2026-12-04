"""Parser and planner/executor tests.

Parser tests need nothing. Engine tests build a small synthetic database
(400 objects, 2 media types) in a temp directory, so they run anywhere.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.query.parser import FindQuery, GetQuery, QuerySyntaxError, parse  # noqa: E402


# ------------------------------------------------------------------ parser
@pytest.mark.parametrize("text", [
    "FIND IMAGE WHERE camera = 'drone' AND capture_time >= '2026-01-01' LIMIT 100",
    "FIND AUDIO WHERE duration < 30 LIMIT 10",
    "FIND IMAGE SIMILAR TO 'query.jpg' LIMIT 10",
    "FIND IMAGE WHERE camera = 'drone' SIMILAR TO 'query.jpg' LIMIT 10",
    "FIND VIDEO WHERE duration < 60 SIMILAR TO 'example.mp4' LIMIT 20".replace("VIDEO", "IMAGE"),
    "FIND AUDIO WHERE speaker = 'unknown' AND timestamp >= '2026-01-01' SIMILAR TO 'sample.wav' LIMIT 5",
    "FIND OBJECT WHERE object_id = 513",
    "GET 513",
    "find image where tags contains 'vehicle' and capture_time between '2025-01-01' and '2025-02-01'",
    "EXPLAIN FIND AUDIO SIMILAR TO [0.1, 2, -3e-2] BY SEGMENT USING EXACT LIMIT 3;",
])
def test_spec_queries_parse(text):
    q = parse(text)
    assert isinstance(q, (FindQuery, GetQuery))


def test_parse_structure():
    q = parse("EXPLAIN FIND IMAGE WHERE a != 3 AND t BETWEEN 1 AND 2 SIMILAR TO 7 USING VECTOR_FIRST, IVF LIMIT 4")
    assert q.explain and q.media == "IMAGE" and q.limit == 4 and q.hints == {"VECTOR_FIRST", "IVF"}
    assert [(p.attr, p.op, p.value, p.value2) for p in q.where] == [("a", "!=", 3, None), ("t", "BETWEEN", 1, 2)]
    assert q.similar.kind == "object" and q.similar.value == 7
    assert parse("FIND IMAGE WHERE n = 'it''s'").where[0].value == "it's"


@pytest.mark.parametrize("bad", [
    "FIND IMAGES", "SELECT * FROM t", "FIND IMAGE WHERE camera 'x'", "FIND IMAGE LIMIT 0",
    "FIND IMAGE LIMIT 5 extra", "GET 'x'", "FIND IMAGE WHERE a = 'unterminated",
    "FIND IMAGE USING HNSW", "FIND IMAGE SIMILAR TO 1 USING EXACT, HNSW",
    "FIND IMAGE SIMILAR TO 1 USING FILTER_FIRST", "FIND OBJECT SIMILAR TO 1",
    "FIND IMAGE SIMILAR TO 1 BY SEGMENT", "FIND IMAGE WHERE a BETWEEN 1", "FIND IMAGE SIMILAR TO [1, ]",
])
def test_syntax_errors(bad):
    with pytest.raises(QuerySyntaxError):
        parse(bad)


# ------------------------------------------------------------------ engine on a small synthetic db
@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    from mmdb.db import Database
    from mmdb.index.manager import IndexManager
    from mmdb.query.engine import QueryEngine
    from mmdb.query.stats import build_stats
    from mmdb.storage.catalog import Catalog
    from mmdb.storage.vectors import VectorStore
    from mmdb.vector.engine import VectorEngine
    root = str(tmp_path_factory.mktemp("db"))
    rng = np.random.default_rng(0)
    cat = Catalog(root)
    cams = ["drone", "phone", "tripod"]
    img_vecs, aud_vecs = [], []
    for i in range(1, 401):
        img = i <= 200
        rec = {"object_id": i, "media_type": "IMAGE" if img else "AUDIO", "location": "inline", "size": 10,
               "capture_time": f"2025-{1 + i % 12:02d}-{1 + i % 28:02d}T12:00:00",
               "tags": ["a"] + (["rare"] if i % 50 == 0 else []), "scene": ["X", "Y"][i % 2]}
        if img:
            rec.update(camera=cams[i % 3], emb=["image", i - 1])
            img_vecs.append(rng.standard_normal(8))
        else:
            rec.update(duration=float(i % 7), emb=["audio", i - 201])
            aud_vecs.append(rng.standard_normal(6))
        cat.insert(rec)
    cat.close()
    vs = VectorStore(root + "/vectors")
    vs.write_collection("image", np.array(img_vecs), np.arange(1, 201))
    vs.write_collection("audio", np.array(aud_vecs), np.arange(201, 401))
    specs = [{"name": "pk", "attr": "object_id", "kind": "hash", "key": "int"},
             {"name": "cam", "attr": "camera", "kind": "hash", "key": "str"},
             {"name": "tg", "attr": "tags", "kind": "hash", "key": "str", "multi": True},
             {"name": "bt", "attr": "capture_time", "kind": "btree", "key": "time"}]
    IndexManager(root + "/indexes", specs).build_all(Catalog(root))
    build_stats(Catalog(root), root + "/stats.json")
    cfg = {"db": {"path": root, "buffer_pages": 16}, "media_roots": {}, "indexes": specs,
           "embedding": {"audio_segment_sec": 1.0}, "planner": {"ann_min_rows": 50}}
    db = Database(cfg)
    ve = VectorEngine(db)
    ve.build_ann("image", "hnsw", M=8, efConstruction=100, efSearch=100)
    ve.build_ann("image", "ivf", nlist=8, nprobe=8)
    return QueryEngine(Database(cfg))


def _all(engine):
    return [r for _, r in engine.db.catalog.scan()]


@pytest.mark.parametrize("where", [
    "camera = 'drone'", "tags CONTAINS 'rare'", "capture_time >= '2025-06-01'",
    "capture_time BETWEEN '2025-03-01' AND '2025-05-15' AND camera != 'phone'", "scene = 'X' AND camera = 'tripod'",
])
@pytest.mark.parametrize("hint", ["SCAN", "INDEX", None])
def test_metadata_strategies_agree(engine, where, hint):
    from mmdb.query.engine import matches, normalize
    q = f"FIND IMAGE WHERE {where}" + (f" USING {hint}" if hint else "")
    try:
        res = engine.execute(q)
    except ValueError:            # USING INDEX on a predicate without an index
        assert hint == "INDEX"
        return
    preds = normalize(parse(q.split(" USING")[0]).where)
    exp = sorted(r["object_id"] for r in _all(engine) if matches(r, "IMAGE", preds))
    assert sorted(r["object_id"] for r in res.rows) == exp


def test_point_lookup_and_get(engine):
    a = engine.execute("GET 77")
    b = engine.execute("FIND OBJECT WHERE object_id = 77")
    assert a.rows[0]["object_id"] == b.rows[0]["object_id"] == 77
    assert b.plan.strategy == "INDEX LOOKUP" and b.metrics["catalog_pages"] == 1
    assert engine.execute("GET 9999").rows == []


def test_limit_stops_early(engine):
    r = engine.execute("FIND OBJECT WHERE tags CONTAINS 'a' LIMIT 5")
    assert len(r.rows) == 5 and r.metrics["records_examined"] == 5


def _truth(engine, where, qid, k):
    from mmdb.query.engine import matches, normalize
    preds = normalize(parse(f"FIND IMAGE WHERE {where}").where) if where else []
    col = engine.vec.vs.get("image")
    q = np.asarray(col.vectors[qid - 1])
    ok = [r["object_id"] for r in _all(engine) if matches(r, "IMAGE", preds) and r["object_id"] != qid]
    s = {o: float(col.vectors[o - 1] @ q) for o in ok}
    return sorted(s, key=lambda o: -s[o])[:k]


@pytest.mark.parametrize("hint", ["FILTER_FIRST", "VECTOR_FIRST", "FILTER_FIRST, SCAN", "VECTOR_FIRST, EXACT", ""])
@pytest.mark.parametrize("where", ["camera = 'drone'", "tags CONTAINS 'rare'", "capture_time < '2025-04-01'"])
def test_hybrid_strategies_correct(engine, hint, where):
    q = f"FIND IMAGE WHERE {where} SIMILAR TO 10" + (f" USING {hint}" if hint else "") + " LIMIT 5"
    res = engine.execute(q)
    got = [r["object_id"] for r in res.rows]
    exp = _truth(engine, where, 10, 5)
    assert 10 not in got
    if "FILTER_FIRST" in hint or "EXACT" in hint:
        assert got == exp                                # exact strategies are exact
    else:
        assert len(set(got) & set(exp)) >= 4            # ANN may miss one at this size


def test_vector_only_and_explain(engine):
    r = engine.execute("FIND IMAGE SIMILAR TO 10 USING EXACT LIMIT 7")
    assert [x["object_id"] for x in r.rows] == _truth(engine, None, 10, 7)
    plan = engine.execute("EXPLAIN FIND IMAGE WHERE camera = 'drone' SIMILAR TO 10 LIMIT 5")
    assert plan.rows == [] and "HYBRID" in plan.plan.strategy and plan.plan.alternatives
    cross = engine.execute("FIND AUDIO SIMILAR TO [1, 0, 0, 0, 0, 0] LIMIT 3")
    assert len(cross.rows) == 3 and all(x["media_type"] == "AUDIO" for x in cross.rows)


def test_stats_selectivity(engine):
    from mmdb.query.parser import Predicate
    st = engine.stats
    assert st.selectivity("IMAGE", Predicate("camera", "=", "drone")) == pytest.approx(66 / 200, abs=0.01)
    assert st.selectivity("IMAGE", Predicate("tags", "CONTAINS", "rare")) == pytest.approx(4 / 200)
    assert st.selectivity("AUDIO", Predicate("camera", "=", "drone")) == 0.0
    half = st.selectivity("ALL", Predicate("capture_time", ">=", "2025-07-01T00:00:00"))
    assert 0.3 < half < 0.7


def test_label_values_ignore_case(engine):
    """'x', 'DRONE' and 'Rare' find the same rows as the stored spellings."""
    for typed, stored in [("scene = 'x'", "scene = 'X'"), ("camera = 'DRONE'", "camera = 'drone'"),
                          ("tags CONTAINS 'Rare'", "tags CONTAINS 'rare'")]:
        a = engine.execute(f"FIND IMAGE WHERE {typed}").rows
        b = engine.execute(f"FIND IMAGE WHERE {stored}").rows
        assert a and [r["object_id"] for r in a] == [r["object_id"] for r in b]


def test_shell_backslash_commands(capsys):
    """\\help, \\plan and \\q are recognised (shlex must not eat the backslash)."""
    from mmdb.cli import Shell
    sh = Shell.__new__(Shell)
    sh.show_plan = False
    assert sh.command("\\plan on") is True and sh.show_plan is True
    assert sh.command("\\help") is True
    assert "unknown command" not in capsys.readouterr().out
    assert sh.command("\\q") is False
