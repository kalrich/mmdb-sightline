"""Tokenizer and hand-written recursive-descent parser for the mmdb query language.

Grammar (EBNF; keywords are case-insensitive)
---------------------------------------------
    statement   := [ "EXPLAIN" ] ( find | get ) [ ";" ]
    get         := "GET" INT
    find        := "FIND" media
                   [ "WHERE" predicate { "AND" predicate } ]
                   [ "SIMILAR" "TO" target [ "BY" ( "SEGMENT" | "CLIP" ) ] ]
                   [ "USING" hint { "," hint } ]
                   [ "LIMIT" INT ]
    media       := "IMAGE" | "AUDIO" | "OBJECT"
    predicate   := IDENT cmp_op literal
                 | IDENT "CONTAINS" literal
                 | IDENT "BETWEEN" literal "AND" literal
    cmp_op      := "=" | "!=" | "<" | "<=" | ">" | ">="
    target      := STRING              (* path of a media file, e.g. 'query.jpg' *)
                 | INT                 (* object id of a stored object *)
                 | "[" NUMBER { "," NUMBER } "]"   (* raw embedding vector *)
    literal     := STRING | NUMBER | "TRUE" | "FALSE"
    hint        := "SCAN" | "INDEX" | "EXACT" | "HNSW" | "IVF"
                 | "FILTER_FIRST" | "VECTOR_FIRST"

Hints let an experiment or demo force a physical strategy; without them the
planner chooses. LIMIT defaults to 10 for similarity queries and to
unlimited for pure metadata queries.

Examples
    FIND IMAGE WHERE camera = 'drone' AND capture_time >= '2026-01-01' LIMIT 100
    FIND IMAGE SIMILAR TO 'query.jpg' LIMIT 10
    FIND IMAGE WHERE camera = 'drone' SIMILAR TO 513 USING FILTER_FIRST LIMIT 10
    FIND AUDIO WHERE tags CONTAINS 'dog' SIMILAR TO 'bark.wav' BY SEGMENT LIMIT 5
    FIND OBJECT WHERE object_id = 513
    GET 513
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

KEYWORDS = {"EXPLAIN", "GET", "FIND", "WHERE", "AND", "SIMILAR", "TO", "BY", "SEGMENT", "CLIP",
            "USING", "LIMIT", "IMAGE", "AUDIO", "OBJECT", "CONTAINS", "BETWEEN", "TRUE", "FALSE",
            "SCAN", "INDEX", "EXACT", "HNSW", "IVF", "FILTER_FIRST", "VECTOR_FIRST"}
HINTS = {"SCAN", "INDEX", "EXACT", "HNSW", "IVF", "FILTER_FIRST", "VECTOR_FIRST"}
CMP_OPS = {"=", "!=", "<", "<=", ">", ">="}

_TOKEN_RE = re.compile(r"""
    (?P<ws>\s+)
  | (?P<string>'(?:[^'\\]|\\.|'')*'|"(?:[^"\\]|\\.)*")
  | (?P<number>-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)
  | (?P<op><=|>=|!=|<>|=|<|>)
  | (?P<punct>[\[\],;])
  | (?P<ident>[A-Za-z_][A-Za-z0-9_.]*)
""", re.VERBOSE)


class QuerySyntaxError(ValueError):
    def __init__(self, msg: str, text: str = "", pos: int | None = None):
        self.pos = pos
        if pos is not None and text:
            msg = f"{msg}\n  {text}\n  {' ' * pos}^"
        super().__init__(msg)


@dataclass
class Token:
    kind: str      # KW, IDENT, STRING, NUMBER, OP, PUNCT, EOF
    value: Any
    pos: int


def tokenize(text: str) -> list[Token]:
    toks, i = [], 0
    while i < len(text):
        m = _TOKEN_RE.match(text, i)
        if not m:
            raise QuerySyntaxError(f"unexpected character {text[i]!r}", text, i)
        kind, raw = m.lastgroup, m.group()
        if kind == "string":
            q = raw[0]
            body = raw[1:-1].replace(q * 2, q)
            body = re.sub(r"\\(.)", r"\1", body)
            toks.append(Token("STRING", body, i))
        elif kind == "number":
            toks.append(Token("NUMBER", float(raw) if any(c in raw for c in ".eE") else int(raw), i))
        elif kind == "op":
            toks.append(Token("OP", "!=" if raw == "<>" else raw, i))
        elif kind == "punct":
            toks.append(Token("PUNCT", raw, i))
        elif kind == "ident":
            up = raw.upper()
            toks.append(Token("KW", up, i) if up in KEYWORDS else Token("IDENT", raw, i))
        i = m.end()
    toks.append(Token("EOF", None, len(text)))
    return toks


# ------------------------------------------------------------------ AST
@dataclass
class Predicate:
    attr: str
    op: str            # = != < <= > >= CONTAINS BETWEEN
    value: Any
    value2: Any = None  # upper bound for BETWEEN

    def __str__(self) -> str:
        if self.op == "BETWEEN":
            return f"{self.attr} BETWEEN {self.value!r} AND {self.value2!r}"
        return f"{self.attr} {self.op} {self.value!r}"


@dataclass
class Similar:
    kind: str          # "file" | "object" | "vector"
    value: Any
    granularity: str = "CLIP"   # CLIP | SEGMENT

    def __str__(self) -> str:
        v = f"[{len(self.value)}-d vector]" if self.kind == "vector" else repr(self.value)
        return f"SIMILAR TO {v}" + (" BY SEGMENT" if self.granularity == "SEGMENT" else "")


@dataclass
class FindQuery:
    media: str                                   # IMAGE | AUDIO | OBJECT
    where: list[Predicate] = field(default_factory=list)
    similar: Similar | None = None
    limit: int | None = None
    hints: set[str] = field(default_factory=set)
    explain: bool = False


@dataclass
class GetQuery:
    object_id: int
    explain: bool = False


# ------------------------------------------------------------------ parser
class Parser:
    def __init__(self, text: str):
        self.text = text
        self.toks = tokenize(text)
        self.i = 0

    # helpers
    @property
    def cur(self) -> Token:
        return self.toks[self.i]

    def error(self, msg: str, tok: Token | None = None):
        tok = tok or self.cur
        got = "end of query" if tok.kind == "EOF" else repr(tok.value)
        raise QuerySyntaxError(f"{msg}, got {got}", self.text, tok.pos)

    def accept_kw(self, *kws) -> str | None:
        if self.cur.kind == "KW" and self.cur.value in kws:
            v = self.cur.value
            self.i += 1
            return v
        return None

    def expect_kw(self, *kws) -> str:
        v = self.accept_kw(*kws)
        if v is None:
            self.error(f"expected {' or '.join(kws)}")
        return v

    def accept_punct(self, p) -> bool:
        if self.cur.kind == "PUNCT" and self.cur.value == p:
            self.i += 1
            return True
        return False

    # grammar
    def parse(self):
        explain = bool(self.accept_kw("EXPLAIN"))
        if self.accept_kw("GET"):
            tok = self.cur
            if tok.kind != "NUMBER" or not isinstance(tok.value, int):
                self.error("GET needs an integer object id")
            self.i += 1
            q = GetQuery(tok.value, explain)
        elif self.accept_kw("FIND"):
            q = self.find(explain)
        else:
            self.error("query must start with FIND, GET or EXPLAIN")
        self.accept_punct(";")
        if self.cur.kind != "EOF":
            self.error("unexpected text after end of query")
        return q

    def find(self, explain: bool) -> FindQuery:
        media = self.expect_kw("IMAGE", "AUDIO", "OBJECT")
        q = FindQuery(media, explain=explain)
        if self.accept_kw("WHERE"):
            q.where.append(self.predicate())
            while self.accept_kw("AND"):
                q.where.append(self.predicate())
        if self.accept_kw("SIMILAR"):
            self.expect_kw("TO")
            q.similar = self.target()
            if self.accept_kw("BY"):
                q.similar.granularity = self.expect_kw("SEGMENT", "CLIP")
        if self.accept_kw("USING"):
            q.hints.add(self.expect_kw(*sorted(HINTS)))
            while self.accept_punct(","):
                q.hints.add(self.expect_kw(*sorted(HINTS)))
        if self.accept_kw("LIMIT"):
            tok = self.cur
            if tok.kind != "NUMBER" or not isinstance(tok.value, int) or tok.value <= 0:
                self.error("LIMIT needs a positive integer")
            self.i += 1
            q.limit = tok.value
        self._validate(q)
        return q

    def predicate(self) -> Predicate:
        tok = self.cur
        if tok.kind not in ("IDENT", "KW") or tok.value in ("AND", "SIMILAR", "LIMIT", "USING"):
            self.error("expected an attribute name")
        attr = tok.value if tok.kind == "IDENT" else tok.value.lower()
        self.i += 1
        if self.accept_kw("CONTAINS"):
            return Predicate(attr, "CONTAINS", self.literal())
        if self.accept_kw("BETWEEN"):
            lo = self.literal()
            self.expect_kw("AND")
            return Predicate(attr, "BETWEEN", lo, self.literal())
        if self.cur.kind == "OP" and self.cur.value in CMP_OPS:
            op = self.cur.value
            self.i += 1
            return Predicate(attr, op, self.literal())
        self.error(f"expected a comparison operator, CONTAINS or BETWEEN after {attr!r}")

    def literal(self):
        tok = self.cur
        if tok.kind in ("STRING", "NUMBER"):
            self.i += 1
            return tok.value
        if self.accept_kw("TRUE"):
            return True
        if self.accept_kw("FALSE"):
            return False
        self.error("expected a value ('text', number, TRUE or FALSE)")

    def target(self) -> Similar:
        tok = self.cur
        if tok.kind == "STRING":
            self.i += 1
            return Similar("file", tok.value)
        if tok.kind == "NUMBER" and isinstance(tok.value, int):
            self.i += 1
            return Similar("object", tok.value)
        if self.accept_punct("["):
            vals = []
            while True:
                t = self.cur
                if t.kind != "NUMBER":
                    self.error("expected a number in the vector")
                vals.append(float(t.value))
                self.i += 1
                if self.accept_punct("]"):
                    break
                if not self.accept_punct(","):
                    self.error("expected ',' or ']' in the vector")
            return Similar("vector", vals)
        self.error("SIMILAR TO needs a 'file path', an object id, or a [vector]")

    def _validate(self, q: FindQuery) -> None:
        h = q.hints
        if {"FILTER_FIRST", "VECTOR_FIRST"} <= h:
            raise QuerySyntaxError("USING FILTER_FIRST and VECTOR_FIRST are mutually exclusive")
        if {"SCAN", "INDEX"} <= h:
            raise QuerySyntaxError("USING SCAN and INDEX are mutually exclusive")
        if len(h & {"EXACT", "HNSW", "IVF"}) > 1:
            raise QuerySyntaxError("choose only one of USING EXACT / HNSW / IVF")
        if (h & {"FILTER_FIRST", "VECTOR_FIRST", "EXACT", "HNSW", "IVF"}) and q.similar is None:
            raise QuerySyntaxError("vector hints need a SIMILAR TO clause")
        if (h & {"FILTER_FIRST", "VECTOR_FIRST"}) and not q.where:
            raise QuerySyntaxError("FILTER_FIRST / VECTOR_FIRST need a WHERE clause")
        if q.similar is not None and q.media == "OBJECT":
            raise QuerySyntaxError("SIMILAR TO needs FIND IMAGE or FIND AUDIO (embeddings differ by media type)")
        if q.similar is not None and q.similar.granularity == "SEGMENT" and q.media != "AUDIO":
            raise QuerySyntaxError("BY SEGMENT is only available for AUDIO")


def parse(text: str):
    return Parser(text).parse()
