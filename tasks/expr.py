"""Expression evaluator shared by the calc tool and the program interpreter.

Both tools use this one evaluator, so neither can compute anything the other
cannot. Integers only. Tokens arrive already split on spaces, with numbers
written one digit per token ("4 0" is forty).

Grammar:
    cond := cmp [ "if" cmp "else" cond ]
    cmp  := sum [ ("<" | ">" | "==") sum ]
    sum  := term (("+" | "-") term)*
    term := atom (("*" | "/") atom)*        "/" is floor division
    atom := number | name | "(" cond ")" | "-" atom

Rules that are easy to get wrong, fixed here on purpose:
- Both branches of a conditional are evaluated, so an unknown name or a
  division by zero in the branch not taken is still an error.
- A number with a leading zero is an error.
- Every number, written or computed, must lie within plus or minus MAX_ABS.
  Anything outside is an error, wherever it appears.
"""

import re

MAX_ABS = 10**12
# Words of the output grammar. None of them may be used as a name anywhere.
# "same" is deliberately not reserved: it names the comparison step.
RESERVED = {"if", "else", "out", "end", "run", "calc", "missing", "plan", "then", "work",
            "answer", "is", "ok", "wrong"}
NAME = re.compile(r"[a-z]+")


def is_name(tok):
    """A name is lowercase letters only and not a word of the grammar."""
    return isinstance(tok, str) and NAME.fullmatch(tok) is not None and tok not in RESERVED


class ExprError(Exception):
    pass


def _bound(value):
    if abs(value) > MAX_ABS:
        raise ExprError("value out of range")
    return value


def _number(run):
    if len(run) > 1 and run[0] == "0":
        raise ExprError("number with a leading zero")
    return int("".join(run))


def merge_digits(tokens):
    """Join runs of single-digit tokens into integers. "0 6" is an error, not six."""
    out, run = [], []
    for tok in tokens:
        if len(tok) == 1 and tok.isdigit():
            run.append(tok)
            continue
        if run:
            out.append(_number(run))
            run = []
        out.append(tok)
    if run:
        out.append(_number(run))
    return out


def digits(value):
    """Write an integer one digit per token."""
    text = str(int(value))
    return (["-"] + list(text[1:])) if text.startswith("-") else list(text)


class _Parser:
    def __init__(self, tokens, env):
        self.toks = merge_digits(tokens)  # raises ExprError on a leading zero
        self.pos = 0
        self.env = env

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def take(self):
        tok = self.peek()
        if tok is None:
            raise ExprError("unexpected end")
        self.pos += 1
        return tok

    def cond(self):
        value = self.cmp()
        if self.peek() == "if":
            self.take()
            test = self.cmp()
            if self.take() != "else":
                raise ExprError("expected else")
            other = self.cond()
            return value if test else other
        return value

    def cmp(self):
        left = self.sum()
        op = self.peek()
        if op in ("<", ">", "=="):
            self.take()
            right = self.sum()
            if op == "<":
                return int(left < right)
            if op == ">":
                return int(left > right)
            return int(left == right)
        return left

    def sum(self):
        value = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            right = self.term()
            value = _bound(value + right if op == "+" else value - right)
        return value

    def term(self):
        value = self.atom()
        while self.peek() in ("*", "/"):
            op = self.take()
            right = self.atom()
            if op == "*":
                value = value * right
            else:
                if right == 0:
                    raise ExprError("division by zero")
                value = value // right
            _bound(value)
        return value

    def atom(self):
        tok = self.take()
        if isinstance(tok, int):
            return _bound(tok)
        if tok == "(":
            value = self.cond()
            if self.take() != ")":
                raise ExprError("expected )")
            return value
        if tok == "-":
            return _bound(-self.atom())
        if is_name(tok) and tok in self.env:
            return self.env[tok]
        raise ExprError(f"unknown name {tok!r}")


def evaluate(tokens, env=None):
    """Evaluate one expression. Raises ExprError on anything malformed."""
    parser = _Parser(list(tokens), env or {})
    value = parser.cond()
    if parser.pos != len(parser.toks):
        raise ExprError("trailing tokens")
    return value


def run_program(tokens, env=None):
    """Run `name = expr ; ... ; out expr end` and return the out value.

    For check items a program may instead end `out ok end`, returning "ok", or
    `out wrong NAME end`, returning ("wrong", NAME, the value NAME holds).

    `tokens` is everything after "run :". Raises ExprError if the program is
    malformed or never reaches a complete `out ... end`.
    """
    scope = dict(env or {})
    tokens = list(tokens)
    if "end" not in tokens:
        raise ExprError("no end")
    body = tokens[: tokens.index("end")]
    statements, current = [], []
    for tok in body:
        if tok == ";":
            statements.append(current)
            current = []
        else:
            current.append(tok)
    statements.append(current)
    for index, stmt in enumerate(statements):
        if not stmt:
            raise ExprError("empty statement")
        if stmt[0] == "out":
            if index != len(statements) - 1:
                raise ExprError("out must be last")
            if stmt[1:] == ["ok"]:
                return "ok"
            if stmt[1:2] == ["wrong"]:
                # A check verdict: the first wrong step, whose value the program computed.
                if len(stmt) != 3 or not is_name(stmt[2]) or stmt[2] not in scope:
                    raise ExprError("expected out wrong NAME with NAME computed")
                return ("wrong", stmt[2], scope[stmt[2]])
            return evaluate(stmt[1:], scope)
        if len(stmt) < 3 or stmt[1] != "=":
            raise ExprError("expected name = expr")
        name = stmt[0]
        if not is_name(name):
            raise ExprError(f"bad name {name!r}")
        scope[name] = evaluate(stmt[2:], scope)
    raise ExprError("no out statement")
