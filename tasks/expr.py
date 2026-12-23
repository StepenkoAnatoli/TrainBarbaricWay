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
# Words of the output grammar and of the rule forms (spec 20.3). None of them
# may be used as a name anywhere.
RESERVED = {"if", "else", "out", "end", "run", "calc", "missing", "plan", "then", "work",
            "answer", "is", "ok", "wrong", "show",
            "plus", "minus", "times", "over", "open", "close", "below", "above", "equals",
            "sum", "difference", "product", "quotient", "of", "and", "otherwise", "negative"}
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


def _statements(tokens):
    """Split a program (everything after "run :") into statements, up to its single end."""
    tokens = list(tokens)
    if tokens.count("end") != 1 or tokens[-1] != "end":
        raise ExprError("a program finishes with a single end")
    statements, current = [], []
    for tok in tokens[:-1]:
        if tok == ";":
            statements.append(current)
            current = []
        else:
            current.append(tok)
    statements.append(current)
    if any(not stmt for stmt in statements):
        raise ExprError("empty statement")
    return statements


def _assign(statements, scope):
    """Run `name = expr` statements in order; returns [(name, value)] in assignment order."""
    made = []
    for stmt in statements:
        if len(stmt) < 3 or stmt[1] != "=":
            raise ExprError("expected name = expr")
        if not is_name(stmt[0]):
            raise ExprError(f"bad name {stmt[0]!r}")
        scope[stmt[0]] = evaluate(stmt[2:], scope)
        made.append((stmt[0], scope[stmt[0]]))
    return made


def run_program(tokens, env=None):
    """Run `name = expr ; ... ; out expr end` and return the out value.

    `tokens` is everything after "run :". Raises ExprError if the program is
    malformed or does not finish with `out EXPR end`.
    """
    statements = _statements(tokens)
    if statements[-1][0] != "out" or len(statements[-1]) < 2:
        raise ExprError("a solve program finishes with out EXPR end")
    scope = dict(env or {})
    _assign(statements[:-1], scope)
    return evaluate(statements[-1][1:], scope)


def show_program(tokens, env=None):
    """Run `name = expr ; ... ; show end` and return [(name, value)] for every step, in order.

    This is what the interpreter prints for a check item (spec 20.2). The model
    writes its verdict after seeing it. Raises ExprError if the program is
    malformed or does not finish with `show end`.
    """
    statements = _statements(tokens)
    if statements[-1] != ["show"]:
        raise ExprError("a check program finishes with show end")
    return _assign(statements[:-1], dict(env or {}))
