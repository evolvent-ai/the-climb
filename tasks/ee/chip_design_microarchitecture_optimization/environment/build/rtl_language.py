"""Restrict submitted source to the router's hardware implementation surface.

This lexical guard complements compilation and the fixed source context. It
does not prove synthesis/simulation equivalence or protocol correctness.
Trusted include files retain their original assertions and macro definitions.
"""

from __future__ import annotations

from pathlib import PurePosixPath
import re


SYSTEM_FUNCTIONS = {
    '$bits', '$clog2', '$countbits', '$countones', '$dimensions', '$unpacked_dimensions',
    '$high', '$low', '$left', '$right', '$increment', '$size', '$signed', '$unsigned',
    '$isunknown', '$onehot', '$onehot0', '$past', '$stable', '$rose', '$fell',
    '$fatal', '$error', '$warning',
}
FORBIDDEN_KEYWORDS = {'bind', 'force', 'release', 'program', 'export', 'defparam'}
DESIGN_UNITS = {'module', 'interface', 'package', 'primitive', 'class'}
# The pinned sv-elab frontend forwards attributes to RTLIL and treats blackbox
# specially (3dddccd478618d68f8a5e160fb4b5783c4da35d4, slang_frontend.cc).
# Permit preservation/hierarchy hints, including the author's ungroup hint;
# other attribute semantics need review before entering the submission surface.
HARDWARE_ATTRIBUTES = {'keep', 'keep_hierarchy', 'dont_touch', 'ungroup'}
ATTRIBUTE_VALUE = re.compile(r'''(?:[01]|1'[bB][01]|'[01]|"(?:[^"\\]|\\.)*")''')
TOKEN = re.compile(
    r'(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)'
    r'|(?P<string>"(?:\\.|[^"\\])*")'
    r'|(?P<escaped>\\[^\s]+)'
    r'|(?P<macro>`[A-Za-z_][A-Za-z0-9_$]*)'
    r'|(?P<identifier>[A-Za-z_$][A-Za-z0-9_$]*)'
    r'|(?P<space>\s+)'
    r'|(?P<punctuation>.)', re.S,
)


POSITION_MACROS = {'__FILE__', '__LINE__'}
DIAGNOSTICS = {'$fatal', '$error', '$warning'}
PURE_FUNCTIONS = SYSTEM_FUNCTIONS - DIAGNOSTICS
OBSERVATION_MACROS = {
    'ASSERT', 'ASSERT_I', 'ASSERT_INIT', 'ASSERT_FINAL', 'ASSERT_NEVER',
    'ASSERT_KNOWN', 'ASSERT_PULSE', 'ASSERT_IF', 'ASSERT_KNOWN_IF', 'ASSERT_STABLE',
    'ASSUME', 'ASSUME_I', 'ASSUME_FPV', 'ASSUME_I_FPV', 'COVER', 'COVER_FPV',
}
OBSERVATION_DEFAULTS = {'ASSERT_DEFAULT_CLK', 'ASSERT_DEFAULT_RST'}
OBSERVATION_HELPERS = {'ASSERT_STRINGIFY', 'ASSERT_RPT'}
OBSERVATION_WORDS = {
    'iff', 'disable', 'not', 'and', 'or', 'if', 'case', 'first_match', 'strong', 'weak',
    'accept_on', 'reject_on', 'sync_accept_on', 'sync_reject_on',
}
ASSERTIONS = {'assert', 'assume', 'cover', 'expect'}


def macro_context(text: str, tokens: list[re.Match]) -> tuple[set[int], dict]:
    """Track formal uses and bodies; each file keeps its own lexical boundary."""
    uses, bodies = set(), {}
    for index, token in enumerate(tokens):
        if token.group() != '`define' or index + 1 >= len(tokens):
            continue
        name = tokens[index + 1]
        end = text.find('\n', name.end())
        while end >= 0 and (text[end - 1:end] == '\\' or text[end - 2:end] == '\\\r'):
            end = text.find('\n', end + 1)
        end = len(text) if end < 0 else end
        # Continued comments have tool-dependent directive boundaries. Require
        # ordinary comments and explicit clean backslash continuations instead.
        for trivia in TOKEN.finditer(text, name.end()):
            if trivia.start() >= end:
                break
            if trivia.lastgroup == 'comment' and (
                    '\n' in trivia.group() or trivia.group().endswith('\\')):
                raise ValueError('Candidate macro comments cannot continue across physical lines')
        cursor = index + 2
        parameters = set()
        if (cursor < len(tokens) and tokens[cursor].group() == '('
                and name.end() == tokens[cursor].start()):
            depth, expect_name = 1, True
            cursor += 1
            while cursor < len(tokens) and tokens[cursor].start() < end:
                current = tokens[cursor]
                value = current.group()
                if value == '\\' and text[current.end():].startswith(('\n', '\r\n')):
                    cursor += 1
                    continue
                if value in {'(', '[', '{'}:
                    depth += 1
                elif value in {')', ']', '}'}:
                    depth -= 1
                    if depth == 0:
                        break
                elif depth == 1:
                    if expect_name:
                        if current.lastgroup != 'identifier':
                            raise ValueError('Malformed candidate macro formal parameter')
                        parameters.add(value)
                        expect_name = False
                    elif value == ',':
                        expect_name = True
                cursor += 1
            if depth != 0:
                raise ValueError('Unclosed candidate macro formal parameter list')
            cursor += 1
        body = []
        while cursor < len(tokens) and tokens[cursor].start() < end:
            current = tokens[cursor]
            body.append(current)
            value = current.group().removeprefix('`')
            if current.lastgroup in {'identifier', 'macro'} and value in parameters:
                uses.add(current.start())
            cursor += 1
        bodies.setdefault(name.group(), []).append(body)
    return uses, bodies


def closing(tokens: list[re.Match], opening: int) -> int:
    depth = 0
    for index in range(opening, len(tokens)):
        value = tokens[index].group()
        if value == '(':
            depth += 1
        elif value == ')':
            depth -= 1
            if depth == 0:
                return index
    raise ValueError('Unclosed observation expression')


def candidate_function_names(contexts) -> set[str]:
    names = set()
    for _, tokens, parameter_uses, bodies in contexts:
        for index, token in enumerate(tokens):
            if token.group() != 'function':
                continue
            limits = [body[-1].end() for alternatives in bodies.values() for body in alternatives
                      if body and body[0].start() <= token.start() <= body[-1].start()]
            limit = min(limits, default=float('inf'))
            cursor, brackets, name = index + 1, 0, None
            while cursor < len(tokens) and tokens[cursor].start() < limit:
                value = tokens[cursor].group()
                if value == '[':
                    brackets += 1
                elif value == ']':
                    brackets -= 1
                elif not brackets and value == '(':
                    if tokens[cursor - 1].group() in {'type', '#'}:
                        cursor = closing(tokens, cursor) + 1
                        continue
                    name = tokens[cursor - 1]
                    break
                elif not brackets and value == ';':
                    name = tokens[cursor - 1]
                    break
                cursor += 1
            if name is None or name.lastgroup != 'identifier' or name.start() in parameter_uses:
                raise ValueError('Candidate function declarations use literal function names')
            names.add(name.group())
    return names


def validate_observations(text: str, tokens: list[re.Match], parameter_uses: set[int],
                          definitions: dict, observation_macros: set[str], function_names: set[str],
                          body_positions: set[int]) -> None:
    """Assertions and diagnostics read hardware; they do not update it.

    Supported actions are empty statements, diagnostics, and begin/end groups of
    those actions. Ordinary function calls and assignments outside observations
    are still checked by the original hardware-language surface.
    """
    def readonly(source, expression, uses, seen=frozenset()):
        for index, token in enumerate(expression):
            value = token.group()
            following = expression[index + 1].group() if index + 1 < len(expression) else None
            if token.start() in uses:
                raise ValueError('Observation arguments cannot depend on candidate macro formals')
            if value in {'+', '-'} and following == value and token.end() == expression[index + 1].start():
                raise ValueError('Observations cannot increment or decrement state')
            if value == '=':
                before, after = source[token.start() - 1:token.start()], source[token.end():token.end() + 1]
                shifted = source[token.start() - 2:token.start()] in {'<<', '>>'}
                if shifted or not (before in {'=', '!', '<', '>'} or after in {'=', '>'}):
                    raise ValueError('Observations cannot assign state')
            if token.lastgroup == 'macro':
                name = value[1:]
                if following == '(':
                    raise ValueError('Observation expressions cannot dispatch calls through candidate macros')
                if name in OBSERVATION_DEFAULTS:
                    continue
                if name not in definitions or name in seen:
                    raise ValueError('Observation expressions use fixed or inspectable read-only macros')
                for body_source, body, body_uses in definitions[name]:
                    readonly(body_source, body, body_uses, seen | {name})
            elif token.lastgroup == 'identifier':
                if value in function_names:
                    raise ValueError('Observations cannot evaluate candidate functions, including bare references')
                if value.startswith('$') and value not in PURE_FUNCTIONS:
                    raise ValueError('Observations require pure system functions')
                if following == '(' and value not in PURE_FUNCTIONS | OBSERVATION_WORDS:
                    raise ValueError('Observations read signals; compute user functions in ordinary RTL first')

    def diagnostic(index):
        if tokens[index].start() in parameter_uses:
            raise ValueError('Diagnostic task names must be literal')
        after = index + 1
        if after < len(tokens) and tokens[after].group() == '(':
            end = closing(tokens, after)
            readonly(text, tokens[after + 1:end], parameter_uses)
            after = end + 1
        if after >= len(tokens) or tokens[after].group() != ';':
            raise ValueError('Diagnostic tasks use explicit read-only arguments and a semicolon')
        return after + 1

    def action(index):
        if index >= len(tokens):
            raise ValueError('Missing assertion action')
        value = tokens[index].group()
        if value == ';':
            return index + 1
        if value in DIAGNOSTICS:
            return diagnostic(index)
        if value != 'begin':
            raise ValueError('Assertion actions contain only empty statements or diagnostics')
        index += 1
        if index < len(tokens) and tokens[index].group() == ':':
            index += 2
        while index < len(tokens) and tokens[index].group() != 'end':
            index = action(index)
        if index >= len(tokens):
            raise ValueError('Unclosed assertion diagnostic action')
        index += 1
        if index < len(tokens) and tokens[index].group() == ':':
            index += 2
        return index

    for index, token in enumerate(tokens):
        value = token.group()
        if value in DIAGNOSTICS:
            diagnostic(index)
        if token.lastgroup == 'macro' and value[1:] in observation_macros:
            opening = index + 1
            if opening >= len(tokens) or tokens[opening].group() != '(':
                if token.start() not in body_positions:
                    raise ValueError('Assertion macros require explicit read-only arguments')
                continue  # A candidate object-like alias is checked at its call.
            end = closing(tokens, opening)
            readonly(text, tokens[opening + 1:end], parameter_uses)
        if token.lastgroup != 'identifier' or value not in ASSERTIONS:
            continue
        if token.start() in parameter_uses:
            raise ValueError('Assertion statement keywords must be literal')
        opening = index + 1
        if opening < len(tokens) and tokens[opening].group() in {'property', 'sequence', 'final'}:
            opening += 1
        elif (opening + 1 < len(tokens)
              and [tokens[opening].group(), tokens[opening + 1].group()] == ['#', '0']):
            opening += 2
        if opening >= len(tokens) or tokens[opening].group() != '(':
            raise ValueError('Assertions use explicit inline read-only expressions')
        end = closing(tokens, opening)
        readonly(text, tokens[opening + 1:end], parameter_uses)
        after = end + 1
        if after < len(tokens) and tokens[after].group() != 'else':
            after = action(after)
        if after < len(tokens) and tokens[after].group() == 'else':
            action(after + 1)


def validate_attributes(tokens: list[re.Match], parameter_uses: set[int]) -> None:
    """Check explicit attribute blocks; this is not macro preprocessing.

    Macros can assemble delimiters absent from these raw tokens. A trusted
    frontend check of expanded attributes is still needed to close that gap.
    """
    index = 0
    while index + 1 < len(tokens):
        if ([tokens[index].group(), tokens[index + 1].group()] != ['(', '*']
                or (index and tokens[index - 1].group() == '@')):
            index += 1
            continue
        index += 2
        while True:
            if (index >= len(tokens) or tokens[index].lastgroup != 'identifier'
                    or tokens[index].group() not in HARDWARE_ATTRIBUTES
                    or tokens[index].start() in parameter_uses):
                raise ValueError('Submitted attributes use literal reviewed hardware hint names')
            index += 1
            if index < len(tokens) and tokens[index].group() == '=':
                index += 1
                start = index
                while index < len(tokens) and tokens[index].group() not in {',', '*'}:
                    index += 1
                value = ''.join(token.group() for token in tokens[start:index])
                if ATTRIBUTE_VALUE.fullmatch(value) is None:
                    raise ValueError('Hardware hint values must be literal booleans or strings')
            if index < len(tokens) and tokens[index].group() == ',':
                index += 1
                continue
            if (index + 1 < len(tokens)
                    and [tokens[index].group(), tokens[index + 1].group()] == ['*', ')']):
                index += 2
                break
            raise ValueError('Malformed submitted hardware attribute')


def validate_hardware_source(text: str, *, helper_paths: set[str],
                             trusted_includes: set[str],
                             editable_modules: set[str] = frozenset()) -> None:
    validate_hardware_sources([text], helper_paths=helper_paths,
                              trusted_includes=trusted_includes,
                              editable_modules=editable_modules)


def validate_hardware_sources(texts: list[str], *, helper_paths: set[str],
                             trusted_includes: set[str],
                             editable_modules: set[str] = frozenset()) -> None:
    contexts = []
    definitions = {}
    for text in texts:
        tokens = [match for match in TOKEN.finditer(text)
                  if match.lastgroup not in {'comment', 'space'}]
        parameter_uses, bodies = macro_context(text, tokens)
        contexts.append((text, tokens, parameter_uses, bodies))
        for name, alternatives in bodies.items():
            definitions.setdefault(name, []).extend(
                (text, body, parameter_uses) for body in alternatives)
    observation_macros = set(OBSERVATION_MACROS)
    while True:
        aliases = {name for name, alternatives in definitions.items()
                   if any(token.lastgroup == 'macro' and token.group()[1:] in observation_macros
                          for _, body, _ in alternatives for token in body)}
        if aliases <= observation_macros:
            break
        observation_macros.update(aliases)
    function_names = candidate_function_names(contexts)
    for text, tokens, parameter_uses, bodies in contexts:
        validate_attributes(tokens, parameter_uses)
        body_positions = {token.start() for alternatives in bodies.values()
                          for body in alternatives for token in body}
        validate_observations(text, tokens, parameter_uses, definitions,
                              observation_macros, function_names, body_positions)
        for index, token in enumerate(tokens):
            value = token.group()
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            if token.lastgroup == 'escaped':
                raise ValueError('Submitted RTL uses ordinary identifiers, not escaped identifiers')
            if token.lastgroup == 'identifier':
                if value in POSITION_MACROS:
                    raise ValueError('Source-position macros cannot select submitted hardware')
                if value == 'let' or (value in {'property', 'sequence'}
                        and (index == 0 or tokens[index - 1].group() not in ASSERTIONS)):
                    raise ValueError('Use inline read-only properties; named property/sequence/let declarations are unsupported')
                if value in DESIGN_UNITS:
                    name_index = index + 1
                    if name_index < len(tokens) and tokens[name_index].group() in {'static', 'automatic'}:
                        name_index += 1
                    name = tokens[name_index] if name_index < len(tokens) else None
                    if (name is None or name.lastgroup != 'identifier'
                            or name.start() in parameter_uses
                            or not (name.group().startswith('floo_user_')
                                    or (value == 'module' and name.group() in editable_modules))):
                        raise ValueError('New design-unit declarations use literal floo_user_ names; '
                                         'only the declared router modules may replace fixed names')
                if value.startswith('$') and value not in SYSTEM_FUNCTIONS:
                    raise ValueError(f'System task/function outside the hardware contract: {value}')
                if value in FORBIDDEN_KEYWORDS:
                    raise ValueError(f'Construct outside the router implementation contract: {value}')
                if value == 'import' and following is not None and following.lastgroup == 'string':
                    raise ValueError('Submitted RTL cannot import DPI code')
            if value == '`':
                raise ValueError('Submitted macros cannot concatenate or stringify tokens')
            if token.lastgroup != 'macro':
                continue
            name = value[1:]
            if token.start() in parameter_uses:
                raise ValueError('Candidate macro invocation names must be literal')
            if name in OBSERVATION_HELPERS:
                raise ValueError('Assertion reporting and stringification helpers are trusted internals')
            if name in ('define', 'undef', 'ifdef', 'ifndef', 'elsif'):
                if (following is None or following.lastgroup != 'identifier'
                        or following.start() in parameter_uses
                        or not following.group().startswith('FLOO_USER_')):
                    raise ValueError('Candidate macro definitions and conditions use FLOO_USER_ names')
            elif name == 'include':
                if following is None or following.lastgroup != 'string':
                    raise ValueError('Include paths must be literal strings')
                path = following.group()[1:-1]
                pure = PurePosixPath(path)
                if (pure.is_absolute() or '..' in pure.parts or '\\' in path
                        or path not in trusted_includes | helper_paths):
                    raise ValueError(f'Include outside the fixed context or submitted helpers: {path}')
            elif name in ('line', 'resetall', 'timescale', 'begin_keywords', 'end_keywords',
                          'celldefine', 'endcelldefine', 'pragma', 'undefineall', '__FILE__', '__LINE__'):
                raise ValueError(f'Compiler directive outside the hardware contract: {value}')
            # Other macro invocations are resolved by the fixed include context or
            # candidate FLOO_USER_ definitions; unknown invocations fail compilation.
        # Synthesis exclusion pragmas live in comments and would otherwise evade
        # the token checks. They may occur inside trusted assertion headers only.
        for token in TOKEN.finditer(text):
            if token.lastgroup == 'comment' and re.search(
                    r'\b(?:translate_off|translate_on|synthesis\s+off|synthesis\s+on)\b',
                    token.group(), re.I):
                raise ValueError('Submitted RTL cannot exclude behavior from synthesis')
