"""Keep cluster secrets out of tool results.

Anything a tool returns ends up in a model's context, in transcripts and
possibly at a third party. Authentication keys and passwords have no business
there unless the operator opts in (--allow-secrets).

A secret is found in four ways, each for where the others are blind:

  by its shape   cephx keys, private keys, tokens (JWT), password hashes and
                 the login in an address (http://user:password@host)
  by its name    what is called password, token, secret_key, ...: a field and
                 all below it, the value of an option of that name wherever a
                 record puts it (value, new_value, previous_value, ...), and
                 the same in text, tables, YAML and command lines
  by its place   the specification of a service: whatever isn't known to be
                 harmless there is masked, as a container's environment or a
                 file's content may hold anything
  in disguise    JSON inside a string is read as the JSON it is

What is masked too much costs a look at the cluster; what is masked too little
can't be taken back. Names are no guarantee all the same: a password in an
option called `address` or in a pool's name is shown.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Sequence
from typing import Any

REDACTED = "<redacted>"

# --------------------------------------------------------------------- by shape

# cephx secrets are base64 of a small header plus key material and start with
# "AQ" (AES-128, 40 chars) or "Ag" (AES-256, 60 chars).
_CEPHX_KEY = re.compile(r"(?<![A-Za-z0-9+/])A[Qg][A-Za-z0-9+/]{30,70}={1,2}(?![A-Za-z0-9+/=])")
# One that is cut off is masked up to where the text ends.
_PEM_KEY = re.compile(
    r"-----BEGIN ([A-Z0-9 ]*)PRIVATE KEY-----.*?(?:-----END \1PRIVATE KEY-----|\Z)", re.DOTALL
)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{6,}(?:\.[A-Za-z0-9_-]*){0,2}")
_HASH = re.compile(r"\$(?:2[abxy]|5|6|y|argon2\w*)\$[./A-Za-z0-9$=,+-]{20,}")
_USERINFO = re.compile(r"(?P<user>[a-z][a-z0-9+.-]{1,20}://[^\s/:@\"'\\]*):[^\s/\"'\\]+@", re.I)
_AUTHORIZATION = re.compile(
    r"(?P<head>\bauthorization\b\W{1,6}(?:(?:basic|bearer|token)\s+)?)[^\s\"',;\\]+", re.I
)


def redact_keys(text: str) -> str:
    """Mask what is recognisable as a secret by its shape alone."""
    if "PRIVATE KEY" in text:
        text = _PEM_KEY.sub(REDACTED, text)
    if "A" in text:
        text = _CEPHX_KEY.sub(REDACTED, text)
    if "eyJ" in text:
        text = _JWT.sub(REDACTED, text)
    if "$" in text:
        text = _HASH.sub(REDACTED, text)
    if "://" in text:
        text = _USERINFO.sub(rf"\g<user>:{REDACTED}@", text)
    if "uthorization" in text or "UTHORIZATION" in text:
        text = _AUTHORIZATION.sub(rf"\g<head>{REDACTED}", text)
    return text


# ---------------------------------------------------------------------- by name

_SENSITIVE = (
    r"passw|passphrase|secret|token|credential|community|webhook|jwt"
    r"|private[_-]?key|api[_-]?key|encryption[_-]?keys?|[_-]key(?![A-Za-z0-9])|pwd(?![A-Za-z0-9_-])"
)
_SENSITIVE_NAME = re.compile(_SENSITIVE, re.I)
# Settings around secrets that hold none: how long a token lives, which file
# a password is in, how many keys fit a block.
_HARMLESS_NAME = re.compile(
    r"(?:[_-](?:ttl|size|enabled|engine|backend|roles|expiration|length|interval|timeout|count"
    r"|limit|file|path|dir|in_cleartext|introspection_url|insecure_key|policy_\w+)"
    r"|(?:tokens?|keys?)_per_\w+|_per_key|secret_name|server_tokens)$",
    re.I,
)
# Of a record that names an option (`name`), the fields that hold its value.
_VALUE_FIELD = re.compile(
    r"(?:^|_)val(?:ue)?s?(?:_|$)"
    r"|^(?:default|file|final|override|overrides|mon|env|cmdline|current|old|new|previous|from|to"
    r"|before|after|was|now|data|content)$",
    re.I,
)
_NAMING_FIELDS = ("name", "option", "key", "var", "setting", "parameter")
# What stands beside a value and tells of it, in the records of the config commands.
_ABOUT_VALUE = frozenset(
    """
    section level source mask who name option can_update_at_runtime
    type flags desc long_desc see_also tags min max enum_allowed
    """.split()  # noqa: SIM905
)
# A number may well be a password (`password: 12345`); of a "token" it is a count or a time.
_NUMBER_TOO = re.compile(
    r"passw|passphrase|pwd|community|secret$|(?:secret|access|private|api)[_-]?key$", re.I
)


@functools.lru_cache(maxsize=8192)
def is_sensitive_name(name: str) -> bool:
    return bool(_SENSITIVE_NAME.search(name)) and not _HARMLESS_NAME.search(name)


@functools.lru_cache(maxsize=1024)
def _holds_value(field: str) -> bool:
    return bool(_VALUE_FIELD.search(field))


# --------------------------------------------------------------------- by place

# A service specification (`ceph orch ls`): the fields that say where and how
# large, from Ceph's service_spec.py. Numbers and switches are shown under any
# name that isn't sensitive.
_SPEC_SHOWN = frozenset(
    """
    service_type service_id service_name service_status placement status events networks count
    unmanaged preview_only spec config
    ip_addrs monitoring_ip_addrs monitoring_networks virtual_ip virtual_ips_list
    virtual_interface_networks vrrp_interface_network backend_service only_bind_port_on_networks
    rgw_realm rgw_zonegroup rgw_zone rgw_frontend_type subcluster zonegroup_hostnames
    data_pool_attributes pool group name addr addr_map discovery_addr transports trusted_ip_list
    listener_network_masks image bind_mounts volume_mounts dirs privileged ports
    certificate_source custom_sans ssl_protocols ssl_ciphers tls_min_version tls_ciphers
    snmp_version snmp_destination auth_protocol privacy_protocol engine_id protocol
    retention_time retention_size crush_locations es_nodes sock_dir log_level haproxy_log_level
    data_devices db_devices wal_devices journal_devices block_db_size block_wal_size
    journal_size db_slots wal_slots data_directories osds_per_device data_allocate_fraction
    filter_logic objectstore method crush_device_class osd_id_claims encrypted tpm2
    profile_name settings
    """.split()  # noqa: SIM905
)


def _spec(record: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in record.items():
        if key == "spec" and isinstance(value, dict):
            out[key] = _spec(value)
        elif is_sensitive_name(str(key)):
            out[key] = _hide(value, str(key))
        elif key in _SPEC_SHOWN or isinstance(value, bool | int | float | None):
            out[key] = redact_obj(value)
        else:
            out[key] = _hide(value)
    return out


# ------------------------------------------------------------------ structures


def _hide(value: Any, name: str = "password") -> Any:
    """What stands where a secret does, with nothing left but its form."""
    if isinstance(value, dict):
        return {k: redact_obj(v) if k in _ABOUT_VALUE else _hide(v, name) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_hide(v, name) for v in value]
    if value is None or value == "" or isinstance(value, bool):
        return value
    if isinstance(value, int | float) and not _NUMBER_TOO.search(name):
        return value
    return REDACTED


def _record(obj: dict[Any, Any]) -> dict[Any, Any]:
    if isinstance(obj.get("service_type"), str):
        return _spec(obj)
    # {"name": "<option>", "value": ...}, as in `ceph config dump` and `config log`.
    named = next(
        (
            n
            for field in _NAMING_FIELDS
            if isinstance(n := obj.get(field), str) and is_sensitive_name(n)
        ),
        None,
    )
    whose = "entity" in obj or "caps" in obj
    out = {}
    for key, value in obj.items():
        name = str(key)
        if named is not None and name not in _NAMING_FIELDS and _holds_value(name):
            out[key] = _hide(value, named)
        elif is_sensitive_name(name):
            out[key] = _hide(value, name)
        elif whose and name in ("key", "pending_key"):
            out[key] = _hide(value)
        else:
            out[key] = redact_obj(value)
    return out


def _items(items: list[Any]) -> list[Any]:
    out: list[Any] = []
    for item in items:
        before = items[len(out) - 1] if out else None
        # ["--password", "hunter2"]
        option = isinstance(before, str) and before.startswith("-") and "=" not in before
        if option and isinstance(item, str) and is_sensitive_name(before.lstrip("-")):
            out.append(_hide(item))
        else:
            out.append(redact_obj(item))
    return out


def redact_obj(obj: Any) -> Any:
    """Mask secrets in decoded JSON."""
    if isinstance(obj, dict):
        columns, rows = obj.get("columns"), obj.get("rows")
        if (
            isinstance(columns, list)
            and isinstance(rows, list)
            and all(isinstance(column, str) for column in columns)
            and len(set(columns)) == len(columns)
        ):
            # A rendered table: judge each row as the record it stands for.
            masked = [
                list(_record(dict(zip(columns, row, strict=False))).values())
                if isinstance(row, list) and len(row) == len(columns)
                else redact_obj(row)
                for row in rows
            ]
            return {k: masked if k == "rows" else redact_obj(v) for k, v in obj.items()}
        return _record(obj)
    if isinstance(obj, list | tuple):
        return _items(list(obj))
    if isinstance(obj, str):
        return redact_text(obj)
    return obj


# ------------------------------------------------------------------------ text

_JSON_START = re.compile(r"[{\[](?=\s*[\"{\[])")
_DECODER = json.JSONDecoder()
# "name": "value" where the JSON around it is broken or cut, also inside another string.
_FIELD = re.compile(
    r"(?<!\\)(?P<q>\\*\")(?P<name>[\w./-]+)(?P=q)(?P<gap>\s*:\s*)"
    r"(?:(?P=q)(?P<text>(?:(?!(?P=q)).|(?<=\\)\")*)(?:(?P=q)|$)|(?P<bare>[^\s,}\]\"\\]+))",
    re.M,
)
# A line that is nothing but a setting (YAML, INI): all that follows is its value.
_SETTING = re.compile(
    r"^(?P<head>(?P<indent>[ \t]*)(?:- +)?(?:export +)?(?P<name>[\w./-]+)"
    r"[ \t]*(?:=|:(?=\s|$))[ \t]*)(?P<value>.*)$"
)
# In place of a value: that it follows below, indented ("|", ">-", "|2 # a comment").
_BLOCK = re.compile(r"(?:[|>][-+0-9]{0,2}\s*)?(?:#.*)?")
# A name and what separates it from its value, and then the value: looked at only where the name
# is sensitive, as a value may reach to the end of the text.
_QUOTED = r"\"(?:[^\"\\]|\\.)*\"?|'[^']*'?"
_NAMED = (
    # name=value: up to the next blank.
    (
        re.compile(r"(?<![\w./-])(?P<name>[\w./-]+)[\"']?\s*=[ \t]*"),
        re.compile(rf"{_QUOTED}|[^\s\"'&;,)}}\]`]+"),
    ),
    # name: value, within a line: up to the next comma or bracket.
    (
        re.compile(r"(?<![\w./-])(?P<name>[\w./-]+)[\"']?\s*:(?=[\s\"'])[ \t]*"),
        re.compile(rf"{_QUOTED}|[^\s\"',}}\]`][^,}}\]`\n]*"),
    ),
    # --name value
    (
        re.compile(r"(?<!\S)--?(?P<name>[A-Za-z][\w./-]*)[ \t]+"),
        re.compile(rf"{_QUOTED}|[^\s\"'`-][^\s`]*"),
    ),
    # A name and its value beside it, as in the `ceph config dump` table or a command line. Only
    # names with a '_' or '/' count, so that prose mentioning a password is left alone. The value
    # goes on up to a wider gap: it may have blanks in it.
    (
        re.compile(r"(?<![\w./:-])(?P<name>[A-Za-z0-9.:-]*[_/][A-Za-z0-9_/.:-]*)[ \t]+"),
        re.compile(r"[^\s`](?:[^`\s]|[ \t](?![ \t]))*"),
    ),
)
_ALREADY = re.compile(r"(?:\w+=)?" + REDACTED)


def _mask_named(text: str) -> str:
    """Mask the values of sensitive names, however the two are written."""
    for names, values in _NAMED:
        parts: list[str] = []
        done = at = 0
        while (name := names.search(text, at)) is not None:
            at = name.end("name")
            if not is_sensitive_name(name["name"].rstrip(":")):
                # What follows may be a name as well.
                continue
            value = values.match(text, name.end())
            if value is not None and not _ALREADY.match(value[0]):
                at = value.end()
                parts += [text[done : value.start()], REDACTED]
                done = at
        parts.append(text[done:])
        text = "".join(parts)
    return text


# "name", "value" in a list, and the beginning of what belongs to a name.
_NEXT = re.compile(
    r"(?P<head>\"-*(?P<name>[\w./-]+)\"\s*,\s*\")"
    r"(?:[^\"\\]|\\.)*(?=\"\s*[,\]]|$)"
)
_OPENED = re.compile(r"\"(?P<name>[\w./-]+)\"\s*:\s*(?=[{\[])")


def _mask_broken(text: str) -> str:
    """Mask secrets in JSON that is cut or invalid, where in doubt too much."""
    for opened in _OPENED.finditer(text):
        if is_sensitive_name(opened["name"]):
            # Where it ends can't be told.
            text = text[: opened.end()] + REDACTED
            break
    text = _NEXT.sub(lambda m: m["head"] + REDACTED if is_sensitive_name(m["name"]) else m[0], text)
    return _FIELD.sub(lambda match: _mask_field(match, True), text)


def _mask_field(match: re.Match[str], cut: bool) -> str:
    name, q = match["name"], match["q"]
    # Where the JSON is cut, the option that a value belongs to may be out of sight.
    if not is_sensitive_name(name) and not (cut and name != "name" and _holds_value(name)):
        return match[0]
    if match["bare"] is not None:
        keep = match["bare"] in ("null", "true", "false") or not is_sensitive_name(name)
        return match[0] if keep else f"{q}{name}{q}{match['gap']}{q}{REDACTED}{q}"
    return match[0] if not match["text"] else f"{q}{name}{q}{match['gap']}{q}{REDACTED}{q}"


def _json_within(text: str) -> tuple[str, bool]:
    """The text with the secrets of the JSON in it masked, and whether some of
    it looks like JSON and isn't, or is cut."""
    parts: list[str] = []
    done = at = 0
    broken = False
    # Every start may be tried up to the end, so only so many are.
    tries = 100
    while (start := _JSON_START.search(text, at)) is not None:
        try:
            found, end = _DECODER.raw_decode(text, start.start())
        except (ValueError, RecursionError):
            broken = True
            tries -= 1
            if tries == 0:
                break
            at = start.start() + 1
            continue
        masked = redact_obj(found)
        if masked != found:
            # As it was written, as far as that can be told.
            tight = '":"' in text[start.start() : end] or '":{' in text[start.start() : end]
            parts += [
                text[done : start.start()],
                json.dumps(
                    masked, ensure_ascii=False, separators=(",", ":") if tight else (", ", ": ")
                ),
            ]
            done = end
        at = end
    parts.append(text[done:])
    return "".join(parts), broken


def _settings(text: str) -> str:
    """Mask the values of lines that are settings, those over several lines too."""
    out: list[str] = []
    below: int | None = None
    """Lines indented deeper than this belong to a value that is masked."""
    for line in text.split("\n"):
        if below is not None:
            depth = len(line) - len(line.lstrip())
            if not line.strip() or depth > below or (depth == below and line.lstrip()[:2] == "- "):
                if line.strip() and not out[-1].endswith(REDACTED):
                    out[-1] += f" {REDACTED}"
                continue
            below = None
        match = _SETTING.match(line)
        if match is None or not is_sensitive_name(match["name"]):
            out.append(line)
            continue
        value = match["value"].strip()
        if _BLOCK.fullmatch(value):
            below = len(match["indent"])
            out.append(match["head"].rstrip())
        elif value in ("null", "~", "true", "false", "''", '""', REDACTED):
            out.append(line)
        else:
            out.append(match["head"] + REDACTED)
    return "\n".join(out)


def redact_text(text: str) -> str:
    """Mask secrets in free-form command output."""
    text = redact_keys(text)
    if not _SENSITIVE_NAME.search(text) and '"service_type"' not in text:
        return text
    text, broken = _json_within(text)
    if broken:
        text = _mask_broken(text)
    elif '\\"' in text:
        # Quotes of a string inside another one.
        text = _FIELD.sub(lambda match: _mask_field(match, False), text)
    text = _settings(text)
    return _mask_named(text)


# ------------------------------------------------------------------- command lines


def redact_words(words: list[str]) -> list[str]:
    """A command line with the values of what is named like a secret masked:
    what follows such a name, or a word like `set-password` or `registry-login`."""
    out: list[str] = []
    hidden = False
    for word in words:
        if hidden:
            out.append(REDACTED)
            continue
        name, has_value, _ = word.partition("=")
        plain = name.lstrip("-")
        sensitive = is_sensitive_name(plain)
        out.append(f"{name}={REDACTED}" if has_value and sensitive else redact_text(word))
        # The first is a command, `config-key` say.
        named = sensitive and len(out) > 1
        hidden = not has_value and (named or plain in _TAKES_SECRETS)
    return out


_TAKES_SECRETS = frozenset(["registry-login", "ac-user-create", "set-access"])


def command_line(step: Sequence[str], *, secrets: bool = False) -> str:
    """A command as it is shown and put on record. `step` begins with the tool:
    ['ceph', 'osd', 'unset', 'noout']."""
    tool, *words = step
    return " ".join([tool, *(words if secrets else redact_words(words))])
