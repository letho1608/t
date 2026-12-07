# tools/tlint.t — Static Linter for the T Programming Language
# Usage: trun tools/tlint.t [--check] [--fix] [--json] <file1.t|dir> [...]
import os
import path
import json
import host

SOFT_BUILTINS = {
    "list": true, "sorted": true, "divmod": true, "pow": true,
    "hex": true, "bin": true, "oct": true, "format": true, "load": true
}

fn collect_files(targets):
    mut out = []
    for t in targets:
        if not os.exists(t):
            os.stderr_write("tlint: path not found: " + t + "\n")
            continue
        if os.isdir(t):
            entries = os.listdir(t)
            entries.sort()
            for e in entries:
                full = path.join(t, e)
                if os.isdir(full):
                    sub = collect_files([full])
                    for sf in sub:
                        out.append(sf)
                elif e.endswith(".t"):
                    out.append(full)
        else:
            out.append(t)
    return out

fn leading_spaces(line):
    mut n = 0
    while n < line.len and line[n] == " ":
        n = n + 1
    return n

fn strip_comment(line):
    mut in_q = ""
    mut i = 0
    while i < line.len:
        ch = line[i]
        if in_q != "":
            if ch == "\\":
                i = i + 2
                continue
            if ch == in_q:
                in_q = ""
        elif ch == "\"" or ch == "'":
            in_q = ch
        elif ch == "#":
            return line[0:i]
        i = i + 1
    return line

fn fix_source(src):
    lines = src.split("\n")
    mut out = []
    for raw in lines:
        mut s = raw
        if s.endswith("\r"):
            s = s[0:s.len - 1]
        # Replace leading tabs with 4 spaces
        mut prefix = ""
        mut idx = 0
        while idx < s.len and (s[idx] == "\t" or s[idx] == " "):
            if s[idx] == "\t":
                prefix = prefix + "    "
            else:
                prefix = prefix + " "
            idx = idx + 1
        body = s[idx:s.len].rstrip()
        out.append(prefix + body)
    return "\n".join(out)

fn lint_file(fpath, do_fix):
    mut src = os.read_file(fpath)
    if do_fix:
        fixed = fix_source(src)
        if fixed != src:
            os.write_file(fpath, fixed)
            src = fixed

    mut issues = []
    # 1. Syntax check via self-hosted parser
    try:
        toks = host.scan(src)
        host.parse_prog([toks, 0])
    except as e:
        issues.append({"file": fpath, "line": 1, "code": "E001", "msg": "syntax error: " + str(e)})
        return issues

    lines = src.split("\n")
    mut prev_term_indent = -1
    mut i = 0
    while i < lines.len:
        mut raw = lines[i]
        if raw.endswith("\r"):
            raw = raw[0:raw.len - 1]
        ln = i + 1

        # W001: Tab indentation
        if raw.startswith("\t") or ("\t" in raw[0:leading_spaces(raw) + 1] if leading_spaces(raw) < raw.len else false):
            issues.append({"file": fpath, "line": ln, "code": "W001", "msg": "tab indentation found; use 4 spaces"})

        # W002: Trailing whitespace
        if raw.len > 0 and (raw.endswith(" ") or raw.endswith("\t")):
            issues.append({"file": fpath, "line": ln, "code": "W002", "msg": "trailing whitespace"})

        code = strip_comment(raw)
        trimmed = code.strip()
        ind = leading_spaces(raw)

        if trimmed != "":
            # W003: Non-multiple-of-4 indentation
            if ind % 4 != 0:
                issues.append({"file": fpath, "line": ln, "code": "W003", "msg": "indentation is " + str(ind) + " spaces (expected multiple of 4)"})

            # W004: Unreachable code after return/break/continue at same indentation
            if prev_term_indent >= 0:
                if ind == prev_term_indent and not (trimmed.startswith("elif ") or trimmed.startswith("else:") or trimmed.startswith("except") or trimmed.startswith("finally:") or trimmed.startswith("case ") or trimmed.startswith("default:")):
                    issues.append({"file": fpath, "line": ln, "code": "W004", "msg": "unreachable code after control-flow transfer"})
                if ind <= prev_term_indent:
                    prev_term_indent = -1

            if trimmed == "return" or trimmed.startswith("return ") or trimmed == "break" or trimmed == "continue":
                prev_term_indent = ind

            # W005: Shadowing soft builtin on assignment
            mut lhs = ""
            if trimmed.startswith("let "):
                rest = trimmed[4:trimmed.len].strip()
                eq = rest.find("=")
                if eq > 0:
                    lhs = rest[0:eq].split(":")[0].strip()
            elif trimmed.startswith("mut "):
                rest = trimmed[4:trimmed.len].strip()
                eq = rest.find("=")
                if eq > 0:
                    lhs = rest[0:eq].split(":")[0].strip()
            if lhs != "" and SOFT_BUILTINS.has(lhs):
                issues.append({"file": fpath, "line": ln, "code": "W005", "msg": "variable '" + lhs + "' shadows soft builtin"})
        i = i + 1

    return issues

fn main():
    args = argv()
    if args.len == 0 or args[0] == "-h" or args[0] == "--help":
        print("Usage: trun tools/tlint.t [--check] [--fix] [--json] <file.t|dir> [...]")
        return nil

    mut do_check = false
    mut do_fix = false
    mut as_json = false
    mut targets = []
    for a in args:
        if a == "--check":
            do_check = true
        elif a == "--fix":
            do_fix = true
        elif a == "--json":
            as_json = true
        else:
            targets.append(a)

    files = collect_files(targets)
    mut all_issues = []
    for f in files:
        res = lint_file(f, do_fix)
        for item in res:
            all_issues.append(item)

    if as_json:
        print(json.dumps({"files": files.len, "warnings": all_issues.len, "issues": all_issues}, 2))
    else:
        for item in all_issues:
            print(item["file"] + ":" + str(item["line"]) + ": [" + item["code"] + "] " + item["msg"])
        print("tlint: checked " + str(files.len) + " file(s), " + str(all_issues.len) + " issue(s)")

    if do_check and all_issues.len > 0:
        os.exit(1)

main()
