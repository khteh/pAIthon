"""Rewrite tensorflow.keras imports to standalone Keras 3.

Usage: python tools/keras3_codemod.py [--write] FILE...

Without --write it prints a unified diff. Under TensorFlow 2.16+ `tensorflow.keras` already
resolves to Keras 3, so on the TF backend these edits do not change behaviour.

Rules
- `from tensorflow.keras.X import ...` / `from tensorflow.keras import ...`  -> `from keras...`
- `tf.keras.` -> `keras.`, adding `import keras` if the file lacks it
- `import tensorflow as tf` is dropped when nothing else uses `tf.` (comments ignored)
- Left alone and reported: modules that only exist in TF's legacy Keras namespace
  (preprocessing.text, preprocessing.image), which need a real port.
"""
import re, sys, difflib, pathlib, io, tokenize

LEGACY_ONLY = ("tensorflow.keras.preprocessing.text", "tensorflow.keras.preprocessing.image")


def code_without_comments_and_strings(src: str) -> str:
    """Same text with comments and string literals blanked out, so `tf.x` stays contiguous."""
    lines = src.splitlines(keepends=True)
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(src).readline)
                if t.type in (tokenize.COMMENT, tokenize.STRING)]
    except (tokenize.TokenError, IndentationError):
        return src
    for t in reversed(toks):  # reversed: earlier columns stay valid
        (r1, c1), (r2, c2) = t.start, t.end
        for r in range(r1, r2 + 1):
            line = lines[r - 1]
            a = c1 if r == r1 else 0
            b = c2 if r == r2 else len(line.rstrip("\n"))
            lines[r - 1] = line[:a] + " " * (b - a) + line[b:]
    return "".join(lines)


def drop_tf_from_import(line: str) -> str | None:
    """`import numpy, tensorflow as tf, scipy` -> `import numpy, scipy`; None if nothing is left."""
    m = re.match(r"^(\s*)import\s+(.+?)(\s*#.*)?$", line)
    if not m:
        return line
    indent, names, comment = m.group(1), m.group(2), m.group(3) or ""
    kept = [n.strip() for n in names.split(",") if not re.fullmatch(r"tensorflow(\s+as\s+tf)?", n.strip())]
    return f"{indent}import {', '.join(kept)}{comment}" if kept else None


def transform(src: str) -> tuple[str, list[str]]:
    notes, lines = [], src.splitlines(keepends=True)
    out = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("from tensorflow.keras"):
            if any(stripped.startswith("from " + m) for m in LEGACY_ONLY):
                notes.append(f"left alone (legacy-only, needs a port): {stripped.strip()}")
                out.append(line)
                continue
            line = line.replace("from tensorflow.keras", "from keras", 1)
        out.append(line)
    src2 = "".join(out)
    src2 = re.sub(r"(?<![\w.])tf\.keras\.", "keras.", src2)

    has_keras_import = re.search(r"^\s*import\s+(.*,\s*)?keras(\s*,|\s*$|\s+as\b)", src2, re.M)
    code = code_without_comments_and_strings(src2)
    code_no_imports = "\n".join(l for l in code.splitlines() if not re.match(r"^\s*(from|import)\s", l))
    if re.search(r"(?<![\w.])keras\.", code_no_imports) and not has_keras_import:
        # put `import keras` after the first top-level import line
        ls = src2.splitlines(keepends=True)
        for i, l in enumerate(ls):
            if re.match(r"^(import|from)\s", l):
                ls.insert(i, "import keras\n")
                break
        src2 = "".join(ls)

    if not re.search(r"(?<![\w.])tf\.", code_without_comments_and_strings(src2)):
        ls = []
        for l in src2.splitlines(keepends=True):
            if re.match(r"^\s*import\s.*\btensorflow\b", l) and not l.lstrip().startswith("from"):
                new = drop_tf_from_import(l.rstrip("\n"))
                if new is None:
                    notes.append("dropped unused `import tensorflow`")
                    continue
                if new != l.rstrip("\n"):
                    notes.append("dropped unused tensorflow from import list")
                l = new + "\n"
            ls.append(l)
        src2 = "".join(ls)
    return src2, notes


def main(argv):
    write = "--write" in argv
    files = [a for a in argv if a != "--write"]
    for f in files:
        p = pathlib.Path(f)
        src = p.read_text()
        new, notes = transform(src)
        if new != src:
            if write:
                p.write_text(new)
            else:
                sys.stdout.writelines(difflib.unified_diff(src.splitlines(True), new.splitlines(True), f"a/{f}", f"b/{f}"))
        for n in notes:
            print(f"{f}: {n}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
