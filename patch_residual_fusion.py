
import ast
import re
from pathlib import Path


path = Path("isocline_infer/models/decoder.py")

source = path.read_text(encoding="utf-8")

import_line = (
    "from isocline_infer.models.residual_norm "
    "import residual_rmsnorm"
)

pattern = re.compile(
    r"^(?P<indent>[ \t]+)x = residual \+ x[ \t]*\n"
    r"(?:[ \t]*(?:#[^\n]*)?\n)*"
    r"(?P=indent)residual = x[ \t]*\n"
    r"(?:[ \t]*(?:#[^\n]*)?\n)*"
    r"(?P=indent)x = self\.post_attention_layernorm\(x\)",
    re.MULTILINE,
)


def replace(match):
    indent = match.group("indent")

    return (
        f"{indent}residual, x = residual_rmsnorm(\n"
        f"{indent}    x,\n"
        f"{indent}    residual,\n"
        f"{indent}    self.post_attention_layernorm,\n"
        f"{indent})"
    )


updated, count = pattern.subn(
    replace,
    source,
)

print(f"Matching residual blocks: {count}")

if count != 4:
    raise RuntimeError(
        f"Expected 4 matching blocks, found {count}. "
        "No source changes were made."
    )

if import_line not in updated:
    updated = import_line + "\n" + updated


def signatures(code):
    tree = ast.parse(code)

    return [
        (
            node.name,
            ast.dump(node.args),
        )
        for node in ast.walk(tree)
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        )
    ]


assert signatures(source) == signatures(updated), (
    "Function signatures changed!"
)

compile(updated, str(path), "exec")

path.write_text(
    updated,
    encoding="utf-8",
)

print("Successfully patched 4 residual blocks.")
print("All original function signatures preserved.")
