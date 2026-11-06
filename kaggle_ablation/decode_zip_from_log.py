"""Recover results.zip from a saved Kaggle notebook (.ipynb with outputs) or a text log.

The push-run notebook prints results.zip between RESULTS_ZIP_BASE64_BEGIN and RESULTS_ZIP_BASE64_END.
Usage: python -I decode_zip_from_log.py <notebook.ipynb | log.txt> <output.zip>
"""
import base64
import json
import sys
from pathlib import Path


def read_text(p: Path) -> str:
    if p.suffix == ".ipynb":
        nb = json.loads(p.read_text(encoding="utf8"))
        parts = []
        for c in nb.get("cells", []):
            for o in c.get("outputs", []):
                t = o.get("text")
                if t is not None:
                    parts.append("".join(t) if isinstance(t, list) else t)
        return "\n".join(parts)
    return p.read_text(encoding="utf8", errors="replace")


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    txt = read_text(src)
    a = txt.find("RESULTS_ZIP_BASE64_BEGIN")
    b = txt.find("==== RESULTS_ZIP_BASE64_END")
    if a < 0 or b < 0:
        sys.exit("markers not found: this notebook was run before the base64 print was added")
    body = txt[txt.index("\n", a) + 1:b]
    data = base64.b64decode("".join(body.split()))
    dst.write_bytes(data)
    print("wrote", dst, len(data), "bytes")


if __name__ == "__main__":
    main()
