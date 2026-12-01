"""把实验报告 Markdown 转成单文件 HTML（本地图片以 base64 内嵌，任何环境都能显示）。"""
import base64
import html
import mimetypes
import re
import sys
from pathlib import Path


def inline(text):
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    return text


def convert(md, base_dir=None):
    lines = md.splitlines()
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            i += 1
            code = []
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            out.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
            continue
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m:
            level = len(m.group(1))
            out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
            i += 1
            continue
        if line.strip() == "---":
            out.append("<hr>")
            i += 1
            continue
        m = re.match(r"^!\[([^]]*)\]\(([^)]+)\)$", line.strip())
        if m:
            alt, src = m.group(1), m.group(2)
            image_path = Path(src)
            if not image_path.is_absolute():
                image_path = (base_dir or Path.cwd()) / image_path
            if image_path.exists():
                mime = mimetypes.guess_type(image_path)[0] or "image/png"
                encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
                src = f"data:{mime};base64,{encoded}"
            out.append(f'<figure><img src="{src}" alt="{html.escape(alt)}">'
                       f"<figcaption>{inline(alt)}</figcaption></figure>")
            i += 1
            continue
        if line.lstrip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            cells = [[c.strip() for c in row.strip("|").split("|")] for row in block]
            if len(cells) > 1 and all(re.fullmatch(r":?-{2,}:?", c) for c in cells[1]):
                body = cells[2:]
                head = cells[0]
            else:
                body, head = cells, []
            table = "<table>"
            if head:
                table += "<thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead>"
            table += "<tbody>" + "".join(
                "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>" for row in body
            ) + "</tbody></table>"
            out.append(table)
            continue
        if re.match(r"^\s*[-*]\s+", line) or re.match(r"^\s*\d+\.\s+", line):
            ordered = bool(re.match(r"^\s*\d+\.\s+", line))
            items = []
            while i < len(lines) and (re.match(r"^\s*[-*]\s+", lines[i]) or re.match(r"^\s*\d+\.\s+", lines[i])):
                items.append(re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", lines[i]))
                i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(item)}</li>" for item in items) + f"</{tag}>")
            continue
        paragraph = [line.strip()]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "```", "|", "![")) \
                and not re.match(r"^\s*[-*]\s+", lines[i]) and not re.match(r"^\s*\d+\.\s+", lines[i]) \
                and lines[i].strip() != "---":
            paragraph.append(lines[i].strip())
            i += 1
        out.append("<p>" + "<br>".join(inline(p) for p in paragraph) + "</p>")
    return "\n".join(out)


CSS = """
:root{--ink:#18233d;--muted:#64748b;--line:#dfe5f0;--bg:#f5f7fb;--blue:#2f6fed}
*{box-sizing:border-box}
body{font:15px/1.75 system-ui,"Microsoft YaHei",sans-serif;color:var(--ink);background:var(--bg);margin:0;padding:28px 16px}
main{max-width:940px;margin:auto;background:#fff;border:1px solid var(--line);border-radius:16px;padding:34px 42px;box-shadow:0 2px 12px rgba(24,35,61,.05)}
h1{font-size:28px;margin-top:0}h2{font-size:20px;margin-top:32px;border-bottom:1px solid var(--line);padding-bottom:8px}
h3{font-size:16px;margin-top:24px}hr{border:0;border-top:1px solid var(--line);margin:28px 0}
code{background:#eef2f9;border-radius:4px;padding:1px 5px;font-size:13px}
pre{background:#0f172a;color:#e2e8f0;border-radius:10px;padding:16px;overflow:auto;font-size:12.5px}
pre code{background:none;padding:0;color:inherit}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:13.5px}
th,td{border:1px solid var(--line);padding:7px 10px;text-align:left}th{background:#eef2f9}
figure{margin:22px 0;text-align:center}figure img{max-width:100%;border:1px solid var(--line);border-radius:10px}
figcaption{font-size:12px;color:var(--muted);margin-top:6px}
a{color:var(--blue)}li{margin:4px 0}
"""


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".html")
    body = convert(src.read_text(encoding="utf-8"), base_dir=src.parent)
    dst.write_text(
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(src.stem)}</title><style>{CSS}</style></head>"
        f"<body><main>{body}</main></body></html>",
        encoding="utf-8",
    )
    print("已生成", dst)


if __name__ == "__main__":
    main()
