#!/usr/bin/env python3
"""Download/OCR a PDF and turn it into a clean glas-friendly .txt file.

Workflow:
  1. accept a local PDF or http(s) URL;
  2. detect whether the PDF has a usable text layer; if not, run OCRmyPDF;
  3. extract text in reading order (`auto`, `raw`, `columns`, `standard`);
  4. choose a title from --title, PDF metadata, or an interactive prompt;
  5. write `# Title` + author/year + body, ready for `glas ingest`.

External tools: pdftotext, pdfinfo (poppler), and optionally ocrmypdf.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


GENERIC_TITLES = {
    "",
    "untitled",
    "document",
    "pdf",
    "paper",
    "article",
    "title",
    "unknown",
    "main document",
}


def die(msg: str) -> "None":
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(1)


def run_capture(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def download_pdf(url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
        disposition = resp.headers.get("Content-Disposition", "")
    name = ""
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', disposition, re.I)
    if m:
        name = urllib.parse.unquote(m.group(1).strip())
    if not name:
        name = Path(urllib.parse.urlparse(url).path).name
    if not name:
        name = "download.pdf"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    name = re.sub(r"[^A-Za-z0-9._()\- ]+", "_", name).strip() or "download.pdf"
    path = out_dir / name
    path.write_bytes(data)
    print(f"downloaded {len(data)} bytes -> {path}")
    return path


def clean_title(raw: str) -> str:
    return " ".join(raw.replace("\x00", " ").split()).strip()


def meaningful_title(raw: str) -> bool:
    t = clean_title(raw)
    low = t.lower()
    if low in GENERIC_TITLES:
        return False
    if low.startswith("microsoft word -") or low.startswith("untitled document"):
        return False
    return bool(t)


def pdfinfo_title(pdf: Path) -> str:
    if not shutil.which("pdfinfo"):
        return ""
    res = run_capture(["pdfinfo", str(pdf)])
    if res.returncode != 0:
        return ""
    for line in res.stdout.splitlines():
        if line.startswith("Title:"):
            return clean_title(line[len("Title:"):])
    return ""


def pdf_page_count(pdf: Path) -> int:
    if not shutil.which("pdfinfo"):
        return 0
    res = run_capture(["pdfinfo", str(pdf)])
    for line in res.stdout.splitlines():
        if line.startswith("Pages:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return 0
    return 0


def choose_title(pdf: Path, explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    meta = pdfinfo_title(pdf)
    if meaningful_title(meta):
        print(f"title from PDF metadata: {meta}")
        return meta
    stem = pdf.stem
    if sys.stdin.isatty():
        try:
            answer = input(f"Title [{stem}]: ").strip()
        except EOFError:
            answer = ""
        if answer:
            return answer
    return stem


def quality(pdf: Path) -> tuple[int, float, str]:
    res = run_capture(["pdftotext", "-raw", str(pdf), "-"])
    if res.returncode != 0:
        return 0, 0.0, ""
    text = res.stdout
    words = len(text.split())
    alpha = sum(1 for c in text if c.isalpha())
    nonws = sum(1 for c in text if not c.isspace())
    return words, alpha / max(1, nonws), text


def should_ocr(pdf: Path, text_quality: tuple[int, float, str]) -> bool:
    words, ratio, _ = text_quality
    return words < 50 or ratio < 0.45


def run_ocr(pdf: Path, out_pdf: Path, args: argparse.Namespace) -> Path:
    if not shutil.which("ocrmypdf"):
        die("PDF looks scanned/unreadable and ocrmypdf is not installed")
    cmd = ["ocrmypdf", "-l", args.ocr_lang]
    if args.force_ocr:
        cmd.append("--force-ocr")
    elif args.redo_ocr:
        cmd.append("--redo-ocr")
    else:
        words, ratio, _ = quality(pdf)
        if words > 0 and ratio < 0.45:
            cmd.append("--redo-ocr")
        else:
            cmd.append("--skip-text")
    cmd.extend([str(pdf), str(out_pdf)])
    print("running:", " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        die(f"ocrmypdf failed (exit {res.returncode})")
    return out_pdf


def split_words_bbox(xml_text: str) -> list[tuple[str, float, list[dict]]]:
    """Parse pdftotext -bbox-layout into (page_text, page_width, words)."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        die(f"failed to parse pdftotext bbox XML: {e}")
    pages: list[tuple[str, float, list[dict]]] = []
    for page in root.iter():
        if page.tag.rsplit("}", 1)[-1] != "page":
            continue
        width = float(page.attrib.get("width", "612") or 612)
        words: list[dict] = []
        for el in page.iter():
            if el.tag.rsplit("}", 1)[-1] != "word":
                continue
            text = (el.text or "").strip()
            if not text:
                continue
            try:
                x0 = float(el.attrib.get("xMin", "0"))
                x1 = float(el.attrib.get("xMax", str(x0)))
                y0 = float(el.attrib.get("yMin", "0"))
                y1 = float(el.attrib.get("yMax", str(y0)))
            except ValueError:
                continue
            words.append({"text": text, "x0": x0, "x1": x1, "y0": y0, "y1": y1})
        pages.append(("", width, words))
    return pages


def words_to_lines(words: list[dict]) -> str:
    if not words:
        return ""
    heights = sorted(max(1.0, w["y1"] - w["y0"]) for w in words)
    med_h = heights[len(heights) // 2]
    line_tol = max(1.5, med_h * 0.45)
    words = sorted(words, key=lambda w: ((w["y0"] + w["y1"]) / 2.0, w["x0"]))
    lines: list[tuple[float, list[dict]]] = []
    for w in words:
        y = (w["y0"] + w["y1"]) / 2.0
        if lines and abs(y - lines[-1][0]) <= line_tol:
            lines[-1][1].append(w)
        else:
            lines.append((y, [w]))
    ys = [y for y, _ in lines]
    gaps = sorted(b - a for a, b in zip(ys, ys[1:]) if b > a)
    med_gap = gaps[len(gaps) // 2] if gaps else med_h
    para_gap = max(med_h * 1.8, med_gap * 1.65)
    out_lines: list[str] = []
    prev_y: float | None = None
    for y, ws in lines:
        ws.sort(key=lambda w: w["x0"])
        text = " ".join(w["text"] for w in ws)
        if prev_y is not None and (y - prev_y) > para_gap:
            out_lines.append("")
        out_lines.append(text)
        prev_y = y
    return "\n".join(out_lines)


def page_has_two_columns(words: list[dict], width: float) -> bool:
    if len(words) < 30:
        return False
    left = right = mid = 0
    for w in words:
        c = (w["x0"] + w["x1"]) / 2.0 / max(1.0, width)
        if c < 0.40:
            left += 1
        elif c > 0.60:
            right += 1
        else:
            mid += 1
    return left >= 15 and right >= 15 and mid <= 0.15 * (left + right)


def extract_auto(xml_text: str) -> str:
    pages = split_words_bbox(xml_text)
    chunks: list[str] = []
    for _, width, words in pages:
        if not words:
            continue
        if page_has_two_columns(words, width):
            mid = width / 2.0
            left = [w for w in words if (w["x0"] + w["x1"]) / 2.0 < mid]
            right = [w for w in words if (w["x0"] + w["x1"]) / 2.0 >= mid]
            text = words_to_lines(left) + "\n\n" + words_to_lines(right)
        else:
            text = words_to_lines(words)
        chunks.append(text.strip())
    return "\n\n".join(c for c in chunks if c.strip())


def extract_text(pdf: Path, args: argparse.Namespace, page_count: int) -> str:
    first = max(1, args.skip_first_pages + 1)
    last = args.last_page if args.last_page else page_count
    if page_count and first > page_count:
        die(f"--skip-first-pages {args.skip_first_pages} is beyond page count {page_count}")
    if last and first > last:
        die(f"empty page range {first}..{last}")
    range_args: list[str] = []
    if page_count:
        range_args += ["-f", str(first), "-l", str(last or page_count)]
    if args.layout in ("auto", "columns"):
        cmd = ["pdftotext", "-bbox-layout", *range_args, str(pdf), "-"]
        res = run_capture(cmd)
        if res.returncode != 0:
            die(f"pdftotext bbox failed: {res.stderr.strip()}")
        if args.layout == "auto":
            return extract_auto(res.stdout)
        # explicit columns: force a left/right split on every page
        pages = split_words_bbox(res.stdout)
        out: list[str] = []
        for _, width, words in pages:
            if not words:
                continue
            mid = width / 2.0
            left = [w for w in words if (w["x0"] + w["x1"]) / 2.0 < mid]
            right = [w for w in words if (w["x0"] + w["x1"]) / 2.0 >= mid]
            out.append((words_to_lines(left) + "\n\n" + words_to_lines(right)).strip())
        return "\n\n".join(x for x in out if x)
    flag = "-raw" if args.layout == "raw" else ""
    cmd = ["pdftotext"]
    if flag:
        cmd.append(flag)
    cmd += [*range_args, str(pdf), "-"]
    res = run_capture(cmd)
    if res.returncode != 0:
        die(f"pdftotext failed: {res.stderr.strip()}")
    return res.stdout.replace("\f", "\n\n")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download/OCR a PDF and produce a clean glas-ready .txt"
    )
    ap.add_argument("source", help="local PDF path or http(s) URL")
    ap.add_argument("--out", "-o", help="output .txt path (default: <pdf-stem>.txt)")
    ap.add_argument("--title", help="title to write as '# title' (skips prompt)")
    ap.add_argument("--author", help="optional author line under the title")
    ap.add_argument("--year", help="optional year under the title")
    ap.add_argument(
        "--layout",
        choices=["auto", "raw", "columns", "standard"],
        default="auto",
        help="reading order: auto detect two-column spreads, raw content order, force columns, or standard pdftotext",
    )
    ap.add_argument(
        "--skip-first-pages",
        type=int,
        default=0,
        help="drop the first N PDF pages from extracted text (OCR still runs on the whole PDF)",
    )
    ap.add_argument("--last-page", type=int, help="last PDF page to extract (1-based)")
    ap.add_argument("--ocr-lang", default="eng", help="OCR language passed to ocrmypdf -l (default: eng)")
    ap.add_argument("--force-ocr", action="store_true", help="force OCRmyPDF --force-ocr")
    ap.add_argument("--redo-ocr", action="store_true", help="force OCRmyPDF --redo-ocr")
    ap.add_argument("--no-ocr", action="store_true", help="never run OCR; fail if text is unreadable")
    ap.add_argument("--download-dir", default=".", help="directory for downloaded URLs (default: .)")
    args = ap.parse_args()

    if not shutil.which("pdftotext"):
        die("pdftotext is not installed (install poppler)")
    if args.skip_first_pages < 0:
        die("--skip-first-pages must be >= 0")

    src: Path
    if args.source.startswith(("http://", "https://")):
        try:
            src = download_pdf(args.source, Path(args.download_dir))
        except Exception as e:
            die(f"download failed: {e}")
    else:
        src = Path(args.source).expanduser()
        if not src.is_file():
            die(f"not a file: {src}")

    if not src.read_bytes()[:5] == b"%PDF-":
        die(f"not a PDF: {src}")

    title = choose_title(src, args.title)
    q = quality(src)
    print(f"text layer: {q[0]} word(s), alpha ratio {q[1]:.2f}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="glas-pdf2txt-"))
    final_pdf = src
    try:
        if should_ocr(src, q):
            if args.no_ocr:
                die(
                    f"PDF looks scanned/unreadable ({q[0]} words, alpha ratio {q[1]:.2f}); "
                    "re-run without --no-ocr or install ocrmypdf"
                )
            final_pdf = run_ocr(src, tmp_dir / "ocr.pdf", args)
            q = quality(final_pdf)
            print(f"after OCR: {q[0]} word(s), alpha ratio {q[1]:.2f}")
            if q[0] < 50:
                die("OCR produced too little text; refusing to write empty/garbage txt")
        page_count = pdf_page_count(final_pdf)
        text = extract_text(final_pdf, args, page_count)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if len(text.split()) < 50:
        die("extracted text has fewer than 50 words; refusing to write")

    header = [f"# {title}"]
    byline = [x for x in (args.author, args.year) if x]
    if byline:
        header.append(", ".join(byline))
    header.append("")
    out_path = Path(args.out) if args.out else src.with_suffix(".txt")
    out_path.write_text("\n".join(header) + "\n" + text.strip() + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(text.split())} words)")
    print(f"next: ./glas ingest '{out_path}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
