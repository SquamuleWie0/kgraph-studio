"""Bounded document parsing for user-owned Web workspaces."""

from __future__ import annotations

import io
import ipaddress
import csv
import json
import socket
import urllib.parse
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import PurePosixPath
from xml.etree import ElementTree

MAX_FILE = 20 * 1024 * 1024
MAX_ARCHIVE = 100 * 1024 * 1024
MAX_ENTRIES = 500
ALLOWED = {".txt", ".md", ".json", ".jsonl", ".csv", ".pdf", ".docx", ".html", ".htm"}


class _TextHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.skip += 1
        if tag in {"p", "div", "h1", "h2", "h3", "li", "br"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def parse_document(name: str, data: bytes) -> str:
    if len(data) > MAX_FILE:
        raise ValueError(f"{name}: file exceeds 20 MiB")
    suffix = PurePosixPath(name).suffix.lower()
    if suffix not in ALLOWED:
        raise ValueError(f"{name}: unsupported file type")
    if suffix in {".txt", ".md"}:
        return data.decode("utf-8-sig", errors="replace").strip()
    if suffix in {".json", ".jsonl"}:
        try:
            text = data.decode("utf-8-sig", errors="replace")
            rows = ([json.loads(line) for line in text.splitlines() if line.strip()]
                    if suffix == ".jsonl" else json.loads(text))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{name}: invalid JSON") from exc
        return json.dumps(rows, ensure_ascii=False, indent=2)
    if suffix == ".csv":
        try:
            text = data.decode("utf-8-sig", errors="replace")
            return "\n".join(" | ".join(row) for row in csv.reader(io.StringIO(text)))
        except (UnicodeDecodeError, csv.Error) as exc:
            raise ValueError(f"{name}: invalid CSV") from exc
    if suffix in {".html", ".htm"}:
        parser = _TextHTML()
        parser.feed(data.decode("utf-8", errors="replace"))
        return "\n".join(line.strip() for line in "".join(parser.parts).splitlines() if line.strip())
    if suffix == ".docx":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml = archive.read("word/document.xml")
        root = ElementTree.fromstring(xml)
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        return "\n".join("".join(node.text or "" for node in paragraph.iter(ns + "t"))
                         for paragraph in root.iter(ns + "p")).strip()
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("PDF support requires pypdf") from exc
    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()


def parse_upload(name: str, data: bytes) -> list[dict[str, str]]:
    if PurePosixPath(name).suffix.lower() != ".zip":
        return [{"name": PurePosixPath(name).name, "text": parse_document(name, data)}]
    if len(data) > MAX_ARCHIVE:
        raise ValueError("ZIP exceeds 100 MiB compressed limit")
    output: list[dict[str, str]] = []
    total = 0
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        if len(infos) > MAX_ENTRIES:
            raise ValueError("ZIP contains too many entries")
        for info in infos:
            path = PurePosixPath(info.filename)
            if info.is_dir() or path.name.startswith("."):
                continue
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("ZIP path traversal rejected")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("ZIP symlinks are not allowed")
            if path.suffix.lower() == ".zip":
                raise ValueError("nested ZIP archives are not allowed")
            if path.suffix.lower() not in ALLOWED:
                continue
            total += info.file_size
            ratio = info.file_size / max(1, info.compress_size)
            if total > MAX_ARCHIVE or ratio > 100:
                raise ValueError("ZIP extraction limit exceeded")
            raw = archive.read(info)
            output.append({"name": str(path), "text": parse_document(str(path), raw)})
    if not output:
        raise ValueError("ZIP contains no supported documents")
    return output


def _public_host(host: str) -> None:
    for result in socket.getaddrinfo(host, None):
        address = ipaddress.ip_address(result[4][0])
        if not address.is_global:
            raise ValueError("private, local, or reserved web addresses are not allowed")


class _PublicRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlparse(newurl)
        if target.scheme not in {"http", "https"} or not target.hostname or target.username:
            raise ValueError("redirect target is not a public http/https URL")
        _public_host(target.hostname)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_webpage(url: str) -> dict[str, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
        raise ValueError("only public http/https URLs without credentials are allowed")
    _public_host(parsed.hostname)
    request = urllib.request.Request(url, headers={"User-Agent": "KGraph-Studio/0.2"})
    opener = urllib.request.build_opener(_PublicRedirect())
    with opener.open(request, timeout=20) as response:
        final = urllib.parse.urlparse(response.url)
        if not final.hostname:
            raise ValueError("invalid redirect target")
        _public_host(final.hostname)
        raw = response.read(MAX_FILE + 1)
        if len(raw) > MAX_FILE:
            raise ValueError("webpage exceeds 20 MiB")
    name = (PurePosixPath(final.path).name or final.hostname) + ".html"
    return {"name": name, "text": parse_document(name, raw)}
