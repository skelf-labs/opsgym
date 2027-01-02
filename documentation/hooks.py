"""MkDocs hook: serve the repository's own Markdown (README, docs/, CLAIMS, ...) as site pages.

The pages in PAGES are read straight from the repository, not copied into
documentation/docs/, so there is one source for each. Their relative links are written
for GitHub, so this hook rewrites each one against the file's real location: a link to
another file that is also a site page becomes a link to that page, and a link to
anything else (code, benchmark results, LICENSE) becomes an absolute GitHub link. It also
drops the README's centred <div> wrapper (Markdown inside raw HTML is not rendered) and
points "Edit this page" at the real file.
"""

from __future__ import annotations

import os
import posixpath
import re

from mkdocs.structure.files import File

REPO = "https://github.com/skelf-labs/opsgym"
ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))

# site page (inside docs_dir) -> repository file it is read from
PAGES = {
    "index.md": "README.md",
    "tasks.md": "docs/tasks.md",
    "adding-a-family.md": "docs/adding-a-family.md",
    "environment.md": "docs/environment.md",
    "baselines.md": "docs/baselines.md",
    "roles.md": "docs/roles.md",
    "streams.md": "docs/streams.md",
    "training.md": "docs/training.md",
    "claims.md": "CLAIMS.md",
    "changelog.md": "CHANGELOG.md",
    "contributing.md": "CONTRIBUTING.md",
}

# The target of a Markdown inline link or image, `](target)`, without spaces (this also
# catches the outer link of a badge, `[![alt](image)](target)`).
LINK = re.compile(r"(\]\()([^)\s]+)(\))")
IMAGE = re.compile(r"\.(png|jpe?g|gif|svg|webp)$", re.I)


def on_files(files, config):
    for src_uri, repo_path in PAGES.items():
        files.append(File.generated(config, src_uri, abs_src_path=os.path.join(ROOT, repo_path)))
    return files


def _repo_path(file) -> str:
    return os.path.relpath(os.path.realpath(file.abs_src_path), ROOT).replace(os.sep, "/")


def on_page_markdown(markdown, page, config, files):
    src = _repo_path(page.file)
    page.edit_url = f"{REPO}/edit/main/{src}"

    # repo path of every site page -> its path inside docs_dir
    site = {_repo_path(f): f.src_uri for f in files.documentation_pages()}
    here = page.file.src_uri

    def rewrite(m: re.Match) -> str:
        target = m.group(2)
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith(("#", "/")):
            return m.group(0)
        path, _, anchor = target.partition("#")
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(src), path)).rstrip("/")
        if resolved.startswith(".."):
            return m.group(0)
        frag = f"#{anchor}" if anchor else ""
        if resolved in site:
            rel = posixpath.relpath(site[resolved], posixpath.dirname(here) or ".")
            return f"{m.group(1)}{rel}{frag}{m.group(3)}"
        kind = "tree" if os.path.isdir(os.path.join(ROOT, resolved)) else "blob"
        if IMAGE.search(resolved):
            return f"{m.group(1)}{REPO}/raw/main/{resolved}{m.group(3)}"
        return f"{m.group(1)}{REPO}/{kind}/main/{resolved}{frag}{m.group(3)}"

    if src == "README.md":
        markdown = re.sub(r"^</?div[^>]*>\s*$", "", markdown, flags=re.M)

    # Leave fenced code blocks untouched.
    parts = re.split(r"(^```.*?^```[^\n]*$)", markdown, flags=re.M | re.S)
    return "".join(p if p.startswith("```") else LINK.sub(rewrite, p) for p in parts)
