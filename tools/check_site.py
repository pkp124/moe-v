#!/usr/bin/env python3
"""Checks the guide in site/ without the network.

Finds links to pages, anchors, files or documents of this repository that don't
exist, repeated ids, figures without code, and pages missing from the menu.
"""

import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
REPOSITORY = "https://github.com/pkp124/moe-v/blob/main/"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links, self.ids, self.figures = [], [], []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ("href", "src"):
                self.links.append(value)
            elif name == "id":
                self.ids.append(value)
            elif name == "data-fig":
                self.figures.append(value)


def main():
    pages = {path.name: Page(path) for path in sorted(SITE.glob("*.html"))}
    figures = (SITE / "assets/figures.js").read_text(encoding="utf-8")
    menu = re.findall(r'\["([\w-]+\.html)"', (SITE / "assets/site.js").read_text(encoding="utf-8"))
    problems = [f"{name}: not in the menu" for name in pages if name not in menu]
    problems += [f"menu: {name} doesn't exist" for name in menu if name not in pages]

    for name, page in pages.items():
        problems += [f"{name}: id {i} is used twice" for i in set(page.ids) if page.ids.count(i) > 1]
        for figure in page.figures:
            if not re.search(rf"^  {re.escape(figure)}\(figure\)", figures, re.M):
                problems.append(f"{name}: no code for figure {figure}")
        for link in page.links:
            file, _, anchor = link.partition("#")
            if link.startswith(REPOSITORY):
                if not (ROOT / file.removeprefix(REPOSITORY)).exists():
                    problems.append(f"{name}: {link} doesn't exist")
            elif re.match(r"\w+:", link):
                if not link.startswith("https:"):
                    problems.append(f"{name}: {link} is not https")
            elif file and not (SITE / file).exists():
                problems.append(f"{name}: {link} doesn't exist")
            elif anchor and (file or name) in pages and anchor not in pages[file or name].ids:
                problems.append(f"{name}: {link} has no such anchor")

    print("\n".join(problems) or f"{len(pages)} pages, no problems")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
