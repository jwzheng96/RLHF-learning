#!/usr/bin/env python3
"""Build HTML pages from Markdown chapters under docs/.

Output mirrors the source tree: docs/NN-topic/MM-section.md → docs/NN-topic/MM-section.html.
A single shared sidebar (organised by part) is injected into every chapter.
Style mirrors /Users/zjw/Documents/LLM/training-framework-learning (book/editorial layout).

Usage:
    python3 scripts/build_html.py
"""
from __future__ import annotations
import os
import re
import html
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


# ---------------------------------------------------------------------------
# Chapter / part structure (single source of truth; mirrors README + index.html)
# ---------------------------------------------------------------------------

PARTS = [
    ("PART A", "引言与基础", [
        ("01-introduction", "第 1 章 引言", [
            ("01-what-is-rlhf",   "1.1 RLHF 是什么、不是什么"),
            ("02-history",        "1.2 简史：从 InstructGPT 到 GRPO"),
            ("03-prerequisites",  "1.3 环境与软件版本说明"),
        ]),
        ("02-foundations", "第 2 章 基础回顾", [
            ("01-llm-basics",          "2.1 LLM 训练范式速通"),
            ("02-rl-basics",           "2.2 强化学习关键概念"),
            ("03-pytorch-distributed", "2.3 分布式训练与显存模型"),
        ]),
    ]),
    ("PART B", "三阶段范式", [
        ("03-sft", "第 3 章 SFT", [
            ("01-sft-theory",            "3.1 SFT 的目标与损失"),
            ("02-data-prep",             "3.2 指令数据的构造与清洗"),
            ("03-trl-sft-walkthrough",   "3.3 代码剖析：TRL SFTTrainer"),
        ]),
        ("04-reward-modeling", "第 4 章 Reward Modeling", [
            ("01-rm-theory",            "4.1 偏好数据与 Bradley-Terry"),
            ("02-preference-data",      "4.2 偏好数据的采集与质量控制"),
            ("03-trl-rm-walkthrough",   "4.3 代码剖析：TRL RewardTrainer"),
        ]),
        ("05-ppo", "第 5 章 PPO", [
            ("01-ppo-theory",                 "5.1 从 Policy Gradient 到 PPO"),
            ("02-ppo-in-rlhf",                "5.2 RLHF 中的 PPO：四模型与 KL 约束"),
            ("03-trl-ppo-walkthrough",        "5.3 代码剖析：TRL PPOTrainer"),
            ("04-openrlhf-ppo-walkthrough",   "5.4 代码剖析：OpenRLHF Ray + vLLM 版 PPO"),
        ]),
    ]),
    ("PART C", "现代偏好优化", [
        ("06-dpo", "第 6 章 DPO 系列", [
            ("01-dpo-derivation",        "6.1 DPO 推导"),
            ("02-trl-dpo-walkthrough",   "6.2 代码剖析：TRL DPOTrainer"),
        ]),
        ("07-advanced-methods", "第 7 章 进阶方法", [
            ("01-grpo",            "7.1 GRPO（DeepSeek 系列在用）"),
            ("02-kto",             "7.2 KTO：只要单边反馈"),
            ("03-simpo-orpo-ipo",  "7.3 SimPO / ORPO / IPO"),
            ("04-rlaif-cai",       "7.4 RLAIF 与 Constitutional AI"),
        ]),
    ]),
    ("PART D", "框架与工程", [
        ("08-frameworks", "第 8 章 框架横评", [
            ("01-trl",             "8.1 TRL"),
            ("02-openrlhf",        "8.2 OpenRLHF"),
            ("03-deepspeed-chat",  "8.3 DeepSpeed-Chat"),
            ("04-verl",            "8.4 veRL"),
        ]),
        ("09-engineering", "第 9 章 工程化", [
            ("01-distributed-training", "9.1 DeepSpeed ZeRO 与 FSDP"),
            ("02-lora-peft",            "9.2 LoRA / QLoRA / PEFT"),
            ("03-vllm-rollout",         "9.3 vLLM 加速 Rollout"),
            ("04-memory-optim",         "9.4 显存与吞吐优化清单"),
        ]),
    ]),
    ("PART E", "评估与工业实践", [
        ("10-evaluation", "第 10 章 评估", [
            ("01-reward-hacking", "10.1 Reward Hacking 与对策"),
            ("02-benchmarks",     "10.2 自动评测：MT-Bench / AlpacaEval / Arena-Hard"),
        ]),
        ("11-industry-practice", "第 11 章 工业实践", [
            ("01-data-pipeline",     "11.1 偏好数据流水线设计"),
            ("02-iterative-rlhf",    "11.2 迭代 RLHF / Online RLHF"),
            ("03-case-studies",      "11.3 案例研究：LLaMA-2 / Tülu-3 / DeepSeek"),
        ]),
    ]),
]


def flat_pages():
    """Flattened ordered list of (part_letter, chapter_dir, chapter_title, section_slug, section_title)."""
    out = []
    for part_label, part_name, chapters in PARTS:
        for chap_dir, chap_title, sections in chapters:
            for sec_slug, sec_title in sections:
                out.append({
                    "part_label": part_label,
                    "part_name":  part_name,
                    "chap_dir":   chap_dir,
                    "chap_title": chap_title,
                    "sec_slug":   sec_slug,
                    "sec_title":  sec_title,
                })
    return out


# ---------------------------------------------------------------------------
# Sidebar HTML (identical on every chapter page; we only flip the .current
# class on the matching <li>).
# ---------------------------------------------------------------------------

def render_sidebar(current_chap, current_sec, depth):
    """depth = how many '../' to prepend to reach project root from current page."""
    rel_root = "../" * depth
    parts_html = []
    for part_label, part_name, chapters in PARTS:
        parts_html.append('  <div class="part">')
        parts_html.append(f'    <div class="part-label">{html.escape(part_label)}</div>')
        parts_html.append(f'    <div class="part-title">{html.escape(part_name)}</div>')
        parts_html.append('    <ol class="chapters">')
        for chap_dir, chap_title, sections in chapters:
            for sec_slug, sec_title in sections:
                href = f"{rel_root}docs/{chap_dir}/{sec_slug}.html"
                # data-num shows the section number prefix (e.g. "1.1") from the title
                m = re.match(r"^(\S+)\s+(.*)$", sec_title)
                num_label = m.group(1) if m else ""
                text = m.group(2) if m else sec_title
                current = ' class="current"' if (chap_dir == current_chap and sec_slug == current_sec) else ""
                parts_html.append(
                    f'      <li{current}><a data-num="{html.escape(num_label)}" href="{href}">{html.escape(text)}</a></li>'
                )
        parts_html.append('    </ol>')
        parts_html.append('  </div>')

    return f'''<nav class="sidebar">
  <div class="book-title">大模型 RLHF 全流程教程</div>
  <div class="book-sub">LLM RLHF Tutorial · 中文</div>
  <a class="home-link" href="{rel_root}index.html">📖 总目录</a>

{chr(10).join(parts_html)}
</nav>'''


# ---------------------------------------------------------------------------
# Markdown → HTML body conversion. Use python-markdown with code/tables/etc,
# then post-process the result so blockquotes that start with "工业实践：" or
# "💡" / "⚠️" become semantic callouts matching the reference site.
# ---------------------------------------------------------------------------

from markdown.extensions.codehilite import CodeHiliteExtension

MD_EXT = [
    "fenced_code",
    "tables",
    "toc",
    "attr_list",
    "def_list",
    "sane_lists",
    "footnotes",
    CodeHiliteExtension(
        guess_lang=False,
        css_class="codehl",
        noclasses=False,
        pygments_style="default",
    ),
]


def upgrade_callouts(html_body: str) -> str:
    """Convert blockquotes starting with '工业实践:' into a .callout tip block."""
    def callout_sub(m):
        body = m.group(1)
        body = re.sub(r"<p>\s*工业实践[：:]\s*", "<p>", body, count=1)
        return f'<div class="callout tip"><span class="label">工业实践</span>{body}</div>'

    return re.sub(
        r"<blockquote>\s*(<p>\s*工业实践[：:][\s\S]*?)</blockquote>",
        callout_sub,
        html_body,
    )


_MATH_PLACEHOLDER = "@@RLHFMATH{0}@@"


def _stash_math(md_text):
    """Replace $$...$$ and $...$ blocks with placeholders so Markdown
    doesn't mangle underscores / asterisks inside LaTeX."""
    stash = []

    def take(m):
        stash.append(m.group(0))
        return _MATH_PLACEHOLDER.format(len(stash) - 1)

    # Display math first (greedy across newlines)
    md_text = re.sub(r"\$\$[\s\S]+?\$\$", take, md_text)
    # Inline math (no newlines, no surrounding $)
    md_text = re.sub(r"(?<!\$)\$(?!\$)([^\$\n]+?)(?<!\$)\$(?!\$)",
                     take, md_text)
    return md_text, stash


def _unstash_math(html_body, stash):
    for i, raw in enumerate(stash):
        html_body = html_body.replace(_MATH_PLACEHOLDER.format(i), html.escape(raw))
    return html_body


_MERMAID_PLACEHOLDER = "@@RLHFMERMAID{0}@@"


def _stash_mermaid(md_text):
    """Pre-process ```mermaid blocks into placeholders → restore as <pre class="mermaid">."""
    stash = []

    def take(m):
        stash.append(m.group(1))
        return _MERMAID_PLACEHOLDER.format(len(stash) - 1)

    md_text = re.sub(r"```mermaid\n([\s\S]+?)```", take, md_text)
    return md_text, stash


def _unstash_mermaid(html_body, stash):
    for i, raw in enumerate(stash):
        block = f'<pre class="mermaid">{html.escape(raw)}</pre>'
        ph = _MERMAID_PLACEHOLDER.format(i)
        # Markdown wraps bare placeholder text in <p>...</p>; strip that wrapper.
        html_body = html_body.replace(f"<p>{ph}</p>", block)
        html_body = html_body.replace(ph, block)
    return html_body


def _mark_ascii_diagrams(html_body):
    """Code blocks containing ASCII box-drawing characters get rewrapped as
    <pre class="diagram"> so they render with the book diagram styling.

    Handles both the plain <pre><code> form and the codehilite-wrapped form
    <div class="codehl"><pre><span></span><code>...</code></pre></div>."""
    box_chars = "┌┐└┘─│├┤┬┴┼━┃═║╔╗╚╝╞╡╪→←↑↓➔│┘"

    def has_box(content):
        unescaped = (content
                     .replace("&amp;", "&")
                     .replace("&lt;", "<")
                     .replace("&gt;", ">"))
        return any(c in unescaped for c in box_chars)

    def repl_codehl(m):
        content = m.group(1)
        if has_box(content):
            # strip pygments span markup but keep the inner text
            stripped = re.sub(r"<[^>]+>", "", content)
            return f'<pre class="diagram">{stripped}</pre>'
        return m.group(0)

    html_body = re.sub(
        r'<div class="codehl"><pre><span></span><code>([\s\S]*?)</code></pre></div>',
        repl_codehl,
        html_body,
    )

    def repl_plain(m):
        content = m.group(1)
        if has_box(content):
            return f'<pre class="diagram">{content}</pre>'
        return m.group(0)

    html_body = re.sub(
        r'<pre><code>([\s\S]*?)</code></pre>',
        repl_plain,
        html_body,
    )
    return html_body


def _promote_section_h2(html_body):
    """Add class="section" to every <h2> in the body so it picks up the
    book-style section heading style (red underline + secnum)."""
    counter = [0]

    def repl(m):
        counter[0] += 1
        attrs = m.group(1) or ""
        # add class="section" — preserve existing attrs (e.g. id="...")
        if 'class="' in attrs:
            attrs = re.sub(r'class="([^"]*)"', r'class="section \1"', attrs)
        else:
            attrs = f' class="section"{attrs}'
        return f'<h2{attrs}><span class="secnum">§</span>{m.group(2)}</h2>'

    return re.sub(r"<h2([^>]*)>([\s\S]*?)</h2>", repl, html_body)


def convert_md(md_text):
    """Return (h1_title, body_html). Strips the first H1 from body since the
    chapter-head element renders it separately."""
    m = re.search(r"^#\s+(.+?)\s*$", md_text, flags=re.MULTILINE)
    title = m.group(1).strip() if m else "RLHF Tutorial"
    if m:
        md_text = md_text[:m.start()] + md_text[m.end():]
        md_text = md_text.lstrip("\n")

    md_text, mermaid_stash = _stash_mermaid(md_text)
    md_text, math_stash    = _stash_math(md_text)

    md = markdown.Markdown(extensions=MD_EXT, output_format="html5")
    body = md.convert(md_text)

    body = _unstash_math(body, math_stash)
    body = _unstash_mermaid(body, mermaid_stash)
    body = _mark_ascii_diagrams(body)
    body = upgrade_callouts(body)
    body = _promote_section_h2(body)
    return title, body


# ---------------------------------------------------------------------------
# Page template
# ---------------------------------------------------------------------------

PAGE_TPL = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title_full}</title>
<link rel="stylesheet" href="{rel_root}assets/style.css">
<link rel="stylesheet" href="{rel_root}assets/code.css">
<script>window.MathJax={{tex:{{inlineMath:[['$','$'],['\\\\(','\\\\)']],displayMath:[['$$','$$'],['\\\\[','\\\\]']]}},svg:{{fontCache:'global'}}}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<script>
  document.addEventListener('DOMContentLoaded', () => {{
    if (window.mermaid) {{
      mermaid.initialize({{
        startOnLoad: false,
        theme: 'base',
        themeVariables: {{
          fontFamily: '-apple-system, "Helvetica Neue", "PingFang SC", sans-serif',
          fontSize: '13px',
          primaryColor: '#f3f1e8',
          primaryTextColor: '#2a2723',
          primaryBorderColor: '#8b1538',
          lineColor: '#4d4a44',
          secondaryColor: '#fbfaf6',
          tertiaryColor: '#e9e6d9',
        }},
        flowchart: {{ curve: 'basis', htmlLabels: true }},
      }});
      const nodes = document.querySelectorAll('pre.mermaid');
      nodes.forEach((el, i) => {{
        const code = el.textContent;
        const id = 'mmd-' + i;
        mermaid.render(id, code).then(({{svg}}) => {{ el.innerHTML = svg; }});
      }});
    }}
  }});
</script>
</head>
<body>
<div class="layout">
{sidebar}
<main>

<div class="breadcrumb">
  <a href="{rel_root}index.html">总目录</a>
  <span class="sep">›</span>
  <a href="{rel_root}index.html#paths">{part_name}</a>
  <span class="sep">›</span>
  {chap_title}
  <span class="sep">›</span>
  {sec_short}
</div>

<div class="chapter-head">
  <div class="chapter-num">{chapter_num_label}</div>
  <h1>{title_clean}</h1>
  <div class="meta"><span>{chap_title} · {part_name}</span></div>
</div>

{body}

<div class="chapter-foot">
{prev_link}
{next_link}
</div>

</main>
</div>
</body>
</html>
"""


def page_link(direction, page, rel_root):
    if page is None:
        return '<a class="disabled"><div class="direction">—</div><div class="title">—</div></a>'
    href = f'{rel_root}docs/{page["chap_dir"]}/{page["sec_slug"]}.html'
    label = "← 上一节" if direction == "prev" else "下一节 →"
    cls = "prev" if direction == "prev" else "next"
    return (
        f'<a class="{cls}" href="{href}">'
        f'<div class="direction">{label}</div>'
        f'<div class="title">{html.escape(page["sec_title"])}</div>'
        f'</a>'
    )


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------

def main():
    pages = flat_pages()
    print(f"Building {len(pages)} pages …")
    for i, p in enumerate(pages):
        src = DOCS / p["chap_dir"] / f"{p['sec_slug']}.md"
        dst = DOCS / p["chap_dir"] / f"{p['sec_slug']}.html"
        if not src.exists():
            print(f"  ⚠️  missing: {src}")
            continue

        md_text = src.read_text(encoding="utf-8")
        h1_title, body = convert_md(md_text)
        title_clean = h1_title
        # strip leading "N.N " from h1 for cleaner display
        title_clean_short = re.sub(r"^\d+(\.\d+)*\s+", "", title_clean)
        chapter_num_label = (re.match(r"^(\d+(?:\.\d+)*)", h1_title).group(1)
                             if re.match(r"^(\d+(?:\.\d+)*)", h1_title) else "")
        chapter_num_label = f"§ {chapter_num_label}" if chapter_num_label else ""

        prev_page = pages[i - 1] if i > 0 else None
        next_page = pages[i + 1] if i < len(pages) - 1 else None

        depth = 2  # docs/NN-xx/MM.html → ../../
        rel_root = "../" * depth

        out_html = PAGE_TPL.format(
            title_full=f"{h1_title} · {p['chap_title']} · 大模型 RLHF 教程",
            rel_root=rel_root,
            sidebar=render_sidebar(p["chap_dir"], p["sec_slug"], depth),
            part_name=html.escape(p["part_name"]),
            chap_title=html.escape(p["chap_title"]),
            sec_short=html.escape(title_clean_short),
            chapter_num_label=html.escape(chapter_num_label),
            title_clean=html.escape(title_clean),
            body=body,
            prev_link=page_link("prev", prev_page, rel_root),
            next_link=page_link("next", next_page, rel_root),
        )
        dst.write_text(out_html, encoding="utf-8")
        print(f"  ✓ {dst.relative_to(ROOT)}")

    print(f"Done. Built {len(pages)} pages.")


if __name__ == "__main__":
    main()
