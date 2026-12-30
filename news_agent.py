import io
import json
import os
import re
import sys
from datetime import datetime
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

import feedparser
import requests
import yaml
from bs4 import BeautifulSoup
from google import genai
from PIL import Image, ImageDraw, ImageFont, ImageOps

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
NEPALI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
NEPALI_MONTHS = [
    "जनवरी", "फेब्रुअरी", "मार्च", "अप्रिल", "मे", "जुन",
    "जुलाई", "अगस्ट", "सेप्टेम्बर", "अक्टोबर", "नोभेम्बर", "डिसेम्बर",
]

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def log(msg):
    print(msg, flush=True)


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_posted(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_posted(path, urls):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(urls, f, ensure_ascii=False, indent=2)


def strip_html(text):
    if not text:
        return ""
    return BeautifulSoup(text, "html.parser").get_text(" ", strip=True)


def hex_to_rgb(value, default=(255, 255, 255)):
    if not value:
        return default
    value = value.strip().lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    if len(value) != 6:
        return default
    try:
        return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return default


def resolve_font(font_path):
    if os.path.exists(font_path):
        return font_path
    for alt in (
        "NotoSansDevanagari-VariableFont_wdth,wght.ttf",
        "NotoSansDevanagari-Regular.ttf",
    ):
        if os.path.exists(alt):
            return alt
    raise FileNotFoundError(f"Font not found: {font_path}")


def entry_excluded(entry, exclude_keywords):
    haystack = " ".join(
        [
            entry.get("title", "") or "",
            strip_html(entry.get("summary", "") or ""),
            entry.get("link", "") or "",
        ]
    ).lower()
    return any(kw.lower() in haystack for kw in exclude_keywords)


def fetch_entries(feeds, exclude_keywords, posted_urls):
    candidates = []
    for feed in feeds:
        name = feed.get("name", "Source")
        url = feed.get("url")
        if not url:
            continue
        try:
            parsed = feedparser.parse(url, agent=BROWSER_UA)
        except Exception as exc:
            log(f"[feed] failed {name}: {exc}")
            continue
        for entry in parsed.entries:
            link = (entry.get("link") or "").strip()
            if not link or link in posted_urls:
                continue
            if entry_excluded(entry, exclude_keywords):
                continue
            candidates.append(
                {
                    "feed_name": name,
                    "link": link,
                    "title": entry.get("title", "") or "",
                    "summary": strip_html(entry.get("summary", "") or ""),
                    "entry": entry,
                }
            )
    return candidates


def generate_content(client, model, article, cfg_gemini, language):
    max_headline = int(cfg_gemini.get("max_headline_chars", 110))
    max_caption = int(cfg_gemini.get("max_caption_words", 120))
    tone = cfg_gemini.get("tone", "Punchy breaking news summary with hashtags")

    prompt = f"""You are a Nepali breaking-news social media editor.
Write in language code "{language}" (Nepali if "ne").
Tone: {tone}.

Article source: {article['feed_name']}
Title: {article['title']}
Summary: {article['summary']}

Return ONLY valid JSON (no markdown fences) with exactly these keys:
{{
  "headline": "punchy breaking-news headline, at most {max_headline} characters",
  "caption": "engaging Facebook caption body, at most {max_caption - 10} words, no hashtags",
  "hashtags": ["#tag1", "#tag2", "#tag3"]
}}
Rules:
- headline: short, factual, no emojis, no trailing period, <= {max_headline} characters.
- caption: 1-3 sentences summarising the news.
- hashtags: 3 to 5 relevant hashtags, each starting with #, separated as list items.
"""
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    raw = (getattr(response, "text", "") or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    if not raw.startswith("{"):
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            raw = match.group(0)
    data = json.loads(raw)
    headline = str(data.get("headline", "")).strip()
    caption = str(data.get("caption", "")).strip()
    hashtags = data.get("hashtags", [])
    if isinstance(hashtags, str):
        hashtags = [h for h in re.split(r"[\s,]+", hashtags) if h]
    hashtags = [
        (h if str(h).startswith("#") else "#" + str(h)).strip()
        for h in hashtags
        if str(h).strip()
    ][:5]

    if len(headline) > max_headline:
        headline = headline[: max_headline - 1].rstrip() + "…"

    allowed_body = max(1, max_caption - len(hashtags))
    body_words = caption.split()
    if len(body_words) > allowed_body:
        caption = " ".join(body_words[:allowed_body]).rstrip(",.;") + "…"

    caption_text = caption
    if hashtags:
        caption_text += "\n\n" + " ".join(hashtags)
    return headline, caption_text


def is_image_candidate(url, media_type=""):
    if not url:
        return False
    if media_type and str(media_type).lower().startswith("image/"):
        return True
    path = urlparse(url).path.lower()
    return path.endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"))


def collect_entry_image_urls(entry):
    urls = []
    for key in ("media_content", "media_thumbnail"):
        for item in entry.get(key) or []:
            if isinstance(item, dict):
                url = item.get("url")
                if is_image_candidate(url, item.get("type", "")):
                    urls.append(url)
    for item in entry.get("enclosures") or []:
        if isinstance(item, dict):
            url = item.get("href") or item.get("url")
            if is_image_candidate(url, item.get("type", "")):
                urls.append(url)
    for link in entry.get("links") or []:
        if isinstance(link, dict) and link.get("rel") == "enclosure":
            url = link.get("href")
            if is_image_candidate(url, link.get("type", "")):
                urls.append(url)
    seen, unique = set(), []
    for url in urls:
        if url and url not in seen:
            seen.add(url)
            unique.append(url)
    return unique


def download_image(url, min_width):
    try:
        headers = {"User-Agent": BROWSER_UA, "Accept": "image/*,*/*;q=0.8"}
        resp = requests.get(url, headers=headers, timeout=20)
        if resp.status_code != 200 or not resp.content:
            return None
        img = Image.open(io.BytesIO(resp.content))
        img.load()
        if img.width < int(min_width):
            return None
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            return bg
        return img.convert("RGB")
    except Exception:
        return None


def scrape_og_image(article_url):
    try:
        resp = requests.get(
            article_url,
            headers={"User-Agent": BROWSER_UA, "Accept": "text/html,*/*;q=0.8"},
            timeout=20,
        )
        if resp.status_code != 200:
            return None
        soup = BeautifulSoup(resp.text, "html.parser")
        for attr, value in (
            ("property", "og:image"),
            ("name", "og:image"),
            ("property", "twitter:image"),
            ("name", "twitter:image"),
        ):
            meta = soup.find("meta", attrs={attr: value})
            if meta and meta.get("content"):
                return urljoin(article_url, meta["content"].strip())
    except Exception:
        return None
    return None


def find_article_image(article, img_cfg):
    if not img_cfg.get("use_article_image", True):
        return None
    min_width = img_cfg.get("min_image_width", 400)
    for url in collect_entry_image_urls(article["entry"]):
        img = download_image(url, min_width)
        if img is not None:
            log(f"[image] RSS image OK: {url}")
            return img
    if img_cfg.get("fallback_to_og_image", True):
        og_url = scrape_og_image(article["link"])
        if og_url:
            img = download_image(og_url, min_width)
            if img is not None:
                log(f"[image] og:image OK: {og_url}")
                return img
            log(f"[image] og:image too small or failed: {og_url}")
    return None


def load_font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.truetype(resolve_font(path), size)


def wrap_text(draw, text, font, max_width):
    lines = []
    for paragraph in str(text).splitlines() or [""]:
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = ""
        for word in words:
            trial = f"{current} {word}".strip()
            if draw.textlength(trial, font=font) <= max_width:
                current = trial
                continue
            if current:
                lines.append(current)
                current = word
            else:
                chunk = ""
                for ch in word:
                    if draw.textlength(chunk + ch, font=font) <= max_width:
                        chunk += ch
                    else:
                        if chunk:
                            lines.append(chunk)
                        chunk = ch
                current = chunk
            while draw.textlength(current, font=font) > max_width and len(current) > 1:
                cut = len(current) - 1
                while cut > 1 and draw.textlength(current[:cut], font=font) > max_width:
                    cut -= 1
                lines.append(current[:cut])
                current = current[cut:]
        if current:
            lines.append(current)
    return lines or [""]


def nepali_date_str(tz_name):
    try:
        now = datetime.now(ZoneInfo(tz_name))
    except Exception:
        now = datetime.now()
    day = str(now.day).translate(NEPALI_DIGITS)
    year = str(now.year).translate(NEPALI_DIGITS)
    month = NEPALI_MONTHS[now.month - 1] if 1 <= now.month <= 12 else str(now.month)
    return f"{day} {month} {year}"


def apply_gradient(base, opacity):
    w, h = base.size
    start_y = int(h * 0.30)
    gradient = Image.new("L", (1, h), 0)
    pixels = gradient.load()
    max_alpha = max(0, min(255, int(255 * float(opacity))))
    span = max(1, h - start_y)
    for y in range(h):
        if y < start_y:
            gradient.putpixel((0, y), 0)
        else:
            t = (y - start_y) / span
            eased = t * t * (3 - 2 * t)
            gradient.putpixel((0, y), int(max_alpha * eased))
    mask = gradient.resize((w, h))
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    overlay.putalpha(mask)
    return Image.alpha_composite(base.convert("RGBA"), overlay)


def render_card(img_cfg, page_cfg, headline, feed_name, article_img=None):
    width = int(img_cfg.get("width", 1080))
    height = int(img_cfg.get("height", 1080))
    padding = int(img_cfg.get("padding", 64))
    text_color = hex_to_rgb(img_cfg.get("text_color", "#FFFFFF"))
    brand_color = hex_to_rgb(img_cfg.get("brand_color", "#DC143C"), (220, 20, 60))
    background_color = hex_to_rgb(img_cfg.get("background_color", "#111827"), (17, 24, 39))
    overlay_opacity = float(img_cfg.get("overlay_opacity", 0.72))

    if article_img is not None:
        card = ImageOps.fit(article_img.convert("RGB"), (width, height), method=Image.LANCZOS)
    else:
        card = Image.new("RGB", (width, height), background_color)

    card = apply_gradient(card, overlay_opacity)
    draw = ImageDraw.Draw(card)

    configured_font = resolve_font(img_cfg.get("font_path", "NotoSansDevanagari-Bold.ttf"))
    headline_size = int(img_cfg.get("headline_font_size", 56))
    source_size = int(img_cfg.get("source_font_size", 24))
    source_color = hex_to_rgb(img_cfg.get("source_color", "#D1D5DB"), (209, 213, 219))
    show_source = bool(img_cfg.get("show_source_credit", True))
    source_prefix = img_cfg.get("source_credit_prefix", "Source / Photo: ")
    show_date = bool(img_cfg.get("show_date", True))
    tz_name = page_cfg.get("timezone", "Asia/Kathmandu")

    content_width = width - 2 * padding

    logo_path = img_cfg.get("logo_path", "logo.png")
    logo_height = 0
    if logo_path and os.path.exists(logo_path):
        try:
            logo = Image.open(logo_path).convert("RGBA")
            max_w = int(content_width * 0.22)
            max_h = 110
            scale = min(max_w / logo.width, max_h / logo.height)
            new_size = (max(1, int(logo.width * scale)), max(1, int(logo.height * scale)))
            logo = logo.resize(new_size, Image.LANCZOS)
            card.alpha_composite(logo, (padding, padding))
            logo_height = new_size[1]
        except Exception as exc:
            log(f"[logo] skipped ({logo_path}): {exc}")
    else:
        log(f"[logo] not found, skipping: {logo_path}")

    date_font = load_font(configured_font, max(22, int(headline_size * 0.42)))
    if show_date:
        date_text = nepali_date_str(tz_name)
        draw = ImageDraw.Draw(card)
        draw.text(
            (width - padding, padding),
            date_text,
            font=date_font,
            fill=text_color,
            anchor="ra",
        )

    source_font = load_font(configured_font, source_size)
    source_height = 0
    source_bottom = height - padding
    if show_source:
        source_text = f"{source_prefix}{feed_name}"
        draw = ImageDraw.Draw(card)
        draw.text(
            (padding, source_bottom),
            source_text,
            font=source_font,
            fill=source_color,
            anchor="ld",
        )
        source_height = source_size + 18

    bar_height = 10
    bar_y = source_bottom - source_height - bar_height
    bar_width = min(140, content_width // 4)
    draw.rectangle(
        [padding, bar_y, padding + bar_width, bar_y + bar_height],
        fill=brand_color,
    )

    max_headline_width = content_width
    headline_bottom = bar_y - 28
    max_lines = 5
    size = headline_size
    lines = [headline]
    while size >= 24:
        font = load_font(configured_font, size)
        lines = wrap_text(draw, headline, font, max_headline_width)
        line_spacing = int(size * 1.25)
        total_height = line_spacing * len(lines)
        if len(lines) <= max_lines and total_height <= headline_bottom - (padding + logo_height + 20):
            break
        size -= 2
    font = load_font(configured_font, size)
    line_spacing = int(size * 1.25)
    total_height = line_spacing * len(lines)
    y = headline_bottom - total_height
    for line in lines:
        draw.text((padding, y), line, font=font, fill=text_color)
        y += line_spacing

    return card.convert("RGB")


def upload_to_facebook(page_id, access_token, caption, image_bytes):
    url = f"https://graph.facebook.com/v21.0/{page_id}/photos"
    resp = requests.post(
        url,
        data={"message": caption, "access_token": access_token},
        files={"source": ("news.png", image_bytes, "image/png")},
        timeout=90,
    )
    ok = resp.status_code == 200
    try:
        body = resp.json()
    except ValueError:
        body = resp.text
    return ok, resp.status_code, body


def main():
    cfg = load_config("config.yaml")
    page_cfg = cfg.get("page", {}) or {}
    img_cfg = cfg.get("image", {}) or {}
    gemini_cfg = cfg.get("gemini", {}) or {}
    posting_cfg = cfg.get("posting", {}) or {}
    filters_cfg = cfg.get("filters", {}) or {}
    feeds = cfg.get("feeds", []) or []

    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    fb_page_id = os.getenv("FB_PAGE_ID", "").strip()
    fb_access_token = os.getenv("FB_ACCESS_TOKEN", "").strip()

    dry_run = bool(posting_cfg.get("dry_run", False))
    if not gemini_api_key:
        log("ERROR: GEMINI_API_KEY is not set")
        return 1
    if not dry_run and (not fb_page_id or not fb_access_token):
        log("ERROR: FB_PAGE_ID and FB_ACCESS_TOKEN must be set when dry_run is false")
        return 1

    dedupe_file = posting_cfg.get("dedupe_file", "posted.json")
    posted_urls = load_posted(dedupe_file)
    posted_set = set(posted_urls)

    exclude_keywords = filters_cfg.get("exclude_keywords", []) or []
    include_keywords = filters_cfg.get("include_keywords", []) or []
    max_posts = int(posting_cfg.get("max_posts_per_run", 1))
    include_source = bool(posting_cfg.get("include_source_in_caption", True))
    language = page_cfg.get("language", "ne")
    model = gemini_cfg.get("model", "gemini-2.5-flash")

    candidates = fetch_entries(feeds, exclude_keywords, posted_set)
    if include_keywords:
        candidates = [
            c for c in candidates
            if any(kw.lower() in (c["title"] + " " + c["summary"]).lower() for kw in include_keywords)
        ]

    if not candidates:
        log("No new articles to process.")
        return 0

    client = genai.Client(api_key=gemini_api_key)
    processed = 0

    for article in candidates:
        if processed >= max_posts:
            break
        try:
            log(f"[article] {article['feed_name']} - {article['title']}")
            headline, caption = generate_content(
                client, model, article, gemini_cfg, language
            )
            if include_source:
                caption = f"{caption}\n\nSource: {article['feed_name']}\n{article['link']}"

            article_img = find_article_image(article, img_cfg)
            card = render_card(
                img_cfg, page_cfg, headline, article["feed_name"], article_img
            )

            buf = io.BytesIO()
            card.save(buf, format="PNG")
            image_bytes = buf.getvalue()

            if dry_run:
                card.save("preview.png", format="PNG")
                log("----- DRY RUN (preview.png) -----")
                log(f"HEADLINE: {headline}")
                log(f"CAPTION:\n{caption}")
                log("---------------------------------")
                processed += 1
                continue

            ok, status, body = upload_to_facebook(
                fb_page_id, fb_access_token, caption, image_bytes
            )
            if not ok:
                log(f"[facebook] upload failed ({status}): {body}")
                continue
            log(f"[facebook] posted successfully: {body}")
            if article["link"] not in posted_set:
                posted_urls.append(article["link"])
                posted_set.add(article["link"])
                save_posted(dedupe_file, posted_urls)
            processed += 1
        except Exception as exc:
            log(f"[error] {article.get('link')}: {exc}")
            continue

    return 0


if __name__ == "__main__":
    sys.exit(main())
