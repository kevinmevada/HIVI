"""Live facts from data services instead of web pages.

Score, price and news sites draw their numbers with JavaScript: reading their pages
gives menus and ads, and the model then says "check LiveScore". For the questions
people ask most, these free services answer with the numbers themselves (no keys):

  sports   ESPN scoreboards (football/soccer, NBA, NFL, NHL, MLB, cricket, F1)
  crypto   CoinGecko
  stocks   Yahoo Finance
  currency open.er-api.com
  news     Google News (RSS)

Each lookup returns Sources with the facts written out, or [] to fall back to a search.
"""
from __future__ import annotations

import asyncio
import re
import time
from datetime import UTC, datetime
from html import unescape
from urllib.parse import quote_plus

import httpx

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36"}


class Source:   # same shape as web_access.Source (kept separate to avoid an import cycle)
    def __init__(self, title: str, url: str, text: str) -> None:
        self.title, self.url, self.text, self.snippet = title, url, text, ""


# --- sports -----------------------------------------------------------------

_SPORTS = [
    (re.compile(r"(?i)\b(cricket|ipl|t20|odi|test match|big bash|bbl|psl)\b"), "cricket", "cricket/scorepanel"),
    (re.compile(r"(?i)\b(nba|basketball|lakers|celtics|warriors|knicks|bulls|nuggets)\b"), "NBA",
     "basketball/nba/scoreboard"),
    (re.compile(r"(?i)\b(nfl|american football|super bowl|chiefs|eagles|cowboys|packers|bears|49ers)\b"), "NFL",
     "football/nfl/scoreboard"),
    (re.compile(r"(?i)\b(nhl|hockey|blackhawks|maple leafs|rangers|bruins)\b"), "NHL", "hockey/nhl/scoreboard"),
    (re.compile(r"(?i)\b(mlb|baseball|yankees|dodgers|cubs|white sox|red sox)\b"), "MLB", "baseball/mlb/scoreboard"),
    (re.compile(r"(?i)\b(f1|formula 1|formula one|grand prix)\b"), "Formula 1", "racing/f1/scoreboard"),
    (re.compile(r"(?i)\b(footbal+|futbol|soc+er|premier league|epl|la liga|serie a|bundesliga|ligue 1|champions league|"
                r"ucl|mls|liga mx|fifa|world cup|euro 20\d\d|copa|arsenal|chelsea|liverpool|man(chester)? (united|city)|"
                r"real madrid|barcelona|barca|bayern|psg|juventus|inter miami|tottenham|messi|ronaldo)\b"),
     "football", "soccer/all/scoreboard"),
]
_SPORT_Q = re.compile(r"(?i)\b(score|scores|match|matches|game|games|playing|play|fixture|fixtures|result|results|"
                      r"won|win|beat|live|tonight|today|vs|v\.?s\.?|standing|race|schedule)\b")


def is_market(text: str) -> bool:
    low = text.lower()
    coin = any(re.search(rf"\b{re.escape(c)}\b", low) for c in _COINS)
    priced = re.search(r"(?i)\b(price|prices|worth|value|rate|trading|cost)\b", text)
    return bool((coin and priced) or _STOCK.search(text) or (coin and len(text.split()) <= 3))


def sport_of(text: str) -> tuple[str, str] | None:
    if not _SPORT_Q.search(text):
        return None
    for rx, label, path in _SPORTS:
        if rx.search(text):
            return label, path
    return None


def _event_line(e: dict) -> tuple[str, str]:
    st = (e.get("status") or {}).get("type") or {}
    comp = (e.get("competitions") or [{}])[0]
    teams = comp.get("competitors") or []
    state = st.get("state", "")
    if len(teams) == 2:
        home = next((t for t in teams if t.get("homeAway") == "home"), teams[0])
        away = next((t for t in teams if t is not home), teams[1])
        name = lambda t: ((t.get("team") or t.get("athlete") or {}).get("displayName") or "?")
        if state == "pre":
            core = f"{name(home)} vs {name(away)}"
        else:
            core = f"{name(home)} {home.get('score', '?')} - {away.get('score', '?')} {name(away)}"
    else:
        core = e.get("name") or e.get("shortName") or "?"
    detail = st.get("shortDetail") or st.get("detail") or ""
    if state == "pre" and e.get("date"):
        try:
            when = datetime.fromisoformat(e["date"].replace("Z", "+00:00")).astimezone()  # noqa: FURB162
            detail = when.strftime("%a %d %b, %I:%M %p (your time)")
        except ValueError:
            pass
    note = (e.get("season") or {}).get("slug", "")
    return state, f"{core} — {detail}" + (f" [{note.replace('-', ' ').strip()}]" if note else "")


async def _scoreboard(client: httpx.AsyncClient, label: str, path: str, text: str) -> list[Source]:
    r = await client.get(f"https://site.api.espn.com/apis/site/v2/sports/{path}")
    r.raise_for_status()
    data = r.json()
    events = data.get("events") or []
    if not events and "scores" in data:    # cricket's score panel has another shape
        events = [ev for block in data.get("scores") or [] for ev in block.get("events") or []]
    words = {w for w in re.findall(r"[a-z]{4,}", text.lower())}
    def mentions(e: dict) -> bool:
        blob = (e.get("name") or "").lower()
        return any(w in blob for w in words)
    picked = [e for e in events if mentions(e)] or events
    groups: dict[str, list[str]] = {"in": [], "post": [], "pre": []}
    for e in picked:
        state, line = _event_line(e)
        groups.setdefault(state, []).append(line)
    now = time.strftime("%Y-%m-%d %H:%M")
    out = [(f"{label} on ESPN, checked {now} (your time). {len(groups['in'])} live, "
            f"{len(groups['post'])} finished, {len(groups['pre'])} still to play today.")]
    for state, title, cap in (("in", "LIVE NOW", 25), ("post", "Finished today", 20), ("pre", "Coming up", 15)):
        if groups.get(state):
            out.append(f"{title}:\n" + "\n".join(f"- {x}" for x in groups[state][:cap]))
    site = {"football": "soccer", "Formula 1": "f1"}.get(label, label.lower())
    return [Source(f"ESPN {label} scoreboard", f"https://www.espn.com/{site}/scoreboard", "\n".join(out))]


# --- crypto -----------------------------------------------------------------

_COINS = {"bitcoin": "bitcoin", "btc": "bitcoin", "ethereum": "ethereum", "eth": "ethereum", "solana": "solana",
          "sol": "solana", "dogecoin": "dogecoin", "doge": "dogecoin", "xrp": "ripple", "ripple": "ripple",
          "cardano": "cardano", "ada": "cardano", "bnb": "binancecoin", "litecoin": "litecoin", "ltc": "litecoin",
          "tether": "tether", "usdt": "tether", "polkadot": "polkadot", "shiba": "shiba-inu", "toncoin": "the-open-network",
          "tron": "tron", "trx": "tron", "avalanche": "avalanche-2", "avax": "avalanche-2", "chainlink": "chainlink"}


async def _crypto(client: httpx.AsyncClient, text: str) -> list[Source]:
    ids = list(dict.fromkeys(_COINS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _COINS))[:5]
    if not ids:
        return []
    r = await client.get("https://api.coingecko.com/api/v3/simple/price",
                         params={"ids": ",".join(ids), "vs_currencies": "usd,eur,inr", "include_24hr_change": "true",
                                 "include_market_cap": "true"})
    r.raise_for_status()
    lines = [f"Crypto prices from CoinGecko, checked {time.strftime('%Y-%m-%d %H:%M')} (your time):"]
    for cid, v in r.json().items():
        ch = v.get("usd_24h_change")
        lines.append(f"- {cid}: ${v.get('usd'):,} (EUR {v.get('eur'):,}, INR {v.get('inr'):,}), "
                     f"24h {ch:+.2f}%, market cap ${v.get('usd_market_cap', 0):,.0f}" if ch is not None
                     else f"- {cid}: ${v.get('usd'):,}")
    return [Source("CoinGecko prices", f"https://www.coingecko.com/en/coins/{ids[0]}", "\n".join(lines))]


# --- stocks -----------------------------------------------------------------

_STOCK = re.compile(r"(?i)\b(stock|stocks|share price|shares|ticker|market cap|trading at|nasdaq|nyse|nifty|sensex|"
                    r"dow jones|s&p ?500)\b")
_INDEX = {"nifty": "^NSEI", "sensex": "^BSESN", "dow jones": "^DJI", "s&p 500": "^GSPC", "s&p500": "^GSPC",
          "nasdaq": "^IXIC"}


async def _stocks(client: httpx.AsyncClient, text: str) -> list[Source]:
    low = text.lower()
    symbol = next((s for k, s in _INDEX.items() if k in low), "")
    if not symbol:
        m = re.search(r"\$?\b([A-Z]{1,5})\b(?= stock| share|\s*\?|$)", text)
        query = m.group(1) if m else re.sub(r"(?i)\b(what('s| is)|the|current|today'?s?|stock|share|price|of|for|"
                                            r"right now|now|how much|is|trading|at|market cap)\b", " ", text)
        query = " ".join(query.split())[:60]
        if not query:
            return []
        r = await client.get("https://query1.finance.yahoo.com/v1/finance/search",
                             params={"q": query, "quotesCount": 1, "newsCount": 0})
        r.raise_for_status()
        quotes = r.json().get("quotes") or []
        if not quotes:
            return []
        symbol = quotes[0].get("symbol", "")
    r = await client.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(symbol)}",
                         params={"range": "1d", "interval": "1d"})
    r.raise_for_status()
    meta = ((r.json().get("chart") or {}).get("result") or [{}])[0].get("meta") or {}
    price, prev = meta.get("regularMarketPrice"), meta.get("chartPreviousClose") or meta.get("previousClose")
    if price is None:
        return []
    change = f", {(price - prev) / prev * 100:+.2f}% vs previous close {prev:,.2f}" if prev else ""
    when = datetime.fromtimestamp(meta.get("regularMarketTime", time.time()), tz=UTC).astimezone()
    text_out = (f"{meta.get('longName') or meta.get('shortName') or symbol} ({symbol}, {meta.get('fullExchangeName', '')}): "
                f"{price:,.2f} {meta.get('currency', '')}{change}. Day range {meta.get('regularMarketDayLow')}–"
                f"{meta.get('regularMarketDayHigh')}. Last trade {when.strftime('%Y-%m-%d %H:%M')} (your time), "
                f"source Yahoo Finance.")
    return [Source(f"Yahoo Finance: {symbol}", f"https://finance.yahoo.com/quote/{quote_plus(symbol)}", text_out)]


# --- currency ---------------------------------------------------------------

_CUR_NAMES = {"dollar": "USD", "dollars": "USD", "usd": "USD", "rupee": "INR", "rupees": "INR", "inr": "INR",
              "euro": "EUR", "euros": "EUR", "eur": "EUR", "pound": "GBP", "pounds": "GBP", "gbp": "GBP",
              "yen": "JPY", "jpy": "JPY", "yuan": "CNY", "cny": "CNY", "dirham": "AED", "aed": "AED",
              "cad": "CAD", "aud": "AUD", "sgd": "SGD", "chf": "CHF", "peso": "MXN", "mxn": "MXN"}
_FX = re.compile(r"(?i)\b(exchange rate|convert|conversion|to inr|to usd|in rupees|in dollars|dollar rate|"
                 r"rate of (the )?(dollar|euro|pound))\b|\b[A-Za-z]{3}\s+(to|in)\s+[A-Za-z]{3}\b")


async def _currency(client: httpx.AsyncClient, text: str) -> list[Source]:
    codes = [_CUR_NAMES[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _CUR_NAMES]
    codes = list(dict.fromkeys(codes))
    if len(codes) < 2:
        codes = (codes + ["USD", "INR"])[:2] if codes else []
        if len(codes) < 2 or codes[0] == codes[1]:
            return []
    base, target = codes[0], codes[1]
    amount_m = re.search(r"(\d[\d,]*(?:\.\d+)?)", text)
    amount = float(amount_m.group(1).replace(",", "")) if amount_m else 1.0
    r = await client.get(f"https://open.er-api.com/v6/latest/{base}")
    r.raise_for_status()
    data = r.json()
    rate = (data.get("rates") or {}).get(target)
    if not rate:
        return []
    return [Source(f"Exchange rate {base}/{target}", "https://www.exchangerate-api.com",
                   f"{amount:,.2f} {base} = {amount * rate:,.2f} {target} (1 {base} = {rate:.4f} {target}), "
                   f"rates updated {data.get('time_last_update_utc', '?')}, source ExchangeRate-API.")]


# --- news -------------------------------------------------------------------

_NEWS = re.compile(r"(?i)\b(news|headlines?|breaking|what happened|latest on|update on|updates on)\b")


async def _news(client: httpx.AsyncClient, text: str) -> list[Source]:
    topic = re.sub(r"(?i)\b(any|the|latest|today'?s?|news|headlines?|breaking|what('s| is)|happened|update[s]? on|"
                   r"about|on|tell me|give me|show me|me|top|in|current|right now|recent)\b", " ", text)
    topic = " ".join(re.sub(r"[?!.,]", " ", topic).split())[:80]
    url = (f"https://news.google.com/rss/search?q={quote_plus(topic)}&hl=en-US&gl=US&ceid=US:en" if topic
           else "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en")
    r = await client.get(url)
    r.raise_for_status()
    items = re.findall(r"<item>(.*?)</item>", r.text, re.DOTALL)[:10]
    lines = [f"Google News headlines{' for ' + repr(topic) if topic else ''}, checked {time.strftime('%Y-%m-%d %H:%M')}:"]
    for it in items:
        title = unescape(re.sub(r"<[^>]+>", "", (re.search(r"<title>(.*?)</title>", it, re.DOTALL) or [""," "])[1]))
        date = (re.search(r"<pubDate>(.*?)</pubDate>", it) or [""," "])[1]
        lines.append(f"- {title.strip()} ({date.strip()[:22]})")
    return [Source("Google News", url, "\n".join(lines))] if items else []


# --- entry point --------------------------------------------------------------

async def lookup(client: httpx.AsyncClient, text: str) -> list[Source]:
    """Facts from a data service when the question is about one of the topics above."""
    client.headers.update(UA)   # Yahoo and others refuse clients that don't look like a browser
    jobs = []
    sport = sport_of(text)
    if sport:
        jobs.append(_scoreboard(client, sport[0], sport[1], text))
    low = text.lower()
    if any(re.search(rf"\b{re.escape(c)}\b", low) for c in _COINS):
        jobs.append(_crypto(client, text))
    elif _STOCK.search(text):
        jobs.append(_stocks(client, text))
    if _FX.search(text):
        jobs.append(_currency(client, text))
    if not jobs and _NEWS.search(text):
        jobs.append(_news(client, text))
    if not jobs:
        return []
    results = await asyncio.gather(*jobs, return_exceptions=True)
    return [s for r in results if isinstance(r, list) for s in r]
