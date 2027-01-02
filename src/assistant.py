"""LLM layer: reads the brief, settles disagreements, answers the manager.

Set LLM_BASE_URL, LLM_MODEL and (if needed) LLM_API_KEY to any OpenAI-compatible
service. Without them, simple rules are used and every answer says so.
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import joblib
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path[:0] = [str(SRC / "planner"), str(SRC)]
from plan import candidates, describe, load, optimise   # noqa: E402

USAGE = {"calls": 0, "tokens": 0}


def llm_cost():
    """Rupees so far. Set LLM_RS_PER_MILLION from your provider's price page."""
    return USAGE["tokens"] * float(os.getenv("LLM_RS_PER_MILLION", "0")) / 1e6


def llm_ready():
    return bool(os.getenv("LLM_BASE_URL") and os.getenv("LLM_MODEL"))


CACHE = Path("reports/llm_cache.json")


def ask_llm(system, user):
    """Model's text or None. Waits on rate limits and caches every answer."""
    if not llm_ready():
        return None
    key = hashlib.sha256(json.dumps([os.environ["LLM_MODEL"], system, user]).encode()).hexdigest()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if key in cache:
        USAGE["calls"] += 1
        USAGE["tokens"] += cache[key]["tokens"]
        return cache[key]["text"]
    body = {"model": os.environ["LLM_MODEL"], "temperature": 0,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    request = urllib.request.Request(
        os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json",
         "Authorization": f"Bearer {os.getenv('LLM_API_KEY', 'none')}"})
    for attempt in range(4):
        try:
            time.sleep(float(os.getenv("LLM_MIN_SECONDS", "0")))     # stay under the limit
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.load(response)
            text = data["choices"][0]["message"]["content"]
            tokens = data.get("usage", {}).get("total_tokens", 0)
            USAGE["calls"] += 1
            USAGE["tokens"] += tokens
            cache[key] = {"text": text, "tokens": tokens}
            CACHE.write_text(json.dumps(cache))
            return text
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503) or attempt == 3:
                print("LLM call failed:", error)
                return None
            time.sleep(20 * (attempt + 1))
        except Exception as error:                    # the app must keep working
            print("LLM call failed:", error)
            return None


def as_json(text):
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(match.group()) if match else None
    except json.JSONDecodeError:
        return None


def numbers(text):
    return {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def safe_reply(question, facts):
    """Facts always reach the manager in full; the LLM only adds a short opening."""
    intro = ask_llm("Write ONE short sentence that answers the brand manager, using only the "
                    "facts. Do not write any digits.", f"Facts: {facts} Question: {question}")
    if intro and not numbers(intro):
        return intro.strip() + chr(10) * 2 + facts
    return facts


def rupees(text):
    found = re.search(r"(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|l\b|k\b)", text, re.I)
    if found:
        return int(float(found.group(1)) * (1000 if found.group(2).lower() == "k" else 100_000))
    found = re.search(r"(?:₹|rs\.?|inr|budget\D{0,12})\s*([\d,]{5,})", text, re.I)
    return int(found.group(1).replace(",", "")) if found else None


TOPICS = {"gaming": r"gam(?:e|ing)|bgmi|free ?fire|minecraft|valorant|gta|roblox",
          "tech reviews": r"review|unboxing|smartphone|laptop|headphone|headset|earbud",
          "mobiles": r"smartphone|iphone|mobile|android", "audio": r"headphone|headset|earbud|speaker"}


AVOID = {"adult": r"18\+|nsfw|\bsex|porn|adult", "violent": r"gore|gory|brutal|kill|murder",
         "gambling": r"betting|casino|gambl|rummy"}


def read_brief(text, current, names=()):
    """Plain language to settings. The model proposes; this code validates."""
    new, low = dict(current), text.lower()
    parsed = as_json(ask_llm(
        'Reply JSON only: {"budget": rupees or null, "max_followers": number or null, '
        '"avoid": [words], "exclude_creators": [names], "min_creators": int or null}. '
        'Use only what the message states.', text)) or {}
    followers = re.search(r"(?:under|below|less than)\s+([\d.,]+)\s*(lakh|k|million)?\s*(?:followers|subscribers)", low)
    if followers:
        unit = {"lakh": 1e5, "k": 1e3, "million": 1e6, None: 1}[followers.group(2)]
        new["max_followers"] = int(float(followers.group(1).replace(",", "")) * unit)
    elif parsed.get("max_followers"):
        new["max_followers"] = int(parsed["max_followers"])
    rest = low.replace(followers.group(0), "") if followers else low
    budget = rupees(rest) or (None if followers else parsed.get("budget"))
    if budget:
        new["budget"] = int(budget)
    count = re.search(r"at least (\d+) creators", low)
    if count:
        new["min_creators"] = int(count.group(1))
    avoiding = re.search(r"\b(no|avoid|exclude|don't|do not|without)\b", low)
    words = set(new.get("avoid", []))
    words |= {w for w in AVOID if avoiding and w in low}
    words |= {str(w).lower() for w in parsed.get("avoid") or [] if str(w).lower() in low}
    shooter = bool(avoiding and re.search(r"shoot|violen", low))
    new["exclude_shooters"] = new.get("exclude_shooters", False) or shooter
    drop = set(new.get("exclude_creators", [])) | set(parsed.get("exclude_creators") or [])
    drop |= set(re.findall(r"(?:remove|exclude|drop|without)\s+['\"]([^'\"]+)['\"]", text, re.I))
    if re.search(r"\b(remove|exclude|drop|without)\b", low):
        drop |= {n for n in names if n.lower() in low}
    if re.search(r"\b(allow|include|reset)\b", low):
        words, new["exclude_shooters"] = set(), False
        drop = {n for n in drop if n.lower() not in low}
    new["avoid"], new["exclude_creators"] = sorted(words), sorted(drop)
    goal = re.search(r"goal\s*[:\-]\s*([^.\n]+)|\b(launch awareness|repeat purchase|first-time buyers)\b", text, re.I)
    if goal:
        new["goal"] = (goal.group(1) or goal.group(2)).strip()
    focus = re.search(r"(?:focus on|only|topics?\s*[:\-])\s*([^.\n]+)", low)
    if focus:
        wanted = [t for t in TOPICS if t.split()[0][:4] in focus.group(1)]
        if wanted:
            new["topics"] = wanted
    if re.search(r"any topic|all topics", low):
        new["topics"] = []
    if re.search(r"sunscreen|snack|protein|skincare|beauty|fitness|cooking", low):
        new["warning"] = "This data covers gaming and technology creators only."
    return new


class Planner:
    def __init__(self, date="2026-10-02"):
        began = time.time()
        self.date = pd.Timestamp(date)
        self.posts, self.creators = load()
        saved = joblib.load("models/intel.joblib")
        self.base = candidates(self.posts, self.creators, self.date, saved)
        past = self.posts[self.posts.published_at < self.date]
        shooter = past.title.fillna("").str.contains(
            r"valorant|bgmi|pubg|free ?fire|call of duty|\bcod\b|warzone|gta|sniper", case=False)
        self.shooter_share = shooter.groupby(past.channel_id).mean()
        self.settings = {"budget": 1_000_000, "exclude_creators": [], "exclude_shooters": False, "avoid": []}
        self.decisions = []
        self.settle()
        self.make()
        self.total_seconds = time.time() - began    # agents, LLM and optimiser

    def settle(self):
        """Conflict: the planner wants a creator that the auditor doubts."""
        wanted = optimise(self.base, self.settings["budget"], use_auditor=False)
        cases = self.base[(wanted > 0) & (self.base.trust != "high")]
        for channel, row in cases.iterrows():
            rule = {"medium": "limit", "low": "exclude"}[row.trust]
            facts = (f"Creator: {row.channel_title}. Auditor trust: {row.trust} ({row.reason}). "
                     f"Expected views per post: {row.expected:,.0f}; low: {row.low:,.0f}; "
                     f"high: {row.high:,.0f}. Share of recent posts on rising topics: "
                     f"{row.trend_share:.2f}.")
            answer = as_json(ask_llm(
                "Three agents disagree about a creator. Reply JSON only: "
                "{\"action\": \"keep\"|\"limit\"|\"exclude\", \"why\": one sentence without numbers}. "
                "keep = up to 3 posts, limit = 1 post.", facts)) or {}
            strict = ["keep", "limit", "exclude"]
            said = answer.get("action") if answer.get("action") in strict else rule
            action = max(said, rule, key=strict.index)     # never looser than the auditor
            self.base.loc[channel, "trust"] = {"keep": "high", "limit": "medium", "exclude": "low"}[action]
            self.decisions.append({
                "creator": row.channel_title, "auditor": f"{row.trust}: {row.reason}",
                "planner_wanted_posts": int(wanted[channel]), "decision": action,
                "why": answer.get("why", "fixed rule: medium trust = 1 post, low trust = none"),
                "decided_by": "LLM" if answer else "rule"})
        pd.DataFrame(self.decisions).to_csv("reports/disagreements.csv", index=False)

    def allowed(self):
        table = self.base
        if self.settings.get("max_followers"):
            table = table[table.subscriber_count <= self.settings["max_followers"]]
        past = self.posts[self.posts.published_at < self.date].groupby("channel_id").tail(40)
        for word in self.settings.get("avoid", []):
            hit = past.title.fillna("").str.contains(AVOID.get(word, re.escape(word)), case=False)
            share = hit.groupby(past.channel_id).mean()
            table = table[share.reindex(table.index).fillna(0) <= 0.05]
        if self.settings.get("topics"):
            pattern = "|".join(TOPICS[t] for t in self.settings["topics"])
            share = past.title.fillna("").str.contains(pattern, case=False).groupby(past.channel_id).mean()
            table = table[share.reindex(table.index).fillna(0) >= 0.2]
        if self.settings["exclude_creators"]:
            names = [n.lower() for n in self.settings["exclude_creators"]]
            table = table[~table.channel_title.str.lower().isin(names)]
        if self.settings["exclude_shooters"]:
            table = table[self.shooter_share.reindex(table.index).fillna(0) < 0.3]
        return table

    def make(self):
        started = time.time()
        table = self.allowed()
        bought = optimise(table, self.settings["budget"], limits=self.limits())
        self.plan = describe(table, bought)
        self.seconds = time.time() - started
        self.plan.to_csv("reports/plan.csv")
        return self.plan

    def summary(self):
        p = self.plan
        lines = [f"Plan for Rs {self.settings['budget']:,}: {len(p)} creators, "
                 f"spend Rs {int(p.amount.sum()):,}."]
        for r in p.itertuples():
            lines.append(f"- {r.channel_title}: {r.posts} post(s), Rs {int(r.amount):,}; views per post "
                         f"{r.expected_per_post:,} (low {r.low_per_post:,}, high {r.high_per_post:,}); "
                         f"trust {r.trust}: {r.reason}.")
        return "\n".join(lines)

    def why(self, name):
        """Facts about one creator, chosen or not."""
        match = self.creators[self.creators.channel_title.str.lower().str.contains(name.lower(), regex=False)]
        if match.empty:
            return f"No creator called {name} in the data."
        channel, title = match.index[0], match.channel_title.iloc[0]
        if channel not in self.base.index:
            return (f"{title} is not eligible: it either does not fit the gaming and tech brief "
                    "or did not post enough in the previous four weeks.")
        r = self.base.loc[channel]
        cap = 0.35 * self.settings["budget"]
        if r.price_per_post > cap:
            return (f"{title} was not chosen: one post costs Rs {int(r.price_per_post):,}, more than "
                    f"the Rs {int(cap):,} limit per creator (35% of the budget).")
        status = "is in the plan" if title in set(self.plan.channel_title) else "was not chosen"
        reason = (f"auditor trust is {r.trust} ({r.reason})" if r.trust != "high"
                  else "the optimiser compared expected views, risk and price under the limits")
        return (f"{title} {status}; {reason}. Price per post Rs {int(r.price_per_post):,}. "
                f"Median of recent posts {r.recent_median:,.0f} views. "
                f"Chance of publishing at least one post in 28 days {r.chance[0]:.0%}. "
                f"Expected views per post {r.expected:,.0f} (low {r.low:,.0f}, high {r.high:,.0f}).")

    def limits(self):
        return {"min_creators": max(4, self.settings.get("min_creators", 4))}

    def reason_left_out(self, channel, row):
        if row.price_per_post > 0.35 * self.settings["budget"]:
            return "one post is above the 35% per-creator limit"
        if channel not in self.allowed().index:
            return "removed by your brief or instructions"
        if row.trust != "high":
            return f"auditor trust {row.trust}: {row.reason}"
        return "other choices gave more risk-adjusted views within the limits"

    def rejected(self, n=5):
        """Strongest eligible creators left out, with the real reason."""
        left = self.base[~self.base.channel_title.isin(self.plan.channel_title)]
        left = left.loc[(left.expected / left.price_per_post).sort_values(ascending=False).head(n).index]
        return pd.DataFrame([{"creator": r.channel_title, "price": int(r.price_per_post),
                              "expected views": int(r.expected), "why not": self.reason_left_out(c, r)}
                             for c, r in left.iterrows()])

    def risk_example(self):
        """Two same-price creators with similar expected views but different risk."""
        best = None
        for _, g in self.allowed().groupby("price_per_post"):
            g = g.sort_values("expected")
            for (_, x), (_, y) in zip(g.iterrows(), g.iloc[1:].iterrows()):
                if y.expected <= 1.1 * x.expected:
                    gap = abs(x.low - y.low) / max(x.expected, 1)
                    if best is None or gap > best[0]:
                        best = (gap, x, y)
        if best is None:
            return "No close pair among the candidates."
        safe, risky = sorted(best[1:], key=lambda r: -r.low)
        chosen = set(self.plan.channel_title)
        return "\n".join(
            f"{label}: {r.channel_title}, expected {r.expected:,.0f}, low {r.low:,.0f}, high "
            f"{r.high:,.0f} ({'in the plan' if r.channel_title in chosen else 'not in the plan'})"
            for label, r in (("Safer", safe), ("Riskier", risky)))

    def what_would_change(self):
        """Re-solve with one thing changed at a time and report the difference."""
        if self.plan.empty:
            return "No plan."
        table, budget = self.allowed(), self.settings["budget"]
        now = set(self.plan.channel_title)

        def diff(label, t, money):
            try:
                other = describe(t, optimise(t, money, limits=self.limits()))
            except ValueError:
                return f"{label}: no plan satisfies the limits."
            new = set(other.channel_title)
            return (f"{label}: adds {', '.join(sorted(new - now)) or 'nobody'}; "
                    f"drops {', '.join(sorted(now - new)) or 'nobody'}.")

        top = self.plan.channel_title.iloc[0]
        lines = [diff(f"If {top} is unavailable", table[table.channel_title != top], budget)]
        for share in (0.6, 1.5):
            money = int(budget * share)
            lines.append(diff(f"If the budget is Rs {money:,}", table, money))
        doubted = table[(table.channel_title.isin(now)) & (table.trust == "high")]
        if len(doubted):
            name = doubted.channel_title.iloc[0]
            lines.append(diff(f"If the auditor started to doubt {name}",
                              table[table.channel_title != name], budget))
        return "\n".join(lines)

    def chat(self, message):
        low = message.lower()
        names = list(self.creators.channel_title.dropna())
        if re.search(r"reject|left out", low) and not any(n.lower() in low for n in names):
            return safe_reply(message, self.rejected().to_string(index=False))
        if re.search(r"what would change|unavailable|refuses", low):
            return safe_reply(message, self.what_would_change())
        if re.search(r"\bwhy\b", low):
            found = [n for n in names if n.lower() in low]
            if not found:
                return "Which creator? Type the name as it appears in the data."
            return safe_reply(message, self.why(max(found, key=len)))
        new = read_brief(message, self.settings, names)
        warning = new.pop("warning", "")
        if new == self.settings:
            return warning or "I did not change anything. Try 'cut budget to 6 lakh' or 'remove <creator>'."
        old, before = self.settings, set(self.plan.channel_title)
        total_before = int((self.plan.posts * self.plan.expected_per_post).sum())
        started = time.time()
        self.settings = new
        try:
            self.make()
        except ValueError as error:
            self.settings = old
            return f"{error} Your previous plan is unchanged."
        after = set(self.plan.channel_title)
        total_after = int((self.plan.posts * self.plan.expected_per_post).sum())
        self.seconds = time.time() - started
        warning += (f"\nSum of expected views: {total_before:,} before, {total_after:,} now."
                    + (f" Goal: {new['goal']}." if new.get("goal") else ""))
        return (f"{warning}\nAdded: {', '.join(sorted(after - before)) or 'none'}. "
                f"Removed: {', '.join(sorted(before - after)) or 'none'}.\n{self.summary()}")
