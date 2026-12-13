#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Write tests/fixtures/requests.json: eight text-only SystemOne request bodies.

Pure Python, no model files needed. Usage: make_fixtures.py [--out DIR]
"""
from __future__ import annotations

import sys

from common import dump_json, out_dir

MODEL = "Cloudflare/clef-2"


def long_state() -> str:
    """About 1500 tokens of plain text from a fixed linear congruential generator."""
    subjects = ["The billing service", "The checkout worker", "Our edge cache", "The support queue",
                "A nightly export job", "The search index", "The mobile client", "The payments gateway",
                "An internal dashboard", "The notification relay"]
    events = ["reported elevated error rates", "slowed down after the deploy", "stopped accepting new requests",
              "recovered without intervention", "retried every failed batch", "lost its connection to the database",
              "was restarted by the on-call engineer", "served stale responses for several minutes",
              "returned timeouts to a small share of customers", "showed no anomaly in the metrics"]
    details = ["Customers in two regions were affected.", "No data was lost.", "The rollback finished quickly.",
               "A follow-up ticket was opened.", "The root cause is still under review.",
               "Latency returned to normal soon after.", "Several orders had to be replayed by hand.",
               "The status page was updated twice.", "An alert fired late because of a misconfigured threshold.",
               "The team agreed to add a regression test."]
    state = 2026
    parts = []
    for paragraph in range(1, 17):
        sentences = [f"Incident note {paragraph}."]
        for _ in range(4):
            state = (state * 1103515245 + 12345) % (2 ** 31)
            subject = subjects[(state >> 8) % len(subjects)]
            state = (state * 1103515245 + 12345) % (2 ** 31)
            event = events[(state >> 8) % len(events)]
            state = (state * 1103515245 + 12345) % (2 ** 31)
            detail = details[(state >> 8) % len(details)]
            sentences.append(f"{subject} {event}. {detail}")
        parts.append(" ".join(sentences))
    return "\n\n".join(parts)


def requests() -> list[dict]:
    out = []
    # 1: README invoice record (choice + noul).
    out.append({
        "id": "readme-invoice", "model": MODEL,
        "state": {"invoice": {"vendor": "Acme", "total": 1250.0, "currency": "USD", "status": "overdue"}},
        "questions": {
            "status": {"type": "choice", "instructions": "What is the invoice status?",
                       "criteria": {"paid": "Invoice is paid.", "overdue": "Invoice is past due.", "draft": "Not sent."}},
            "large": {"type": "noul", "instructions": "Is the total above 1000 USD?"},
        },
    })
    # 2: README checkout message (choice + score + noul).
    out.append({
        "id": "readme-checkout", "model": MODEL,
        "state": "Our checkout started returning errors and orders are blocked.",
        "questions": {
            "department": {"type": "choice", "instructions": "Which team should handle the message?",
                           "criteria": {"billing": "Payments or invoices", "technical": "Bugs or outages"}},
            "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today"]},
            "outage": {"type": "noul", "instructions": "Is a service down?"},
        },
    })
    # 3: noul with custom true/false criteria.
    out.append({
        "id": "noul-custom", "model": MODEL,
        "state": "Ticket 4411: the customer asks for a refund of the annual plan after twelve days.",
        "questions": {
            "refundable": {"type": "noul", "instructions": "Is the refund within policy?",
                           "criteria": {"true": "The request is inside the 14 day refund window.",
                                        "false": "The request is outside the 14 day refund window."}},
        },
    })
    # 4: choice with 12 options, non-ASCII ids and descriptions.
    out.append({
        "id": "choice-unicode-12", "model": MODEL,
        "state": {"message": "Bonjour, je voudrais changer la langue de mon compte en japonais.", "from": "client"},
        "questions": {
            "langue": {"type": "choice", "instructions": "Quelle langue le client demande-t-il ?",
                       "criteria": {
                           "français": "Le français, parlé en France et au Canada.",
                           "日本語": "日本語。日本で使われる言語。",
                           "español": "Español, hablado en España y América.",
                           "deutsch": "Deutsch, gesprochen in Deutschland und Österreich.",
                           "中文": "中文，普通话或粤语。",
                           "العربية": "اللغة العربية الفصحى.",
                           "русский": "Русский язык.",
                           "português": "Português do Brasil ou de Portugal.",
                           "한국어": "한국어, 대한민국의 언어.",
                           "italiano": "Italiano, parlato in Italia.",
                           "ελληνικά": "Η ελληνική γλώσσα.",
                           "english": "English, the default language."}},
        },
    })
    # 5: score with 5 levels.
    out.append({
        "id": "score-5", "model": MODEL,
        "state": "The package arrived two days late and the box was dented, but the item itself works well.",
        "questions": {
            "satisfaction": {"type": "score", "instructions": "How satisfied is the customer?",
                             "criteria": ["Very unhappy", "Unhappy", "Neutral", "Happy", "Very happy"]},
        },
    })
    # 6: nested JSON state, ints, floats, booleans, null, unsorted keys.
    out.append({
        "id": "nested-json", "model": MODEL,
        "state": {
            "zeta": {"retries": 3, "ratio": 0.1, "tiny": 1e-07, "big": 12345678901, "neg": -2.5, "whole": 3.0},
            "alpha": [True, False, None, {"y": 2, "x": 1, "é": "ü"}, [1, 2.0, "three"]],
            "mid": {"enabled": False, "note": None, "count": 0, "path": "a/b \"quoted\" \\ end"},
            "beta": "text",
        },
        "questions": {
            "healthy": {"type": "noul", "instructions": "Does the state describe a healthy system?"},
            "tier": {"type": "choice", "instructions": "Which tier does this configuration belong to?",
                     "criteria": {"gold": "High volume", "silver": "Medium volume", "bronze": "Low volume"}},
        },
    })
    # 7: ten mixed questions, some without or with empty instructions.
    q = {
        "q_noul_plain": {"type": "noul", "instructions": "Is the message written in English?"},
        "q_noul_missing": {"type": "noul"},
        "q_noul_empty": {"type": "noul", "instructions": ""},
        "q_choice": {"type": "choice", "instructions": "Which topic?",
                     "criteria": {"sales": "Buying", "support": "Help", "other": "Anything else"}},
        "q_choice_missing": {"type": "choice",
                             "criteria": {"yes": "Affirmative", "no": "Negative"}},
        "q_choice_empty": {"type": "choice", "instructions": "",
                           "criteria": {"b": "Second letter", "a": "First letter", "c": "Third letter"}},
        "q_score": {"type": "score", "instructions": "How polite is the tone?",
                    "criteria": ["Rude", "Curt", "Neutral", "Polite"]},
        "q_score_missing": {"type": "score", "criteria": ["Low", "High"]},
        "q_noul_custom": {"type": "noul", "instructions": "Does it mention a deadline?",
                          "criteria": {"true": "A deadline is mentioned.", "false": "No deadline."}},
        "q_noul_partial": {"type": "noul", "instructions": "Is a person named?",
                           "criteria": {"true": "A person is named."}},
    }
    out.append({
        "id": "mixed-ten", "model": MODEL,
        "state": "Hi team, could you send the revised quote to Maria before Friday? Thanks a lot.",
        "questions": q,
    })
    # 8: long plain-text state, about 1500 tokens.
    out.append({
        "id": "long-text", "model": MODEL,
        "state": long_state(),
        "questions": {
            "severity": {"type": "score", "instructions": "How severe is the overall situation?",
                         "criteria": ["Minor", "Moderate", "Serious", "Critical"]},
            "data_loss": {"type": "noul", "instructions": "Was customer data lost?"},
            "owner": {"type": "choice", "instructions": "Which team owns the follow-up?",
                      "criteria": {"platform": "Infrastructure and deploys", "payments": "Billing and checkout",
                                   "support": "Customer support"}},
        },
    })
    return out


def main() -> None:
    out = out_dir(sys.argv)
    dump_json(out / "requests.json", requests())
    print("wrote", out / "requests.json")


if __name__ == "__main__":
    main()
