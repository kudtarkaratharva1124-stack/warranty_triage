"""Small text helpers used by several agents."""
import re

STOP_WORDS = {"a", "an", "the", "is", "are", "was", "were", "and", "or", "of", "in", "on", "at", "to",
              "from", "with", "when", "while", "has", "have", "had", "it", "be", "been", "customer",
              "reports", "reported", "found", "vehicle", "during", "after", "there", "this", "that"}


def words(text):
    """Lower case words without filler words. A trailing 's' is removed."""
    found = re.findall(r"[a-z0-9]+", str(text).lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found if w not in STOP_WORDS]


def text_matches(new_text, old_text, needed=0.5):
    """True if at least half of the words in the shorter text appear in the other one."""
    a, b = set(words(new_text)), set(words(old_text))
    if not a or not b:
        return False
    shared = len(a & b)
    return shared >= 2 and shared / min(len(a), len(b)) >= needed


def split_codes(text):
    """'P0299;P0234' -> {'P0299', 'P0234'}"""
    return {c.strip().upper() for c in re.split(r"[;,\s]+", str(text)) if c.strip()}
