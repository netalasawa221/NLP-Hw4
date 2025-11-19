import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


# def custom_transform(example):
#     ################################
#     ##### YOUR CODE BEGINGS HERE ###

#     # Design and implement the transformation as mentioned in pdf
#     # You are free to implement any transformation but the comments at the top roughly describe
#     # how you could implement two of them --- synonym replacement and typos.

#     # You should update example["text"] using your transformation

#     raise NotImplementedError

#     ##### YOUR CODE ENDS HERE ######

#     return example




# def custom_transform(example):
#     """
#     OOD transformation: introduce small, realistic keyboard-neighbor typos.
#     ~28% of words get 1–2 tiny edits (substitute/insert/delete/swap).
#     Keeps punctuation/spacing and preserves the original label.
#     """
#     import random, re

#     # --- knobs (tweak to change strength) ---
#     WORD_EDIT_PROB = 0.35
#     OPS_PER_EDIT = (2, 3) # number of operations per edit

#     # QWERTY neighbor map (lowercase); case is preserved on substitution
#     NEIGHBORS = {
#         'a':'qwsz', 'b':'vghn', 'c':'xdfv', 'd':'erfcxs', 'e':'wsdr', 'f':'rtgdvc',
#         'g':'tyfhbv', 'h':'yugjnb', 'i':'uokj', 'j':'uikmhn', 'k':'iolmj', 'l':'opk',
#         'm':'njk', 'n':'bhjm', 'o':'ipkl', 'p':'ol', 'q':'wa', 'r':'tfdwe', 's':'wedxaz',
#         't':'yrfg', 'u':'yihj', 'v':'cfgb', 'w':'qase', 'x':'zsdc', 'y':'tugh', 'z':'asx',
#         '0':'9', '1':'2q', '2':'13w', '3':'24e', '4':'35r', '5':'46t', '6':'57y', '7':'68u',
#         '8':'79i', '9':'80o'
#     }

#     ALNUM_WORD = re.compile(r"\w+")
#     TOKENS = re.compile(r"\w+|\W+", re.UNICODE)

#     def match_case(src, repl):
#         return repl.upper() if src.isupper() else repl

#     def neighbor_sub(ch):
#         base = ch.lower()
#         if base in NEIGHBORS and NEIGHBORS[base]:
#             return match_case(ch, random.choice(NEIGHBORS[base]))
#         return ch

#     def one_typo(chars):
#         if not chars:
#             return chars
#         op = random.choice(("sub","del","ins","swap"))

#         if op == "sub":
#             idxs = [i for i,c in enumerate(chars) if c.isalnum()]
#             if idxs:
#                 i = random.choice(idxs)
#                 chars[i] = neighbor_sub(chars[i])
#             return chars

#         if op == "del":
#             idxs = [i for i,c in enumerate(chars) if c.isalnum()]
#             if idxs:
#                 i = random.choice(idxs)
#                 del chars[i]
#             return chars

#         if op == "ins":
#             # insert a neighbor of a random alnum char
#             base_chars = [c for c in chars if c.isalnum()]
#             base = random.choice(base_chars).lower() if base_chars else 'a'
#             ins = neighbor_sub(base)
#             pos = random.randint(0, len(chars))
#             chars.insert(pos, ins)
#             return chars

#         if op == "swap":
#             # swap two adjacent alnum chars (try a few times)
#             for _ in range(5):
#                 if len(chars) < 2: break
#                 i = random.randint(0, len(chars)-2)
#                 if chars[i].isalnum() and chars[i+1].isalnum():
#                     chars[i], chars[i+1] = chars[i+1], chars[i]
#                     break
#             return chars

#         return chars

#     def edit_word(w):
#         # avoid short words and URLs/emails
#         if len(w) < 3 or "http" in w or "www." in w or "@" in w:
#             return w
#         n_ops = random.randint(OPS_PER_EDIT[0], OPS_PER_EDIT[1])
#         chars = list(w)
#         for _ in range(n_ops):
#             chars = one_typo(chars)
#         return "".join(chars)

#     def should_edit(w):
#         return bool(ALNUM_WORD.search(w)) and (random.random() < WORD_EDIT_PROB)

#     text = example["text"]
#     parts = TOKENS.findall(text)
#     out_parts = []
#     for tok in parts:
#         if tok and tok[0].isalnum() and should_edit(tok):
#             out_parts.append(edit_word(tok))
#         else:
#             out_parts.append(tok)

#     example["text"] = "".join(out_parts)
#     return example




def custom_transform(example):
    """
    Stronger OOD transform (still reasonable + label-preserving):
      1) Light WordNet synonym replacement (~12% of tokens)
      2) Keyboard-neighbor typos (~30% of words, 2 ops)
      3) Small stopword dropout (~15% of stopwords)
      4) Tiny punctuation/casing noise (occasional lowercasing + 1 punct tweak)
    Skips URLs/emails/numbers; preserves spacing. Dial knobs to target ≥4-pt drop.
    """
    import random, re
    from nltk.corpus import wordnet as _wn
    from nltk.tokenize import word_tokenize as _wtok
    from nltk.tokenize.treebank import TreebankWordDetokenizer as _Detok

    # ---------------- knobs ----------------
    SYN_REPL_PROB      = 0.12   # word-level prob for synonym replacement
    WORD_EDIT_PROB     = 0.30   # word-level prob for typo edits
    OPS_PER_EDIT       = (2, 2) # 2 char ops per edited word
    STOPWORD_DROP_PROB = 0.15   # prob to drop a stopword
    LOWERCASE_PROB     = 0.10   # prob to lowercase a token
    PUNCT_NOISE_PROB   = 0.10   # chance to tweak punctuation once per sentence

    # stopword list (small, safe set)
    STOPWORDS = set("""
        a an the is am are was were be been being to of in on at for with from by as and or but if then so
        this that these those it its it's i you he she we they them him her us our your their my me do does did
    """.split())

    # ---------- 1) synonym replacement ----------
    def _first_synonym(w):
        # simple, safe synonym (avoid multiword lemmas when possible)
        synsets = _wn.synsets(w)
        for s in synsets:
            for l in s.lemmas():
                cand = l.name().replace('_', ' ')
                if cand.lower() != w.lower() and cand.isascii():
                    return cand
        return None

    def _tokenize(text):
        try:
            return _wtok(text)
        except LookupError:
            # fallback if punkt isn’t downloaded
            return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)

    def _synonym_replace_text(text, prob=SYN_REPL_PROB):
        toks = _tokenize(text)
        out = []
        for t in toks:
            # skip urls/emails/numbers/short/punct
            if any(x in t for x in ("http", "www.", "@")) or len(t) < 3 or not any(c.isalpha() for c in t):
                out.append(t); continue
            if random.random() < prob:
                syn = _first_synonym(t.lower())
                if syn:
                    syn = syn.title() if t.istitle() else syn
                    out.append(syn)
                    continue
            out.append(t)
        return _Detok().detokenize(out)

    # ---------- 2) keyboard-typo noise ----------
    NEIGHBORS = {
        'a':'qwsz','b':'vghn','c':'xdfv','d':'erfcxs','e':'wsdr','f':'rtgdvc',
        'g':'tyfhbv','h':'yugjnb','i':'uokj','j':'uikmhn','k':'iolmj','l':'opk',
        'm':'njk','n':'bhjm','o':'ipkl','p':'ol','q':'wa','r':'tfdwe','s':'wedxaz',
        't':'yrfg','u':'yihj','v':'cfgb','w':'qase','x':'zsdc','y':'tugh','z':'asx',
        '0':'9','1':'2q','2':'13w','3':'24e','4':'35r','5':'46t','6':'57y','7':'68u','8':'79i','9':'80o'
    }
    ALNUM = re.compile(r"\w+")
    TOKS  = re.compile(r"\w+|\W+", re.UNICODE)

    def _match_case(src, repl): return repl.upper() if src.isupper() else repl
    def _neighbor_sub(ch):
        b = ch.lower()
        if b in NEIGHBORS and NEIGHBORS[b]:
            return _match_case(ch, random.choice(NEIGHBORS[b]))
        return ch

    def _one_typo(chars):
        if not chars: return chars
        op = random.choice(("sub","del","ins","swap"))
        if op == "sub":
            idxs = [i for i,c in enumerate(chars) if c.isalnum()]
            if idxs:
                i = random.choice(idxs); chars[i] = _neighbor_sub(chars[i]); return chars
        if op == "del":
            idxs = [i for i,c in enumerate(chars) if c.isalnum()]
            if idxs:
                i = random.choice(idxs); del chars[i]; return chars
        if op == "ins":
            base_chars = [c for c in chars if c.isalnum()]
            base = random.choice(base_chars).lower() if base_chars else 'a'
            ins  = _neighbor_sub(base)
            pos  = random.randint(0, len(chars))
            chars.insert(pos, ins); return chars
        if op == "swap":
            for _ in range(5):
                if len(chars) < 2: break
                i = random.randint(0, len(chars)-2)
                if chars[i].isalnum() and chars[i+1].isalnum():
                    chars[i], chars[i+1] = chars[i+1], chars[i]; break
        return chars

    def _edit_word(w, ops=OPS_PER_EDIT):
        if len(w) < 3 or "http" in w or "www." in w or "@" in w: return w
        n_ops = random.randint(ops[0], ops[1])
        chars = list(w)
        for _ in range(n_ops): chars = _one_typo(chars)
        return "".join(chars)

    def _apply_keyboard_typos(text, word_prob=WORD_EDIT_PROB, ops=OPS_PER_EDIT):
        parts = TOKS.findall(text)
        out = []
        for tok in parts:
            if tok and tok[0].isalnum() and (random.random() < word_prob) and ALNUM.search(tok):
                out.append(_edit_word(tok, ops))
            else:
                out.append(tok)
        return "".join(out)

    # ---------- 3) stopword dropout ----------
    def _drop_stopwords(text, prob=STOPWORD_DROP_PROB):
        toks = _tokenize(text)
        out = []
        for t in toks:
            raw = t.lower()
            if raw in STOPWORDS and random.random() < prob:
                continue
            out.append(t)
        return _Detok().detokenize(out)

    # ---------- 4) light punctuation/casing noise ----------
    PUNCTS = [".", ",", "!", "?", ";", ":"]
    def _punct_and_case(text):
        toks = TOKS.findall(text)
        # lowercasing a few tokens
        for i, tok in enumerate(toks):
            if tok and tok[0].isalpha() and random.random() < LOWERCASE_PROB:
                toks[i] = tok.lower()
        # tweak one punctuation mark per sentence/chunk (at most)
        if random.random() < PUNCT_NOISE_PROB:
            idxs = [i for i,t in enumerate(toks) if t in PUNCTS]
            if idxs:
                i = random.choice(idxs)
                action = random.choice(("drop","dup"))
                if action == "drop":
                    toks[i] = ""
                else:  # duplicate
                    toks[i] = toks[i] * 2
        return "".join(toks)

    # ---------- compose ----------
    text = example["text"]
    # order: synonyms → stopword drop → casing/punct → typos
    text = _synonym_replace_text(text, prob=SYN_REPL_PROB)
    text = _drop_stopwords(text, prob=STOPWORD_DROP_PROB)
    text = _punct_and_case(text)
    text = _apply_keyboard_typos(text, word_prob=WORD_EDIT_PROB, ops=OPS_PER_EDIT)

    example["text"] = text
    return example
