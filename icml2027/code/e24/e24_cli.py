"""E24 launcher: gridkit.cli with one fallback for LLaVA (SentencePiece). vis_head.vrh.get_query_token_indices matches the query's own
tokenization exactly; in the LLaVA prompt the first query word follows a newline and is tokenized without the word-start marker, so
the exact match fails on the first token. Fallback (only when the exact match fails): match the query without its first token and
accept the preceding prompt token if it decodes to the same first word. Everything else is gridkit unchanged.
Usage: python e24_cli.py <gridkit.cli arguments>"""
import sys
import vis_head.vrh as VRH

_orig = VRH.get_query_token_indices


def robust(inputs, processor, query, query_type="input", family=None):
    try:
        return _orig(inputs, processor, query, query_type, family)
    except ValueError:
        tok = processor.tokenizer; q = tok.encode(query, add_special_tokens=False); full = inputs["input_ids"][0].tolist(); rest = q[1:]
        first = tok.decode(q[:1]).strip()
        for s in range(1, len(full) - len(rest) + 1):
            if full[s:s + len(rest)] == rest and tok.decode([full[s - 1]]).strip() == first:
                return list(range(s - 1, s + len(rest)))
        raise


VRH.get_query_token_indices = robust
from gridkit import cli  # noqa: E402
sys.argv = ["gridkit.cli"] + sys.argv[1:]
cli.main()
