"""Paper alias detection: map mentions like "DDPM", "the PANet paper" or a title to paper ids.

Aliases per paper come from (a) the title prefix before ':' ("PANet: ..." -> PANet), (b) title
initials ("Denoising Diffusion Probabilistic Models" -> DDPM), (c) parenthesised acronyms in the
paper's first chunks that the paper uses far more than any other paper (e.g. "(HSNet)"), and
(d) optional curated ``aliases`` in corpus.yaml. Mentioned papers are *boosted* in retrieval, not
hard-filtered, so a wrong alias can only add candidates, never remove the right ones.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from scholarlens.ingest.schema import Unit

_STOP = {
    "a",
    "an",
    "the",
    "of",
    "for",
    "with",
    "and",
    "via",
    "using",
    "to",
    "in",
    "on",
    "by",
    "is",
    "all",
    "you",
    "need",
    "from",
    "at",
    "as",
    "towards",
}
_PAREN_RE = re.compile(r"\(([A-Z][A-Za-z0-9-]*[A-Z0-9][A-Za-z0-9-]*)\)")
_GENERIC = {
    "FID",
    "IS",
    "CNN",
    "GAN",
    "GANs",
    "VAE",
    "MLP",
    "SDE",
    "ODE",
    "IoU",
    "mIoU",
    "NLL",
    "ELBO",
    "KL",
    "GPU",
    "TPU",
    "MSE",
    "FSS",
    "SOTA",
    "CLIP",
    "NFE",
    "UNet",
    "U-Net",
    "ViT",
    "DM",
    "DMs",
    "AR",
    "ImageNet",
    "COCO",
    "PASCAL",
    "LSUN",
    "FFHQ",
    "CIFAR",
    "RGB",
    "AI",
    "ML",
    "BERT",
    "T5",
    "ResNet",
    "VGG",
    "MAE",
    "EMA",
    "ADE",
    "LPIPS",
    "PSNR",
    "SSIM",
    "CE",
    "BCE",
    "SGD",
    "Adam",
    "LLM",
    "FCN",
    "DNN",
    "VFM",
    "DPM",
    "CNF",
    "VLB",
    "MLE",
    "OSS",
    "SA-1B",
}


def title_initials(title: str) -> str | None:
    head = title.split(":")[0] if ":" in title and len(title.split(":")[0].split()) > 3 else title
    words = [w for w in re.split(r"[\s/]+", head) if w and w.lower() not in _STOP]
    initials = "".join(w[0].upper() for w in words if w[0].isalpha())
    return initials if 3 <= len(initials) <= 6 else None


def title_prefix(title: str) -> str | None:
    if ":" not in title:
        return None
    prefix = title.split(":")[0].strip()
    return prefix if 1 <= len(prefix.split()) <= 3 and len(prefix) >= 3 else None


def build_aliases(units: list[Unit], curated: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
    by_paper: dict[str, list[Unit]] = defaultdict(list)
    for u in units:
        by_paper[u.paper_id].append(u)
    aliases: dict[str, set[str]] = defaultdict(set)
    for pid, us in by_paper.items():
        title = us[0].title
        aliases[pid].add(title)
        if p := title_prefix(title):
            aliases[pid].add(p)
        if i := title_initials(title):
            aliases[pid].add(i)

    # parenthesised acronyms in early text, kept if this paper dominates their usage
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for pid, us in by_paper.items():
        joined = " ".join(u.text for u in us if u.modality == "text")
        for tok in set(re.findall(r"\b[A-Z][A-Za-z0-9-]*[A-Z][A-Za-z0-9-]*\b", joined)):
            counts[tok.removesuffix("s") if tok.endswith("s") else tok][pid] += len(
                re.findall(rf"\b{re.escape(tok)}\b", joined)
            )
    for pid, us in by_paper.items():
        early = " ".join(
            u.text for u in sorted((u for u in us if u.modality == "text"), key=lambda u: u.page)[:4]
        )
        for acr in set(_PAREN_RE.findall(early)):
            if re.fullmatch(r"[A-Z][A-Za-z0-9-]*[A-Z]s", acr):
                acr = acr[:-1]  # plural acronym: LDMs -> LDM
            if acr in _GENERIC or len(acr) < 3:
                continue
            c = counts[acr].most_common(2)
            if c and c[0][0] == pid and c[0][1] >= 3 and (len(c) == 1 or c[0][1] >= 2 * c[1][1]):
                aliases[pid].add(acr)
    for pid, extra in (curated or {}).items():
        aliases[pid].update(extra)
    return {pid: sorted(a) for pid, a in aliases.items()}


class AliasMatcher:
    def __init__(self, aliases: dict[str, list[str]]) -> None:
        self.patterns: list[tuple[re.Pattern[str], str]] = []
        for pid, names in aliases.items():
            for name in names:
                acronymish = len(name.split()) == 1 and sum(ch.isupper() for ch in name) >= 2
                flags = 0 if acronymish else re.I
                self.patterns.append((re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])", flags), pid))
            self.patterns.append((re.compile(rf"\b{re.escape(pid)}\b"), pid))

    def match(self, query: str) -> list[str]:
        found: list[str] = []
        for pat, pid in self.patterns:
            if pid not in found and pat.search(query):
                found.append(pid)
        return found
