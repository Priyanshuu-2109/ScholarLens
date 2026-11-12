from scholarlens.ingest.chunking import chunk_section, figure_units, split_sentences, text_units
from scholarlens.ingest.parser import find_mentions
from scholarlens.ingest.schema import Block, ParsedPaper


def _para(i: int, text: str, section: str = "1 Intro", page: int = 1) -> Block:
    return Block(
        id=f"p:b{i}",
        paper_id="p",
        type="paragraph",
        page=page,
        section=section,
        text=text,
        refs=find_mentions(text),
    )


def _words(n: int, tag: str) -> str:
    return " ".join(f"{tag}{i}." if i % 12 == 11 else f"{tag}{i}" for i in range(n))


def test_find_mentions_variants():
    assert find_mentions("as shown in Fig. 3 and Table 2") == ["Fig.3", "Table 2"]
    assert find_mentions("see Figures 4 and 5") == ["Fig.4", "Fig.5"]
    assert find_mentions("Figs. 2-4 show") == ["Fig.2", "Fig.3", "Fig.4"]
    assert find_mentions("Tab. 1, 3") == ["Table 1", "Table 3"]
    assert find_mentions("no references here") == []


def test_split_sentences():
    assert split_sentences("A b. C d? (E) f. [1] g.") == ["A b.", "C d?", "(E) f.", "[1] g."]


def test_chunks_respect_size_and_overlap():
    blocks = [_para(i, _words(120, f"w{i}_")) for i in range(5)]  # 600 words
    chunks = chunk_section(blocks, chunk_size=250, overlap=40, min_words=20)
    assert len(chunks) >= 3
    for text, _ in chunks:
        assert len(text.split()) <= 250 + 40
    # consecutive chunks share the overlap words
    a, b = chunks[0][0].split(), chunks[1][0].split()
    assert a[-40:] == b[:40]
    # every input word appears somewhere
    all_words = set(" ".join(t for t, _ in chunks).split())
    assert all(w in all_words for blk in blocks for w in blk.text.split())


def test_chunks_never_cross_sections():
    blocks = [_para(1, _words(50, "a"), "1 Intro"), _para(2, _words(50, "b"), "2 Method", page=2)]
    paper = ParsedPaper(paper_id="p", title="T", sha256="x", num_pages=2, blocks=blocks)
    units = text_units(paper, chunk_size=300, overlap=50, min_words=10)
    assert [u.section for u in units] == ["1 Intro", "2 Method"]
    assert units[1].page == 2
    assert units[0].citation() == "[p, p.1]"


def test_long_paragraph_split_on_sentences():
    long = " ".join(f"Sentence number {i} has five words." for i in range(100))
    chunks = chunk_section([_para(1, long)], chunk_size=60, overlap=0, min_words=5)
    assert all(t.endswith(".") for t, _ in chunks)
    assert all(len(t.split()) <= 60 for t, _ in chunks)


def test_tiny_tail_is_merged():
    blocks = [_para(1, _words(100, "a")), _para(2, "short tail here.")]
    chunks = chunk_section(blocks, chunk_size=100, overlap=10, min_words=20)
    assert len(chunks) == 1 or len(chunks[-1][0].split()) >= 20


def test_figure_units_include_caption_description_and_mentions():
    fig = Block(
        id="p:b9",
        paper_id="p",
        type="figure",
        page=3,
        text="Figure 2: Loss curves.",
        figure_id="Fig.2",
        image_path="p/Fig_2.png",
        referenced_by=["p:b1"],
    )
    para = _para(1, "We train for 10 epochs. As Fig. 2 shows, the loss decreases quickly. Done.")
    paper = ParsedPaper(paper_id="p", title="T", sha256="x", num_pages=3, blocks=[para, fig])
    [u] = figure_units(paper, {"p:b9": "A line plot of training loss vs. epoch."})
    assert u.modality == "figure" and u.figure_id == "Fig.2"
    assert "Loss curves" in u.text and "line plot" in u.text and "loss decreases quickly" in u.text
    assert u.citation() == "[p, p.3, Fig.2]"
