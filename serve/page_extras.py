"""(Lapilli) What /metrics carries for the page beside the models' rows (Router.page_extras)."""
from __future__ import annotations

from serve.images_cards import cards_given


def page_extras(router) -> dict:
    """The images beside the chat (what the cards make, for the status pill), About > Models' catalog revision (ModelsFolder.rev: read
    it again), the page's conversations kept here (the switch, their revision) and its gallery (its revision, its items, their bytes);
    the voice (whether its microphone shows, its revision); while another program has the cards, how it took them."""
    im = getattr(router, "images", None)
    mf = getattr(router, "models_folder", None)
    pc = getattr(router, "page_conversations", None)
    pg = getattr(router, "page_gallery", None)
    uc = getattr(router, "update_check", None)       # a newer Lapilli published? (serve/update_check.py)
    vo = getattr(router, "voice", None)              # (v0.14) serve/voice.py
    given = cards_given(router)                      # (v0.18) the page says Paused, and offers to resume
    return {**({"images": im.summary()} if im is not None else {}), **({"models_rev": mf.rev} if mf is not None else {}),
            **({"update": uc.view()} if uc is not None else {}), **({"voice": vo.summary()} if vo is not None else {}),
            **({"conversations": pc.view()} if pc is not None else {}), **({"galerie": pg.view()} if pg is not None else {}),
            **({"given": given} if given else {})}
