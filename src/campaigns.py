"""Campaign resolution - shared by Stage 1 (primary key) and Stage 3 (in-scene anchor).

A "campaign" is a capture session: the camera sits on a fixed tripod for the
duration of one campaign, so a static in-scene region (concrete wall / mounting
rails) sits at a consistent pixel location within a campaign but not across
campaigns (verified visually - see configs/site.yaml comments). `panel_id`
also collides across campaigns (section 1.2), which is why the primary key needs
this resolution rather than reusing `panel_id` alone.
"""
from __future__ import annotations

from datetime import date, datetime


def _parse_date(ts: str) -> date:
    """Accepts a full ISO8601 timestamp or a bare YYYY-MM-DD date string."""
    ts = ts.strip()
    if "T" in ts:
        ts = ts.split("T", 1)[0]
    return datetime.strptime(ts, "%Y-%m-%d").date()


def resolve_campaign(source_timestamp: str, site_cfg: dict) -> str:
    """Return the campaign id whose date_range contains source_timestamp's date.

    Raises ValueError if no configured campaign covers the date - this is
    deliberately loud: an unrecognised capture date must be added to
    configs/site.yaml, never silently guessed.
    """
    d = _parse_date(source_timestamp)
    for camp in site_cfg["campaigns"]:
        lo = _parse_date(camp["date_range"][0])
        hi = _parse_date(camp["date_range"][1])
        if lo <= d <= hi:
            return camp["id"]
    raise ValueError(
        f"No campaign in site.yaml covers date {d.isoformat()} "
        f"(source_timestamp={source_timestamp!r}); add a campaigns entry."
    )


def get_campaign_cfg(campaign_id: str, site_cfg: dict) -> dict:
    for camp in site_cfg["campaigns"]:
        if camp["id"] == campaign_id:
            return camp
    raise ValueError(f"Unknown campaign_id {campaign_id!r} in site.yaml")


def anchor_roi_px(campaign_id: str, site_cfg: dict, frame_h: int, frame_w: int):
    """Return (y0, y1, x0, x1) pixel bounds of the campaign's anchor ROI.

    anchor_roi in site.yaml is [x0, y0, x1, y1] as a fraction of the full
    rectified frame (section 5.1's in-scene exposure anchor).
    """
    camp = get_campaign_cfg(campaign_id, site_cfg)
    fx0, fy0, fx1, fy1 = camp["anchor_roi"]
    x0 = int(round(fx0 * frame_w))
    x1 = int(round(fx1 * frame_w))
    y0 = int(round(fy0 * frame_h))
    y1 = int(round(fy1 * frame_h))
    x0, x1 = max(0, x0), min(frame_w, max(x1, x0 + 1))
    y0, y1 = max(0, y0), min(frame_h, max(y1, y0 + 1))
    return y0, y1, x0, x1
