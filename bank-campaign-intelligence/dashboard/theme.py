"""Navy-and-white banking theme: colours, CSS and Plotly styling."""
import streamlit as st

NAVY = "#0A2540"
NAVY_MID = "#1E3A5F"
BLUE = "#2F6DB5"
SKY = "#8FB8E8"
PALE = "#DCE8F7"
BG = "#F4F7FB"
WHITE = "#FFFFFF"
TEXT = "#102A43"
MUTED = "#627D98"
BORDER = "#D9E2EC"
ACCENT = "#C9A227"   # restrained gold accent for the "positive" class

FONT_FAMILY = "Inter, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# Ordered palette for multi-category charts (navy -> light blue).
CATEGORY_PALETTE = [NAVY, NAVY_MID, BLUE, "#5B8FCB", SKY, PALE,
                    "#3E5C82", "#7A9CC6", "#B5CDE8", "#143A63", "#4A7BB5", "#A6C3E4"]

# Target colours: no = navy, yes = blue.
TARGET_COLORS = {"no": NAVY, "yes": BLUE}

_CSS = f"""
<style>
html, body, [class*="css"], .stApp {{
    font-family: {FONT_FAMILY};
    color: {TEXT};
}}
.stApp {{ background-color: {BG}; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #E6EEF8; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.15); }}
.sb-brand {{ font-size: 1.15rem; font-weight: 700; letter-spacing: .2px; color: #FFFFFF !important; }}
.sb-sub {{ font-size: .78rem; color: {SKY} !important; margin-top: -2px; }}
.sb-label {{ font-size: .7rem; text-transform: uppercase; letter-spacing: 1.2px;
            color: {SKY} !important; margin: 1.1rem 0 .3rem 0; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: .25rem; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
    background: transparent; border-radius: 8px; padding: .5rem .75rem; width: 100%;
    transition: background .15s ease;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{ background: rgba(255,255,255,0.08); }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
    background: rgba(143,184,232,0.22); border-left: 3px solid {SKY};
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{ display: none; }}
.sb-foot {{ font-size: .74rem; color: {SKY} !important; line-height: 1.5; }}

/* ---------- hero ---------- */
.hero {{
    background: linear-gradient(135deg, {NAVY} 0%, {NAVY_MID} 100%);
    border-radius: 14px; padding: 1.7rem 2rem; margin-bottom: 1.4rem;
    box-shadow: 0 4px 14px rgba(10,37,64,0.18);
}}
.hero h1 {{ color: #FFFFFF; font-size: 1.85rem; margin: 0 0 .35rem 0; font-weight: 700; }}
.hero p {{ color: #D5E3F5; font-size: .98rem; margin: 0; line-height: 1.55; max-width: 62rem; }}
.hero .tag {{ display: inline-block; background: rgba(255,255,255,.14); color: #FFFFFF;
             border-radius: 999px; padding: .15rem .7rem; font-size: .72rem;
             letter-spacing: .6px; text-transform: uppercase; margin-bottom: .7rem; }}

/* ---------- section titles ---------- */
.sec-title {{ font-size: 1.12rem; font-weight: 700; color: {NAVY}; margin: 1.5rem 0 .15rem 0; }}
.sec-sub {{ font-size: .86rem; color: {MUTED}; margin-bottom: .75rem; }}

/* ---------- KPI cards ---------- */
.kpi {{
    background: {WHITE}; border: 1px solid {BORDER}; border-top: 4px solid {NAVY};
    border-radius: 12px; padding: 1rem 1.15rem; height: 100%;
    box-shadow: 0 1px 3px rgba(16,42,67,0.06);
}}
.kpi.alt {{ border-top-color: {BLUE}; }}
.kpi-label {{ font-size: .72rem; text-transform: uppercase; letter-spacing: 1px; color: {MUTED}; font-weight: 600; }}
.kpi-value {{ font-size: 1.85rem; font-weight: 700; color: {NAVY}; line-height: 1.2; margin-top: .25rem; word-break: break-word; }}
.kpi-value.small {{ font-size: 1.4rem; }}
.kpi-sub {{ font-size: .78rem; color: {MUTED}; margin-top: .2rem; }}

/* ---------- panels ---------- */
.panel {{ background: {WHITE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 1rem 1.2rem;
         box-shadow: 0 1px 3px rgba(16,42,67,0.06); }}
.note {{ background: {PALE}; border-left: 4px solid {NAVY}; border-radius: 8px;
        padding: .75rem 1rem; font-size: .88rem; color: {TEXT}; }}
.warn {{ background: #FFF6E0; border-left: 4px solid {ACCENT}; border-radius: 8px;
        padding: .75rem 1rem; font-size: .88rem; color: {TEXT}; }}
.placeholder {{ background: {WHITE}; border: 1px dashed {SKY}; border-radius: 14px;
               padding: 2.2rem 2rem; text-align: center; }}
.placeholder h3 {{ color: {NAVY}; margin-bottom: .4rem; }}
.placeholder p {{ color: {MUTED}; max-width: 40rem; margin: .3rem auto; }}
.badge {{ display: inline-block; background: {PALE}; color: {NAVY}; border-radius: 999px;
         padding: .15rem .75rem; font-size: .75rem; font-weight: 600; margin-bottom: .6rem; }}

/* ---------- responsive ---------- */
@media (max-width: 768px) {{
    .hero {{ padding: 1.2rem 1.1rem; }}
    .hero h1 {{ font-size: 1.4rem; }}
    .kpi-value {{ font-size: 1.5rem; }}
    .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def style_figure(fig, height: int = 340, legend: bool = False):
    """Apply one consistent look to every Plotly figure."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(family=FONT_FAMILY, color=TEXT, size=12),
        showlegend=legend,
        hoverlabel=dict(bgcolor=NAVY, font_color="#FFFFFF", font_family=FONT_FAMILY),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#E8EEF5", linecolor=BORDER, tickfont=dict(color=MUTED), zeroline=False)
    return fig
